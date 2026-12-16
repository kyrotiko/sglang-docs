"""Step a single-node, eight-rank SGLang Prefill engine without an HTTP frontend."""

from bind_cpu import start_rank, snapshot
import argparse
import functools
import json
import multiprocessing as mp
import os
import random
import signal
import tempfile
import time
from array import array
from pathlib import Path

import workload


WARM_STEPS = 5
TIMED_STEPS = 10
REQUESTS_PER_RANK = 24
SEED = 20261202
SOURCE = "ca30f063269bf1e790de1559a9edd28eaff63229"


def request_tokens(rank, index):
    prefix = random.Random(SEED + rank).choices(range(1000, 50000), k=workload.PREFIX)
    if index == -1:
        return array("q", prefix + [50000])
    rng = random.Random((SEED + 1) * 100000 + rank * 1000 + index)
    suffix = [50001 + index] + rng.choices(range(1000, 50000), k=workload.SUFFIX - 1)
    return array("q", prefix + suffix)


def enqueue(scheduler, rank, index):
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(max_new_tokens=1, temperature=0, ignore_eos=True)
    params.normalize(scheduler.tokenizer)
    scheduler.handle_generate_request(TokenizedGenerateReqInput(
        rid=f"offline-{rank}-{index}",
        input_text=None,
        input_ids=request_tokens(rank, index),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=params,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        routed_dp_rank=rank,
    ))


def step(scheduler):
    start = time.perf_counter_ns()
    scheduler.increment_scheduler_iterations()
    plan = scheduler.get_next_batch_to_run(
        running_batch=scheduler.running_batch, last_batch=scheduler.last_batch,
    )
    scheduler.running_batch = plan.running_batch
    batch = scheduler.cur_batch_for_debug = plan.batch_to_run
    if batch is None or not batch.forward_mode.is_extend():
        raise RuntimeError(f"Expected Prefill batch, got {getattr(batch, 'forward_mode', None)}")
    result = scheduler.run_batch(batch)
    scheduler.process_batch_result(batch, result)
    scheduler.last_batch = batch
    scheduler.device_module.synchronize()
    end = time.perf_counter_ns()

    stats = batch.prefill_stats
    return {
        "start_ns": start,
        "end_ns": end,
        "new_tokens": stats.log_input_tokens,
        "cached_tokens": stats.log_hit_tokens,
        "cache_replay_tokens": stats.log_replay_tokens,
        "finished": [
            {
                "id": req.rid,
                "input_tokens": len(req.origin_input_ids),
                "cached_tokens": req.cached_tokens,
                "output_tokens": len(req.output_ids),
                "first_token_id": int(req.output_ids[0]),
                "verify_steps": req.spec_verify_ct,
                "finish": req.finished_reason.to_json()["type"],
            }
            for req in batch.reqs if req.finished()
        ],
    }


def scheduler_loop(scheduler, out, rank, prefill_mode):
    import torch
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (parallel.attn_dp_rank, parallel.moe_ep_rank, parallel.attn_tp_size) != (
        rank, rank, 1,
    ) or scheduler.enable_overlap:
        raise RuntimeError("Expected rank-local attention DP8/EP8 and a synchronous scheduler")
    scheduler.enable_skip_finishing_decode = False
    scheduler.enable_continuous_input_polling = False
    for sender in (scheduler.ipc_channels.send_to_tokenizer,
                   scheduler.ipc_channels.send_to_detokenizer):
        if sender.socket is not None:
            sender.socket.close(linger=0)
            sender.socket = None

    with torch.no_grad():
        enqueue(scheduler, rank, -1)
        prime = [step(scheduler) for _ in range(workload.PREFIX // workload.SUFFIX + 1)]
        if sum(row["new_tokens"] for row in prime) != workload.PREFIX + 1:
            raise RuntimeError(f"Rank {rank}: unexpected new-token count while priming")
        finished = [req for row in prime for req in row["finished"]]
        if len(finished) != 1 or finished[0]["finish"] != "length":
            raise RuntimeError(f"Rank {rank}: prefix primer failed: {finished}")

        from collections import Counter
        from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher

        seen = Counter()
        dispatch_name = {"allgather": "_dispatch_allgather", "fused_op": "_dispatch_fused_op"}[prefill_mode]
        dispatch = getattr(AscendOpsDispatcher, dispatch_name)

        def observe(self, hidden_states, *args, **kwargs):
            seen[int(hidden_states.shape[0])] += 1
            return dispatch(self, hidden_states, *args, **kwargs)
        setattr(AscendOpsDispatcher, dispatch_name, observe)
        requests = REQUESTS_PER_RANK
        for index in range(requests):
            enqueue(scheduler, rank, index)

        workload.write_json(out / f"affinity-start-{rank}.json", snapshot(rank))
        rows = []
        for index in range(requests):
            observation = step(scheduler)
            validate_full_step(observation, rank, index)
            if index == 0:
                setattr(AscendOpsDispatcher, dispatch_name, dispatch)
                if seen != {4096: 20, 128: 20}:
                    raise ValueError(f"rank {rank}: unexpected {prefill_mode} dispatch shapes: {seen}")
            rows.append(observation)

    workload.write_json(out / f"affinity-end-{rank}.json", snapshot(rank))
    workload.write_json(out / f"rank-{rank}.json", {
        "rank": rank,
        "prime_new_tokens": sum(row["new_tokens"] for row in prime),
        "wire": seen,
        "steps": rows,
    })
    # Let the original worker's cleanup release its scheduler and collectives.
    scheduler.gracefully_exit = True


def validate_full_step(row, rank, index):
    if row["new_tokens"] != workload.SUFFIX or row["cached_tokens"] != workload.PREFIX:
        raise RuntimeError(f"Rank {rank}, step {index}: mixed or partial Prefill batch: {row}")
    if len(row["finished"]) != 1:
        raise RuntimeError(f"Rank {rank}, step {index}: expected one completed request: {row}")
    req = row["finished"][0]
    if (req["input_tokens"], req["cached_tokens"], req["output_tokens"], req["verify_steps"],
        req["finish"]) != (workload.CONTEXT, workload.PREFIX, 1, 0, "length"):
        raise RuntimeError(f"Rank {rank}, step {index}: unexpected request result: {req}")


def worker(server_args, port_args, rank, writer, out, prefill_mode):
    from sglang.srt.managers import scheduler

    scheduler.dispatch_event_loop = functools.partial(scheduler_loop, out=out, rank=rank, prefill_mode=prefill_mode)
    scheduler.run_scheduler_process(
        server_args, port_args, rank, rank, 0, rank, writer, rank, rank, rank,
    )


def summarize(ranks):
    if sorted(r["rank"] for r in ranks) != list(range(workload.DP)):
        raise ValueError("Expected exactly eight distinct rank results")
    windows = []
    for rank in sorted(ranks, key=lambda r: r["rank"]):
        rows = rank["steps"]
        if len(rows) != REQUESTS_PER_RANK:
            raise ValueError(f"Incomplete rank: {rank['rank']}")
        if len({row["finished"][0]["id"] for row in rows}) != REQUESTS_PER_RANK:
            raise ValueError(f"Duplicate request ID on rank {rank['rank']}")
        sample = rows[WARM_STEPS:WARM_STEPS + TIMED_STEPS]
        if any(x["end_ns"] <= x["start_ns"] for x in sample):
            raise ValueError(f"Invalid step timestamps for rank {rank['rank']}")
        wall = (sample[-1]["end_ns"] - sample[0]["start_ns"]) / 1e9
        tokens = sum(row["new_tokens"] for row in sample)
        windows.append({"rank": rank["rank"], "seconds": wall, "new_tokens": tokens,
                        "step_ms": 1000 * wall / TIMED_STEPS, "tokens_s": tokens / wall})
    first = min(r["steps"][WARM_STEPS]["start_ns"] for r in ranks)
    last = max(r["steps"][WARM_STEPS + TIMED_STEPS - 1]["end_ns"] for r in ranks)
    wall = (last - first) / 1e9
    return {
        "status": "ok",
        "benchmark": "offline_synchronous_scheduler_step",
        "step_scope": "batch admission, forward, sampling, result retirement, device completion",
        "input_tokens": workload.CONTEXT,
        "cached_tokens_per_request": workload.PREFIX,
        "new_tokens_per_request": workload.SUFFIX,
        "npu": workload.DP,
        "warm_steps": WARM_STEPS,
        "timed_steps": TIMED_STEPS,
        "requests_completed": workload.DP * REQUESTS_PER_RANK,
        "timed_new_tokens_per_rank": workload.SUFFIX * TIMED_STEPS,
        "prefill_step_ms": windows[0]["step_ms"],
        "prefill_tokens_per_s_per_npu_dp0": windows[0]["tokens_s"],
        "prefill_tokens_per_s_per_npu_all_ranks": sum(w["new_tokens"] for w in windows) / (wall * workload.DP),
        "verify_steps": 0,
        "actual_draft_acceptance": None,
        "actual_accept_length": None,
        "per_rank": windows,
    }


def run(cfg, out, timeout, prefill_mode):
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    _set_envs_and_config(cfg)
    # The native child reports failures via SIGQUIT; wait for its exit status
    # and clean up only the processes started by this benchmark.
    signal.signal(signal.SIGQUIT, lambda *_: None)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sgl-p8-step-") as tmp:
        ports = PortArgs(
            tokenizer_ipc_name=f"ipc://{tmp}/tokenizer",
            scheduler_input_ipc_name=f"ipc://{tmp}/scheduler",
            detokenizer_ipc_name=f"ipc://{tmp}/detokenizer",
            nccl_port=get_free_port_below_ephemeral(),
            metrics_ipc_name=f"ipc://{tmp}/metrics",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
        )
        children, readers = [], []
        try:
            for rank in range(workload.DP):
                reader, writer = ctx.Pipe(duplex=False)
                child = ctx.Process(target=worker, args=(cfg, ports, rank, writer, out, prefill_mode))
                start_rank(child, rank)
                writer.close()
                readers.append(reader)
                children.append(child)
            deadline = time.monotonic() + timeout
            while any(child.is_alive() for child in children):
                for rank, child in enumerate(children):
                    if child.exitcode not in (None, 0):
                        raise RuntimeError(f"Rank {rank} worker exit {child.exitcode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Offline benchmark exceeded {timeout}s")
                time.sleep(1)
            bad = [(i, p.exitcode) for i, p in enumerate(children) if p.exitcode != 0]
            if bad:
                raise RuntimeError(f"Offline worker exits: {bad}")
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
            for child in children:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()
            for reader in readers:
                reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefill-mode", choices=("allgather", "fused_op"), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    plan = workload.make_plan(args.model, args.prefill_mode)
    plan["env"].update(BENCH_AFFINITY="local12", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
                       TASK_QUEUE_ENABLE="1")
    plan.update(warm_steps=WARM_STEPS, timed_steps=TIMED_STEPS,
                requests_per_rank=REQUESTS_PER_RANK, baseline_sglang_commit=SOURCE,
                frontend=None, engine="offline synchronous SGLang Scheduler")
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    os.environ.update(plan["env"])
    from sglang.srt.server_args import prepare_server_args
    import sglang

    cfg = prepare_server_args(plan["engine_argv"])
    cfg.resolve_once()
    effective = workload.effective_config(cfg.resolved_dict(), args.prefill_mode)
    effective.update(sglang_source=str(Path(sglang.__file__).resolve()), affinity="local12",
                     cpu_layout=os.environ["P8_CPU_LAYOUT"])

    if args.check:
        print(json.dumps(effective, indent=2))
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workload.write_json(out / "plan.json", plan)
    workload.write_json(out / "effective.json", effective)
    print(f"Loading eight ranks from {effective['sglang_source']}", flush=True)
    run(cfg, out, timeout=2400, prefill_mode=args.prefill_mode)
    results = [
        json.loads((out / f"rank-{rank}.json").read_text(encoding="utf-8"))
        for rank in range(workload.DP)
    ]
    summary = summarize(results)
    summary.update(effective=effective, affinity="local12")
    workload.write_json(out / "result.json", summary)
    print(f"Completed: {summary['requests_completed']} requests")
    print(f"DP0: {summary['prefill_step_ms']:.3f} ms/step")
    print(f"Prefill: {summary['prefill_tokens_per_s_per_npu_all_ranks']:,.2f} new tokens/s/NPU")
    print(f"Result: {out / 'result.json'}")


if __name__ == "__main__":
    main()
