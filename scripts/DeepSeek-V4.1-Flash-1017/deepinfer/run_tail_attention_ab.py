#!/usr/bin/env python3
"""Measure 4K breakable prefill tail modes or their full-eager control."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

# Each run uses the same main graph. These switches select only its tail.
MODES = {
    "eager-tail": (0, 0, "False", "False"),
    "split-tail": (128, 0, "True", "False"),
    "captured-tail": (128, 1, "True", "True"),
}
REQUESTS, WARMUP, MEASURE, CHUNK, DP = 64, 20, 40, 4096, 8
BATCH = re.compile(
    r"\bDP(\d+) .*?Prefill batch \[(\d+)\].*?#new-token: (\d+), #cached-token: (\d+),.*?npu graph: (True|False)"
)
TAIL = re.compile(
    r"Prefill tail rows=(\d+), tail cuda graph: (True|False), tail attention in graph: (True|False)"
)
SEGMENTS = re.compile(r"Decoder tail graph: captured 128 rows \((\d+) segments?\)")


def source_version(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "tracked_diff_sha256": hashlib.sha256(
            git("diff", "--no-ext-diff", "HEAD")
        ).hexdigest(),
    }


def common_env(repo):
    env = os.environ.copy()
    defaults = {
        "MODEL_PATH": "/mnt/share/weight/DeepSeek-V4.1-Flash-1017",
        "WORK_DIR": str(Path.home() / ".cache/bench_work"),
        "DG_JIT_CACHE_DIR": str(Path.home() / ".cache/deepgemm-jit"),
        "CANNBOTDSL_CACHE_DIR": str(Path.home() / ".cache/cannbot_cache"),
        "MASTER_PORT": "39045",
        "HCCL_IF_BASE_PORT": "54100",
        "P8_CPU_LAYOUT": "288-299;300-311;312-323;324-335;96-107;108-119;120-131;132-143",
    }
    for key, value in defaults.items():
        env.setdefault(key, value)
    gcc_headers = "/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11"
    for key in ("CPATH", "CPLUS_INCLUDE_PATH"):
        env[key] = gcc_headers + (":" + env[key] if env.get(key) else "")
    env.update(
        SGLANG_PATH=str(repo),
        RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        PROFILE="0",
        PROFILE_RANKS="0",
        TASK_QUEUE_ENABLE="1",
        PER_STREAM_QUEUE="0",
        CPU_AFFINITY_CONF="0",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        SGLANG_LOG_FORWARD_ITERS="1",
        SGLANG_OPT_FUSE_WQA_WKV="0",
        SGLANG_OPT_DEEPGEMM_MEGA_GATE="1",
        SGLANG_ZERO_OVERHEAD_SCHEDULING="1",
        SGLANG_NPU_USE_MULTI_STREAM="1",
        SGLANG_NPU_DEEPGEMM_PD_OVERLAP="1",
        SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY="1",
        SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS="0",
        SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE="1",
        SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM="1",
        SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE="1",
        SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT="1",
        SGLANG_NPU_DSV41_MQSMLA="1",
    )
    return env


def read_measurement(folder, log, mode):
    data = json.loads((folder / "result.json").read_bytes())
    expected = {
        "engram_offload": True,
        "profile": False,
        "prefill_warmup_steps": WARMUP,
        "prefill_steps_per_rank": [MEASURE] * DP,
        "prefill_tokens_per_rank": [MEASURE * CHUNK] * DP,
        "requests_per_dp": REQUESTS,
        "cached_tokens": 126976,
        "non_cached_tokens": CHUNK,
        "tp_size": DP,
        "ep_size": DP,
        "attn_dp_size": DP,
        "cp": 1,
        "zos": True,
        "enable_encoder_swa_bounded_replay": False,
        "enable_deepmegamoe": True,
        "yoco_clip": 140,
    }
    issues = [
        f"{k}={data.get(k)!r}, expected {v!r}"
        for k, v in expected.items()
        if data.get(k) != v
    ]
    measured = {}
    for rank in range(DP):
        samples = json.loads((folder / f"rank-{rank}.json").read_bytes())["samples"]
        measured[rank] = [row[0] for row in samples[WARMUP : WARMUP + MEASURE]]
        if len(samples) != REQUESTS or any(row[3] != CHUNK for row in samples):
            issues.append(f"dp{rank} did not run {REQUESTS} full chunks")
    if not measured[0]:
        raise ValueError("DP0 has no measured samples")
    expect_graph = mode != "full-eager"
    outer, tail_states, segments = Counter(), Counter(), set()
    first, last = measured[0][0], measured[0][-1]
    last_dp0 = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if match := BATCH.search(line):
                rank, iteration, new, cached = map(int, match.groups()[:4])
                if rank == 0:
                    last_dp0 = iteration
                if iteration in measured.get(rank, ()) and (new, cached) == (
                    CHUNK,
                    126976,
                ):
                    outer[rank, iteration, match[5] == "True"] += 1
            # Tail lines carry no iteration ID. Inspect the steady interior between DP0 completions.
            if (
                last_dp0 is not None
                and first <= last_dp0 < last
                and (match := TAIL.search(line))
            ):
                tail_states[match.groups()] += 1
            if match := SEGMENTS.search(line):
                segments.add(int(match[1]))
    graph_hits = sum(count for (_, _, hit), count in outer.items() if hit)
    if (
        len(outer) != DP * MEASURE
        or any(n != 1 for n in outer.values())
        or graph_hits != (DP * MEASURE if expect_graph else 0)
    ):
        issues.append(
            f"Expected {DP * MEASURE} measured full-chunk batches with outer graph={expect_graph}"
        )
    if expect_graph:
        target = ("128", *MODES[mode][2:])
        if set(tail_states) != {target} or tail_states[target] != MEASURE - 1:
            issues.append(f"Expected {MEASURE - 1} steady tail markers with {target}")
    elif tail_states or segments:
        issues.append("Unexpected tail graph activity in full-eager control")
    return {
        "valid": not issues,
        "issues": issues,
        "tps_per_device": data["prefill_tokens_per_s_per_device"],
        "step_ms": data["prefill_avg_step_ms"],
        "measured_steps_per_rank": data["prefill_steps_per_rank"],
        "outer_graph_batches": graph_hits,
        "captured_tail_segments": sorted(segments),
        "steady_tail_states_rows_graph_attention": {
            "/".join(key): n for key, n in tail_states.items()
        },
    }


def run_arm(launcher, env, output, mode, log):
    folder = output / mode
    args = [
        "bash",
        str(launcher),
        "single",
        "--mode",
        "prefill",
        "--ep",
        "8",
        "--attn-dp-size",
        "8",
        "--cp",
        "1",
        "--context_length",
        "131072",
        "--cached_tokens",
        "126976",
        "--non_cached_tokens",
        str(CHUNK),
        "--chunksize",
        str(CHUNK),
        "--num_requests",
        str(REQUESTS),
        "--max-total-tokens",
        "262144",
        "--warmup_steps",
        str(WARMUP),
        "--measure_steps",
        str(MEASURE),
        "--profile-steps",
        "0",
        "--enable-deepmegamoe",
        "--engram-offload",
        "--force_load_balance",
        "--num_redundant_experts",
        "0",
        "--no-enable-eplb",
        "--mem-fraction-static",
        "0.82",
        "--yoco_clip",
        "140",
        "--run-dir",
        str(folder),
    ]
    if mode == "full-eager":
        max_rows, attention = 0, 0
        args.extend(["--cuda-graph-backend-prefill", "disabled"])
    else:
        max_rows, attention, *_ = MODES[mode]
        args.extend(
            [
                "--cuda-graph-backend-prefill",
                "breakable",
                "--cuda-graph-bs-prefill",
                str(CHUNK),
            ]
        )
    arm_env = dict(
        env,
        SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU="0" if mode == "full-eager" else "1",
        SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=str(max_rows),
        SGLANG_OPT_DSV41_CAPTURE_TAIL_ATTENTION=str(attention),
    )
    print(f"Starting {mode}. Log: {log}", flush=True)
    with log.open("wb") as stream:
        subprocess.run(
            args,
            cwd=launcher.parent,
            env=arm_env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return read_measurement(folder, log, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sglang",
        type=Path,
        default=Path(os.environ.get("SGLANG_PATH", Path.home() / "repos/sglang-pr127")),
    )
    parser.add_argument("--output-parent", type=Path, default=Path.cwd())
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--eager-only",
        action="store_true",
        help="run only the full-eager control with the same workload and timing window",
    )
    selection.add_argument(
        "--reverse",
        action="store_true",
        help="run the same three modes in reverse order",
    )
    args = parser.parse_args()
    repo = args.sglang.resolve()
    launcher = repo / "scripts/sglang_cann93_benchmark/run_sweep.sh"
    if not launcher.is_file():
        parser.error(f"Missing {launcher}. Pass the SGLang checkout with --sglang.")
    output = Path(
        tempfile.mkdtemp(prefix="deepinfer-tail-", dir=args.output_parent.resolve())
    )
    original = source_version(repo)
    env = common_env(repo)
    report = {"source": original, "modes": {}}
    arm_log = None
    modes = ["full-eager"] if args.eager_only else list(MODES)
    if args.reverse:
        modes.reverse()
    try:
        for mode in modes:
            if source_version(repo) != original:
                raise ValueError("SGLang source changed between runs")
            arm_log = output / f"{mode}.log"
            measurement = run_arm(launcher, env, output, mode, arm_log)
            report["modes"][mode] = measurement
            print(mode, json.dumps(measurement), flush=True)
            if not measurement["valid"]:
                raise ValueError(f"{mode}: {'; '.join(measurement['issues'])}")
            arm_log = None
        if source_version(repo) != original:
            raise ValueError("SGLang source changed during the final run")
        if not args.eager_only:
            best = report["modes"]["eager-tail"]["step_ms"]
            split = report["modes"]["split-tail"]["step_ms"]
            captured = report["modes"]["captured-tail"]["step_ms"]
            report["captured_tail_ms_saved_vs_eager_tail"] = round(best - captured, 4)
            report["captured_tail_ms_saved_vs_split_tail"] = round(split - captured, 4)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        report["error"] = str(exc)
        if arm_log is not None and arm_log.is_file():
            report["failure_log"] = arm_log.name
            with arm_log.open("rb") as stream:
                size = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, size - 8192))
                excerpt = (
                    stream.read().decode("utf-8", errors="replace").splitlines()[-40:]
                )
            print(f"Last lines of {arm_log}:\n" + "\n".join(excerpt), file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and arm_log is not None:
            raise SystemExit(
                f"{arm_log.stem} exited with status {exc.returncode}"
            ) from None
        raise
    finally:
        summary = output / "summary.json"
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        archive = output / "tail-attention-ab.tar.gz"
        with tarfile.open(archive, "x:gz") as tar:
            tar.add(summary, arcname="summary.json")
            if "failure_log" in report:
                tar.add(arm_log, arcname=arm_log.name)
        print(f"Report: {archive}", flush=True)


if __name__ == "__main__":
    main()
