#!/usr/bin/env python3
"""Summarize two steady-prefill Ascend exports on an offline host."""

import argparse
import csv
import io
import json
import math
import re
import tarfile
from collections import Counter
from pathlib import Path

WORKLOAD_FIELDS = (
    "context_length",
    "cached_tokens",
    "non_cached_tokens",
    "chunksize",
    "tp_size",
    "attn_dp_size",
    "ep_size",
    "cp",
    "devices_per_rank",
    "requests_per_dp",
    "moe_provider",
    "moe_prefill_mode",
    "enable_deepmegamoe",
    "enable_eplb",
    "num_extra_experts",
    "engram_offload",
    "force_load_balance",
    "mem_fraction_static",
    "zos",
    "speculative_algorithm",
    "yoco_clip",
    "enable_encoder_swa_bounded_replay",
)
RESULT_FIELDS = WORKLOAD_FIELDS + (
    "profile",
    "bench_profile_steps",
    "prefill_warmup_steps",
    "prefill_steps_per_rank",
    "prefill_tokens_per_rank",
    "prefill_seconds_per_rank",
    "prefill_tokens_per_s_per_rank",
    "prefill_tokens_per_s_per_device",
    "prefill_input_tps_total",
    "prefill_avg_step_ms",
    "tokens_per_step_histogram",
)
RUNTIME_API = re.compile(
    r"(?:aclmdl\w*(?:execute|launch)\w*|aclrt\w*(?:synchronize|event|memcpy|launch)\w*)",
    re.I,
)
EXTEND_MARKER = re.compile(r"^step\[EXTEND bs=(\d+) toks=(\d+)(?:\s|\])")
COLLECTIVE = re.compile(
    r"(?:hcom|hccl)[_-]?(alltoallv?|allgatherv?|reducescatterv?|allreduce)", re.I
)
MODEL_CONTROL_TASKS = {"MODEL_EXECUTE", "MODEL_WAIT_COMPLETE"}
PRE_PROFILE_TIMING_COLUMNS = (
    "forward_iter",
    "tokens",
    "completion_interval_ms",
    "next_forward_iter",
    "launch_to_next_launch_ms",
    "next_launch_to_completion_ms",
)


def load_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def delta_ms(end, start):
    if end is None or start is None:
        return None
    return round((end - start) * 1000.0, 4)


def pre_profile_timing(rows, first_profile_iter):
    if first_profile_iter is None:
        return []
    timings = []
    for previous, current, following in zip(rows, rows[1:], rows[2:]):
        iteration, launch, complete, tokens = current
        if iteration >= first_profile_iter:
            break
        timings.append(
            [
                iteration,
                tokens,
                delta_ms(complete, previous[2]),
                following[0],
                delta_ms(following[1], launch),
                delta_ms(complete, following[1]),
            ]
        )
    return timings


def profile_window(root, rank):
    marker = root / f"profile-dp{rank}.done"
    captured = int(marker.read_text(encoding="utf-8-sig")) if marker.is_file() else 0
    path = root / f"rank-{rank}.json"
    payload = load_json(path) if path.is_file() else {}
    first = payload.get("profile_start_iter")
    rows = payload.get("samples", [])
    selected = [r for r in rows if first is not None and r[0] >= first][:captured]
    return {
        "captured_steps": captured,
        "profile_start_iter": first,
        "profile_iter_ids": [r[0] for r in selected],
        "profile_token_rows": [r[3] for r in selected],
        "pre_profile_timing": pre_profile_timing(rows, first),
        "all_batch_token_histogram": payload.get("histogram"),
    }


def duration_bounds(start, duration):
    try:
        start, duration = float(start), float(duration)
    except (TypeError, ValueError):
        return None
    if duration > 0 and math.isfinite(start + duration):
        return start, start + duration
    return None


def read_trace(path):
    data = load_json(path)
    events = data["traceEvents"] if isinstance(data, dict) else data
    lanes = {
        event["pid"]: str((event.get("args") or {}).get("name", ""))
        for event in events
        if event.get("ph") == "M" and event.get("name") == "process_name"
    }
    tasks, extend_ms = [], []
    api_counts, api_us = Counter(), Counter()
    collective_counts, collective_us = Counter(), Counter()
    for event in events:
        if event.get("ph") != "X":
            continue
        bounds = duration_bounds(event.get("ts"), event.get("dur"))
        if bounds is None:
            continue
        start, end = bounds
        name = str(event.get("name", ""))
        lane = lanes.get(event.get("pid"))
        if lane == "Ascend Hardware":
            kind = str((event.get("args") or {}).get("Task Type", ""))
            tasks.append((start, end, name, kind))
            continue
        if lane == "Communication" and (collective := COLLECTIVE.match(name)):
            family = collective[1].lower()
            collective_counts[family] += 1
            collective_us[family] += end - start
        match = EXTEND_MARKER.match(name)
        if match:
            extend_ms.append([int(match[1]), int(match[2]), ms(end - start)])
        if RUNTIME_API.fullmatch(name):
            api_counts[name] += 1
            api_us[name] += end - start
    return tasks, {
        "trace_lanes": sorted(set(lanes.values())),
        "extend_cpu_spans_bs_tokens_ms": extend_ms,
        "runtime_api_count_ms": {
            name: [api_counts[name], ms(api_us[name])] for name in sorted(api_counts)
        },
        "communication_track_collective_count_ms": {
            family: [collective_counts[family], ms(collective_us[family])]
            for family in sorted(collective_counts)
        },
    }


def read_kernel_csv(path, *, include_tasks):
    tasks, models = [], Counter()
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        fields = set(rows.fieldnames or ())
        if include_tasks and not {"Start Time(us)", "Duration(us)"} <= fields:
            raise ValueError("kernel_details.csv is missing the timing columns")
        model_key = next(
            (key for key in ("Model ID", "Model Id", "Model ID.") if key in fields),
            None,
        )
        for row in rows:
            if model_key and row[model_key]:
                models[row[model_key].strip()] += 1
            if include_tasks:
                bounds = duration_bounds(
                    row.get("Start Time(us)"), row.get("Duration(us)")
                )
                if bounds is not None:
                    name = row.get("Name") or row.get("Type") or "(unnamed)"
                    kind = row.get("Task Type") or row.get("Accelerator Core") or ""
                    tasks.append((*bounds, name, kind))
    return tasks, dict(models.most_common(10)), len(models)


def ms(us):
    return round(us / 1000.0, 4)


def summarize_tasks(tasks):
    kinds = Counter(row[3] or "(missing)" for row in tasks)
    model_control_us = Counter()
    work = []
    for start, end, name, kind in tasks:
        task_type = kind.upper()
        control_type = next(
            (
                label
                for label in (task_type, name.upper())
                if label in MODEL_CONTROL_TASKS
            ),
            None,
        )
        if control_type is not None:
            model_control_us[control_type] += end - start
        elif "NOTIFY" not in task_type and "EVENT" not in task_type:
            work.append((start, end, name, kind))
    summary = {
        "task_type_counts": kinds,
        "model_control_task_sum_ms": {
            key: ms(value) for key, value in model_control_us.items()
        },
    }
    if not work:
        return summary, Counter(), Counter()
    ordered = sorted(work)
    first, end, before, _ = ordered[0]
    busy = end - first
    gap_counts = Counter()
    gap_us = Counter()
    gap_occurrences = []
    for start, stop, name, _ in ordered[1:]:
        if start > end:
            gap = start - end
            if gap >= 50:
                pair = (before, name)
                gap_counts[pair] += 1
                gap_us[pair] += gap
                gap_occurrences.append((gap, end - first, before, name))
        busy += max(0.0, stop - max(start, end))
        if stop > end:
            end, before = stop, name
    counts, durations = Counter(), Counter()
    for start, stop, name, kind in work:
        key = (name, kind)
        counts[key] += 1
        durations[key] += stop - start
    summary.update(
        span_ms=ms(end - first),
        busy_union_ms=ms(busy),
        gap_ms=ms(end - first - busy),
        gap_ge_50us_count=sum(gap_counts.values()),
        gap_ge_50us_ms=ms(sum(gap_us.values())),
        top_gap_neighbors=[
            [*pair, gap_counts[pair], ms(duration)]
            for pair, duration in gap_us.most_common(5)
        ],
        longest_gaps=[
            [ms(offset), ms(duration), before, after]
            for duration, offset, before, after in sorted(
                gap_occurrences, reverse=True
            )[:5]
        ],
    )
    return summary, counts, durations


def read_rank(root, rank):
    report = profile_window(root, rank)
    profile_dir = root / "profile" / f"dp{rank}"
    traces = sorted(profile_dir.rglob("trace_view.json"))
    kernels = sorted(profile_dir.rglob("kernel_details.csv"))
    report["export_counts"] = {
        "trace_view.json": len(traces),
        "kernel_details.csv": len(kernels),
    }
    tasks, issues = [], []
    source = None
    if len(traces) == 1:
        try:
            tasks, host = read_trace(traces[0])
            report.update(host)
            if tasks:
                source = "trace_view.json"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"Unreadable trace_view.json ({type(exc).__name__})")
    elif traces:
        issues.append("Multiple trace_view.json exports for this DP rank")
    if len(kernels) == 1:
        try:
            csv_tasks, models, model_count = read_kernel_csv(
                kernels[0], include_tasks=not tasks
            )
            report["kernel_csv_model_id_counts_top10"] = models
            report["kernel_csv_distinct_model_ids"] = model_count
            if not tasks and csv_tasks:
                tasks, source = csv_tasks, "kernel_details.csv"
        except (OSError, ValueError, csv.Error) as exc:
            issues.append(f"Unreadable kernel_details.csv ({type(exc).__name__})")
    elif kernels:
        issues.append("Multiple kernel_details.csv exports for this DP rank")
    summary, counts, durations = summarize_tasks(tasks)
    if "span_ms" not in summary:
        issues.append(
            "No timed NPU work found. Check whether the Ascend text export is available."
        )
    report.update(device_source=source, device=summary, issues=issues)
    return report, counts, durations


def read_run(root):
    path = root / "result.json"
    result = load_json(path) if path.is_file() else {}
    report = {
        "benchmark": {key: result[key] for key in RESULT_FIELDS if key in result},
        "ranks": {},
    }
    ranks = set(range(int(result.get("attn_dp_size", 0))))
    for path in (root / "profile").glob("dp*"):
        if path.is_dir() and path.name[2:].isdigit():
            ranks.add(int(path.name[2:]))
    for path in root.glob("rank-*.json"):
        if path.stem[5:].isdigit():
            ranks.add(int(path.stem[5:]))
    ops = {}
    for rank in sorted(ranks):
        try:
            data, counts, durations = read_rank(root, rank)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            report["ranks"][rank] = {
                "issues": [f"Unreadable rank metadata ({type(exc).__name__})"]
            }
            continue
        report["ranks"][rank] = data
        if durations:
            ops[rank] = counts, durations
    return report, ops


def compare(graph, eager, graph_ops, eager_ops):
    workload_differences = {
        key: [graph["benchmark"][key], eager["benchmark"][key]]
        for key in WORKLOAD_FIELDS
        if key in graph["benchmark"]
        and key in eager["benchmark"]
        and graph["benchmark"][key] != eager["benchmark"][key]
    }
    matched_ranks, rank_deltas = [], {}
    graph_totals, eager_totals = Counter(), Counter()
    graph_counts, eager_counts = Counter(), Counter()
    comparable_ranks = (
        graph_ops.keys() & eager_ops.keys() if not workload_differences else ()
    )
    for rank in sorted(comparable_ranks):
        g, e = graph["ranks"][rank], eager["ranks"][rank]
        steps = g["captured_steps"]
        if (
            not steps
            or steps != e["captured_steps"]
            or g["profile_token_rows"] != e["profile_token_rows"]
            or len(g["profile_token_rows"]) != steps
            or g["device_source"] != e["device_source"]
            or not g["profile_iter_ids"]
            or not e["profile_iter_ids"]
        ):
            continue
        matched_ranks.append(rank)
        rank_deltas[rank] = {
            key: round((g["device"][key] - e["device"][key]) / steps, 4)
            for key in ("span_ms", "busy_union_ms", "gap_ms", "gap_ge_50us_ms")
        }
        for ops, durations, counts in (
            (graph_ops, graph_totals, graph_counts),
            (eager_ops, eager_totals, eager_counts),
        ):
            op_counts, op_us = ops[rank]
            for key, duration in op_us.items():
                durations[key] += duration / steps
                counts[key] += op_counts[key] / steps

    limit = len(matched_ranks)
    keys = graph_totals.keys() | eager_totals.keys()
    ordered = sorted(
        keys, key=lambda key: (-abs(graph_totals[key] - eager_totals[key]), key)
    )[:25]
    return {
        "workload_differences_graph_eager": workload_differences,
        "matched_dp_ranks": matched_ranks,
        "device_graph_minus_eager_ms_per_step_by_rank": rank_deltas,
        "op_columns": [
            "name",
            "task_type",
            "graph_ms",
            "eager_ms",
            "delta_ms",
            "graph_calls",
            "eager_calls",
        ],
        "top_op_deltas_per_rank_per_step": [
            [
                *key,
                ms(graph_totals[key] / limit),
                ms(eager_totals[key] / limit),
                ms((graph_totals[key] - eager_totals[key]) / limit),
                round(graph_counts[key] / limit, 2),
                round(eager_counts[key] / limit, 2),
            ]
            for key in ordered
        ],
    }


def write_report(path, report):
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if path.name.endswith(".tar.gz"):
        data = text.encode("utf-8")
        member = tarfile.TarInfo("prefill-4k-ab.json")
        member.size = len(data)
        with tarfile.open(path, "x:gz") as archive:
            archive.addfile(member, io.BytesIO(data))
    else:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graph",
        type=Path,
        required=True,
        help="run directory containing result.json and profile/dpN",
    )
    parser.add_argument(
        "--eager",
        type=Path,
        required=True,
        help="same directory layout for the eager run",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new JSON or .tar.gz report file"
    )
    args = parser.parse_args()
    for root in (args.graph, args.eager):
        if not root.is_dir():
            parser.error(f"Run directory does not exist: {root}")
    if args.graph.resolve() == args.eager.resolve():
        parser.error("The graph and eager run directories must differ")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    graph, graph_ops = read_run(args.graph)
    eager, eager_ops = read_run(args.eager)
    payload = {
        "pre_profile_timing_columns": PRE_PROFILE_TIMING_COLUMNS,
        "graph": graph,
        "eager": eager,
        "comparison": compare(graph, eager, graph_ops, eager_ops),
    }
    write_report(args.out, payload)
    print(
        f"Saved {args.out}. Matched DP ranks: {payload['comparison']['matched_dp_ranks']}"
    )


if __name__ == "__main__":
    main()
