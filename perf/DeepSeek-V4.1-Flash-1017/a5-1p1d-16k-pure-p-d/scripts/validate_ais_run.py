"""Validate AISBench request lengths and report the requested statistics stage."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from ais_bench.benchmark.openicl.icl_inferencer.output_handler.db_utils import (
    load_all_numpy_from_db,
)


def metric(summary, name, stage):
    return float(str(summary[name][stage]).split()[0])


def prefill_counters(path):
    counts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("sglang:prefill_effective_tokens_total{"):
            mode = re.search(r'\bmode="([^"]+)"', line)[1]
            counts[mode] = counts.get(mode, 0) + int(float(line.split("}", 1)[1].split()[0]))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    parser.add_argument("role", choices=("prefill", "decode", "pd-smoke"))
    parser.add_argument("requests", type=int)
    parser.add_argument("output_tokens", type=int)
    parser.add_argument("stage", choices=("stable", "total"))
    args = parser.parse_args()

    candidates = sorted((args.phase / "outputs").glob("*/performances/*/*_details.jsonl"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one AISBench detail file under {args.phase}: {candidates}")
    details = candidates[0]
    errors = details.with_name(details.name.replace("_details.jsonl", "_failed.jsonl"))
    if errors.is_file() and errors.stat().st_size:
        raise ValueError(f"AISBench recorded request failures in {errors}")
    with details.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if len(rows) != args.requests or not all(row["success"] for row in rows):
        raise ValueError(f"Expected {args.requests} successful requests in {details}")
    inputs = [row["input_tokens"] for row in rows]
    outputs = [row["output_tokens"] for row in rows]
    if any(abs(count - 16384) > 64 for count in inputs):
        raise ValueError(f"Prompt lengths {min(inputs)}–{max(inputs)} exceed 16K ±64 tokens including chat framing")
    if set(outputs) != {args.output_tokens}:
        raise ValueError(f"Expected {args.output_tokens} API output tokens, got {set(outputs)}")

    summary_file = details.with_name(details.name.replace("_details.jsonl", ".json"))
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    seconds = metric(summary, "Benchmark Duration", args.stage) / 1000
    stage_count = int(metric(summary, "Success Requests", args.stage))
    if seconds <= 0 or stage_count <= 0 or metric(summary, "Failed Requests", args.stage) != 0:
        raise ValueError(f"Invalid {args.stage} AISBench result in {summary_file}")
    input_tps = metric(summary, "Input Token Throughput", args.stage)
    output_tps = metric(summary, "Output Token Throughput", args.stage)
    handoff_tokens = stage_count if args.role == "decode" else 0
    decode_tps = (metric(summary, "Total Generated Tokens", args.stage) - handoff_tokens) / seconds
    databases = {}
    e2e_max_s = 0.0
    for row in rows:
        points = row["time_points"]
        if isinstance(points, dict):
            db_name = row["db_name"]
            if db_name not in databases:
                db_file = details.parent / "db_data" / db_name
                with closing(sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)) as db:
                    databases[db_name] = load_all_numpy_from_db(db)
            points = databases[db_name][points["__db_ref__"]]
        e2e_max_s = max(e2e_max_s, float(points[-1] - points[0]))
    result = {
        "role": args.role,
        "aisbench_stage": args.stage,
        "all_requests_ok": len(rows),
        "stage_requests_ok": stage_count,
        "concurrency": int(metric(summary, "Max Concurrency", args.stage)),
        "input_tokens_min": min(inputs),
        "input_tokens_max": max(inputs),
        "api_output_tokens": args.output_tokens,
        "stage_duration_s": seconds,
        "max_request_e2e_s": e2e_max_s,
        "stable_duration_at_least_three_max_e2e": seconds >= 3 * e2e_max_s,
        "aisbench_input_throughput_tok_s": input_tps,
        "aisbench_output_throughput_tok_s": output_tps,
        "decode_throughput_without_handoff_tok_s": decode_tps if handoff_tokens else None,
        "primary_throughput_tok_s": input_tps if args.role == "prefill" else decode_tps,
        "aisbench_summary": str(summary_file.relative_to(args.phase)),
    }
    if args.role == "prefill" and args.phase.name == "measured":
        before = prefill_counters(args.phase.parent / "metrics-before.txt")
        after = prefill_counters(args.phase.parent / "metrics-after.txt")
        modes = ("input", "device_hit", "host_hit", "storage_hit")
        delta = {mode: after[mode] - before[mode] for mode in modes}
        if delta["input"] <= 0 or any(delta[mode] for mode in modes[1:]):
            raise ValueError(f"Expected computed Prefill tokens and no cache hits, got {delta}")
        result["prefill_counter_deltas"] = delta
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
