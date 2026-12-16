"""Validate a completed AISBench run using request details and P-side counters."""

import argparse
import json
from pathlib import Path


def _read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _measurement(run_dir):
    candidates = sorted((run_dir / "outputs").glob("*/performances/*/*_details.jsonl"))
    if len(candidates) != 2:
        raise ValueError(f"Expected a warmup and a measurement result; found: {candidates}")
    measured = candidates[-1]
    error_path = measured.with_name(measured.name.replace("_details.jsonl", "_failed.jsonl"))
    if error_path.is_file() and error_path.stat().st_size:
        raise ValueError(f"Requests failed: {error_path}")
    return _read_jsonl(measured)


def _device_hit_rate(run_dir):
    snapshots = _read_jsonl(run_dir / "prefill-cache-snapshots.jsonl")
    if len(snapshots) != 4:
        raise ValueError(f"Expected four P-side counter snapshots, found {len(snapshots)}")
    before, after = (snapshot["ranks"] for snapshot in snapshots[-2:])
    delta = {
        name: sum(rank[name] for rank in after.values())
        - sum(rank[name] for rank in before.values())
        for name in ("input", "device_hit", "host_hit", "storage_hit")
    }
    total = sum(delta.values())
    if total <= 0 or any(value < 0 for value in delta.values()):
        raise ValueError(f"Invalid P-side counter deltas: {delta}")
    return delta["device_hit"] / total, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--input-tokens", type=int, default=1_000_000)
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--hit-pct", type=float, default=99)
    args = parser.parse_args()
    rows = _measurement(args.run_dir)
    if len(rows) != args.requests or not all(row["success"] for row in rows):
        raise ValueError(f"Expected {args.requests} successful requests, got {len(rows)} result rows")
    inputs = [row["input_tokens"] for row in rows]
    outputs = [row["output_tokens"] for row in rows]
    hit_rate, counters = _device_hit_rate(args.run_dir)
    print(json.dumps({"requests": len(rows), "input_tokens_min": min(inputs),
                      "input_tokens_max": max(inputs), "output_tokens_min": min(outputs),
                      "output_tokens_max": max(outputs), "device_hit_pct": hit_rate * 100,
                      "prefill_counter_deltas": counters}, indent=2))
    token_tolerance = max(32, args.input_tokens // 1000)
    if max(abs(size - args.input_tokens) for size in inputs) > token_tolerance:
        raise ValueError("Prompt lengths are outside the expected tolerance")
    if set(outputs) != {args.output_tokens}:
        raise ValueError("Not all responses generated the requested number of tokens")
    if args.input_tokens >= 1_000_000 and abs(hit_rate * 100 - args.hit_pct) > 0.5:
        raise ValueError("P-side measured device cache hit rate is outside tolerance")


if __name__ == "__main__":
    main()
