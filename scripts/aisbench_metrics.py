"""Pass through AISBench output and snapshot SGLang counters around the formal run."""

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


# aisbench_test.py emits this once after warmup and once after the formal run.
REPORT_MARKER = b"aisbench.log copied to: "


def snapshot(url, path):
    try:
        data = subprocess.check_output(
            ["curl", "-fsS", "--noproxy", "*", "--max-time", "5", url]
        )
        if not data:
            raise ValueError("empty response")
        path.write_bytes(data)
        return data.decode()
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"Skipping {path.name} for {url}: {exc}", file=sys.stderr)
        return None


def cache_counts(text):
    counts = Counter()
    for line in text.splitlines():
        if not line.startswith("sglang:cached_tokens_total{"):
            continue
        source = re.search(r'\bcache_source="([^"]+)"', line)
        if source:
            counts[source[1]] += int(float(line.split("}", 1)[1].split()[0]))
    return counts


def report_cache_hits(before, after):
    if before is None or after is None:
        return
    try:
        hits = cache_counts(after)
        hits.subtract(cache_counts(before))
    except (IndexError, ValueError, OverflowError):
        print("Invalid cache counters. Check the metrics snapshots.", file=sys.stderr)
        return
    if not hits or any(value < 0 for value in hits.values()):
        print("Cache counters missing or reset. Skipping breakdown.", file=sys.stderr)
        return
    # Some servers report only cache_source="total", with no tier information.
    print("Formal cached tokens: " + ", ".join(f"{k}={hits[k]}" for k in sorted(hits)))


def main(log, url):
    before = None
    pending = b""
    reports = 0
    # Forward progress updates even when they use carriage returns without newlines.
    while chunk := sys.stdin.buffer.read1(65536):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        window = pending + chunk
        pending = window[-(len(REPORT_MARKER) - 1) :]
        previous = reports
        reports += window.count(REPORT_MARKER)
        if previous == 0 and reports == 1:
            before = snapshot(url, Path(log + ".before"))
        elif previous == 0 and reports > 1:
            print("Warmup marker arrived too late for a snapshot.", file=sys.stderr)
    if reports == 2:
        after = snapshot(url, Path(log + ".after"))
        report_cache_hits(before, after)


if __name__ == "__main__":
    main(*sys.argv[1:])
