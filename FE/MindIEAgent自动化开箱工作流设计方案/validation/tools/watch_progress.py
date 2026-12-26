"""Flag repeated worker output without a new trial receipt. Never control jobs."""

import argparse
import hashlib
import json
import sys
from collections import Counter, deque
from pathlib import Path

# Keep enough history to recognize scans repeated after context compaction.
HISTORY = 128
WINDOW = 24


def fingerprint(output):
    # Ignore blank lines and short boilerplate; keep no source or log text.
    return {hash(line.strip()) for line in output[:65536].splitlines() if len(line.strip()) >= 32}


def receipts(paths):
    signatures = []
    for path in paths:
        try:
            with path.open("rb") as file:
                signatures.append(hashlib.file_digest(file, "sha256").digest())
        except FileNotFoundError:
            signatures.append(None)
    return signatures


def command_output(event):
    if event.get("type") == "item.completed":
        item = event.get("item", {})
        if item.get("type") == "command_execution":
            return item.get("aggregated_output") or ""
    if event.get("type") == "response_item":
        item = event.get("payload", {})
        if item.get("type") == "function_call_output" and isinstance(item.get("output"), str):
            return item["output"]
    return None


def alerts(events, evidence):
    previous = receipts(evidence)
    history = deque()
    seen = Counter()
    repeated = deque(maxlen=WINDOW)
    warned = False
    completed = 0
    for event in events:
        output = command_output(event)
        if output is None:
            continue
        completed += 1
        current = receipts(evidence)
        if current != previous:
            previous = current
            history.clear()
            seen.clear()
            repeated.clear()
            warned = False
        lines = fingerprint(output)
        overlap = sum(line in seen for line in lines)
        repeated.append(len(lines) >= 8 and overlap * 2 >= len(lines))
        if len(history) == HISTORY:
            for line in history.popleft():
                seen[line] -= 1
                if not seen[line]:
                    del seen[line]
        history.append(lines)
        seen.update(lines)
        if not warned and len(repeated) == WINDOW and sum(repeated) >= WINDOW // 2:
            warned = True
            yield {
                "event": "review_progress",
                "command": completed,
                "repeated_outputs": sum(repeated),
                "window": WINDOW,
                "action": "Reconcile the job first. If idle, run the next independent check or hand off a minimal reproducer.",
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt",
        type=Path,
        action="append",
        default=[],
        help="Small local trial receipt to watch; repeat for multiple files",
    )
    args = parser.parse_args()
    events = (json.loads(line) for line in sys.stdin if line.strip())
    for alert in alerts(events, args.receipt):
        print(json.dumps(alert), flush=True)


if __name__ == "__main__":
    main()
