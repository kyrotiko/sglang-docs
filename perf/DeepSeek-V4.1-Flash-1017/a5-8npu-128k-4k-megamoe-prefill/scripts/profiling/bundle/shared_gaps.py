"""Compute simultaneous gaps on a single host without adding per-rank times."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def merge(intervals):
    union = []
    for left, right in sorted(intervals):
        if not union or left > union[-1][1]:
            union.append([left, right])
        else:
            union[-1][1] = max(union[-1][1], right)
    return union


def count_busy(ranks, lo, hi):
    changes = Counter({lo: 0, hi: 0})
    for runs in ranks.values():
        for left, right in runs:
            a, b = max(lo, left), min(hi, right)
            if a < b:
                changes[a] += 1
                changes[b] -= 1
    at = lo
    busy = 0
    elapsed = [0.] * 9
    empty = []
    for t, delta in sorted(changes.items()):
        elapsed[busy] += t - at
        if t > at and not busy:
            empty.append(t - at)
        at = t
        busy += delta
    assert busy == 0 and abs(sum(elapsed) - (hi - lo)) < 0.01
    return dict(common_span_ms=(hi - lo)/1000,
                ms_by_busy_rank_count=[round(x/1000, 3) for x in elapsed],
                all_idle_ms=round(elapsed[0]/1000, 3),
                max_all_idle_us=max(empty,default=0), all_idle_count=len(empty),
                mean_rank_idle_ms=round(sum((8-i)*x for i,x in enumerate(elapsed))/8000,3))


def analyze(root, activity):
    config = json.loads((root / "profile_window.json").read_bytes())
    assert config["all_rank_full_batches"] and config["ranks_completed"] == 8
    steps = list(range(config["start_step"]+1, config["start_step"]+config["steps"]))
    per_step = defaultdict(dict)
    for file in sorted(root.rglob("trace_view.json")):
        records = json.loads(file.read_bytes())
        if isinstance(records, dict):
            records = records["traceEvents"]
        windows = {}
        for event in records:
            if event.get("ph") != "X":
                continue
            m = re.fullmatch(r"step\[EXTEND bs=1 toks=4096 .* forward_id=(\d+)\]", event["name"])
            if m and int(m[1]) in steps:
                windows[int(m[1])] = (float(event["ts"]),float(event["ts"])+float(event["dur"]))
        assert set(windows) == set(steps)
        with file.with_name("kernel_details.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        device, = {int(k["Device_id"]) for k in rows}
        hardware, = {e["pid"] for e in records if e.get("ph") == "M" and e.get("name") == "process_name" and e.get("args",{}).get("name") == "Ascend Hardware"}
        if activity != "kernels":
            hardware_events = [e for e in records if e.get("ph") == "X" and e.get("pid") == hardware]
            if activity == "work":
                hardware_events = [e for e in hardware_events if not any(x in e["args"]["Task Type"] for x in ("NOTIFY", "EVENT"))]
            tasks = [(float(e["ts"]),float(e["dur"])) for e in hardware_events]
        else:
            tasks = [(float(k["Start Time(us)"]),float(k["Duration(us)"])) for k in rows]
        del records
        for step,(begin,end) in windows.items():
            intervals = []
            for a,duration in tasks:
                b = a + duration
                if a < end and b > begin and b > a:
                    intervals.append((max(a,begin),min(b,end)))
            assert device not in per_step[step]
            per_step[step][device] = merge(intervals)
    result = []
    for step,ranks in sorted(per_step.items()):
        assert set(ranks) == set(range(8))
        start = max(r[0][0] for r in ranks.values())
        end = min(r[-1][1] for r in ranks.values())
        assert end > start
        row = count_busy(ranks, start, end)
        # Sensitivity to residual inter-device clock offsets.
        def shift(i):
            shifted = {d:[(a+i*(d-3.5)/3.5,b+i*(d-3.5)/3.5) for a,b in r] for d,r in ranks.items()}
            return count_busy(shifted,start+abs(i),end-abs(i))["all_idle_ms"]
        row.update(forward=step, clock_stress_plus_minus_30us=[shift(-30),shift(30)])
        result.append(row)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--activity", choices=("kernels","work","all-hardware"), default="kernels")
    args=parser.parse_args()
    result=analyze(args.capture,args.activity)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
