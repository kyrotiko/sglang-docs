import csv
import json
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

work = Path(sys.argv[1])
root = work / "capture"
steps = (18, 19, 20)
by_step = {step: {} for step in steps}
comms = {step: {} for step in steps}
work_counts = Counter()
helper = runpy.run_path(str(work / "bundle" / "shared_gaps.py"))
merge, count_busy = helper["merge"], helper["count_busy"]


def load(path):
    return json.loads(path.read_bytes())


def interval(event):
    start = float(event["ts"])
    return start, start + float(event["dur"])


def process_id(events, name):
    ids = {e["pid"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name" and e.get("args", {}).get("name") == name}
    if len(ids) != 1:
        raise ValueError(f"Expected one {name} process, got {ids}")
    return ids.pop()


result = load(root / "result.json")
effective = load(root / "effective.json")
assert (result["requests_completed"], result["verify_steps"], effective["speculative_algorithm"]) == (192, 0, None), result
traces = sorted((root / "mindstudio").rglob("trace_view.json"))
assert len(traces) == 8, traces
seen_ranks = set()
for trace in traces:
    info, = trace.parent.parent.glob("profiler_info*.json")
    rank = int(load(info)["rank_id"])
    assert rank not in seen_ranks, rank
    seen_ranks.add(rank)
    with trace.with_name("kernel_details.csv").open(encoding="utf-8-sig", newline="") as file:
        kernel_devices = {int(row["Device_id"]) for row in csv.DictReader(file)}
    assert kernel_devices == {rank}, (rank, kernel_devices)
    data = load(trace)
    events = data["traceEvents"] if isinstance(data, dict) else data
    hardware = process_id(events, "Ascend Hardware")
    communication = next((e["pid"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name" and e.get("args", {}).get("name") == "Communication"), None)
    complete = [e for e in events if e.get("ph") == "X"]
    markers = {}
    for e in complete:
        mark = re.fullmatch(r"p8_megamoe_local12_(18|19|20)", e.get("name", ""))
        if mark:
            step = int(mark[1])
            assert step not in markers, (rank, step)
            markers[step] = interval(e)
    assert set(markers) == set(steps), (rank, markers)
    tasks = []
    for e in complete:
        if e.get("pid") != hardware:
            continue
        task = str(e.get("args", {}).get("Task Type", "")).upper()
        work_counts[task] += 1
        if "NOTIFY" not in task and "EVENT" not in task:
            tasks.append(interval(e))
    mega = load(root / f"mega-{rank}.json")
    assert len(mega) == 40 and all(layer["accepted"] and layer["hits"] == 23 for layer in mega.values()), (rank, mega)
    rows = load(root / f"rank-{rank}.json")["steps"]
    for step, (lo, hi) in markers.items():
        row = rows[step]
        finished, = row["finished"]
        assert (row["new_tokens"], row["cached_tokens"], finished["input_tokens"], finished["output_tokens"], finished["verify_steps"]) == (4096, 126976, 131072, 1, 0), (rank, step, row)
        by_step[step][rank] = merge((max(lo, a), min(hi, b)) for a, b in tasks if max(lo, a) < min(hi, b))
        families = Counter()
        for e in complete:
            if e.get("pid") != communication or not lo <= float(e["ts"]) < hi:
                continue
            match = re.match(r"hcom_(allgather|reducescatter)(?:__|_AicpuKernel_)", e.get("name", ""), re.I)
            if match:
                families[match[1].lower()] += 1
        comms[step][rank] = dict(families)

assert seen_ranks == set(range(8)), seen_ranks
assert work_counts[""] == 0, f"{work_counts['']} device events with no Task Type"
summary = []
for step, ranks in by_step.items():
    assert all(ranks.values()), (step, ranks.keys())
    lo = max(intervals[0][0] for intervals in ranks.values())
    hi = min(intervals[-1][1] for intervals in ranks.values())
    assert hi > lo, (step, lo, hi)
    row = count_busy(ranks, lo, hi)
    row["step"] = step
    row["all_idle_pct"] = 100 * row["all_idle_ms"] / row["common_span_ms"]
    row["mean_rank_idle_pct"] = 100 * row["mean_rank_idle_ms"] / row["common_span_ms"]
    row["rank_idle_ms"] = {rank: round((hi - lo - sum(max(0, min(hi, b) - max(lo, a)) for a, b in runs)) / 1000, 3) for rank, runs in sorted(ranks.items())}
    summary.append(row)
window_ms = sum(r["common_span_ms"] for r in summary)
all_idle_ms = sum(r["all_idle_ms"] for r in summary)
mean_rank_idle_ms = sum(r["mean_rank_idle_ms"] for r in summary)
report = dict(method="Issue #2: intersection of eight device-active spans per step; merge work intervals excluding NOTIFY and EVENT; Device Free is the gap shared by all ranks.", traces=len(traces), matched_rank_steps=len(traces)*len(steps), pre_profile_tokens_per_s_per_card=result["prefill_tokens_per_s_per_npu_all_ranks"], sum_common_span_ms=window_ms, sum_all_idle_ms=all_idle_ms, weighted_all_idle_pct=100*all_idle_ms/window_ms, weighted_mean_rank_idle_pct=100*mean_rank_idle_ms/window_ms, steps=summary, communication_counts=comms, device_task_type_counts=dict(work_counts))
with (work / "device-free.json").open("x", encoding="utf-8") as file:
    json.dump(report, file, indent=2)
    file.write("\n")
print(json.dumps({k:v for k,v in report.items() if k not in ("communication_counts", "device_task_type_counts")}, ensure_ascii=False))
