"""Map benchmark ranks to local CPUs and set masks before worker spawn."""
from collections import Counter
import os
from pathlib import Path
import re
import sys

RANK_COUNT = 8
CPUS_PER_RANK = 12
CPU_LIST = re.compile(r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*")


def parse_cpu_list(value):
    if not CPU_LIST.fullmatch(value):
        raise ValueError(f"Invalid Linux CPU list: {value!r}")
    cpus = set()
    for item in value.split(","):
        first, _, last = item.partition("-")
        low, high = int(first), int(last or first)
        if high < low:
            raise ValueError(f"Reversed CPU range: {item}")
        cpus.update(range(low, high + 1))
    return cpus


def format_cpu_list(cpus):
    ranges = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(low) if low == high else f"{low}-{high}" for low, high in ranges)


def read_topology(text):
    local = {}
    for line in text.splitlines():
        match = re.match(r"^\s*NPU(\d+)\s+.*\s([0-9,-]+)\s*$", line)
        if match:
            local[int(match[1])] = parse_cpu_list(match[2])
    return local


def choose_cpus(topology, allowed):
    local = read_topology(topology)
    missing = set(range(RANK_COUNT)) - local.keys()
    if missing:
        raise ValueError(f"NPU topology has no CPU Affinity for devices {sorted(missing)}. Use a driver/container that exposes CPU Affinity.")
    pools = [local[rank] & allowed for rank in range(RANK_COUNT)]
    assignments = [set() for _ in range(RANK_COUNT)]
    used = set()
    for rank in sorted(range(RANK_COUNT), key=lambda rank: (len(pools[rank]), rank)):
        assignments[rank] = set(sorted(pools[rank] - used)[:CPUS_PER_RANK])
        if len(assignments[rank]) != CPUS_PER_RANK:
            raise ValueError(f"NPU {rank} needs 12 available local CPUs. Check the container cpuset.")
        used.update(assignments[rank])
    return assignments


def cpus(rank):
    return parse_cpu_list(os.environ["P8_CPU_LAYOUT"].split(";")[rank])


def start_rank(child, rank):
    previous = os.sched_getaffinity(0)
    target = cpus(rank)
    if len(target) != CPUS_PER_RANK or not target <= previous:
        raise ValueError(f"Rank {rank} needs 12 CPUs within the parent mask, got {format_cpu_list(target)}.")
    try:
        os.sched_setaffinity(0, target)
        child.start()
    finally:
        os.sched_setaffinity(0, previous)


def snapshot(rank):
    main = os.sched_getaffinity(0)
    if main != cpus(rank):
        raise RuntimeError(f"Rank {rank} got CPU affinity {format_cpu_list(main)}.")
    masks = Counter()
    for task in Path("/proc/self/task").iterdir():
        try:
            line = next(s for s in (task / "status").read_text().splitlines() if s.startswith("Cpus_allowed_list:"))
            masks[line.split()[-1]] += 1
        except FileNotFoundError:
            continue
    return {"rank": rank, "main": sorted(main), "thread_masks": dict(masks)}


if __name__ == "__main__":
    try:
        assignments = choose_cpus(sys.stdin.read(), os.sched_getaffinity(0))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    print(";".join(format_cpu_list(cpus) for cpus in assignments))
