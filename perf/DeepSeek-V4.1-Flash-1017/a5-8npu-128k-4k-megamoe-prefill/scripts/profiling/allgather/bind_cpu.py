import os
from collections import Counter
from pathlib import Path

def cpus(rank):
    first = [144, 156, 48, 60, 72, 84, 168, 180][rank]
    return set(range(first, first + 12))

def start_rank(child, rank):
    previous = os.sched_getaffinity(0)
    target = cpus(rank)
    if not target <= previous:
        raise RuntimeError((rank, target, previous))
    try:
        os.sched_setaffinity(0, target)
        child.start()
    finally:
        os.sched_setaffinity(0, previous)

def snapshot(rank):
    main = os.sched_getaffinity(0)
    if os.environ["BENCH_AFFINITY"] == "local12" and main != cpus(rank):
        raise RuntimeError((rank, main, cpus(rank)))
    masks = Counter()
    for task in Path('/proc/self/task').iterdir():
        try:
            line = next(s for s in (task/'status').read_text().splitlines() if s.startswith('Cpus_allowed_list:'))
            masks[line.split()[-1]] += 1
        except FileNotFoundError:
            pass
    return {'rank':rank,'main':sorted(main),'thread_masks':dict(masks)}
