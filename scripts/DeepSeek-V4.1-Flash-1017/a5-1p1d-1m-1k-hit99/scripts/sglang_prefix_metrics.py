import json
import re
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone


METRIC = "sglang:prefill_effective_tokens_total"
LINE = re.compile(rf"^{re.escape(METRIC)}\{{([^}}]+)\}}\s+(\S+)")
LABEL = re.compile(r'(\w+)="([^"]*)"')


def _snapshot(host, port):
    with urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=30) as response:
        text = response.read().decode()
    per_rank = defaultdict(lambda: {"input": 0, "device_hit": 0, "host_hit": 0, "storage_hit": 0})
    for line in text.splitlines():
        match = LINE.match(line)
        if match is None:
            continue
        labels = dict(LABEL.findall(match[1]))
        rank = labels.get("dp_rank", labels.get("engine", "all"))
        per_rank[rank][labels["mode"]] += int(float(match[2]))
    return dict(per_rank)


def get_prefix_queries_total(ip_address, port):
    ranks = _snapshot(host=ip_address, port=port)
    return {0: sum(sum(rank.values()) for rank in ranks.values())}, {0: 0}


def get_prefix_hits_total(ip_address, port):
    ranks = _snapshot(host=ip_address, port=port)
    with open("prefill-cache-snapshots.jsonl", "a", encoding="utf-8") as output:
        print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "ranks": ranks}), file=output)
    device_hits = sum(rank["device_hit"] for rank in ranks.values())
    external_hits = sum(rank["host_hit"] + rank["storage_hit"] for rank in ranks.values())
    return {0: device_hits}, {0: external_hits}
