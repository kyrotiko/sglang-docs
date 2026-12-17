#!/usr/bin/env bash
# 单机功能对照：保留 CP8、DP2、MegaMoE 和 Mooncake 容量；关闭 DP LM Head，L3 走 TCP。
# TCP 与 MemFabric device_sdma 的传输代价不同，不能作为原配置的性能基线。
set -euo pipefail
cd -- "$(dirname -- "$0")"
launch=$(python3 - <<'PY'
from pathlib import Path

recipe = Path('serve_a3_cp8_megamoe_mooncake.sh')
script = recipe.read_text()
changes = [
    ('ENABLE_DP_LM_HEAD=1', 'ENABLE_DP_LM_HEAD=0'),
    ('export MF_PROTOCOL=device_sdma', 'unset MF_PROTOCOL'),
    ('export MF_STORE_PROTOCOL=device_sdma', 'unset MF_STORE_PROTOCOL'),
    ("'memfabric': {'enable': True}", "'memfabric': {'enable': False}"),
    ("'tcp': {'enable': False}", "'tcp': {'enable': True}"),
    ("'transports': ['memfabric']", "'transports': ['tcp']"),
    ("'protocol': 'ascend'", "'protocol': 'tcp'"),
    ('protocol=ascend (TENT/MemFabric)', 'protocol=tcp (TENT)'),
    ('TENT/MemFabric device_sdma', 'TENT/TCP'),
]
for old, new in changes:
    if script.count(old) != 1:
        raise SystemExit(f'{recipe}: expected exactly one occurrence of {old!r}')
    script = script.replace(old, new)
print(script, end='')
PY
)
exec bash <(printf '%s\n' "$launch")
