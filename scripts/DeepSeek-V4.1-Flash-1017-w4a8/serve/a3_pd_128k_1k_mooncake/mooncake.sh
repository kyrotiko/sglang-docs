#!/usr/bin/env bash
# Start on 213 before prefill. This host-local store is separate from PD KV transfer.
set -euo pipefail
umask 077
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a3-pd-l3-master-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Mooncake log: %s/startup.log\n' "$run"
exec > >(tee "$run/startup.log") 2>&1
printf '%s\n' "$$" > "$run/server.pid"
sha256sum "$0"

exec mooncake_master \
    --rpc_address=127.0.0.1 \
    --rpc_port=50051 \
    --metrics_host=127.0.0.1 \
    --metrics_port=39003 \
    --eviction_high_watermark_ratio=0.95
