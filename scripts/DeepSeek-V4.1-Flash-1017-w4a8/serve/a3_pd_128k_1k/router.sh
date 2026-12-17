#!/usr/bin/env bash
# Start on the prefill host after both workers report ready.
set -euo pipefail
umask 077
mkdir -p "$HOME/logs"
run=$(mktemp -d "$HOME/logs/serve-a3-pd-router-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Router log: %s/startup.log\n' "$run"
exec > >(tee "$run/startup.log") 2>&1
printf '%s\n' "$$" > "$run/server.pid"
sha256sum "$0"

# Round-robin puts one copy of the shared prefix on each DP rank on both workers.
exec sgl-router \
    --model-id dsv4 \
    --host 127.0.0.1 \
    --port 30000 \
    --worker-urls http://192.168.25.213:30001 http://192.168.25.215:30002 \
    --no-tokenizer \
    --policy power_of_two \
    --decode-policy power_of_two \
    --dp-aware \
    --dp-rank-policy round_robin \
    --decode-dp-rank-policy round_robin \
    --request-timeout-secs 600 \
    --stream-idle-timeout-secs 600 \
    --retry-max-attempts 1
