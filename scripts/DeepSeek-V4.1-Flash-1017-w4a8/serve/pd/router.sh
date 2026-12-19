#!/usr/bin/env bash
set -euo pipefail

PREFILL_IP="${PREFILL_IP:-192.168.25.214}"
DECODE_IP="${DECODE_IP:-192.168.25.215}"

# Start the router on the benchmark host after both workers are ready.
exec sgl-router \
    --model-id dsv4 \
    --host 127.0.0.1 \
    --port 30000 \
    --worker-urls "http://${PREFILL_IP}:30001" "http://${DECODE_IP}:30002" \
    --no-tokenizer \
    --policy power_of_two \
    --decode-policy power_of_two \
    --dp-aware \
    --dp-rank-policy round_robin \
    --decode-dp-rank-policy round_robin \
    --request-timeout-secs 600 \
    --stream-idle-timeout-secs 600 \
    --retry-max-attempts 1
