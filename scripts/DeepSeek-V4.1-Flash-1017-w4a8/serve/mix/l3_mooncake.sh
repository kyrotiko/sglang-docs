#!/usr/bin/env bash
set -euo pipefail

exec mooncake_master \
    --rpc_address=127.0.0.1 \
    --rpc_port=50051 \
    --metrics_host=127.0.0.1 \
    --metrics_port=39003 \
    --eviction_high_watermark_ratio=0.95
