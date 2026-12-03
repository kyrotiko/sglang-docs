#!/usr/bin/env bash
set -eo pipefail
usage='Usage: bash run.sh {4k|4k-repeat} --model PATH {--check|--plan|--out NEW_RESULT_DIR}'
case "${1:-}" in
    4k) entry=run-p27-uniform-meta.sh ;;
    4k-repeat) entry=run-p27-meta-holdout.sh ;;
    *) printf '%s\n' "$usage" >&2; exit 2 ;;
esac
shift
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
export SGLANG_SRC="$root/src" VENDOR_DIR="$root/vendor-p27-front-tail"
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$root/cannbot-cache}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64:$root/host-deps/lib:$site/torch/lib:$site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec bash "$root/pure-allgather/$entry" --affinity local12 "$@"
