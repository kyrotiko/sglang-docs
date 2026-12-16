#!/usr/bin/env bash
set -euo pipefail

STACK_DIR=${STACK_DIR:-$HOME/aisbench}
GH_MIRROR=${GH_MIRROR:-https://gh-proxy.org/https://github.com/}
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.huaweicloud.com/repository/pypi/simple/}
export PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT:-10}
export PIP_RETRIES=${PIP_RETRIES:-2}

stage_repo() {
    local repo=$1 dir=$2 revision=$3
    if [[ ! -e $dir ]]; then
        git clone --depth 1 "$GH_MIRROR$repo.git" "$dir"
    fi
    local actual
    actual=$(git -C "$dir" rev-parse HEAD)
    if [[ $actual != "$revision" ]]; then
        printf '%s: expected %s, found %s\n' "$dir" "$revision" "$actual" >&2
        return 1
    fi
}

mkdir -p "$STACK_DIR/datasets"
stage_repo AISBench/benchmark "$STACK_DIR/benchmark" f983fb0052ed2b9e3a75bd96b833f40adc16985c
stage_repo rayn-zzz/aisbench_auto_tools_prefix "$STACK_DIR/tools" c8af996bdbcd2e665675c8e3e282671fdb7c95bf
if [[ ! -e $STACK_DIR/venv ]]; then
    python3 -m venv --system-site-packages "$STACK_DIR/venv"
fi
python=$STACK_DIR/venv/bin/python
"$python" -m pip install --no-cache-dir nltk==3.8
"$python" -m pip install --no-cache-dir -e "$STACK_DIR/benchmark"
"$STACK_DIR/venv/bin/ais_bench" --help
