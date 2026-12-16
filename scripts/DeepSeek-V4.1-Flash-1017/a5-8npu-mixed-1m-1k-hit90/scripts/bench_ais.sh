#!/usr/bin/env bash
set -euo pipefail

BASE=${BASE:-/mnt/pd-1m-20261130}
STACK_DIR=${STACK_DIR:-$HOME/aisbench}
TOOLS_DIR=${TOOLS_DIR:-$STACK_DIR/tools}
AISBENCH_DIR=${AISBENCH_DIR:-$STACK_DIR/benchmark}
VENV_BIN=${VENV_BIN:-$STACK_DIR/venv/bin}
ROUTER_HOST=${ROUTER_HOST:-127.0.0.1}
ROUTER_PORT=${ROUTER_PORT:-30000}
PREFILL_URL=${PREFILL_URL:-http://192.168.10.78:30001}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
IN_LEN=${IN_LEN:-1000000}
OUT_LEN=${OUT_LEN:-1024}
HIT_PCT=${HIT_PCT:-99}
CONCURRENCY=${CONCURRENCY:-8}
DATA_NUM=${DATA_NUM:-$((CONCURRENCY * 4))}
DP=${DP:-8}
NPU_NUM=${NPU_NUM:-16}
SEED=${SEED:-1}
export PREFIX_SEED=${PREFIX_SEED:-1}
REQUEST_RATE=${REQUEST_RATE:-0}
SUMMARIZER=${SUMMARIZER:-default_perf}
RUN_DIR=${RUN_DIR:-$BASE/runs/$(date -u +%Y%m%dT%H%M%S)-c$CONCURRENCY}
DATASETS_DIR=${DATASETS_DIR:-$STACK_DIR/datasets}
DATASET_PATH=${DATASET_PATH:-$DATASETS_DIR/$(basename "$RUN_DIR")}

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export PATH="$VENV_BIN:$PATH"
test -x "$VENV_BIN/ais_bench"
exec 9> "$BASE/aisbench.lock"
flock -w "${BENCH_LOCK_TIMEOUT:-7200}" 9
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
cp "$TOOLS_DIR"/*.py "$TOOLS_DIR/GSM8K.jsonl" "$RUN_DIR/"
BENCH_SCRIPTS=$(dirname "$(realpath "$0")")
cp "$BENCH_SCRIPTS/sglang_prefix_metrics.py" "$RUN_DIR/cal_prefix_hit_rate.py"
cd "$RUN_DIR"

# The upstream wrapper builds this pipeline in a POSIX shell. Preserve the AISBench exit code.
python - 'aisbench_test.py' <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
original = 'subprocess.run(ais_bench_cmd, shell=True, check=True)'
replacement = 'subprocess.run(["bash", "-o", "pipefail", "-c", ais_bench_cmd], check=True)'
assert original in source
source = source.replace(original, replacement)
source = "import os\nimport random\n" + source.replace(
    "    args = parse_arguments()\n",
    '    args = parse_arguments()\n    random.seed(int(os.environ["PREFIX_SEED"]))\n',
    1,
)
path.write_text(source, encoding="utf-8")
api = Path("default_api.py")
template = api.read_text(encoding="utf-8")
api.write_text(template.replace("retry=2,", "retry=1,\n        stream=True,"), encoding="utf-8")
PY

python - "$RUN_DIR" "$DATASET_PATH" "$AISBENCH_DIR" "$MODEL_PATH" "$ROUTER_HOST" "$ROUTER_PORT" "$SUMMARIZER" "${PREFILL_URL#http://}" <<'PY'
import sys
from pathlib import Path

run, dataset, work, model_path, router, port, summarizer, prefill = sys.argv[1:]
config = {
    "DATASET_PATH": dataset,
    "WORK_PATH": work,
    "MODEL_NAME": "dsv4",
    "MODEL_PATH": model_path,
    "HOST_IP": router,
    "HOST_PORT": port,
    "URL": "",
    "API_KEY": "",
    "DEFAULT_PERFORMANCE_TEST": summarizer,
    "OUTPUT_DIR": f"{run}/outputs",
    "POD_INFO": [prefill],
}
Path("config.py").write_text("".join(f"{k} = {v!r}\n" for k, v in config.items()), encoding="utf-8")
PY

{
    printf 'AISBench revision '; git -C "$AISBENCH_DIR" rev-parse HEAD
    printf 'Wrapper revision '; git -C "$TOOLS_DIR" rev-parse HEAD
    printf 'Command'
} | tee command.txt
cmd=("$VENV_BIN/python" aisbench_test.py --input_len "$IN_LEN" --output_len "$OUT_LEN"
    --data_num "$DATA_NUM" --concurrency "$CONCURRENCY" --request_rate "$REQUEST_RATE"
    --npu_num "$NPU_NUM" --dataset_type prefix_cache --repeat_rate "$HIT_PCT%" --prefix_num 1
    --prefix_test --dp "$DP" --seed "$SEED")
printf ' %q' "${cmd[@]}" | tee -a command.txt
printf '\n' | tee -a command.txt
"${cmd[@]}" 2>&1 | tee console.log
python "$BENCH_SCRIPTS/validate_ais_run.py" "$RUN_DIR" --requests "$DATA_NUM" \
    --input-tokens "$IN_LEN" --output-tokens "$OUT_LEN" --hit-pct "$HIT_PCT" | tee verification.json
printf '%s\n' "$(date -u +%FT%TZ)" > verified.done
