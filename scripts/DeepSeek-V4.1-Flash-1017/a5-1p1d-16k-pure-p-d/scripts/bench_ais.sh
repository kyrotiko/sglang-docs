#!/usr/bin/env bash
set -euo pipefail

ROLE=${1:?Usage: bash bench_ais.sh prefill|decode|pd-smoke}
case $ROLE in
    prefill) port=30001; HOST_IP=${HOST_IP:-192.168.10.78}; default_output=1 ;;
    decode) port=30002; HOST_IP=${HOST_IP:-127.0.0.1}; default_output=1025 ;;
    pd-smoke) port=30000; HOST_IP=${HOST_IP:-127.0.0.1}; default_output=64 ;;
    *) printf 'Unknown benchmark role: %s\n' "$ROLE" >&2; exit 2 ;;
esac
SCRIPT_DIR=$(dirname "$(realpath "$0")")
STACK_DIR=${STACK_DIR:-$HOME/aisbench}
TOOLS_DIR=${TOOLS_DIR:-$STACK_DIR/tools}
AISBENCH_DIR=${AISBENCH_DIR:-$STACK_DIR/benchmark}
VENV_BIN=${VENV_BIN:-$STACK_DIR/venv/bin}
MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
LOG_ROOT=${LOG_ROOT:-$HOME/perf/DeepSeek-V4.1-Flash-1017/a5-1p1d-16k-pure-p-d}
HOST_PORT=${HOST_PORT:-$port}
IN_LEN=16384
OUT_LEN=${OUT_LEN:-$default_output}
CONCURRENCY=${CONCURRENCY:-32}
DATA_NUM=${DATA_NUM:-$((CONCURRENCY * 6))}
WARMUP_REQUESTS=${WARMUP_REQUESTS:-$CONCURRENCY}
SEED=${SEED:-3863}
SUMMARIZER=${SUMMARIZER:-stable_stage}

if [[ $ROLE == prefill && $OUT_LEN != 1 ]] || (( CONCURRENCY < 1 || DATA_NUM < CONCURRENCY || WARMUP_REQUESTS < 0 )); then
    printf 'Invalid workload for %s. Prefill must sample exactly one token.\n' "$ROLE" >&2
    exit 2
fi
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export PATH="$VENV_BIN:$PATH"
test -x "$VENV_BIN/ais_bench"
exec 9> "$STACK_DIR/aisbench.lock"
flock -w "${BENCH_LOCK_TIMEOUT:-7200}" 9
for expected in \
    "$AISBENCH_DIR:f983fb0052ed2b9e3a75bd96b833f40adc16985c" \
    "$TOOLS_DIR:c8af996bdbcd2e665675c8e3e282671fdb7c95bf"; do
    if [[ $(git -C "${expected%:*}" rev-parse HEAD) != "${expected##*:}" ]]; then
        printf 'Expected checkout %s\n' "$expected" >&2
        exit 1
    fi
done
if [[ -n ${RUN_DIR:-} ]]; then
    mkdir -p "$(dirname "$RUN_DIR")"
    mkdir "$RUN_DIR"
else
    mkdir -p "$LOG_ROOT"
    RUN_DIR=$(mktemp -d "$LOG_ROOT/$ROLE-c$CONCURRENCY.XXXXXX")
fi
RUN_DIR=$(realpath "$RUN_DIR")
DATASETS_DIR=${DATASETS_DIR:-$STACK_DIR/datasets}
DATASET_PATH="$DATASETS_DIR/$(basename "$(dirname "$RUN_DIR")")-$(basename "$RUN_DIR")"
mkdir -p "$DATASETS_DIR"
printf 'AISBench run directory %s\n' "$RUN_DIR"

run_phase() (
    phase=$1 count=$2 cc=$3 output=$4 seed=$5 summarizer=$6
    mkdir "$RUN_DIR/$phase"
    cd "$RUN_DIR/$phase"
    cp "$TOOLS_DIR"/*.py "$TOOLS_DIR/GSM8K.jsonl" .
    python - "$ROLE" "$DATASET_PATH/$phase" "$AISBENCH_DIR" "$MODEL_PATH" "$HOST_IP" "$HOST_PORT" "$summarizer" "$seed" <<'PY'
import sys
from pathlib import Path

role, dataset, work, weights, host, port, summarizer, seed = sys.argv[1:]
settings = {
    "DATASET_PATH": dataset,
    "WORK_PATH": work,
    "MODEL_NAME": "dsv4",
    "MODEL_PATH": weights,
    "HOST_IP": host,
    "HOST_PORT": port,
    "URL": "",
    "API_KEY": "",
    "DEFAULT_PERFORMANCE_TEST": summarizer,
    "OUTPUT_DIR": str(Path.cwd() / "outputs"),
    "POD_INFO": [],
}
Path("config.py").write_text("".join(f"{key} = {value!r}\n" for key, value in settings.items()))
wrapper = Path("aisbench_test.py")
source = wrapper.read_text()
command = "subprocess.run(ais_bench_cmd, shell=True, check=True)"
seed_point = "    args = parse_arguments()\n"
assert command in source and seed_point in source
source = source.replace(command, 'subprocess.run(["bash", "-o", "pipefail", "-c", ais_bench_cmd], check=True)')
source = "import random\n" + source.replace(seed_point, seed_point + f"    random.seed({int(seed)})\n", 1)
wrapper.write_text(source)
api = Path("default_api.py")
template = api.read_text()
assert "retry=2," in template and "ignore_eos=True," in template
template = template.replace("retry=2,", "retry=1,\n        stream=True,")
if role == "decode":
    template = template.replace("ignore_eos=True,", 'ignore_eos=True,\n            bootstrap_host="2.2.2.2",\n            bootstrap_room=0,')
api.write_text(template)
PY
    {
        printf 'AISBench revision '; git -C "$AISBENCH_DIR" rev-parse HEAD
        printf 'Wrapper revision '; git -C "$TOOLS_DIR" rev-parse HEAD
    } | tee command.txt
    cmd=("$VENV_BIN/python" aisbench_test.py --input_len "$IN_LEN" --output_len "$output"
        --data_num "$count" --concurrency "$cc" --request_rate 0 --npu_num 8
        --dataset_type normal --dp 8 --seed "$seed")
    printf 'Command' | tee -a command.txt
    printf ' %q' "${cmd[@]}" | tee -a command.txt
    printf '\n' | tee -a command.txt
    "${cmd[@]}" 2>&1 | tee console.log
)

url="http://$HOST_IP:$HOST_PORT"
# Readiness uses a non-generating check; the smoke/warmup below verifies inference.
readiness_path=/model_info
[[ $ROLE != pd-smoke ]] || readiness_path=/readiness
curl -fsS --max-time 10 "$url$readiness_path" >/dev/null
if (( WARMUP_REQUESTS > 0 )); then
    warm_cc=$CONCURRENCY
    warm_output=$OUT_LEN
    (( WARMUP_REQUESTS >= CONCURRENCY )) || warm_cc=$WARMUP_REQUESTS
    (( warm_output <= 65 )) || warm_output=65
    run_phase warmup "$WARMUP_REQUESTS" "$warm_cc" "$warm_output" "$((SEED - 1))" default_perf
    "$VENV_BIN/python" "$SCRIPT_DIR/validate_ais_run.py" "$RUN_DIR/warmup" "$ROLE" "$WARMUP_REQUESTS" "$warm_output" total
fi
curl -fsS --max-time 30 "$url/metrics" > "$RUN_DIR/metrics-before.txt"
run_phase measured "$DATA_NUM" "$CONCURRENCY" "$OUT_LEN" "$SEED" "$SUMMARIZER"
curl -fsS --max-time 30 "$url/metrics" > "$RUN_DIR/metrics-after.txt"
stage=total
[[ $SUMMARIZER != stable_stage ]] || stage=stable
"$VENV_BIN/python" "$SCRIPT_DIR/validate_ais_run.py" "$RUN_DIR/measured" "$ROLE" "$DATA_NUM" "$OUT_LEN" "$stage" | tee "$RUN_DIR/verification.json"
printf '%s\n' "$(date -u +%FT%TZ)" > "$RUN_DIR/verified.done"
