#!/usr/bin/env bash
set -eo pipefail
umask 077
base=http://127.0.0.1:30015
run=$(ls -dt "$HOME"/logs/serve-a3-c8-dspark-20* | head -1)
pid=$(<"$run/server.pid")
tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'sglang.launch_server.*--port 30015 .*--kv-cache-dtype int8 '
trial=$(mktemp -d "$run/trial-XXXXXX")
log=$(mktemp "$HOME/logs/bench-a3-c8-dspark-smoke-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
exec > >(tee "$log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$trial/exit.code"; printf "exit=%d\n" "$rc"' EXIT
printf 'results=%s log=%s\n' "$trial" "$log"
date -Is; hostname -I; sha256sum "$0"
cp "$0" "$trial/client.sh"
cp "$run"/trial-*/environment.log "$trial/launch.log"
curl --noproxy '*' --fail --max-time 30 -sS "$base/health" > "$trial/health.txt"
curl --noproxy '*' --fail --max-time 60 -sS "$base/server_info" > "$trial/server_info.json"
python3 -u - "$trial" "$base" <<'PY'
import json, pathlib, sys, time, requests
trial = pathlib.Path(sys.argv[1])
base = sys.argv[2]
info = json.loads((trial/'server_info.json').read_text())
print({k: info.get(k) for k in ('model_path', 'served_model_name', 'quantization', 'dtype', 'kv_cache_dtype', 'tp_size', 'ep_size', 'attn_dp_size', 'attention_backend', 'speculative_algorithm', 'speculative_draft_kv_cache_dtype', 'page_size', 'chunked_prefill_size', 'disable_radix_cache', 'cuda_graph_bs_decode', 'max_total_num_tokens')})
assert info['model_path'].endswith('DeepSeek-V4.1-Flash-1017-w4a8')
assert info['quantization'] == 'modelslim' and info['kv_cache_dtype'] == 'int8'
assert info['tp_size'] == info['attn_dp_size'] == 16 and info['speculative_algorithm'] == 'DSPARK'
session = requests.Session()
session.trust_env = False

def send(name, endpoint, body):
    (trial/f'{name}-request.json').write_text(json.dumps(body, ensure_ascii=False))
    start = time.monotonic()
    response = session.post(base+endpoint, json=body, timeout=(5, 240))
    (trial/f'{name}.json').write_bytes(response.content)
    print(name, response.status_code, f'{time.monotonic()-start:.3f}s', response.text[:650])
    response.raise_for_status()
    return response.json()

chat = send('short', '/v1/chat/completions', {'model':'dsv4', 'messages':[{'role':'user','content':'请只输出算式和结果，17乘以23等于多少？'}], 'temperature':0, 'max_tokens':48, 'chat_template_kwargs':{'thinking':False}})
assert chat['choices'][0]['message']['content'].strip()
text = '第一行的编号是 73426。\n' + ''.join(f'第{i}行：今天有阳光，明天有小雨。\n' for i in range(2, 90)) + '问题：第一行的编号是多少？只回答编号。\n答案：'
body = {'text':text, 'routed_dp_rank':0, 'sampling_params':{'temperature':0, 'max_new_tokens':32}}
for label in ('long', 'repeat'):
    result = send(label, '/generate', body)
    meta = result['meta_info']
    print(label, {k:meta.get(k) for k in ('prompt_tokens','completion_tokens','cached_tokens','spec_verify_ct','spec_accept_length','finish_reason')})
    assert result['text'].strip() and meta['prompt_tokens'] > 1024 and meta['completion_tokens'] > 0
    assert meta['finish_reason']['type'] in ('stop', 'length')
print('All three HTTP requests completed')
PY
curl --noproxy '*' --fail --max-time 30 -sS "$base/health" > "$trial/health-after.txt"
date -Is
