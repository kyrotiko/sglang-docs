# 在 A3 上复测性能与精度

[总览](../README.md) · [脚本目录](../../../scripts/README.md) · [实测结果与版本](results.md)

**切换精度只改服务端。** BF16 和 INT8 使用相同的客户端。比较时固定框架、算子包、权重和服务参数，每一轮单独起服务，性能和精度分开跑。以下命令在容器内执行。

## 1. 先核对版本

使用 A3 单机 8 张物理卡、16 个逻辑设备和 `DeepSeek-V4.1-Flash-1017-w4a8` 权重。核对卡占用、容器、镜像和端口。框架需包含 [SGLang #61166](https://github.com/sgl-project/sglang/pull/61166)，配套完整 wheel 需包含 [Kernel #1295](https://github.com/sgl-project/sgl-kernel-npu/pull/1295)。

[serve_c8.sh](../../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh) 顶部保留当时的默认路径。换机时用 `REPO` 指向实际框架检出，用 `KERNEL_BUILD` 指向解包目录，其下应有 `python/sgl_kernel_npu/_build_manifest.json`。核对 `git rev-parse HEAD`、本地修改、`sglang.__file__` 和 `sgl_kernel_npu.__file__`，确保进程加载了对应版本。

<details>
<summary>需要重编算子时，使用 Kernel 仓自带的构建和测试入口</summary>

在专用于编译本版的 Kernel 仓根目录执行。确认 `output/` 中只有本次生成的一个 wheel，使用新目录解包。后续在同一终端启动服务，或在服务终端导出相同的 `KERNEL_BUILD`。

```bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
export XDG_CACHE_HOME="$HOME/.cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch"
export CANNBOTDSL_CACHE_DIR="$XDG_CACHE_HOME/cannbotdsl"
python3 setup.py --arch-version 2201 --artifact wheel --third-party-workers 2 --overlap-native -j 24
wheels=(output/sgl_kernel_npu-*.whl)
[[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]]
mkdir -p "$HOME/logs"
KERNEL_BUILD=$(mktemp -d "$HOME/logs/build-a3-kernel-$(date +%Y%m%d-%H%M%S)-XXXXXX")
export KERNEL_BUILD
printf 'KERNEL_BUILD=%s\n' "$KERNEL_BUILD"
sha256sum "${wheels[0]}" | tee "$KERNEL_BUILD/wheel.sha256"
python3 -I -m zipfile -e "${wheels[0]}" "$KERNEL_BUILD/python"
test -f "$KERNEL_BUILD/python/sgl_kernel_npu/_build_manifest.json"
```

单卡设备测试需要空闲 A3。在同一 Kernel 仓执行。

```bash
PYTHONPATH="$KERNEL_BUILD/python${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q \
    --enable-perf=false --skip-acc-check=false --impl=auto --impl-ref=torch_native \
    -o addopts='' tests/python/operators/indexer/test_quant_lightning_indexer{,_metadata}.py \
    tests/python/operators/attention/test_a3_int8_csa.py
```

</details>

## 2. 启动服务

从 `sglang-docs/scripts/DeepSeek-V4.1-Flash-1017-w4a8/` 执行。每次只选一条，前台运行，切换前按 Ctrl+C 并等端口释放。四组都使用同一个入口，避免换到不同源码的 `serve.sh`。

| 主 KV / 索引 K | 命令 |
| --- | --- |
| BF16 / BF16 | `MAIN_KV=bfloat16 INDEX_K=bfloat16 bash serve/mix/serve_c8.sh` |
| INT8 / BF16 | `MAIN_KV=int8 INDEX_K=bfloat16 bash serve/mix/serve_c8.sh` |
| BF16 / INT8 | `MAIN_KV=bfloat16 INDEX_K=int8 bash serve/mix/serve_c8.sh` |
| INT8 / INT8 | `MAIN_KV=int8 INDEX_K=int8 bash serve/mix/serve_c8.sh` |

另开客户端终端，进入相同模型目录，运行 `curl --noproxy '*' -fsS http://127.0.0.1:30000/server_info`。核对模型、TP/EP/注意力 DP 均为 16、页长 128、DSpark 草稿 BF16 和两个缓存开关。`INDEX_K=bfloat16` 会省略索引选项，此时 `indexer_kv_cache_dtype` 为 `null`。启动日志中的 `bytes_per_full_token` 可与[四组测量](results.md#matrix)交叉核对。

<a id="perf"></a>
## 3. 性能用 AISBench

检查 `$HOME/aisbench/tools/config.py` 的服务名 `dsv4`、地址 `127.0.0.1`、端口 `30000`、模型和数据路径。确保无人同时使用该工具目录，再运行[通用并发 32 脚本](../../../scripts/DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_1k_r90_p1_cc32_rr0_n160.sh)。

```bash
bash bench/bench_128k_1k_r90_p1_cc32_rr0_n160.sh
```

脚本调用 `aisbench_test.py`，保留 `--prefix_test`、单前缀、90% 重复率、131072 输入、1024 输出、并发 32、不限速、160 条正式请求。日志在 `$HOME/logs/`。第二个 `aisbench.log copied to` 指向正式目录。`total` 保留全程结果，`stable/summary.log` 来自同轮记录的 `stable_stage`，不会再次发压。单物理卡输入吞吐按总量除以 8。

**相同规格不保证相同语料。** 12 月 24 日配对试验固定了前缀样本 ID 43。通用脚本让 AISBench 自行选前缀，`--seed 1` 不能保证抽到同一条。严格对照时按 `data_id` 比较两轮 `gsm8k_details.jsonl` 的 `input`、生成长度和正式命中率，输入不一致时不要当作逐条配对结果。

<a id="gpqa"></a>
## 4. 精度用 EvalScope

使用 EvalScope 1.16.0 和已缓存的 GPQA Diamond 全量题集。评测端单独开启 Thinking，`--seed` 是评测任务种子。命令不包含任何缓存精度参数。

```bash
mkdir -p "$HOME/logs"
work=$(mktemp -d "$HOME/logs/eval-gpqa-$(date +%Y%m%d-%H%M%S)-XXXXXX")
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export MODELSCOPE_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
evalscope eval \
    --model dsv4 \
    --api-url http://127.0.0.1:30000/v1 \
    --api-key EMPTY \
    --eval-type openai_api \
    --datasets gpqa_diamond \
    --repeats 1 \
    --seed 42 \
    --eval-batch-size 96 \
    --work-dir "$work" \
    --generation-config '{"temperature":1.0,"top_p":1.0,"max_tokens":131072,"timeout":7200,"stream":true,"retries":1,"extra_body":{"chat_template_kwargs":{"thinking":true}}}'
```

查看 `$work/<时间戳>/reports/dsv4/gpqa_diamond.json`。先确认 `execution_summary` 为 198 题全部成功、无错误，再读 `accuracy/mean`。按题检查 `predictions` 和 `reviews` 时，输入对齐应排除最后一条模型生成的回答，并单独核对截断。评测耗时受生成长度影响，性能比较用上一节的 AISBench 数据。
