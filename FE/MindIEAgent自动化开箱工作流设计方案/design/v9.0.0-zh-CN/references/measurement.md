# 测量脚本

服务加载期间，在 `$LOCAL_TRIAL/scripts/<full-model-name>/` 下准备脚本的本地副本。用 `bash -n` 检查。使用前，对照正在运行的服务核实设置。只有获得算力使用授权且通过[服务检查](adaptation.md#s3-验收与基线)后才能运行。[仅传送执行所需的输入](state-templates.md#产物传输)。各变体分开保存，并在本地保留实际命令、日志、产出进程的退出码、原生报告和门禁证据。

## AISBench

将[纯 P](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/assets/bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) 和[纯 D](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/assets/bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh) 脚本复制到 `bench/`。确保 `AISBENCH` 和 `tools/config.py` 的设置与 `/server_info` 的实际返回值一致。共用同一份工具工作副本的客户端必须串行运行。将 `--npu_num` 设为物理封装数，将 D 侧的 `--dp` 设为需预热的前缀缓存副本数。用 Bash 分别运行两个脚本。按[测量约定](gates.md#调优检查s3s5)判定有效性并评分。诊断时单独使用[原生性能分析](performance-tuning.md#原生性能采集)。

P、D 两侧各自保留独立的启动和压测脚本副本。例如，P 用例使用 `serve/mix/serve_p.sh`，D 用例使用 `serve/mix/serve_d.sh`。启动脚本相同时只链接一次。在每份压测脚本副本中设置 `CONCURRENCY` 和 `REQUESTS`，分别对应 `--concurrency` 和 `--data_num`。请求数至少要达到预期并发数。对照该侧服务核对端点、设备数、预热和缓存设置。保持示例脚本不变，按实际设置为每份试验副本命名。

两个用例都使用 `tools/GSM8K.jsonl`。保留各对比组的 JSONL 和 SHA256。`normal` 可能复用已有文件，因此重复运行 P 时使用 `--dataset <frozen-jsonl>`。预热输入与正式输入分开。核实 P 侧复用率低。D 侧启用前缀复用，并保留 `--prefix_test`、`--prefix_seed 42` 和 `--repeat_rate 100%`。D 侧读取第二份报告。

运行 P 时，在本地准备 D 的设置。运行 D 时，审查协调端已有的 P 侧证据。整个正式计时期间，服务所在主机上不得运行争用资源的作业、复制大量数据或执行高负载分析。

### 预热与计时审计

1. 在计时窗口外，仅预热各 rank 尚未覆盖的分块、批次形状和图档位。P 侧另用前缀不同的 AISBench 输入。D 侧按需覆盖持续解码，并保留原生前缀预热。等编译完成。保持性能分析和调试钩子关闭。
2. 保存正式输出目录、退出码和各 rank 的服务日志范围。使用同一时钟基准，核对从首个正式请求发出到最后一个请求完成这段时间内的编译和性能分析事件。若时钟不同，用服务日志中的起止位置界定客户端运行的全过程。若有事件与这个更宽的区间重叠，必须先查清并处理，才能采信结果。
3. 将计时窗口、证据来源、编译和性能分析事件次数（包括零次）、成功数、长度和缓存复用情况发给 PM。在按计划停服或更改配置前，PM 核对[计时规则](gates.md#调优检查s3s5)，负责人标出[仍需进行的对比](performance-tuning.md#结束对某个候选的评估前)。证据不全时先补齐。若窗口无效，保留该窗口，修复问题后在新试验中重测该侧。另一侧的结果只有在仍然有效时才保留。

采用已部署的 AISBench 对事件的定义。如果流式请求先记录请求开始时间，随后记录各次 token 送达的时间戳，即使多个分块合并，也使用**最后一次**送达的时间戳。从结果中读取生成的 token 数。时间戳数量可能与之不同。核对单位，并与原生百分位数和耗时对照。若有矛盾，先查明原因再对候选排序。

P 侧重试时，检查已固定的提示词是否已被缓存。仅当复用率明显偏高时，才采取措施恢复低复用率。获得授权后，待本方负责的服务处理完所有在途请求，再用受支持的方式清空请求缓存，必要时也可用相同配置重新启动服务。重新检查服务就绪情况和预热情况。保持已固定的输入和编译缓存完整。

### 可选的稳态汇总

将 `AISBENCH` 设为与 E0 相同的压测根目录绝对路径，将 `out` 设为正式输出目录的绝对路径。保留 `total`，不再发送请求。先核对实际的子目录名和配置名。若缺少必需文件，记录无法生成稳态汇总。

```bash
set -euo pipefail
cd "${AISBENCH:?}/tools"
folder=performances/vllm-api-stream-chat
mkdir "${out:?}/stable" && mkdir -p "$out/stable/$folder" &&
    cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/" &&
    "$AISBENCH/bin/ais_bench" --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
        --mode perf_viz --summarizer stable_stage --work-dir "$out" --reuse stable \
        2>&1 | tee "$out/stable/summary.log"
```

## S6 评测

对每条不同的最终推理路径，都要在停止对应服务前运行[评测脚本 eval_gpqa.sh](https://github.com/kyrotiko/sglang/blob/90378f2f8fe26332efb956720c77e2500133fe66/.agents/skills/npu-model-bringup/assets/eval/eval_gpqa.sh)。脚本位于 `eval/` 下，使用 [E0 选定的运行环境](environment.md#准确率评测准备)。使用原始完整回执中的 `evidence.accuracy`。核验版本、可执行文件、数据集目录和摘要值。若仅 AISBench 设置不同，P、D 两侧都链接到同一份已核验的 G2 结果。EvalScope 设置与 AISBench 并发数相互独立。

对于 `container`，使用已核验的容器、其中安装的 EvalScope 和服务的回环端点。完整回执保留在协调端。在协调端根据已核验的原始回执仅生成以下运行时输入，将其传到评测脚本所在目录并核对摘要值。

```bash
python3 -I -B - "$RUN/E0_RESULT.json" "$LOCAL_TRIAL/accuracy-input.json" <<'PY'
import json, sys
from pathlib import Path

r = json.loads(Path(sys.argv[1]).read_bytes())
e = r["evidence"]
a = e["accuracy"]
if r["status"] != "ok" or r["phase"] != "all" or a["runtime"] != "container":
    sys.exit("Expected a verified container evaluation binding")
fields = ("runtime", "container_id", "version", "cli", "dataset", "dataset_dir", "sha256", "samples")
inputs = {"container": {"id": e["container"]["id"]}, "accuracy": {k: a[k] for k in fields}}
with Path(sys.argv[2]).open("x", encoding="utf-8") as stream:
    json.dump({"phase": r["phase"], "status": r["status"], "evidence": inputs}, stream)
PY
```

对于 `coordinator`，使用本地原始回执和私有的 `accuracy/venv`。若服务在远端，使用获批的 SSH 隧道，参数为 `-N -o ExitOnForwardFailure=yes -L 127.0.0.1:<local-port>:127.0.0.1:<service-port>`。结束后只关闭这条隧道。

设置 `RUNTIME`、`ROOT`（`dataset_dir` 的父目录）、`RECEIPT`、`MODEL`（实际提供服务的模型 ID）和 `API_URL`（已核验的服务回环地址或隧道地址）。示例中的模型名是占位符。运行 `bash eval/eval_gpqa.sh` 前核对 [G2 标准](gates.md#g2-gpqa-diamond-准确率)。保存退出码和本次新生成的输出路径。结果必须是 `G2=pass` 且退出码为 0，或 `G2=fail` 且退出码为 10。判定缺失或相互矛盾时，结果无效。原生报告、预测、评审记录和生效设置均须保密。
