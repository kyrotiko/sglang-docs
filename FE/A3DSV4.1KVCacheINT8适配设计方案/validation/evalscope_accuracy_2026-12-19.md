# 全量精度：AIME 2026 与 GPQA Diamond（2026-12-19）

[返回总览](../README.md) · [复测配置与客户端](reproduction.md) · [显存计算](../design/memory_budget.md) · [功能回归](a3_e2e_result_2026-12-19.md)

**本页固定 DSpark 开启，对照主 KV 精度。** 两台机器均使用 `48cc843e34` 加同一份 HCCL 预热补丁，镜像均为 `cann9.2.0-a3-B069.post5`。结果来自 EvalScope 1.16.0 原生报告。

时间使用容器内 UTC。下文的机器尾号代表不同的 A3 主机，未特别注明的实机目录均相对 `yy_test` 的 `$HOME/logs/`。

## 1. 评测定义

**问题：** 使用相同 W4A8 权重、同一份代码和同样的 DSpark 配置，仅改变目标主 KV 精度，观察答案正确率。基线不是未量化权重，也不是另一套 Ascend 优化脚本。

| 参数 | BF16 组（213） | C8 组（214） |
| --- | --- | --- |
| 主 KV 参数 | `--kv-cache-dtype bfloat16` | `--kv-cache-dtype int8` |
| 其余启动参数 | 同[五档图实测配置](a3_e2e_result_2026-12-19.md)，DSpark 开启、草稿 BF16、块大小 5 | 同左 |
| 推理与采样 | `dsv4`，Thinking 开启，`temperature=1.0`、`top_p=1.0`、`max_tokens=131072` | 同左 |
| AIME 2026 | `aime26`，`evalscope/aime26`，test，30 题 × 8 次，并发 64 | 同左 |
| GPQA Diamond | `gpqa_diamond`，`AI-ModelScope/gpqa_diamond`，train，198 题 × 1 次，并发 32 | 同左 |
| 任务控制 | 两个任务并行，`seed=42`，无 `limit`，流式，超时 7200 秒，重试参数 1 | 同左 |

`seed=42` 是任务种子，没有对每次生成都指定相同的 `generation_config.seed`。逐题核对输入内容哈希、评测索引、`group_id` 和 `generation_index`，两组同题同顺序，AIME 每题恰好 8 个独立的生成记录。使用 EvalScope 原生 `accuracy / mean`，**不是 8 次中答对 1 次就算该题正确的 Pass@8**。先前每套数据各跑 1 题的连通性验证不计入本表。

## 2. 正式结果

| 数据集 | 213 BF16 | 214 INT8 | C8 相对 BF16 |
| --- | ---: | ---: | ---: |
| AIME 2026 | 233/240，**97.08%** | 231/240，**96.25%** | −2 次，**−0.83 个百分点** |
| GPQA Diamond | 182/198，**91.92%** | 176/198，**88.89%** | −6 题，**−3.03 个百分点** |

两组各 438 份预测和 438 份判分，合计 **876 次执行，0 个执行错误**。所有样本均记录到思考 token。两套题难度和重复次数不同，不将它们合并成一个总准确率。

| 数据集 / 主 KV | 平均输出 token | 最长输出 token | 正常结束 | 达到上限 | 任务耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIME26 / BF16 | 11497.6 | 131072 | 239 | 1 | 4187.95 秒 |
| AIME26 / INT8 | 11856.5 | 114795 | 240 | 0 | 4079.90 秒 |
| GPQA / BF16 | 8517.9 | 90319 | 198 | 0 | 3440.42 秒 |
| GPQA / INT8 | 8463.3 | 84332 | 198 | 0 | 4000.71 秒 |

`max_tokens` 是单条请求的输出上限，包含思考和最终答案，不是输入长度。BF16 的 AIME `index=119` 实际到达此上限，`stop_reason=max_tokens`，EvalScope 判错，保留在分母中。其他 875 条均为 `stop`。由于同机两项评测同时运行，总墙钟时间约 70 分钟，不能把四列耗时直接相加或据此声称推理加速。

## 3. 差异定位

以下是本轮 **EvalScope 从 0 开始的 `sample_score.group_id`**，不是试卷原题号。用各自 `reviews/dsv4/*_default.jsonl` 查判分，按 `index` 关联 `predictions`；并发导致写出顺序不固定，不能按行号对齐。

**AIME26：** 25 题两组均为 8/8。下面五题解释其余差异。按每题答对次数，C8 有 1 题提高、3 题下降、26 题持平。

| group_id | BF16 答对次数 | C8 答对次数 | 备注 |
| ---: | ---: | ---: | --- |
| 3 | 7 | 7 | 两组各错 1 次 |
| 8 | 8 | 7 | C8 少 1 次 |
| 9 | 6 | 7 | C8 多 1 次 |
| 14 | 4 | 3 | BF16 第 8 次生成（`generation_index=7`）达到输出上限 |
| 29 | 8 | 7 | C8 少 1 次 |

**GPQA Diamond：** 两组都答对 173 题，都答错 13 题。下列 12 题结果不同，建议复查时直接从这些记录入手。

| 结果 | 数量 | group_id |
| --- | ---: | --- |
| BF16 对、C8 错 | 9 | `29, 71, 88, 89, 99, 113, 118, 129, 130` |
| BF16 错、C8 对 | 3 | `12, 75, 115` |

**解释限制：** GPQA 每题只生成一次，使用非零温度，机器与精度分组也没有交换。本轮测得净差 6 题，不能据此认定所有差异都来自 INT8。复查 12 题是为了定位原因；重新估计整体精度仍应使用全量 198 题，而不是只算这 12 题。

## 4. 显存与运行稳定性

| DP0 日志项 | BF16 | C8 | 如何理解 |
| --- | ---: | ---: | --- |
| `bytes_per_full_token` | 34022.40 | 18894.40 | 每个完整 token 的可变缓存预算，推导见[容量推导](../design/memory_budget.md) |
| 规划时的 `available_bytes` | 5.72 GB | 5.72 GB | 同一静态预算口径，不是建图后余量 |
| 规划器输出 `full_token` | 180096 | 324736 | 应用用户上限前的候选容量，不是实际分配或最大上下文 |
| 生效的 `max_total_num_tokens` | 163840 | 163840 | 两组都被启动参数限制到相同容量 |
| 实际 `swa_size` | 114688 | 114688 | `163840 × 0.7` |
| 草稿图捕获后 `avail mem` | 10.91 GB | 13.17 GB | 同容量下 DP0 可用显存多 2.26 GB，非整机平均值 |

两台均实际发生 EPLB 重平衡和解码图回放。长思考期间，服务日志按 `#retracted_reqs` 累计的回退次数为 BF16 7 次、C8 2 次。回退意味着 KV 池紧张时请求被放回队列，之后需要重算；它不是执行失败次数，也不一定对应不同请求。最终两边各收到 438 个 HTTP 200 流式响应，并产生对应的完整判分。推理期未见 OOM、`507018` 或算子异常。

关停时在途和排队请求均为零。两台都出现过调度进程超时清理，214 另有分词进程共享内存清理 `KeyError`。这些发生在判分完成之后；客户端、服务主进程均退出 0，卡和端口已释放。不要把“请求通过”解读为“关停没有警告”。

## 5. 全量报告位置

| 机器 | `$HOME/logs/` 下的运行目录 | 启动记录 | 评测记录 | EvalScope 时间戳 |
| --- | --- | --- | --- | --- |
| 213 BF16 | `serve-a3-evalscope-full-dspark-bf16-20261219-073745-RMW8bg` | `trial-3gT6T1` | `trial-HVpEVB` | `20261219_074139` |
| 214 C8 | `serve-a3-evalscope-full-dspark-c8-20261219-073747-s7D8Bc` | `trial-OOtIZP` | `trial-VtyqlZ` | `20261219_074140` |

运行目录的 `startup.log` 记录建图和回退；启动记录中有 `serve.sh`、`runtime.patch`、`environment.log` 和 `exit.code`。评测记录中有 `client.sh`、`server_info.json`、`final.prom`、两个任务的配置、日志指针和退出码。`client.sh` 属于当时的试验归档，带运行目录与 PID 校验；不要直接沿用旧 PID 对新服务发请求。

以 **214 的 AIME26** 为例，以下命令只读取已有报告，不会启动评测：

```bash
run="$HOME/logs/serve-a3-evalscope-full-dspark-c8-20261219-073747-s7D8Bc"
trial="$run/trial-VtyqlZ"
name=aime26
out="$trial/$name/20261219_074140"
python3 - "$out/reports/dsv4/$name.json" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_bytes())
print(report['execution_summary'])
for metric in report['metrics']:
    print(metric['identity'], metric['num_correct'], metric['num'], metric['score'])
PY
```

将 `name` 改成 `gpqa_diamond` 可查同机另一份结果。每份 `out` 还包含 `reports/report.html`、`configs/task_config.yaml`、`predictions/dsv4/` 和 `reviews/dsv4/`。JSONL 请按文件逐行解析，避免将题面里的 Unicode 分隔符误当成记录换行。
