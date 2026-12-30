# SGLang 原生 Profiling 与昇腾轨迹核验

按部署版本、鉴权方式和目标负载选择采集方式。使用 SGLang 原生入口触发、昇腾官方工具分析。采集窗口与无插桩计时窗口分开。

## 原生性能采集

服务负责人在每个窗口只使用**一个**原生入口。逐一检查各目标上的实际加载的服务端版本和导入路径、服务端实际生效的性能采集模式、端口、锁和可用空间。以安全方式向服务端和已授权的客户端提供 `SGLANG_ADMIN_API_KEY`，其中服务端须在启动前取得密钥。切勿打印密钥，也不得将其写入 argv、日志或证据。

使用服务端可见的新目录 `$REMOTE_TRIAL/profiles/P` 或 `$REMOTE_TRIAL/profiles/D`。在单独的压测 shell 中运行匹配的 AISBench 用例。这两种性能采集器都不会生成请求。负载和并发度须与该侧当前的对照一致。正式计时须排除所有诊断流量。

- **P** — 先完成编译和预热。在短时突发流量到来前一刻，或处理有代表性的分块时触发采集。对照关闭性能采集时的运行，核对新增 token 数和缓存命中的 token 数。回放固定的提示词可能提高复用率。
- **D** — 保留原生前缀预热。在下一轮持续解码期间、请求开始排空前触发采集。通过计数器或多条 `Decode batch` 日志确认活跃行数和复用情况。仅靠固定延时或阶段过滤，仍可能采集到预热过程。

选择采集请求前，检查已部署服务端实际生效的 `SGLANG_PROFILE_V2`。确保**每个**接收方后续都有符合条件的批次可供处理。如果窗口结束前流量可能耗尽，优先采用受支持的手动采集方式或已验证的替代方案。

### 在服务环境中按固定前向步数采集

客户端与服务端共用 SGLang 环境和输出路径时，默认采集器可使用 `$SKILL/assets/profile/profile.sh` 的试验副本。检查部署环境中的 `python3 -m sglang.profiler --help` 和回环地址 URL。该 CLI 首先在不带请求头的情况下获取 `/server_info`。如果此接口受普通 API 密钥保护，即使已设置管理员密钥，也要改用 [HTTP 方式](#直接通过-http-控制采集)采集，并单独对信息查询请求进行认证。保持认证开启。使用 V2 时，通过 HTTP 选择单个阶段。

将脚本保存在 `$LOCAL_TRIAL/scripts/<full-model-name>/profile/` 下，并将已验证的副本传到目标位置。在目标容器中进入已下发的模型脚本目录，设置 `PHASE=P` 或 `PHASE=D`，到触发时刻再运行。

```bash
case ${PHASE:-} in P|D) ;; *) exit 2 ;; esac
export SGLANG_TORCH_PROFILER_DIR="${REMOTE_TRIAL:?}/profiles/$PHASE"
bash profile/profile.sh
```

脚本运行 `exec python3 -m sglang.profiler`，并指定 `--num-steps 5`。CLI 在发送 POST 请求前会打印带时间戳的目录和等待提示。通过服务端日志确认采集实际开始和停止的时间。仅凭 CLI 退出无法确定采集已完成。跳过 `/stop_profile`，直接[验证](#验证与分析)。

### 直接通过 HTTP 控制采集

在专用 Bash shell 中设置已验证的回环端口或隧道端口 `PORT`、服务端绝对路径 `REMOTE_TRIAL`、`PHASE=P` 或 `D`，并从下表选择一行设置相应变量。若在协调端发送 HTTP 请求，`E0_PYTHON` 使用 `evidence.local.python` 的可执行路径；目标端默认使用 `python3`。客户端无法切换服务端实现。Ascend 将 `GPU` 映射到 NPU。

| 服务端 | 选择示例 | 启动与停止 |
| --- | --- | --- |
| 默认实现 | `IMPL=default MODE=auto STEPS=5` | 立即启动。统计所有前向批次。`PHASE` 仅用于标记目录。 |
| 默认实现 | `IMPL=default MODE=manual` | 立即启动。事件结束后显式停止。 |
| V2 | `IMPL=v2 MODE=auto STEPS=5` | 仅让选定阶段的采集进入待触发状态。不得手动启动或停止。 |

在流量到来前准备好请求体。`output_dir` 会覆盖服务端默认值。在默认实现中，`profile_by_stage` 可能让两个阶段都进入待触发状态，即使 `profile_stages` 只指定了一个阶段。两个字段都不要传。

```bash
set +x
set -eo pipefail
umask 077
: "${SGLANG_ADMIN_API_KEY:?}" "${PORT:?}" "${REMOTE_TRIAL:?}"
[[ $REMOTE_TRIAL = /* && $PORT =~ ^[0-9]+$ && ${PHASE:-} =~ ^(P|D)$ ]] || exit 2
url="http://127.0.0.1:$PORT"
out="$REMOTE_TRIAL/profiles/$PHASE"
body=$(MSYS2_ARG_CONV_EXCL='*' "${E0_PYTHON:-python3}" -I - "$out" "${IMPL:?}/${MODE:?}" "$PHASE" "${STEPS:-5}" <<'PY'
import json, sys
out, mode, phase, steps = sys.argv[1:]
req = dict(output_dir=out, activities=["CPU", "GPU"],
           record_shapes=True, with_stack=False, merge_profiles=False)
if mode not in ("default/manual", "default/auto", "v2/auto"):
    sys.exit("Check IMPL and MODE. V2 requires auto.")
if mode != "default/manual":
    if not steps.isdecimal() or int(steps) < 1:
        sys.exit("STEPS must be a positive integer")
    req["num_steps"] = int(steps)
if mode == "v2/auto":
    req.update(profile_by_stage=True, profile_stages=["prefill" if phase == "P" else "decode"])
print(json.dumps(req))
PY
)
```

到触发时刻只启动一次。检查响应和服务端日志。

```bash
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
    curl -qfsS --noproxy '*' -H @- -H 'Content-Type: application/json' \
        --data "$body" "$url/start_profile"
```

**仅适用于手动模式。** 到达窗口边界时，在同一 shell 中结束由你启动且已确认开始的采集，即使发压失败也要结束。

```bash
if [[ $IMPL == default && $MODE == manual ]]; then
    printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" |
        curl -qfsS --noproxy '*' -H @- -X POST "$url/stop_profile"
fi
```

短时运行前，检查部署版本的停止条件。设置 `num_steps=5` 且目标批次连续到达时，此处默认实现的计数器会在**第 6 个批次之前**停止采集。V2 的 `_StageBasedTrigger` 从零开始计数，在后续每次前向计算前判断 `> target_count`，因此会在**第 7 个批次之前**停止采集。阶段切换可能使 V2 提前结束采集。IDLE 既不推进其计数，也不触发结束。检查混合批次或投机解码批次的映射关系。在性能轨迹中统计完整的前向计算次数。

如果流量提前结束，逐一检查每个接收方是否仍有待触发或正在进行的采集。诊断流量须单独处理。在安全的前提下，补充足够的匹配诊断流量，让自动采集窗口正常结束。切勿向 V2 发送 `/stop_profile`。如果无法确认采集已结束，保留本次尝试的记录并核对归属。获得授权后，仅排空并重启自己负责的服务，否则报告阻塞原因。再次使用前，复查服务健康状况、生效配置、预热和缓存状态。

### 验证与分析

1. **核对采集状态。** HTTP 200 或单个 rank 导出成功都无法确认全局清理已完成。逐一检查所有收到请求的 Worker 的启动、停止和导出状态，包括空闲副本。如果响应丢失或窗口状态不明，重试前先核对原作业的进程、采集状态和导出目录，不重复触发。在确认没有待触发或正在进行的采集、会造成干扰的导出和分析均已结束、服务恢复健康且参照条件已恢复之前，暂停正式计时。
2. **查找输出。** 根据各 Worker 所在主机或容器的服务端日志定位输出。逐个检查 `*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json` 文件。合并结果可能不完整。若在后台解析，检查 `sglang_analysis.json` 中是否为 `state=succeeded`，失败时查看 `sglang_analysis.log`。原生解析无需这些文件。仅对副本重新解析。
3. **验证覆盖范围。** 对照启动记录核对 PID、设备、rank、流和时间区间。将完整的目标步骤与 NPU 事件关联起来。检查慢 rank 及相关对端。对照关闭性能采集时的证据，比较各 rank 的批次形状、序列长度、复用情况和有效工作量。排除预热、排空和不完整的步骤。结论仅限于证据覆盖的范围。未覆盖的部分保持待处理状态，只在新试验中重试受影响的窗口。
4. **回传证据。** 对于较大的导出文件，在目标端使用 msprof-analyze 等兼容的官方工具分析。用 MindStudio Insight 查看 `trace_view.json`，并检查可用的 `kernel_details.csv`、`operator_details.csv` 和 `step_trace_time.csv`。将脱敏后的命令、退出码、日志、覆盖范围、结论、支撑数据和原始文件索引（容器 ID、绝对路径、大小与摘要）保存在 `$LOCAL_TRIAL/profiles/` 下。先确认格式受支持，再将 `llm-torch-profiler-analysis` 仅用作参考。其 CUDA 示例和精度检查不作为本流程的依据。

图回放存在疑问时，按下节核实实际路径；其他情况直接交回采集结论和覆盖缺口。

遇到阻塞时，记录脱敏后的命令、版本、错误或缺失的证据。先解决认证、配置和导出问题。如果不支持原生采集，对自己负责的作业使用已安装的 Ascend `msprof` 流程。不要注入调度器钩子，也不要自行构建采集器、负载生成器或数据库分析器。如果官方工具无法回答某个具体问题，报告证据缺口，获得用户明确批准后再做最少量的补充插桩。继续推进不受影响的工作。

### 验证服务中的实际图回放

1. 先检查已部署版本的参数解析器。整数列表中的各值要作为独立参数传入（如 `--cuda-graph-bs-decode 4 8`），大小依据实际批次选择。按 P/D 侧分别比对 `/server_info`、**实际捕获的**图档位和服务处理批次的日志。部分指定的批量大小可能因不满足对齐要求而被过滤。区分有意采用即时执行的预填充与解码回退。仅凭启动日志无法证明发生了图回放。
2. 复用 G3 门禁的证据。对未覆盖的部分，在诊断副本上使用受支持的图回放日志。将各 rank 的实际行数与填充后对应的图档位、空闲 rank 的参与情况和回退情况逐一核对。结合官方 NPU 事件做性能归因。可中断图的各段之间可能包含即时执行的工作。
3. 如果分发情况不明确，在适用时沿 `ModelRunner._forward_raw` 和 `NPUCudaGraphBackend.replay` 追踪。只测试尚未查明的切换点。正式计时前移除调试日志。仅在实际服务路径仍然一致的范围内复用先前的检查结果。
