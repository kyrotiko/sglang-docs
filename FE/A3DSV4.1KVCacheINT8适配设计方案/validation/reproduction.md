# 复现指南：版本、服务与 EvalScope

[返回总览](../README.md) · [验收矩阵](acceptance_plan.md) · [报告路径与判分](evalscope_accuracy_2026-12-19.md) · [排障记录](../analysis/hccl_aicpu_507018.md)

本页用于复现 2026-12-19 的单机对照。先核对源码与权重，再启动服务，最后使用同一套评测参数。只看结果请直接打开[精度报告](evalscope_accuracy_2026-12-19.md)。

时间使用容器内 UTC。下文的机器尾号代表不同的 A3 主机，未特别注明的实机目录均相对 `yy_test` 的 `$HOME/logs/`。

## 1. 哪些结果属于哪份代码

| 标识 | 源码和用途 | 可以支持的结论 |
| --- | --- | --- |
| 上游基线 `c6e55fd03b` | `48cc843e34` 的父提交，完全不含此次 C8 实现 | 判断启动故障是否早于 C8 |
| 纯 C8 `48cc843e34` | 2026-12-19 实测使用的首版，复现时请固定该提交 | CPU 契约、算子、不开投机的 C8 服务。CPU Engram 加 DSpark 还需处理启动顺序 |
| 纯 C8 加 `--pre-warm-nccl` | 只增加已有启动参数，不改源码 | 215 的 8K 组合场景可通过预热恢复 |
| 纯 C8 加 `runtime.patch` | 两个运行时文件，补丁 SHA256 前缀 `b58d9186`；效果是提前预热 HCCL | 215 的自动预热验证、213/214 五档图回归及全量 BF16/C8 对照。此补丁不在交付分支上 |
| Ascend `release/20261215`，`5bd6c13ed5` | 发布分支原版，内置 Engram 专用预热 | 对照 CPU 卸载开关，使用 BF16 主 KV；不能拿来代替 C8 的同源码对照 |

## 2. 测试条件

- 每机 8 张物理卡、16 个 NPU 设备。模型为 `DeepSeek-V4.1-Flash-1017-w4a8`，权重路径 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`。框架用 `--quantization modelslim --dtype bfloat16 --attention-backend dsv4`。
- 2026-12-18 的 215 为 `cann9.2.0-a3-B069.post2`。2026-12-19 的 213/214 先做 post2 故障对照，后续两机统一为 `cann9.2.0-a3-B069.post5`。不能把同时更换镜像和开关的两次运行当成单变量实验。
- 全量对照环境：`torch 2.13.0+cpu` 配合 `torch-npu 2.13.0`、`sgl-kernel-npu 2026.11.0.post4`、`memfabric-hybrid 1.5.0.dev20261214`、`EvalScope 1.16.0`。两机核对了相同的镜像 ID、源码、运行时差异、模型配置、权重索引和数据集缓存。没有对全部权重文件逐字节做哈希。
- TP16 是张量并行度，EP16 是专家并行度，注意力 DP16 表示 16 个注意力请求分组。三者共用这 16 个设备，不能相乘计算卡数。验证为单机混合部署，非 PD 分离部署。
- 两类对照需分开：**功能回归**固定主 KV 为 C8，切换 DSpark；**全量精度**固定 DSpark 开启，切换主 KV。不同对照不共享结论。

## 3. 固定版本与启动方式

当前[文档仓手测规范](../../../CLAUDE.md)要求启动脚本保持简洁，试验记录放在外部。下面是全量验证时的版本指纹，便于确认实际执行环境；远端机器已有的跟踪文件可能不是同一版本。

| 项目 | 标识 |
| --- | --- |
| `sglang` 基础提交 | `48cc843e34728db8ed3ceb9e7fed6f6bd888ba2d` |
| 运行时补丁 SHA256 | `b58d918665913a7a5e7b654f6bbac12e52988d482703c0bfaba04f74efd55b22` |
| 实机检出目录 | `$HOME/repos/sglang-kyrotiko-48cc843e-hccl-b58d9186` |
| C8 启动脚本 | 与文档仓 `a8591df` 的 `serve/mix/serve_c8.sh` 字节相同，SHA256 `ca112eda9467e52edb4075a82defab7895b6a762bccd3ebcee2b0a3adf1d9140` |
| BF16 启动脚本 | 只把 `--kv-cache-dtype int8` 改成 `--kv-cache-dtype bfloat16`，SHA256 `389ec6556e9d4ffc55aebf5abd6dde04cad5655d5d93323b8e3279ae9f72e72f` |
| 两组共用的客户端脚本 SHA256 | `32cc514534636600049a5e5934b32d4abf228fc471df58450f58dbb40bb4803a` |
| post5 镜像 ID | `sha256:10955665fc37e608b4b909d823b844bed4de480c3a760eefba44f770ba669051` |
| 模型 `config.json` SHA256 | `43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7` |
| `quant_model_weights.safetensors.index.json` SHA256 | `112d49737a0ef33105626ffbc47fbc48cf38f463b51ac28cef4bf21f34a75795` |

在 `yy_test` 中先确认卡与端口空闲，核对 `REPO`、`MODEL` 和 `sglang.__file__`。如果没有现成的补丁检出，可在**新的独立检出**中固定 `48cc843e34`，从[全量报告位置](evalscope_accuracy_2026-12-19.md#5-全量报告位置)列出的对应启动目录取 `runtime.patch`，核对 SHA256 后用 `git apply --check` 再应用。不要覆盖现有工作目录。当前脚本的默认 `REPO` 指向这个组合，不是 GitHub 上的纯功能分支。

在有相同检出的机器上，进入 `sglang-docs` 的模型目录运行。**先核对哈希再启动**。下面的命令是 C8 组；BF16 组应取 213 归档的 `trial-3gT6T1/serve.sh`，或在独立副本上只修改 `--kv-cache-dtype`。不要直接采用另一个源码版本的 `mix/serve.sh`。

```bash
cd "$HOME/repos/sglang-docs/scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix"
bash -n serve_c8.sh
sha256sum serve_c8.sh
ENABLE_DSPARK=1 bash serve_c8.sh
```

另一终端核查 `curl -fsS http://127.0.0.1:30000/server_info`。C8 组应为 `int8`，BF16 组应为 `bfloat16`；两组 `speculative_algorithm=DSPARK`、草稿 KV 为 `bf16`、`cuda_graph_backend_decode=full`。启动参数的草稿后端是 `ascend`，V4 自草稿在运行时按模型覆盖为 `dsv4`，以 `Initialized DSpark draft runner` 日志为准。`dspark_draft_bf16=False` 这个规划器字段对应另一种统一 FP8 布局，不是这里实际草稿 dtype 的证明。

## 4. 复测配置

本轮使用 EvalScope 1.16.0 原生评测和判分。数据由 EvalScope 默认目录 `$HOME/.cache/modelscope/hub/datasets/` 复用，不需要另设路径。两台均已验证离线读取和题库文件 SHA256 一致。下面摘出与 `client.sh` 等价的单任务配置。复测时用同一容器内独立的客户端终端，分别传 `aime26` 和 `gpqa_diamond`，两项可以并行；每次使用新的结果目录。

```python
from evalscope import TaskConfig, run_task


def evaluate(name, work_dir):
    repeats, batch = {"aime26": (8, 64), "gpqa_diamond": (1, 32)}[name]
    config = TaskConfig(
        model="dsv4",
        api_url="http://127.0.0.1:30000/v1",
        api_key="EMPTY",
        eval_type="openai_api",
        datasets=[name],
        eval_batch_size=batch,
        repeats=repeats,
        seed=42,
        generation_config={
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": 131072,
            "timeout": 7200,
            "stream": True,
            "retries": 1,
            "extra_body": {"chat_template_kwargs": {"thinking": True}},
        },
        work_dir=work_dir,
    )
    return run_task(task_cfg=config)
```

不要加 `limit=1`，那是单题联通测试。不要在 8 次生成里强制复用同一个请求级随机种子。验收时先核对 `execution_summary` 的 `requested/succeeded/errored/incomplete`，再看 `metrics`、实际输出上限和逐题分歧。若修改了题库、采样、思考模式、DSpark、权重或框架版本，应新建对照组，不能直接与本轮合并。
