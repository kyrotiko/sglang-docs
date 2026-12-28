# 按模型组织的运行脚本

每个模型使用完整模型名（含 `-w4a8` 等量化后缀）建目录。`serve/` 下只按部署方式分两类，脚本按角色或功能命名。输入输出长度、并发和请求速率等压测规格由 `bench/` 区分。

```text
scripts/<完整模型名>/
├── serve/
│   ├── pd/     # Prefill 和 Decode 分开部署
│   └── mix/    # 同一个服务处理 Prefill 和 Decode
└── bench/      # 压测客户端和结果校验脚本
```

用同一服务只生成 1 个 token 测首 token 延迟时，启动入口仍在 `mix/`。跨模型通用工具放在 `scripts/` 根目录。

- **先在仓库写脚本**，同步到目标机器后再运行。若在机器上改过脚本，结束时把实际运行的版本同步回来。
- **先在机器上调试**，调试结束后把实际运行的脚本和所需的辅助文件同步回仓库对应的模型目录。

压测参数固定在脚本中，每个场景提供无需传参的入口，实测日志与对应版本一起留存。复现报错时保留原始脚本，需要试改时另存一份。

下文的命令均从 `sglang-docs` 仓库根目录执行。

## 压测脚本命名规范

`bench_<输入>_<输出>_r<重复百分比>_p<前缀数>_cc<并发>_rr<请求速率>_n<正式请求数>.sh`

- `bench_128k_1k_r90_p1_cc104_rr5.33_n4096.sh` 表示输入 128k、输出 1k、重复率 90%、单前缀、并发 104，每秒发起 5.33 个请求，共 4096 条正式请求。
- 纯 P 的输出统一写 `0k`，如 `bench_128k_0k_r90_p1_cc16_rr0_n160.sh`。脚本仍用 `--output_len 1` 测首 token 延迟。

文件名省略平台、部署角色和缓存后端。`rr` 和 `n` 固定放在末尾。`rr` 对应 `--request_rate`，保留小数点，`rr0` 表示不限速。`n` 对应 `--data_num`，不含预热请求。每组参数只保留一个 `bench/` 入口。

### 缓存来源

直接运行下表中的脚本即可。[共用采集工具](aisbench_metrics.py)在原生前缀预热结束和正式压测结束时各读取一次 `/metrics`，在压测日志旁保存 `.before` 和 `.after` 快照。日志中的 `Formal cached tokens` 是两次计数的差值，`device`、`host`、`storage` 分别表示 HBM、主机 DRAM 和外部存储命中的 token 数。`total` 单独出现时只能确认命中总量。计数覆盖整个服务，比较时请避免混入其他请求。

所有 `bench/` 脚本统一从 `http://127.0.0.1:30000/metrics` 采集指标。AISBench 从 `$HOME/aisbench/tools/config.py` 读取发压地址，`HOST_IP` 和 `HOST_PORT` 分别使用 `127.0.0.1` 和 `30000`。PD 分离时在 Router 所在机器上运行。如果 Router 未暴露缓存计数，脚本会跳过缓存来源统计，继续生成全程和稳态报告。

单独复制 `.sh` 时如需采集，请按仓库相对路径一起复制 `scripts/aisbench_metrics.py`。

### 按参数找脚本

| 模型 | 输入 / 输出 | 前缀数 | 并发 | 请求/秒 | 正式请求数 | 入口 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `1017-w4a8` | 128k / 0k | 1 | 16 | 不限 | 160 | [脚本](DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_0k_r90_p1_cc16_rr0_n160.sh) |
| `1017-w4a8` | 128k / 0k | 16 | 16 | 不限 | 160 | [脚本](DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_0k_r90_p16_cc16_rr0_n160.sh) |
| `1017-w4a8` | 128k / 1k | 1 | 32 | 不限 | 160 | [脚本](DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_1k_r90_p1_cc32_rr0_n160.sh) |
| `1017-w4a8` | 128k / 1k | 1 | 104 | 5.33 | 4096 | [脚本](DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_1k_r90_p1_cc104_rr5.33_n4096.sh) |
| `1017-w4a8` | 128k / 1k | 1 | 128 | 7.5 | 512 | [脚本](DeepSeek-V4.1-Flash-1017-w4a8/bench/bench_128k_1k_r90_p1_cc128_rr7.5_n512.sh) |
| `1017` | 64k / 0k | 1 | 32 | 不限 | 128 | [脚本](DeepSeek-V4.1-Flash-1017/bench/bench_64k_0k_r90_p1_cc32_rr0_n128.sh) |

## 通用工具

在 Ascend 宿主机执行 `bash scripts/create_container.sh`。[容器创建脚本](create_container.sh)使用特权模式和宿主机网络，请只选择可信镜像。

**连续按三次回车会选择列表第 1 个镜像、使用默认容器名 `yy_test`，并确认创建或重建。** 也可以输入其他镜像序号或容器名。选镜像时输入 `q` 退出，最后确认时输入 `n` 取消。

同名容器已存在时，脚本会先显示旧容器及其挂载。确认重建后，新容器通过镜像和设备检查才会替换旧容器。**旧容器会被停止并删除，未挂载的文件会丢失，请提前备份。**

新容器在 `docker ps` 中显示所选的 `仓库名:标签`。无标签镜像使用 ID。已创建的容器保留原有显示。

## DeepSeek-V4.1-Flash-1017-w4a8

以下脚本在已配置 Ascend、SGLang 和 `sgl_kernel_npu` 的 A3 容器内运行。每台机器使用 8 张物理卡，权重目录为 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`。单机服务和双机 Router 的客户端入口均为 `127.0.0.1:30000`。

### A3 双机分离部署 `serve/pd/`

普通模式和 Mooncake 三级池化共用 [pd/](DeepSeek-V4.1-Flash-1017-w4a8/serve/pd/)。两台机器均需有 `$HOME/repos/sglang-ascend-1633629b`。各启动脚本直接读取环境变量。使用三级池化时，将 `memfabric_tent.json` 放在 `prefill_l3.sh` 同目录。

默认 Prefill 在 `192.168.25.214`，Decode 在 `192.168.25.215`。使用默认地址时可直接启动。换机时，在每个启动终端中导出同一组地址。下面的示例将 Prefill 换到 213，Decode 仍在 215。

```bash
export PREFILL_IP=192.168.25.213
export DECODE_IP=192.168.25.215
```

在各自的终端进入 `scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/pd/`，按下表顺序前台运行。两种模式选一列，两个 Prefill 入口共用同一个端口。

| 顺序 | 所在机器 | 普通模式 | Mooncake 三级池化 |
| --- | --- | --- | --- |
| 1 | Prefill | 跳过 | `bash l3_mooncake.sh` |
| 2 | Prefill | `bash prefill.sh` | `bash prefill_l3.sh` |
| 3 | Decode | `bash decode.sh` | `bash decode.sh` |
| 4 | Prefill，两端就绪后 | `bash router.sh` | `bash router.sh` |

Router 连接 `PREFILL_IP:30001` 和 `DECODE_IP:30002`。两端的 SDMA 传输使用同一个 `tcp://<PREFILL_IP>:24670`。Mooncake Master 和各机的 Engram 服务仅供本机使用，保留回环地址。压测在 Router 所在机器上运行。

### A3 混合部署 `serve/mix/`

进入 `scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/` 后直接执行 `bash serve.sh`。默认使用 L1 设备缓存并开启 DSpark，每轮提出 5 个候选 token。主模型使用 MegaMoE，草稿模型使用独立的 `alltoallv` 和 `low_latency` 通信配置。

下表的混合部署入口均关闭 Prefill 图，开启 Decode 全图，捕图批量为 `1 2 4 8 10`。DP16 共设 160 个请求槽，每组 10 个。开启 DSpark 后，每组最多同时验证 10 × 6 个位置，通信容量设为 64。请求槽上限和压测并发分别配置，长请求的实际并发还取决于可用 KV 缓存。

与 `serve_l3.sh` 做纯 Prefill 对照时，运行 `ENABLE_DSPARK=0 bash serve.sh`。这个开关只关闭推测解码。两个入口都使用 `$HOME/repos/sglang-ascend-1633629b`，采用相同的 DP16 轮询调度。运行 `serve_l3.sh` 前，先在同机另一个终端运行 `bash l3_mooncake.sh`，并保留同目录的 `memfabric_tent.json`。

| 入口 | 用途 |
| --- | --- |
| [serve.sh](DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve.sh) | 默认使用设备端 KV 缓存和 DSpark，设置 `ENABLE_DSPARK=0` 可关闭推测解码。 |
| [serve_c8.sh](DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_c8.sh) | A3 主 KV 和索引 K 可独立量化，DSpark 草稿保持 BF16。 |
| [serve_l3.sh](DeepSeek-V4.1-Flash-1017-w4a8/serve/mix/serve_l3.sh) | 启用 HiCache 和 Mooncake，用于 HBM 与 DRAM 命中对照。 |

`serve_c8.sh` 默认将主 KV 和索引 K 都设为 INT8。只量化主 KV 时用 `INDEX_K=bfloat16 bash serve_c8.sh`。用同一份脚本比较 BF16 和 INT8，换机时核对 `REPO` 和 `KERNEL_BUILD`。

该入口使用主线的 ModelSlim、BF16 计算、内置 `--pre-warm-nccl`、固定种子 42、单 tokenizer 和 `alltoallv` / `low_latency`，省略发布分支专用开关。服务就绪后，按[压测规格](#按参数找脚本)选择客户端。GPQA 直接用 [EvalScope 原生命令](../FE/A3DSV4.1KVCacheINT8适配设计方案/validation/reproduction.md#gpqa)。

## DeepSeek-V4.1-Flash-1017

### A5 混合部署 `serve/mix/`

在 Ascend A5 单机 8 卡容器内运行 [serve.sh](DeepSeek-V4.1-Flash-1017/serve/mix/serve.sh)，默认启用 L1 设备缓存和 DSpark，使用 `$HOME/repos/sglang-ascend` 下的源码和 `ascend_ops` 通信后端。权重路径为 `/mnt/share/weight/DeepSeek-V4.1-Flash-1017`，本地服务监听 `127.0.0.1:30000`。

`serve.sh` 开启 Decode 全图，捕图批量为 `1 2 4 8 10`。DP8 共设 80 个请求槽，每组 10 个。Prefill 保持关图。设置 `ENABLE_DSPARK=0` 只关闭推测解码。原设备缓存基线（Ascend/sglang 提交 `1633629b`，参考 `AkiYangDev/sglang#25`）关闭了 Decode 图。要使用镜像内置的 SGLang 和 DeepEP，请运行 [serve_deepep.sh](DeepSeek-V4.1-Flash-1017/serve/mix/serve_deepep.sh)。`serve/pd/` 暂无启动脚本。

```bash
bash scripts/DeepSeek-V4.1-Flash-1017/serve/mix/serve.sh
```

#### A5 mHC 回归（Flash-1017，2026-12-24）

性能压测只用[标准 64K AISBench 脚本](DeepSeek-V4.1-Flash-1017/bench/bench_64k_0k_r90_p1_cc32_rr0_n128.sh)。服务就绪后核对 `/server_info` 和 AISBench 配置，再在客户端终端执行。脚本保留原生前缀预热、128 条正式请求和同轮 `stable_stage` 统计。

[serve_mhc.sh](DeepSeek-V4.1-Flash-1017/serve/mix/serve_mhc.sh) 与 `serve.sh` 一样默认开启 DSpark 和 Decode 全图，捕图批量为 `1 2 4 8 10`，Prefill 图保持关闭。DSpark 使用 `ascend` 草稿后端、静态验证和 5 个候选 token。`ENABLE_DSPARK=0` 只关闭推测解码。默认运行 `base`，用 `MHC_CASE=clean` 选实验组。两份检出基于 `735a02ceeb`，`clean` 仍为当日 10 文件快照。最新镜像使用自身编译器。

纯 P 和纯 D 的同一轮 A/B 均保持两组的 DSpark 与图配置一致。[12 月 24 日的对照](../FE/DeepSeekV4.1mHC优化PR拆解/validation/a5_mega_mhc_20261224.md)关闭了 DSpark 和 Decode 图。若要还原这两项旧设置，需设 `ENABLE_DSPARK=0`，将 `--cuda-graph-backend-decode` 改为 `disabled` 并移除 `--cuda-graph-bs-decode` 一行。

- 旧基线不支持在这组 NPU DP8 配置上显式启用 Decoder SWA bounded replay，因此省略该参数。`af868e3504` 已允许 Ascend 950 的 TP8、DP8、CP1 与 `ascend_ops` 组合。
- 关闭 DSpark 和 Decode 图、启用调度重叠、固定随机种子 42 是当日的测量条件。`TASK_QUEUE_ENABLE=0`、扩展 HCCL 超时、固定端口段、MeshTwoShot 和 `TORCH_USE_RTLD_GLOBAL=1` 来自旧环境排障。主模型 Mega-mHC 由源码按设备、形状、算子能力和相邻边界自动选择。
