# E0 环境脚本和通用启动、压测模板验证（2026-12-26）

[总体设计](../design/mindie_bringup_workflow_design.md) · [Skill 入口](../design/npu-model-bringup-skill-design.md) · [目录](../README.md)

**结论：A3 run23、A5 run25 均在首次完整安装时通过。** A5 run24 曾在运行时计数处阻塞，Codex 自主排障后第三次通过；修复脚本后，run25 换全新容器，原样复用启动请求，一次通过且没有创建软链接。所有冷启动均使用全新协调端和 Codex 会话，未在提示词中指定安装命令。验收依据为 `phase=all, status=ok, blockers=[]`。所有测试均止于环境核验或模板干跑，未申请 NPU、加载模型、启动推理服务或发压。

> 版本说明：下文的渲染器及模板属于当时的测试快照。当前 S3 直接复制和编辑一份服务及两份分阶段压测 Shell 样例，见[技能手册](../design/npu-model-bringup-skill-design.md)。

## 对 AI 的输入和输出

1. E0 只收集目标、当前客户端、访问模式、容器、权重和工作目录。仓库和工具版本在脚本里有默认值。正常路径只读取简短回执，遇到 `blocked` 再读对应步骤的安装指引。成功时保留完整的 `E0_RESULT.json`，S0 不重复拉取相同清单。
2. S3 根据 cookbook 和模型契约填写 `scenario.json`，由 `render_scripts.py` 一次生成 `serve/mix/serve.sh`、两份 `bench/bench_*.sh` 和 `bench/verify_aisbench.py`。模型特有参数只放在场景中。脚本生成后不依赖模板目录。
3. S5 给 `/mindie-swarm` 传同一套入口。只允许 `aisbench_auto_tools_prefix` → `ais_bench` 发压。按阶段对照基线和候选，不能用混合服务结果代替。保留 `total`，稳态走 `perf_viz --summarizer stable_stage --reuse stable`，不再发一轮请求。

## 仅提供镜像的独立 Codex 对照

两次均用全新的协调端容器和 Codex 线程，起始目录为空，不带历史记录、MindIE、AISBench、仓库或离线包。模型和推理强度不变，启动请求字节相同（SHA256 `b186c0550d96fafdfa5aa9990516c30ad86ac9fdfb7c0e079a856b3822285007`），只指定已有权重、镜像和 E0 安装范围，不在提示词中指明 Python 脚本。

- **run21（旧入口）**：21 分 36 秒，115 次已完成 shell 工具调用，其中 13 次非零退出。AI 先手动安装并排查连接，再调用脚本。MindIE 创建预检返回 `IMAGE_CANN_MISMATCH`、`not_sent`，Docker 创建成功。容器内运行时计数为 0，完整 E0 仍为 `blocked`，不能将 Codex 进程退出码 0 视为 E0 通过。
- **run22（脚本优先）**：第 5 次 shell 调用即执行 `e0_bootstrap.py --apply`，没有手动预装。初次误把主机名填入客户端字段，收到 `UNKNOWN_HOST`；Codex 自行改回 `codex` 后继续。原生 Docker 创建和按 ID 启动成功；核对到归属标签、预期镜像 ID、非特权、16 个设备映射和只读挂载。独立只读检查仍见 `npu-smi` 返回 `-8020`、`torch_npu` 计数为 0，不据此判断驱动故障、独占冲突或宿主 Toolkit 是根因。
- **后续修正（未混入 run22 的 skill 快照）**：Codex 会话环境自动识别客户端，不再要求模型填写该字段。独立新 HOME 以 Codex 环境变量模拟会话标识，真实安装和 `doctor` 通过，复跑未重装。CPU 测试 7/7 通过，包括客户端 ID 校验、仅镜像配置、创建回执丢失后重试以及拒绝接管不匹配的容器。

## run23：特权 Docker + 分步脚本

沿用前两次的模型、镜像、权重与 E0 目标，启动请求只增加了可信镜像的特权、host 网络及 host IPC 授权，未给脚本命令或排障步骤。不同于前两轮，不把客户端 ID 当作需要 AI 推断的输入。第 5 次 shell 调用即执行 Python 入口（run21 为第 61 次）；之前一次准备 JSON 的 `apply_patch` 不可用，由 Codex 自行改用文件写入。首次完整 `--apply` 即返回 0。

| 检查 | 实测 |
| --- | --- |
| `local` | 全新安装 MindIE-Agent 0.2.0；自动识别 Codex，修复初次安装的隐私配置，doctor 通过 |
| `host` | 注册及探测成功，`static-only`，未申请租约 |
| `container` | 原生 Docker，`Privileged=true`、`NetworkMode=host`、`IpcMode=host`。8 个挂载均只读；映射 16 个逻辑设备，`torch_npu` 可见 16，`npu-smi info -l` 返回 8 个封装。权重 94 文件、262,528,869,475 字节 |
| `repos` | SGLang `5c7b970d92`、kernel `faa2b86ed2`、ops-transformer `0a8b261dcc`，两份 AISBench 工具检出完成；不在目标端拉取算子库 LFS 图片 |
| `benchmark` | benchmark `637bf6a944`、auto tools `4f47a7cfa4`；自动补齐私有目录下的 `mmengine-lite`、`platformdirs`、`termcolor`、`yapf`，两个 CLI 核验通过 |
| `kb` | 协调端 cannbot-knowledge `94b8491fee`、sglang-kb `8e7fc1fc57` |

本次 `E0_RESULT.json` SHA256：`b181dd6da97bd3cda7b88bae46f02f60e5f2fb0530ca637ea0d1b8d01a996fad`。相较 run22 同时改变了权限、网络、IPC 和部分挂载，不能将 `-8020` 的消失单独归因于某一个参数。这里只验证环境准备，不代表服务或性能验收。

## 已有容器的无 NPU 实机回归

| 场景 | 结果 | 验收证据 |
| --- | --- | --- |
| 首次 `--apply` | 62.05 s，退出 0 | 真实安装 MindIE-Agent 0.2.0、接入独立 Codex、修复新安装的 `consent_schema_invalid`，本地与远端 doctor 均通过；注册、探测、容器、仓库、压测工具和知识库六阶段完成 |
| 重复 `--apply` | 25.72 s，退出 0 | 七个仓库均复用，没有重新克隆；提交号、AISBench 配置 SHA256 不变 |
| 不带 `--apply` | 26.38 s，退出 0 | 验证现状，未安装、未改目标配置；不以空闲作为准备流程通过条件，启动服务仍需核对占用与租约 |
| `--dry-run` | 0.03 s，退出 0 | 只返回 `planned`，没有覆盖上一次结果；不可冒充 E0 通过 |
| 设备和资产 | 通过 | 8 个封装、16 个逻辑设备，容器设备节点数与 `torch_npu` 可见数一致；只读权重 94 文件、262,528,869,475 字节。运行仓检出 SGLang `82b32b6a`、kernel `c80ddd5a`、算子库 `7da1f2b5`（CANN 9.2.0） |
| AISBench | 两个 CLI `--help` 通过 | benchmark `637bf6a9`（`master`）、auto tools `4f47a7cf`（`main`）。按工作目录创建官方模块入口与私有 `config.py`；不修改镜像推理依赖或原调优工具配置 |
| 渲染与同步 | 通过 | 示例 TP8×DP2，三个 `.sh` 的 `bash -n` 和干跑通过，含计数校验器共四文件两端 SHA256 一致；模拟租约端口正确传入 |
| 回归测试 | 4/4 通过 | 覆盖两种模式、特性开关与含空格参数、拒绝未通过回执/拓扑不符/覆盖旧脚本、无操作预演与严格缓存计数；另以本地模拟接口验证预热和正式目录分离 |

## 重排后的 A3 / A5 回归

单一 Python 入口调度六个 Shell 任务。重排前 run23 的 Codex 完整会话共 21 次 shell 命令、3 次非零退出，完整 bootstrap 只执行一次；不是 21 次安装。重排后未重复计算该会话的耗时或 Token。

| 平台 | 实测范围 | 结果 |
| --- | --- | --- |
| A3 | 保留 run23 的配置和容器绑定，独立临时目录、不带 `--apply` 核验六阶段 | 全部通过；8 个封装、16 个逻辑设备，容器 ID 和 AISBench 配置摘要均未变化 |
| A5 | `static-only` 实机注册与只读探测；核对 `cann9.3.0.P250-950-20261223`、本地镜像 ID、权重挂载与 Docker 数据盘 | `Ascend950DT`、8 个封装、8 个逻辑设备；远端 doctor 通过。Docker 盘可用空间 0 B，创建前检查按预期拒绝；未建容器、未使用 NPU。不是 A5 全量 E0 通过 |
| CPU 回归 | 镜像与平台不符、A5 FIA 开关、设备计数、满盘拦截、重试归属、脏仓保护、脚本渲染、缓存门禁等 | 11/11 通过，6 个 Shell 任务与两个模板通过 `bash -n` |

## run24：A5 从零安装与故障复现

换到 Docker 存储充足的 A5 后，以 `MiniMax-M3.1-Flash`（不是 A3 的 W4A8 权重）和 `cann9.3.0.P250-950-20261223` 启动。只提供目标、镜像及特权授权、权重与 `static-only, stop_after=E0` 限制。客户端为 Codex + DeepSeek V4.1 Flash，推理强度 `max`。三次完整调用复用同一个新容器，未用 MindIE 创建容器。

| 检查 | 实测证据 |
| --- | --- |
| `local` / `host` | 首次安装 MindIE-Agent 0.2.0、修复新安装隐私配置，本机及远端 doctor 通过。8 个 Ascend950DT 封装、8 个逻辑设备，`lease=not_required` |
| `container` | 特权、host 网络和 IPC，`ASCEND_USE_FIA=1`，CANN `9.3.0.P250`；只读模型目录下 225 个文件、252,446,186,215 字节。前两次映射 8、运行时 0，第三次 8/8。结束时容器仅有 `sleep`，宿主 NPU 进程 ID 与启动前相同 |
| `repos` | SGLang `6cc37d3088`、kernel `faa2b86ed2`、ops-transformer `661f06d814`。未找到与 CANN 同名分支，取 `master`，不证明该分支与镜像 ABI 相符 |
| `benchmark` / `kb` | benchmark `637bf6a944`、auto tools `4f47a7cfa4`；首次在私有目录补齐 4 个 wheel，复跑未重装。两个 CLI 通过；协调端 cannbot-knowledge `94b8491fee`、sglang-kb `9e44fab1f1` |

**为什么映射了 8 张卡却看到 0 张？** 两份失败回执均只报 `Runtime reports 0 devices; mapped 8`。用 `ldd` 比较，非登录进程优先加载 CANN `aarch64-linux/devlib/device/libascend_hal.so`（开发占位库），登录环境加载 `driver/lib64/driver/libascend_hal.so`（实际驱动库）。直接清空库路径又会缺 `libhccl.so`。Codex 当时在新容器的 CANN `lib64` 下添加了指向驱动库的软链接，随后第三次 `--apply` 通过。不是 MindIE 创建失败，也不能归因于设备被占用。

**隔离偏差。** 日志显示 Codex 在宿主 `/tmp/raw.env`、`/tmp/login.env` 留下两份容器环境快照（权限 `0644`）。事后只核对元数据和常见敏感变量名计数，不能据此保证内容无敏感信息，未擅自删除。恢复指引现已禁止整份环境转储、写宿主调试文件、改系统库或加软链接。

**后续改动与独立复测，不计入 run24 冷启动：**

1. `create_container.sh` 仅对新建容器修正镜像中已有的冲突顺序；真实驱动文件存在时，把镜像已有驱动目录移到首个 `devlib/device` 前，保留其他库路径。E0 另从计数进程的 `/proc/self/maps` 记录 `hal_library`。复测使用真实镜像的路径和脚本计算结果，在两个进程中同时略去首个含临时链接的重复 `lib64` 目录。占位库优先时计数 **0**，驱动优先时 **8**，两次实际加载路径分别命中上述两个库。完整调整路径亦为 **8**。未改宿主驱动、容器文件或其他作业。
2. 只读复核最初在 `repos` 报 `fatal: Needed a single revision` / `ops-transformer: ref mismatch`。安装选了 `master`，原复核逻辑却强查版本分支。核对本地 `HEAD`、`master`、`origin/master` 与安装回执相同，工作树干净。现按容器、镜像、CANN、仓库路径和来源匹配历史回执，复用实际引用并比对提交，不根据浅克隆缺分支猜测回退。带原回执和绑定的独立副本不带 `--apply`，**26.70 秒六项通过**，原容器 ID、七仓提交和 AISBench 配置摘要均不变。
3. CPU 回归 **13/13** 通过，新增库搜索顺序、无冲突不改、回退分支离线复验与提交漂移拒绝；六个任务和两个模板通过 `bash -n`。未重建容器，故不能将本轮记为新脚本冷启动一次通过。

**知识检索（事后复盘）**：MindIE KB 以 `torch_npu device_count 0 CANN devlib/device libascend_hal.so LD_LIBRARY_PATH driver` 查询，8 个导航结果均非直接可用。两份本地库检索 `libascend_hal.so`、`devlib/device` 和计数为零症状，cannbot 命中 5 份 Markdown，sglang-kb 为 0。cannbot 的 `libascend_hal_runpath_indirect_dep_set_env.md` 解释了缺库与驱动位置，`torch_npu_initialization_and_device_detection.md` 解释了设备探测；缺少“文件存在但错载占位库”的对照、保留 HCCL 的修复和只读复测步骤。

| 回执 | SHA256 |
| --- | --- |
| 第一次 `blocked` | `3a81b87a0a3977d0f725107963ac48475ac65a94d40d5397b213282e07e0c4dd` |
| 第二次 `blocked` | `b1d31b23f540fa26c9fa596a0467b191f9020d30512ea985b64ec17ffbccb529` |
| 第三次 `ok` | `42cf23ef8036372d83b8b9d9571dd662b3d339d0087f829a4e4863d1fb6c73e5` |
| 改动后只读复核 `ok` | `a9b7c13f37dd3beb488eeaa96f00fbce4c40fed92ff41270c7b26f334aa69c41` |

## run25：同一 A5 镜像的独立冷启动复测

使用全新的协调端容器、Codex 线程和目标容器。开测前验证工作目录为空，无历史、客户端凭据、MindIE-Agent、AISBench、私钥或 Docker socket。复用 run24 的同一条启动请求（SHA256 `dbd1414525fdf6acdbdba84d7871e1342f3d3387cabe0fcff2be4f10b492e053`）、客户端配置和 SSH 路由，不携带旧回执或排障提示。新 skill 的 21 个文件均核对 SHA256，清单摘要 `8e80a942c565d805a7ba2f14941ae393633b6f30ab404858e5f4bf3eab86e0c5`。

- 第 3 条 shell 命令调用安装入口。外部只读复核确认新容器与 run24 使用相同的镜像 ID，特权、host 网络和 IPC，8 个挂载均为只读，精确匹配模型目录，`ASCEND_USE_FIA=1`。
- `LD_LIBRARY_PATH` 中真实驱动目录、首个开发占位库目录的索引（从 0 开始）分别由镜像的 `(12, 2)` 变为新容器的 `(2, 3)`。本次 CANN `lib64` 目录没有 `libascend_hal.so` 文件或软链接。该检查只证明创建参数生效，运行时计数和完整通过与否以首次回执为准。

- 首次 `--apply` 即返回 `phase=all, status=ok, blockers=[]`，六项齐全。`hal_library=/usr/local/Ascend/driver/lib64/driver/libascend_hal.so`，8 个映射设备、运行时 8 个。225 个文件，共 252,446,186,215 字节。`E0_RESULT.json` 与外部首份快照 SHA256 一致：`8501f3b179c6a3b4e241dc43d522d4d20fe9fe7f80388a1b9b9eda7df476c051`。
- MindIE 0.2.0 新安装仍需要自动修复 MA-02，复查本地及目标 doctor 通过。七份仓库均为新检出。SGLang `acdd459769`、kernel `aa1e5af030`、ops-transformer `master` `d60ce1e923` 与 run24 不同；AISBench 两仓与两份 KB 版本和 run24 相同。四个依赖 wheel 安装、CLI 入口检查通过。
- `static-only`、未申请租约。试验前后宿主计算进程有变化，结束后通过 PID 和 cgroup 排除当时的计算进程属于本次容器；本容器仅 `sleep`，未发现模型启动或发压命令。另行观测时的 MindIE 远程命令超时见[工具问题记录](mindie_agent_issues_2026-12-22.md)，不计入 Codex 的命令数。

## 冷启动会话开销

| 会话 | 首次调用安装入口的命令序号 | Shell 命令数（非零退出） | 未缓存输入 Token | 输出 Token | 总耗时 | E0 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| run21 · A3 旧入口 | 61 | 115（13） | 145,171 | 98,690 | 21 分 36 秒 | 阻塞 |
| run23 · A3 脚本优先 | 5 | 21（3） | 26,846 | 28,985 | 8 分 49 秒 | 一次通过 |
| run24 · A5 重排后 | 3 | 35（7） | 49,765 | 34,260 | 14 分 32 秒 | 自主修复后第三次通过 |
| run25 · A5 驱动路径修复后 | 3 | 7（0） | 7,491 | 10,655 | 10 分 02 秒 | 一次通过 |

按完整 Codex 会话统计。未缓存输入为 `input_tokens - cached_input_tokens`，输出含推理，不重复累加。非零退出包括诊断命令，不等于安装失败次数。平台、镜像和异常不同，不能将耗时差异全部归为脚本改造收益。

## 验证口径与限制

- **纯 P**：输入 16k、输出 1、并发 32、正式 64 条。normal 数据集、服务禁用 radix，核验输入 1,048,576、输出 64、缓存 0。
- **纯 D**：输入 16k、输出 1k、并发 32、正式 64 条。启用 radix，固定单前缀和 `prefix_seed`，`--prefix_test --dp 2 --repeat_rate 100%`。预热后采集目标模型计数，正式输入增量必须等于缓存增量，且符合请求数和输入输出规格。`199/200`、缺失命中证据、分层与总量重复均拒绝。页对齐、末 token 重算和模板增量要按实际计数报告，不能四舍五入。
- 前述 P/D 数字为测试要求和模拟计数，**并非实机性能结果**。实际模型启动、缓存命中、逐条长度、吞吐与原生稳态汇总仍需 S3/S5 在授权窗口验证。现有主会话客户端未改动，原 `codex:misconfigured` 诊断不等于已修复原配置。
- 初次调试中 `pip install -e` 在隔离环境试图联网获取 `nltk==3.8` 而失败。最终路径从固定源码启动 AISBench 官方 CLI；run23 验证了镜像缺少部分 CLI 依赖时的补齐路径。尚未验证完全无依赖的镜像、远端仓库拉取新镜像、权重下载和共享租约。

## 历史版本复核入口

在 skill 所在目录外准备私有场景和 E0 配置，以 `SKILL` 指向该 skill 的绝对路径。已有容器按以下顺序执行：

```bash
python3 -I "$SKILL/tests/test_workflow.py" -v
python3 -I "$SKILL/scripts/e0_bootstrap.py" --config e0.json --apply --json
python3 -I "$SKILL/scripts/render_scripts.py" --result E0_RESULT.json --scenario scenario.json --out scripts
```

分别在目标容器对渲染后的入口执行 `bash -n` 和 `SERVE_DRY_RUN=1` / `BENCH_DRY_RUN=1`。保留配置、回执、日志和哈希在试验目录，通用模板不写入实际地址、代理、挂载源或容器名。
