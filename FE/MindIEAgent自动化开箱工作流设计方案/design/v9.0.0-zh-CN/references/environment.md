# E0 环境准备与故障恢复

环境 Worker 在协调端的私有目录准备输入和回执，使用统一入口核查目标环境，不额外预探测主机或调研安装脚本。E0 不加载模型、不运行推理。

## 准备

在协调端使用 Python 3.11+，不要求已激活虚拟环境。将 `$SKILL` 设为本地 `npu-model-bringup` 目录的绝对路径，将 `$SKILL/assets/config/e0.example.json` 复制为 `$RUN/e0.json`。将 `target.machine_type` 设为 `A3` 或 `A5`，并指定确切的模型目录和容器内全新工作根目录的绝对路径。`target.alias` 只填 SSH 别名或主机名。参见[配置选项](#配置选项)。严禁将凭据写入 JSON。

若使用已获批的现有容器，将 `image` 和 `privileged` 替换为 `name`。新建容器必须使用可信镜像，且特权模式、主机网络和 IPC 均须获得明确批准。严禁自行编造名称、替换容器或挂载上级目录。缺少输入时与 PM 核实。

在 Windows 上，本地文件用 Git Bash 可识别的路径，`weights_path` 和 `work_root` 始终是目标 Linux 容器的绝对路径。用原 SSH 客户端的 `-G` 检查主机名、端口及批准的代理；若别名没有正确展开就停止，不能改为直连。跨端传文件按字节保留摘要，目标脚本用 LF。

环境 Worker 按用户已有授权填写 `target.npu_mode`，无需用户选择：已授权上卡填 `direct`，未授权上卡则保留 `static-only`。此字段只记录授权，不能扩大权限。E0 本身只做环境准备或检查，不运行模型。

在 Bash 中运行下列入口，Windows 用 Git for Windows 的 Git Bash，不用 WSL 启动器。入口会实际检查 `python`、`python3`，Windows 也检查 `py -3`，只用可用的 3.11+ 解释器启动一次。已有合适的解释器时，也可直接运行 `python -I -B "$SKILL/scripts/e0/e0_bootstrap.py"` 并传入相同参数。按授权选择准备、仅检查或计划。获准准备时运行：

```bash
bash "$SKILL/scripts/e0/bootstrap.sh" --config "$RUN/e0.json" --apply --json
```

- 仅检查时，省略 `--apply`。检查可使用临时文件并在协调端保存回执。不得安装软件、配置资源或初始化运行。若目标端禁止一切写入，包括写入临时空间，则仅制定计划或查阅现有证据，并报告此限制。
- 仅制定计划时，将 `--apply` 替换为 `--dry-run`。只有退出码为 0 才表示 `planned`。配置错误时返回 `blocked`。两种结果都不会写入回执或联系目标端。
- 失败时，保留现有沙箱和 SSH 路由。仅按对应的[恢复步骤](#故障恢复)处理。遇到权限冲突须报告，不得绕过。

## 环境 Worker 交接

检查退出码和打印的状态。完整的环境准备或检查会写入 `E0_RESULT.json`。排查故障时，`--phase <step>` 会执行指定的[恢复步骤](#故障恢复)及其前置步骤，并写入 `E0_RESULT.<step>.json`。步骤失败时退出码为 1。配置错误时退出码为 2，不生成新回执。

对照完整回执和获批的任务核实以下字段。另行记录缺失的上下文，并保留回执。

- 把 `evidence.local.python` 作为后续协调端命令的 `E0_PYTHON` 可执行路径（不是命令行字符串），不带入目标容器。
- MindIE-Agent 版本、CLI 路径、客户端集成正常且 doctor 检查通过。记录所有隐私问题的修复措施。即使回退到 CLI 查询知识库，客户端集成也必须正常。
- 已核实的 SSH 目标地址、主机指纹和认证方式，不含任何密钥等敏感信息。检查 `npu-smi` 显示的健康状态、占用情况、物理封装和逻辑 ID。E0 检查整台主机的设备映射。后续作业只能使用获授权的 ID。
- 容器和镜像 ID、挂载、只读权重、Python、`torch_npu`、CANN、设备数量、仓库锁定版本、AISBench 验证结果及协调端的两个知识库。
- `evidence.accuracy` 必须为 `runtime=container`，核实目标容器 ID、EvalScope 版本和可执行文件、数据集版本、目录、摘要及 198 题离线加载。不得在协调端安装 EvalScope，E0 不执行推理。

只有完整执行 `--apply`、退出码为 0、`phase=all, status=ok` 且 E0 之后还有工作时，才初始化 `trials/`、`reports/` 和 `CONTEXT.md`，将它们与 `e0.json` 一同放在协调端的 `$RUN` 目录下。记录回执路径与摘要、两端的根目录，以及实际导入与预期的任何偏差。使用开启严格校验的 SSH 和原生 Docker，按已核实的 ID 进入目标容器，仅创建执行目录 `$REMOTE_RUN=<work_root>/<run_id>`。严禁为新运行复用已有目录。

返回状态、退出码、回执路径和 `sha256sum E0_RESULT.json` 的结果（如已生成回执）、两端分别标明归属的路径和本地上下文摘要（如已初始化），以及所有阻塞项或下一步操作。安装日志和资源清单须保密。

## PM 核验回执

完整准备或检查成功后，PM 在协调端用环境 Worker 交回的原始摘要核验回执。将 `RECEIPT_SHA256` 设为交接时记录的摘要，不用刚读到的文件重新计算一个值代替它。

```bash
bash "$SKILL/scripts/e0/bootstrap.sh" --config "$RUN/e0.json" --handoff "$RECEIPT_SHA256" --json
```

核验命令必须以 0 退出，且结果为 `phase=all, status=ok`。核对操作类型、实际 SSH 目标（包括覆盖设置）、授权范围、镜像、容器、权重和路径。摘要一致不代表回执仍然有效，也不证明操作已获授权。若不匹配，保留原件，交回环境 Worker 按[交接失败](#交接失败)处理。

## 配置选项

- 按需分别设置 `target.user`、`target.port`、`target.ssh_config` 和 `target.identity_file`。指定 `target.host` 后，SSH 将使用该地址作为目标，覆盖别名。核实实际生效的端点和路由。
- Codex 可自动检测客户端。其他情况下，将 `mindie.client` 设为集成 ID，例如 `cc`。按需使用 `mindie.bin`、可信离线目录 `mindie.bundle_dir`（须包含 `install.py`），或设置 `mindie.auto_install=false`。
- 使用现有容器时，可选用 `container.image` 检查其镜像 ID。`container.approved_mounts` 中仅按 `source:destination:ro|rw` 格式列出已通过审查的额外挂载。`work_root` 须与所有挂载分开。
- 设置 `model.served_model_name` 和 `aisbench.host_ip`、`aisbench.host_port`、`aisbench.pod_info` 以配置压测客户端。`work_root/aisbench/bin/ais_bench` 启动器使用镜像自带的 Python 和 `aisbench/lib` 下的私有 wheel 包。E0 检查 GSM8K 和流式处理相关模块的导入情况，以及模型级流式设置。
- 在协调端设置 `kb.root`。使用 `{ "url": "...", "ref": "..." }` 覆盖 `repos.sglang`、`repos.sgl-kernel-npu`、`repos.ops-transformer`、`aisbench.benchmark`、`aisbench.tools`、`kb.repos.sglang-kb` 或 `kb.repos.cannbot-knowledge` 的配置。在执行克隆的机器上使用绝对路径 `file:///...` 指定镜像源。保留已锁定版本的干净检出。`ops-transformer` 优先使用与 CANN 匹配的分支，该分支不可用时回退到 `master`。保留原始仓库回执以供离线检查，或显式指定已核实的 ref。

### 准确率评测准备

E0 只在经核验的目标容器中检查 EvalScope 客户端、规则判分器、报告 API 和离线适配器。`--phase accuracy` 会重新检查主机和现有容器。使用 `--apply` 时，E0 可从协调端部署锁定版本的 [GPQA-Diamond 数据文件 train.jsonl](https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond)。离线准备时，预先将文件放在 `accuracy/gpqa_diamond/` 下，该相对路径以 `e0.json` 所在目录为准。严禁覆盖有冲突的数据。

复用能通过检查的容器内版本。仅当未安装且指定 `--apply` 时，才用该容器的 `python3 -m pip` 在默认安装路径补装 `evalscope==1.16.0`，约束已安装包的版本。离线准备应在目标容器配置可信的 pip 软件源或 wheel 目录。检查模式不安装、不传数据。已有安装不兼容、入口缺失或依赖冲突时，报告具体阻塞；不替换推理依赖，不回退到本地。

## 故障恢复

环境准备失败时，查看打印结果中的 `blockers[].step`。下表的步骤编号与脚本诊断信息对应。配置错误不会生成新回执。重试前，在协调端保留原始错误、退出码和证据。同一阶段会写入同名文件。保持本次运行绑定的目标、镜像、权重和工作根目录不变。如需变更，必须另用独立目录，重新执行获授权的环境准备。单个阶段的检查不能替代完整回执。

| 步骤 | 故障 | 恢复方法 |
| --- | --- | --- |
| E0.1 `local` | 缺少 Python、安装程序或客户端 | 核实 Python 3.11+、Git、Bash、tar、curl 和 SSH。Windows 排除商店占位程序；确认 Git for Windows 在 PATH 中，`mindie.bin` 优先指定无 `.cmd` 后缀的启动器。检查[客户端与安装程序设置](#配置选项)。严禁为解决某项集成缺失而安装其他客户端。 |
| E0.1 `local` | doctor 报告集成配置错误或隐私检查失败 | 仅查看未通过的 doctor 检查项。获得许可后修复所选客户端。全新安装时，遇到 `consent_schema_invalid` 就按“仅限本地”处理。不得更改现有的用户同意设置或共享数据。若 MCP 需要重启，待 doctor 检查通过后使用 CLI。 |
| E0.2 `host` | Windows 终端能连接，Worker 却无法认证 | `ssh -G` 只能检查配置，不能证明登录成功。在终端与 Worker 中用相同的 SSH 程序、路由和只读命令验证。`Load key: Permission denied` 指向本地密钥访问权限；`ssh_fetch_identitylist: communication with agent failed` 指向与 SSH Agent 的通信。SSH Agent 并非必需。若使用已获批且限定目标的 Agent，设置 `IdentitiesOnly yes` 时用 `IdentityFile` 指定对应公钥。若 Worker 仍无法认证，向用户报告权限边界。禁止复制私钥、放宽访问权限或自行更改沙箱。 |
| E0.2 `host` | SSH 连接失败或原生工具无法列出资源清单 | 检查获批的 SSH 别名、指纹、用户及代理路由（`target.ssh_config`）。比对 `npu-smi info -l` 的输出、`npu-smi info` 中的健康状态和进程行，以及 `/dev/davinci*` 设备节点。若输出有差异，须先修复解析逻辑再进行计算。严禁关闭主机密钥检查、将凭据记入日志、修改主机上的 Python 或假定状态未知的设备空闲。 |
| E0.3 `container` | 缺少镜像、权重或权限 | 新建容器时，确认镜像可信，并确认特权模式和主机网络/IPC 设置。使用现有容器时，使用获批且正在运行的容器名。缺少权重时，须有获批的目标位置、来源和版本，并检查可用空间和清单。仅以只读方式挂载确切的模型目录。严禁扩大挂载范围。 |
| E0.3 `container` | 平台不符或 Docker 磁盘已满 | 确认平台是 A3 还是 A5/950，并核实确切的镜像，不得换用其他镜像。分别检查 DockerRootDir 和权重实际挂载点的可用空间。严禁为通过检查而占用预留块、清理共享资源或更改挂载。 |
| E0.3 `container` | 创建响应丢失或身份冲突 | 保留 `E0_CONTAINER.json` 并原地重试，核对标签、ID 和镜像是否一致。仅使用原生 Docker。严禁删除、重命名、替换或重启其他容器。仅凭主机 Toolkit 不同，不能判定创建失败。 |
| E0.3 `container` | 设备数量不符、`-8020` 或告警 | 比对主机设备数、映射设备数和运行时设备数。检查回执中的 `hal_library`。`devlib/device` 可能先于挂载的驱动加载，导致该驱动未生效。保留 CANN 路径，按进程测试库的加载顺序。严禁转储环境、在主机上写调试文件、修改系统库或添加符号链接。保留首次错误。问题解决前不得执行重置或运行 NPU 作业。 |
| E0.4 `repos` / E0.6 `kb` | Windows 下 Git 报 `missing config value GIT_CONFIG_VALUE_n` | Windows PowerShell 5.1 会删除赋值为 `''` 的环境变量。检查 `GIT_CONFIG_COUNT` 范围内每个序号的键和值是否都存在，不打印内容。去掉不必要的覆盖项。确需传入空值时，使用单次 Git 命令选项或保留必要策略的私有配置文件。不得修改全局设置或关闭 TLS 校验。 |
| E0.4 `repos` | 缺少 ref、检出目录有本地改动或网络故障 | 保留本地改动和锁定版本。使用获批的镜像源并显式指定 ref。与容器内的 CANN 版本保持匹配。离线检出可省略由 LFS 管理的图表。 |
| E0.5 `benchmark` | 缺少依赖或 CLI 选项 | 检查私有启动器、GSM8K 和流式客户端的导入情况、两个 CLI 及 `config.py`。仅在私有压测目录下使用兼容的 wheel 包。保留已修改的模板。 |
| E0.6 `kb` | 缺少知识库或检出失败 | 检查协调端的两个仓库及其锁定版本。保留本地改动，必要时使用获批的镜像源并显式指定 ref。 |
| E0.7 `accuracy` | 缺少 EvalScope 或 GPQA 数据有误 | 按[准确率评测准备](#准确率评测准备)操作。区分客户端缺失、数据缺失、文件冲突和 SSH 故障。获得授权后，在已核实的容器中重试受影响的步骤，并重新执行完整命令。E0 期间严禁替换数据集、更改推理依赖或评分。 |

### 交接失败

若环境准备成功后**交接**失败，保留原始配置、绑定关系、回执原始字节和 SHA256。检查命令、文件路径、生成端和验证端的版本。在单独的代码版本中修复验证端缺陷，以只读方式重放原始回执。严禁为通过验证而编辑回执、重命名字段或换用新摘要。不得因验证端故障而重新安装或重新配置资源。
