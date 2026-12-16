# 按模型组织的运行脚本

模型专用脚本放在 `scripts/<模型名>/`，量化版本使用完整模型名。一个模型有多个测试场景时，再按场景分目录，保留对应的启动、压测、校验脚本及实测日志。跨模型通用工具放在 `scripts/` 根目录。

下文的命令均从 `sglang-docs` 仓库根目录执行。

## 通用工具

在 Ascend 宿主机执行 `bash scripts/create_container.sh`，从本机镜像中按序号选择，输入容器名（默认 `yy_test`）。使用特权模式和宿主机网络，请只选择可信镜像。重建前先备份容器可写层；输入同名容器的完整名称确认后，脚本会先启动新容器检查设备，再切换名称并移除旧容器。

## DeepSeek-V4.1-Flash-1017-w4a8

在已配置好 Ascend、SGLang、`sgl_kernel_npu`、Mooncake 和 MemFabric 的 A3 容器内运行 [CP8 + MegaMoE + Mooncake 启动脚本](DeepSeek-V4.1-Flash-1017-w4a8/serve_a3_cp8_megamoe_mooncake.sh)：

```bash
bash scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve_a3_cp8_megamoe_mooncake.sh
```

脚本使用当前 Python 环境，不会自动加载 SLI17092 补丁。权重路径为 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`。单机 TP16、Attention DP2、CP8，服务监听 `127.0.0.1:30000`，Mooncake 使用 `50051` 和 `39003` 端口。

## DeepSeek-V4.1-Flash-1017

| 测试场景 | 拓扑 | 负载口径 | 最佳实测吞吐 | 文档与归档 |
| --- | --- | --- | ---: | --- |
| 单机 8 卡 A5 混部（最优配置 `mixed-cfg10b`） | 1×8 Ascend 950DT（TP8 / EP8 / DP8） | 1M 输入 / 1K 输出 / 90% 命中 | **`313.94 token/s`**（`C=128`，单卡 `39.24 tok/s`） | [`DeepSeek-V4.1-Flash-1017/a5-8npu-mixed-1m-1k-hit90/`](DeepSeek-V4.1-Flash-1017/a5-8npu-mixed-1m-1k-hit90/README.md) |
| 双机 16 卡 A5 1P1D（基线） | 2×8 Ascend 950DT（1P1D，`device_urma`） | 1M 输入 / 1K 输出 / 99% 命中 | **`342.66 token/s`**（`C=24`） | [`DeepSeek-V4.1-Flash-1017/a5-1p1d-1m-1k-hit99/`](DeepSeek-V4.1-Flash-1017/a5-1p1d-1m-1k-hit99/README.md) |
| 双机 A5 PD：16K 纯 P / 纯 D | 每角色 8× Ascend 950DT | 纯 P：16K 零命中；纯 D：16K 上下文 / 1K 输出 | 稳态：纯 P **85,177.39 输入 token/s**（C=32）；纯 D **7,216.49 输出 token/s**（C=160） | [16K 纯 P / 纯 D](DeepSeek-V4.1-Flash-1017/a5-1p1d-16k-pure-p-d/README.md) |
| 单机 A5：MegaMoE 离线 Prefill | 1×8 Ascend 950DT（Attention DP8 / EP8 / CP1） | 128K 输入 / 124K 命中 / 4K 新算 | 正式复测 **21,172.71 新算 token/s/卡**，较 AllGather +35.80% | [4K Prefill 与 Device Free](DeepSeek-V4.1-Flash-1017/a5-8npu-128k-4k-megamoe-prefill/README.md) |
