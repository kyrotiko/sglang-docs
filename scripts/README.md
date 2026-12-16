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

在 Ascend A5 单机 8 卡容器内，使用 `/mnt/share/weight/DeepSeek-V4.1-Flash-1017` 权重启动本地服务（`127.0.0.1:30000`）：

```bash
bash scripts/DeepSeek-V4.1-Flash-1017/serve.sh
```
