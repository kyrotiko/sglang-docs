# 按模型组织的运行脚本

调试、复现和性能测试用的启动、压测、校验脚本都保存在 `scripts/<完整模型名>/`。保留 `-w4a8` 等量化后缀，同一模型有多个场景时再按场景分目录。跨模型通用工具放在 `scripts/` 根目录。

- **先在仓库写脚本**，同步到目标机器后再运行。若在机器上改过脚本，结束时把实际运行的版本同步回来。
- **先在机器上调试**，调试结束后把实际运行的脚本和所需的辅助文件同步回仓库对应的模型目录。

压测参数固定在脚本中，每个场景提供无需传参的入口，实测日志与对应版本一起留存。复现报错时保留原始脚本，需要试改时另存一份。

下文的命令均从 `sglang-docs` 仓库根目录执行。

## 通用工具

在 Ascend 宿主机执行 `bash scripts/create_container.sh`，从本机镜像中按序号选择，输入容器名（默认 `yy_test`）。[容器创建脚本](create_container.sh)使用特权模式和宿主机网络，请只选择可信镜像。重建前先备份容器可写层；输入同名容器的完整名称确认后，脚本会先启动新容器检查设备，再切换名称并移除旧容器。

## DeepSeek-V4.1-Flash-1017-w4a8

在已配置好 Ascend、SGLang、`sgl_kernel_npu`、Mooncake 和 MemFabric 的 A3 容器内运行 [CP8 + MegaMoE + Mooncake 启动脚本](DeepSeek-V4.1-Flash-1017-w4a8/serve_a3_cp8_megamoe_mooncake.sh)：

```bash
bash scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve_a3_cp8_megamoe_mooncake.sh
```

这是保留原文的报错复现脚本。它使用当前 Python 环境，脚本中指定 SGLang 源码和 SLI17092 补丁的配置已被注释。权重路径为 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`。单机 TP16、Attention DP2、CP8，服务监听 `127.0.0.1:30000`，Mooncake 使用 `50051` 和 `39003` 端口。

## DeepSeek-V4.1-Flash-1017

在 Ascend A5 单机 8 卡容器内运行[普通启动脚本](DeepSeek-V4.1-Flash-1017/serve.sh)。权重路径为 `/mnt/share/weight/DeepSeek-V4.1-Flash-1017`，本地服务监听 `127.0.0.1:30000`。

```bash
bash scripts/DeepSeek-V4.1-Flash-1017/serve.sh
```
