# 按模型组织的运行脚本

模型脚本先按完整模型名（含 `-w4a8` 等量化后缀）分目录，再按用途放置：

- `scripts/<完整模型名>/serve/`：启动推理服务的脚本。
- `scripts/<完整模型名>/bench/`：压测客户端和结果校验脚本。

同一用途有多个场景时，再在 `serve/` 或 `bench/` 下按场景分目录。跨模型通用工具放在 `scripts/` 根目录。

- **先在仓库写脚本**，同步到目标机器后再运行。若在机器上改过脚本，结束时把实际运行的版本同步回来。
- **先在机器上调试**，调试结束后把实际运行的脚本和所需的辅助文件同步回仓库对应的模型目录。

压测参数固定在脚本中，每个场景提供无需传参的入口，实测日志与对应版本一起留存。复现报错时保留原始脚本，需要试改时另存一份。

下文的命令均从 `sglang-docs` 仓库根目录执行。

## 通用工具

在 Ascend 宿主机执行 `bash scripts/create_container.sh`。[容器创建脚本](create_container.sh)使用特权模式和宿主机网络，请只选择可信镜像。

**连续按三次回车会选择列表第 1 个镜像、使用默认容器名 `yy_test`，并确认创建或重建。** 也可以输入其他镜像序号或容器名。选镜像时输入 `q` 退出，最后确认时输入 `n` 取消。

同名容器已存在时，脚本会先显示旧容器及其挂载。确认重建后，新容器通过镜像和设备检查才会替换旧容器。**旧容器会被停止并删除，未挂载的文件会丢失，请提前备份。**

新容器在 `docker ps` 中显示所选的 `仓库名:标签`。无标签镜像使用 ID。已创建的容器保留原有显示。

## DeepSeek-V4.1-Flash-1017-w4a8

以下脚本在已配置 Ascend、SGLang 和 `sgl_kernel_npu` 的 A3 单机 8 卡容器内运行，使用当前 Python 环境，不自动加载 SLI17092 补丁。权重路径为 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`，服务监听 `127.0.0.1:30000`，一次只运行一个入口。

### 普通启动：DSpark，仅设备端缓存

[DSpark 启动脚本](DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_dspark.sh) 使用 TP16、EP16、Attention DP16，不开预填充 CP。保留设备端前缀缓存，不启用主机 L2 或外部 L3，无需启动 Mooncake。草稿权重随主模型提供，每轮提出 5 个候选 token。B069 的 DSpark 在 Attention DP 下要求开启 DP LM Head。

```bash
bash scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_dspark.sh
```

### Mooncake 对照：CP8 + MegaMoE

这两份脚本均可独立运行，行号对齐，方便直接比较。它们使用 TP16、Attention DP2、CP8 和相同的 Mooncake 容量，Mooncake 使用 `50051` 和 `39003` 端口。原始版还需要 MemFabric。

- **原始版**：[CP8 + MegaMoE + Mooncake 复现脚本](DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_cp8_megamoe_mooncake.sh) 保留原文。预热成功后，单请求解码仍可能卡住。
- **最终版**：[Mooncake TCP 启动脚本](DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_cp8_megamoe_mooncake_tcp.sh) 关闭 DP LM Head，并将 Mooncake 传输从 MemFabric `device_sdma` 改为本机 TCP。该配置在 B069.post2 上通过单条、双条生成和聊天接口测试，不能作为 `device_sdma` 的性能基线。

在 Git Bash 或 Linux 下查看逐行差异：

```bash
diff -u scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_cp8_megamoe_mooncake{,_tcp}.sh
```

启动最终版：

```bash
bash scripts/DeepSeek-V4.1-Flash-1017-w4a8/serve/serve_a3_cp8_megamoe_mooncake_tcp.sh
```

## DeepSeek-V4.1-Flash-1017

在 Ascend A5 单机 8 卡容器内运行[普通启动脚本](DeepSeek-V4.1-Flash-1017/serve/serve.sh)。权重路径为 `/mnt/share/weight/DeepSeek-V4.1-Flash-1017`，本地服务监听 `127.0.0.1:30000`。

```bash
bash scripts/DeepSeek-V4.1-Flash-1017/serve/serve.sh
```
