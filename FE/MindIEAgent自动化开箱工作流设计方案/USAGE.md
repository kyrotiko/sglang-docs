# 用 Codex 启动 NPU 模型开箱

## 这个 skill 会做什么？

你提供模型权重目录、目标机器和可信镜像，Codex 通过 SSH 在授权范围内完成以下工作：

1. **准备环境**：检查 NPU 和容器，准备 SGLang、知识库、压测工具和评测题集。
2. **适配模型**：分析模型结构和量化格式，遇到加载失败、缺算子等问题时，查阅知识库和源码，修改代码并复测。
3. **验证服务**：启动文本推理服务，用真实问答检查回答是否正常，验证并发请求和缓存复用。
4. **测试和优化性能**：用 AISBench 分开测预填充（P）和解码（D），通过 profiling 定位瓶颈，尝试并行策略、图执行、投机推理和融合算子等优化，再对比实测效果。
5. **验收和交付**：在最终配置上用 EvalScope 跑完 GPQA-Diamond 全部 198 题，汇总准确率、性能、代码补丁、复现脚本和未解决的问题，默认验收后停服。

## 1. 下载并复制 skill

下载 [kyrotiko/sglang 的 `feat/npu-model-bringup-skill` 分支](https://github.com/kyrotiko/sglang/tree/feat/npu-model-bringup-skill)，将仓库里的 `.agents/skills/npu-model-bringup/` 整个目录复制到 `~/.codex/skills/` 下。

在运行 Codex 的环境里执行（如果 Codex 跑在本机 Docker 里，就在该容器内执行）：

```bash
git clone --depth 1 -b feat/npu-model-bringup-skill https://github.com/kyrotiko/sglang.git sglang-bringup
mkdir -p ~/.codex/skills
cp -R sglang-bringup/.agents/skills/npu-model-bringup ~/.codex/skills/
```

## 2. 给 Codex 发提示词

新开一个 Codex 会话，把下面的尖括号替换成实际值后发送：

```text
$npu-model-bringup 通过 SSH 连接 <A3 或 A5> 机器 <SSH 别名>，完整开箱 <模型全名及量化规格>，只做文本推理。
授权使用 <可信镜像完整地址> 新建特权容器，使用 host 网络和 IPC，用户数据仅只读挂载 <目标机上的模型目录> 到同一路径。
允许安装依赖、全卡适配、测试和调优，按默认标准执行到 S6。不干扰其他任务，不发布。
```
