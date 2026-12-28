# 用 Codex 启动 NPU 模型开箱

## 这个 skill 会做什么？

你提供模型权重目录、目标机器和可信镜像，Codex 通过 SSH 在授权范围内完成以下工作：

1. **准备环境**：检查 NPU 和容器，准备 SGLang、知识库、压测工具和评测题集。
2. **适配模型**：分析模型结构和量化格式，遇到加载失败、缺算子等问题时，查阅知识库和源码，修改代码并复测。
3. **验证服务**：启动文本推理服务，用真实问答检查回答是否正常，验证并发请求和缓存复用。
4. **测试和优化性能**：用 AISBench 分开测预填充（P）和解码（D），通过 profiling 定位瓶颈，尝试并行策略、图执行、投机推理和融合算子等优化，再对比实测效果。
5. **验收和交付**：在最终配置上用 EvalScope 跑完 GPQA-Diamond 全部 198 题，汇总准确率、性能、代码补丁、复现脚本和未解决的问题，默认验收后停服。

## 1. 在 SGLang 仓库根目录启动 Codex

在运行 Codex 的机器上执行。若 Codex 跑在本机 Docker 里，就在该容器内执行，目标 NPU 机器只需能通过 SSH 访问。

从 v7 起，Codex 会告诉你本轮本地目录。到那里查看 `STATE.md`、`trials/` 和 `reports/`，补丁和复现脚本也在那里。使用临时 Docker 时，删除容器前先保存这些文件。

```bash
git clone --single-branch -b feat/npu-model-bringup-skill https://github.com/kyrotiko/sglang.git sglang-bringup
cd sglang-bringup
codex
```

[这个分支](https://github.com/kyrotiko/sglang/tree/feat/npu-model-bringup-skill)已包含 `.agents/skills/npu-model-bringup/`，不用复制到全局目录。其他 Agent 也用仓库根目录作为工作目录，以便查阅项目规则、同级 skill、模型文档和源码。

## 2. 给 Codex 发提示词

在 Codex 会话中，把下面的尖括号替换成实际值后发送：

```text
$npu-model-bringup 通过 SSH 连接 <A3 或 A5> 机器 <SSH 别名>，完整开箱 <模型全名及量化规格>，只做文本推理。
授权使用 <可信镜像完整地址> 新建特权容器，使用 host 网络和 IPC，用户数据仅只读挂载 <目标机上的模型目录> 到同一路径。
允许安装依赖、全卡适配、测试和调优，按默认标准执行到 S6。不干扰其他任务，不发布。
```
