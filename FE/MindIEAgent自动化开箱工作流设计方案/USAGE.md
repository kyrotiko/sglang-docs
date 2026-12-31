# 使用 npu-model-bringup 启动 NPU 模型开箱

## 这个 skill 会做什么？

你提供模型权重目录、目标机器和可信镜像，Agent 通过 SSH 在授权范围内完成以下工作：

1. **准备环境**：检查 NPU 和容器，准备 SGLang、知识库、压测工具和评测题集。
2. **适配模型**：分析模型结构和量化格式，遇到加载失败、缺算子等问题时，查阅知识库和源码，修改代码并复测。
3. **验证服务**：启动文本推理服务，用真实问答检查回答是否正常，验证并发请求和缓存复用。
4. **测试和优化性能。** 用 AISBench 分开测纯 P 和纯 D。两边可以用不同的启动参数和压测参数，分别从并发 32 起寻找延迟达标时的最高实测吞吐。
5. **验收和交付。** 分别交付 P、D 的启动脚本、压测脚本和成绩。用 EvalScope 对最终推理路径做 GPQA-Diamond 全量 198 题验收，汇总准确率、补丁和未解决的问题，默认验收后停服。

## 1. 在 SGLang 仓库根目录启动 Agent

在协调端执行。若 Agent 跑在本机 Docker 里，就在该容器内执行，目标 NPU 机器只需能通过 SSH 访问。

Agent 会告诉你本轮本地目录。到那里查看 `STATE.md`、`trials/` 和 `reports/`，补丁和复现脚本也在那里。使用临时 Docker 时，删除容器前先保存这些文件。

```bash
git clone --single-branch -b main https://github.com/sgl-project/sglang.git sglang-bringup
cd sglang-bringup
```

[上游 main](https://github.com/sgl-project/sglang/tree/main/.agents/skills/npu-model-bringup) 已包含 `.agents/skills/npu-model-bringup/`，不用复制到全局目录。用你选择的 Agent 打开这个工作目录，以便查阅项目规则、同级 skill、模型文档和源码。

## 2. 发起开箱

在当前会话中，把下面的尖括号替换成实际值后发送：

```text
使用仓库中的 .agents/skills/npu-model-bringup/SKILL.md，通过 SSH 连接 <A3 或 A5> 机器 <SSH 别名>，完整开箱 <模型全名及量化规格>，只做文本推理。
授权使用 <可信镜像完整地址> 新建特权容器，使用 host 网络和 IPC，用户数据仅只读挂载 <目标机上的模型目录> 到同一路径。
允许安装依赖、全卡适配、测试和调优，按默认标准执行到 S6。不干扰其他任务，不发布。
```

**可选的[本地过程看板](design/bringup-dashboard.md)** 上游 `main` 已合入基础工作流。看板仍在开发分支，需要使用包含 `scripts/dashboard.py` 的 Skill 版本。希望查看过程时，在提示词末尾加一句「请提供可视化看板」。本机桌面环境会在看板就绪后自动打开默认浏览器，Agent 也会发来链接。如果只想拿到链接，可再加一句「不要自动打开浏览器」。未请求看板时默认不开端口。
