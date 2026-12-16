# V4.1 Prefill Graph 移植到 dsv41-perf-1202

基线是 `randgun/sglang:dsv41-perf-1202@f59baf76b4`。在独立 worktree 上移植社区 #52427。社区 #53732 的三项行为已由 `54bf9c6b07` 和 `9b16fa3695` 引入，纳入回归验证。

V4.1 捕获只覆盖 Ascend 950 的 target prefill。沿用 [原设计](design.md) 的固定地址、单请求和 source/attention 同时捕获约束。V4.1 的 dispatch、window、压缩行布局由目标分支的现有 V4.1 metadata 逻辑计算，固定容器只负责容量、刷新、绑定和过期行清理。复用目标分支的 device-only API 和每个 kernel 自己的 metadata ABI，不恢复 host mirror。

目标分支另有 encoder SWA request window、decoder SWA late-layer tail 和 DSpark verify metadata。前两种 bounded replay 会改变原设计的页表或行拓扑，继续走原有 eager attention/source 路径。DSpark verify 沿用目标分支独立的 decode graph 路径。DP 调度在补齐行和模式转换前投票。任何 rank idle、MIXED、待转成 EXTEND 的 decode，以及超上下文的输入都会让整组走 eager。启用 HiCache 时，固定 metadata replay 在访问第一个捕获的 KV 算子前等待本轮最后一层加载完成。

CPU 验证覆盖固定地址和重放刷新、ratio-1/2 列表、candidate 和普通 dispatch、共享 index source、bounded replay 和 DP 准入、V4 原契约、DSpark verify 以及 #53732 的 ABI、AllGather 和 DSA 回归。组合图的 capture/replay、精度和性能待 A5 验证。
