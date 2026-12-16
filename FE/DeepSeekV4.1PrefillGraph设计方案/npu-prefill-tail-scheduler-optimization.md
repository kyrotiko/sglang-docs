# A5 V4.1 双图的尾部收尾与调度开销

基线为 #120 `c8535f2faa`，分页 SWA、2048 行外图、128 行尾图。用户提供的无 profiler 基线是 19,007.1 t/s/NPU。页表标量读取已删除，Encoder request window 独立验证。两处改动各自与此基线比较。

## 尾部收尾

Breakable 的模型主体返回归一化后输出和 mHC head 前输出。当前外层图恢复完整 extend 布局时会对两者都执行 scatter，并各复制一次到图稳定的输出缓冲。普通生成的 logits 只使用归一化后的行。`CaptureHiddenMode.NULL` 时，`LogitsProcessor` 的 hidden-state 读出不消费 mHC head 前缓冲。NPU V4.1 本地 BCG、无 CP、无 DSpark aux 的此类 capture 将第二个输出固定为 `None`，保持普通输出的完整行布局。BCG 已支持 `None` 输出项，所有 graph shape 都使用 runner 固定的 capture hidden mode。保留 hidden-state 读出和需要固定行布局的已有路径。这一步不改变 128 行注意力或集合通信的执行次序。

## 调度测量

本地组批的 token 打包直接取 `[prefix_len, extend_end)`，避免先复制 `[0, extend_end)` 再丢掉命中前缀。复用现有的 pinned input buffer 和 forward stream 上传。Prefill 元数据已有 host/device 两份对齐的 extend lengths，CPU 元数据从 host list 构造，设备 cumulative Q 从在设备上的长度累加。两条路径都不穿插对等方的新 collective，也不移动结果发布或 KV 读取的依赖。保留异形、缺少对应镜像及非普通 extend 的原有路径。

`run_batch` 结束到下一次开始是 host 区间。设备可能仍在执行上一批队列。按每 rank 所有工作 stream 真实算子区间的并集找空闲，再按公共测量区间求八卡同时空闲。把设备事件和 host 组批、DP 汇合对齐。比较各 rank 的到达时间与 collective 服务时间，区分本地工作、等慢 rank、设备确实缺任务三种情况。已有 overlap loop 在提交当前批后处理上一批，保持涉及结果语义、缓存共享和 collective 的顺序约束。
