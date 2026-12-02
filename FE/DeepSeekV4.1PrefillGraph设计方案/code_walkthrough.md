# DeepSeek V4.1 Prefill Graph：代码逐行说明

分支：`dsv41-a5-graph`，tip `4a4c4b77bb`。
基线：`origin/main@75d24d4133`。
范围：相对基线的 7 个提交、4 个文件、`1332 insertions / 264 deletions`。本文解释**每一处新增、修改和删除**；未改动的行只在需要上下文时出现。

| 文件 | 变更 |
| --- | ---: |
| `python/sglang/srt/hardware_backend/npu/attention/dsv4_prefill_graph.py` | +480 / -111 |
| `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py` | +426 / -153 |
| `test/registered/unit/npu/attention/test_npu_dsv41_low_ratio_backend.py` | +422 / -0 |
| `test/registered/unit/npu/graph_runner/test_dsv4_prefill_graph_metadata.py` | +4 / -0 |

## 0. 七个提交各自做了什么

| 提交 | 内容 | 读法 |
| --- | --- | --- |
| `931fc957a2` `[Feat]` | 加入 V4.1 固定 metadata、纯 helper、source/attention 成对路由、准入和测试 | 主体 |
| `a74b594a02` `[Fix]` | consumer 层不再按自身 layer id 找 top-k，而是找最近的同 ratio index source | 只改 `_low_ratio_index_topk`、`_forward_low_ratio_attention` 和对应测试 |
| `e310a2da41` `[Refactor]` | 把单一 `Dsv4PrefillGraphMetadata` 拆成共享基类 + `Dsv4PrefillGraphMetadata` / `Dsv41PrefillGraphMetadata` | 纯搬移 + 结构整理，行为不变 |
| `6f88971eba` `[Refactor]` | 删除 `_DSV41_PREFILL_GRAPH_CONTRACT_READY` 全局开关，能力 predicate 成为唯一闸门 | 删代码 |
| `fad3c7164c` `[Test]` | A3（非 arch35）能力用例改为断言 eager 回退，不再期望抛错 | 跟随上游 #50205 |
| `fe35b4a4b1` `[Refactor]` | 页表宽度改用 `req_to_token_pool.row_width`，跟随上游 #53249 | 跟随上游接口 |
| `4a4c4b77bb` `[Refactor]` | 去重低比例行填充、sentinel、dispatch 构造、kernel metadata 分配和 idle 标量重置 | 纯重构，行为不变 |

因此：**功能逻辑主要在 commit 1，top-k 解析修正看 commit 2，类结构看 commit 3，开关清理看 commit 4；commit 5/6 是上游行为对齐，commit 7 是去重。** 本文按最终代码（commit 7）讲解，并在相关处标注它属于哪个提交。

---

## 1. `dsv4_prefill_graph.py`

这个模块是“固定 metadata 容器”的唯一所有者。它只做三件事：

1. capture 时按 bucket 容量分配所有固定 tensor；
2. replay 时把这些 tensor 原地刷新；
3. 把固定 tensor 绑到 `ForwardMetadata` 上，让图内 kernel 按地址读取。

模块内不允许在 capture 后替换 tensor 对象（只允许 `copy_` / `fill_` / 切片赋值）。

### 1.1 模块 docstring（新增，L14-L41）

```python
# L21-L29：说明两个模型代际的协议不同，必须分成两个具体类：
#   V4  -> ratio 4/128、c4/c128、explicit state table、四个 V4 dispatch key
#   V4.1 -> ratio 1/2、逐 token/compact 行、cycle bank、window/cmp 长度、QLI/QSLI/candidate
# L31-L35：说明基类只保留两代语义完全相同的操作：
#   共享序列标量分配、capture/replay 入口、逐层 top-k staging、
#   kernel metadata 分配与原地拷贝、idle 标量重置、公共绑定。
# 结论：协议布局、sentinel、生命周期留在具体类，避免两个代际互相“借字段”。
```

### 1.2 导入与常量（L43-L67）

```python
import abc
# 新增 abc（commit 3）：基类要用 abc.ABC + @abstractmethod 把四个扩展点固定下来。

MAX_PREFILL_GRAPH_REQS = 1
# 未改：每次 replay 只允许 1 个请求。提高它需要算子接受零长度 request slot，尚未验证。

_KERNEL_METADATA_KEYS = (...)
# 未改：V4 的四个固定 dispatch key。V4.1 不读它，V4.1 的 key 从 capture seed 动态学习。

_MIN_KERNEL_METADATA_INTS = 1024
# 未改：kernel metadata 每个 key 的最小 int32 容量；实际取 max(1024, seed.numel())。
```

V4.1 的 `-1` skip sentinel **不在本模块定义**（commit 7）。唯一所有者是
`ascend_dsv4_backend.py` 的 `_DSV41_SLOT_SKIP`，容器通过
`backend._DSV41_SLOT_SKIP` 读取。原先这里另有一份 `-1`，两处定义一旦漂移，
writer 和 graph 刷新会静默使用不同的 sentinel。

### 1.3 共享 helper（L70-L107，未改，但新代码全部依赖）

```python
def compress_capacity(num_tokens, ratio, max_reqs):
    return min(num_tokens, num_tokens // ratio + max_reqs)
# 融合 compressor 的输出行数上限：T//ratio 个完整组 + 最多 max_reqs 个未完成 pair。
# V4/V4.1 的 c{ratio} positions/locs 都按这个容量分配。

def _copy_1d(dst, src):
    # src is None -> 整块清零（capture 的 loc 用）
    # 否则拷贝 min(len(src), len(dst))，尾部清零（较短请求不能读上一轮尾巴）
    ...

def _copy_cu(dst, src):
    # 拷贝 cu；dst 比 src 长时，用 src 最后一个值填充剩余槽。
    # 这样多出来的 request slot 是“零长度请求”，而不是复制 request 0 的区间。

def _copy_table(dst, src, name):
    # 先清零；live 表比固定表大时直接报错（不截断）；
    # 否则只拷贝左上角 rows x cols，其余保持 0（保留页）。
```

### 1.4 基类 `_Dsv4PrefillGraphMetadataBase`（新增，commit 3，L108-L283）

#### 类属性与 `__init__`（L108-L133）

```python
metadata: ForwardMetadata          # capture 时绑定的那个 ForwardMetadata（图读它）
num_tokens: int                    # 当前 bucket 的 T_cap
max_reqs: int                      # MAX_PREFILL_GRAPH_REQS
actual_q / actual_q_pa / actual_kv # 固定 int32 序列标量
seqused / start_pos
kernel_metadata: Dict[str, Tensor] # 固定 dispatch 表，按 key 原地刷新
topk_by_layer: Dict[int, Tensor]   # layer_id -> 该层 indexer 的图内输出对象

def __init__(self):
    self.metadata = None           # 由 allocate() 赋值为 seed
    self.num_tokens = 0            # 由 allocate() 赋值
    self.max_reqs = 0
    self.topk_by_layer = {}
    # 具体协议字段（positions/locs/页表等）由子类 __init__ 建立。
```

#### `allocate`（L134-L156）

```python
@classmethod
def allocate(cls, *, backend, seed, num_tokens):
    state = cls()                            # 实例化“当前代际”的具体类
    state.metadata = seed                    # capture 用的 eager metadata 对象
    state.num_tokens = num_tokens            # bucket 容量，不是 live 长度
    state.max_reqs = MAX_PREFILL_GRAPH_REQS  # 1
    state._allocate_sequence_scalars(backend)  # 先分配两代共享的 cu/KV/seqused/start_pos
    state._allocate_fields(backend=backend, seed=seed)  # 子类分配协议字段
    state.fill(backend=backend, live=seed, forward_batch=None)  # 用 capture 值填一遍
    state._bind(seed)                        # 把 seed 的字段换成固定 tensor
    return state
```

要点：

- `seed` 是 runner 在 capture 前用 eager `init_forward_metadata()` 生成的对象；
- `fill(..., forward_batch=None)` 表示“capture 模式”，不是 idle；
- `_bind` 之后，`seed` 上被图读取的字段全部指向固定 storage；
- 返回整个 `state`，调用方只取 `.metadata`。

#### `refresh`（L157-L165）

```python
def refresh(self, *, backend, live, forward_batch):
    self.fill(backend=backend, live=live, forward_batch=forward_batch)
# replay 入口：live 是刚刚 eager 构建的 ForwardMetadata，forward_batch 是本轮真实 batch。
# refresh 不分配、不重绑，只改内容。
```

#### `stage_topk`（L166-L176）

```python
def stage_topk(self, layer_id, topk_indices):
    self.topk_by_layer[layer_id] = topk_indices
    return topk_indices
# indexer 的输出在图内分配，属于 graph pool；capture 时每层都会覆盖
# ForwardMetadata.c{ratio}_topk_indices，共享属性只记得最后一层。
# 因此按 layer_id 保留对象，replay/attention 按 layer 取回。
```

#### `fill`（L177-L191）

```python
def fill(self, *, backend, live, forward_batch):
    if forward_batch is not None:
        real_tokens = forward_batch.global_num_token_non_padded_cpu
        if forward_batch.forward_mode.is_idle() or real_tokens == 0:
            self._fill_idle(backend)   # 整个 DP rank 没有真实 token：写 dummy 协议
            return
    self._copy_sequence_scalars(live)  # 刷新共享标量
    self._fill_rows(backend=backend, live=live, forward_batch=forward_batch)
    # 具体代际刷新自己的 rows / 页表 / dispatch metadata
```

注意判断用的是 `global_num_token_non_padded_cpu`，而不是 `positions.numel()`：
DP padding 会把物理行数撑到 bucket，但真实 token 数仍可能是 0。

#### `_allocate_sequence_scalars`（L192-L200）

```python
self.actual_q     = zeros(max_reqs)       # 每个请求的 query 数
self.actual_q_pa  = zeros(max_reqs + 1)   # cu_seqlens_q，长度 B+1
self.actual_kv    = zeros(max_reqs)       # 每个请求的 KV 总数（含 prefix）
self.seqused      = zeros(max_reqs)
self.start_pos    = zeros(max_reqs)
# 全部 int32、backend.device。B=1 时分别是 [1] / [2] / [1] / [1] / [1]。
```

#### `_copy_sequence_scalars`（L201-L207）

```python
_copy_cu(self.actual_q_pa, live.actual_seq_lengths_q_pa)  # cu：尾部槽用最后一个值填充
_copy_cu(self.actual_q, live.actual_seq_lengths_q)
_copy_1d(self.actual_kv, live.actual_seq_lengths_kv)     # 缺失则清零，短则清尾
_copy_1d(self.seqused, live.seqused)
_copy_1d(self.start_pos, live.start_pos)
```

#### `_allocate_kernel_metadata`（L208-L216，commit 7）

```python
def _allocate_kernel_metadata(self, backend, *, seed, keys):
    metadata_ints = max(1024, max(t.numel() for t in seed.kernel_metadata.values()))
    self.kernel_metadata = {key: zeros(metadata_ints, int32) for key in keys}
# 两代都要从 seed 取最大长度、按 device 分配固定表；V4 传固定 key 集合，
# V4.1 传 capture seed 学到的 key 集合。分配公式只保留这一份。
```

#### `_neutralize_sequence_scalars`（L217-L226，commit 7）

```python
actual_q.fill_(1)               # 1 个 dummy query
actual_q_pa.zero_(); actual_q_pa[-1:].fill_(1)  # cu=[0,1]
actual_kv.fill_(1)              # 1 行 KV
seqused/start_pos.zero_()
# 两个 _fill_idle 都要写这组值；抽到基类，避免一处改了另一处没改。
```

#### `_copy_kernel_metadata`（L227-L251）

```python
def _copy_kernel_metadata(self, source, *, strict=False):
    if strict and set(source) != set(self.kernel_metadata):
        raise RuntimeError(...)          # key 集合变化 = 协议变化，直接报错
    for key, dst in self.kernel_metadata.items():
        src = source.get(key)
        if src is None:
            if strict: raise RuntimeError(...)  # V4.1 不允许缺 key
            dst.zero_(); continue               # V4 的旧行为：缺 key 补 0
        if src.numel() > dst.numel():
            raise RuntimeError(...)      # 容量不够不能截断
        dst[:src.numel()].copy_(src)     # 原地整块覆盖
        if src.numel() < dst.numel():
            dst[src.numel():].zero_()    # 清掉上一轮更长的尾部
```

V4.1 用 `strict=True`：dispatch key 和长度在 capture 后必须稳定，缺键/变长都说明 SDK 或配置变了。

#### `_bind_common`（L252-L261）

```python
metadata.actual_seq_lengths_q    = self.actual_q
metadata.actual_seq_lengths_q_pa = self.actual_q_pa
metadata.actual_seq_lengths_kv   = self.actual_kv
metadata.seqused                 = self.seqused
metadata.start_pos               = self.start_pos
metadata.kernel_metadata         = self.kernel_metadata
metadata.dsv4_prefill_graph_state = self   # 反向引用：replay/attention 从这里找固定状态
```

#### 四个抽象方法（L262-L283）

```python
_allocate_fields(...)  # 分配本代际字段（共享标量之后）
_fill_rows(...)        # 刷新本代际 rows/页表/dispatch
_fill_idle(...)        # idle rank 的 dummy 协议
_bind(...)             # 绑定本代际固定字段
```

基类不实现它们，避免把 V4.1 的字段带进 V4 对象。

---

### 1.5 `Dsv4PrefillGraphMetadata`（V4，L284-L445）

这个类在 commit 3 之前叫 `Dsv4PrefillGraphMetadata`，逻辑没有变化；commit 3 只是把共享生命周期搬到基类，把 V4 专属部分拆出来。

#### 字段（L284-L303）

```python
ratios: list[int]                 # V4 的 4/128 子集
positions / locs: Dict[int, ...]  # 每个 ratio 一份容量行
state_tables: Dict[int, ...]      # ratio -> 显式 state table（int32）
dummy_state: Dict[int, int]       # ratio -> pool.dummy_state_loc
swa_page_table / c4_page_table / c128_page_table

__init__: super().__init__() + 建立上述空容器
# 不再持有 V4.1 的 live_mask / index_page_tables / cycle bank。
```

#### `_allocate_fields`（L304-L352）

```python
self.ratios = [r for r in backend._dsv4_unique_compress_ratios if r in (4, 128)]
# 只保留 V4 的压缩比例；V4.1 走另一个类。

for ratio in self.ratios:
    capacity = compress_capacity(num_tokens, ratio, max_reqs)
    positions[ratio] = zeros(capacity, int64)   # 组起始位置
    locs[ratio]     = zeros(capacity, int64)    # capture 的零 tail 保护真实页

req_to_token_row_width = backend.req_to_token_pool.row_width
# commit 6：页表宽度来自请求池实际行宽，不再用 max_context_len / context_len。
# 上游 #53249 之后，池是行宽的唯一所有者。
swa_cols = ceil(req_to_token_row_width / page_size)
swa_page_table = zeros((max_reqs, swa_cols), int32)
c4_page_table  = zeros((max_reqs, swa_cols), int32)   # 若模型有 c4
c128_page_table = zeros((max_reqs, groups), int32)
# groups = ceil((req_to_token_row_width // 128) / c128_page_size)

self._allocate_kernel_metadata(backend, seed=seed, keys=_KERNEL_METADATA_KEYS)
# commit 7：长度计算和分配下沉到基类。

for ratio:
    dummy_state[ratio] = pool.dummy_state_loc
    state_tables[ratio] = full((1, history + num_tokens), dummy_state)
    # history = 2*ratio (c4) 或 1*ratio (c128)，即 compressor 需要保留的历史 token 行
```

#### `_fill_rows`（L353-L380）

```python
capture = forward_batch is None
for ratio:
    _copy_1d(positions[ratio], live.positions_cmp_padding_c{ratio})  # capture/live 都拷贝
    _copy_1d(locs[ratio], None if capture else live.c{ratio}_loc)
    # capture 时 locs 全 0：压缩写入落在保留页；
    # replay 时拷贝 live 的 loc（真实或 -1 skip）。

_copy_table(swa_page_table, live.swa_page_table)
_copy_table(c4_page_table, live.c4_page_table)       # 若存在
_copy_table(c128_page_table, live.c128_page_table)   # 若存在
_copy_kernel_metadata(live.kernel_metadata)          # 非 strict
if not capture:
    _refresh_state_tables(backend, forward_batch)    # 每轮重建显式 state table
```

`_refresh_state_tables`（L400-L424）没有改：

```python
table = backend._build_dsv4_prefill_graph_state_table(
    ratio, req_pool_indices, start_pos[:B], cu[:B+1], seqused[:B], T_cap)
dst.fill_(dummy_state)          # 先填 dummy
dst[:rows, :cols].copy_(table)  # 再覆盖真实行；cols 超过容量直接报错
```

#### `_fill_idle`（L381-L399）

```python
self._neutralize_sequence_scalars()
# commit 7：共享标量重置从两个子类收进基类。

positions/locs 清零（V4 的 loc 0 是保留页）
page tables 清零
state_tables 全部填 dummy_state
rebuilt = backend._kernel_metadata_from_parts(...)  # 用 dummy 标量重建 dispatch
_copy_kernel_metadata(rebuilt)  # 原地覆盖
```

#### `_bind`（L425-L445）

```python
self._bind_common(metadata)
for ratio:
    metadata.positions_cmp_padding_c{ratio} = positions[ratio]
    metadata.c{ratio}_loc = locs[ratio]
metadata.swa_page_table = self.swa_page_table
metadata.c4_page_table / c128_page_table = ...   # 若存在
metadata.c4_topk_indices = None                  # 由 stage_topk 逐层提供
metadata.dsv4_explicit_state_block_tables = state_tables
metadata.dsv4_max_input_capacity = num_tokens
```

---

### 1.6 `Dsv41PrefillGraphMetadata`（V4.1，新增，L446-L708）

#### 字段声明与 `__init__`（L446-L473）

```python
ratios                            # [1, 2] 中实际存在的
positions / locs                  # ratio -> 组行（int64 / int32）
cmp_topk_length                   # ratio -> [T,1] int32
index_page_tables                 # ratio -> [1, page_cols*stride] int32
live_mask                         # [T] bool
positions_token / out_loc_scratch # [T] int64
swa_loc                           # [T] int64
win_sparse_indices / win_topk_length
full_block_table / swa_page_table
swa_shared_with_full              # capture 时两者是否同一对象
cycle_state_block_table           # [1] int32，ratio-2 的 request bank
```

`__init__` 只建立空容器和 `swa_shared_with_full=False`，实际分配在 `_allocate_fields`。

#### `_allocate_fields`（L474-L541）

```python
self.ratios = list(backend._dsv41_low_ratios())
if not self.ratios: raise RuntimeError(...)
# V4.1 没有 ratio 1/2 层时不能使用这个协议。

self.live_mask        = zeros(T, bool)
self.positions_token  = zeros(T, int64)   # 每个物理 token 的 position
self.out_loc_scratch  = zeros(T, int64)   # full cache loc 的容量副本
self.swa_loc          = zeros(T, int64)   # full -> SWA 映射后的 loc

window = max(1, backend._dsv4_sliding_window_size)
self.win_sparse_indices = zeros((T, 1, window), int32)
self.win_topk_length    = zeros((T, 1), int32)

for ratio:
    capacity = compress_capacity(T, ratio, 1)
    positions[ratio] = zeros(capacity, int64)              # 组起始 position
    locs[ratio]      = full((capacity,), backend._DSV41_SLOT_SKIP, int32)
    # commit 7：sentinel 从 backend 读取，本体不再定义第二份 -1。
    cmp_topk_length[ratio] = zeros((T, 1), int32)          # 每 token 行的压缩可见长度

page_size = backend.page_size
pool_row  = backend.req_to_token_pool.row_width
# commit 6：full 页表宽度来自请求池实际行宽，不是 model context_len。
# eager 的 block_tables 是对整行按 page_size 切片，池里还有 extra 行。
page_cols = max(1, ceil(pool_row / page_size))
full_block_table = zeros((1, page_cols), int32)

if seed.swa_page_table is seed.block_tables:
    swa_page_table = full_block_table        # 非 hybrid-SWA：共享同一份 storage
    swa_shared_with_full = True
else:
    swa_page_table = zeros((1, page_cols), int32)  # 模型有独立 SWA 映射

for ratio:
    stride = (page_size // ratio) // DSV41_INDEX_PAGE_SIZE
    if stride < 1 or (page_size // ratio) % DSV41_INDEX_PAGE_SIZE: raise
    index_page_tables[ratio] = zeros((1, page_cols * stride), int32)
    # 一个 full page 展开成 stride 个 index page；列数必须能整除。

cycle_state_block_table = zeros(1, int32)    # capture 为槽 0，replay 换成本轮 request slot

keys = tuple(seed.kernel_metadata)
if not keys: raise RuntimeError(...)
# V4.1 的 key 集合由 eager builder 决定（win/c1a/c2a + qli/candidate/qsli），
# 不在容器里硬编码，避免 SDK key 变化时静默错用。

self._allocate_kernel_metadata(backend, seed=seed, keys=keys)
# commit 7：长度计算和分配下沉到基类。
```

#### `_fill_rows`（L542-L617）

**capture / live 的 token 行输入**

```python
capture = forward_batch is None
if capture:
    positions_token.zero_()       # capture 的 dummy batch 没有真实 position
    out_loc_scratch.zero_()
else:
    positions = forward_batch.positions.reshape(-1)
    if positions.numel() > T: raise RuntimeError("token overflow")
    n = min(positions.numel(), T)
    positions_token.zero_()
    positions_token[:n].copy_(positions[:n].to(int64))

    out_loc = forward_batch.out_cache_loc.reshape(-1)
    m = min(out_loc.numel(), T)
    out_loc_scratch.zero_()
    out_loc_scratch[:m].copy_(out_loc[:m].to(int64))
# 先清零再拷：较短请求不会读到上一轮更长的尾巴。
```

**live mask**

```python
live_mask.copy_(
    arange(T, device) < actual_q_pa[-1].to(int64)
)
# 真实 token 数来自 cu[-1]（extend 行数），不是 DP padding 后的物理行数。
# 之后的 window/cmp/ratio 行都用这个 mask 把死行长度压成 0。
```

**SWA loc**

```python
swa_loc.copy_(backend.token_to_kv_pool.translate_loc_from_full_to_swa(out_loc_scratch))
# 把 full cache loc 映射成 SWA cache loc；死行/零行保持 0，写入保留页。
```

**ratio 行**

```python
for ratio in ratios:
    backend._dsv41_fill_ratio_rows(
        ratio=ratio, positions=positions_token, out_loc=out_loc_scratch,
        live_mask=live_mask, pos_dst=positions[ratio], loc_dst=locs[ratio])
# ratio 1：row i 就是 token i，mask 不 compact；
# ratio 2：只保留组闭合行，stable compact 到容量前缀，尾部 -1。
# commit 7：eager 和两个 aclgraph replay 也改走同一个 helper，公式只有一份。
```

**window 长度/索引与 compressed 长度**

```python
backend._dsv41_fill_window_buffers(positions, live_mask, win_sparse_indices, win_topk_length)
# valid_len = min(pos+1, W)；死行 0；索引 window_start+j，越界填 -1。

for ratio:
    backend._dsv41_fill_cmp_lengths(positions, live_mask, cmp_topk_length[ratio], ratio)
# valid_len = min((pos+1)//ratio, index_topk)；死行 0。
```

**页表**

```python
_copy_table(full_block_table, live.block_tables, "full_block_table")
if not swa_shared_with_full:
    _copy_table(swa_page_table, live.swa_page_table, "swa_page_table")
self._refresh_index_page_tables(backend)
# block_tables/c{ratio}_page_table 都是 full_block_table 的别名（见 _bind），
# 所以这里只刷新一份 full 表；SWA 独立时再刷一份。
```

**cycle bank**

```python
_copy_1d(cycle_state_block_table, live.dsv4_cycle_state_block_table[:max_reqs])
# capture 时是槽 0（bank 0）；replay 时切到本轮真实 request slot。
```

**dispatch metadata**

```python
self._refresh_dispatch_metadata(backend)
# commit 7：_fill_rows 和 _fill_idle 原先各写一遍 12 行 dispatch 构造，
# 现在都调用这个 helper。
```

#### `_refresh_dispatch_metadata`（L618-L633，commit 7）

```python
dispatch = backend._dsv41_attention_dispatch_metadata(
    cu_seqlens_q=actual_q_pa,
    win_lengths=win_topk_length,
    cmp_lengths_by_ratio={r: cmp_topk_length[r] for r in ratios},
) | backend._dsv41_index_dispatch_metadata(
    cu_seqlens_q=actual_q_pa,
    kv_lens=actual_kv,
    positions=positions_token,
    batch_size=max_reqs,
)
self._copy_kernel_metadata(dispatch, strict=True)
# 用容量 buffer + live cu 构建，而不是复制 live 形状的 metadata；
# 同一个 bucket 内不同 live T 得到同形状 [1024] 的 schedule。
# strict=True：key 集合/长度变化直接报错。
```

#### `_refresh_index_page_tables`（L634-L650）

```python
for ratio, dst in index_page_tables.items():
    expanded = expand_index_page_table(
        full_block_table,
        full_page_size=backend.page_size,
        compress_ratio=ratio,
        index_page_size=DSV41_INDEX_PAGE_SIZE,
    )
    _copy_table(dst, expanded, f"c{ratio}_index_page_table")
# 由本轮 full 表重新展开 index PA 表；_copy_table 负责清零和越界检查。
```

#### `_fill_idle`（L651-L674）

```python
# 防御路径：首版实际由 inactive DP rank 整组 eager 回退，不依赖这条路径正确。
self._neutralize_sequence_scalars()
# commit 7：共享标量重置收进基类；本类只处理 V4.1 自己的行。

live_mask/positions_token/out_loc_scratch/swa_loc zero
for ratio: positions 0, locs backend._DSV41_SLOT_SKIP, cmp lengths 0
win_sparse_indices.fill_(-1); 然后第 0 列置 0
# 已测的 idle ABI：零长度 window 仍要求首索引合法（0），其余 -1。
win_topk_length.zero_()
full/swa/index 表清零，cycle bank 0
self._refresh_dispatch_metadata(backend)
```

#### `_bind`（L675-L708）

```python
self._bind_common(metadata)
metadata.swa_loc = swa_loc
metadata.block_tables = full_block_table
metadata.swa_page_table = swa_page_table

for ratio:
    metadata.positions_cmp_padding_c{ratio} = positions[ratio]
    metadata.c{ratio}_loc = locs[ratio]
    metadata.c{ratio}_page_table = full_block_table   # 压缩页就是 full 页，不另分配
    metadata.c{ratio}_index_page_table = index_page_tables[ratio]
    metadata.dsv41_cmp_topk_length_c{ratio} = cmp_topk_length[ratio]

metadata.dsv41_win_sparse_indices = win_sparse_indices
metadata.dsv41_win_topk_length = win_topk_length
metadata.dsv41_live_mask_buf = live_mask
metadata.dsv4_cycle_state_block_table = cycle_state_block_table
metadata.dsv4_explicit_state_block_tables = {}   # V4.1 不使用 V4 显式 state table
metadata.dsv4_max_input_capacity = num_tokens
metadata.c1_topk_indices = None                  # 由图内 source 产出，读 topk_by_layer
metadata.c2_topk_indices = None
metadata.dsv41_candidate_blocks = None
```

---

## 2. `ascend_dsv4_backend.py`

### 2.1 导入（L25-L29）

```python
from ...dsv4_prefill_graph import (
    MAX_PREFILL_GRAPH_REQS,
    Dsv4PrefillGraphMetadata,
    Dsv41PrefillGraphMetadata,   # 新增：capture hook 按代际选类
)
```

### 2.2 mixin 注释与类属性（L1290-L1312）

```python
class LowRatioCompressAscendBackendMixin:
    # docstring 改为：CP 分支仍是 CUDA-only；prefill-graph 契约由具体 backend 在
    # V4.1 固定 metadata 完整后启用，启用时 source 与 attention 一起入图。

    low_ratio_prefill_graph = False
    # 类默认值：eager break。实例在 __init__ 中只对 V4.1 + captured metadata 置 True。
    # 模型层的 _low_ratio_sources_break() 只在 breakable graph scope 内读它。

    tail_source_kv_layer_id: Optional[int] = None
    # 未改：NPU 不用 replay-tail，保持 None。
```

### 2.3 `_low_ratio_index_topk`：逐层 top-k staging（L1421-L1462）

```python
indexer = layer.indexer
ratio = layer.compress_ratio
fm = self.forward_metadata

if indexer.owns_k:
    self._dsv41_index_k_store(layer, latent)       # 把 index K 写进 index pool

if indexer.is_candidate_source:
    topk, blocks = self._dsv41_index_full_topk(..., candidate=True)
    fm.dsv41_candidate_blocks = blocks             # candidate 块只有一个 publisher
elif indexer.uses_candidates:
    topk = self._dsv41_index_qsli_topk(...)        # QSLI 在 candidate 内重排
else:
    topk, _ = self._dsv41_index_full_topk(...)     # 普通 QLI

graph_state = getattr(fm, "dsv4_prefill_graph_state", None)
if graph_state is not None:
    topk = graph_state.stage_topk(layer.layer_id, topk)
    # 新增（commit 1）：把图内分配的输出对象按 layer_id 保存。
    # 同一层后续 attention 读回这个对象；共享属性做不到（capture 时被逐层覆盖）。

setattr(fm, f"c{ratio}_topk_indices", topk)
# 保留共享属性：eager 路径、调试和 consumer 的 fallback 仍使用它。
# stage_topk 返回同一对象，所以两边指向同一个 tensor。
```

commit 2 的 bug 就发生在这里的消费侧：**只有 `index_source_layer_ids` 的层有 indexer**，中间的 consumer 层不会执行 `_low_ratio_index_topk`，因此 `topk_by_layer` 里没有 consumer 的 id。commit 2 用“最近同 ratio source”解决，见 2.8。

### 2.4 `_dsv41_index_kernel_metadata` → 纯 helper（L1800-L1942）

#### 外层：eager 入口 + 原地保持地址（L1800-L1828）

```python
def _dsv41_index_kernel_metadata(self, forward_batch):
    fm = self.forward_metadata
    cu_seqlens_q = fm.actual_seq_lengths_q_pa
    if cu_seqlens_q is None:
        return {}                    # 还没构建 cu，无法生成 dispatch

    out = self._dsv41_index_dispatch_metadata(
        cu_seqlens_q=cu_seqlens_q,
        kv_lens=self._dsv41_qli_kv_lens(forward_batch),
        positions=forward_batch.positions.reshape(-1),
        batch_size=int(forward_batch.batch_size),
    )
    # 以上是纯计算，不再读写 ForwardMetadata 的副作用。

    kept = {}
    for key, value in out.items():
        buf = fm.kernel_metadata.get(key)
        if buf is not None and buf.shape == value.shape:
            buf.copy_(value)         # aclgraph 已绑定地址：原地更新
            value = buf
        kept[key] = value
    return kept
```

#### 纯 helper：QLI metadata（L1829-L1865）

```python
def _dsv41_index_dispatch_metadata(self, *, cu_seqlens_q, kv_lens, positions, batch_size):
    ds41 = _ds41_ops()
    out = {}
    for ratio in self._dsv41_low_ratios():
        cmp_lens = (kv_lens // ratio).to(int32)
        # 压缩 K 的可见长度：最终 KV 长度整除 ratio。

        out[f"c{ratio}a_qli_metadata"] = ds41.quant_lightning_indexer_metadata_dsl(
            cu_seqlens_q=cu_seqlens_q,     # 本轮 query 布局
            seqused_q=None,                 # QLI 不用 per-query seqused
            seqused_k=cmp_lens,             # 每个 request 的压缩 K 长度
            cmp_residual_k=(
                None if ratio == 1 else (kv_lens % ratio).to(int32)
            ),                              # mask_mode=3 + ratio!=1 必须给残差
            batch_size=batch_size,
            num_heads_q=self._dsv4_index_n_heads,
            num_heads_k=1,
            head_dim=self._dsv4_index_head_dim,
            topk=self._dsv4_index_topk,
            mask_mode=3,
            cmp_ratio=ratio,
            layout_q="TND",
            layout_k="PA_BBND",
        )
```

这个 helper 共 114 行，略超仓库 ~100 行的函数长度 guideline；三段（普通 QLI、
candidate QLI、QSLI）职责清楚，暂不再拆。

#### candidate source 的 dispatch（L1866-L1901）

```python
candidate_ratio = self._dsv41_candidate_ratio()
if candidate_ratio is None:
    return out                     # 没有 candidate source：只有普通 QLI
block = int(self._dsv41_candidate_block_size)
if block <= 0 or self._dsv41_candidate_topk_blocks <= 0:
    raise RuntimeError(...)        # 配置缺 block 参数直接报错

cmp_lens = (kv_lens // candidate_ratio).to(int32)
out[f"c{candidate_ratio}a_qli_candidate_metadata"] = (
    ds41.quant_lightning_indexer_metadata_dsl(
        ...  # 与普通 QLI 相同的参数
        candidate_topk_blocks=self._dsv41_candidate_topk_blocks,
        candidate_block_size=block,
    )
)
# 用单独 key：这一层发布的是 block candidates，不是普通 top-k。
```

#### QSLI consumer 的 dispatch（L1902-L1942）

```python
if self._dsv41_has_candidate_consumers():
    visible_blocks = (
        torch.div(positions + candidate_ratio * block,
                  candidate_ratio * block,
                  rounding_mode="floor")
        .clamp_min(1).clamp_max(candidate_topk_blocks)
    )
    # 每个 query 行当前能看到多少个 candidate block；
    # floor((pos + ratio*block) / (ratio*block))，至少 1、至多 topk_blocks。

    out[f"c{candidate_ratio}a_qsli_metadata"] = (
        ds41.quant_sparse_lightning_indexer_metadata_dsl(
            candidate_block_length=visible_blocks.to(int32).view(-1, 1),
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=None,
            seqused_k=(kv_lens // candidate_ratio).to(int32),
            cmp_residual_k=None,
            batch_size=batch_size,
            num_heads_q=..., num_heads_k=1, head_dim=...,
            topk=self._dsv4_index_topk,
            quant_mode=1,
            candidate_block_size=block,
            mask_mode=3,
            cmp_ratio=candidate_ratio,
            layout_q="TND", layout_k="PA_BBND",
        )
    )
```

### 2.5 window 纯 helper（L1995-L2058）

外层 `_dsv41_window_indices` 只负责“取或分配 live 形状的 buffer”，计算下沉到静态 helper：

```python
def _dsv41_window_indices(self, forward_batch):
    fm = self.forward_metadata
    positions = forward_batch.positions.reshape(-1)
    t = positions.numel()
    topk = self._dsv4_sliding_window_size
    indices = getattr(fm, "dsv41_win_sparse_indices", None)
    lengths = getattr(fm, "dsv41_win_topk_length", None)
    if indices is None or indices.shape[0] != t:
        indices = empty((t, 1, topk), int32); lengths = empty((t, 1), int32)
        setattr(fm, ...)              # eager 路径按 live t 分配
    live_rows = self._dsv41_live_rows_for(fm, forward_batch, t)
    self._dsv41_fill_window_buffers(positions, live_rows, indices, lengths)
    return indices, lengths

@staticmethod
def _dsv41_fill_window_buffers(*, positions, live_mask, indices, lengths):
    t = positions.numel()
    if indices.shape[0] != t or lengths.shape[0] != t: raise
    topk = indices.shape[-1]
    offsets = arange(topk, dtype=positions.dtype)
    valid_len = clamp(positions + 1, max=topk)
    if live_mask is not None:
        valid_len = where(live_mask, valid_len, 0)   # 死行长度 0
    window_start = positions - valid_len + 1          # 0 / pos-W+1
    ids = window_start.unsqueeze(1) + offsets.unsqueeze(0)
    valid = offsets.unsqueeze(0) < valid_len.unsqueeze(1)
    ids = where(valid, ids, -1)                       # 越界位置 -1
    indices.copy_(ids.unsqueeze(1).to(int32))
    lengths.copy_(valid_len.to(int32).unsqueeze(1))
```

同样的公式在 eager 和 replay 都使用；prefill 的 `Dsv41PrefillGraphMetadata` 直接把容量 buffer 传进来，所以死行天然是“长度 0 + 索引 -1”。

### 2.6 compressed 长度纯 helper（L2059-L2097）

```python
def _dsv41_cmp_topk_length(self, forward_batch, ratio):
    ... 取或分配 live buffer ...
    live_rows = self._dsv41_live_rows_for(fm, forward_batch, t)
    self._dsv41_fill_cmp_lengths(positions, live_rows, buf, ratio)
    return buf

def _dsv41_fill_cmp_lengths(self, *, positions, live_mask, dst, ratio):
    if dst.shape[0] != positions.numel(): raise
    lens = clamp((positions + 1) // ratio, max=index_topk)
    if live_mask is not None:
        lens = where(live_mask, lens, 0)
    dst.copy_(lens.to(int32).view(-1, 1))
```

公式与 eager 原实现一致，只是显式接收 `positions/live_mask`，不再依赖 `forward_batch` 或 `ForwardMetadata`。

### 2.7 attention dispatch（L2098-L2182）

```python
def _dsv41_attention_kernel_metadata(self, forward_batch):
    _, win_lengths = self._dsv41_window_indices(forward_batch)
    cmp_lengths_by_ratio = {r: self._dsv41_cmp_topk_length(forward_batch, r)
                            for r in self._dsv41_low_ratios()}
    out = self._dsv41_attention_dispatch_metadata(
        cu_seqlens_q=fm.actual_seq_lengths_q_pa,
        win_lengths=win_lengths,
        cmp_lengths_by_ratio=cmp_lengths_by_ratio,
    )
    # 与 index 外层相同的原地保持逻辑：已有同 shape buffer 就 copy_ 后复用。
```

纯 helper：

```python
def _dsv41_attention_dispatch_metadata(self, *, cu_seqlens_q, win_lengths, cmp_lengths_by_ratio):
    ds41 = _ds41_ops()
    head_num = self._dsv4_q_head_num
    head_dim = self._dsv4_head_dim        # pool 没有 head_dim 属性
    out = {}
    for ratio in (0, *self._dsv41_low_ratios()):
        attention_type = "win" if ratio == 0 else f"c{ratio}a"
        cmp_lengths = zeros_like(win_lengths) if ratio == 0 else cmp_lengths_by_ratio[ratio]
        out[f"{attention_type}_metadata"] = ds41.mixed_quant_sparse_flash_mla_metadata_dsl(
            ori_topk_length=win_lengths,     # window 侧长度
            cmp_topk_length=cmp_lengths,     # ratio 0 全 0
            cu_seqlens_q=cu_seqlens_q,
            num_heads_q=head_num, num_heads_kv=1, head_dim=head_dim,
            quant_mode=1,
            layout_q="TND", layout_kv="PA_BBND",
            has_ori_kv=True,
            has_cmp_kv=ratio > 0,
        )
    return out
```

### 2.8 attention 读取逐层 top-k（L2316-L2330）

```python
if compress_ratio > 0:
    topk = self._dsv41_topk_for_layer(fm, layer.layer_id, compress_ratio)
    # 不再直接 getattr(fm, f"c{ratio}_topk_indices")：
    # 该属性只保存最后一次赋值；consumer 层也没有自己的 indexer 输出。
    if topk is None:
        raise RuntimeError("... indexer source layer must run before this layer.")
```

### 2.9 top-k 的 source 解析（commit 2，L2366-L2397）

```python
def _dsv41_topk_source_for(self, layer_id, ratio):
    source = None
    for candidate in self._dsv41_index_source_layers:
        if candidate > layer_id:            # 只允许已经执行过的 source
            continue
        if not (0 <= candidate < len(self._dsv4_compress_ratios)):
            continue                        # 跳过配置里的非法 id
        if self._dsv4_compress_ratios[candidate] != ratio:
            continue                        # 只匹配同 ratio
        if source is None or candidate > source:
            source = candidate              # 取最近的一个
    return source

def _dsv41_topk_for_layer(self, fm, layer_id, ratio):
    graph_state = getattr(fm, "dsv4_prefill_graph_state", None)
    topk = None
    if graph_state is not None:
        source_id = self._dsv41_topk_source_for(layer_id, ratio)
        if source_id is not None:
            topk = graph_state.topk_by_layer.get(source_id)
            # source 层自身：map 里有自己的输出；
            # consumer 层：map 里查拥有 indexer 的 source 的输出。
    if topk is None:
        topk = getattr(fm, f"c{ratio}_topk_indices", None)
        # eager 路径 / 没有 graph state：共享属性就是本层刚写入的对象。
    return topk
```

### 2.10 ratio 行填充（L2434-L2519）

`_dsv41_ratio_row_values` 未改语义，被抽成显式输入：

```python
keep = ((positions % ratio) == ratio - 1) & (out_loc >= page_size)
# 只有“组闭合”且 loc 落在真实压缩页（>= 1 页）的 token 才是有效行。
# out_loc < page_size 是保留 dummy 页，capture 的零值不能写真实压缩页。

if row_live is not None:
    keep = keep & (row_live > 0)     # DP padding / 死行不参与

if ratio == 1:
    return keep, positions, out_loc  # 逐 token：pos=position, slot=loc
return keep, (positions // ratio) * ratio, out_loc // ratio
# ratio 2：pos=组起点，slot=full_loc//ratio（压缩池按 ratio 缩行）
```

`_dsv41_fill_ratio_rows`：

```python
# 先做四组容量校验：
#   1) positions 和 out_loc 行数一致；
#   2) pos_dst / loc_dst 行数一致；
#   3) ratio 1 必须一行 token 一行目标，不能 compact；
#   4) 目标容量在 (0, positions.numel()] 内。

keep, pos_values, slot_values = self._dsv41_ratio_row_values(
    positions, out_loc, ratio, self.page_size, row_live=live_mask)

if ratio == 1:
    pos_dst.copy_(where(keep, pos_values, 0))
    loc_dst.copy_(where(keep, slot_values, -1).to(loc_dst.dtype))
    # 不 compact：行号就是 token 号；无效行 pos 0、loc -1。
    return

self._stable_compact_1d(pos_dst, pos_values, keep, fill=0)
self._stable_compact_1d(loc_dst, slot_values, keep, fill=-1)
# ratio 2 稳定压缩：保持相对顺序，先清零再 scatter，尾部填 sentinel。
```

commit 7 之后，这个 helper 的调用方不再只有 prefill refresh：

- `_build_dsv41_ratio_metadata`（eager）分配 `n` / `pad` 长度的目标后调用它；
- `_refresh_graph_dsv41_1d`（decode replay）和
  `_refresh_graph_dsv41_verify_1d`（verify replay）也调用它。

之前这三处各自复制了 ratio-1 mask / ratio-2 compact 的分支，属于同一概念散落四处
（Shotgun Surgery）；现在公式只有这一份，docstring 的“所有调用方共享同一布局”才成立。

### 2.11 `__init__`：代际互斥断言（L3011-L3016）

```python
if self._dsv4_is_v41_model and (self._dsv4_has_c4 or self._dsv4_has_c128):
    raise ValueError(
        "DeepSeek-V4 generation mixes ratio 1/2 with ratio 4/128; the "
        "prefill-graph metadata contracts are generation-exclusive: ..."
    )
# 一个模型不能同时命中两套固定 metadata 协议；配置错误在启动期就失败，
# 而不是 capture 后用一个“混合容器”静默错算。
```

### 2.12 成对开关与日志（L3075-L3098）

```python
self.use_captured_forward_metadata_for_breakable_cuda_graph = (
    self._supports_dsv4_prefill_graph_capture()
)
# runner 是否调用 capture/replay metadata hooks，以及 attention 是否走裸函数。

self.low_ratio_prefill_graph = (
    self._dsv4_is_v41_model
    and self.use_captured_forward_metadata_for_breakable_cuda_graph
)
# 模型层的 _low_ratio_sources_break()：True -> source 留在图内；
# False -> source 走 bcg_ eager break。
# 两个开关必须由同一个判断派生，禁止 source eager + attention captured 的半捕获。

if captured:
    self.prefill_cuda_graph_max_batch_size = MAX_PREFILL_GRAPH_REQS
    logger.info("DSV4%s ... %s captured ...", ".1" if v41 else "", ...)
elif self._dsv4_is_v41_model:
    logger.info("DeepSeek-V4.1 NPU prefill graph not enabled: ...")
# V4.1 回退时明确说明 source/attention 都会留在 eager break，便于现场判断。
```

### 2.13 能力判定（L3104-L3170）

```python
def _supports_dsv4_prefill_graph_capture(self):
    if not check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
        return False                         # CLI 没开 breakable：整个契约关闭
    if self.is_draft_worker:
        return False                         # draft worker 保持 eager
    if self._dsv4_has_low_ratio and not is_npu_arch35():
        return False
        # commit 5（跟随上游 #50205）：A3 没有 C1/C2 index 或 candidate buffer，
        # 能力判定返回 False，走 eager 回退，而不是抛错。
    parallel = get_parallel()
    if parallel.attn_cp_size != 1 or parallel.attn_dcp_size != 1:
        raise ValueError(...)                # CP/DCP 组合未验证，启动期拒绝
    if self._dsv4_is_v41_model:
        return self._supports_dsv41_prefill_graph_capture()
    return True                              # V4 原路径
```

```python
def _supports_dsv41_prefill_graph_capture(self):
    # arch35 已由调用方的低比例闸门处理，这里不再重复判断。
    if get_parallel().pp_size != 1:
        raise ValueError(...)                # mHC premix 的跨 PP 交接未接线
    self._validate_v41_candidate_spec()
    return True
# 没有额外的全局布尔开关；这里的返回值就是唯一闸门。
# commit 7 删掉了这里不可达的 arch35 raise：非 draft 时
# _dsv4_is_v41_model ⇒ _dsv4_has_low_ratio，外层已经先返回 False。
```

```python
def _validate_v41_candidate_spec(self):
    ratio = self._dsv41_candidate_ratio()
    if ratio is None: return                 # 没有 candidate source，合法
    block = int(self._dsv41_candidate_block_size)
    topk_blocks = int(self._dsv41_candidate_topk_blocks)
    if block <= 0 or topk_blocks <= 0:
        raise ValueError(...)                # 有 source 但缺 block 参数
    needed = ceil(index_topk / block)
    if needed > topk_blocks:
        logger.warning("candidate blocks cover %d of %d top-k slots ...")
    # 覆盖不足不直接失败，因为它是配置级近似；但必须留下可见告警。
```

### 2.14 准入（L3172-L3210）

```python
def can_run_prefill_cuda_graph(self, forward_batch):
    if not self._dsv4_has_low_ratio: return True   # 非 V4.1，沿用原逻辑
    if forward_mode.is_mixed(): return False
    # MIXED 会被 runner 映射成 EXTEND replay；V4.1 的 extend/decode source 语义不同。
    original = forward_batch._original_forward_mode
    if original is not None and original.is_decode(): return False
    # decode 转换出的 1-token EXTEND 不是已验证的 V4.1 prefill 拓扑。
    if forward_mode.is_idle(): return True
    # idle 仍交给现有 dummy/回退机制（见 base.fill 的 idle 分支）。
    if seq_lens_cpu.max() > self.max_context_len: return False
    # 页表按请求池宽度分配，超过模型 context 的 batch 保持 eager。
    return True
```

`vote_prefill_cuda_graph` 是 DP 集体决策的输入，规则与本地一致，但 `ScheduleBatch`
没有 `_original_forward_mode`，所以只检查 MIXED 和超 context：

```python
if not low_ratio: return True
if batch.forward_mode.is_mixed(): return False
if max(seq_lens_cpu) > self.max_context_len: return False
return True
```

### 2.15 capture / replay hook（L4660-L4720）

capture：

```python
if forward_batch.batch_size > MAX_PREFILL_GRAPH_REQS: raise   # 只支持 B=1
if forward_batch.can_run_tbo: raise                          # TBO 不支持
self.init_forward_metadata(forward_batch)                     # 生成 eager seed
return (
    self._prefill_graph_metadata_cls()   # V4 -> Dsv4..., V4.1 -> Dsv41...
    .allocate(backend=self, seed=self.forward_metadata,
              num_tokens=forward_batch.positions.shape[0])
    .metadata
)
```

`_prefill_graph_metadata_cls`（L3128-L3132）：

```python
if self._dsv4_is_v41_model: return Dsv41PrefillGraphMetadata
return Dsv4PrefillGraphMetadata
# 用模型代际显式选择协议；不用 ratio 布尔值在容器内部猜。
```

replay：

```python
state = getattr(capture_metadata, "dsv4_prefill_graph_state", None)
if state is None: raise
if forward_batch.can_run_tbo: raise
self.init_forward_metadata(forward_batch)   # 本轮 live 值（普通 eager Python）
state.refresh(backend=self, live=self.forward_metadata, forward_batch=forward_batch)
self.forward_metadata = capture_metadata
# 之后图内 kernel 和段内 eager break 都读固定对象上的已刷新内容。
```

### 2.16 dispatch 的调用点（L4745-L4761，未改）

```python
def _compute_kernel_metadata(self, forward_batch):
    ...
    if self._dsv4_has_low_ratio:
        return self._dsv41_attention_kernel_metadata(forward_batch) \
             | self._dsv41_index_kernel_metadata(forward_batch)
    return self._kernel_metadata_from_parts(...)
# eager init 入口仍走这两个函数；上面 2.4/2.7 的纯 helper 同时服务 replay refresh。
```

---

## 3. 测试

### 3.1 `test_dsv4_prefill_graph_metadata.py`（+4 行，L96-L98）

```python
self.assertFalse(hasattr(state, "live_mask"))
self.assertFalse(hasattr(state, "win_sparse_indices"))
self.assertFalse(hasattr(state, "index_page_tables"))
# 反向隔离：V4 协议对象不能携带 V4.1 字段。
# 防的是“为了少写代码把两代字段继续塞进同一个类”的回归。
```

### 3.2 `test_npu_dsv41_low_ratio_backend.py`（+422 行）

#### fixture（L2476-L2531）

```python
def _v41_prefill_backend():
    backend = _low_ratio_backend()          # 复用已有 V4.1 operator stub
    backend.device = "cpu"
    backend.req_to_token_pool = SimpleNamespace(row_width=512)
    # commit 6：宽度来自请求池行宽（512/128=4 列），不再用 max_context_len。
    backend.token_to_kv_pool.translate_loc_from_full_to_swa = lambda loc: loc
    return backend

def _v41_kernel_metadata():
    # 5 个真实 V4.1 key：3 个 MQSMLA + 2 个 QLI。
    # attention 表 48 项、QLI 表 1024 项；容器应取 max(1024, ...)。
    ...

def _v41_prefill_seed(...):
    # 构造 eager ForwardMetadata 的最小替身：cu/KV/seqused/start_pos、
    # c1/c2 positions/locs、block_tables、swa_page_table、kernel_metadata、
    # cycle bank。c2 容量用 min(T, T//2 + 1)。
    ...

def _v41_prefill_batch(...):
    # 构造 replay 的真实 batch 替身：positions、out_cache_loc、
    # global_num_token_non_padded_cpu、batch_size=1、req_pool_indices。
```

`_low_ratio_backend()` 增加一行：

```python
backend._dsv4_is_v41_model = backend._dsv4_has_low_ratio
# 新代码用模型代际选择协议；fixture 必须同时设置这个身份。
```

#### `TestV41PrefillGraphMetadata`（6 个用例，L2533-L2708）

1. `test_allocate_binds_generation_fields_and_shared_page_table`
   - 字段形状：window `(8,1,128)`、cmp length `(8,1)`、ratio2 `(5,)`；
   - full 表列数来自 `req_to_token_pool.row_width`（512/128=4），不是 live 长度；
   - index 表列数：ratio1=`4*2=8`、ratio2=`4*1=4`；
   - 别名关系：`block_tables`/`c1_page_table`/`c2_page_table` 都指向 full；
   - `swa_page_table` 在 capture seed 与 full 同一对象时共享；
   - kernel key 集合与 seed 一致，且每项 >=1024；
   - `c1_topk_indices`/`dsv41_candidate_blocks` 为 None；
   - 反向隔离：没有 `c4_*`、没有 `state_tables`。
2. `test_refresh_updates_in_place_and_neutralizes_dead_rows`
   - 记录 6 个字段的 `data_ptr()`，refresh 后逐一相等；
   - positions_token 拷贝 live 前缀，尾部 0；
   - live_mask 前 5 True、后 3 False；
   - ratio1 行保序：`[3,4,5,6,7,0,0,0]`，loc `[200..204,-1,-1,-1]`；
   - ratio2 compact：`[2,4,6,0,0]`，loc `[100,101,102,-1,-1]`；
   - window/cmp 长度死行为 0；
   - full 表、cycle bank、index 展开表都按本轮更新；
   - 绑定别名仍指向同一对象。
3. `test_separate_swa_table_stays_distinct_from_the_full_table`
   - capture 时 SWA 与 full 不是同一对象 → 单独分配；
   - refresh 后两张表分别保存各自的值，不能把 SWA 映射写进 full。
4. `test_token_overflow_raises_instead_of_truncating`
   - live positions 9 > bucket 8 → `RuntimeError("token overflow")`；
   - 防“静默截断后继续 replay”。
5. `test_idle_replay_neutralizes_all_state`
   - idle batch → live_mask 全 False、locs 全 -1、window 长度 0、
   - window 首索引 0（其余 -1）、cycle bank 0、cu `[0,1]`。
6. `test_topk_outputs_are_kept_per_layer`
   - 两个 layer 的 topk 分别按 id 保存，后写入不覆盖前一个。

#### `TestV41TopkSourceResolution`（2 个用例，L2711-L2744）

```python
ratios = [0, 1, 1, 2, 2, 1, 1, 2, 2]
sources = (1, 3, 5, 7)
```

1. `test_consumers_resolve_to_the_preceding_same_ratio_source`
   - layer2/ratio1 → 1；layer4/ratio2 → 3；layer6/ratio1 → 5；layer8/ratio2 → 7；
   - source 自己 → 自己；source 之前 → None。
2. `test_consumer_reads_the_sources_staged_output`
   - graph state 中只有 source 3 的 staged 输出；
   - consumer layer4 读它；eager（无 graph state）读共享属性。

#### `TestV41DispatchMetadata`（3 个用例，L2747-L2797）

1. attention 输出 key 集合固定为 `win/c1a/c2a`；
2. 配置 candidate source 后，index 输出包含 `c1a_qli_metadata`、
   `c2a_qli_metadata`、`c1a_qli_candidate_metadata`、`c1a_qsli_metadata`；
3. window helper：死行长度 0、索引全 -1；有效行长度 `min(pos+1, W)`。

#### `TestV41PrefillCapability`（5 个用例，L2800-L2857）

1. `breakable=False` → `_supports_dsv4_prefill_graph_capture()` False；
2. 支持的 V4.1 配置 → True；
3. V4 路径不变 → True；
4. 代际选类：V4.1 → `Dsv41PrefillGraphMetadata`，V4 → `Dsv4PrefillGraphMetadata`；
5. CP=2 / PP=2 分别报出对应错误文本；`arch35=False` 现在断言 **False**
   （A3 走 eager 回退），不再断言抛错（commit 5）。

#### `TestV41PrefillAdmission`（1 个用例，覆盖 5 种 batch，L2860-L2893）

```python
MIXED       -> can_run False, vote False
seq_len=11  -> can_run False, vote False（backend.max_context_len=10）
converted decode -> can_run False
seq_len=9   -> can_run True,  vote True
```

---

## 4. 行为边界与回退

- V4.1 契约只在以下条件同时满足时启用：`--cuda-graph-backend-prefill=breakable`、
  arch35、非 draft worker、CP=DCP=PP=1、candidate 配置合法。
- 非 arch35（A3）不再抛错：能力判定返回 `False`，source/attention 一起走 eager break
  （commit 5，跟随上游 #50205）。
- 不满足时：`use_captured_forward_metadata_for_breakable_cuda_graph=False`，
  `low_ratio_prefill_graph=False`，source 与 attention 一起走既有 eager break。
- 需要整张 prefill graph 回退：`--cuda-graph-backend-prefill=disabled`。
- 没有额外的全局布尔开关；不再有“契约 ready”常量。

## 5. CPU 验证

在 `sglang-npu-dev` 中按文件独立进程运行（最终树：`4a4c4b77bb`，基线
`origin/main@75d24d4133`）：

| 文件 | 结果 |
| --- | ---: |
| `test_npu_dsv41_low_ratio_backend.py` | 118 passed |
| `test_npu_ascend_dsv4_backend.py` | 66 passed |
| `test_dsv4_prefill_graph_metadata.py` | 4 passed |
| `test_breakable_npu_graph_backend.py` | 8 passed |
| `test_backend_resolution.py` | 4 passed |
| `test_deepseek_v4_platform_dispatch.py` | 2 passed |

合计 **202 passed**。上游 `#53964`（`356e475942`）裁掉了 per-commit CPU 套件：
`test_engram_history.py`、`test_ascend_ops.py` 已删除，
`test_backend_resolution.py` 从 12 个用例减到 4 个，
`test_deepseek_v4_platform_dispatch.py` 从 11 个减到 2 个。因此不再沿用旧的
“8 个文件 / 238 passed”数字。

CPU 只证明协议、生命周期和路由；组合图、真实 allocator、整模和多卡仍按
`implementation.md` §3 在 A5 上验收。
