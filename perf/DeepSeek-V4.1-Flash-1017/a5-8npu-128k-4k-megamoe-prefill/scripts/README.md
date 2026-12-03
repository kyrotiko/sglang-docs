# 运行脚本：4K Prefill 与 Device Free

该目录保存 22022 用过的脚本及其依赖边界。源码、权重、原实验的 vendor ZIP 和原始 trace 不入仓。这里的启动均为 **离线 Scheduler**，不启动 HTTP 服务。空闲八卡、B060 镜像和模型快照是前置条件；不要在另一任务占卡时启动。

| 场景 | 入口 | 源码与边界 |
| --- | --- | --- |
| 新分支原生 AscendOps A/B | [`native-ab/run.sh`](native-ab/run.sh) | `dsv41-perf-1202` @ `ca30f063269bf1e790de1559a9edd28eaff63229`；两组都用 [`b060-mhc-compat.patch`](native-ab/b060-mhc-compat.patch)。只改 Prefill `allgather` / `fused_op`，不是旧 21K 优化组合。 |
| 旧 AllGather 八卡 trace | [`profiling/allgather/run-profile.sh`](profiling/allgather/run-profile.sh) | 原 #3 `e9e9bbf` + 三份补丁，以 `SGLANG_SRC` 指定。6 个模块哈希锁定，别把它指向 `ca30f06`。 |
| 旧 21K MegaMoE 八卡 trace | [`profiling/mega-kit-run.sh`](profiling/mega-kit-run.sh)（便携包 `run.sh` 的快照）+ [`megamoe-profile-window.patch`](profiling/megamoe-profile-window.patch) | 作用于从 22023 整理出的便携 4K 包的 `bench_meta_holdout.py`，只新增 profiler 窗口；不会去改原便携包。 |
| Device Free 汇总 | [`summarize-allgather.py`](profiling/summarize-allgather.py) / [`summarize-megamoe.py`](profiling/summarize-megamoe.py) | 两组的步骤标记和后端路径断言不同，共用 [`shared_gaps.py`](profiling/bundle/shared_gaps.py) 的区间合并。 |

## 新分支：正式吞吐 A/B

`run.sh` 将同目录的 `source/` 放到 `PYTHONPATH` 前部。最小兼容补丁只给 V4.1 的 mHC `pre_mix` / `return_pre` 路径显式选择 `cann_recipes_infer_cann920`，两组完全相同；它不是吞吐优化。按实际设备拓扑核对运行脚本中 8 组不重叠的本地 CPU。下面将归档复制到新目录执行，不覆盖现有 checkout 或结果：

```bash
SCRIPTS=/path/to/this/scripts   # 本目录，在 B060 容器内可读
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
RUN=$(mktemp -d /mnt/share/dsv41-native-ab.XXXXXX)
cp -a "$SCRIPTS/native-ab/." "$RUN/"
git init "$RUN/source"
git -C "$RUN/source" fetch --depth=1 https://github.com/randgun/sglang.git \
  ca30f063269bf1e790de1559a9edd28eaff63229
git -C "$RUN/source" checkout --detach FETCH_HEAD
git -C "$RUN/source" apply --check "$RUN/b060-mhc-compat.patch"
git -C "$RUN/source" apply "$RUN/b060-mhc-compat.patch"

bash "$RUN/run.sh" allgather "$MODEL" "$RUN/allgather" --check
bash "$RUN/run.sh" fused_op "$MODEL" "$RUN/fused_op" --check
# 确认八卡空闲后串行开始；第一组非零退出时不继续第二组。
bash "$RUN/run.sh" allgather "$MODEL" "$RUN/allgather" >"$RUN/allgather.log" 2>&1 &&
  bash "$RUN/run.sh" fused_op "$MODEL" "$RUN/fused_op" >"$RUN/fused_op.log" 2>&1
```

`--check` 不启动设备 worker，`--plan` 只打印参数。正式结果目录必须不存在。脚本在建好前缀后的第一个 4K 预热 batch 核对每卡所选 dispatcher 的调用形状（4096 行 ×20、128 行 ×20），逐步核对实际 4,096 新算和 126,976 命中，并产出 8 份 `rank-*.json`。用 `result.json` 的 `prefill_tokens_per_s_per_npu_all_ranks` 比较；只有两组都通过才算 A/B。

## 旧 AllGather：单独采三步

先从 [#3 的公开包](https://github.com/AkiYangDev/sglang/issues/3) 准备经校验的补丁树，不能拿新分支代替。

```bash
SCRIPTS=/path/to/this/scripts
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
export SGLANG_SRC=/path/to/e9e9bbf-with-three-patches
P=$(mktemp -d /tmp/dsv41-profile-allgather.XXXXXX)
ln -s "$SCRIPTS/profiling/bundle" "$P/bundle"
bash "$SCRIPTS/profiling/allgather/run-profile.sh" \
  --model "$MODEL" --affinity local12 --check
bash "$SCRIPTS/profiling/allgather/run-profile.sh" \
  --model "$MODEL" --affinity local12 --out "$P/capture" >"$P/driver.log" 2>&1 &&
  python3 -I "$SCRIPTS/profiling/summarize-allgather.py" "$P"
```

## 旧 21K MegaMoE：单独采三步

`KIT` 是 [实测归档](../README.md#原始文件22022) 里的便携包解压目录，带原 `bench_meta_holdout.py`、源码快照、vendor 和布局文件。`mega-kit-run.sh` 只是原入口快照，单独拿出来没有那些依赖。下面给同一配方复制一个隔离目录，加已用过的插桩；如果补丁检查失败，说明输入包不是这份，不要强套：

```bash
SCRIPTS=/path/to/this/scripts
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
KIT=/path/to/portable-4k-kit
P=$(mktemp -d /tmp/dsv41-profile-megamoe.XXXXXX)
mkdir "$P/kit"
cp -a "$KIT/." "$P/kit/"
ln -s "$SCRIPTS/profiling/bundle" "$P/bundle"
cmp "$SCRIPTS/profiling/mega-kit-run.sh" "$P/kit/run.sh"
git -C "$P/kit" apply --check "$SCRIPTS/profiling/megamoe-profile-window.patch"
git -C "$P/kit" apply "$SCRIPTS/profiling/megamoe-profile-window.patch"
bash "$P/kit/run.sh" 4k-repeat --model "$MODEL" --check
bash "$P/kit/run.sh" 4k-repeat --model "$MODEL" --out "$P/capture" >"$P/driver.log" 2>&1 &&
  python3 -I "$SCRIPTS/profiling/summarize-megamoe.py" "$P"
```

Level1 仅抓零基 **18–20** 步，正式计时 **5–14** 步不带 profiler。分析脚本按 `p8_allgather_local12_XX` 或 `p8_megamoe_local12_XX` 标记裁剪八卡 `Ascend Hardware` 区间，排除 NOTIFY/EVENT，通信算忙，输出 `$P/device-free.json`。保留 `capture/mindstudio/` 供进一步分析；`/tmp` 中的资料在宿主机重启后会消失。**这些是已跑过的旧配方采集脚本，不是新分支原生 `fused_op` 的 profiling 结果。**
