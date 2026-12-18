#!/usr/bin/env bash
set -eo pipefail
umask 077
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
src=$HOME/repos/sglang-kyrotiko-48cc843e
cd "$src"
test "$(git rev-parse HEAD)" = 48cc843e34728db8ed3ceb9e7fed6f6bd888ba2d
export PYTHONPATH="$src/python${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$HOME/.cache TRITON_CACHE_DIR=$HOME/.cache/triton
export TORCH_EXTENSIONS_DIR=$HOME/.cache/torch CANNBOTDSL_CACHE_DIR=$HOME/.cache/cannbotdsl
mkdir -p "$HOME/logs"
log=$(mktemp "$HOME/logs/bench-a3-c8-kernel-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
exec > >(tee "$log") 2>&1
printf 'Log %s\n' "$log"
trap 'printf "exit=%s\n" "$?"' EXIT
date -Is; hostname -I; git rev-parse HEAD; git status -sb; sha256sum "$0"
python3 -u - <<'PY'
from types import SimpleNamespace as NS
import importlib.metadata as md
import torch, torch_npu, sglang
import sglang.srt.hf_transformers
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import DeepseekV4AscendAttnBackend as Backend
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import DSV4NPUTokenToKVPool as Pool
from sglang.srt.model_executor.forward_mode import ForwardMode

torch.npu.set_device(0)
torch.set_num_threads(2)
torch.manual_seed(215)
print(sglang.__file__, torch.npu.get_device_name(0), md.version('sgl-kernel-npu'))
backend = Backend.__new__(Backend)
backend._dsv41_c8 = True
backend.page_size = backend._dsv4_sliding_window_size = 128
backend._dsv4_index_topk = 512
layer = NS(layer_id=0, scaling=512**-0.5)
sink = torch.linspace(-2, 3, 64).npu()
writer = Pool.__new__(Pool)
writer.qk_nope_head_dim, writer.qk_rope_head_dim = 448, 64
positions = [128, 129, 130, 0]
batch = NS(positions=torch.tensor(positions).npu(), batch_size=2,
           seq_lens=torch.tensor([131, 1], dtype=torch.int32).npu(),
           forward_mode=ForwardMode.EXTEND, out_cache_loc=torch.tensor([256, 257, 258, 384]).npu())
cu = torch.tensor([0, 3, 4], dtype=torch.int32)
fm = backend.forward_metadata = NS(actual_seq_lengths_q_pa=cu.npu(), actual_seq_lengths_q_pa_cpu=cu,
    swa_page_table=torch.tensor([[2, 1], [3, 0]], dtype=torch.int32).npu(), kernel_metadata={})
backend._dsv41_attention_kernel_metadata(batch)

def side(page_size):
    buf = torch.zeros(4, page_size, 1, 528, device='npu', dtype=torch.int8)
    loc = torch.arange(page_size * 4).npu()
    src = torch.randn(len(loc), 512).bfloat16().npu()
    return buf, loc, src

def unpack(buf):
    rows = buf.cpu().reshape(-1, 528)
    scales = rows[:, 512:].contiguous().view(torch.float32)
    return (rows[:, :512].float() * scales.repeat_interleave(128, dim=1)).bfloat16().float()

for ratio in (0, 1, 2):
    q = torch.randn(4, 64, 512).bfloat16().npu()
    sides = [side(128)]
    if ratio:
        sides.append(side(128 // ratio))
        ids = torch.full((4, 512), -1, dtype=torch.int32)
        for i, p in enumerate(positions):
            n = (p + 1) // ratio
            ids[i, :n] = torch.arange(n).flip(0)
        setattr(fm, f'c{ratio}_topk_indices', ids.npu())
        setattr(fm, f'c{ratio}_page_table', torch.tensor([[1, 3], [2, 0]], dtype=torch.int32).npu())
    backend.token_to_kv_pool = NS(get_swa_buffer=lambda lid: sides[0][0], get_compress_buffer=lambda lid, indexer: sides[1][0])

    def run():
        for buf, loc, src in sides:
            writer._write_dsv41_c8_rows(buf=buf, loc=loc, cache=src)
        return backend._forward_low_ratio_attention(q, layer, batch, sink, ratio)

    def check(result, label):
        decoded = [unpack(s[0]) for s in sides]
        ref = []
        for i, p in enumerate(positions):
            window = torch.arange(max(0, p - 127), p + 1)
            win_slots = (torch.tensor([2, 1])[window // 128] * 128 + window % 128) if i < 3 else window + 384
            values = decoded[0][win_slots]
            if ratio:
                compressed = torch.arange((p + 1) // ratio)
                page = 128 // ratio
                slots = (torch.tensor([1, 3])[compressed // page] * page + compressed % page) if i < 3 else compressed + 2 * page
                values = torch.cat([values, decoded[1][slots]])
            logits = q[i].cpu().float() @ values.T * layer.scaling
            prob = torch.cat([logits, sink.cpu()[:, None]], dim=1).softmax(dim=1)
            ref.append(prob[:, :-1] @ values)
        expected = torch.stack(ref)
        actual = result.cpu().float()
        diff = (expected - actual).abs()
        print(f'{label} ratio={ratio} shape={tuple(actual.shape)} max_abs={diff.max():.6g} mean_abs={diff.mean():.6g} finite={actual.isfinite().all()}')
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.02)

    check(run(), 'eager')
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = run()
    q.neg_()
    sides[0][2].mul_(0.5)
    graph.replay()
    torch.npu.synchronize()
    check(replayed, 'replay')
    torch.testing.assert_close(replayed, run(), rtol=0, atol=0)
    del graph, replayed
print('PASS: A3 C8 write, sparse reads, sink merge and graph replay')
PY
