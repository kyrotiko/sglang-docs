"""Configuration for the 128K/4K target-only AllGather benchmark."""

import json
import os

DP, CONTEXT, SUFFIX = 8, 131072, 4096
PREFIX = CONTEXT - SUFFIX

ASCEND_DEFAULTS = {
    "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "HCCL_BUFFSIZE": "400", "DEEPEP_HCCL_BUFFSIZE": "1800",
    "HCCL_OP_EXPANSION_MODE": "AIV", "ASCEND_USE_FIA": "1",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1", "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DSV4_FP4_EXPERTS": "True", "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False", "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False", "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False", "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_USE_HC_TRITON": "0", "SGLANG_OPT_USE_HC_TILELANG": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1", "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
}


def make_plan(model, prefill_mode):
    argv = [
        "--model-path", model, "--device", "npu", "--host", "127.0.0.1", "--port", "30197",
        "--tp-size", "8", "--ep-size", "8", "--attn-dp-size", "8", "--enable-dp-lm-head",
        "--context-length", "135168", "--max-total-tokens", "393216", "--page-size", "128",
        "--max-prefill-tokens", "131072", "--chunked-prefill-size", str(DP * SUFFIX),
        "--max-running-requests", "128", "--mem-fraction-static", "0.90",
        "--attention-backend", "dsv4", "--trust-remote-code", "--language-model-only",
        "--json-model-override-args", '{"architectures":["DeepseekV4ForCausalLM"]}',
        "--moe-a2a-backend", "ascend_ops",
        "--moe-ascend-ops-config", json.dumps({"prefill": prefill_mode, "decode": "low_latency"}),
        "--ep-num-redundant-experts", "32", "--init-expert-location", "trivial",
        "--ep-dispatch-algorithm", "static", "--swa-prefix-tails", "32",
        "--enable-cache-report", "--skip-server-warmup", "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph", "--decode-log-interval", "1", "--log-level", "info",
        "--enable-decoder-swa-bounded-replay", "--disable-overlap-schedule", "--skip-tokenizer-init",
    ]
    env = {key: os.environ.get(key, default) for key, default in ASCEND_DEFAULTS.items()}
    env.update(SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS="1", SGLANG_SIMULATE_UNIFORM_EXPERTS="0",
               SGLANG_LOG_FORWARD_ITERS="1", SGLANG_LOG_MS="1", PYTHONUNBUFFERED="1")
    return dict(engine_argv=argv, env=env, prefix_tokens=PREFIX, new_tokens_per_request=SUFFIX,
                chunk_per_rank=SUFFIX, prefill_cards=DP, decode_cards=0)


def effective_config(info, prefill_mode):
    expected = dict(tp_size=8, attn_dp_size=8, ep_size=8, attn_cp_size=1,
                    speculative_algorithm=None, chunked_prefill_size=SUFFIX,
                    moe_a2a_backend="ascend_ops", enable_decoder_swa_bounded_replay=True,
                    init_expert_location="trivial", disable_overlap_schedule=True)
    for key, value in expected.items():
        if info[key] != value:
            raise ValueError(f"Runtime {key}={info[key]!r}, expected {value!r}")
    moe_config = info["moe_ascend_ops_config"]
    if isinstance(moe_config, str):
        moe_config = json.loads(moe_config)
    if (moe_config["prefill"], moe_config["decode"]) != (prefill_mode, "low_latency"):
        raise ValueError(f"Expected {prefill_mode} Prefill and low_latency Decode, got {moe_config!r}")
    fields = (*expected, "moe_ascend_ops_config", "page_size", "ep_num_redundant_experts",
              "ep_dispatch_algorithm", "model_path", "version", "skip_tokenizer_init")
    return {key: info.get(key) for key in fields}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
