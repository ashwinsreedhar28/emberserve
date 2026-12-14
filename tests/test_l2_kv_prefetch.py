"""PR 2 unit tests: two-tier L1 + L2 Host-DRAM KV cache, FP8 L2 compression, and layer prefetch."""

from __future__ import annotations

import pytest
import torch

from emberserve.attn.mla_torch import MLATorchBackend
from emberserve.config import EngineConfig, MLAConfig, ModelConfig
from emberserve.engine import LLMEngine
from emberserve.kv.cache import PagedKVCache, PagedLatentCache
from emberserve.kv.l2_cache import HostKVCache, coalesce_block_runs
from emberserve.llm import LLM
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.sched.request import SamplingParams
from tests.test_prefix_cache import check_invariants

CFG = ModelConfig.tiny(num_hidden_layers=4)
BLOCK = 4


def _make_l2_engine(
    *,
    num_l1_blocks: int = 8,
    num_l2_blocks: int = 32,
    host_kv_dtype: str = "auto",
    pipelined: bool = True,
    async_scheduling: bool = False,
) -> LLMEngine:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 7)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=BLOCK,
        num_gpu_blocks=num_l1_blocks,
        num_host_blocks=num_l2_blocks,
        host_kv_dtype=host_kv_dtype,
        layer_pipelined_prefetch=pipelined,
        max_num_seqs=16,
        max_num_batched_tokens=256,
        max_model_len=256,
        attn_backend="paged_torch",
        enable_prefix_caching=True,
        async_scheduling=async_scheduling,
    )
    return LLMEngine(model, CFG, ecfg, tokenizer=None)


def _make_uncached_engine() -> LLMEngine:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 7)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=BLOCK,
        num_gpu_blocks=64,
        max_num_seqs=16,
        max_num_batched_tokens=256,
        max_model_len=256,
        attn_backend="paged_torch",
        enable_prefix_caching=False,
    )
    return LLMEngine(model, CFG, ecfg, tokenizer=None)


def test_coalesce_block_runs() -> None:
    assert coalesce_block_runs([]) == []
    assert coalesce_block_runs([(0, 10), (1, 11), (2, 12), (5, 20), (6, 21)]) == [
        (0, 10, 3),
        (5, 20, 2),
    ]
    # Duplicate destination keeps last source.
    assert coalesce_block_runs([(3, 8), (9, 8)]) == [(9, 8, 1)]


@pytest.mark.parametrize("pipelined", [True, False])
@pytest.mark.parametrize("async_sched", [False, True])
def test_l2_lossless_spill_and_restore_matches_uncached_bit_exact(
    pipelined: bool, async_sched: bool
) -> None:
    g = torch.Generator().manual_seed(101)
    prompt_a = torch.randint(2, CFG.vocab_size, (16,), generator=g).tolist()  # 4 full blocks
    churn_1 = torch.randint(2, CFG.vocab_size, (20,), generator=g).tolist()   # 5 blocks
    churn_2 = torch.randint(2, CFG.vocab_size, (20,), generator=g).tolist()   # 5 blocks
    prompt_a_wake = prompt_a + [42, 43, 44]  # 19 tokens: 4 cached blocks + 3 suffix tokens

    sp = SamplingParams.greedy(6, ignore_eos=True)
    ref_eng = _make_uncached_engine()
    ref_out = LLM.from_engine(ref_eng).generate(
        [prompt_a, churn_1, churn_2, prompt_a_wake], sp
    )

    eng = _make_l2_engine(
        num_l1_blocks=8,
        num_l2_blocks=32,
        host_kv_dtype="auto",
        pipelined=pipelined,
        async_scheduling=async_sched,
    )
    assert eng.host_cache is not None

    out_a = LLM.from_engine(eng).generate([prompt_a], sp)[0].output_token_ids
    assert out_a == ref_out[0].output_token_ids
    check_invariants(eng.block_manager)

    # Disjoint churn requests evict all of prompt_a's 4 prefix blocks out of L1 into L2.
    out_c1 = LLM.from_engine(eng).generate([churn_1], sp)[0].output_token_ids
    out_c2 = LLM.from_engine(eng).generate([churn_2], sp)[0].output_token_ids
    assert out_c1 == ref_out[1].output_token_ids
    assert out_c2 == ref_out[2].output_token_ids
    check_invariants(eng.block_manager)

    pc = eng.block_manager._prefix
    assert pc is not None
    chain_a = eng.block_manager.full_chain_hashes(prompt_a)
    assert all(pc.lookup(h) is None for h in chain_a), "prompt_a blocks must be evicted from L1"
    assert all(pc.l2_lookup(h) is not None for h in chain_a), "prompt_a blocks must live in L2"
    assert eng.host_cache.d2h_blocks_copied >= 4

    stats_before = len(eng.stats)
    out_wake = LLM.from_engine(eng).generate([prompt_a_wake], sp)[0].output_token_ids
    assert out_wake == ref_out[3].output_token_ids
    check_invariants(eng.block_manager)

    wake_prefill = eng.stats[stats_before]
    assert wake_prefill.is_prefill
    # 19 prompt tokens minus 16 L2-restored tokens = only 3 tokens computed on prefill!
    assert wake_prefill.num_tokens == 3
    assert pc.stats().l2_hits == 4
    assert eng.host_cache.h2d_blocks_copied == 4
    if pipelined:
        assert eng.host_cache.last_pipelined_layers == [0, 1, 2, 3]


def test_l2_fp8_compression_bytes_and_exact_float64_full_vocab_kl() -> None:
    g = torch.Generator().manual_seed(202)
    prompt = torch.randint(2, CFG.vocab_size, (16,), generator=g).tolist()
    churn = torch.randint(2, CFG.vocab_size, (24,), generator=g).tolist()
    wake = prompt + [19, 23, 29]
    sp = SamplingParams.greedy(5, ignore_eos=True)

    eng_exact = _make_l2_engine(num_l1_blocks=8, num_l2_blocks=24, host_kv_dtype="fp32")
    eng_fp8 = _make_l2_engine(num_l1_blocks=8, num_l2_blocks=24, host_kv_dtype="fp8")
    assert eng_exact.host_cache is not None and eng_fp8.host_cache is not None
    assert eng_fp8.host_cache.is_fp8
    assert eng_fp8.host_cache.memory_bytes() < 0.35 * eng_exact.host_cache.memory_bytes()

    for eng in (eng_exact, eng_fp8):
        LLM.from_engine(eng).generate([prompt], sp)
        LLM.from_engine(eng).generate([churn], sp)

    # Compare full-vocabulary float64 KL divergence on the L2-restored wake step logits.
    for eng in (eng_exact, eng_fp8):
        eng.add_request("wake", wake, sp)
    so_exact = eng_exact.scheduler.schedule()
    so_fp8 = eng_fp8.scheduler.schedule()
    assert so_exact.query_lens == [3] and so_fp8.query_lens == [3]

    logits_exact = eng_exact.step_logits(so_exact, all_positions=True).to(torch.float64)
    logits_fp8 = eng_fp8.step_logits(so_fp8, all_positions=True).to(torch.float64)

    log_p = torch.log_softmax(logits_exact, dim=-1)
    log_q = torch.log_softmax(logits_fp8, dim=-1)
    p = log_p.exp()
    # Exact full-vocabulary float64 KL divergence D_KL(P_exact || P_fp8) per query position.
    kl_per_pos = (p * (log_p - log_q)).sum(dim=-1)
    assert float(kl_per_pos.max().item()) < 5e-4
    assert torch.equal(logits_exact.argmax(dim=-1), logits_fp8.argmax(dim=-1))


def test_l2_mla_latent_cache_spill_and_fp8_restore() -> None:
    mla_cfg = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=False,
        model_type="deepseek_v3",
        mla=MLAConfig(
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
        ),
    )
    torch.manual_seed(9)
    l1 = PagedLatentCache(mla_cfg, num_blocks=4, block_size=4, device="cpu", dtype=torch.float32)
    backend = MLATorchBackend(mla_cfg, l1)
    assert backend is not None

    host = HostKVCache(
        mla_cfg, num_blocks=8, block_size=4, l1_device="cpu", l1_dtype=torch.float32,
        host_kv_dtype="fp8",
    )
    src_lat = torch.randn(4, 40)
    l1.write(0, src_lat, torch.tensor([0, 1, 2, 3]))
    l1.write(1, src_lat * 0.5, torch.tensor([0, 1, 2, 3]))
    host.spill_blocks(l1, [(0, 3)])
    l1.reset()
    host.begin_prefetch(l1, [(3, 2)], pipelined=True)
    restored_0 = l1.gather(0, [2], 4)
    restored_1 = l1.gather(1, [2], 4)
    host.end_prefetch(l1)

    assert host.last_pipelined_layers == [0, 1]
    assert torch.allclose(restored_0, src_lat, atol=0.15, rtol=0.1)
    assert torch.allclose(restored_1, src_lat * 0.5, atol=0.1, rtol=0.1)


def test_l2_reversed_block_pairs_coalesce_host_slab_and_preserve_qwen2_outlier_kl() -> None:
    """Regression test for BlockManager tail-first reversed eviction pairs at block_size=256
    with Qwen2.5-style large per-channel k_proj bias outliers and position-0 attention sinks."""
    qwen_like = ModelConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
    )
    n_blk, bs = 16, 256
    torch.manual_seed(42)
    l1_ref = PagedKVCache(
        qwen_like, num_blocks=n_blk, block_size=bs, device="cpu", dtype=torch.float16
    )
    l1_fp8 = PagedKVCache(
        qwen_like, num_blocks=n_blk, block_size=bs, device="cpu", dtype=torch.float16
    )

    bias = torch.randn(1, 1, 4, 128) * 3.0
    bias[..., :8] = torch.tensor([180.0, -140.0, 95.0, -110.0, 75.0, -85.0, 130.0, -160.0])
    k_src = (bias + torch.randn(n_blk, bs, 4, 128) * 1.8).to(torch.float16)
    k_src[0, 0] = (k_src[0, 0].float() * 3.5).to(torch.float16)
    v_src = (torch.randn(n_blk, bs, 4, 128) * 1.2).to(torch.float16)

    for layer in range(2):
        l1_ref.k_cache[layer].copy_(k_src)
        l1_ref.v_cache[layer].copy_(v_src)
        l1_fp8.k_cache[layer].copy_(k_src)
        l1_fp8.v_cache[layer].copy_(v_src)

    host_fp16 = HostKVCache(
        qwen_like, num_blocks=n_blk, block_size=bs, l1_device="cpu", l1_dtype=torch.float16,
        host_kv_dtype="fp16",
    )
    host_fp8 = HostKVCache(
        qwen_like, num_blocks=n_blk, block_size=bs, l1_device="cpu", l1_dtype=torch.float16,
        host_kv_dtype="fp8",
    )
    assert host_fp8.memory_bytes() < 0.52 * host_fp16.memory_bytes()

    # Tail-first BlockManager eviction order: L1 [15..0] -> L2 [0..15]
    reversed_d2h = [(n_blk - 1 - i, i) for i in range(n_blk)]
    # Wake restoration into permuted L1 blocks: L2 [15..0] -> L1 [0..15]
    reversed_h2d = [(n_blk - 1 - i, i) for i in range(n_blk)]

    d2h_plan = host_fp8._build_d2h_plan(reversed_d2h)
    h2d_plan = host_fp8._build_h2d_plan(reversed_h2d)
    assert d2h_plan is not None and d2h_plan.host_runs == [(0, 0, n_blk)]
    assert h2d_plan is not None and h2d_plan.host_runs == [(0, 0, n_blk)]

    # 1. Lossless FP16 reversed spill & restore must be bit-exact.
    host_fp16.spill_blocks(l1_ref, reversed_d2h)
    l1_ref.reset()
    host_fp16.begin_prefetch(l1_ref, reversed_h2d, pipelined=False)
    assert torch.equal(l1_ref.k_cache[0], k_src)
    assert torch.equal(l1_ref.v_cache[1], v_src)

    # 2. Channel-centered FP8 reversed spill & restore must preserve high-bias attention KL.
    host_fp8.spill_blocks(l1_fp8, reversed_d2h)
    l1_fp8.reset()
    host_fp8.begin_prefetch(l1_fp8, reversed_h2d, pipelined=True)
    host_fp8.end_prefetch(l1_fp8)

    q = (torch.randn(64, 4, 128) * 1.5).to(torch.float32)
    scores_ref = torch.einsum(
        "qhd,khd->hqk", q, k_src.float().reshape(-1, 4, 128)
    ) / (128.0 ** 0.5)
    scores_fp8 = torch.einsum(
        "qhd,khd->hqk", q, l1_fp8.k_cache[0].float().reshape(-1, 4, 128)
    ) / (128.0 ** 0.5)
    p_ref = torch.softmax(scores_ref.double(), dim=-1)
    p_fp8 = torch.softmax(scores_fp8.double(), dim=-1)
    kl = (p_ref * (p_ref.clamp_min(1e-30).log() - p_fp8.clamp_min(1e-30).log())).sum(dim=-1)
    assert float(kl.mean().item()) < 5e-3


def test_l2_inference_mode_to_eager_step_logits_noncontiguous_safety() -> None:
    """Regression test: lazy index/staging buffers allocated inside @torch.inference_mode()
    must remain mutable when subsequent transfers or step_logits calls run outside InferenceMode."""
    eng = _make_l2_engine(num_l1_blocks=10, num_l2_blocks=32, host_kv_dtype="fp8", pipelined=True)
    assert eng.host_cache is not None
    sp = SamplingParams.greedy(1, ignore_eos=True)
    g = torch.Generator().manual_seed(303)
    base_ctx = torch.randint(2, CFG.vocab_size, (32,), generator=g).tolist()  # 8 blocks
    query_sfx = torch.randint(2, CFG.vocab_size, (8,), generator=g).tolist()  # 2 blocks
    churn = torch.randint(2, CFG.vocab_size, (37,), generator=g).tolist()     # 10 blocks

    # `eng.step()` runs under `@torch.inference_mode()`.
    eng.add_request("seed", base_ctx + [query_sfx[0]], sp)
    while eng.has_unfinished_requests():
        eng.step()
    eng.add_request("churn", churn, sp)
    while eng.has_unfinished_requests():
        eng.step()

    #Also force `_ensure_index_buffers` allocation inside `inference_mode` and mutate outside:
    with torch.inference_mode():
        pin_buf, _ = eng.host_cache._ensure_index_buffers(16, is_h2d=False)
        pin_buf.numpy()[:4] = [3, 2, 1, 0]
    pin_buf.numpy()[:4] = [7, 5, 3, 1]
    assert pin_buf[:4].tolist() == [7, 5, 3, 1]

    eng.add_request("wake-kl", base_ctx + query_sfx, sp)
    so = eng.scheduler.schedule()
    logits = eng.step_logits(so, all_positions=True)
    assert logits.shape == (len(query_sfx), CFG.vocab_size)
    assert not torch.isnan(logits).any()


