"""Unit tests for Wave 2: Adaptive L2 crossover, MLA+MoE L2 BF16/FP8 tiering, and Forkable Steering + SVReg."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from emberserve.attn.cuda_graphs import CUDAGraphRunner
from emberserve.attn.piecewise_graphs import PiecewiseGraphRunner
from emberserve.config import EngineConfig, MLAConfig, ModelConfig, MoEConfig
from emberserve.engine import LLMEngine
from emberserve.kv.l2_cache import HostKVCache
from emberserve.kv.prefix_cache import EvictionPriority
from emberserve.llm import LLM
from emberserve.model.deepseek import DeepseekForCausalLM
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.sched.request import SamplingParams
from emberserve.steering import (
    LayerSteering,
    SubspaceSteeringSpec,
    compute_svreg_profile,
)
from tests.test_prefix_cache import check_invariants

CFG = ModelConfig.tiny(num_hidden_layers=4, max_position_embeddings=1024)
MLA_CFG = ModelConfig(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=1024,
    attention_bias=False,
    model_type="deepseek_v3",
    mla=MLAConfig(
        q_lora_rank=None,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
    ),
    moe=MoEConfig(
        hidden_size=64,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
    ),
    first_k_dense_replace=1,
)


def test_adaptive_l2_prefetch_crossover_policy_and_engine_switching() -> None:
    host_fp16 = HostKVCache(
        CFG, num_blocks=16, block_size=16, l1_device="cpu", l1_dtype=torch.float16,
        host_kv_dtype="fp16",
    )
    host_fp8 = HostKVCache(
        CFG, num_blocks=16, block_size=16, l1_device="cpu", l1_dtype=torch.float16,
        host_kv_dtype="fp8",
    )
    # Small query (<256 tokens) and sub-128 MiB transfer -> bulk upfront (False).
    assert host_fp16.should_pipeline_prefetch(8, step_tokens=64) is False
    assert host_fp8.should_pipeline_prefetch(8, step_tokens=64) is False
    # Compute-rich step (>=256 tokens) -> layer-pipelined (True) for both FP16 and FP8.
    assert host_fp16.should_pipeline_prefetch(8, step_tokens=256) is True
    assert host_fp8.should_pipeline_prefetch(8, step_tokens=512) is True
    # Payload >= min_h2d_bytes -> layer-pipelined (True) even for short queries; below -> bulk (False).
    fp16_thresh = host_fp16.bytes_per_block_all_layers() * 4
    assert (
        host_fp16.should_pipeline_prefetch(4, step_tokens=64, min_h2d_bytes=fp16_thresh)
        is True
    )
    assert (
        host_fp8.should_pipeline_prefetch(4, step_tokens=64, min_h2d_bytes=fp16_thresh)
        is False
    )

    # End-to-end LLMEngine with layer_pipelined_prefetch="auto":
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 31)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=8,
        num_gpu_blocks=44,
        num_host_blocks=64,
        host_kv_dtype="auto",
        layer_pipelined_prefetch="auto",
        enable_prefix_caching=True,
        max_num_seqs=8,
        max_num_batched_tokens=512,
        max_model_len=512,
        attn_backend="paged_torch",
    )
    eng = LLMEngine(model, CFG, ecfg, tokenizer=None)
    ref_eng = LLMEngine(
        model,
        CFG,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            block_size=8,
            num_gpu_blocks=128,
            enable_prefix_caching=False,
            max_num_seqs=8,
            max_num_batched_tokens=512,
            max_model_len=512,
            attn_backend="paged_torch",
        ),
        tokenizer=None,
    )
    assert eng.host_cache is not None
    g = torch.Generator().manual_seed(99)
    prefix = torch.randint(2, CFG.vocab_size, (32,), generator=g).tolist()  # 4 blocks
    churn = torch.randint(2, CFG.vocab_size, (340,), generator=g).tolist()  # 43 blocks -> evicts L1
    short_q = [11, 12, 13, 14]  # 4 tokens (<256) -> bulk upfront
    long_q = torch.randint(2, CFG.vocab_size, (260,), generator=g).tolist()  # 260 tokens (>=256) -> pipelined

    sp = SamplingParams.greedy(3, ignore_eos=True)
    # 1. Seed -> churn -> short wake (must pick bulk upfront and match uncached bit-exact).
    LLM.from_engine(eng).generate([prefix + [5]], sp)
    LLM.from_engine(eng).generate([churn], sp)
    out_short = LLM.from_engine(eng).generate([prefix + short_q], sp)[0].output_token_ids
    ref_short = LLM.from_engine(ref_eng).generate([prefix + short_q], sp)[0].output_token_ids
    assert out_short == ref_short
    assert eng.host_cache.bulk_prefetch_steps == 1
    assert eng.host_cache.pipelined_prefetch_steps == 0
    assert eng.host_cache.last_prefetch_was_pipelined is False
    assert eng.host_cache.last_pipelined_layers == []

    # 2. Churn again -> long wake (260 query tokens >= 256 -> must pick layer-pipelined!).
    churn2 = [(churn[0] + 7) % (CFG.vocab_size - 4) + 2] + churn[1:]
    LLM.from_engine(eng).generate([churn2], sp)
    out_long = LLM.from_engine(eng).generate([prefix + long_q], sp)[0].output_token_ids
    ref_long = LLM.from_engine(ref_eng).generate([prefix + long_q], sp)[0].output_token_ids
    assert out_long == ref_long
    assert eng.host_cache.bulk_prefetch_steps == 1
    assert eng.host_cache.pipelined_prefetch_steps == 1
    assert eng.host_cache.last_prefetch_was_pipelined is True
    assert eng.host_cache.last_pipelined_layers == [0, 1, 2, 3]


@pytest.mark.parametrize("l1_dtype", [torch.float32, torch.bfloat16])
def test_mla_moe_engine_l2_lossless_and_fp8_full_vocab_kl(l1_dtype: torch.dtype) -> None:
    model = DeepseekForCausalLM(MLA_CFG)
    reset_parameters_deterministic(model, 53)
    model = model.to("cpu", l1_dtype).eval()

    g = torch.Generator().manual_seed(505)
    prefix = torch.randint(2, MLA_CFG.vocab_size, (32,), generator=g).tolist()  # 4 blocks of 8
    churn = torch.randint(2, MLA_CFG.vocab_size, (73,), generator=g).tolist()   # 10 blocks -> evicts L1
    query = [17, 19, 23, 29, 31]
    sp = SamplingParams.greedy(1, ignore_eos=True)

    def make_mla_eng(n_host: int, h_dtype: str) -> LLMEngine:
        return LLMEngine(
            model,
            MLA_CFG,
            EngineConfig(
                device="cpu",
                dtype=l1_dtype,
                block_size=8,
                num_gpu_blocks=11,
                num_host_blocks=n_host,
                host_kv_dtype=h_dtype,
                layer_pipelined_prefetch="auto",
                enable_prefix_caching=n_host > 0,
                enable_dag_eviction=n_host > 0,
                attn_backend="mla_torch",
                max_num_seqs=8,
                max_num_batched_tokens=256,
                max_model_len=256,
            ),
            tokenizer=None,
        )

    eng_recomp = make_mla_eng(0, "auto")
    eng_l1_hit = LLMEngine(
        model,
        MLA_CFG,
        EngineConfig(
            device="cpu",
            dtype=l1_dtype,
            block_size=8,
            num_gpu_blocks=32,
            num_host_blocks=0,
            enable_prefix_caching=True,
            attn_backend="mla_torch",
            max_num_seqs=8,
            max_num_batched_tokens=256,
            max_model_len=256,
        ),
        tokenizer=None,
    )
    eng_lossless = make_mla_eng(32, "auto")
    eng_fp8 = make_mla_eng(32, "fp8")
    assert eng_fp8.host_cache is not None and eng_fp8.host_cache.is_mla and eng_fp8.host_cache.is_fp8

    LLM.from_engine(eng_l1_hit).generate([prefix + [query[0]]], sp)
    for eng in (eng_lossless, eng_fp8):
        LLM.from_engine(eng).generate([prefix + [query[0]]], sp)
        LLM.from_engine(eng).generate([churn], sp)

    eng_recomp.add_request("w", prefix + query, sp)
    eng_l1_hit.add_request("w", prefix + query, sp)
    eng_lossless.add_request("w", prefix + query, sp)
    eng_fp8.add_request("w", prefix + query, sp)

    log_recomp = eng_recomp.step_logits(eng_recomp.scheduler.schedule(), all_positions=True)[
        -len(query) :
    ].double()
    log_l1_hit = eng_l1_hit.step_logits(eng_l1_hit.scheduler.schedule(), all_positions=True).double()
    log_lossless = eng_lossless.step_logits(
        eng_lossless.scheduler.schedule(), all_positions=True
    ).double()
    log_fp8 = eng_fp8.step_logits(eng_fp8.scheduler.schedule(), all_positions=True).double()

    # L2 lossless restore has identical query batch shape [5, d] to L1 prefix hit -> bit-for-bit equal!
    assert torch.equal(log_l1_hit, log_lossless)
    # Full [37, d] recompute GEMM matches [5, d] cached GEMM to float32 BLAS precision (<1e-5).
    assert torch.allclose(log_recomp, log_lossless, atol=1e-5, rtol=1e-5)
    log_p = torch.log_softmax(log_lossless, dim=-1)
    log_q = torch.log_softmax(log_fp8, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    assert float(kl.max().item()) < 5e-3
    assert torch.equal(log_lossless.argmax(dim=-1), log_fp8.argmax(dim=-1))


@pytest.mark.parametrize("is_mla", [False, True])
@pytest.mark.parametrize("steer_start_pos", [16, 19])  # aligned (block 2) and unaligned (mid-block 2)
def test_forkable_steering_zero_contamination_dag_branch_and_svreg(
    is_mla: bool, steer_start_pos: int
) -> None:
    cfg = MLA_CFG if is_mla else CFG
    model: torch.nn.Module = DeepseekForCausalLM(cfg) if is_mla else Qwen2ForCausalLM(cfg)
    reset_parameters_deterministic(model, 71)
    backend_name = "mla_torch" if is_mla else "paged_torch"
    bs = 8

    g = torch.Generator().manual_seed(707)
    # Identical 36-token prompt across unsteered stock AND two differently-steered branches!
    same_prompt = torch.randint(2, cfg.vocab_size, (36,), generator=g).tolist()
    d = cfg.hidden_size
    rng_np = np.random.default_rng(1234)
    dir_a = rng_np.standard_normal((1, d))
    dir_b = rng_np.standard_normal((2, d))
    vec_b = rng_np.standard_normal(d) * 0.5

    def build_specs(capture: bool = False) -> tuple[SubspaceSteeringSpec, SubspaceSteeringSpec]:
        s_a = SubspaceSteeringSpec(
            {1: LayerSteering(basis=dir_a, beta=1.0), 2: LayerSteering(basis=dir_a, beta=1.0)},
            steer_start_pos=steer_start_pos,
            label="orth_a",
            capture_diagnostics=capture,
        )
        s_b = SubspaceSteeringSpec(
            {1: LayerSteering(basis=dir_b, beta=1.0, vector=vec_b, alpha=0.8)},
            steer_start_pos=steer_start_pos,
            label="hybrid_b",
            capture_diagnostics=False,
        )
        return s_a, s_b

    sp = SamplingParams.greedy(6, ignore_eos=True)

    # 1. Isolated uncached reference runs for stock, branch A, and branch B.
    def run_isolated(spec: SubspaceSteeringSpec | None) -> tuple[torch.Tensor, list[int]]:
        eng_iso = LLMEngine(
            model,
            cfg,
            EngineConfig(
                device="cpu",
                dtype=torch.float32,
                block_size=bs,
                num_gpu_blocks=64,
                enable_prefix_caching=False,
                attn_backend=backend_name,
                max_num_seqs=8,
                max_num_batched_tokens=256,
                max_model_len=256,
            ),
            tokenizer=None,
        )
        eng_iso.add_request("p", same_prompt, SamplingParams.greedy(1, ignore_eos=True), steering=spec)
        first_logits = eng_iso.step_logits(eng_iso.scheduler.schedule(), all_positions=False).clone()
        eng_iso.reset()
        eng_iso.add_request("g", same_prompt, sp, steering=spec)
        out_ids: list[int] = []
        while eng_iso.has_unfinished_requests():
            for ro in eng_iso.step():
                if ro.finished:
                    out_ids = list(ro.output_token_ids)
        return first_logits, out_ids

    iso_s_a, iso_s_b = build_specs(capture=False)
    ref_log_0, ref_out_0 = run_isolated(None)
    ref_log_a, ref_out_a = run_isolated(iso_s_a)
    ref_log_b, ref_out_b = run_isolated(iso_s_b)
    assert not torch.allclose(ref_log_0, ref_log_a), "steering A must change post-fork logits"
    assert not torch.allclose(ref_log_a, ref_log_b), "steering B must differ from A"

    # 2. Shared L1 + L2 + DAG engine: seed with unsteered prompt, then fork stock + A + B concurrently!
    eng = LLMEngine(
        model,
        cfg,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            block_size=bs,
            num_gpu_blocks=48,
            num_host_blocks=64,
            host_kv_dtype="auto",
            layer_pipelined_prefetch="auto",
            enable_prefix_caching=True,
            enable_dag_eviction=True,
            enable_chunked_prefill=True,
            max_num_seqs=8,
            max_num_batched_tokens=128,
            max_model_len=256,
            attn_backend=backend_name,
        ),
        tokenizer=None,
    )
    # Run stock once so all 4 full blocks (32 tokens) of `same_prompt` are cached under salt=0.
    LLM.from_engine(eng).generate([same_prompt], SamplingParams.greedy(1, ignore_eos=True))
    check_invariants(eng.block_manager)

    s_a, s_b = build_specs(capture=True)
    r0 = eng.add_request("stock", same_prompt, sp, steering=None)
    ra = eng.add_request("branch-a", same_prompt, sp, steering=s_a)
    rb = eng.add_request("branch-b", same_prompt, sp, steering=s_b)

    so = eng.scheduler.schedule()
    assert len(so.scheduled) == 3
    expected_shared_prefix = (steer_start_pos // bs) * bs
    # Stock hits ALL 4 full blocks (32 tokens), while steered branches hit ONLY pre-fork blocks!
    assert r0.num_computed_tokens == 32
    assert ra.num_computed_tokens == expected_shared_prefix
    assert rb.num_computed_tokens == expected_shared_prefix
    # DAG lineage must detect `branch_fork` (never falsely compacting stock's blocks 2..3!).
    assert eng.block_manager.last_lineage is not None
    assert eng.block_manager.last_lineage.kind == "branch_fork"
    pc = eng.block_manager._prefix
    assert pc is not None
    for h_stock in eng.block_manager.full_chain_hashes(same_prompt):
        assert pc._hash_prio.get(h_stock) != EvictionPriority.DEAD_COMPACTED

    # Step through full concurrent chunked-prefill + decode for all 3 branches.
    # Re-run from clean reset after checking schedule invariants:
    eng.reset()
    LLM.from_engine(eng).generate([same_prompt], SamplingParams.greedy(1, ignore_eos=True))
    s_a, s_b = build_specs(capture=True)
    eng.add_request("stock", same_prompt, sp, steering=None)
    eng.add_request("branch-a", same_prompt, sp, steering=s_a)
    eng.add_request("branch-b", same_prompt, sp, steering=s_b)
    got: dict[str, list[int]] = {}
    while eng.has_unfinished_requests():
        for ro in eng.step():
            if ro.finished:
                got[ro.request_id] = list(ro.output_token_ids)
    check_invariants(eng.block_manager)

    assert got["stock"] == ref_out_0
    assert got["branch-a"] == ref_out_a
    assert got["branch-b"] == ref_out_b

    # Verify inline SVReg diagnostic on branch A's captured real rollout activations:
    sv = s_a.svreg_profile(n_directions=128, seed=20261101)
    assert sv["schema"] == "dsc_svreg_profile_v1"
    assert sv["has_target_subspace"] is True
    assert sv["summary"]["off_target_collapse_detected"] is False
    assert sv["summary"]["worst_off_target_min_quantile_slice_var_ratio"] > 0.999

    # Verify negative control: RMS-rescaled rank-1 collapse triggers off_target_collapse_detected!
    acts_b, _ = s_a.captured_activations()
    collapsed: dict[int, np.ndarray] = {}
    for li, xb_t in acts_b.items():
        xb = xb_t.double().numpy()
        # Collapse onto a single orthogonal vector while rescaling RMS identically
        v_orth = rng_np.standard_normal(d)
        q_t = s_a.layers[li].basis_f64
        assert q_t is not None
        v_orth = v_orth - (v_orth @ q_t.T) @ q_t
        v_orth = v_orth / np.linalg.norm(v_orth)
        xa_c = np.outer(xb @ v_orth, v_orth)
        rms_b = np.sqrt(np.mean(np.square(xb), axis=1, keepdims=True)).clip(min=1e-12)
        rms_a = np.sqrt(np.mean(np.square(xa_c), axis=1, keepdims=True)).clip(min=1e-12)
        collapsed[li] = xa_c * (rms_b / rms_a)
    sv_bad = compute_svreg_profile(
        acts_b,
        collapsed,
        target_subspace=s_a.target_subspaces(),
        n_directions=128,
        seed=20261101,
    )
    assert sv_bad["summary"]["max_abs_rms_rel_drift"] < 1e-9
    assert sv_bad["summary"]["off_target_collapse_detected"] is True
    assert sv_bad["summary"]["passed"] is False


def test_steering_skips_full_decode_graph_and_resumes_replay_plus_piecewise_parity() -> None:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 83)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=8,
        num_gpu_blocks=64,
        enable_prefix_caching=True,
        attn_backend="paged_torch",
        max_num_seqs=8,
        max_num_batched_tokens=128,
        max_model_len=128,
    )
    eng = LLMEngine(model, CFG, ecfg, tokenizer=None)
    # Install CPU eager stand-in CUDAGraphRunner to verify decode graph skip + resumption.
    assert eng.backend.cache is not None  # type: ignore[attr-defined]
    eng.scratch_block = 63
    runner = CUDAGraphRunner(
        eng.model,
        eng.backend,
        max_model_len=128,
        block_size=8,
        scratch_block=63,
        buckets=(1, 2, 4, 8),
        max_batch=8,
        device="cpu",
    )
    runner.capture(allow_cpu_eager_capture=True)
    eng.graph_runner = runner

    vec = np.ones(CFG.hidden_size, dtype=np.float64) * 0.25
    spec = SubspaceSteeringSpec({1: LayerSteering(vector=vec, alpha=1.0)}, steer_start_pos=8)
    prompt = list(range(10, 26))  # 16 tokens

    # Short steered request (2 decode tokens) + longer unsteered request (6 decode tokens).
    eng.add_request("long-unsteered", prompt, SamplingParams.greedy(6, ignore_eos=True))
    eng.add_request("short-steered", prompt, SamplingParams.greedy(2, ignore_eos=True), steering=spec)
    while eng.has_unfinished_requests():
        eng.step()

    pd = eng.pd_stats()
    assert pd["graph_captures"] == 1
    # Once `short-steered` finishes at token 2, `long-unsteered` resumes decode graph replay!
    assert pd["graph_replays"] >= 3
    assert pd["graph_addresses_intact"] is True

    # Also verify PiecewiseGraphRunner produces identical steered logits to eager model forward:
    eng_pw = LLMEngine(
        model,
        CFG,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            block_size=8,
            num_gpu_blocks=64,
            enable_prefix_caching=False,
            attn_backend="paged_torch",
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=128,
        ),
        tokenizer=None,
    )
    pw = PiecewiseGraphRunner(eng_pw.model, eng_pw.backend, max_tokens=64, buckets=(16, 32, 64), device="cpu")
    pw.capture()
    eng_pw.piecewise_runner = pw
    eng_pw.add_request("pw-s", prompt, SamplingParams.greedy(4, ignore_eos=True), steering=spec)
    out_pw: list[int] = []
    while eng_pw.has_unfinished_requests():
        for ro in eng_pw.step():
            if ro.finished:
                out_pw = list(ro.output_token_ids)

    eng_eager = LLMEngine(
        model,
        CFG,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            block_size=8,
            num_gpu_blocks=64,
            enable_prefix_caching=False,
            attn_backend="paged_torch",
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=128,
        ),
        tokenizer=None,
    )
    eng_eager.add_request("eg-s", prompt, SamplingParams.greedy(4, ignore_eos=True), steering=spec)
    out_eg: list[int] = []
    while eng_eager.has_unfinished_requests():
        for ro in eng_eager.step():
            if ro.finished:
                out_eg = list(ro.output_token_ids)
    assert out_pw == out_eg


def test_rotary_embedding_extends_when_max_model_len_exceeds_config() -> None:
    short_mla = ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=16,  # intentionally smaller than max_model_len=48
        attention_bias=False,
        model_type="deepseek_v3",
        mla=MLAConfig(
            q_lora_rank=None,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
        ),
    )
    model = DeepseekForCausalLM(short_mla)
    reset_parameters_deterministic(model, 5)
    eng = LLMEngine(
        model,
        short_mla,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            block_size=8,
            num_gpu_blocks=16,
            attn_backend="mla_torch",
            max_num_seqs=4,
            max_num_batched_tokens=48,
            max_model_len=48,
        ),
        tokenizer=None,
    )
    assert model.model.rotary_emb.max_position_embeddings == 48
    out = LLM.from_engine(eng).generate([list(range(2, 34))], SamplingParams.greedy(4, ignore_eos=True))
    assert len(out[0].output_token_ids) == 4

