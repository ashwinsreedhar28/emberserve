"""Unit tests for the decode-step host and CUDA-graph wrapper fast paths."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

from emberserve.attn.base import AttnMetadata
from emberserve.attn.cuda_graphs import CUDAGraphRunner
from emberserve.config import EngineConfig, ModelConfig
from emberserve.engine import LLMEngine
from emberserve.kv.block_manager import BlockManager
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.sampling import Sampler
from emberserve.sched.request import Request, SamplingParams


def _make_async_engine() -> LLMEngine:
    cfg = ModelConfig.tiny()
    model = Qwen2ForCausalLM(cfg)
    reset_parameters_deterministic(model, 0)
    ecfg = EngineConfig(
        device="cpu", dtype=torch.float32, block_size=4, num_gpu_blocks=128,
        max_num_seqs=16, max_num_batched_tokens=256, max_model_len=128,
        attn_backend="paged_torch", async_scheduling=True,
    )
    return LLMEngine(model, cfg, ecfg, tokenizer=None)


def test_block_manager_append_slots_fast_path_and_boundary():
    bm = BlockManager(num_blocks=8, block_size=4)
    bm.allocate(0, 3)  # 1 block (capacity 4)
    assert bm.append_slots(0, 1) == []  # 4 <= 4: fast path
    assert bm.get_num_tokens(0) == 4 and len(bm.get_block_table(0)) == 1
    new = bm.append_slots(0, 1)         # 5 > 4: allocates second block
    assert len(new) == 1 and bm.get_num_tokens(0) == 5 and len(bm.get_block_table(0)) == 2


def test_sampler_greedy_fp16_bf16_matches_fp32_without_cast():
    torch.manual_seed(0)
    sampler = Sampler("cpu")
    reqs = [Request(f"r{i}", [1, 2], SamplingParams.greedy(8)) for i in range(6)]
    for dtype in (torch.float16, torch.bfloat16):
        logits = torch.randn(6, 256, dtype=dtype)
        got = sampler.sample_tensor(logits, reqs)
        want = torch.argmax(logits.float(), dim=-1)
        assert torch.equal(got, want)


def test_pending_identity_and_nonneg_block_tables_in_async_decode():
    eng = _make_async_engine()
    sp = SamplingParams.greedy(8, ignore_eos=True)
    for i in range(4):
        eng.add_request(f"r{i}", [10 + i, 20 + i, 30 + i], sp)
    eng.step()  # prefill
    so1 = eng.scheduler.schedule()
    plan1 = eng._plan_inputs(so1)
    assert plan1.pending_identity
    inp1, meta1 = eng._materialize(plan1)
    assert torch.equal(inp1, eng._pending.sampled_dev[:4])
    assert meta1.pos_slot_2d is not None and meta1.pos_slot_2d.shape == (2, 4)
    assert meta1.block_tables_nonneg is meta1.block_tables
    assert meta1.block_tables is not None and int(meta1.block_tables.min()) >= 0

    # If a request in the middle was aborted/dropped, pending_row != row_idx -> pending_identity False.
    eng.reset()
    for i in range(4):
        eng.add_request(f"r{i}", [10 + i, 20 + i, 30 + i], sp)
    eng.step()  # prefill -> pending_rows 0, 1, 2, 3
    eng.abort_request("r1")
    so2 = eng.scheduler.schedule()
    plan2 = eng._plan_inputs(so2)
    assert not plan2.pending_identity
    assert plan2.fill_rows == [0, 1, 2] and plan2.fill_src == [0, 2, 3]
    inp2, _ = eng._materialize(plan2)
    want = eng._pending.sampled_dev[torch.tensor([0, 2, 3])]
    assert torch.equal(inp2, want)


def test_cuda_graph_runner_dirty_rows_skips_redundant_padding():
    """Verify _fill_padding only runs when batch shrinks below _dirty_rows, and clone_logits=False."""
    cfg = ModelConfig.tiny()
    model = Qwen2ForCausalLM(cfg)
    backend = MagicMock()
    backend.cache.num_blocks = 16
    runner = CUDAGraphRunner(
        model, backend, max_model_len=32, block_size=4, scratch_block=15,
        buckets=(4, 8), max_batch=8, device="cpu",
    )
    runner._captured = True
    fake_g4 = MagicMock()
    fake_g8 = MagicMock()
    runner.graphs = {4: fake_g4, 8: fake_g8}
    calls = []
    orig_fill = runner._fill_padding

    def spy_fill(start, end=None):
        calls.append((start, end))
        return orig_fill(start, end)

    runner._fill_padding = spy_fill  # type: ignore[method-assign]

    def make_meta(b: int):
        pos_slot = torch.stack([torch.arange(b, dtype=torch.int64),
                                torch.arange(b, dtype=torch.int64)])
        bt = torch.zeros((b, 2), dtype=torch.int32)
        return AttnMetadata(
            is_prefill=False, seq_ids=list(range(b)), query_lens=[1] * b,
            context_lens=[1] * b, positions=pos_slot[0], slot_mapping=pos_slot[1],
            block_tables=bt, block_size=4, context_lens_t=torch.ones(b, dtype=torch.int32),
            block_tables_nonneg=bt, pos_slot_2d=pos_slot,
        )

    # Steady batch=6 (bucket 8): rows [6, 8) already padded from init -> 0 _fill_padding calls.
    out1 = runner.run(torch.ones(6, dtype=torch.int64), make_meta(6), clone_logits=False)
    out2 = runner.run(torch.ones(6, dtype=torch.int64), make_meta(6), clone_logits=True)
    assert calls == []
    assert out1.data_ptr() == runner.logits.data_ptr()
    assert out2.data_ptr() != runner.logits.data_ptr()

    # Shrink batch 6 -> 3: must clean only [3, 6) once, then 0 calls on repeat batch=3.
    runner.run(torch.ones(3, dtype=torch.int64), make_meta(3), clone_logits=False)
    assert calls == [(3, 6)]
    assert (runner.block_tables[3:6, 0] == 15).all()
    runner.run(torch.ones(3, dtype=torch.int64), make_meta(3), clone_logits=False)
    assert calls == [(3, 6)]
    # Grow batch 3 -> 5: rows [5, 8) are already clean -> 0 calls.
    runner.run(torch.ones(5, dtype=torch.int64), make_meta(5), clone_logits=False)
    assert calls == [(3, 6)]
    assert (runner.block_tables[5:, 0] == 15).all()
