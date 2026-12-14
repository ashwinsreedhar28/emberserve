"""PR 3 unit tests: CUDA-Graph-Safe Symmetric P/D Loop & CUPTI_ACTIVITY_KIND_GRAPH_TRACE verifier."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_symmetric_pd as sym_bench  # noqa: E402
import nsys_step_report as rep  # noqa: E402
from emberserve.attn.cuda_graphs import CUDAGraphRunner  # noqa: E402
from emberserve.attn.piecewise_graphs import PiecewiseGraphRunner  # noqa: E402
from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.llm import LLM  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.sched.request import SamplingParams  # noqa: E402

CFG = ModelConfig.tiny(num_hidden_layers=3)
BLOCK = 4
MS = 1_000_000


def _make_base_engine(
    *,
    chunked: bool,
    async_sched: bool,
    num_l1_blocks: int = 128,
    num_l2_blocks: int = 64,
    install_cpu_graphs: bool = True,
    install_piecewise: bool = False,
) -> LLMEngine:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 17)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=BLOCK,
        num_gpu_blocks=num_l1_blocks,
        num_host_blocks=num_l2_blocks,
        max_num_seqs=32,
        max_num_batched_tokens=32 if chunked else 256,
        max_model_len=256,
        attn_backend="paged_torch",
        enable_prefix_caching=True,
        enable_chunked_prefill=chunked,
        async_scheduling=async_sched,
    )
    eng = LLMEngine(model, CFG, ecfg, tokenizer=None)
    if install_cpu_graphs:
        # Reserve the last L1 block as scratch for CUDAGraphRunner padding rows, matching CUDA init.
        scratch = num_l1_blocks - 1
        eng.block_manager._free.remove(scratch)
        eng.scratch_block = scratch
        gr = CUDAGraphRunner(
            eng.model,
            eng.backend,
            max_model_len=ecfg.max_model_len,
            block_size=BLOCK,
            scratch_block=scratch,
            buckets=(1, 2, 4, 8, 16, 32),
            max_batch=32,
            device="cpu",
        )
        gr.capture(allow_cpu_eager_capture=True)
        eng.graph_runner = gr
    if install_piecewise:
        pw = PiecewiseGraphRunner(
            eng.model,
            eng.backend,
            max_tokens=max(ecfg.max_num_batched_tokens, ecfg.max_num_seqs),
            buckets=(8, 16, 32, 64, 128, 256),
            device="cpu",
        )
        pw.capture()
        eng.piecewise_runner = pw
    return eng


def _solo_oracle(prompt_ids: list[int], max_tokens: int) -> list[int]:
    model = Qwen2ForCausalLM(CFG)
    reset_parameters_deterministic(model, 17)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=BLOCK,
        num_gpu_blocks=128,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        max_model_len=256,
        attn_backend="paged_torch",
    )
    eng = LLMEngine(model, CFG, ecfg, tokenizer=None)
    sp = SamplingParams.greedy(max_tokens, ignore_eos=True)
    return LLM.from_engine(eng).generate([prompt_ids], sp)[0].output_token_ids


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("async_sched", [False, True])
@pytest.mark.parametrize("piecewise", [False, True])
def test_symmetric_pd_interleaved_vljepa_bursts_preserve_graphs_and_exact_tokens(
    chunked: bool, async_sched: bool, piecewise: bool
) -> None:
    g = torch.Generator().manual_seed(404)
    # 5 steady-state decode requests (between buckets 4 and 8 -> bucket 8 with padding!)
    bg_prompts = [torch.randint(2, CFG.vocab_size, (11,), generator=g).tolist() for _ in range(5)]
    # Two VL-JEPA selective-decoding bursts of long prompts (50 tokens > 32 chunk cap!)
    burst1_prompts = [torch.randint(2, CFG.vocab_size, (50,), generator=g).tolist() for _ in range(2)]
    burst2_prompts = [torch.randint(2, CFG.vocab_size, (38,), generator=g).tolist() for _ in range(3)]

    eng = _make_base_engine(
        chunked=chunked,
        async_sched=async_sched,
        install_cpu_graphs=True,
        install_piecewise=piecewise,
    )
    outputs: dict[str, list[int]] = {}

    for i, p in enumerate(bg_prompts):
        eng.add_request(f"bg-{i}", p, SamplingParams.greedy(18, ignore_eos=True))

    # Prefill background requests + run 4 pure decode steps.
    decode_seen = 0
    while decode_seen < 4:
        for o in eng.step():
            if o.finished:
                outputs[o.request_id] = o.output_token_ids
        if eng.stats and not eng.stats[-1].is_prefill:
            decode_seen += 1

    # Inject VL-JEPA selective-decoding burst #1 mid-decode!
    for j, p in enumerate(burst1_prompts):
        eng.add_request(f"burst1-{j}", p, SamplingParams.greedy(6, ignore_eos=True))

    # Run 6 steps (interleaving mixed/prefill burst steps and pure decode resumptions).
    for _ in range(6):
        for o in eng.step():
            if o.finished:
                outputs[o.request_id] = o.output_token_ids

    # Inject VL-JEPA selective-decoding burst #2 while burst #1 and background are decoding!
    for j, p in enumerate(burst2_prompts):
        eng.add_request(f"burst2-{j}", p, SamplingParams.greedy(5, ignore_eos=True))

    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                outputs[o.request_id] = o.output_token_ids

    # Verify zero graph recaptures, intact static/cache addresses, and multiple P<->D transitions.
    pd = eng.pd_stats()
    assert pd["graph_captures"] == 1
    assert pd["graph_replays"] > 0
    assert pd["pd_transitions"] >= 4
    assert pd["graph_addresses_intact"] is True

    # Verify every single request produced bit-identical greedy tokens to its isolated solo run.
    for i, p in enumerate(bg_prompts):
        assert outputs[f"bg-{i}"] == _solo_oracle(p, 18)
    for j, p in enumerate(burst1_prompts):
        assert outputs[f"burst1-{j}"] == _solo_oracle(p, 6)
    for j, p in enumerate(burst2_prompts):
        assert outputs[f"burst2-{j}"] == _solo_oracle(p, 5)


def test_verify_graph_trace_no_recapture_passes_and_detects_recapture(tmp_path: Path) -> None:
    tid = (1 << 24) | 7
    gpid = 1 << 24

    def build_graph_db(path: Path, *, inject_recapture: bool) -> None:
        db = sqlite3.connect(str(path))
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.executemany(
            "INSERT INTO StringIds VALUES (?, ?)",
            [
                (1, "cudaGraphLaunch_v10000"),
                (2, "cudaLaunchKernel_v7000"),
                (3, "cudaGraphInstantiateWithFlags_v11040"),
                (100, "decode N=8"),
                (101, "prefill_burst B=0"),
                (102, "decode N=10"),
            ],
        )
        db.execute(
            "CREATE TABLE NVTX_EVENTS "
            "(start INTEGER, end INTEGER, eventType INTEGER, globalTid INTEGER, textId INTEGER)"
        )
        # Two decode steps [10..11, 12..13], then a long 15 ms prefill burst [14..29],
        # then two post-burst decode steps [30..31, 32..33].
        db.executemany(
            "INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?)",
            [
                (10 * MS, 11 * MS, tid, 100),
                (12 * MS, 13 * MS, tid, 100),
                (14 * MS, 29 * MS, tid, 101),
                (30 * MS, 31 * MS, tid, 102),
                (32 * MS, 33 * MS, tid, 102),
            ],
        )
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME "
            "(start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER)"
        )
        runtime_rows = [
            (int(10.2 * MS), int(10.3 * MS), tid, 1, 1),
            (int(12.2 * MS), int(12.3 * MS), tid, 2, 1),
            (int(15.0 * MS), int(16.0 * MS), tid, 99, 2),  # eager prefill kernel inside burst
            (int(30.2 * MS), int(30.3 * MS), tid, 3, 1),
            (int(32.2 * MS), int(32.3 * MS), tid, 4, 1),
        ]
        if inject_recapture:
            runtime_rows.append((int(29.5 * MS), int(29.9 * MS), tid, 105, 3))
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", runtime_rows
        )
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
            "(start INTEGER, end INTEGER, correlationId INTEGER, globalPid INTEGER)"
        )
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (?, ?, ?, ?)",
            [
                (int(10.5 * MS), int(11.8 * MS), 1, gpid),
                (int(12.5 * MS), int(13.8 * MS), 2, gpid),
                (int(30.5 * MS), int(31.8 * MS), 3, gpid),
                (int(32.5 * MS), int(33.8 * MS), 4, gpid),
            ],
        )
        db.commit()
        db.close()

    ok_db = tmp_path / "sym_ok.sqlite"
    build_graph_db(ok_db, inject_recapture=False)
    v_ok = rep.verify_graph_trace_no_recapture(ok_db)
    assert v_ok["ok"] is True
    assert v_ok["decode_steps"] == 4
    assert v_ok["graph_trace_rows"] == 4
    assert v_ok["recapture_api_calls"] == []
    assert v_ok["post_burst_decode_resumptions"] == 1
    assert v_ok["post_burst_graphed_resumptions"] == 1

    bad_db = tmp_path / "sym_bad.sqlite"
    build_graph_db(bad_db, inject_recapture=True)
    v_bad = rep.verify_graph_trace_no_recapture(bad_db)
    assert v_bad["ok"] is False
    assert v_bad["recapture_api_calls"] == ["cudaGraphInstantiateWithFlags_v11040"]


def test_bench_symmetric_pd_tiny_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_json = tmp_path / "sym_pd.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_symmetric_pd.py",
            "--tiny",
            "--enable-chunked-prefill",
            "--num-host-blocks",
            "64",
            "--decode-seqs",
            "6",
            "--burst-seqs",
            "2",
            "--burst-prompt-len",
            "32",
            "--decode-steps-per-phase",
            "4",
            "--num-bursts",
            "2",
            "--json",
            str(out_json),
        ],
    )
    assert sym_bench.main() == 0
    payload = json.loads(out_json.read_text())
    assert payload["pd_stats"]["pd_transitions"] >= 4
    assert payload["pd_stats"]["graph_addresses_intact"] is True
