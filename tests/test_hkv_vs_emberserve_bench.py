"""$0-CPU unit tests for `scripts/bench_hkv_vs_emberserve_l2.py`.

Verifies before provisioning any paid GPU pod:
  1. Single-threaded OpenMP/BLAS environment guards (`OMP_NUM_THREADS=1`, etc.).
  2. Exact `float64` full-vocabulary KL divergence (`nats`), top-1 token agreement (`%`),
     and paired 95% bootstrap confidence intervals (never top-K lower bounds).
  3. 4096-byte sector-aligned Direct-I/O INT8 KV block packing/unpacking, coalesced span
     planning, and `FallbackAlignedDirectFile` roundtrip / EOF / unaligned fallback behavior.
  4. Verbatim GSM8K answer extraction/grading and SWE-agent Turn-1 `ISSUE:` root-context
     extraction/grading.
  5. End-to-end `--tiny` `$0`-CPU execution and output JSON schema, zero-em-dash, and
     public-repo confidentiality validation.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_hkv_vs_emberserve_l2 as bench  # noqa: E402


def test_single_thread_blas_env_invariants() -> None:
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    assert os.environ.get("MKL_NUM_THREADS") == "1"


def test_exact_float64_full_vocab_kl_identity_and_analytic_2vocab() -> None:
    g = torch.Generator().manual_seed(42)
    logits = torch.randn((12, 513), generator=g, dtype=torch.float32) * 3.0
    ident = bench.compute_exact_float64_full_vocab_kl(logits, logits.clone())
    assert ident["full_vocabulary_float64"] is True
    assert ident["vocab_size"] == 513
    assert ident["num_positions"] == 12
    assert ident["mean_kl_nats"] == pytest.approx(0.0, abs=1e-14)
    assert ident["max_kl_nats"] == pytest.approx(0.0, abs=1e-14)
    assert ident["top1_agreement_pct"] == pytest.approx(100.0)

    # Analytic 2-token vocabulary check against closed-form Bernoulli KL
    ref = torch.tensor([[2.0, 0.0], [0.0, 1.5]], dtype=torch.float16)
    app = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float16)
    res = bench.compute_exact_float64_full_vocab_kl(ref, app, n_boot=1000, seed=7)

    p0 = 1.0 / (1.0 + math.exp(-float(ref[0, 0].to(torch.float64))))
    q0 = 1.0 / (1.0 + math.exp(-float(app[0, 0].to(torch.float64))))
    kl0 = p0 * math.log(p0 / q0) + (1.0 - p0) * math.log((1.0 - p0) / (1.0 - q0))

    p1 = 1.0 / (1.0 + math.exp(float(ref[1, 1].to(torch.float64))))
    q1 = 0.5
    kl1 = p1 * math.log(p1 / q1) + (1.0 - p1) * math.log((1.0 - p1) / (1.0 - q1))

    assert res["per_position_kl_nats"][0] == pytest.approx(kl0, rel=1e-11, abs=1e-12)
    assert res["per_position_kl_nats"][1] == pytest.approx(kl1, rel=1e-11, abs=1e-12)
    assert res["mean_kl_nats"] == pytest.approx(0.5 * (kl0 + kl1), rel=1e-7)
    assert res["ci95_kl_lo_nats"] <= res["mean_kl_nats"] <= res["ci95_kl_hi_nats"]


def test_full_vocab_kl_detects_tail_mass_missed_by_topk() -> None:
    """Ensure full-vocabulary KL captures tail divergence across all V columns (not just top-8)."""
    v_sz = 4096
    ref = torch.zeros((1, v_sz), dtype=torch.float32)
    ref[0, :8] = 3.0
    app = ref.clone()
    # Perturb only non-top-8 tail logits [8..4095] (top-8 logits are bit-identical)
    app[0, 8:] = -10.0
    res = bench.compute_exact_float64_full_vocab_kl(ref, app)
    assert res["top1_agreement_pct"] == 100.0
    assert res["mean_kl_nats"] > 5.0


def test_paired_bootstrap_ci_95_properties() -> None:
    vals = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3]
    ci = bench.paired_bootstrap_ci_95(vals, n_boot=2000, seed=99)
    assert ci["n_samples"] == 8
    assert ci["mean"] == pytest.approx(2.25)
    assert ci["median"] == pytest.approx(2.25)
    assert ci["ci95_lo"] < ci["mean"] < ci["ci95_hi"]
    assert ci["iqr"] > 0.0

    with pytest.raises(ValueError, match="Non-finite"):
        bench.paired_bootstrap_ci_95([1.0, float("nan")])


def test_aligned_4096_int8_block_pack_unpack_and_direct_io_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    b, hkv, d = 16, 4, 128
    n_blocks = 6
    n_tok = n_blocks * b
    k = rng.normal(0.0, 1.1, size=(n_tok, hkv, d)).astype(np.float32)
    v = rng.normal(0.0, 0.8, size=(n_tok, hkv, d)).astype(np.float32)
    pos = np.arange(100, 100 + n_tok, dtype=np.int32)

    raw, dt, nb = bench.pack_int8_kv_blocks(k, v, pos, block_size=b)
    assert nb == n_blocks
    assert dt.itemsize == 20480 == 5 * bench.SECTOR_SIZE
    assert len(raw) % bench.SECTOR_SIZE == 0

    blk_file = tmp_path / "layer0.blk"
    with bench.FallbackAlignedDirectFile(blk_file, truncate=True, use_o_direct=True) as f:
        assert f.pwrite(raw, 0) == len(raw)
        f.fdatasync()
        assert f.logical_size == len(raw)

        # Read non-contiguous blocks [1, 2, 5] via coalesced 4096-aligned spans
        spans = bench._coalesce_block_spans([1, 2, 5], dt.itemsize)
        assert len(spans) == 2
        fetched = b"".join(f.pread(blen, boff) for _, _, boff, blen in spans)
        with pytest.raises(EOFError):
            f.pread(bench.SECTOR_SIZE, len(raw))

    k_i8, v_i8, ks, vs, pos_out = bench.unpack_int8_kv_blocks(fetched, b, hkv, d)
    assert k_i8.shape == (3 * b, hkv, d)
    expected_pos = np.concatenate(
        [pos[1 * b : 3 * b], pos[5 * b : 6 * b]],
        axis=0,
    )
    np.testing.assert_array_equal(pos_out, expected_pos)

    k_deq = k_i8.astype(np.float32) * ks.astype(np.float32)[..., None]
    v_deq = v_i8.astype(np.float32) * vs.astype(np.float32)[..., None]
    k_ref = np.concatenate([k[1 * b : 3 * b], k[5 * b : 6 * b]], axis=0)
    v_ref = np.concatenate([v[1 * b : 3 * b], v[5 * b : 6 * b]], axis=0)
    assert np.max(np.abs(k_deq - k_ref)) < 0.05
    assert np.max(np.abs(v_deq - v_ref)) < 0.05


def test_gsm8k_and_swe_root_issue_graders() -> None:
    assert bench.extract_gsm8k_gold("Step 1: 12 + 30 = 42\n#### 1,042") == "1042"
    g1 = bench.grade_gsm8k_prediction("Therefore the total is #### 1,042", "1042")
    assert g1["strict_correct"] is True and g1["flexible_correct"] is True
    g2 = bench.grade_gsm8k_prediction("The answer is 1042 dollars.", "1042")
    assert g2["strict_correct"] is False and g2["flexible_correct"] is True

    swe_msgs = [
        {"role": "system", "text": "SETTING: You are an autonomous programmer."},
        {
            "role": "user",
            "text": (
                "We're currently solving the following issue within our repository. "
                "Here's the issue text:\nISSUE:\n"
                "ValueError: month must be in 1..12\n```console\n$ pypistats\n```"
            ),
        },
    ]
    issue_ln = bench.extract_swe_root_issue_line(swe_msgs)
    assert issue_ln == "ValueError: month must be in 1..12"
    assert bench.grade_swe_root_retrieval("`ValueError: month must be in 1..12`", issue_ln)["correct"]
    assert not bench.grade_swe_root_retrieval("TypeError: unrelated bug", issue_ln)["correct"]


def test_tiny_end_to_end_and_schema_validation(tmp_path: Path) -> None:
    out_json = tmp_path / "tiny_hkv_vs_es.json"
    rc = bench.main(
        [
            "--tiny",
            "--device",
            "cpu",
            "--context-lengths",
            "128",
            "--trials-per-length",
            "2",
            "--gsm-max-new-tokens",
            "6",
            "--ret-max-new-tokens",
            "6",
            "--kl-decode-tokens",
            "4",
            "--nvme-dir",
            str(tmp_path),
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text())
    bench.validate_hkv_vs_emberserve_result_schema(payload)

    # Em dash rejection check
    bad_dash = copy.deepcopy(payload)
    bad_dash["environment"]["note"] = "bad \u2014 dash"
    with pytest.raises(ValueError, match="Em dash"):
        bench.validate_hkv_vs_emberserve_result_schema(bad_dash)

    # Invalid negative KL rejection check
    bad_kl = copy.deepcopy(payload)
    bad_kl["context_evaluations"][0]["arms"]["emberserve_l2_fp8_host_dram"][
        "exact_float64_full_vocab_kl_vs_oracle"
    ]["mean_kl_nats"] = -0.1
    with pytest.raises(ValueError, match="Invalid mean_kl_nats"):
        bench.validate_hkv_vs_emberserve_result_schema(bad_kl)


def test_live_gpu_receipt_and_eval_doc_invariants() -> None:
    """Validate the sealed GPU benchmark JSON receipt and evaluation doc invariants."""
    receipt_path = REPO_ROOT / "results" / "evolving_infra_hkv_vs_emberserve_7b.json"
    assert receipt_path.exists(), f"Missing GPU receipt: {receipt_path}"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    bench.validate_hkv_vs_emberserve_result_schema(receipt)
    assert [row["context_tokens"] for row in receipt["context_evaluations"]] == [
        8192,
        16384,
        32768,
        65536,
    ]
    assert receipt["clean_room_audit"]["hkv_license"] == "MIT"
    assert receipt["clean_room_audit"]["hkv_native_cuda_flash_decode_int8_loaded"] is True
    assert receipt["o_direct_filesystem_audit"]["selected_uses_o_direct"] is True

    eval_doc = REPO_ROOT / "docs" / "horizonkv_vs_emberserve_evaluation.md"
    assert eval_doc.exists(), f"Missing evaluation doc: {eval_doc}"
    doc_text = eval_doc.read_text(encoding="utf-8")
    assert "\u2014" not in doc_text, "Em dash found in evaluation markdown"

