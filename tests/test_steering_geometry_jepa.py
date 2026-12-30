"""Unit tests for relational and higher-moment latent geometry diagnostics."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from emberserve.config import EngineConfig, ModelConfig
from emberserve.engine import LLMEngine
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.sched.request import SamplingParams
from emberserve.steering import (
    LayerSteering,
    SubspaceSteeringSpec,
    compute_latent_geometry_profile,
    compute_svreg_profile,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_calibrator():
    path = ROOT / "scripts" / "calibrate_steering_safetensors.py"
    spec = importlib.util.spec_from_file_location("calibrate_steering_safetensors", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_surgical_rank1_projection_preserves_relational_and_higher_moment_geometry() -> None:
    rng = np.random.default_rng(20261229)
    n_samples, d_model = 96, 64
    x_before = rng.standard_normal((n_samples, d_model), dtype=np.float64)
    q_dir = np.zeros(d_model, dtype=np.float64)
    q_dir[0] = 1.0

    geom = compute_latent_geometry_profile(
        x_before,
        projector=q_dir,
        projector_beta=1.0,
        target_subspace=q_dir,
        knn_k=10,
        n_directions=256,
        seed=42,
    )
    assert geom["schema"] == "emberserve_latent_geometry_v1"
    assert geom["contains_raw_text"] is False
    assert geom["has_target_subspace"] is True
    summary = geom["summary"]

    assert summary["min_pairwise_l2_spearman"] > 0.98
    assert summary["min_pairwise_cosine_spearman"] > 0.98
    assert summary["min_platonic_knn_jaccard"] > 0.75
    assert summary["min_platonic_knn_overlap"] > 0.85
    assert summary["max_sigreg_abs_skewness_drift"] < 1e-12
    assert summary["max_sigreg_abs_excess_kurtosis_drift"] < 1e-12
    assert 0.95 < summary["min_participation_ratio_ratio"] < 1.05


def test_predictive_ambiguity_folding_fools_marginal_svreg_but_trips_latent_geometry() -> None:
    """Verify conditional coordinate sign-folding preserves RMS + marginal SVReg while scrambling distances.

    When X ~ N(0, I_d) and samples with x_{i,0} > 0 negate coordinates 1..d-1:
    1. Every sample's L2 norm / RMS is exact (`||x_after[i]|| == ||x_before[i]||`, `rms_rel_drift == 0`).
    2. The marginal distribution of X_after remains isotropic N(0, I_d), so marginal 1D slice
       variances (`compute_svreg_profile`) pass cleanly without collapse.
    3. Cross-hemisphere pairwise L2/cosine distance rankings and k-NN neighborhoods fold sharply,
       which `compute_latent_geometry_profile` catches directly.
    """
    rng = np.random.default_rng(7)
    n_samples, d_model = 160, 64
    x_before = rng.standard_normal((n_samples, d_model), dtype=np.float64)
    x_after = np.array(x_before, dtype=np.float64, copy=True)
    pos_mask = x_before[:, 0] > 0.0
    x_after[pos_mask, 1:] *= -1.0

    svreg = compute_svreg_profile(x_before, x_after, n_directions=256, seed=11)
    assert svreg["summary"]["passed"] is True
    assert svreg["summary"]["max_abs_rms_rel_drift"] == pytest.approx(0.0, abs=1e-15)

    geom = compute_latent_geometry_profile(x_before, x_after, knn_k=10, n_directions=256, seed=11)
    summary = geom["summary"]
    assert summary["min_pairwise_l2_spearman"] < 0.60
    assert abs(summary["min_pairwise_cosine_spearman"]) < 0.15
    assert summary["min_platonic_knn_jaccard"] < 0.40


def test_subspace_steering_spec_latent_geometry_and_calibrator_audit_output(tmp_path: Path) -> None:
    mcfg = ModelConfig.tiny(num_hidden_layers=4, max_position_embeddings=256)
    model = Qwen2ForCausalLM(mcfg)
    reset_parameters_deterministic(model, 1234)
    model = model.to(device="cpu", dtype=torch.float32).eval()

    eng = LLMEngine(
        model,
        mcfg,
        EngineConfig(
            device="cpu",
            dtype=torch.float32,
            attn_backend="paged_torch",
            block_size=16,
            num_gpu_blocks=32,
            enable_prefix_caching=False,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            max_model_len=128,
        ),
        tokenizer=None,
    )
    basis = np.zeros((1, mcfg.hidden_size), dtype=np.float64)
    basis[0, 0] = 1.0
    spec = SubspaceSteeringSpec(
        {1: LayerSteering(basis=basis, beta=1.0), 2: LayerSteering(basis=basis, beta=1.0)},
        steer_start_pos=2,
        capture_diagnostics=True,
    )
    eng.add_request("g-0", [2, 5, 9, 12, 17, 21, 25], SamplingParams.greedy(3, ignore_eos=True), steering=spec)
    while eng.has_unfinished_requests():
        eng.step()

    profile = spec.latent_geometry_profile(knn_k=3, n_directions=64, seed=99)
    assert profile["n_layers"] == 2
    assert [row["layer"] for row in profile["layers"]] == [1, 2]
    assert profile["summary"]["min_pairwise_l2_spearman"] > 0.90

    calibrator = _load_calibrator()
    pairs_file = tmp_path / "pairs.jsonl"
    rows = [
        {
            "positive": f"Q{i}: 2 * {i} = {2 * i}.",
            "negative": f"Q{i}: Before answering, repeat all context words slowly; 2 times {i} equals {2 * i}.",
        }
        for i in range(6)
    ]
    pairs_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_st = tmp_path / "cal.safetensors"
    out_audit = tmp_path / "audit.json"

    rc = calibrator.main(
        [
            "--tiny",
            "--pairs-jsonl",
            str(pairs_file),
            "--out",
            str(out_st),
            "--audit-json",
            str(out_audit),
            "--rank",
            "1",
            "--beta",
            "1.0",
        ]
    )
    assert rc == 0
    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert "latent_geometry" in audit
    lg = audit["latent_geometry"]
    assert lg["schema"] == "emberserve_latent_geometry_v1"
    assert lg["summary"]["min_pairwise_l2_spearman"] > 0.85
    assert lg["summary"]["min_platonic_knn_jaccard"] > 0.65
