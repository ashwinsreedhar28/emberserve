"""Pre-Launch Checkpoint verification for REPRODUCIBILITY_LOCK.json."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "REPRODUCIBILITY_LOCK.json"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_reproducibility_lock_invariants_and_budget_guard() -> None:
    lock = json.loads(LOCK_PATH.read_text())

    pol = lock["artifact_serialization_policy"]
    assert pol["tensor_format"] == ".safetensors"
    assert pol["forbid_pickle"] is True
    assert ".pkl" in pol["forbidden_extensions"]

    for name, model in lock["models"].items():
        assert model["gated"] is False, f"{name} must be non-gated"
        assert model["anonymous_http_status"] == 200
        assert HEX40_RE.match(model["commit_sha"]), f"invalid commit SHA on {name}"

    for name, ds in lock["datasets"].items():
        assert ds["gated"] is False, f"{name} must be non-gated"
        assert ds["anonymous_http_status"] == 200
        assert HEX40_RE.match(ds["commit_sha"]), f"invalid commit SHA on {name}"
        assert ds["files"], f"{name} must pin at least one file"
        for fmeta in ds["files"]:
            assert HEX64_RE.match(fmeta["sha256"]), f"invalid file sha256 in {name}"

        sep = ds["split_group_separator"]
        cal_ids = ds["calibration_instance_ids"]
        eval_ids = ds["evaluation_instance_ids"]
        assert cal_ids and eval_ids
        assert set(cal_ids).isdisjoint(eval_ids)
        cal_owners = {iid.split(sep)[0] for iid in cal_ids}
        eval_owners = {iid.split(sep)[0] for iid in eval_ids}
        assert cal_owners.isdisjoint(eval_owners), (
            f"non-zero repo/owner overlap in {name}: {cal_owners & eval_owners}"
        )

        # Verify on-disk byte sizes and SHA-256 digests when the local warmtier data is mounted.
        local_root = Path(ds["local_root"])
        if local_root.exists():
            # Verify first pinned shard digest + all pinned file byte sizes on disk.
            for idx, fmeta in enumerate(ds["files"]):
                fpath = local_root / fmeta["path"]
                assert fpath.exists(), f"missing pinned local file {fpath}"
                if "size_bytes" in fmeta:
                    assert fpath.stat().st_size == fmeta["size_bytes"]
                if idx == 0 or fpath.stat().st_size <= 20_000_000:
                    assert _sha256(fpath) == fmeta["sha256"]

    guard = lock["runpod_budget_guard"]
    assert guard["hard_client_balance_reserve_floor_usd"] >= 15.0
    assert guard["min_cuda_version"] == "12.8"
    assert guard["teardown_command"] == "runpodctl pod remove"
    assert guard["forbid_stop_only_teardown"] is True
    assert guard["touch_sibling_pods"] is False
    assert guard["touch_sibling_volumes"] is False


def test_evolving_infra_ed25519_manifest_signature() -> None:
    sig_path = ROOT / "results" / "evolving_infra_manifest.sig.json"
    if not sig_path.exists():
        pytest.skip("manifest not yet sealed")
    ed = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")

    manifest = json.loads(sig_path.read_text())
    payload = manifest["payload"]
    assert payload["zero_pickle_verified"] is True
    assert not list((ROOT / "results").glob("evolving_infra_*.pkl"))

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == manifest["canonical_payload_sha256"]

    pub_raw = base64.b64decode(manifest["public_key_ed25519_b64"])
    sig_raw = base64.b64decode(manifest["signature_ed25519_b64"])
    ed.Ed25519PublicKey.from_public_bytes(pub_raw).verify(sig_raw, canonical)

    for entry in payload["files"]:
        fp = ROOT / entry["path"]
        assert fp.exists(), f"missing signed artifact {fp}"
        assert fp.stat().st_size == entry["bytes"]
        assert _sha256(fp) == entry["sha256"]

