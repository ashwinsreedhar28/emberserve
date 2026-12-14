"""CPU tests for scripts/bench_trace_eviction.py offline trajectory replay benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import bench_trace_eviction as trace_bench  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "REPRODUCIBILITY_LOCK.json"


def test_synthetic_trace_stream_dag_beats_flat_lru_on_wakes_and_d2h() -> None:
    block_size = 16
    sys_prefix = tuple(trace_bench.sha_chunk_tokens("shared_sys", 2 * block_size))
    parent_body = tuple(trace_bench.sha_chunk_tokens("parent_body", 8 * block_size))
    stale_mid = tuple(trace_bench.sha_chunk_tokens("stale_mid", 6 * block_size))
    recent_tail = tuple(trace_bench.sha_chunk_tokens("recent_tail", 4 * block_size))
    short_sum = tuple(trace_bench.sha_chunk_tokens("short_sum", 21))  # unaligned!

    events = [
        #Trajectory 1: Turn 0 -> Compaction on Turn 1 (frees 10 dead blocks without L2 spill!)
        trace_bench.TraceTurnEvent(
            traj_id="t1", instance_id="repoA__1", turn_idx=0,
            prompt_tokens=sys_prefix + stale_mid + recent_tail + (99,),
            output_tokens=(10, 11), event_kind="normal",
        ),
        trace_bench.TraceTurnEvent(
            traj_id="t1", instance_id="repoA__1", turn_idx=1,
            prompt_tokens=sys_prefix + short_sum + recent_tail + (100,),
            output_tokens=(12, 13), event_kind="compacted",
        ),
        # Trajectory 2: Parent runs, spawns sub-agent fork, sleeps through background churn, wakes!
        trace_bench.TraceTurnEvent(
            traj_id="t2", instance_id="repoB__2", turn_idx=0,
            prompt_tokens=sys_prefix + parent_body + (101,),
            output_tokens=(14, 15), event_kind="normal",
        ),
        trace_bench.TraceTurnEvent(
            traj_id="t2#sub", instance_id="repoB__2", turn_idx=0,
            prompt_tokens=sys_prefix + tuple(trace_bench.sha_chunk_tokens("sub_q", 4 * block_size)),
            output_tokens=(16, 17), event_kind="subagent_fork",
        ),
    ]
    for k in range(5):
        events.append(
            trace_bench.TraceTurnEvent(
                traj_id=f"bg-{k}", instance_id="__background__", turn_idx=0,
                prompt_tokens=tuple(trace_bench.sha_chunk_tokens(f"bg_{k}", 6 * block_size)),
                output_tokens=(18, 19), event_kind="background_churn",
            )
        )
    events.append(
        trace_bench.TraceTurnEvent(
            traj_id="t2", instance_id="repoB__2", turn_idx=1,
            prompt_tokens=sys_prefix + parent_body + (200, 201, 202),
            output_tokens=(20, 21), event_kind="branch_wake",
        )
    )

    res = trace_bench.evaluate_dataset_stream(
        "unit_stream", events, l1_blocks=16, l2_blocks=18, block_size=block_size
    )
    p_l1 = res["policies"]["l1_only_lru"]
    p_lru = res["policies"]["l1_l2_flat_lru"]
    p_dag = res["policies"]["l1_l2_dag"]

    assert p_dag["hit_rate_pct"] > p_lru["hit_rate_pct"] >= p_l1["hit_rate_pct"]
    assert p_dag["branch_wake_hit_rate_pct"] > p_lru["branch_wake_hit_rate_pct"]
    assert p_dag["compaction_reclaimed_blocks"] > 0
    assert p_dag["d2h_spill_blocks"] <= p_lru["d2h_spill_blocks"]


def test_real_public_trajectories_replay_when_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = trace_bench.load_lock(LOCK)
    neb_root = Path(lock["datasets"]["nebius/SWE-agent-trajectories"]["local_root"])
    cc_root = Path(lock["datasets"]["nvidia/Open-SWE-Traces"]["local_root"])
    if not (neb_root.exists() and cc_root.exists()):
        pytest.skip("local warmtier trajectory data not mounted")

    out_json = tmp_path / "trace_eval.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench_trace_eviction.py",
            "--lock",
            str(LOCK),
            "--dataset",
            "both",
            "--split",
            "evaluation",
            "--max-trajectories",
            "8",
            "--l1-blocks",
            "384",
            "--l2-blocks",
            "512",
            "--json",
            str(out_json),
        ],
    )
    assert trace_bench.main() == 0
    payload = json.loads(out_json.read_text())
    for ds_key in ("nebius/SWE-agent-trajectories", "nvidia/Open-SWE-Traces"):
        ds_res = payload["results"][ds_key]
        assert ds_res["num_events"] > 10
        p_l1 = ds_res["policies"]["l1_only_lru"]
        p_dag = ds_res["policies"]["l1_l2_dag"]
        assert p_dag["hit_rate_pct"] > p_l1["hit_rate_pct"]
