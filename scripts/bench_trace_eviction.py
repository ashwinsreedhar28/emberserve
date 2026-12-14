"""Offline $0 CPU KV-cache trace replay benchmark on public coding-agent trajectories.

Replays stateless `/v1/chat/completions` multi-turn trajectories from the verified non-gated
public datasets pinned in `REPRODUCIBILITY_LOCK.json`:
  * `nebius`: `nebius/SWE-agent-trajectories` (Arrow `trajectory` struct list; verifies turn 0
    `role == 'system'` reads `system_prompt`).
  * `claudecode`: `nvidia/Open-SWE-Traces` silver tables (`runs`, `chunks`, `views` with real
    file-edit staleness `stale_file_call`).

Compares three paired `BlockManager` policies on the exact same arrival stream:
  1. `l1_only_lru`: HBM-only prefix cache (no L2 tier, flat timestamp LRU)
  2. `l1_l2_flat_lru`: Two-tier L1 HBM + L2 Host-DRAM with flat timestamp LRU
  3. `l1_l2_dag`: Two-tier L1 HBM + L2 Host-DRAM with PR 4 winnowed chunk-hash `LineageDAG`
     (immediate `DEAD_COMPACTED` reclamation + `SLEEPING_BRANCH` L2 retention)

    .venv/bin/python scripts/bench_trace_eviction.py --dataset both \
        --json results/trace_eviction_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_pcie_kv_overlap as pcie_model  # noqa: E402
from emberserve.kv.block_manager import BlockManager  # noqa: E402

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
VOCAB_MOD = 151_900


def deterministic_tokenize(text: str, max_tokens: int | None = None) -> list[int]:
    """Deterministic $0 CPU subword/token mapper preserving exact substring token identity."""
    if not text:
        return []
    out: list[int] = []
    for m in TOKEN_RE.finditer(text):
        tok = m.group(0)
        # Split long identifiers/hex strings into 8-char pieces (~BPE subword granularity).
        for off in range(0, len(tok), 8):
            piece = tok[off : off + 8].encode("utf-8")
            h = hashlib.blake2b(piece, digest_size=4).digest()
            tid = 2 + (int.from_bytes(h, "little") % VOCAB_MOD)
            out.append(tid)
            if max_tokens is not None and len(out) >= max_tokens:
                return out
    return out


def sha_chunk_tokens(sha_hex: str, n_tokens: int) -> list[int]:
    """Expand a content SHA + length into a deterministic token sequence (identical SHA -> identical tokens)."""
    if n_tokens <= 0:
        return []
    seed_bytes = sha_hex.encode("utf-8")
    out: list[int] = []
    counter = 0
    while len(out) < n_tokens:
        digest = hashlib.blake2b(
            seed_bytes + struct.pack("<I", counter), digest_size=32
        ).digest()
        for off in range(0, 32, 4):
            val = int.from_bytes(digest[off : off + 4], "little")
            out.append(2 + (val % VOCAB_MOD))
            if len(out) >= n_tokens:
                break
        counter += 1
    return out


@dataclass(frozen=True)
class TraceTurnEvent:
    traj_id: str
    instance_id: str
    turn_idx: int
    prompt_tokens: tuple[int, ...]
    output_tokens: tuple[int, ...]
    event_kind: str  # "normal" | "compacted" | "subagent_fork" | "branch_wake" | "background_churn"


def load_lock(lock_path: Path) -> dict:
    lock = json.loads(lock_path.read_text())
    for name, ds in lock["datasets"].items():
        sep = ds["split_group_separator"]
        cal_o = {i.split(sep)[0] for i in ds["calibration_instance_ids"]}
        eval_o = {i.split(sep)[0] for i in ds["evaluation_instance_ids"]}
        if not cal_o.isdisjoint(eval_o):
            raise ValueError(f"REPRODUCIBILITY_LOCK split leak in {name}: {cal_o & eval_o}")
    return lock


def load_nebius_events(
    lock: dict,
    *,
    split: str = "evaluation",
    max_rollouts: int = 24,
    max_turn_tokens: int = 6144,
    compact_threshold_tokens: int = 2200,
    keep_recent_messages: int = 4,
) -> list[TraceTurnEvent]:
    """Build interleaved stateless `/v1/chat/completions` events from `nebius/SWE-agent-trajectories`."""
    import pyarrow.parquet as pq

    ds = lock["datasets"]["nebius/SWE-agent-trajectories"]
    allowed_ids = set(ds[f"{split}_instance_ids"])
    shard_path = Path(ds["local_root"]) / ds["files"][0]["path"]
    if not shard_path.exists():
        raise FileNotFoundError(f"missing Nebius shard: {shard_path}")

    pf = pq.ParquetFile(shard_path)
    matched_rows: list[dict] = []
    for rg in range(pf.metadata.num_row_groups):
        rows = pf.read_row_group(
            rg, columns=["instance_id", "model_name", "trajectory"]
        ).to_pylist()
        for r in rows:
            if r["instance_id"] in allowed_ids:
                matched_rows.append(r)
                if len(matched_rows) >= max_rollouts:
                    break
        if len(matched_rows) >= max_rollouts:
            break

    if not matched_rows:
        raise RuntimeError(f"no Nebius rows matched {split}_instance_ids in {shard_path}")

    # Convert each rollout into a sequence of stateless chat-completion turns.
    per_rollout_turns: list[list[TraceTurnEvent]] = []
    for r_idx, row in enumerate(matched_rows):
        iid = row["instance_id"]
        traj = row["trajectory"]
        if not traj:
            continue
        # Enforce verified turn-0 schema invariant: role=='system' stores content in `system_prompt`.
        t0 = traj[0]
        sys_text = t0["system_prompt"] if t0["role"] == "system" else (
            t0.get("text") or t0.get("system_prompt") or ""
        )
        assert len(sys_text) > 0, f"empty system_prompt on {iid} turn 0"

        msg_toks: list[tuple[str, list[int]]] = [
            ("system", deterministic_tokenize(sys_text, max_tokens=1024))
        ]
        for t in traj[1:]:
            role = t["role"]
            body = t.get("text") or t.get("system_prompt") or ""
            msg_toks.append((role, deterministic_tokenize(body, max_tokens=768)))

        traj_id = f"nebius-{r_idx}-{iid}"
        rollout_events: list[TraceTurnEvent] = []
        carried: list[list[int]] = []
        compacted_up_to = 0
        turn_counter = 0

        for m_idx, (role, toks) in enumerate(msg_toks):
            if role != "ai":
                carried.append(toks)
                continue
            raw_prompt = [tok for seg in carried for tok in seg]
            ev_kind = "normal"
            # When context exceeds threshold, client compacts early middle observations while
            # retaining [system, initial_issue] + verbatim recent messages.
            if (
                len(raw_prompt) >= compact_threshold_tokens
                and len(carried) > 2 + keep_recent_messages + 2
                and m_idx - compacted_up_to >= 6
            ):
                mid_blob = "|".join(
                    str(seg[0]) if seg else "0"
                    for seg in carried[2 : len(carried) - keep_recent_messages]
                )
                summary_toks = deterministic_tokenize(f"[COMPACTED_SUMMARY:{mid_blob}]", max_tokens=48)
                carried = carried[:2] + [summary_toks] + carried[-keep_recent_messages:]
                raw_prompt = [tok for seg in carried for tok in seg]
                compacted_up_to = m_idx
                ev_kind = "compacted"

            prompt_capped = tuple(raw_prompt[:max_turn_tokens])
            out_capped = tuple((toks or [3])[:256])
            if prompt_capped:
                rollout_events.append(
                    TraceTurnEvent(
                        traj_id=traj_id,
                        instance_id=iid,
                        turn_idx=turn_counter,
                        prompt_tokens=prompt_capped,
                        output_tokens=out_capped,
                        event_kind=ev_kind,
                    )
                )
                turn_counter += 1
            carried.append(list(out_capped))

        if rollout_events:
            per_rollout_turns.append(rollout_events)

    return _interleave_with_subagents_and_tool_waits(per_rollout_turns)


def load_claudecode_events(
    lock: dict,
    *,
    split: str = "evaluation",
    max_runs: int = 24,
    max_turn_tokens: int = 6144,
) -> list[TraceTurnEvent]:
    """Build interleaved stateless events from `nvidia/Open-SWE-Traces` (`silver/claudecode`).

    Uses real `stale_file_call` annotations from `views/00000.parquet` to compact stale file
    views after in-session `Edit` tool calls, preserving verbatim subsequent turns.
    """
    import pyarrow.parquet as pq

    ds = lock["datasets"]["nvidia/Open-SWE-Traces"]
    allowed_ids = set(ds[f"{split}_instance_ids"])
    root = Path(ds["local_root"])
    runs_pf = pq.ParquetFile(root / "runs/00000.parquet")
    chunks_pf = pq.ParquetFile(root / "chunks/00000.parquet")
    views_pf = pq.ParquetFile(root / "views/00000.parquet")

    selected_runs: dict[int, str] = {}
    for r in runs_pf.read(columns=["run", "instance", "n_calls"]).to_pylist():
        if r["instance"] in allowed_ids and r["n_calls"] >= 4:
            selected_runs[int(r["run"])] = r["instance"]
            if len(selected_runs) >= max_runs:
                break
    if not selected_runs:
        raise RuntimeError("no silver/claudecode runs matched split instance_ids")

    # Map `(run, view_call)` -> earliest `stale_file_call` from real file-edit staleness records.
    # (`views.sha` strips line numbers whereas `chunks.sha` hashes raw tool text; `(run, call)`
    # is the exact foreign key linking a Read/Bash view to its tool-result chunk in `chunks`.)
    stale_at_call: dict[tuple[int, int], int] = {}
    for v in views_pf.read(columns=["run", "call", "stale_file_call"]).to_pylist():
        rid = int(v["run"])
        vcall = int(v["call"])
        sfc = v["stale_file_call"]
        if rid in selected_runs and sfc is not None and sfc > vcall:
            key = (rid, vcall)
            stale_at_call[key] = min(int(sfc), stale_at_call.get(key, int(sfc)))

    chunks_by_run: dict[int, list[dict]] = {rid: [] for rid in selected_runs}
    for c in chunks_pf.read(
        columns=["run", "idx", "call", "kind", "chars", "sha"]
    ).to_pylist():
        rid = int(c["run"])
        if rid in chunks_by_run:
            chunks_by_run[rid].append(c)

    per_run_turns: list[list[TraceTurnEvent]] = []
    for rid, iid in selected_runs.items():
        r_chunks = sorted(chunks_by_run[rid], key=lambda x: x["idx"])
        if not r_chunks:
            continue
        max_call = max(int(c["call"]) for c in r_chunks)
        if max_call < 2:
            continue

        # Pre-expand each chunk deterministically (~4 chars per token, capped for replay speed).
        expanded: list[tuple[int, str, str, list[int]]] = []
        for c in r_chunks:
            n_tok = min(512, max(4, int(c["chars"]) // 4))
            expanded.append((int(c["call"]), c["kind"], c["sha"], sha_chunk_tokens(c["sha"], n_tok)))

        traj_id = f"claudecode-{rid}-{iid}"
        run_events: list[TraceTurnEvent] = []
        had_pruned_prev: set[tuple[int, str]] = set()

        for call_idx in range(1, min(max_call + 1, 22)):
            prompt_parts: list[int] = []
            out_parts: list[int] = []
            newly_compacted = False
            for c_call, c_kind, c_sha, c_toks in expanded:
                if c_call < call_idx or (c_call == call_idx and c_kind in ("system", "tools", "user")):
                    sfc = (
                        stale_at_call.get((rid, c_call))
                        if c_kind in ("tool", "observation", "user") else None
                    )
                    if sfc is not None and call_idx >= sfc and c_call > 1:
                        # Replace stale pre-edit file view with a tiny 6-token tombstone summary.
                        prompt_parts.extend(sha_chunk_tokens(f"tombstone:{c_call}:{c_sha}", 6))
                        if (c_call, c_sha) not in had_pruned_prev:
                            newly_compacted = True
                            had_pruned_prev.add((c_call, c_sha))
                    else:
                        prompt_parts.extend(c_toks)
                elif c_call == call_idx and c_kind == "assistant":
                    out_parts.extend(c_toks[:128])

            if not prompt_parts:
                continue
            run_events.append(
                TraceTurnEvent(
                    traj_id=traj_id,
                    instance_id=iid,
                    turn_idx=len(run_events),
                    prompt_tokens=tuple(prompt_parts[:max_turn_tokens]),
                    output_tokens=tuple(out_parts[:128] or [4]),
                    event_kind="compacted" if newly_compacted else "normal",
                )
            )
        if run_events:
            per_run_turns.append(run_events)

    return _interleave_with_subagents_and_tool_waits(per_run_turns)


def _interleave_with_subagents_and_tool_waits(
    trajectories: list[list[TraceTurnEvent]],
    block_size: int = 16,
) -> list[TraceTurnEvent]:
    """Schedule multi-agent trajectories concurrently with tool-wait pauses & sub-agent forks.

    Models an active inference node serving concurrent coding agents:
    * When a parent trajectory reaches turn 2, it spawns a short sub-agent query sharing its
      leading system/repo prefix blocks and pauses for several rounds (tool/test execution)
      while sibling trajectories and single-shot requests cycle through L1 and L2.
    """
    cursors = [0] * len(trajectories)
    sleep_until_round = [0] * len(trajectories)
    woke_after_fork = [False] * len(trajectories)
    stream: list[TraceTurnEvent] = []
    round_idx = 0
    bg_counter = 0

    while any(cursors[i] < len(trajectories[i]) for i in range(len(trajectories))):
        round_idx += 1
        progressed = False
        for i, turns in enumerate(trajectories):
            cur = cursors[i]
            if cur >= len(turns) or round_idx < sleep_until_round[i]:
                continue
            progressed = True
            ev = turns[cur]
            if woke_after_fork[i]:
                ev = TraceTurnEvent(
                    traj_id=ev.traj_id,
                    instance_id=ev.instance_id,
                    turn_idx=ev.turn_idx,
                    prompt_tokens=ev.prompt_tokens,
                    output_tokens=ev.output_tokens,
                    event_kind="branch_wake",
                )
                woke_after_fork[i] = False
            stream.append(ev)
            cursors[i] = cur + 1

            # At turn 2, fork a sub-agent off the shared leading system/task prefix (2..4 blocks)
            # and pause the parent branch across 4 rounds of sibling + single-shot traffic.
            if cur == 2 and cur + 1 < len(turns) and len(ev.prompt_tokens) >= 4 * block_size:
                prefix_len = 2 * block_size
                sub_body = sha_chunk_tokens(f"subagent:{ev.traj_id}:{cur}", 6 * block_size)
                stream.append(
                    TraceTurnEvent(
                        traj_id=f"{ev.traj_id}#sub",
                        instance_id=ev.instance_id,
                        turn_idx=0,
                        prompt_tokens=ev.prompt_tokens[:prefix_len] + tuple(sub_body),
                        output_tokens=tuple(sha_chunk_tokens(f"subout:{ev.traj_id}", 16)),
                        event_kind="subagent_fork",
                    )
                )
                # Single-shot background completion requests arriving during parent's tool wait.
                for _ in range(2):
                    bg_counter += 1
                    bg_toks = sha_chunk_tokens(f"bg_single_shot:{bg_counter}", 10 * block_size)
                    stream.append(
                        TraceTurnEvent(
                            traj_id=f"bg-{bg_counter}",
                            instance_id="__background__",
                            turn_idx=0,
                            prompt_tokens=tuple(bg_toks),
                            output_tokens=(5, 6, 7, 8),
                            event_kind="background_churn",
                        )
                    )
                sleep_until_round[i] = round_idx + 4
                woke_after_fork[i] = True
        if not progressed:
            # Advance clock to earliest sleeping trajectory.
            pending_rounds = [
                sleep_until_round[i]
                for i in range(len(trajectories))
                if cursors[i] < len(trajectories[i])
            ]
            if pending_rounds:
                round_idx = max(round_idx, min(pending_rounds) - 1)
    return stream


def _paired_bootstrap_ci(
    diffs: list[float], n_boot: int = 1000, seed: int = 12345
) -> tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(n_boot):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return lo, hi


def replay_policy(
    events: list[TraceTurnEvent],
    *,
    policy_name: str,
    l1_blocks: int,
    l2_blocks: int,
    block_size: int,
    enable_dag: bool,
) -> dict:
    bm = BlockManager(
        num_blocks=l1_blocks,
        block_size=block_size,
        enable_prefix_caching=True,
        num_host_blocks=l2_blocks,
        enable_dag_eviction=enable_dag,
    )
    _, cfg_7b = pcie_model.resolve_model_config("qwen2.5-7b")
    gpu = pcie_model.GPU_PROFILES["h100_nvl"]
    link = pcie_model.INTERCONNECT_PROFILES["pcie_gen5_x16"]

    total_eligible_tokens = 0
    total_cached_tokens = 0
    total_l1_hit_tokens = 0
    total_l2_hit_tokens = 0
    total_prefill_computed_tokens = 0
    wake_eligible_tokens = 0
    wake_cached_tokens = 0
    d2h_blocks = 0
    h2d_blocks = 0
    est_stall_serial_fp16_ms = 0.0
    est_stall_pipe_fp16_ms = 0.0
    est_stall_pipe_fp8_ms = 0.0

    per_traj_eligible: dict[str, int] = {}
    per_traj_cached: dict[str, int] = {}

    for seq_id, ev in enumerate(events):
        prompt = list(ev.prompt_tokens)
        eligible = ((len(prompt) - 1) // block_size) * block_size if len(prompt) > 1 else 0

        _, cached = bm.allocate_with_prefix(seq_id, prompt)
        d2h_now = bm.consume_pending_d2h()
        h2d_now = bm.consume_pending_h2d()
        d2h_blocks += len(d2h_now)
        h2d_blocks += len(h2d_now)

        l2_toks = len(h2d_now) * block_size
        l1_toks = max(0, cached - l2_toks)
        computed_now = len(prompt) - cached

        if l2_toks > 0:
            btok = max(1, computed_now)
            ctx_len = len(prompt)
            pt_fp16 = pcie_model.evaluate_point(
                cfg_7b, gpu, link,
                batch_tokens=btok, context_len=ctx_len, restore_tokens=l2_toks, kv_dtype="fp16",
            )
            pt_fp8 = pcie_model.evaluate_point(
                cfg_7b, gpu, link,
                batch_tokens=btok, context_len=ctx_len, restore_tokens=l2_toks, kv_dtype="fp8",
            )
            est_stall_serial_fp16_ms += pt_fp16["h2d_total_ms"]
            est_stall_pipe_fp16_ms += pt_fp16["exposed_stall_ms"]
            est_stall_pipe_fp8_ms += pt_fp8["exposed_stall_ms"]

        # Append output slots (if room in L1) and register full computed blocks before freeing turn.
        max_append = max(0, (l1_blocks - len(bm.get_block_table(seq_id))) * block_size)
        kept_out = list(ev.output_tokens[:max_append])
        if kept_out and bm.can_append_slots(seq_id, len(kept_out)):
            bm.append_slots(seq_id, len(kept_out))
            d2h_blocks += len(bm.consume_pending_d2h())
            bm.register_full_blocks(seq_id, prompt + kept_out)
        else:
            bm.register_full_blocks(seq_id, prompt)
        bm.free(seq_id)

        if ev.instance_id != "__background__":
            total_eligible_tokens += eligible
            total_cached_tokens += cached
            total_l1_hit_tokens += l1_toks
            total_l2_hit_tokens += l2_toks
            total_prefill_computed_tokens += computed_now
            per_traj_eligible[ev.traj_id] = per_traj_eligible.get(ev.traj_id, 0) + eligible
            per_traj_cached[ev.traj_id] = per_traj_cached.get(ev.traj_id, 0) + cached
            if ev.event_kind == "branch_wake":
                wake_eligible_tokens += eligible
                wake_cached_tokens += cached

    pc_stats = bm.stats().prefix_cache
    assert pc_stats is not None
    per_traj_hit_rate = {
        tid: (per_traj_cached[tid] / elig if elig > 0 else 0.0)
        for tid, elig in per_traj_eligible.items()
        if not tid.endswith("#sub")
    }
    b_fp16_7b = pcie_model.kv_bytes_per_token_per_layer(cfg_7b, "fp16") * cfg_7b.num_hidden_layers
    return {
        "policy": policy_name,
        "l1_blocks": l1_blocks,
        "l2_blocks": l2_blocks,
        "block_size": block_size,
        "enable_dag": enable_dag,
        "eligible_tokens": total_eligible_tokens,
        "cached_tokens": total_cached_tokens,
        "l1_hit_tokens": total_l1_hit_tokens,
        "l2_hit_tokens": total_l2_hit_tokens,
        "recomputed_prefill_tokens": total_prefill_computed_tokens,
        "hit_rate_pct": (
            100.0 * total_cached_tokens / total_eligible_tokens
            if total_eligible_tokens > 0 else 0.0
        ),
        "branch_wake_hit_rate_pct": (
            100.0 * wake_cached_tokens / wake_eligible_tokens
            if wake_eligible_tokens > 0 else 0.0
        ),
        "d2h_spill_blocks": d2h_blocks,
        "h2d_restore_blocks": h2d_blocks,
        "d2h_spill_mb_7b_fp16": (d2h_blocks * block_size * b_fp16_7b) / 1e6,
        "h2d_restore_mb_7b_fp16": (h2d_blocks * block_size * b_fp16_7b) / 1e6,
        "compaction_reclaimed_blocks": pc_stats.compaction_reclaimed,
        "est_pcie_gen5_serial_fp16_stall_ms": est_stall_serial_fp16_ms,
        "est_pcie_gen5_pipelined_fp16_stall_ms": est_stall_pipe_fp16_ms,
        "est_pcie_gen5_pipelined_fp8_stall_ms": est_stall_pipe_fp8_ms,
        "per_traj_hit_rate": per_traj_hit_rate,
    }


def evaluate_dataset_stream(
    dataset_name: str,
    events: list[TraceTurnEvent],
    *,
    l1_blocks: int,
    l2_blocks: int,
    block_size: int,
) -> dict:
    max_needed = max(
        (len(ev.prompt_tokens) + block_size - 1) // block_size for ev in events
    )
    eff_l1 = max(l1_blocks, max_needed + 4)

    r_l1 = replay_policy(
        events, policy_name="l1_only_lru", l1_blocks=eff_l1, l2_blocks=0,
        block_size=block_size, enable_dag=False,
    )
    r_l2_lru = replay_policy(
        events, policy_name="l1_l2_flat_lru", l1_blocks=eff_l1, l2_blocks=l2_blocks,
        block_size=block_size, enable_dag=False,
    )
    r_l2_dag = replay_policy(
        events, policy_name="l1_l2_dag", l1_blocks=eff_l1, l2_blocks=l2_blocks,
        block_size=block_size, enable_dag=True,
    )

    # Paired per-trajectory comparison: DAG vs Flat L1+L2 LRU.
    shared_trajs = sorted(r_l2_dag["per_traj_hit_rate"].keys())
    paired_diffs_pct = [
        100.0 * (r_l2_dag["per_traj_hit_rate"][t] - r_l2_lru["per_traj_hit_rate"][t])
        for t in shared_trajs
    ]
    ci_lo, ci_hi = _paired_bootstrap_ci(paired_diffs_pct)
    sorted_diffs = sorted(paired_diffs_pct)
    q25 = sorted_diffs[len(sorted_diffs) // 4] if sorted_diffs else 0.0
    q75 = sorted_diffs[(3 * len(sorted_diffs)) // 4] if sorted_diffs else 0.0
    regressions = sum(1 for d in paired_diffs_pct if d < -1e-9)
    gains = sum(1 for d in paired_diffs_pct if d > 1e-9)

    for r in (r_l1, r_l2_lru, r_l2_dag):
        r.pop("per_traj_hit_rate", None)

    return {
        "dataset": dataset_name,
        "num_events": len(events),
        "num_primary_trajectories": len(shared_trajs),
        "compaction_events": sum(1 for e in events if e.event_kind == "compacted"),
        "branch_wake_events": sum(1 for e in events if e.event_kind == "branch_wake"),
        "policies": {
            "l1_only_lru": r_l1,
            "l1_l2_flat_lru": r_l2_lru,
            "l1_l2_dag": r_l2_dag,
        },
        "paired_dag_vs_flat_l2_hit_rate_delta_pct": {
            "n_trajectories": len(shared_trajs),
            "mean_delta_pct": statistics.mean(paired_diffs_pct) if paired_diffs_pct else 0.0,
            "median_delta_pct": statistics.median(paired_diffs_pct) if paired_diffs_pct else 0.0,
            "iqr_pct": [q25, q75],
            "bootstrap_95ci_pct": [ci_lo, ci_hi],
            "trajectories_improved": gains,
            "trajectories_regressed": regressions,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lock", default="REPRODUCIBILITY_LOCK.json")
    ap.add_argument("--dataset", choices=["nebius", "claudecode", "both"], default="both")
    ap.add_argument("--split", choices=["evaluation", "calibration"], default="evaluation")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--l1-blocks", type=int, default=420,
                    help="L1 HBM block capacity (~6.7K tokens at block_size=16)")
    ap.add_argument("--l2-blocks", type=int, default=768,
                    help="L2 Host-DRAM block capacity (~12.3K tokens at block_size=16)")
    ap.add_argument("--max-trajectories", type=int, default=20)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    lock = load_lock(Path(args.lock))
    results: dict[str, dict] = {}

    if args.dataset in ("nebius", "both"):
        neb_events = load_nebius_events(
            lock, split=args.split, max_rollouts=args.max_trajectories
        )
        results["nebius/SWE-agent-trajectories"] = evaluate_dataset_stream(
            "nebius/SWE-agent-trajectories",
            neb_events,
            l1_blocks=args.l1_blocks,
            l2_blocks=args.l2_blocks,
            block_size=args.block_size,
        )

    if args.dataset in ("claudecode", "both"):
        cc_events = load_claudecode_events(
            lock, split=args.split, max_runs=args.max_trajectories
        )
        results["nvidia/Open-SWE-Traces"] = evaluate_dataset_stream(
            "nvidia/Open-SWE-Traces",
            cc_events,
            l1_blocks=args.l1_blocks,
            l2_blocks=args.l2_blocks,
            block_size=args.block_size,
        )

    for ds_name, res in results.items():
        print(
            f"\nDataset: {ds_name} (events={res['num_events']}, "
            f"trajs={res['num_primary_trajectories']}, "
            f"compactions={res['compaction_events']}, wakes={res['branch_wake_events']})"
        )
        print(
            f"{'policy':>16} {'hit_pct':>9} {'wake_hit%':>10} {'l1_tok':>9} {'l2_tok':>9} "
            f"{'d2h_MB':>9} {'reclaim':>8} {'ser_stall_ms':>13} {'pipe_fp8_ms':>12}"
        )
        for pkey in ("l1_only_lru", "l1_l2_flat_lru", "l1_l2_dag"):
            p = res["policies"][pkey]
            print(
                f"{pkey:>16} {p['hit_rate_pct']:>8.2f}% {p['branch_wake_hit_rate_pct']:>9.2f}% "
                f"{p['l1_hit_tokens']:>9} {p['l2_hit_tokens']:>9} "
                f"{p['d2h_spill_mb_7b_fp16']:>9.1f} {p['compaction_reclaimed_blocks']:>8} "
                f"{p['est_pcie_gen5_serial_fp16_stall_ms']:>13.1f} "
                f"{p['est_pcie_gen5_pipelined_fp8_stall_ms']:>12.1f}"
            )
        st = res["paired_dag_vs_flat_l2_hit_rate_delta_pct"]
        print(
            f"Paired DAG vs Flat L1+L2 hit-rate delta: mean={st['mean_delta_pct']:+.2f}% "
            f"median={st['median_delta_pct']:+.2f}% "
            f"95% CI=[{st['bootstrap_95ci_pct'][0]:+.2f}%, {st['bootstrap_95ci_pct'][1]:+.2f}%] "
            f"(improved={st['trajectories_improved']}, regressed={st['trajectories_regressed']})"
        )

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "kind": "bench_trace_eviction",
                    "split": args.split,
                    "block_size": args.block_size,
                    "results": results,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
