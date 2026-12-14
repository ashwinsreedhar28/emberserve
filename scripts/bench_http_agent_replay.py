"""Live concurrent multi-session HTTP agent trace replay benchmark.

Drives `N` (default 16) concurrent multi-turn coding-agent sessions over live OpenAI-compatible
HTTP SSE (`/v1/completions` with `stream=True` + `/metrics`) against `emberserve`, comparing:
  1. `l1_only_lru`: HBM-only prefix cache (`num_host_blocks=0`, flat timestamp LRU).
  2. `l1_l2_fp8_flat_lru`: Two-tier L1 HBM + L2 pinned Host-DRAM (`host_kv_dtype="fp8"`,
     MoE-aware `layer_pipelined_prefetch="auto"`), flat timestamp LRU.
  3. `l1_l2_fp8_stateless_dag`: Two-tier L1 HBM + L2 pinned Host-DRAM FP8 + stateless winnowed
     `LineageDAG` (`enable_dag_eviction=True`: immediate `DEAD_COMPACTED` L1 reclamation without
     D2H L2 spill pollution + `SLEEPING_BRANCH` L2 retention across tool-wait pauses).

All GPU runs replay verbatim public multi-turn trajectories from `nebius/SWE-agent-trajectories`
(`evaluation_instance_ids` pinned in `REPRODUCIBILITY_LOCK.json`, `0.0%` calibration repo overlap).
Synthetic token fixtures are restricted strictly to `$0` CPU `--tiny` unit/smoke tests.

    # 1. Export portable evaluation trajectories JSON from local pinned Nebius parquet shards:
    .venv/bin/python scripts/bench_http_agent_replay.py \
        --export-sessions-json scratch/nebius_eval_16_sessions.json

    # 2. $0 CPU smoke check (ASGI or loopback TCP):
    .venv/bin/python scripts/bench_http_agent_replay.py --tiny --num-sessions 8 --transport asgi

    # 3. 1x H100 live loopback TCP HTTP replay on Qwen2.5-7B-Instruct:
    .venv/bin/python scripts/bench_http_agent_replay.py \
        --model models/Qwen2.5-7B-Instruct --device cuda --dtype float16 \
        --attn-backend paged_flash --enable-cuda-graphs --block-size 256 \
        --l1-blocks 208 --l2-blocks 176 --max-num-seqs 8 \
        --sessions-json nebius_eval_16_sessions.json --transport tcp \
        --json results/evolving_infra_h100_http_agent_replay_7b.json
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import random
import socket
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import torch
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.server.app import create_app  # noqa: E402
from emberserve.server.async_engine import AsyncLLMEngine  # noqa: E402
from emberserve.tokenizer import Tokenizer, has_tokenizer  # noqa: E402

DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "REPRODUCIBILITY_LOCK.json"


@dataclass(frozen=True)
class TurnSpec:
    turn_idx: int
    event_kind: str  # "normal" | "subagent_fork" | "branch_wake" | "compacted" | "post_compact"
    prompt_ids: list[int]
    max_tokens: int
    pre_sleep_s: float = 0.0
    post_sleep_s: float = 0.0
    fork_subagent_prompt_ids: list[int] | None = None
    fork_subagent_max_tokens: int = 0


@dataclass
class SessionPlan:
    session_idx: int
    session_id: str
    instance_id: str
    wave: int  # 0 = Wave A (forks & sleeps early), 1 = Wave B (compacts during Wave A sleep)
    turns: list[TurnSpec]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summary_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "iqr": 0.0}
    s = sorted(float(v) for v in vals)
    return {
        "count": len(s),
        "mean": round(float(statistics.fmean(s)), 3),
        "p50": round(_percentile(s, 50.0), 3),
        "p95": round(_percentile(s, 95.0), 3),
        "p99": round(_percentile(s, 99.0), 3),
        "iqr": round(_percentile(s, 75.0) - _percentile(s, 25.0), 3),
    }


def _paired_bootstrap_ci(
    diffs: list[float], n_boot: int = 2000, seed: int = 20261214
) -> dict[str, float]:
    if not diffs:
        return {
            "n_pairs": 0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "iqr_diff": 0.0,
            "ci95_mean_lo": 0.0,
            "ci95_mean_hi": 0.0,
        }
    s = sorted(float(d) for d in diffs)
    rng = random.Random(seed)
    n = len(s)
    boot_means = sorted(
        sum(s[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return {
        "n_pairs": n,
        "mean_diff": round(float(statistics.fmean(s)), 3),
        "median_diff": round(_percentile(s, 50.0), 3),
        "iqr_diff": round(_percentile(s, 75.0) - _percentile(s, 25.0), 3),
        "ci95_mean_lo": round(float(boot_means[int(0.025 * (n_boot - 1))]), 3),
        "ci95_mean_hi": round(float(boot_means[int(0.975 * (n_boot - 1))]), 3),
    }


def export_nebius_eval_sessions(
    lock_path: Path, out_path: Path, max_sessions: int = 16, min_ai_turns: int = 6
) -> dict[str, Any]:
    """Extract verbatim multi-turn evaluation sessions from pinned `nebius/SWE-agent-trajectories`."""
    import pyarrow.parquet as pq

    lock = json.loads(lock_path.read_text())
    ds = lock["datasets"]["nebius/SWE-agent-trajectories"]
    sep = ds["split_group_separator"]
    cal_owners = {i.split(sep)[0] for i in ds["calibration_instance_ids"]}
    eval_ids = list(ds["evaluation_instance_ids"])
    eval_owners = {i.split(sep)[0] for i in eval_ids}
    if not cal_owners.isdisjoint(eval_owners):
        raise ValueError(f"calibration/evaluation repo leak: {cal_owners & eval_owners}")

    wanted = set(eval_ids)
    root = Path(ds["local_root"])
    by_id: dict[str, dict[str, Any]] = {}
    for fmeta in ds["files"]:
        shard = root / fmeta["path"]
        if not shard.exists():
            raise FileNotFoundError(f"missing pinned Nebius shard: {shard}")
        pf = pq.ParquetFile(shard)
        for rg in range(pf.metadata.num_row_groups):
            rows = pf.read_row_group(
                rg, columns=["instance_id", "model_name", "trajectory"]
            ).to_pylist()
            for r in rows:
                iid = r["instance_id"]
                if iid not in wanted or iid in by_id:
                    continue
                traj = r["trajectory"] or []
                ai_turns = sum(1 for t in traj if t["role"] == "ai")
                if ai_turns < min_ai_turns:
                    continue
                t0 = traj[0]
                sys_text = (
                    t0["system_prompt"]
                    if t0["role"] == "system"
                    else (t0.get("text") or t0.get("system_prompt") or "")
                )
                if not sys_text:
                    raise ValueError(f"empty turn-0 system_prompt on {iid}")
                msgs = [{"role": "system", "text": sys_text}]
                for t in traj[1:]:
                    body = t.get("text") or t.get("system_prompt") or ""
                    if body:
                        msgs.append({"role": str(t["role"]), "text": str(body)})
                by_id[iid] = {
                    "instance_id": iid,
                    "model_name": str(r.get("model_name", "")),
                    "messages": msgs,
                }
        if len(by_id) >= max_sessions:
            break

    ordered = [by_id[iid] for iid in eval_ids if iid in by_id][:max_sessions]
    if len(ordered) < max_sessions:
        raise RuntimeError(f"expected {max_sessions} Nebius eval sessions, found {len(ordered)}")

    payload = {
        "schema": "nebius_eval_http_sessions_v1",
        "hf_repo": ds["hf_repo"],
        "commit_sha": ds["commit_sha"],
        "split": "evaluation",
        "num_sessions": len(ordered),
        "sessions": ordered,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _det_tokens(vocab_size: int, count: int, tag: str) -> list[int]:
    """Deterministic tokens used strictly inside `$0` CPU `--tiny` unit/smoke runs."""
    out: list[int] = []
    ctr = 0
    seed = tag.encode("utf-8")
    span = max(8, vocab_size - 4)
    while len(out) < count:
        dig = hashlib.blake2b(seed + ctr.to_bytes(4, "little"), digest_size=32).digest()
        for off in range(0, 32, 4):
            val = int.from_bytes(dig[off : off + 4], "little")
            out.append(2 + (val % span))
            if len(out) >= count:
                break
        ctr += 1
    return out


def _build_session_turns_from_segments(
    *,
    session_idx: int,
    instance_id: str,
    seg_tokens: list[list[int]],
    block_size: int,
    gen_tokens: int,
    wave: int,
    fork_sleep_s: float,
    wave_b_delay_s: float,
    inter_turn_sleep_s: float,
) -> SessionPlan:
    """Construct a 6-turn agent session with sub-agent fork, tool sleep, and mid-run compaction.

    Block-aligned prefix geometry (all tokens taken verbatim from `seg_tokens`):
      * `fork_prefix`  = `2 * block_size` tokens (`blocks 0..1`): shared with sub-agent fork.
      * `keep_prefix`  = `4 * block_size` tokens (`blocks 0..3`, > `fork_prefix` so `fork_hash`
        at block 1 and compaction divergence at block 3 never collide).
      * `mid_history`  = `8 * block_size` tokens (`blocks 4..11`): accumulated across turns 1-2
        and superseded when context compaction fires.
      * `recent_tail`  = `3 * block_size` tokens (`blocks 12..14`): verbatim recent observations
        retained across compaction so winnowed rolling anchors detect tail continuity in O(N).
      * `wake_obs`     = `2 * block_size + block_size // 4` tokens: post-tool-wait observation.
      * `post_obs`     = `2 * block_size + block_size // 4` tokens: final turn observation.
      * `subagent_obs` = `3 * block_size + block_size // 4` tokens: distinct later trajectory
        slice inspected by the forked sub-agent.
    """
    flat = [int(t) for seg in seg_tokens for t in seg]
    need = 25 * block_size
    if len(flat) < need:
        # Repeat real trajectory tokens only if an individual rollout is shorter than 25 blocks.
        reps = (need + len(flat) - 1) // max(1, len(flat))
        flat = (flat * reps)[:need]

    c0 = 0
    fork_len = 2 * block_size
    keep_len = 4 * block_size
    t1_add = 4 * block_size
    t2_add = 4 * block_size
    tail_len = 3 * block_size
    wake_add = 2 * block_size + max(4, block_size // 4)
    post_add = 2 * block_size + max(4, block_size // 4)
    sub_add = 3 * block_size + max(4, block_size // 4)

    keep_prefix = flat[c0 : c0 + keep_len]
    fork_prefix = keep_prefix[:fork_len]
    cur = keep_len
    mid_1 = flat[cur : cur + t1_add]
    cur += t1_add
    mid_2 = flat[cur : cur + t2_add]
    cur += t2_add
    recent_tail = flat[cur : cur + tail_len]
    cur += tail_len
    wake_obs = flat[cur : cur + wake_add]
    cur += wake_add
    post_obs = flat[cur : cur + post_add]
    cur += post_add
    sub_obs = flat[cur : cur + sub_add]
    # Brief verbatim summary slice (half a block) representing compacted middle turns.
    compact_bridge_len = max(8, block_size // 2)
    compact_summary = flat[keep_len : keep_len + compact_bridge_len]

    p_turn0 = keep_prefix + mid_1[: max(4, block_size // 2)]
    p_turn1 = keep_prefix + mid_1 + mid_2[: max(4, block_size // 2)]
    p_turn2 = keep_prefix + mid_1 + mid_2 + recent_tail
    p_subagent = fork_prefix + sub_obs
    p_wake = p_turn2 + wake_obs
    # Compaction drops `mid_1 + mid_2` (8 full blocks!) while keeping `keep_prefix` (4 blocks)
    # and verbatim `recent_tail + wake_obs` (5+ blocks -> guaranteed winnowed anchor match!).
    p_compacted = keep_prefix + compact_summary + recent_tail + wake_obs
    p_final = p_compacted + post_obs

    sub_toks = max(4, gen_tokens // 2)
    sid = f"sess-{session_idx:02d}-{instance_id}"

    if wave == 0:
        # Wave A: forks sub-agent at Turn 2 and sleeps while Wave B compacts and churns L1/L2,
        # then wakes on Turn 3 (`branch_wake`), compacts on Turn 4, and finishes on Turn 5.
        turns = [
            TurnSpec(0, "normal", p_turn0, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(1, "normal", p_turn1, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(
                2,
                "normal",
                p_turn2,
                gen_tokens,
                post_sleep_s=fork_sleep_s,
                fork_subagent_prompt_ids=p_subagent,
                fork_subagent_max_tokens=sub_toks,
            ),
            TurnSpec(3, "branch_wake", p_wake, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(4, "compacted", p_compacted, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(5, "post_compact", p_final, gen_tokens),
        ]
    else:
        # Wave B: starts slightly staggered, runs Turns 0..2 + pre-fork Turn 3 + Turn 4 compaction
        # DURING Wave A's tool-wait sleep (creating dead pre-compaction blocks under L1 pressure),
        # then forks its own sub-agent & sleeps while Wave A wakes, and finally wakes on Turn 5!
        turns = [
            TurnSpec(
                0,
                "normal",
                p_turn0,
                gen_tokens,
                pre_sleep_s=wave_b_delay_s,
                post_sleep_s=inter_turn_sleep_s,
            ),
            TurnSpec(1, "normal", p_turn1, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(2, "normal", p_turn2, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(3, "compacted", p_compacted, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            TurnSpec(
                4,
                "post_compact",
                p_final,
                gen_tokens,
                post_sleep_s=fork_sleep_s,
                fork_subagent_prompt_ids=p_subagent,
                fork_subagent_max_tokens=sub_toks,
            ),
            TurnSpec(
                5,
                "branch_wake",
                p_final + wake_obs[: block_size + max(4, block_size // 4)],
                gen_tokens,
            ),
        ]

    return SessionPlan(
        session_idx=session_idx,
        session_id=sid,
        instance_id=instance_id,
        wave=wave,
        turns=turns,
    )


def build_workload_plans(
    *,
    tiny: bool,
    sessions_json: Path | None,
    tokenizer: Tokenizer | None,
    vocab_size: int,
    num_sessions: int,
    block_size: int,
    gen_tokens: int,
    fork_sleep_s: float,
    wave_b_delay_s: float,
    inter_turn_sleep_s: float,
) -> tuple[list[SessionPlan], dict[str, Any]]:
    if not tiny:
        if sessions_json is None or not sessions_json.exists():
            raise ValueError("GPU / non-tiny mode requires --sessions-json from Nebius evaluation split")
        if tokenizer is None:
            raise ValueError("Real model replay requires a loaded model tokenizer")
        raw = json.loads(sessions_json.read_text())
        raw_sessions = raw["sessions"][:num_sessions]
        if len(raw_sessions) < num_sessions:
            raise ValueError(
                f"sessions_json has {len(raw_sessions)} sessions, need {num_sessions}"
            )
        plans: list[SessionPlan] = []
        for idx, s in enumerate(raw_sessions):
            seg_toks = [
                tokenizer.encode(m["text"], add_special_tokens=False)
                for m in s["messages"]
                if m.get("text")
            ]
            plans.append(
                _build_session_turns_from_segments(
                    session_idx=idx,
                    instance_id=s["instance_id"],
                    seg_tokens=seg_toks,
                    block_size=block_size,
                    gen_tokens=gen_tokens,
                    wave=0 if idx < (num_sessions // 2) else 1,
                    fork_sleep_s=fork_sleep_s,
                    wave_b_delay_s=wave_b_delay_s,
                    inter_turn_sleep_s=inter_turn_sleep_s,
                )
            )
        meta = {
            "source": f"{raw['hf_repo']}@{raw['commit_sha'][:12]} ({raw['split']})",
            "synthetic_tokens_used": False,
            "instance_ids": [p.instance_id for p in plans],
        }
        return plans, meta

    plans = []
    for idx in range(num_sessions):
        iid = f"tiny_unit_{idx:02d}"
        segs = [_det_tokens(vocab_size, 6 * block_size, f"{iid}:seg:{k}") for k in range(6)]
        plans.append(
            _build_session_turns_from_segments(
                session_idx=idx,
                instance_id=iid,
                seg_tokens=segs,
                block_size=block_size,
                gen_tokens=gen_tokens,
                wave=0 if idx < (num_sessions // 2) else 1,
                fork_sleep_s=fork_sleep_s,
                wave_b_delay_s=wave_b_delay_s,
                inter_turn_sleep_s=inter_turn_sleep_s,
            )
        )
    return plans, {
        "source": "tiny_cpu_unit_fixture",
        "synthetic_tokens_used": True,
        "instance_ids": [p.instance_id for p in plans],
    }


@contextlib.asynccontextmanager
async def _open_http_target(app, transport_mode: str):
    if transport_mode == "asgi":
        transport = httpx.ASGITransport(app=app)
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://emberserve.local", limits=limits, timeout=180.0
        ) as client:
            yield client
        return

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="error", lifespan="off", access_log=False
        )
    )
    thread = threading.Thread(target=srv.run, name="emberserve-bench-uvicorn", daemon=True)
    thread.start()
    deadline = time.perf_counter() + 15.0
    while not srv.started:
        if time.perf_counter() > deadline:
            raise TimeoutError("uvicorn benchmark server failed to start")
        await asyncio.sleep(0.01)
    try:
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=180.0
        ) as client:
            yield client
    finally:
        srv.should_exit = True
        thread.join(timeout=10.0)


async def _issue_streaming_completion(
    client: httpx.AsyncClient,
    *,
    model_name: str,
    req_key: str,
    event_kind: str,
    prompt_ids: list[int],
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_chunk_t: float | None = None
    chunk_count = 0
    completion_tokens = 0
    async with client.stream("POST", "/v1/completions", json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(f"HTTP {resp.status_code} on {req_key}: {body.decode(errors='replace')}")
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now_t = time.perf_counter()
            if first_chunk_t is None:
                first_chunk_t = now_t
            chunk_count += 1
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if usage is not None:
                completion_tokens = int(usage.get("completion_tokens", chunk_count))

    end_t = time.perf_counter()
    ttft_ms = ((first_chunk_t or end_t) - t0) * 1e3
    e2e_ms = (end_t - t0) * 1e3
    n_out = completion_tokens or chunk_count
    tpot_ms = ((end_t - (first_chunk_t or end_t)) * 1e3 / (n_out - 1)) if n_out > 1 else 0.0
    return {
        "req_key": req_key,
        "event_kind": event_kind,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": n_out,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_ms,
    }


async def _run_policy_http(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    tokenizer: Tokenizer | None,
    plans: list[SessionPlan],
    *,
    policy_name: str,
    device: str,
    dtype: torch.dtype,
    attn_backend: str,
    enable_cuda_graphs: bool,
    block_size: int,
    l1_blocks: int,
    l2_blocks: int,
    host_kv_dtype: str,
    enable_dag: bool,
    max_num_seqs: int,
    max_model_len: int,
    transport_mode: str,
) -> dict[str, Any]:
    cuda = device.startswith("cuda")
    ecfg = EngineConfig(
        device=device,
        dtype=dtype,
        attn_backend=attn_backend,
        block_size=block_size,
        num_gpu_blocks=l1_blocks + (1 if (enable_cuda_graphs and cuda) else 0),
        enable_prefix_caching=True,
        num_host_blocks=l2_blocks,
        host_kv_dtype=host_kv_dtype,
        layer_pipelined_prefetch="auto",
        enable_dag_eviction=enable_dag,
        enable_cuda_graphs=enable_cuda_graphs and cuda,
        enable_chunked_prefill=cuda,
        async_scheduling=False,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=2048 if cuda else max_model_len,
        max_model_len=max_model_len,
    )
    eng = LLMEngine(model, mcfg, ecfg, tokenizer=tokenizer)
    if tokenizer is None:
        from tests.stub_tokenizer import install

        install(eng)
    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, "bench-model", manage_lifespan=False)
    aeng.start()

    records: list[dict[str, Any]] = []
    rec_lock = asyncio.Lock()

    try:
        async with _open_http_target(app, transport_mode) as client:
            # Warmup 1 short health + 1 tiny 8-token request, then reset engine state cleanly
            # before starting timed multi-session replay? No: resetting while AsyncLLMEngine is
            # running would touch worker state; instead `/health` warms the HTTP pool cleanly!
            h = await client.get("/health")
            assert h.status_code == 200

            async def run_one_session(plan: SessionPlan) -> None:
                sub_tasks: list[asyncio.Task] = []
                for t in plan.turns:
                    if t.pre_sleep_s > 0:
                        await asyncio.sleep(t.pre_sleep_s)
                    res = await _issue_streaming_completion(
                        client,
                        model_name="bench-model",
                        req_key=f"{plan.session_id}:turn:{t.turn_idx}",
                        event_kind=t.event_kind,
                        prompt_ids=t.prompt_ids,
                        max_tokens=t.max_tokens,
                    )
                    async with rec_lock:
                        records.append(res)

                    if t.fork_subagent_prompt_ids is not None:
                        sub_prompt = t.fork_subagent_prompt_ids
                        sub_max = t.fork_subagent_max_tokens
                        sub_key = f"{plan.session_id}:sub:{t.turn_idx}"

                        async def _run_sub(
                            sp_ids: list[int] = sub_prompt,
                            sm: int = sub_max,
                            sk: str = sub_key,
                        ) -> None:
                            s_res = await _issue_streaming_completion(
                                client,
                                model_name="bench-model",
                                req_key=sk,
                                event_kind="subagent_fork",
                                prompt_ids=sp_ids,
                                max_tokens=sm,
                            )
                            async with rec_lock:
                                records.append(s_res)

                        sub_tasks.append(asyncio.create_task(_run_sub()))

                    if t.post_sleep_s > 0:
                        await asyncio.sleep(t.post_sleep_s)

                if sub_tasks:
                    await asyncio.gather(*sub_tasks)

            if cuda:
                torch.cuda.synchronize()
            t_wall0 = time.perf_counter()
            await asyncio.gather(*(run_one_session(p) for p in plans))
            if cuda:
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t_wall0

            # Allow worker thread to publish idle snapshot before scraping `/metrics`.
            await asyncio.sleep(0.03)
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            server_metrics = metrics_resp.json()
    finally:
        aeng.stop()
        eng.release_graphs()
        del aeng
        del eng
        if cuda:
            torch.cuda.empty_cache()

    by_key = {r["req_key"]: r for r in records}
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_kind.setdefault(r["event_kind"], []).append(r)

    hits = int(server_metrics.get("prefix_cache_hits_total", 0))
    misses = int(server_metrics.get("prefix_cache_misses_total", 0))
    l2_hits = int(server_metrics.get("prefix_cache_l2_hits_total", 0))
    hit_rate = hits / (hits + misses) if (hits + misses) > 0 else 0.0
    total_prompt_toks = sum(r["prompt_tokens"] for r in records)
    total_gen_toks = sum(r["completion_tokens"] for r in records)

    return {
        "policy": policy_name,
        "l1_blocks": l1_blocks,
        "l2_blocks": l2_blocks,
        "host_kv_dtype": host_kv_dtype if l2_blocks > 0 else "none",
        "enable_dag_eviction": enable_dag,
        "wall_clock_s": round(wall_s, 4),
        "num_requests": len(records),
        "total_prompt_tokens": total_prompt_toks,
        "total_generated_tokens": total_gen_toks,
        "effective_prompt_plus_gen_tok_per_s": round(
            (total_prompt_toks + total_gen_toks) / max(wall_s, 1e-6), 1
        ),
        "prefix_block_hit_rate": round(hit_rate, 4),
        "l1_hit_blocks": hits - l2_hits,
        "l2_hit_blocks": l2_hits,
        "ttft_ms_all": _summary_stats([r["ttft_ms"] for r in records]),
        "tpot_ms_all": _summary_stats([r["tpot_ms"] for r in records if r["completion_tokens"] > 1]),
        "e2e_ms_all": _summary_stats([r["e2e_ms"] for r in records]),
        "by_event_kind": {
            kind: {
                "ttft_ms": _summary_stats([r["ttft_ms"] for r in rows]),
                "e2e_ms": _summary_stats([r["e2e_ms"] for r in rows]),
            }
            for kind, rows in sorted(by_kind.items())
        },
        "server_metrics": server_metrics,
        "_per_request": by_key,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live concurrent multi-session HTTP agent trace replay")
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--export-sessions-json", type=Path, default=None)
    p.add_argument("--sessions-json", type=Path, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument(
        "--attn-backend",
        choices=["paged_torch", "paged_flash", "paged_triton", "mla_torch", "mla_triton"],
        default="paged_torch",
    )
    p.add_argument("--enable-cuda-graphs", action="store_true")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--num-sessions", type=int, default=16)
    p.add_argument("--gen-tokens", type=int, default=16)
    p.add_argument("--l1-blocks", type=int, default=None)
    p.add_argument("--l2-blocks", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--fork-sleep-ms", type=float, default=None)
    p.add_argument("--wave-b-delay-ms", type=float, default=None)
    p.add_argument("--inter-turn-sleep-ms", type=float, default=None)
    p.add_argument("--transport", choices=["tcp", "asgi"], default=None)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    if args.export_sessions_json is not None:
        exported = export_nebius_eval_sessions(
            args.lock, args.export_sessions_json, max_sessions=args.num_sessions
        )
        print(
            f"Exported {exported['num_sessions']} verbatim Nebius evaluation sessions -> "
            f"{args.export_sessions_json}"
        )
        return 0

    if not args.tiny and not args.model:
        raise SystemExit("pass --model <dir> --sessions-json <file> or --tiny")

    dt = EngineConfig.dtype_from_str(args.dtype)
    cuda = args.device.startswith("cuda")
    block_size = args.block_size or (256 if cuda else 16)
    transport_mode = args.transport or ("tcp" if cuda else "asgi")

    # Cache sizing scaled to `num_sessions`: each session spans ~18 active blocks at peak plus
    # ~8 dead pre-compaction blocks (`~26` blocks/session cumulative across turns).
    # For 16 sessions: L1=208 (~13 blocks/session), L2=176 (L1+L2=384 >= 288 live blocks, < 416 total).
    l1_blocks = args.l1_blocks or max(64, int(round(args.num_sessions * 13.0)))
    l2_blocks = args.l2_blocks or max(48, int(round(args.num_sessions * 11.0)))
    max_model_len = 24 * block_size

    fork_sleep_s = (
        args.fork_sleep_ms / 1e3
        if args.fork_sleep_ms is not None
        else (0.45 if cuda else 0.08)
    )
    wave_b_delay_s = (
        args.wave_b_delay_ms / 1e3
        if args.wave_b_delay_ms is not None
        else (0.06 if cuda else 0.015)
    )
    inter_turn_sleep_s = (
        args.inter_turn_sleep_ms / 1e3
        if args.inter_turn_sleep_ms is not None
        else (0.015 if cuda else 0.003)
    )

    tokenizer: Tokenizer | None = None
    if args.tiny:
        mcfg = ModelConfig.tiny(max_position_embeddings=max(512, max_model_len))
        model: torch.nn.Module = Qwen2ForCausalLM(mcfg).to(device=args.device, dtype=dt).eval()
        reset_parameters_deterministic(model, seed=0)
        model_label = "tiny_qwen2"
    else:
        assert args.model is not None
        mcfg = ModelConfig.from_hf_dir(args.model)
        model = load_model(args.model, device=args.device, dtype=dt).eval()
        if has_tokenizer(args.model):
            tokenizer = Tokenizer(args.model)
        model_label = Path(args.model).name

    plans, workload_meta = build_workload_plans(
        tiny=args.tiny,
        sessions_json=args.sessions_json,
        tokenizer=tokenizer,
        vocab_size=mcfg.vocab_size,
        num_sessions=args.num_sessions,
        block_size=block_size,
        gen_tokens=args.gen_tokens,
        fork_sleep_s=fork_sleep_s,
        wave_b_delay_s=wave_b_delay_s,
        inter_turn_sleep_s=inter_turn_sleep_s,
    )

    policies = [
        ("l1_only_lru", 0, "auto", False),
        ("l1_l2_fp8_flat_lru", l2_blocks, "fp8", False),
        ("l1_l2_fp8_stateless_dag", l2_blocks, "fp8", True),
    ]

    async def _run_all() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pname, n_l2, h_dt, dag_on in policies:
            res = await _run_policy_http(
                model,
                mcfg,
                tokenizer,
                plans,
                policy_name=pname,
                device=args.device,
                dtype=dt,
                attn_backend=args.attn_backend,
                enable_cuda_graphs=args.enable_cuda_graphs,
                block_size=block_size,
                l1_blocks=l1_blocks,
                l2_blocks=n_l2,
                host_kv_dtype=h_dt,
                enable_dag=dag_on,
                max_num_seqs=min(args.max_num_seqs, args.num_sessions),
                max_model_len=max_model_len,
                transport_mode=transport_mode,
            )
            out.append(res)
        return out

    raw_results = asyncio.run(_run_all())
    by_pol = {r["policy"]: r for r in raw_results}

    def _paired_ttft_comparison(base_name: str, cand_name: str, kind_filter: str | None = None):
        b_map = by_pol[base_name]["_per_request"]
        c_map = by_pol[cand_name]["_per_request"]
        keys = sorted(set(b_map) & set(c_map))
        diffs = [
            b_map[k]["ttft_ms"] - c_map[k]["ttft_ms"]
            for k in keys
            if kind_filter is None or b_map[k]["event_kind"] == kind_filter
        ]
        return _paired_bootstrap_ci(diffs)

    comparisons = {
        "dag_vs_l1_only_all_ttft_reduction_ms": _paired_ttft_comparison(
            "l1_only_lru", "l1_l2_fp8_stateless_dag"
        ),
        "dag_vs_flat_l2_all_ttft_reduction_ms": _paired_ttft_comparison(
            "l1_l2_fp8_flat_lru", "l1_l2_fp8_stateless_dag"
        ),
        "dag_vs_l1_only_branch_wake_ttft_reduction_ms": _paired_ttft_comparison(
            "l1_only_lru", "l1_l2_fp8_stateless_dag", kind_filter="branch_wake"
        ),
        "dag_vs_flat_l2_branch_wake_ttft_reduction_ms": _paired_ttft_comparison(
            "l1_l2_fp8_flat_lru", "l1_l2_fp8_stateless_dag", kind_filter="branch_wake"
        ),
        "wall_clock_speedup_dag_vs_l1_only": round(
            by_pol["l1_only_lru"]["wall_clock_s"]
            / max(by_pol["l1_l2_fp8_stateless_dag"]["wall_clock_s"], 1e-6),
            4,
        ),
        "wall_clock_speedup_dag_vs_flat_l2": round(
            by_pol["l1_l2_fp8_flat_lru"]["wall_clock_s"]
            / max(by_pol["l1_l2_fp8_stateless_dag"]["wall_clock_s"], 1e-6),
            4,
        ),
    }

    for r in raw_results:
        r.pop("_per_request", None)

    report = {
        "schema": "evolving_infra_http_agent_replay_v1",
        "model": model_label,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda and torch.cuda.is_available() else "cpu",
        "dtype": args.dtype,
        "attn_backend": args.attn_backend,
        "enable_cuda_graphs": bool(args.enable_cuda_graphs and cuda),
        "transport": transport_mode,
        "block_size": block_size,
        "num_sessions": args.num_sessions,
        "gen_tokens": args.gen_tokens,
        "l1_blocks": l1_blocks,
        "l2_blocks": l2_blocks,
        "max_num_seqs": min(args.max_num_seqs, args.num_sessions),
        "workload": workload_meta,
        "policies": {r["policy"]: r for r in raw_results},
        "paired_comparisons": comparisons,
    }

    print(
        f"HTTP Agent Trace Replay ({model_label}, {args.num_sessions} concurrent sessions, "
        f"transport={transport_mode}, L1={l1_blocks} blk, L2={l2_blocks} blk):"
    )
    for r in raw_results:
        wake_p50 = r["by_event_kind"].get("branch_wake", {}).get("ttft_ms", {}).get("p50", 0.0)
        sm = r["server_metrics"]
        print(
            f"  {r['policy']:25s}  wall={r['wall_clock_s']:6.2f}s  "
            f"hit_rate={r['prefix_block_hit_rate']*100:5.1f}% "
            f"(L1={r['l1_hit_blocks']}, L2={r['l2_hit_blocks']})  "
            f"TTFT p50/p95={r['ttft_ms_all']['p50']:6.1f}/{r['ttft_ms_all']['p95']:6.1f}ms  "
            f"wake_p50={wake_p50:6.1f}ms  "
            f"reclaimed={sm.get('prefix_cache_compaction_reclaimed_total', 0)}  "
            f"protected={sm.get('prefix_cache_sleeping_protected_total', 0)}"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
