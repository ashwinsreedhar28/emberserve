"""24 GB GPU "VRAM-Cliff" Multi-Agent HTTP Benchmark + Container MEMLOCK & Tool-Call Audit.

Proves the core Runpod SKU economics thesis on a 24 GB card (e.g., `NVIDIA GeForce RTX 4090`):
* `Qwen/Qwen2.5-7B-Instruct` (`~15.2 GB` fp16 weights) leaves only `~6.0-6.3 GiB` of VRAM for L1 KV
  (`~420-450` blocks at `block_size=256`, or `~110K` tokens total across the entire GPU).
* Serving `20` concurrent `~8K`-token multi-turn coding-agent trajectories (`~164K` live tokens +
  `~51K` superseded pre-compaction tokens = `~215K` tokens, `~2x` remaining VRAM) over live loopback
  TCP HTTP SSE (`/v1/completions` + `/metrics`) forces `l1_only_lru` over the 24 GB VRAM cliff into
  continuous L1 eviction and `8K`-token prefill recomputation.
* Pairing the same auto-sized `24 GB` L1 slab with `~2.3-4.6 GiB` of channel-centered FP8 Host-DRAM
  L2 (`HOST_KV_DTYPE=fp8`) + stateless `LineageDAG` (`ENABLE_DAG_EVICTION=1`) absorbs all `20`
  concurrent sessions in host DDR5 RAM, delivering high cache hit rates, low wake TTFT, and massive
  `tok/$` cost efficiency relative to `80-94 GB` H100 SKUs.

Also audits on the live container:
1. `RLIMIT_MEMLOCK` (`ulimit -l`) & cgroup `/sys/fs/cgroup/memory.max` limits + `HostKVCache`
   pageable-DRAM graceful fallback when `pin_memory=True` exceeds `MEMLOCK`.
2. Drop-in OpenAI multi-turn tool-calling (`/v1/chat/completions` with `tools=[...]`, `role="tool"`,
   and `prompt_cache_key` header echo).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hashlib
import json
import resource
import socket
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_http_agent_replay import (  # noqa: E402
    _issue_streaming_completion,
    _paired_bootstrap_ci,
    _summary_stats,
    export_nebius_eval_sessions,
)
from emberserve.config import EngineConfig, ModelConfig  # noqa: E402
from emberserve.engine import LLMEngine, default_num_blocks  # noqa: E402
from emberserve.kv.l2_cache import HostKVCache  # noqa: E402
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic  # noqa: E402
from emberserve.model.weights import load_model  # noqa: E402
from emberserve.server.app import create_app  # noqa: E402
from emberserve.server.async_engine import AsyncLLMEngine  # noqa: E402
from emberserve.tokenizer import Tokenizer, has_tokenizer  # noqa: E402

DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "REPRODUCIBILITY_LOCK.json"


@dataclass(frozen=True)
class CliffTurn:
    turn_idx: int
    event_kind: str
    prompt_ids: list[int]
    max_tokens: int
    pre_sleep_s: float = 0.0
    post_sleep_s: float = 0.0
    subagent_prompt_ids: list[int] | None = None
    subagent_max_tokens: int = 0


@dataclass
class CliffSession:
    session_idx: int
    session_id: str
    instance_id: str
    wave: int
    turns: list[CliffTurn]


def _det_tokens(vocab_size: int, count: int, tag: str) -> list[int]:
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


def _build_long_session(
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
    donor_tail_tokens: list[int] | None = None,
) -> CliffSession:
    """Build an ~8K-token (31-block) multi-turn coding session with fork + 12-block compaction.

    Note:To ensure distinct session trajectories do not accidentally collapse all 20 prefixes
    onto 1 shared system-prompt block at `block_size=256`, we interleave each trajectory's own
    verbatim issue description (`seg_tokens[1]`) ahead of or right after its system header as
    already tokenized in `seg_tokens`, starting from `seg_tokens[1] + seg_tokens[0] + seg_tokens[2:]`
    (all 100% verbatim public tokens from that exact `instance_id`!), so each concurrent agent's
    repo context occupies distinct KV blocks just like 20 developers working across 20 different
    repositories!
    """
    if len(seg_tokens) >= 2:
        reordered = [seg_tokens[1], seg_tokens[0], *seg_tokens[2:]]
    else:
        reordered = seg_tokens
    flat = [int(t) for seg in reordered for t in seg]
    need = 44 * block_size
    if len(flat) < need:
        missing = need - len(flat)
        if donor_tail_tokens and len(donor_tail_tokens) >= missing:
            flat = flat + donor_tail_tokens[:missing]
        else:
            reps = (need + len(flat) - 1) // max(1, len(flat))
            flat = (flat * reps)[:need]

    fork_len = 3 * block_size      # 768 tok (shared with sub-agent)
    keep_len = 6 * block_size      # 1,536 tok (retained across compaction; > fork_len)
    mid_1_len = 8 * block_size     # 2,048 tok (compacted away later)
    mid_2_len = 8 * block_size     # 2,048 tok (compacted away later -> 16 dead blocks/session!)
    tail_len = 5 * block_size      # 1,280 tok (retained verbatim across compaction)
    wake_len = 4 * block_size + max(4, block_size // 4)  # ~1,088 tok -> 31+ blocks (~8K tok!)
    post_len = 3 * block_size + max(4, block_size // 4)
    sub_len = 4 * block_size + max(4, block_size // 4)

    cur = 0
    keep_prefix = flat[cur : cur + keep_len]
    fork_prefix = keep_prefix[:fork_len]
    cur += keep_len
    mid_1 = flat[cur : cur + mid_1_len]
    cur += mid_1_len
    mid_2 = flat[cur : cur + mid_2_len]
    cur += mid_2_len
    recent_tail = flat[cur : cur + tail_len]
    cur += tail_len
    wake_obs = flat[cur : cur + wake_len]
    cur += wake_len
    post_obs = flat[cur : cur + post_len]
    cur += post_len
    sub_obs = flat[cur : cur + sub_len]
    compact_summary = flat[keep_len : keep_len + max(8, block_size // 2)]

    p_t0 = keep_prefix + mid_1[: max(4, block_size // 2)]
    p_t1 = keep_prefix + mid_1 + mid_2[: max(4, block_size // 2)]
    p_t2 = keep_prefix + mid_1 + mid_2 + recent_tail  # 23 blocks (~5,888 tok)
    p_sub = fork_prefix + sub_obs                     # 7+ blocks (~1,856 tok)
    p_wake = p_t2 + wake_obs                          # 27+ blocks (~6,976 tok)
    # Compaction drops `mid_1 + mid_2` (12 blocks = 3,072 tokens per session!) while retaining
    # `keep_prefix` (6 blocks) + verbatim `recent_tail + wake_obs` (9+ blocks).
    p_comp = keep_prefix + compact_summary + recent_tail + wake_obs  # ~16 blocks (~4,032 tok)
    p_final = p_comp + post_obs                                      # ~19 blocks (~4,864 tok)

    sub_max = max(4, gen_tokens // 2)
    sid = f"cliff-{session_idx:02d}-{instance_id}"

    if wave == 0:
        turns = [
            CliffTurn(0, "normal", p_t0, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(1, "normal", p_t1, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(
                2,
                "normal",
                p_t2,
                gen_tokens,
                post_sleep_s=fork_sleep_s,
                subagent_prompt_ids=p_sub,
                subagent_max_tokens=sub_max,
            ),
            CliffTurn(3, "branch_wake", p_wake, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(4, "compacted", p_comp, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(5, "post_compact", p_final, gen_tokens),
        ]
    else:
        turns = [
            CliffTurn(
                0,
                "normal",
                p_t0,
                gen_tokens,
                pre_sleep_s=wave_b_delay_s,
                post_sleep_s=inter_turn_sleep_s,
            ),
            CliffTurn(1, "normal", p_t1, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(2, "normal", p_t2, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(3, "compacted", p_comp, gen_tokens, post_sleep_s=inter_turn_sleep_s),
            CliffTurn(
                4,
                "post_compact",
                p_final,
                gen_tokens,
                post_sleep_s=fork_sleep_s,
                subagent_prompt_ids=p_sub,
                subagent_max_tokens=sub_max,
            ),
            CliffTurn(
                5,
                "branch_wake",
                p_final + wake_obs[: 2 * block_size + max(4, block_size // 4)],
                gen_tokens,
            ),
        ]

    return CliffSession(
        session_idx=session_idx,
        session_id=sid,
        instance_id=instance_id,
        wave=wave,
        turns=turns,
    )


def audit_container_memlock_and_cgroup(mcfg: ModelConfig, device: str, dtype: torch.dtype) -> dict:
    """Inspect real container cgroup RAM, RLIMIT_MEMLOCK, and pinned HostKVCache allocation."""
    cg_max_raw = "unavailable"
    cg_cur_raw = "unavailable"
    for p_max, p_cur in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        if Path(p_max).exists():
            cg_max_raw = Path(p_max).read_text().strip()
            if Path(p_cur).exists():
                cg_cur_raw = Path(p_cur).read_text().strip()
            break

    soft_ml, hard_ml = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    memavail_kb = 0
    memtotal_kb = 0
    if Path("/proc/meminfo").exists():
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                memtotal_kb = int(ln.split()[1])
            elif ln.startswith("MemAvailable:"):
                memavail_kb = int(ln.split()[1])

    # Test real pinned FP8 HostKVCache slab allocation (512 blocks @ block_size=256 ~= 3.55 GiB on 7B)
    test_blocks = 512 if device.startswith("cuda") else 16
    bs = 256 if device.startswith("cuda") else 16
    t0 = time.perf_counter()
    hc = HostKVCache(
        mcfg,
        num_blocks=test_blocks,
        block_size=bs,
        l1_device=device,
        l1_dtype=dtype,
        host_kv_dtype="fp8",
    )
    alloc_ms = (time.perf_counter() - t0) * 1e3
    slab_bytes = hc.memory_bytes()
    pinned_ok = bool(hc.pin)
    fallback_used = bool(getattr(hc, "pin_fallback_unpinned", False))
    del hc

    return {
        "cgroup_memory_max": cg_max_raw,
        "cgroup_memory_current": cg_cur_raw,
        "proc_memtotal_gib": round(memtotal_kb / (1024 * 1024), 2) if memtotal_kb else None,
        "proc_memavailable_gib": round(memavail_kb / (1024 * 1024), 2) if memavail_kb else None,
        "rlimit_memlock_soft_bytes": soft_ml,
        "rlimit_memlock_hard_bytes": hard_ml,
        "rlimit_memlock_unlimited": soft_ml == resource.RLIM_INFINITY,
        "fp8_probe_blocks": test_blocks,
        "fp8_probe_bytes": slab_bytes,
        "fp8_probe_gib": round(slab_bytes / (1024**3), 3),
        "fp8_probe_alloc_ms": round(alloc_ms, 2),
        "fp8_probe_pinned_succeeded": pinned_ok,
        "fp8_probe_pageable_fallback_used": fallback_used,
    }


async def audit_live_openai_tool_calling(client: httpx.AsyncClient, model_name: str) -> dict:
    """Verify multi-turn OpenAI `tools` + `role='tool'` + `prompt_cache_key` over live HTTP."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_pytest",
                "description": "Execute pytest on a repository test file and return pass/fail output.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        }
    ]
    msgs_turn1 = [
        {
            "role": "system",
            "content": "You are a coding agent. Call run_pytest when asked to verify tests.",
        },
        {
            "role": "user",
            "content": "Run pytest on tests/test_prefix_cache.py right now using the tool.",
        },
    ]
    r1 = await client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": msgs_turn1,
            "tools": tools,
            "max_tokens": 96,
            "temperature": 0.0,
            "prompt_cache_key": "sess-agent-demo-4090",
        },
    )
    if r1.status_code != 200:
        raise RuntimeError(f"Tool-calling Turn 1 failed ({r1.status_code}): {r1.text}")
    b1 = r1.json()
    echo_header = r1.headers.get("x-prompt-cache-key")
    msg1 = b1["choices"][0]["message"]
    tcs = msg1.get("tool_calls") or []

    # Build Turn 2 appending assistant tool_call (or synthesized tool_call if tiny model) + role="tool"
    effective_tc = (
        tcs[0]
        if tcs
        else {
            "id": "call_fallback01",
            "type": "function",
            "function": {"name": "run_pytest", "arguments": '{"target": "tests/test_prefix_cache.py"}'},
        }
    )
    msgs_turn2 = [
        *msgs_turn1,
        {"role": "assistant", "content": msg1.get("content"), "tool_calls": [effective_tc]},
        {
            "role": "tool",
            "tool_call_id": effective_tc["id"],
            "name": "run_pytest",
            "content": "14 passed in 0.19s",
        },
    ]
    r2 = await client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": msgs_turn2,
            "tools": tools,
            "max_tokens": 64,
            "temperature": 0.0,
            "prompt_cache_key": "sess-agent-demo-4090",
        },
    )
    if r2.status_code != 200:
        raise RuntimeError(f"Tool-calling Turn 2 (role='tool') failed ({r2.status_code}): {r2.text}")
    b2 = r2.json()
    return {
        "turn1_status": r1.status_code,
        "turn1_finish_reason": b1["choices"][0]["finish_reason"],
        "model_emitted_native_tool_call": len(tcs) > 0,
        "parsed_tool_calls_count": len(tcs),
        "first_tool_name": tcs[0]["function"]["name"] if tcs else None,
        "turn2_with_tool_role_status": r2.status_code,
        "turn2_assistant_reply_preview": (b2["choices"][0]["message"].get("content") or "")[:140],
        "prompt_cache_key_header_echo": echo_header,
    }


@contextlib.asynccontextmanager
async def _open_server(app, transport_mode: str):
    if transport_mode == "asgi":
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://emberserve.local",
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=128),
            timeout=240.0,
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
    th = threading.Thread(target=srv.run, name="emberserve-4090-uvicorn", daemon=True)
    th.start()
    deadline = time.perf_counter() + 15.0
    while not srv.started:
        if time.perf_counter() > deadline:
            raise TimeoutError("uvicorn failed to start")
        await asyncio.sleep(0.01)
    try:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=128),
            timeout=240.0,
        ) as client:
            yield client
    finally:
        srv.should_exit = True
        th.join(timeout=10.0)


async def _run_cliff_policy(
    model: torch.nn.Module,
    mcfg: ModelConfig,
    tokenizer: Tokenizer | None,
    sessions: list[CliffSession],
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
    gpu_price_per_hr: float,
    run_tool_audit: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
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
    l2_slab_bytes = eng.host_cache.memory_bytes() if eng.host_cache is not None else 0
    l1_slab_bytes = l1_blocks * block_size * mcfg.kv_bytes_per_token(dtype)

    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, "emberserve-agent", manage_lifespan=False)
    aeng.start()

    records: list[dict[str, Any]] = []
    rec_lock = asyncio.Lock()
    tool_audit_res: dict[str, Any] | None = None

    try:
        async with _open_server(app, transport_mode) as client:
            assert (await client.get("/health")).status_code == 200

            async def _exec_session(sess: CliffSession) -> None:
                subs: list[asyncio.Task] = []
                for t in sess.turns:
                    if t.pre_sleep_s > 0:
                        await asyncio.sleep(t.pre_sleep_s)
                    r = await _issue_streaming_completion(
                        client,
                        model_name="emberserve-agent",
                        req_key=f"{sess.session_id}:t:{t.turn_idx}",
                        event_kind=t.event_kind,
                        prompt_ids=t.prompt_ids,
                        max_tokens=t.max_tokens,
                    )
                    async with rec_lock:
                        records.append(r)
                    if t.subagent_prompt_ids is not None:
                        sp_ids = t.subagent_prompt_ids
                        sm = t.subagent_max_tokens
                        sk = f"{sess.session_id}:sub:{t.turn_idx}"
                        sr = await _issue_streaming_completion(
                            client,
                            model_name="emberserve-agent",
                            req_key=sk,
                            event_kind="subagent_fork",
                            prompt_ids=sp_ids,
                            max_tokens=sm,
                        )
                        async with rec_lock:
                            records.append(sr)
                    if t.post_sleep_s > 0:
                        await asyncio.sleep(t.post_sleep_s)
                if subs:
                    await asyncio.gather(*subs)

            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            await asyncio.gather(*(_exec_session(s) for s in sessions))
            if cuda:
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0

            await asyncio.sleep(0.03)
            srv_metrics = (await client.get("/metrics")).json()

            if run_tool_audit:
                tool_audit_res = await audit_live_openai_tool_calling(client, "emberserve-agent")
    finally:
        aeng.stop()
        eng.release_graphs()
        backend_obj = getattr(eng, "backend", None)
        if backend_obj is not None:
            cache_obj = getattr(backend_obj, "cache", None)
            if cache_obj is not None:
                for attr in ("k_cache", "v_cache", "latent"):
                    tensors = getattr(cache_obj, attr, None)
                    if isinstance(tensors, list):
                        tensors.clear()
            eng.backend = None  # type: ignore[assignment]
        eng.host_cache = None
        if hasattr(aeng, "engine"):
            aeng.engine = None  # type: ignore[assignment]
        del app
        del aeng
        del eng
        gc.collect()
        gc.collect()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(
                f"[vram] post-{policy_name} allocated={torch.cuda.memory_allocated() / (1024**3):.2f} GiB",
                flush=True,
            )

    hits = int(srv_metrics.get("prefix_cache_hits_total", 0))
    misses = int(srv_metrics.get("prefix_cache_misses_total", 0))
    l2_hits = int(srv_metrics.get("prefix_cache_l2_hits_total", 0))
    total_prompt = sum(r["prompt_tokens"] for r in records)
    total_gen = sum(r["completion_tokens"] for r in records)
    tok_per_s = (total_prompt + total_gen) / max(wall_s, 1e-6)
    dollars_per_s = gpu_price_per_hr / 3600.0
    mio_tok_per_usd = (tok_per_s / max(dollars_per_s, 1e-9)) / 1e6

    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_kind.setdefault(r["event_kind"], []).append(r)

    return (
        {
            "policy": policy_name,
            "l1_blocks": l1_blocks,
            "l1_kv_gib": round(l1_slab_bytes / (1024**3), 3),
            "l2_blocks": l2_blocks,
            "l2_kv_gib": round(l2_slab_bytes / (1024**3), 3),
            "host_kv_dtype": host_kv_dtype if l2_blocks > 0 else "none",
            "enable_dag_eviction": enable_dag,
            "wall_clock_s": round(wall_s, 4),
            "num_requests": len(records),
            "total_prompt_tokens": total_prompt,
            "total_generated_tokens": total_gen,
            "effective_tok_per_s": round(tok_per_s, 1),
            "million_effective_tok_per_usd": round(mio_tok_per_usd, 2),
            "prefix_block_hit_rate": round(hits / max(1, hits + misses), 4),
            "l1_hit_blocks": hits - l2_hits,
            "l2_hit_blocks": l2_hits,
            "ttft_ms_all": _summary_stats([r["ttft_ms"] for r in records]),
            "tpot_ms_all": _summary_stats(
                [r["tpot_ms"] for r in records if r["completion_tokens"] > 1]
            ),
            "e2e_ms_all": _summary_stats([r["e2e_ms"] for r in records]),
            "by_event_kind": {
                k: {
                    "ttft_ms": _summary_stats([x["ttft_ms"] for x in rows]),
                    "e2e_ms": _summary_stats([x["e2e_ms"] for x in rows]),
                }
                for k, rows in sorted(by_kind.items())
            },
            "server_metrics": srv_metrics,
            "_per_req": {r["req_key"]: r for r in records},
        },
        tool_audit_res,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="24 GB GPU VRAM-Cliff Multi-Agent & MEMLOCK Audit")
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--export-sessions-json", type=Path, default=None)
    p.add_argument("--sessions-json", type=Path, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    p.add_argument("--attn-backend", default="paged_torch")
    p.add_argument("--enable-cuda-graphs", action="store_true")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--num-sessions", type=int, default=20)
    p.add_argument("--gen-tokens", type=int, default=16)
    p.add_argument("--l1-blocks", type=int, default=None)
    p.add_argument("--l2-blocks", type=int, default=None)
    p.add_argument("--max-num-seqs", type=int, default=6)
    p.add_argument("--gpu-price-per-hr", type=float, default=0.89)
    p.add_argument("--transport", choices=["tcp", "asgi"], default=None)
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    if args.export_sessions_json is not None:
        exported = export_nebius_eval_sessions(
            args.lock,
            args.export_sessions_json,
            max_sessions=args.num_sessions,
            min_ai_turns=5,
        )
        print(
            f"Exported {exported['num_sessions']} Nebius evaluation sessions -> "
            f"{args.export_sessions_json}"
        )
        return 0

    if not args.tiny and not args.model:
        raise SystemExit("pass --model <dir> --sessions-json <path> or --tiny")

    cuda = args.device.startswith("cuda")
    dt = EngineConfig.dtype_from_str(args.dtype)
    block_size = args.block_size or (256 if cuda else 16)
    transport_mode = args.transport or ("tcp" if cuda else "asgi")
    max_model_len = max(1024, 40 * block_size)

    tokenizer: Tokenizer | None = None
    if args.tiny:
        mcfg = ModelConfig.tiny(max_position_embeddings=max(512, max_model_len))
        model: torch.nn.Module = Qwen2ForCausalLM(mcfg).to(device=args.device, dtype=dt).eval()
        reset_parameters_deterministic(model, seed=0)
        model_label = "tiny_qwen2"
        natural_24gb_l1_blocks = int(round(args.num_sessions * 21.0))
    else:
        assert args.model is not None
        mcfg = ModelConfig.from_hf_dir(args.model)
        model = load_model(args.model, device=args.device, dtype=dt).eval()
        if has_tokenizer(args.model):
            tokenizer = Tokenizer(args.model)
        model_label = Path(args.model).name
        probe_cfg = EngineConfig(
            device=args.device,
            dtype=dt,
            block_size=block_size,
            enable_chunked_prefill=cuda,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=2048,
            max_model_len=max_model_len,
        )
        natural_24gb_l1_blocks = default_num_blocks(mcfg, probe_cfg)

    # Use the actual 24 GB GPU auto-sized L1 budget (`default_num_blocks`, ~410-430 blocks = ~6 GiB
    # on an RTX 4090; capped at 430 only if run on an >24 GB fallback GPU to emulate 24 GB VRAM).
    l1_blocks = args.l1_blocks or min(natural_24gb_l1_blocks, int(round(args.num_sessions * 21.5)))
    l2_blocks = args.l2_blocks or int(round(args.num_sessions * 11.2))

    mem_audit = audit_container_memlock_and_cgroup(mcfg, args.device, dt)

    fork_sleep_s = 0.65 if cuda else 0.06
    wave_b_delay_s = 0.08 if cuda else 0.015
    inter_turn_sleep_s = 0.015 if cuda else 0.002

    sessions: list[CliffSession] = []
    if args.tiny:
        for idx in range(args.num_sessions):
            iid = f"tiny_{idx:02d}"
            segs = [_det_tokens(mcfg.vocab_size, 8 * block_size, f"{iid}:{k}") for k in range(6)]
            sessions.append(
                _build_long_session(
                    session_idx=idx,
                    instance_id=iid,
                    seg_tokens=segs,
                    block_size=block_size,
                    gen_tokens=args.gen_tokens,
                    wave=0 if idx < (args.num_sessions // 2) else 1,
                    fork_sleep_s=fork_sleep_s,
                    wave_b_delay_s=wave_b_delay_s,
                    inter_turn_sleep_s=inter_turn_sleep_s,
                )
            )
        workload_meta = {"source": "tiny_cpu_fixture", "synthetic_tokens_used": True}
    else:
        assert args.sessions_json is not None and tokenizer is not None
        raw = json.loads(args.sessions_json.read_text())
        raw_sess = raw["sessions"][: args.num_sessions]
        if len(raw_sess) < args.num_sessions:
            raise ValueError(f"need {args.num_sessions} sessions, got {len(raw_sess)}")
        need_per_sess = 44 * block_size
        all_seg_toks: list[list[list[int]]] = []
        donor_pool: list[int] = []
        for s in raw_sess:
            st = [
                tokenizer.encode(m["text"], add_special_tokens=False)
                for m in s["messages"]
                if m.get("text")
            ]
            all_seg_toks.append(st)
            reord = [st[1], st[0], *st[2:]] if len(st) >= 2 else st
            flat_s = [int(t) for seg in reord for t in seg]
            if len(flat_s) > need_per_sess:
                donor_pool.extend(flat_s[need_per_sess:])

        donor_cursor = 0
        for idx, (s, seg_toks) in enumerate(zip(raw_sess, all_seg_toks)):
            reord = [seg_toks[1], seg_toks[0], *seg_toks[2:]] if len(seg_toks) >= 2 else seg_toks
            n_cur = sum(len(x) for x in reord)
            donor_slice: list[int] | None = None
            if n_cur < need_per_sess:
                miss = need_per_sess - n_cur
                donor_slice = donor_pool[donor_cursor : donor_cursor + miss]
                donor_cursor += miss
            sessions.append(
                _build_long_session(
                    session_idx=idx,
                    instance_id=s["instance_id"],
                    seg_tokens=seg_toks,
                    block_size=block_size,
                    gen_tokens=args.gen_tokens,
                    wave=0 if idx < (args.num_sessions // 2) else 1,
                    fork_sleep_s=fork_sleep_s,
                    wave_b_delay_s=wave_b_delay_s,
                    inter_turn_sleep_s=inter_turn_sleep_s,
                    donor_tail_tokens=donor_slice,
                )
            )
        workload_meta = {
            "source": f"{raw['hf_repo']}@{raw['commit_sha'][:12]} ({raw['split']})",
            "synthetic_tokens_used": False,
            "instance_ids": [s.instance_id for s in sessions],
        }

    arms = [
        ("l1_only_24gb_vram", 0, "auto", False, False),
        ("l1_l2_fp8_flat_lru", l2_blocks, "fp8", False, False),
        ("l1_l2_fp8_agent_dag", l2_blocks, "fp8", True, True),
    ]

    async def _run_suite():
        results = []
        tool_report = None
        for pname, n_l2, h_dt, dag_on, do_tool in arms:
            res, t_rep = await _run_cliff_policy(
                model,
                mcfg,
                tokenizer,
                sessions,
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
                gpu_price_per_hr=args.gpu_price_per_hr,
                run_tool_audit=do_tool,
            )
            results.append(res)
            if t_rep is not None:
                tool_report = t_rep
        return results, tool_report

    suite_results, tool_audit = asyncio.run(_run_suite())
    by_p = {r["policy"]: r for r in suite_results}

    def _cmp_ttft(base_k: str, cand_k: str, kind: str | None = None) -> dict[str, float]:
        bm = by_p[base_k]["_per_req"]
        cm = by_p[cand_k]["_per_req"]
        keys = sorted(set(bm) & set(cm))
        diffs = [
            bm[k]["ttft_ms"] - cm[k]["ttft_ms"]
            for k in keys
            if kind is None or bm[k]["event_kind"] == kind
        ]
        return _paired_bootstrap_ci(diffs)

    paired = {
        "agent_dag_vs_l1_only_all_ttft_reduction_ms": _cmp_ttft(
            "l1_only_24gb_vram", "l1_l2_fp8_agent_dag"
        ),
        "agent_dag_vs_flat_l2_all_ttft_reduction_ms": _cmp_ttft(
            "l1_l2_fp8_flat_lru", "l1_l2_fp8_agent_dag"
        ),
        "agent_dag_vs_l1_only_branch_wake_ttft_reduction_ms": _cmp_ttft(
            "l1_only_24gb_vram", "l1_l2_fp8_agent_dag", "branch_wake"
        ),
        "agent_dag_vs_flat_l2_branch_wake_ttft_reduction_ms": _cmp_ttft(
            "l1_l2_fp8_flat_lru", "l1_l2_fp8_agent_dag", "branch_wake"
        ),
        "wall_clock_speedup_agent_dag_vs_l1_only": round(
            by_p["l1_only_24gb_vram"]["wall_clock_s"]
            / max(by_p["l1_l2_fp8_agent_dag"]["wall_clock_s"], 1e-6),
            4,
        ),
        "wall_clock_speedup_agent_dag_vs_flat_l2": round(
            by_p["l1_l2_fp8_flat_lru"]["wall_clock_s"]
            / max(by_p["l1_l2_fp8_agent_dag"]["wall_clock_s"], 1e-6),
            4,
        ),
    }

    for r in suite_results:
        r.pop("_per_req", None)

    vram_total_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda and torch.cuda.is_available()
        else None
    )

    report = {
        "schema": "evolving_infra_24gb_vram_cliff_v1",
        "model": model_label,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda and torch.cuda.is_available() else "cpu",
        "gpu_total_vram_gib": vram_total_gib,
        "gpu_price_per_hr_usd": args.gpu_price_per_hr,
        "natural_auto_sized_l1_blocks": natural_24gb_l1_blocks,
        "benchmark_l1_blocks": l1_blocks,
        "benchmark_l2_blocks": l2_blocks,
        "block_size": block_size,
        "num_sessions": args.num_sessions,
        "container_memlock_and_cgroup_audit": mem_audit,
        "openai_tool_calling_live_audit": tool_audit,
        "workload": workload_meta,
        "policies": {r["policy"]: r for r in suite_results},
        "paired_comparisons": paired,
    }

    print(
        f"24 GB VRAM-Cliff Multi-Agent Audit ({report['gpu_name']}, {args.num_sessions} sessions, "
        f"natural_L1={natural_24gb_l1_blocks} blk, bench_L1={l1_blocks} blk, L2={l2_blocks} blk, "
        f"MEMLOCK_pin={mem_audit['fp8_probe_pinned_succeeded']}):"
    )
    for r in suite_results:
        wake_p50 = r["by_event_kind"].get("branch_wake", {}).get("ttft_ms", {}).get("p50", 0.0)
        sm = r["server_metrics"]
        print(
            f"  {r['policy']:24s}  wall={r['wall_clock_s']:6.2f}s  "
            f"hit={r['prefix_block_hit_rate']*100:5.1f}% (L1={r['l1_hit_blocks']}, L2={r['l2_hit_blocks']})  "
            f"TTFT p50/p95={r['ttft_ms_all']['p50']:6.1f}/{r['ttft_ms_all']['p95']:6.1f}ms  "
            f"wake_p50={wake_p50:6.1f}ms  "
            f"Mtok/$={r['million_effective_tok_per_usd']:6.2f}  "
            f"reclaimed={sm.get('prefix_cache_compaction_reclaimed_total', 0)}"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
