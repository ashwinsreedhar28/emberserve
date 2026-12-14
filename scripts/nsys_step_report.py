"""Host vs GPU time per decode step, from an Nsight Systems capture of profile_step.py --nsys.

    python scripts/nsys_step_report.py results/nsys/RUN.nsys-rep [--json results/nsys/RUN.json]

Takes a .nsys-rep (exported to .sqlite next to it with `nsys export`, which needs nsys on
PATH) or an already exported .sqlite. Every GPU op (kernel, memcpy, memset, or whole-graph
trace) is tied to the CUDA API call that launched it (correlationId, scoped by globalPid when
present; under --cuda-graph-trace=graph whole graphs appear in CUPTI_ACTIVITY_KIND_GRAPH_TRACE,
and under --cuda-graph-trace=node replayed kernels carry the cudaGraphLaunch's id), and that
call to the enclosing "decode N=<batch>" NVTX range on the same thread. So each step's GPU work
is the work its host step launched, wherever it ran on the GPU timeline (async scheduling
launches step N+1 before step N finishes).

Per batch size, medians over the measured steps:

    period_ms            GPU start of this step to GPU start of the next: step time the GPU sees
    busy_ms              union of this step's GPU op intervals: GPU actually working
    in_step_idle         first op start to last op end, minus busy: bubbles between this step's
                         own ops (launch-bound when graphs are off, plus any mid-step host prep)
    between_idle         last op end to the next step's first op start: the GPU waiting for the
                         host to launch the next step (host-bound)
    busy_pct             global union of GPU busy time over the measured window / window duration
    ops, graphs          GPU ops and cudaGraphLaunch calls per step
    host_ms              NVTX range duration: the host's time inside engine.step()
    launch_api_ms        non-blocking CUDA API time inside the step (launches, async copies, graphs)
    sync_ms              blocking CUDA API time inside the step (Synchronize calls, sync copies)
    h2d_kv_ms            union of attributed H2D memcpy intervals (copyKind=1) in this step
    d2h_kv_ms            union of attributed D2H memcpy intervals (copyKind=2) in this step
    h2d_exposed_stall_ms attributed H2D time where no compute kernel or graph trace is active
    h2d_overlap_pct      share of attributed H2D time overlapped with active compute/graph execution

busy_pct near 100 means the GPU is the bottleneck and a faster host buys nothing at that
batch size; the idle columns say how much a faster host (or fewer, fused kernels) could buy.
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import json
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import warnings
from pathlib import Path

STEP_RE = re.compile(r"^decode N=(\d+)$")
GPU_OP_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
)
COMPUTE_OP_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
)
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
NVTX_EVENT_PUSH_POP = 59
MEMCPY_KIND_HTOD = 1
MEMCPY_KIND_DTOH = 2
UNATTRIBUTED_WARN_FRAC = 0.05
GRAPH_MUTATION_PREFIXES = (
    "cudaGraphInstantiate",
    "cuGraphInstantiate",
    "cudaGraphExecDestroy",
    "cuGraphExecDestroy",
    "cudaStreamBeginCapture",
    "cuStreamBeginCapture",
)


def to_sqlite(path: Path) -> Path:
    if path.suffix == ".sqlite":
        return path
    out = path.with_suffix(".sqlite")
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    if shutil.which("nsys") is None:
        raise SystemExit(f"nsys not on PATH: export {path} to sqlite where nsys is installed")
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true",
                    "--output", str(out), str(path)], check=True)
    return out


def tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in db.execute(f"PRAGMA table_info({table})")}


def load_steps(db: sqlite3.Connection) -> list[dict]:
    """Decode-step NVTX ranges: [{n, start, end, tid}] sorted by start."""
    have = tables(db)
    if "NVTX_EVENTS" not in have:
        return []
    cols = columns(db, "NVTX_EVENTS")
    has_text = "text" in cols
    has_text_id = "textId" in cols and "StringIds" in have
    if has_text and has_text_id:
        name = "COALESCE(e.text, s.value)"
        join = "LEFT JOIN StringIds s ON s.id = e.textId"
    elif has_text_id:
        name = "s.value"
        join = "LEFT JOIN StringIds s ON s.id = e.textId"
    elif has_text:
        name = "e.text"
        join = ""
    else:
        return []
    where = ["e.end IS NOT NULL"]
    if "eventType" in cols:
        where.append(f"e.eventType = {NVTX_EVENT_PUSH_POP}")
    rows = db.execute(
        f"SELECT e.start, e.end, e.globalTid, {name} FROM NVTX_EVENTS e {join} "
        f"WHERE {' AND '.join(where)}"
    ).fetchall()
    steps = []
    for start, end, tid, text in rows:
        m = STEP_RE.match(text or "")
        if m:
            steps.append({"n": int(m.group(1)), "start": start, "end": end, "tid": tid})
    steps.sort(key=lambda s: s["start"])
    return steps


def _is_sync_api(name: str) -> bool:
    if "Synchronize" in name:
        return True
    return name.startswith(("cudaMemcpy", "cuMemcpy")) and "Async" not in name


def attribute_api_calls(
    db: sqlite3.Connection, steps: list[dict]
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """Map (pid, correlationId) and bare correlationId -> index into steps."""
    by_tid: dict[int, list[int]] = {}
    for i, s in enumerate(steps):
        by_tid.setdefault(s["tid"], []).append(i)
    starts = {tid: [steps[i]["start"] for i in idx] for tid, idx in by_tid.items()}
    have = tables(db)
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall()) if "StringIds" in have else {}
    corr_pid: dict[tuple[int, int], int] = {}
    corr_bare: dict[int, int] = {}
    launch_iv: list[list[tuple[int, int]]] = [[] for _ in steps]
    sync_iv: list[list[tuple[int, int]]] = [[] for _ in steps]
    seen_graphs: list[set[tuple[int, int]]] = [set() for _ in steps]
    for st in steps:
        st.update(launch_api_ns=0, sync_ns=0, graphs=0)
    for table in API_TABLES:
        if table not in have:
            continue
        for start, end, tid, cid, name_id in db.execute(
                f"SELECT start, end, globalTid, correlationId, nameId FROM {table}"):
            idx = by_tid.get(tid)
            if not idx:
                continue
            k = bisect.bisect_right(starts[tid], start) - 1
            if k < 0:
                continue
            i = idx[k]
            st = steps[i]
            if not (st["start"] <= start <= st["end"]):
                continue
            pid = tid >> 24
            corr_pid[(pid, cid)] = i
            corr_bare[cid] = i
            api_name = names.get(name_id) or ""
            if _is_sync_api(api_name):
                sync_iv[i].append((start, end))
            else:
                launch_iv[i].append((start, end))
            if api_name.startswith(("cudaGraphLaunch", "cuGraphLaunch")) and (pid, cid) not in seen_graphs[i]:
                seen_graphs[i].add((pid, cid))
                st["graphs"] += 1
    for i, st in enumerate(steps):
        st["launch_api_ns"] = union_ns(launch_iv[i])
        st["sync_ns"] = union_ns(sync_iv[i])
    return corr_pid, corr_bare


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    cur_s: int | None = None
    cur_e: int | None = None
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None and cur_s is not None:
                merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None and cur_s is not None:
        merged.append((cur_s, cur_e))
    return merged


def union_ns(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))


def clipped_union_ns(intervals: list[tuple[int, int]],
                     windows: list[tuple[int, int]]) -> int:
    a = merge_intervals(intervals)
    w = merge_intervals(windows)
    total = 0
    i = j = 0
    while i < len(a) and j < len(w):
        s = max(a[i][0], w[j][0])
        e = min(a[i][1], w[j][1])
        if e > s:
            total += e - s
        if a[i][1] <= w[j][1]:
            i += 1
        else:
            j += 1
    return total


def exposed_ns(intervals: list[tuple[int, int]],
               active_mask: list[tuple[int, int]]) -> int:
    """Duration of `intervals` (unioned) where no interval in `active_mask` is active."""
    merged = merge_intervals(intervals)
    if not merged:
        return 0
    total = sum(e - s for s, e in merged)
    return total - clipped_union_ns(active_mask, merged)


def analyze(
    sqlite_path: Path,
    *,
    min_kv_bytes: int = 0,
    kv_stream_id: int | None = None,
) -> dict:
    db = sqlite3.connect(str(sqlite_path))
    try:
        steps = load_steps(db)
        if not steps:
            raise SystemExit("no 'decode N=<batch>' NVTX ranges: was profile_step.py run with --nsys "
                             "and nsys with --trace=cuda,nvtx?")
        corr_pid, corr_bare = attribute_api_calls(db, steps)
        step_pids = {st["tid"] >> 24 for st in steps}
        ops: dict[int, list[tuple[int, int]]] = {}
        h2d_iv: dict[int, list[tuple[int, int]]] = {}
        d2h_iv: dict[int, list[tuple[int, int]]] = {}
        h2d_bytes: dict[int, int] = {}
        d2h_bytes: dict[int, int] = {}
        copy_streams: dict[int, set[int]] = {}
        compute_by_pid: dict[int, list[tuple[int, int]]] = {}
        unattributed: list[tuple[int, int]] = []
        have = tables(db)
        for table in GPU_OP_TABLES:
            if table not in have:
                continue
            tcols = columns(db, table)
            gpid_expr = "globalPid" if "globalPid" in tcols else "NULL"
            if table == "CUPTI_ACTIVITY_KIND_MEMCPY":
                kind_expr = "copyKind" if "copyKind" in tcols else "NULL"
                bytes_expr = "bytes" if "bytes" in tcols else "NULL"
                stream_expr = "streamId" if "streamId" in tcols else "NULL"
                q = (f"SELECT start, end, correlationId, {gpid_expr}, "
                     f"{kind_expr}, {bytes_expr}, {stream_expr} FROM {table}")
                for start, end, cid, gpid, copy_kind, nbytes, stream_id in db.execute(q):
                    pid = (gpid >> 24) if gpid is not None else None
                    i = corr_pid.get((pid, cid)) if pid is not None else corr_bare.get(cid)
                    if i is not None:
                        ops.setdefault(i, []).append((start, end))
                        passes_bytes = nbytes is None or int(nbytes) >= min_kv_bytes
                        passes_stream = kv_stream_id is None or stream_id == kv_stream_id
                        if passes_bytes and passes_stream:
                            if copy_kind == MEMCPY_KIND_HTOD:
                                h2d_iv.setdefault(i, []).append((start, end))
                                if nbytes is not None:
                                    h2d_bytes[i] = h2d_bytes.get(i, 0) + int(nbytes)
                                if stream_id is not None:
                                    copy_streams.setdefault(i, set()).add(int(stream_id))
                            elif copy_kind == MEMCPY_KIND_DTOH:
                                d2h_iv.setdefault(i, []).append((start, end))
                                if nbytes is not None:
                                    d2h_bytes[i] = d2h_bytes.get(i, 0) + int(nbytes)
                                if stream_id is not None:
                                    copy_streams.setdefault(i, set()).add(int(stream_id))
                    elif pid is None or pid in step_pids:
                        unattributed.append((start, end))
            else:
                q = f"SELECT start, end, correlationId, {gpid_expr} FROM {table}"
                is_compute = table in COMPUTE_OP_TABLES
                for start, end, cid, gpid in db.execute(q):
                    pid = (gpid >> 24) if gpid is not None else None
                    i = corr_pid.get((pid, cid)) if pid is not None else corr_bare.get(cid)
                    if i is not None:
                        ops.setdefault(i, []).append((start, end))
                        if is_compute:
                            step_pid = steps[i]["tid"] >> 24
                            compute_by_pid.setdefault(step_pid, []).append((start, end))
                    elif pid is None or pid in step_pids:
                        unattributed.append((start, end))
                        if is_compute:
                            target_pids = (pid,) if pid is not None else tuple(step_pids)
                            for tp in target_pids:
                                compute_by_pid.setdefault(tp, []).append((start, end))
    finally:
        db.close()

    merged_compute = {pid: merge_intervals(ivs) for pid, ivs in compute_by_pid.items()}
    per_n: dict[int, list[dict]] = {}
    empty_steps: dict[int, int] = {}
    for i, st in enumerate(steps):
        iv = ops.get(i)
        if not iv:
            empty_steps[st["n"]] = empty_steps.get(st["n"], 0) + 1
            continue
        g0, g1 = min(s for s, _ in iv), max(e for _, e in iv)
        step_pid = st["tid"] >> 24
        step_h2d = h2d_iv.get(i, [])
        step_d2h = d2h_iv.get(i, [])
        comp_mask = merged_compute.get(step_pid, [])
        per_n.setdefault(st["n"], []).append({
            "step_idx": i, "pid": step_pid, "iv": iv, "g0": g0, "g1": g1,
            "busy": union_ns(iv), "ops": len(iv), "graphs": st["graphs"],
            "host": st["end"] - st["start"], "launch_api": st["launch_api_ns"],
            "sync": st["sync_ns"], "h2d_iv": step_h2d,
            "h2d_kv": union_ns(step_h2d), "d2h_kv": union_ns(step_d2h),
            "h2d_exposed_stall": exposed_ns(step_h2d, comp_mask),
            "h2d_bytes": h2d_bytes.get(i, 0), "d2h_bytes": d2h_bytes.get(i, 0),
            "copy_streams": copy_streams.get(i, set()),
        })
    for n, count in sorted(empty_steps.items()):
        warnings.warn(
            f"N={n}: {count} decode step(s) had no attributed GPU ops and were skipped",
            stacklevel=2,
        )
    out = {}
    for n, rows in sorted(per_n.items()):
        rows.sort(key=lambda r: (r["g0"], r["step_idx"]))
        win_start, win_end = rows[0]["g0"], max(r["g1"] for r in rows)
        win_ns = win_end - win_start
        if win_ns > 0 and unattributed:
            unattr_ns = clipped_union_ns(unattributed, [(win_start, win_end)])
            if unattr_ns / win_ns > UNATTRIBUTED_WARN_FRAC:
                warnings.warn(
                    f"N={n}: {unattr_ns / 1e6:.3f} ms ({100.0 * unattr_ns / win_ns:.1f}%) of "
                    f"GPU ops in the decode window were not attributed to any 'decode N={n}' "
                    f"step (check --cuda-graph-trace or other threads)",
                    stacklevel=2,
                )
        pairs = [(a, b) for a, b in itertools.pairwise(rows) if b["step_idx"] == a["step_idx"] + 1]
        recs = []
        for a, b in pairs:   # the last step has no next start: no period
            recs.append({
                "period": b["g0"] - a["g0"], "busy": a["busy"],
                "in_step_idle": (a["g1"] - a["g0"]) - a["busy"],
                "between_idle": max(0, b["g0"] - a["g1"]),
                "ops": a["ops"], "graphs": a["graphs"], "host": a["host"],
                "launch_api": a["launch_api"], "sync": a["sync"],
                "h2d_kv": a["h2d_kv"], "d2h_kv": a["d2h_kv"],
                "h2d_exposed_stall": a["h2d_exposed_stall"],
                "h2d_bytes": a["h2d_bytes"], "d2h_bytes": a["d2h_bytes"],
            })
        if not recs:
            continue
        med = {k: statistics.median(r[k] for r in recs) for k in recs[0]}
        pair_spans = [(a["g0"], b["g0"]) for a, b in pairs]
        denom = union_ns(pair_spans)
        all_iv = [iv for r in rows for iv in r["iv"]]
        busy_pct = (100.0 * clipped_union_ns(all_iv, pair_spans) / denom) if denom > 0 else 0.0
        h2d_by_pid: dict[int, list[tuple[int, int]]] = {}
        all_copy_streams: set[int] = set()
        for a, _ in pairs:
            if a["h2d_iv"]:
                h2d_by_pid.setdefault(a["pid"], []).extend(a["h2d_iv"])
            all_copy_streams.update(a["copy_streams"])
        total_h2d_ns = sum(union_ns(ivs) for ivs in h2d_by_pid.values())
        total_stall_ns = sum(
            exposed_ns(ivs, merged_compute.get(pid, []))
            for pid, ivs in h2d_by_pid.items()
        )
        h2d_overlap_pct = (
            100.0 * (total_h2d_ns - total_stall_ns) / total_h2d_ns
            if total_h2d_ns > 0 else 0.0
        )
        out[n] = {
            "steps": len(recs),
            "period_ms": med["period"] / 1e6, "busy_ms": med["busy"] / 1e6,
            "in_step_idle_ms": med["in_step_idle"] / 1e6,
            "between_idle_ms": med["between_idle"] / 1e6,
            "busy_pct": busy_pct, "ops": med["ops"], "graphs": med["graphs"],
            "host_ms": med["host"] / 1e6, "launch_api_ms": med["launch_api"] / 1e6,
            "sync_ms": med["sync"] / 1e6,
            "h2d_kv_ms": med["h2d_kv"] / 1e6,
            "d2h_kv_ms": med["d2h_kv"] / 1e6,
            "h2d_exposed_stall_ms": med["h2d_exposed_stall"] / 1e6,
            "h2d_overlap_pct": h2d_overlap_pct,
            "h2d_kv_bytes": med["h2d_bytes"],
            "d2h_kv_bytes": med["d2h_bytes"],
            "copy_streams": len(all_copy_streams),
        }
    return out


def verify_graph_trace_no_recapture(sqlite_path: Path) -> dict:
    """Verify PR 3 symmetric P/D invariants from an nsys SQLite export:

    1. Decode steps emit `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` activity rows (`graph_trace_rows > 0`),
       including decode steps resuming after interleaved non-decode prefill/burst gaps.
    2. Zero CUDA graph recapture/teardown API calls (`cudaGraphInstantiate*`,
       `cudaGraphExecDestroy*`, `cudaStreamBeginCapture*`) occur inside the profiled window.
    """
    db = sqlite3.connect(str(sqlite_path))
    try:
        steps = load_steps(db)
        if not steps:
            raise SystemExit("no 'decode N=<batch>' NVTX ranges found for graph verification")
        corr_pid, corr_bare = attribute_api_calls(db, steps)
        have = tables(db)
        names = (
            dict(db.execute("SELECT id, value FROM StringIds").fetchall())
            if "StringIds" in have else {}
        )
        win_host_start = min(s["start"] for s in steps)
        win_host_end = max(s["end"] for s in steps)
        step_tids = {s["tid"] for s in steps}

        recapture_calls: list[str] = []
        for table in API_TABLES:
            if table not in have:
                continue
            for start, _end, tid, _cid, name_id in db.execute(
                f"SELECT start, end, globalTid, correlationId, nameId FROM {table}"
            ):
                if tid not in step_tids or not (win_host_start <= start <= win_host_end):
                    continue
                api_name = names.get(name_id) or ""
                if api_name.startswith(GRAPH_MUTATION_PREFIXES):
                    recapture_calls.append(api_name)

        graph_trace_per_step = [0] * len(steps)
        total_graph_traces = 0
        if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in have:
            tcols = columns(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
            gpid_expr = "globalPid" if "globalPid" in tcols else "NULL"
            for _s, _e, cid, gpid in db.execute(
                f"SELECT start, end, correlationId, {gpid_expr} FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
            ):
                pid = (gpid >> 24) if gpid is not None else None
                idx = corr_pid.get((pid, cid)) if pid is not None else corr_bare.get(cid)
                if idx is not None:
                    graph_trace_per_step[idx] += 1
                    total_graph_traces += 1
    finally:
        db.close()

    steps_with_graphs = sum(1 for c in graph_trace_per_step if c > 0)
    # Detect non-decode host gaps > 2x median decode host duration (interleaved prefill bursts)
    # and confirm post-gap decode steps still execute captured graphs.
    host_durs = [max(1, s["end"] - s["start"]) for s in steps]
    med_host = statistics.median(host_durs)
    post_gap_decode_steps = 0
    post_gap_graphed_steps = 0
    for idx in range(1, len(steps)):
        gap = steps[idx]["start"] - steps[idx - 1]["end"]
        if gap > 2 * med_host:
            post_gap_decode_steps += 1
            if graph_trace_per_step[idx] > 0:
                post_gap_graphed_steps += 1

    ok = (
        len(recapture_calls) == 0
        and total_graph_traces > 0
        and steps_with_graphs == len(steps)
        and post_gap_graphed_steps == post_gap_decode_steps
    )
    return {
        "ok": ok,
        "decode_steps": len(steps),
        "steps_with_graph_trace": steps_with_graphs,
        "graph_trace_rows": total_graph_traces,
        "recapture_api_calls": recapture_calls,
        "post_burst_decode_resumptions": post_gap_decode_steps,
        "post_burst_graphed_resumptions": post_gap_graphed_steps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", help=".nsys-rep or exported .sqlite")
    ap.add_argument("--json", default=None, help="also write the table here")
    ap.add_argument("--min-kv-bytes", type=int, default=0,
                    help="minimum memcpy byte size counted as KV H2D/D2H traffic (default: 0)")
    ap.add_argument("--kv-stream-id", type=int, default=None,
                    help="optional streamId filter for KV H2D/D2H attribution")
    ap.add_argument("--verify-graphs", action="store_true",
                    help="verify CUPTI_ACTIVITY_KIND_GRAPH_TRACE continuity with zero recaptures")
    args = ap.parse_args()
    sqlite_path = to_sqlite(Path(args.report))
    res = analyze(
        sqlite_path,
        min_kv_bytes=args.min_kv_bytes,
        kv_stream_id=args.kv_stream_id,
    )
    graph_check = verify_graph_trace_no_recapture(sqlite_path) if args.verify_graphs else None
    cols = (
        "steps", "period_ms", "busy_ms", "in_step_idle_ms", "between_idle_ms", "busy_pct",
        "ops", "graphs", "host_ms", "launch_api_ms", "sync_ms",
        "h2d_kv_ms", "d2h_kv_ms", "h2d_exposed_stall_ms", "h2d_overlap_pct",
    )
    print(f"{'N':>5} " + " ".join(f"{c:>20}" if len(c) > 15 else f"{c:>15}" for c in cols))
    for n, r in res.items():
        vals = []
        for c in cols:
            w = 20 if len(c) > 15 else 15
            vals.append(f"{r[c]:>{w}.3f}" if isinstance(r[c], float) else f"{r[c]:>{w}}")
        print(f"{n:>5} " + " ".join(vals))
    if graph_check is not None:
        print(f"graph_trace_verification: ok={graph_check['ok']} "
              f"decode_steps={graph_check['decode_steps']} "
              f"graph_traces={graph_check['graph_trace_rows']} "
              f"recaptures={len(graph_check['recapture_api_calls'])} "
              f"post_burst_resumptions={graph_check['post_burst_graphed_resumptions']}/"
              f"{graph_check['post_burst_decode_resumptions']}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {str(k): v for k, v in res.items()}
        if graph_check is not None:
            payload["_graph_verification"] = graph_check
        Path(args.json).write_text(json.dumps(payload, indent=1))
    if graph_check is not None and not graph_check["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
