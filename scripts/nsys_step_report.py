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

    period_ms     GPU start of this step to GPU start of the next: the step time the GPU sees
    busy_ms       union of this step's GPU op intervals: GPU actually working
    in_step_idle  first op start to last op end, minus busy: bubbles between this step's
                  own ops (launch-bound when graphs are off, plus any mid-step host prep)
    between_idle  last op end to the next step's first op start: the GPU waiting for the
                  host to launch the next step (host-bound)
    busy_pct      global union of GPU busy time over the measured window / window duration
    ops, graphs   GPU ops and cudaGraphLaunch calls per step
    host_ms       NVTX range duration: the host's time inside engine.step()
    launch_api_ms non-blocking CUDA API time inside the step (launches, async copies, graphs)
    sync_ms       blocking CUDA API time inside the step (Synchronize calls, sync copies)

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
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
NVTX_EVENT_PUSH_POP = 59
UNATTRIBUTED_WARN_FRAC = 0.05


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


def union_ns(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def clipped_union_ns(intervals: list[tuple[int, int]],
                     windows: list[tuple[int, int]]) -> int:
    clipped = []
    for w0, w1 in windows:
        if w1 <= w0:
            continue
        for s, e in intervals:
            if e > w0 and s < w1:
                clipped.append((max(s, w0), min(e, w1)))
    return union_ns(clipped)


def analyze(sqlite_path: Path) -> dict:
    db = sqlite3.connect(str(sqlite_path))
    try:
        steps = load_steps(db)
        if not steps:
            raise SystemExit("no 'decode N=<batch>' NVTX ranges: was profile_step.py run with --nsys "
                             "and nsys with --trace=cuda,nvtx?")
        corr_pid, corr_bare = attribute_api_calls(db, steps)
        step_pids = {st["tid"] >> 24 for st in steps}
        ops: dict[int, list[tuple[int, int]]] = {}
        unattributed: list[tuple[int, int]] = []
        have = tables(db)
        for table in GPU_OP_TABLES:
            if table not in have:
                continue
            has_gpid = "globalPid" in columns(db, table)
            q = (f"SELECT start, end, correlationId, globalPid FROM {table}" if has_gpid
                 else f"SELECT start, end, correlationId, NULL FROM {table}")
            for start, end, cid, gpid in db.execute(q):
                i = corr_pid.get((gpid >> 24, cid)) if gpid is not None else corr_bare.get(cid)
                if i is not None:
                    ops.setdefault(i, []).append((start, end))
                elif gpid is None or (gpid >> 24) in step_pids:
                    unattributed.append((start, end))
    finally:
        db.close()

    per_n: dict[int, list[dict]] = {}
    empty_steps: dict[int, int] = {}
    for i, st in enumerate(steps):
        iv = ops.get(i)
        if not iv:
            empty_steps[st["n"]] = empty_steps.get(st["n"], 0) + 1
            continue
        g0, g1 = min(s for s, _ in iv), max(e for _, e in iv)
        per_n.setdefault(st["n"], []).append({
            "step_idx": i, "iv": iv, "g0": g0, "g1": g1, "busy": union_ns(iv),
            "ops": len(iv), "graphs": st["graphs"], "host": st["end"] - st["start"],
            "launch_api": st["launch_api_ns"], "sync": st["sync_ns"]})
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
                "launch_api": a["launch_api"], "sync": a["sync"]})
        if not recs:
            continue
        med = {k: statistics.median(r[k] for r in recs) for k in recs[0]}
        pair_spans = [(a["g0"], b["g0"]) for a, b in pairs]
        denom = union_ns(pair_spans)
        all_iv = [iv for r in rows for iv in r["iv"]]
        busy_pct = (100.0 * clipped_union_ns(all_iv, pair_spans) / denom) if denom > 0 else 0.0
        out[n] = {
            "steps": len(recs),
            "period_ms": med["period"] / 1e6, "busy_ms": med["busy"] / 1e6,
            "in_step_idle_ms": med["in_step_idle"] / 1e6,
            "between_idle_ms": med["between_idle"] / 1e6,
            "busy_pct": busy_pct, "ops": med["ops"], "graphs": med["graphs"],
            "host_ms": med["host"] / 1e6, "launch_api_ms": med["launch_api"] / 1e6,
            "sync_ms": med["sync"] / 1e6}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", help=".nsys-rep or exported .sqlite")
    ap.add_argument("--json", default=None, help="also write the table here")
    args = ap.parse_args()
    res = analyze(to_sqlite(Path(args.report)))
    cols = ("steps", "period_ms", "busy_ms", "in_step_idle_ms", "between_idle_ms", "busy_pct",
            "ops", "graphs", "host_ms", "launch_api_ms", "sync_ms")
    print(f"{'N':>5} " + " ".join(f"{c:>15}" for c in cols))
    for n, r in res.items():
        print(f"{n:>5} " + " ".join(f"{r[c]:>15.3f}" if isinstance(r[c], float) else f"{r[c]:>15}"
                                    for c in cols))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
