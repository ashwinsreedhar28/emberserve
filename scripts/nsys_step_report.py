"""Host vs GPU time per decode step, from an Nsight Systems capture of profile_step.py --nsys.

    python scripts/nsys_step_report.py results/nsys/RUN.nsys-rep [--json results/nsys/RUN.json]

Takes a .nsys-rep (exported to .sqlite next to it with `nsys export`, which needs nsys on
PATH) or an already exported .sqlite. Every GPU op (kernel, memcpy, memset) is tied to the
CUDA API call that launched it (correlationId; kernels replayed from a CUDA graph carry the
cudaGraphLaunch's id when captured with --cuda-graph-trace=node), and that call to the
enclosing "decode N=<batch>" NVTX range on the same thread. So each step's GPU work is
the work its host step launched, wherever it ran on the GPU timeline (async scheduling
launches step N+1 before step N finishes).

Per batch size, medians over the measured steps:

    period_ms     GPU start of this step to GPU start of the next: the step time the GPU sees
    busy_ms       union of this step's GPU op intervals: GPU actually working
    in_step_idle  first op start to last op end, minus busy: bubbles between this step's
                  own kernels (launch-bound when graphs are off)
    between_idle  last op end to the next step's first op start: the GPU waiting for the
                  host to launch the next step (host-bound)
    busy_pct      busy / period
    ops, graphs   GPU ops and cudaGraphLaunch calls per step
    host_ms       NVTX range duration: the host's time inside engine.step()
    api_ms        CUDA API time inside the step (launch calls, copies, syncs, graph launches)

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
from pathlib import Path

STEP_RE = re.compile(r"^decode N=(\d+)$")
GPU_OP_TABLES = ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")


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
    has_text_id = "textId" in columns(db, "NVTX_EVENTS")
    name = ("COALESCE(e.text, s.value)" if has_text_id else "e.text")
    join = "LEFT JOIN StringIds s ON s.id = e.textId" if has_text_id else ""
    rows = db.execute(f"SELECT e.start, e.end, e.globalTid, {name} FROM NVTX_EVENTS e {join} "
                      "WHERE e.end IS NOT NULL").fetchall()
    steps = []
    for start, end, tid, text in rows:
        m = STEP_RE.match(text or "")
        if m:
            steps.append({"n": int(m.group(1)), "start": start, "end": end, "tid": tid})
    steps.sort(key=lambda s: s["start"])
    return steps


def attribute_api_calls(db: sqlite3.Connection, steps: list[dict]) -> dict[int, int]:
    """correlationId -> index into steps, for API calls made inside a decode range."""
    by_tid: dict[int, list[int]] = {}
    for i, s in enumerate(steps):
        by_tid.setdefault(s["tid"], []).append(i)
    starts = {tid: [steps[i]["start"] for i in idx] for tid, idx in by_tid.items()}
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
    corr: dict[int, int] = {}
    for st in steps:
        st.update(api_ns=0, graphs=0)
    have = tables(db)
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
            corr[cid] = i
            st["api_ns"] += end - start
            if (names.get(name_id) or "").startswith(("cudaGraphLaunch", "cuGraphLaunch")):
                st["graphs"] += 1
    return corr


def union_ns(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def analyze(sqlite_path: Path) -> dict:
    db = sqlite3.connect(str(sqlite_path))
    steps = load_steps(db)
    if not steps:
        raise SystemExit("no 'decode N=<batch>' NVTX ranges: was profile_step.py run with --nsys "
                         "and nsys with --trace=cuda,nvtx?")
    corr = attribute_api_calls(db, steps)
    ops: dict[int, list[tuple[int, int]]] = {}
    have = tables(db)
    for table in GPU_OP_TABLES:
        if table not in have:
            continue
        for start, end, cid in db.execute(f"SELECT start, end, correlationId FROM {table}"):
            i = corr.get(cid)
            if i is not None:
                ops.setdefault(i, []).append((start, end))
    per_n: dict[int, list[dict]] = {}
    for i, st in enumerate(steps):
        iv = ops.get(i)
        if not iv:
            continue
        g0, g1 = min(s for s, _ in iv), max(e for _, e in iv)
        per_n.setdefault(st["n"], []).append({
            "g0": g0, "g1": g1, "busy": union_ns(iv), "ops": len(iv), "graphs": st["graphs"],
            "host": st["end"] - st["start"], "api": st["api_ns"]})
    out = {}
    for n, rows in sorted(per_n.items()):
        rows.sort(key=lambda r: r["g0"])
        recs = []
        for a, b in itertools.pairwise(rows):   # the last step has no next start: no period
            recs.append({"period": b["g0"] - a["g0"], "busy": a["busy"],
                         "in_step_idle": (a["g1"] - a["g0"]) - a["busy"],
                         "between_idle": max(0, b["g0"] - a["g1"]),
                         "ops": a["ops"], "graphs": a["graphs"], "host": a["host"], "api": a["api"]})
        if not recs:
            continue
        med = {k: statistics.median(r[k] for r in recs) for k in recs[0]}
        busy_pct = 100.0 * sum(r["busy"] for r in recs) / sum(r["period"] for r in recs)
        out[n] = {"steps": len(recs),
                  "period_ms": med["period"] / 1e6, "busy_ms": med["busy"] / 1e6,
                  "in_step_idle_ms": med["in_step_idle"] / 1e6,
                  "between_idle_ms": med["between_idle"] / 1e6,
                  "busy_pct": busy_pct, "ops": med["ops"], "graphs": med["graphs"],
                  "host_ms": med["host"] / 1e6, "api_ms": med["api"] / 1e6}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report", help=".nsys-rep or exported .sqlite")
    ap.add_argument("--json", default=None, help="also write the table here")
    args = ap.parse_args()
    res = analyze(to_sqlite(Path(args.report)))
    cols = ("steps", "period_ms", "busy_ms", "in_step_idle_ms", "between_idle_ms", "busy_pct",
            "ops", "graphs", "host_ms", "api_ms")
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
