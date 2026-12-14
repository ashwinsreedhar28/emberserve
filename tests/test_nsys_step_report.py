"""nsys_step_report: GPU ops are charged to the decode step whose host range launched them.

Builds minimal sqlite databases in the shape `nsys export --type sqlite` writes (only the
tables and columns the report reads) and checks the per-step numbers and edge cases by hand.
"""

import sqlite3
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import nsys_step_report as rep  # noqa: E402

MS = 1_000_000  # ns

DEFAULT_NAMES = {
    "cudaGraphLaunch_v10000": 1,
    "cudaLaunchKernel_v7000": 2,
    "cudaMemcpyAsync_v3020": 3,
    "cudaEventSynchronize_v3020": 4,
    "cudaMemcpy_v3020": 5,
    "cuLaunchKernel": 6,
    "cuGraphLaunch": 7,
    "cuStreamSynchronize": 8,
    "cudaMemsetAsync_v3020": 9,
}


def make_db(
    path: Path,
    steps,
    api=(),
    kernels=(),
    memcpy=(),
    memset=(),
    driver=(),
    graph_trace=(),
    text_id=True,
    include_text_col=True,
    include_nvtx=True,
    include_string_ids=True,
    include_runtime=True,
    with_global_pid=False,
    memcpy_extra_cols=(),
):
    db = sqlite3.connect(str(path))
    if include_string_ids:
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(v, k) for k, v in DEFAULT_NAMES.items()])
    if include_nvtx:
        cols = ["start INTEGER", "end INTEGER", "eventType INTEGER", "globalTid INTEGER"]
        if include_text_col:
            cols.append("text TEXT")
        if text_id:
            cols.append("textId INTEGER")
        db.execute(f"CREATE TABLE NVTX_EVENTS ({', '.join(cols)})")
        sid = 100
        for row in steps:
            if len(row) == 4:
                start, end, text, tid = row
                ev_type = 59
            else:
                start, end, text, tid, ev_type = row
            if text_id and include_string_ids:
                db.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, text))
                if include_text_col:
                    db.execute(
                        "INSERT INTO NVTX_EVENTS (start, end, eventType, globalTid, text, textId) "
                        "VALUES (?, ?, ?, ?, NULL, ?)",
                        (start, end, ev_type, tid, sid),
                    )
                else:
                    db.execute(
                        "INSERT INTO NVTX_EVENTS (start, end, eventType, globalTid, textId) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (start, end, ev_type, tid, sid),
                    )
                sid += 1
            else:
                db.execute(
                    "INSERT INTO NVTX_EVENTS (start, end, eventType, globalTid, text) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (start, end, ev_type, tid, text),
                )
    if include_runtime:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, "
                   "correlationId INTEGER, nameId INTEGER)")
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                       [(s, e, tid, cid, DEFAULT_NAMES[n]) for s, e, tid, cid, n in api])
    if driver:
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER (start INTEGER, end INTEGER, globalTid INTEGER, "
                   "correlationId INTEGER, nameId INTEGER)")
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (?, ?, ?, ?, ?)",
                       [(s, e, tid, cid, DEFAULT_NAMES[n]) for s, e, tid, cid, n in driver])

    for tbl, rows in (
        ("CUPTI_ACTIVITY_KIND_KERNEL", kernels),
        ("CUPTI_ACTIVITY_KIND_MEMCPY", memcpy),
        ("CUPTI_ACTIVITY_KIND_MEMSET", memset),
        ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", graph_trace),
    ):
        if tbl in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY") or rows:
            cols_sql = ["start INTEGER", "end INTEGER", "correlationId INTEGER"]
            if with_global_pid:
                cols_sql.append("globalPid INTEGER")
            if tbl == "CUPTI_ACTIVITY_KIND_MEMCPY":
                for col in memcpy_extra_cols:
                    cols_sql.append(f"{col} INTEGER")
            ph = ", ".join("?" for _ in cols_sql)
            db.execute(f"CREATE TABLE {tbl} ({', '.join(cols_sql)})")
            if rows:
                db.executemany(f"INSERT INTO {tbl} VALUES ({ph})", rows)
    db.commit()
    db.close()


@pytest.mark.parametrize("text_id", [True, False])
def test_async_steps_charge_gpu_work_to_the_launching_step(tmp_path, text_id):
    # Three decode steps at N=8 on thread 1, each launching one graph whose two kernels run
    # later. A setup range and a kernel launched outside any decode range must be ignored.
    steps = [(0, 1 * MS, "setup N=8", 1),
             (10 * MS, 11 * MS, "decode N=8", 1),
             (20 * MS, 21 * MS, "decode N=8", 1),
             (30 * MS, 31 * MS, "decode N=8", 1)]
    api = [(int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaGraphLaunch_v10000"),
           (int(20.1 * MS), int(20.2 * MS), 1, 2, "cudaGraphLaunch_v10000"),
           (int(30.1 * MS), int(30.2 * MS), 1, 3, "cudaGraphLaunch_v10000"),
           (int(0.5 * MS), int(0.6 * MS), 1, 9, "cudaLaunchKernel_v7000")]      # setup
    kernels = [  # step 1: 12-16 and 17-20 ms -> busy 7, span 8; step 2: 22-30 (busy 8); step 3: 32-40
        (12 * MS, 16 * MS, 1), (17 * MS, 20 * MS, 1),
        (22 * MS, 30 * MS, 2),
        (32 * MS, 40 * MS, 3),
        (int(0.7 * MS), int(0.8 * MS), 9)]
    db = tmp_path / "run.sqlite"
    make_db(db, steps, api, kernels, text_id=text_id)

    res = rep.analyze(db)

    assert list(res) == [8]
    r = res[8]
    assert r["steps"] == 2                     # the last step has no next start
    # step 1: period 22-12 = 10, busy 7, in-step idle 1, between 22-20 = 2
    # step 2: period 32-22 = 10, busy 8, in-step idle 0, between 32-30 = 2
    assert r["period_ms"] == pytest.approx(10.0)
    assert r["busy_ms"] == pytest.approx(7.5)
    assert r["in_step_idle_ms"] == pytest.approx(0.5)
    assert r["between_idle_ms"] == pytest.approx(2.0)
    assert r["busy_pct"] == pytest.approx(100 * (7 + 8) / 20)
    assert r["graphs"] == 1
    assert r["ops"] == 1.5
    assert r["host_ms"] == pytest.approx(1.0)
    assert r["launch_api_ms"] == pytest.approx(0.1)
    assert r["sync_ms"] == pytest.approx(0.0)


def test_strict_async_overlap_attributes_past_next_host_range(tmp_path):
    # Step 1's GPU work [12, 25] runs strictly through and past step 2's host range [20, 21];
    # step 2's GPU work [25, 35] runs past step 3's host range [30, 31].
    # Also verify launch_api_ms vs sync_ms split (cudaEventSynchronize + blocking cudaMemcpy).
    steps = [(10 * MS, 15 * MS, "decode N=16", 1),
             (20 * MS, 25 * MS, "decode N=16", 1),
             (30 * MS, 35 * MS, "decode N=16", 1)]
    api = [(int(10.1 * MS), int(10.3 * MS), 1, 1, "cudaGraphLaunch_v10000"),
           (int(10.5 * MS), int(14.5 * MS), 1, 10, "cudaEventSynchronize_v3020"),
           (int(20.1 * MS), int(20.3 * MS), 1, 2, "cudaGraphLaunch_v10000"),
           (int(20.5 * MS), int(24.5 * MS), 1, 20, "cudaMemcpy_v3020"),
           (int(30.1 * MS), int(30.3 * MS), 1, 3, "cudaGraphLaunch_v10000")]
    kernels = [(12 * MS, 25 * MS, 1), (25 * MS, 35 * MS, 2), (35 * MS, 45 * MS, 3)]
    db = tmp_path / "strict_async.sqlite"
    make_db(db, steps, api, kernels)

    r = rep.analyze(db)[16]

    assert r["steps"] == 2
    assert r["period_ms"] == pytest.approx(11.5)      # median(13, 10)
    assert r["busy_ms"] == pytest.approx(11.5)        # median(13, 10)
    assert r["in_step_idle_ms"] == pytest.approx(0.0)
    assert r["between_idle_ms"] == pytest.approx(0.0)
    assert r["busy_pct"] == pytest.approx(100.0)
    assert r["launch_api_ms"] == pytest.approx(0.2)
    assert r["sync_ms"] == pytest.approx(4.0)


def test_memcpy_counts_as_gpu_work_and_threads_are_kept_apart(tmp_path):
    # Thread 2 launches a kernel during thread 1's decode range: not charged to it (and
    # warns because an unattributed kernel ran during the decode GPU window).
    steps = [(10 * MS, 11 * MS, "decode N=1", 1), (20 * MS, 21 * MS, "decode N=1", 1)]
    api = [(int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaMemcpyAsync_v3020"),
           (int(10.3 * MS), int(10.4 * MS), 1, 2, "cudaLaunchKernel_v7000"),
           (int(10.5 * MS), int(10.6 * MS), 2, 3, "cudaLaunchKernel_v7000"),
           (int(20.1 * MS), int(20.2 * MS), 1, 4, "cudaLaunchKernel_v7000")]
    kernels = [(11 * MS, 13 * MS, 2), (13 * MS, 19 * MS, 3), (21 * MS, 22 * MS, 4)]
    memcpy = [(int(10.5 * MS), 11 * MS, 1)]
    db = tmp_path / "run.sqlite"
    make_db(db, steps, api, kernels, memcpy)

    with pytest.warns(UserWarning, match="not attributed"):
        r = rep.analyze(db)[1]

    assert r["busy_ms"] == pytest.approx(2.5)          # memcpy 0.5 + kernel 2, thread-2 kernel excluded
    assert r["period_ms"] == pytest.approx(10.5)       # 10.5 -> 21
    assert r["between_idle_ms"] == pytest.approx(8.0)  # 13 -> 21
    assert r["ops"] == 2 and r["graphs"] == 0
    assert r["launch_api_ms"] == pytest.approx(0.2)
    assert r["sync_ms"] == pytest.approx(0.0)


def test_driver_api_launches_and_triton_without_runtime_table(tmp_path):
    # Driver-only DB (e.g. Triton cuLaunchKernel + cuGraphLaunch + cuStreamSynchronize)
    # with CUPTI_ACTIVITY_KIND_RUNTIME absent.
    steps = [(10 * MS, 12 * MS, "decode N=4", 1), (20 * MS, 22 * MS, "decode N=4", 1)]
    driver = [(int(10.1 * MS), int(10.3 * MS), 1, 1, "cuLaunchKernel"),
              (int(10.4 * MS), int(10.5 * MS), 1, 2, "cuGraphLaunch"),
              (int(10.6 * MS), int(11.6 * MS), 1, 3, "cuStreamSynchronize"),
              (int(20.1 * MS), int(20.3 * MS), 1, 4, "cuLaunchKernel")]
    kernels = [(12 * MS, 15 * MS, 1), (15 * MS, 18 * MS, 2), (22 * MS, 25 * MS, 4)]
    db = tmp_path / "driver_only.sqlite"
    make_db(db, steps, driver=driver, kernels=kernels, include_runtime=False)

    r = rep.analyze(db)[4]

    assert r["busy_ms"] == pytest.approx(6.0)
    assert r["period_ms"] == pytest.approx(10.0)
    assert r["between_idle_ms"] == pytest.approx(4.0)
    assert r["ops"] == 2
    assert r["graphs"] == 1
    assert r["launch_api_ms"] == pytest.approx(0.3)
    assert r["sync_ms"] == pytest.approx(1.0)


def test_graph_trace_and_memset_count_as_gpu_ops(tmp_path):
    # Whole-graph trace (--cuda-graph-trace=graph -> CUPTI_ACTIVITY_KIND_GRAPH_TRACE)
    # combined with CUPTI_ACTIVITY_KIND_MEMSET.
    steps = [(10 * MS, 11 * MS, "decode N=32", 1), (20 * MS, 21 * MS, "decode N=32", 1)]
    api = [(int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaMemsetAsync_v3020"),
           (int(10.3 * MS), int(10.4 * MS), 1, 2, "cudaGraphLaunch_v10000"),
           (int(20.1 * MS), int(20.2 * MS), 1, 3, "cudaGraphLaunch_v10000")]
    memset = [(11 * MS, 12 * MS, 1)]
    graph_trace = [(12 * MS, 19 * MS, 2), (21 * MS, 28 * MS, 3)]
    db = tmp_path / "graph_trace.sqlite"
    make_db(db, steps, api=api, memset=memset, graph_trace=graph_trace)

    r = rep.analyze(db)[32]

    assert r["busy_ms"] == pytest.approx(8.0)          # 1 ms memset + 7 ms graph
    assert r["period_ms"] == pytest.approx(10.0)       # 11 -> 21
    assert r["in_step_idle_ms"] == pytest.approx(0.0)
    assert r["between_idle_ms"] == pytest.approx(2.0)  # 19 -> 21
    assert r["busy_pct"] == pytest.approx(80.0)
    assert r["ops"] == 2 and r["graphs"] == 1


def test_intra_and_cross_step_overlapping_intervals_and_zero_period(tmp_path):
    # Intra-step overlap: (10, 16), (14, 20), nested (15, 17) -> union is 10 ms (span 10).
    # Cross-step overlap: step 2 starts at 18 ms (< step 1's end 20 ms) -> period 8 ms,
    # clipped global union over [10, 18] is 8 ms -> busy_pct = 100.0 (never > 100%).
    steps = [(0, 1 * MS, "decode N=8", 1), (8 * MS, 9 * MS, "decode N=8", 1)]
    api = [(100, 200, 1, 1, "cudaLaunchKernel_v7000"),
           (300, 400, 1, 2, "cudaMemcpyAsync_v3020"),
           (8 * MS + 100, 8 * MS + 200, 1, 3, "cudaLaunchKernel_v7000")]
    kernels = [(10 * MS, 16 * MS, 1), (15 * MS, 17 * MS, 1), (18 * MS, 28 * MS, 3)]
    memcpy = [(14 * MS, 20 * MS, 2)]
    db = tmp_path / "overlap.sqlite"
    make_db(db, steps, api=api, kernels=kernels, memcpy=memcpy)

    r = rep.analyze(db)[8]

    assert r["busy_ms"] == pytest.approx(10.0)
    assert r["in_step_idle_ms"] == pytest.approx(0.0)
    assert r["period_ms"] == pytest.approx(8.0)
    assert r["between_idle_ms"] == pytest.approx(0.0)
    assert r["busy_pct"] == pytest.approx(100.0)

    # Identical g0 across two steps: denominator is 0, must not raise ZeroDivisionError.
    db_zero = tmp_path / "zero_period.sqlite"
    make_db(
        db_zero,
        steps=[(0, 1 * MS, "decode N=2", 1), (2 * MS, 3 * MS, "decode N=2", 1)],
        api=[(100, 200, 1, 1, "cudaLaunchKernel_v7000"),
             (2 * MS + 100, 2 * MS + 200, 1, 2, "cudaLaunchKernel_v7000")],
        kernels=[(10 * MS, 15 * MS, 1), (10 * MS, 15 * MS, 2)],
    )
    rz = rep.analyze(db_zero)[2]
    assert rz["period_ms"] == pytest.approx(0.0)
    assert rz["busy_pct"] == pytest.approx(0.0)


def test_zero_op_step_warns_and_does_not_bridge_non_consecutive_steps(tmp_path):
    # Steps 0, 1, [2 has 0 ops], 3, 4 -> pairs must only be (0, 1) and (3, 4), NOT (1, 3).
    steps = [(i * 10 * MS, (i * 10 + 1) * MS, "decode N=8", 1) for i in range(5)]
    api = [(int((i * 10 + 0.1) * MS), int((i * 10 + 0.2) * MS), 1, i + 1, "cudaLaunchKernel_v7000")
           for i in (0, 1, 3, 4)]
    kernels = [((i * 10 + 2) * MS, (i * 10 + 9) * MS, i + 1) for i in (0, 1, 3, 4)]
    db = tmp_path / "zero_op.sqlite"
    make_db(db, steps, api=api, kernels=kernels)

    with pytest.warns(UserWarning, match="no attributed GPU ops"):
        r = rep.analyze(db)[8]

    assert r["steps"] == 2
    assert r["period_ms"] == pytest.approx(10.0)
    assert r["busy_ms"] == pytest.approx(7.0)
    assert r["between_idle_ms"] == pytest.approx(3.0)
    assert r["busy_pct"] == pytest.approx(70.0)


def test_multiprocess_global_pid_isolation(tmp_path):
    # Process 1 (pid=1) and Process 2 (pid=2) both use correlationId=1, 2.
    # Process 2's kernels at different timestamps must not leak into Process 1's steps
    # or trigger an unattributed-ops warning for Process 1.
    tid_p1 = (1 << 24) | 10
    tid_p2 = (2 << 24) | 20
    gpid_p1 = 1 << 24
    gpid_p2 = 2 << 24
    steps = [(10 * MS, 11 * MS, "decode N=8", tid_p1),
             (20 * MS, 21 * MS, "decode N=8", tid_p1)]
    api = [(int(10.1 * MS), int(10.2 * MS), tid_p1, 1, "cudaLaunchKernel_v7000"),
           (int(20.1 * MS), int(20.2 * MS), tid_p1, 2, "cudaLaunchKernel_v7000"),
           (int(10.1 * MS), int(10.2 * MS), tid_p2, 1, "cudaLaunchKernel_v7000")]
    kernels = [
        (12 * MS, 17 * MS, 1, gpid_p1),
        (22 * MS, 27 * MS, 2, gpid_p1),
        (11 * MS, 19 * MS, 1, gpid_p2),   # same correlationId=1, different globalPid
    ]
    db = tmp_path / "multiproc.sqlite"
    make_db(db, steps, api=api, kernels=kernels, with_global_pid=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = rep.analyze(db)[8]

    assert not caught
    assert r["busy_ms"] == pytest.approx(5.0)
    assert r["period_ms"] == pytest.approx(10.0)
    assert r["in_step_idle_ms"] == pytest.approx(0.0)
    assert r["ops"] == 1


def test_missing_tables_and_event_type_and_text_id_only(tmp_path):
    # 1. Missing NVTX_EVENTS table -> clear SystemExit (not sqlite3.OperationalError).
    db_no_nvtx = tmp_path / "no_nvtx.sqlite"
    make_db(db_no_nvtx, [], include_nvtx=False)
    with pytest.raises(SystemExit, match="decode N=<batch>"):
        rep.analyze(db_no_nvtx)

    # 2. Missing StringIds table with inline NVTX text -> succeeds cleanly.
    db_no_str = tmp_path / "no_str.sqlite"
    make_db(
        db_no_str,
        steps=[(10 * MS, 11 * MS, "decode N=1", 1), (20 * MS, 21 * MS, "decode N=1", 1)],
        text_id=False,
        include_string_ids=False,
        include_runtime=False,
    )
    db = sqlite3.connect(str(db_no_str))
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, "
               "correlationId INTEGER, nameId INTEGER)")
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                   [(int(10.1 * MS), int(10.2 * MS), 1, 1, 99),
                    (int(20.1 * MS), int(20.2 * MS), 1, 2, 99)])
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)",
                   [(12 * MS, 15 * MS, 1), (22 * MS, 25 * MS, 2)])
    db.commit()
    db.close()
    r = rep.analyze(db_no_str)[1]
    assert r["busy_ms"] == pytest.approx(3.0) and r["period_ms"] == pytest.approx(10.0)

    # 3. NVTX_EVENTS with textId-only (no text column) + non-push/pop eventType=60 ignored.
    db_tid_only = tmp_path / "tid_only.sqlite"
    make_db(
        db_tid_only,
        steps=[
            (10 * MS, 11 * MS, "decode N=4", 1, 59),
            (15 * MS, 16 * MS, "decode N=4", 1, 60),  # start/end range: filtered out
            (20 * MS, 21 * MS, "decode N=4", 1, 59),
        ],
        api=[(int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaLaunchKernel_v7000"),
             (int(20.1 * MS), int(20.2 * MS), 1, 2, "cudaLaunchKernel_v7000")],
        kernels=[(12 * MS, 16 * MS, 1), (22 * MS, 26 * MS, 2)],
        text_id=True,
        include_text_col=False,
    )
    rt = rep.analyze(db_tid_only)[4]
    assert rt["steps"] == 1 and rt["busy_ms"] == pytest.approx(4.0)


def test_no_decode_ranges_is_a_clear_error(tmp_path):
    db = tmp_path / "run.sqlite"
    make_db(db, [(0, MS, "setup N=1", 1)], [], [])
    with pytest.raises(SystemExit, match="decode N=<batch>"):
        rep.analyze(db)


def test_h2d_100_pct_hidden_overlap_on_copy_stream(tmp_path):
    # Dedicated copy stream (streamId=14) prefetches KV H2D (copyKind=1, 512 KiB) completely
    # underneath active compute (step 1: kernel on stream 7; step 2: cross-step + graph trace).
    tid = (1 << 24) | 10
    gpid = 1 << 24
    steps = [
        (10 * MS, 11 * MS, "decode N=16", tid),
        (20 * MS, 21 * MS, "decode N=16", tid),
        (30 * MS, 31 * MS, "decode N=16", tid),
    ]
    api = [
        (int(10.1 * MS), int(10.2 * MS), tid, 1, "cudaLaunchKernel_v7000"),
        (int(10.2 * MS), int(10.3 * MS), tid, 2, "cudaMemcpyAsync_v3020"),
        (int(20.1 * MS), int(20.2 * MS), tid, 3, "cudaMemcpyAsync_v3020"),
        (int(20.2 * MS), int(20.3 * MS), tid, 4, "cudaGraphLaunch_v10000"),
        (int(30.1 * MS), int(30.2 * MS), tid, 5, "cudaGraphLaunch_v10000"),
    ]
    kernels = [(12 * MS, 20 * MS, 1, gpid)]
    graph_trace = [(21 * MS, 29 * MS, 4, gpid), (31 * MS, 39 * MS, 5, gpid)]
    # Step 1 H2D [13, 17] is inside step 1 kernel [12, 20].
    # Step 2 H2D [18, 20] + [22, 24] overlaps step 1 kernel [18, 20] and step 2 graph [22, 24].
    memcpy = [
        (13 * MS, 17 * MS, 2, gpid, rep.MEMCPY_KIND_HTOD, 524_288, 14),
        (18 * MS, 20 * MS, 3, gpid, rep.MEMCPY_KIND_HTOD, 262_144, 14),
        (22 * MS, 24 * MS, 3, gpid, rep.MEMCPY_KIND_HTOD, 262_144, 14),
    ]
    db = tmp_path / "hidden_h2d.sqlite"
    make_db(
        db, steps, api=api, kernels=kernels, memcpy=memcpy, graph_trace=graph_trace,
        with_global_pid=True, memcpy_extra_cols=("copyKind", "bytes", "streamId"),
    )

    r = rep.analyze(db)[16]

    assert r["steps"] == 2
    assert r["h2d_kv_ms"] == pytest.approx(4.0)
    assert r["d2h_kv_ms"] == pytest.approx(0.0)
    assert r["h2d_exposed_stall_ms"] == pytest.approx(0.0)
    assert r["h2d_overlap_pct"] == pytest.approx(100.0)
    assert r["h2d_kv_bytes"] == 524_288
    assert r["copy_streams"] == 1


def test_h2d_partial_overlap_with_kernels_and_graphs(tmp_path):
    # Step 1: H2D [10, 14] (4 ms), kernel [12, 20] -> 2 ms exposed, 2 ms overlapped.
    # Step 2: H2D [21, 25] (4 ms), graph_trace [22, 29] -> 1 ms exposed, 3 ms overlapped.
    # Aggregate across measured steps 1 & 2: 5 ms of 8 ms H2D overlapped = 62.5%.
    tid = (3 << 24) | 1
    gpid = 3 << 24
    steps = [
        (10 * MS, 11 * MS, "decode N=8", tid),
        (20 * MS, 21 * MS, "decode N=8", tid),
        (30 * MS, 31 * MS, "decode N=8", tid),
    ]
    api = [
        (int(10.1 * MS), int(10.2 * MS), tid, 1, "cudaMemcpyAsync_v3020"),
        (int(10.3 * MS), int(10.4 * MS), tid, 2, "cudaLaunchKernel_v7000"),
        (int(20.1 * MS), int(20.2 * MS), tid, 3, "cudaMemcpyAsync_v3020"),
        (int(20.3 * MS), int(20.4 * MS), tid, 4, "cudaGraphLaunch_v10000"),
        (int(30.1 * MS), int(30.2 * MS), tid, 5, "cudaGraphLaunch_v10000"),
    ]
    kernels = [(12 * MS, 20 * MS, 2, gpid)]
    graph_trace = [(22 * MS, 29 * MS, 4, gpid), (31 * MS, 38 * MS, 5, gpid)]
    memcpy = [
        (10 * MS, 14 * MS, 1, gpid, rep.MEMCPY_KIND_HTOD, 262_144, 21),
        (21 * MS, 25 * MS, 3, gpid, rep.MEMCPY_KIND_HTOD, 262_144, 21),
    ]
    db = tmp_path / "partial_h2d.sqlite"
    make_db(
        db, steps, api=api, kernels=kernels, memcpy=memcpy, graph_trace=graph_trace,
        with_global_pid=True, memcpy_extra_cols=("copyKind", "bytes", "streamId"),
    )

    r = rep.analyze(db)[8]

    assert r["steps"] == 2
    assert r["h2d_kv_ms"] == pytest.approx(4.0)
    assert r["d2h_kv_ms"] == pytest.approx(0.0)
    assert r["h2d_exposed_stall_ms"] == pytest.approx(1.5)  # median(2.0, 1.0)
    assert r["h2d_overlap_pct"] == pytest.approx(62.5)      # (8.0 - 3.0) / 8.0


def test_h2d_serialized_stall_and_memset_does_not_hide_stall(tmp_path):
    # Serialized H2D [11, 14] before kernel [14, 20] on stream 7, with a concurrent memset
    # [11, 13]: memset is not a compute kernel or graph trace, so all 3 ms are exposed stall.
    tid = (1 << 24) | 5
    gpid = 1 << 24
    steps = [
        (10 * MS, 11 * MS, "decode N=4", tid),
        (20 * MS, 21 * MS, "decode N=4", tid),
    ]
    api = [
        (int(10.1 * MS), int(10.2 * MS), tid, 1, "cudaMemcpyAsync_v3020"),
        (int(10.2 * MS), int(10.3 * MS), tid, 2, "cudaMemsetAsync_v3020"),
        (int(10.4 * MS), int(10.5 * MS), tid, 3, "cudaLaunchKernel_v7000"),
        (int(20.1 * MS), int(20.2 * MS), tid, 4, "cudaLaunchKernel_v7000"),
    ]
    memcpy = [(11 * MS, 14 * MS, 1, gpid, rep.MEMCPY_KIND_HTOD, 1_048_576, 7)]
    memset = [(11 * MS, 13 * MS, 2, gpid)]
    kernels = [(14 * MS, 20 * MS, 3, gpid), (22 * MS, 28 * MS, 4, gpid)]
    db = tmp_path / "serial_h2d.sqlite"
    make_db(
        db, steps, api=api, kernels=kernels, memcpy=memcpy, memset=memset,
        with_global_pid=True, memcpy_extra_cols=("copyKind", "bytes", "streamId"),
    )

    r = rep.analyze(db)[4]

    assert r["h2d_kv_ms"] == pytest.approx(3.0)
    assert r["d2h_kv_ms"] == pytest.approx(0.0)
    assert r["h2d_exposed_stall_ms"] == pytest.approx(3.0)
    assert r["h2d_overlap_pct"] == pytest.approx(0.0)


def test_d2h_spill_min_kv_bytes_and_other_pid_isolation(tmp_path):
    # Concurrent D2H eviction spill (copyKind=2), D2D copy (copyKind=8), tiny 64B metadata
    # H2D copy, and another process's kernel running during H2D:
    # - D2H and other-process kernels must not mask Process 1's exposed H2D stall.
    # - D2D must count in busy_ms/ops but not in h2d_kv_ms or d2h_kv_ms.
    # - min_kv_bytes=4096 filters out the 64B metadata H2D copy while keeping KV traffic.
    tid_p1 = (1 << 24) | 1
    tid_p2 = (2 << 24) | 1
    gpid_p1 = 1 << 24
    gpid_p2 = 2 << 24
    steps = [
        (10 * MS, 11 * MS, "decode N=32", tid_p1),
        (20 * MS, 21 * MS, "decode N=32", tid_p1),
    ]
    api = [
        (int(10.05 * MS), int(10.10 * MS), tid_p1, 10, "cudaMemcpyAsync_v3020"),  # 64B meta H2D
        (int(10.15 * MS), int(10.20 * MS), tid_p1, 1, "cudaMemcpyAsync_v3020"),   # 256KiB KV H2D
        (int(10.25 * MS), int(10.30 * MS), tid_p1, 2, "cudaMemcpyAsync_v3020"),   # 512KiB KV D2H
        (int(10.35 * MS), int(10.40 * MS), tid_p1, 3, "cudaMemcpyAsync_v3020"),   # D2D (kind=8)
        (int(10.45 * MS), int(10.50 * MS), tid_p1, 4, "cudaLaunchKernel_v7000"),
        (int(20.10 * MS), int(20.20 * MS), tid_p1, 5, "cudaLaunchKernel_v7000"),
        (int(10.10 * MS), int(10.20 * MS), tid_p2, 1, "cudaLaunchKernel_v7000"),  # other pid
    ]
    memcpy = [
        (int(10.8 * MS), int(10.9 * MS), 10, gpid_p1, rep.MEMCPY_KIND_HTOD, 64, 7),
        (11 * MS, 13 * MS, 1, gpid_p1, rep.MEMCPY_KIND_HTOD, 262_144, 14),
        (11 * MS, int(13.5 * MS), 2, gpid_p1, rep.MEMCPY_KIND_DTOH, 524_288, 15),
        (13 * MS, 14 * MS, 3, gpid_p1, 8, 131_072, 7),  # DTOD = 8
    ]
    kernels = [
        (14 * MS, 19 * MS, 4, gpid_p1),
        (22 * MS, 27 * MS, 5, gpid_p1),
        (11 * MS, 13 * MS, 1, gpid_p2),  # pid 2 active during pid 1's H2D [11, 13]
    ]
    db = tmp_path / "d2h_and_filters.sqlite"
    make_db(
        db, steps, api=api, kernels=kernels, memcpy=memcpy,
        with_global_pid=True, memcpy_extra_cols=("copyKind", "bytes", "streamId"),
    )

    r_all = rep.analyze(db)[32]
    assert r_all["h2d_kv_ms"] == pytest.approx(2.1)
    assert r_all["d2h_kv_ms"] == pytest.approx(2.5)
    assert r_all["h2d_exposed_stall_ms"] == pytest.approx(2.1)
    assert r_all["h2d_overlap_pct"] == pytest.approx(0.0)
    assert r_all["ops"] == 5

    r_kv = rep.analyze(db, min_kv_bytes=4096)[32]
    assert r_kv["h2d_kv_ms"] == pytest.approx(2.0)
    assert r_kv["d2h_kv_ms"] == pytest.approx(2.5)
    assert r_kv["h2d_exposed_stall_ms"] == pytest.approx(2.0)
    assert r_kv["h2d_kv_bytes"] == 262_144
    assert r_kv["d2h_kv_bytes"] == 524_288
    assert r_kv["copy_streams"] == 2
    assert r_kv["ops"] == 5  # filtered metadata copy still counts in overall step ops/busy

    r_s14 = rep.analyze(db, min_kv_bytes=4096, kv_stream_id=14)[32]
    assert r_s14["h2d_kv_ms"] == pytest.approx(2.0)
    assert r_s14["d2h_kv_ms"] == pytest.approx(0.0)


def test_legacy_column_light_memcpy_schema_reports_zero_kv_metrics(tmp_path):
    # Minimal 3-column CUPTI_ACTIVITY_KIND_MEMCPY (start, end, correlationId): no copyKind,
    # bytes, streamId, or globalPid. Must remain backwards-compatible and report 0 KV metrics.
    steps = [(10 * MS, 11 * MS, "decode N=2", 1), (20 * MS, 21 * MS, "decode N=2", 1)]
    api = [
        (int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaMemcpyAsync_v3020"),
        (int(10.3 * MS), int(10.4 * MS), 1, 2, "cudaLaunchKernel_v7000"),
        (int(20.1 * MS), int(20.2 * MS), 1, 3, "cudaLaunchKernel_v7000"),
    ]
    memcpy = [(11 * MS, 13 * MS, 1)]
    kernels = [(12 * MS, 16 * MS, 2), (22 * MS, 26 * MS, 3)]
    db = tmp_path / "legacy_memcpy.sqlite"
    make_db(db, steps, api=api, kernels=kernels, memcpy=memcpy)

    r = rep.analyze(db)[2]

    assert r["busy_ms"] == pytest.approx(5.0)  # union([11, 13], [12, 16])
    assert r["h2d_kv_ms"] == pytest.approx(0.0)
    assert r["d2h_kv_ms"] == pytest.approx(0.0)
    assert r["h2d_exposed_stall_ms"] == pytest.approx(0.0)
    assert r["h2d_overlap_pct"] == pytest.approx(0.0)
    assert r["h2d_kv_bytes"] == 0
    assert r["d2h_kv_bytes"] == 0
    assert r["copy_streams"] == 0


def test_cli_main_writes_json_with_copy_overlap_columns(tmp_path, monkeypatch, capsys):
    tid = (1 << 24) | 2
    gpid = 1 << 24
    db = tmp_path / "cli.sqlite"
    out_json = tmp_path / "cli.json"
    make_db(
        db,
        steps=[(10 * MS, 11 * MS, "decode N=8", tid), (20 * MS, 21 * MS, "decode N=8", tid)],
        api=[
            (int(10.1 * MS), int(10.2 * MS), tid, 1, "cudaMemcpyAsync_v3020"),
            (int(10.2 * MS), int(10.3 * MS), tid, 2, "cudaLaunchKernel_v7000"),
            (int(20.1 * MS), int(20.2 * MS), tid, 3, "cudaLaunchKernel_v7000"),
        ],
        kernels=[(12 * MS, 18 * MS, 2, gpid), (22 * MS, 28 * MS, 3, gpid)],
        memcpy=[(11 * MS, 15 * MS, 1, gpid, rep.MEMCPY_KIND_HTOD, 131_072, 12)],
        with_global_pid=True,
        memcpy_extra_cols=("copyKind", "bytes", "streamId"),
    )
    monkeypatch.setattr(sys, "argv", ["nsys_step_report.py", str(db), "--json", str(out_json)])
    assert rep.main() == 0
    stdout = capsys.readouterr().out
    assert "h2d_exposed_stall_ms" in stdout
    assert "h2d_overlap_pct" in stdout
    import json
    payload = json.loads(out_json.read_text())
    assert payload["8"]["h2d_kv_ms"] == pytest.approx(4.0)
    assert payload["8"]["h2d_exposed_stall_ms"] == pytest.approx(1.0)
    assert payload["8"]["h2d_overlap_pct"] == pytest.approx(75.0)
