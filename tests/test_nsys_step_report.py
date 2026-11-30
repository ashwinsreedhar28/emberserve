"""nsys_step_report: GPU ops are charged to the decode step whose host range launched them.

Builds a minimal sqlite in the shape `nsys export --type sqlite` writes (only the tables
and columns the report reads) and checks the per-step numbers by hand.
"""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import nsys_step_report as rep  # noqa: E402

MS = 1_000_000  # ns


def make_db(path: Path, steps, api, kernels, memcpy=(), text_id=True):
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, text TEXT, "
               "globalTid INTEGER" + (", textId INTEGER" if text_id else "") + ")")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, "
               "correlationId INTEGER, nameId INTEGER)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, correlationId INTEGER)")
    db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, correlationId INTEGER)")
    names = {"cudaGraphLaunch_v10000": 1, "cudaLaunchKernel_v7000": 2, "cudaMemcpyAsync_v3020": 3}
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(v, k) for k, v in names.items()])
    sid = 100
    for start, end, text, tid in steps:
        if text_id:     # registered string: text NULL, textId -> StringIds
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, text))
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, NULL, ?, ?)", (start, end, tid, sid))
            sid += 1
        else:
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?)", (start, end, text, tid))
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)",
                   [(s, e, tid, cid, names[n]) for s, e, tid, cid, n in api])
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?)", kernels)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?)", memcpy)
    db.commit()
    db.close()


@pytest.mark.parametrize("text_id", [True, False])
def test_async_steps_charge_gpu_work_to_the_launching_step(tmp_path, text_id):
    # Three decode steps at N=8 on thread 1, each launching one graph whose two kernels run
    # later (async scheduling: step k's GPU work overlaps step k+1's host range). A setup
    # range and a kernel launched outside any decode range must be ignored.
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
    assert r["api_ms"] == pytest.approx(0.1)


def test_memcpy_counts_as_gpu_work_and_threads_are_kept_apart(tmp_path):
    # Thread 2 launches a kernel during thread 1's decode range: not charged to it.
    steps = [(10 * MS, 11 * MS, "decode N=1", 1), (20 * MS, 21 * MS, "decode N=1", 1)]
    api = [(int(10.1 * MS), int(10.2 * MS), 1, 1, "cudaMemcpyAsync_v3020"),
           (int(10.3 * MS), int(10.4 * MS), 1, 2, "cudaLaunchKernel_v7000"),
           (int(10.5 * MS), int(10.6 * MS), 2, 3, "cudaLaunchKernel_v7000"),
           (int(20.1 * MS), int(20.2 * MS), 1, 4, "cudaLaunchKernel_v7000")]
    kernels = [(11 * MS, 13 * MS, 2), (13 * MS, 19 * MS, 3), (21 * MS, 22 * MS, 4)]
    memcpy = [(int(10.5 * MS), 11 * MS, 1)]
    db = tmp_path / "run.sqlite"
    make_db(db, steps, api, kernels, memcpy)

    r = rep.analyze(db)[1]

    assert r["busy_ms"] == pytest.approx(2.5)          # memcpy 0.5 + kernel 2, thread-2 kernel excluded
    assert r["period_ms"] == pytest.approx(10.5)       # 10.5 -> 21
    assert r["between_idle_ms"] == pytest.approx(8.0)  # 13 -> 21
    assert r["ops"] == 2 and r["graphs"] == 0


def test_no_decode_ranges_is_a_clear_error(tmp_path):
    db = tmp_path / "run.sqlite"
    make_db(db, [(0, MS, "setup N=1", 1)], [], [])
    with pytest.raises(SystemExit, match="decode N=<batch>"):
        rep.analyze(db)
