# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import pytest

from _kda_cp_plan import build_plan
from fused_pipes import FIELDS
from matrix import cases
from scan_roles import partition_roles, report


def test_packed_terminal_ranks_and_tree():
    shape = list(cases("extended"))[35]
    plan = build_plan(shape["cu_seqlens"], reversed(range(32)))
    roles = list(partition_roles(plan, "C3"))
    assert list(partition_roles(plan, "C3-send-first-inout")) == roles
    assert [r for r, role in enumerate(roles) if not role[-1]] == [1, 5, 25, 31]
    assert all(role[-1] == 128 for role in partition_roles(plan, "C2"))
    assert sum(role[-1] for role in partition_roles(plan, "C1-3/4-send-first")) == 24 * 96
    assert all(role[-1] == 0 for role in partition_roles(plan, "C0"))


def test_multiple_segments_and_roundup():
    plan = build_plan([0, 37, 200, 256], (0, 1))
    assert list(partition_roles(plan, "C3")) == [(2, 0, 1, 2), (2, 1, 0, 0)]
    assert list(partition_roles(plan, "C2")) == [(2, 0, 1, 2), (2, 1, 0, 2)]
    with pytest.raises(ValueError):
        list(partition_roles(plan, "C1-5/4"))
    with pytest.raises(ValueError):
        list(partition_roles(build_plan([0, 256], (0, 1), layout="zigzag"), "C3"))


def fixture():
    job = dict(suite="main", index=0, world=2, heads=32, tokens=2048, layout="dense",
               strategy="C3", rounds=2, task_trace="complete", fused_us=13, fused_device_us=9)
    rows = [dict(index=0, rank=r, round=j, duration_us=(99, 10, 12)[j] + 2*r,
                 device_us=(90, 8, 10)[j] - r, **{k:"1" for k in FIELDS})
            for j in range(3) for r in range(2)]
    return job, rows


def test_role_peaks_and_cold_exclusion():
    job, rows = fixture()
    a, b = list(report([job], reversed(rows)))
    assert a["ranks"] == "0" and a["slowest_device_rounds"] == 2 and a["summary_chunks"] == 32
    assert b["ranks"] == "1" and b["slowest_host_rounds"] == 2 and b["summary_chunks"] == 0
    assert a["duration_us"] == 11 and b["device_us"] == 8


@pytest.mark.parametrize("reason", ["duplicate", "absent", "cold", "other", "wrong", "bad_pipe",
                                    "mismatch", "missing_job", "bad_trace", "empty"])
def test_invalid_record(reason):
    job, rows = fixture()
    jobs = [job]
    if reason == "duplicate":
        rows.append(rows[-1])
    elif reason == "absent":
        rows.pop()
    elif reason == "cold":
        rows.pop(0)
    elif reason == "other":
        rows.append(dict(rows[-1], index=1))
    elif reason == "wrong":
        job["index"] = -1
    elif reason == "bad_pipe":
        rows[0]["aiv_scalar_time_us"] = "NaN"
    elif reason == "mismatch":
        job["fused_device_us"] = 12
    elif reason == "missing_job":
        jobs.clear()
    elif reason == "bad_trace":
        job["task_trace"] = "incomplete"
    else:
        jobs.clear()
        rows.clear()
    with pytest.raises(ValueError):
        list(report(jobs, rows))
