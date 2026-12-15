# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Offline safety gates for the shared C1/C2/C3 development bridge."""
import json

import pytest

from _kda_cp_plan import build_plan
from family_calibrate import read_switch
from scan_policy import ScanPolicy, choose_family, signature


def row():
    return dict(C3=[100]*5, C2=dict(times=[96]*5, validated=True, identical=True),
                C1_0=dict(times=[94]*5, validated=True, identical=True),
                edges=[0, 1024], heads=32, layout="contiguous")


@pytest.mark.parametrize("change", [dict(identical=False), dict(validated=False),
                                     dict(times=[90]*4), dict(times=[96]*5),
                                     dict(times=[80]*4+[101]), dict(times=[0]*5),
                                     dict(times=[90]*4+[float("nan")]),
                                     dict(times=[True]*5), dict(times=[])])
def test_reject_unverified_cut(change):
    options = row()
    options["C1_0"].update(change)
    assert choose_family(options) == 1


def test_threshold_and_ties():
    options = row()
    assert choose_family(options) == 3
    options["C2"]["times"] = [94]*5
    assert choose_family(options) == 2
    options["C2"]["times"] = [91]*5
    assert choose_family(options) == 2
    options["C3"] = [100]*10
    options["C1_0"]["times"] = [98]*10
    assert choose_family(options) == 3
    options["C1_0"]["times"] = [98.001]*10
    assert choose_family(options) == 1


def test_session_and_cache_misses(tmp_path):
    library = tmp_path/"lib"
    library.write_bytes(b"only-for-unit-tests")
    path = tmp_path/"profile"
    pes, hosts = (0, 1), (0, 0)
    data = dict(signature=signature(library, pes, hosts, family=True), rows=[row()])
    path.write_text(json.dumps(data), encoding="utf-8")
    policy = ScanPolicy(path, library, pes, hosts)
    plan = build_plan((0, 1024), pes, hosts_by_pe=hosts)
    assert policy.family and policy.route(plan, 32) == 3
    assert policy.route(plan, 64) == 1
    assert policy.route(build_plan((0, 512, 1024), pes, hosts_by_pe=hosts), 32) == 1
    with pytest.raises(ValueError):
        ScanPolicy(path, library, pes, (0, 1))
    with pytest.raises(ValueError):
        policy.route(build_plan((0, 1024), pes, layout="zigzag"), 32)
    data["rows"].append(row())
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        ScanPolicy(path, library, pes, hosts)


@pytest.mark.parametrize("error", ["missing", "duplicate", "rank", "mismatch", "bad_hash", "invalid_gate", None])
def test_mixed_session(tmp_path, error):
    shape = dict(heads=32, tokens=2048, layout="dense")
    for rank in range(2):
        (tmp_path/f"rank{rank}").write_text(f"validated {rank}\n", encoding="utf-8")
        rows = [dict(**shape, world=2, rank=rank, gate=gate,
                     **{k: "aa"*32 for k in ("inputs", "C3", "C2", "C1_0", "C1_1", "C1_2", "C1_3")})
                for gate in ("G0", "G6")]
        if rank and error:
            if error == "missing":
                rows.pop()
            elif error == "duplicate":
                rows.append(rows[0])
            elif error == "rank":
                rows[1]["rank"] = 0
            elif error == "mismatch":
                rows[0]["tokens"] = 4096
            elif error == "bad_hash":
                rows[0]["C1_0"] = "bad"
            else:
                rows[0]["gate"] = "G8"
        (tmp_path/f"switch-{rank}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    if error:
        with pytest.raises(ValueError):
            read_switch(tmp_path, {0: shape}, 2)
    else:
        assert len(read_switch(tmp_path, {0: shape}, 2)) == 4
