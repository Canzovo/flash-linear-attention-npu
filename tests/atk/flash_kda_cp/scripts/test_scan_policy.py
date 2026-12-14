# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Synthetic calibration checks, never published as measurement data."""
import json

import pytest

from _kda_cp_plan import build_plan
from scan_policy import ScanPolicy, choose, signature


def sample(**updates):
    row = dict(C2=[90] * 5, C3=[100] * 5, validated=True, identical=True,
               edges=[0, 512], heads=32, layout="contiguous")
    return {**row, **updates}


@pytest.mark.parametrize("change", [dict(identical=False), dict(validated=False),
                                     dict(C2=[90]*4), dict(C2=[96]*5),
                                     dict(C2=[70]*4+[101]), dict(C2=[0]*5),
                                     dict(C3=[100]*4+[float("inf")])])
def test_reject_unverified_or_slow_tree(change):
    assert choose(sample(**change)) == 1


def test_policy(tmp_path):
    library = tmp_path / "bridge"
    library.write_bytes(b"version1")
    path = tmp_path / "policy.json"
    pes, hosts = (1, 0), (0, 1)
    profile = dict(signature=signature(library, pes, hosts), rows=[sample()])
    path.write_text(json.dumps(profile), encoding="utf-8")
    policy = ScanPolicy(path, library, pes, hosts)
    plan = build_plan((0, 512), pes, hosts_by_pe=hosts)
    assert policy.route(plan, 32) == 2
    assert policy.route(plan, 64) == 1
    with pytest.raises(ValueError):
        policy.route(build_plan((0, 512), (0, 1), hosts_by_pe=hosts), 32)
    assert policy.route(build_plan((0, 128, 512), pes, hosts_by_pe=hosts), 32) == 1
    with pytest.raises(ValueError):
        policy.route(build_plan((0, 512), pes, layout="zigzag"), 32)
    with pytest.raises(ValueError):
        ScanPolicy(path, library, pes, (0, 0))
    with pytest.raises(ValueError):
        ScanPolicy(path, library, (0, 1), hosts)
    library.write_bytes(b"version2")
    with pytest.raises(ValueError):
        ScanPolicy(path, library, pes, hosts)
    assert choose(sample(C2=[98]*10, C3=[100]*10)) == 2
