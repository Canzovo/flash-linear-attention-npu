# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import pytest

from _kda_cp_plan import build_plan
from scan_links import tree_wave_safe
from tree_work import MATRIX, work


@pytest.mark.parametrize("hosts", [1, 2, 4, 8])
@pytest.mark.parametrize("heads", [1, 17, 32, 64, 96])
def test_tree_work(hosts, heads):
    cp = hosts * 16
    plan = build_plan((0, cp*128), range(cp), hosts_by_pe=tuple(i//16 for i in range(cp)))
    fixed, copied, retained = [work(plan, heads, mode) for mode in ("fixed", "copy", "retain")]
    extra = sum(hosts - (1 << d) for d in range(hosts.bit_length()-1))
    for rows in (fixed, copied, retained):
        assert sum(r.local_merges for r in rows) == heads * hosts * 15
        assert sum(r.root_merges for r in rows) == heads * extra
        assert sum(r.products for r in rows) == heads * (hosts * 45 + 2 * extra)
        assert sum(r.roots for r in rows) == hosts * heads
        assert sum(r.send_bytes for r in rows) == heads * MATRIX * (hosts * 45 + 2 * extra + hosts - 1)
        assert max(r.peak_worker_products for r in rows) <= (12 + 2 * (hosts.bit_length()-1)) * ((heads+15)//16)
    assert max(r.roots for r in fixed) == heads
    assert max(r.roots for r in retained) == (heads+15)//16
    assert all(r.local_copy_bytes == 0 for r in fixed + retained)
    assert sum(r.local_copy_bytes for r in copied) > 0
    if heads % 16 == 0:
        assert len({r.local_merges for r in retained}) == 1
        assert sum(r.local_copy_bytes for r in copied) == heads * hosts * 15 * MATRIX


def test_packed_runs():
    plan = build_plan((0, 51, 203, 799, 900), tuple(reversed(range(9))),
                      hosts_by_pe=(0, 0, 0, 1, 1, 1, 1, 2, 2))
    totals = []
    for mode in ("fixed", "copy", "retain", "wave"):
        rows = work(plan, 23, mode)
        totals.append((sum(r.products for r in rows), sum(r.receive_bytes for r in rows)))
    assert len(set(totals)) == 1


@pytest.mark.parametrize("heads,mode", [(True, "fixed"), (0, "copy"), (129, "retain"), (32, "other")])
def test_reject_tree_config(heads, mode):
    with pytest.raises(ValueError):
        work(build_plan((0, 256), range(2)), heads, mode)


@pytest.mark.parametrize("heads", [32, 64, 96])
def test_across_waves(heads):
    cp = 64
    hosts = tuple(i // 16 for i in range(cp))
    for ranks in (tuple(range(cp)), tuple(reversed(range(cp)))):
        plan = build_plan((0, cp*8192), ranks, hosts_by_pe=hosts)
        assert tree_wave_safe(plan)
        base, wave = (work(plan, heads, m) for m in ("retain", "wave"))
        assert sum(r.products for r in base) == sum(r.products for r in wave)
        assert sum(r.send_bytes for r in base) == sum(r.send_bytes for r in wave)
        assert max(r.peak_worker_products for r in wave) < max(r.peak_worker_products for r in base)
        assert [r.products for r in base] == [r.products for r in wave]


def test_shared_communicating_rank():
    plan = build_plan((0, 150, 400), range(4), hosts_by_pe=(0,)*4)
    assert not tree_wave_safe(plan)
    assert work(plan, 64, "wave") == work(plan, 64, "retain")
    plan = build_plan((0, 20, 390, 400), range(4), hosts_by_pe=(0,)*4)
    assert tree_wave_safe(plan)
    assert not tree_wave_safe(build_plan((0, 400), range(4), layout="zigzag"))


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
@pytest.mark.parametrize("size", [16, 32, 64, 128])
def test_variable_depth_traffic(size, levels):
    plan = build_plan((0, 128*size), range(size), hosts_by_pe=tuple(x//16 for x in range(size)))
    parts = size >> levels
    extra = sum(parts - (1 << i) for i in range(parts.bit_length()-1))
    rows = work(plan, 32, "fixed", levels=levels)
    assert sum(r.roots for r in rows) == parts * 32
    assert sum(r.local_merges for r in rows) == (size - parts) * 32
    assert sum(r.root_merges for r in rows) == extra * 32
    assert sum(r.send_bytes for r in rows) == (3*(size-parts) + 2*extra + parts-1)*32*MATRIX
    assert sum(r.products for r in rows) == (3*(size-parts) + 2*extra)*32
