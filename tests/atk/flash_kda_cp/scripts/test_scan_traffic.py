# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import pytest

from _kda_cp_plan import build_plan
from scan_traffic import MATRIX_BYTES, check_probe, packets, peer_edges, traffic


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16))
def test_packet_boundaries(width):
    for heads in (1, 3, 15, 16, 17, 31, 32, 33, 64, 96, 127, 128):
        groups = packets(heads, width)
        slots = {}
        covered = []
        for item in groups:
            assert item.sender == item.first
            assert item.first + item.count <= 16
            assert item.ticket > slots.get(item.first, 0)
            slots[item.first] = item.ticket
            covered.extend(item.wave + item.first + k for k in range(item.count))
        assert covered == list(range(heads))
        assert min(x.ticket for x in packets(heads, width, epoch=2)) > max(slots.values())
    assert max(x.ticket for x in packets(128, width, epoch=0xffffff)) <= 0x7fffffff


@pytest.mark.parametrize("senders", (1, 2, 4))
def test_last_wave_uses_available_senders(senders):
    for heads in (2, 17, 19, 29, 32, 64, 96):
        jobs = packets(heads, 1, senders)
        assert len(jobs) == heads
        for item in jobs:
            assert item.sender == item.first % senders
        counts = [sum(x.sender == i for x in jobs) for i in range(senders)]
        assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16))
def test_phase_probe_payload(width):
    plan = build_plan((0, 16 * 8192), reversed(range(16)))
    data = traffic(plan, 96, width, last_wave=True)
    assert sum(x.messages for x in data) == 720 // width
    assert sum(x.summary_bytes for x in data) == 90 << 20
    assert sum(x.shift_bytes for x in data) == 15 * 16 * MATRIX_BYTES
    assert data[-1].send_levels == data[-1].receive_levels == 0
    assert data[-2].send_levels == 0 and data[-2].receive_levels == 4


def test_packed_and_non_power_of_two_chains():
    for world in (2, 3, 4, 7, 16, 33, 64, 127, 128):
        total = 256 * world
        edges = sorted({0, 1, 127, total // 3, 2 * total // 3, total - 1, total})
        plan = build_plan(edges, reversed(range(world)))
        edges = sum(max(0, len(c) - 1 - 2**d) for c in plan.chains for d in range(7))
        shifts = sum(len(c) - 1 for c in plan.chains)
        for width in (1, 2, 4, 8, 16):
            data = traffic(plan, 33, width)
            assert sum(x.messages for x in data) == edges * (32 // width + 1)
            assert sum(x.summary_bytes for x in data) == edges * 33 * 2 * MATRIX_BYTES
            assert sum(x.shift_bytes for x in data) == shifts * 33 * MATRIX_BYTES


@pytest.mark.parametrize("args", ((0, 1), (129, 1), (64, 3), (64, 32), (True, 1), (96, 2, 2),
                                  (96, 1, 3), (32, 1, 1, 0), (32, 1, 0, 0x1000000)))
def test_invalid_packet(args):
    with pytest.raises(ValueError):
        packets(*args)


def test_unimplemented_zigzag_is_rejected():
    with pytest.raises(ValueError):
        traffic(build_plan((0, 4096), range(4), layout="zigzag"), 32, 1)


@pytest.mark.parametrize("defect", ("none", "duplicate", "missing", "ticket", "sent", "received", "width"))
def test_probe_counters(defect):
    # Four ranks, three summary contributors. The last wave has just three
    # heads, carried as a pair and a singleton.
    plan = build_plan((0, 400), range(4))
    samples = [dict(rank=r, worker=w, lane=l, width=2, ticket=17 + w,
                    sent=(2, 1, 0, 0)[r] if not l and w != 1 else 0,
                    received=(0, 1, 2, 0)[r])
               for r in range(4) for w in range(3) for l in (0, 1)]
    if defect == "none":
        check_probe(plan, 19, 2, samples)
        return
    if defect == "duplicate":
        samples.append(samples[0])
    elif defect == "missing":
        samples.pop()
    else:
        samples[0][defect] += 1
    with pytest.raises(ValueError):
        check_probe(plan, 19, 2, samples)


@pytest.mark.parametrize("world", (8, 32, 64, 128))
def test_doubling_and_shift_use_actual_pe_hosts(world):
    hosts = [i // 16 for i in range(world)]
    edges = peer_edges(build_plan((0, world * 4096), range(world)), hosts)
    shifts = [e for e in edges if not e.distance]
    assert len(shifts) == world - 1
    assert sum(e.cross_host for e in shifts) == (world - 1) // 16
    for d in (1, 2, 4, 8, 16, 32, 64):
        sends = [e for e in edges if e.distance == d]
        assert len(sends) == max(0, world - 1 - d)
        assert all(e.target == e.source + d and e.target < world - 1 for e in sends)
        if world >= 32 and d < 16:
            assert sum(e.cross_host for e in sends) == (world // 16 - 1) * d


def test_packed_edges_use_physical_permutation_and_stop_at_boundaries():
    # Two chains spanning [0,1,2] and [2,3,4]. Logical rank 2 both receives
    # the final Shift of the first chain and starts the next one.
    plan = build_plan((0, 250, 500), (2, 0, 4, 1, 3))
    routes = peer_edges(plan, (0, 1, 0, 0, 1))
    assert [(r.source, r.target, r.distance, r.cross_host) for r in routes] == [
        (2, 0, 1, False), (2, 0, 0, False), (0, 4, 0, True),
        (4, 1, 1, False), (4, 1, 0, False), (1, 3, 0, True),
    ]


@pytest.mark.parametrize("topology", ((0,), (0, -1), (0, True)))
def test_peer_edges_reject_invalid_topology(topology):
    with pytest.raises(ValueError):
        peer_edges(build_plan((0, 4096), range(2)), topology)


def test_peer_edges_reject_zigzag():
    with pytest.raises(ValueError):
        peer_edges(build_plan((0, 4096), range(4), layout="zigzag"), (0, 0, 1, 1))
