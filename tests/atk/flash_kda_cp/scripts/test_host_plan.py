# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Cross-check the C++ Host dispatch and every descriptor without CANN or a device."""
import ctypes as ct
import math
from pathlib import Path
import subprocess

import pytest

from _kda_cp_plan import build_plan
from direct_policy import DirectPolicy, ScanComparison
from direct_wave import project
from schedule import project_scan
from matrix import cases
from scan_links import cut_order, scan_links

HERE = Path(__file__).resolve().parent
HOST = HERE.parents[3] / "fla/ops/ascendc/cp/flash_kda_cp/op_host"
CAL = HERE / "calibration"


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("host")
    shim = tmp / "test.cpp"
    shim.write_text("""
#include "plan.h"
#include <algorithm>
using namespace FlashKdaCp::Host;
extern "C" int compute(int size, int rank, int *pe, int *nodes, int heads, int tokens,
                       int count, int64_t *edges, int *out)
{
    Plan plan;
    if (!BuildPlan({size, rank, pe, nodes}, {heads, tokens, count, edges}, plan)) return 0;
    out[0] = plan.route;
    out[1] = plan.localFirst;
    out[2] = plan.longest;
    out[3] = plan.words;
    std::copy_n(plan.meta, plan.words, out + 4);
    out[4 + plan.words] = plan.pipeline;
    return plan.primary;
}
""", encoding="utf-8")
    lib = tmp / "plan.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                    "-I", HOST, HOST / "plan.cpp", shim, "-o", lib], check=True)
    compute = ct.CDLL(str(lib)).compute
    i32 = ct.c_int32
    ptr = ct.POINTER(i32)
    compute.argtypes = [i32, i32, ptr, ptr, i32, i32, i32, ct.POINTER(ct.c_int64), ptr]

    def invoke(pe, nodes, heads, tokens, edges, rank=0, *, full=False):
        world = len(pe)
        out = (i32 * (5 + 323 + 64 * 14))()
        primary = compute(world, rank, (i32 * world)(*pe), (i32 * world)(*nodes), heads, tokens,
                          len(edges), (ct.c_int64 * len(edges))(*edges), out)
        if not primary:
            return None
        pipeline = bool(out[4 + out[3]])
        if full:
            return out[0], bool(out[1]), primary, pipeline, out[2], out[4:4 + out[3]]
        if out[0] != 1 or len(set(nodes)) == 1:
            assert primary == expected_primary(world, heads, tokens, out[0])
            assert not pipeline
        return out[0], bool(out[1]), out[2], out[4:4 + out[3]]

    return invoke


@pytest.fixture(scope="module")
def reference():
    # The previous Python policy and calibration are a test oracle only.
    policy = DirectPolicy(CAL / "a3_direct.csv", CAL / "a3_stream.csv", CAL / "a3_columns.csv")
    scan = ScanComparison(CAL / "a3_scan_e4a.csv")

    def select(plan, heads, nodes, tokens):
        ranks = plan.rank_to_pe
        scores = {}

        def offer(mode, local, elapsed, delta=0.0):
            for main, ratio in relative_costs(len(ranks), heads, tokens, mode).items():
                key = mode, local, main, delta < 0
                scores[key] = elapsed * (1 + ratio) + math.ceil(heads / main) * min(delta, 0)

        if len(set(nodes)) == 1:
            for route in policy.options(plan, heads, dynamic=True):
                offer(4 if route.paired else 3, route.local_first, route.end_us)
            cost, delay = policy.costs[2]
            links = dict.fromkeys(zip(ranks, ranks[1:]), delay)
            streamed = project(plan, heads, cost, links, stream=policy.stream, helpers=8)
            offer(5, False, 1.04807606 * max(streamed.end_us))
            if all((seg.stop - seg.start) % 128 == 0 for p in plan.partitions for seg in p.segments):
                offer(6, False, max(project(plan, heads, policy.columns, links, cache_tiles=160).end_us))

        hidden = 0
        for chain in plan.chains:
            if len(chain) < 3:
                continue
            leaf = chain[-2]
            host = nodes[ranks[leaf.rank]]
            levels = (len(chain) - 2).bit_length()
            remote = sum(nodes[ranks[chain[-2 - 2**j].rank]] != host for j in range(levels))
            hidden = max(hidden, min(leaf.chunks * scan.cost.finish, remote * 8.37025))
        offer(1, False, max(project_scan(plan, heads, "C3", scan.cost, scan)), 1.16 - hidden)
        return min(scores, key=scores.get)

    return select


def descriptor(plan, rank, heads, tokens, mode, local):
    part = plan.partitions[rank]
    order = cut_order(plan, rank, mode != 1, require_incoming=mode == 1, local_first=local)
    data = [tokens, heads, len(order)]
    for i in order:
        seg = part.segments[i]
        chain = plan.chains[seg.seq]
        j = seg.slot - chain[0].slot
        data.extend([seg.local_start, part.cu_seqlens[i + 1],
                     plan.rank_to_pe[chain[j - 1].rank] if j else -1,
                     plan.rank_to_pe[chain[j + 1].rank] if j + 1 < len(chain) else -1,
                     int(i >= part.front_num_seqs)])
    data.extend([0] * (323 - len(data)))
    data.extend(scan_links(plan, rank, order=order) if mode == 1 else [0] * len(order))
    return data


@pytest.mark.parametrize("case", [c for suite in ("main", "extended") for c in cases(suite)])
def test_matrix(planner, reference, case):
    world, heads, tokens = case["cp"], case["heads"], case["tokens"]
    pe = list(range(world))
    nodes = [i // 16 for i in pe]
    edges = case["cu_seqlens"]
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    mode, local, main, pipeline = reference(plan, heads, nodes, tokens)
    for rank, part in enumerate(plan.partitions):
        longest = max(s.stop - s.start for s in part.segments)
        assert planner(pe, nodes, heads, tokens, edges, rank, full=True) == (
            mode, local, main, pipeline, longest, descriptor(plan, rank, heads, tokens, mode, local))


@pytest.mark.parametrize("nodes", [[0, 0, 0], [0, 1, 0]])
def test_permuted_pe_partial_chunks(planner, nodes):
    pe = [1, 2, 0]
    edges = [0, 17, 1027, 3075]
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    chosen = set()
    for rank in range(3):
        mode, local, _, data = planner(pe, nodes, 32, 1025, edges, rank)
        assert mode in ((1,) if len(set(nodes)) > 1 else (1, 3, 5))
        assert data == descriptor(plan, rank, 32, 1025, mode, local)
        chosen.add((mode, local))
    assert len(chosen) == 1


def test_invalid_inputs(planner):
    assert planner([0, 0], [0, 0], 32, 64, [0, 128]) is None
    assert planner([0, 1], [0, -1], 32, 64, [0, 128]) is None
    assert planner([0, 1], [0, 0], 32, 64, [0, 128], 2) is None
    assert planner([0, 1], [0, 0], 32, 65, range(131)) is None
    assert planner([0, 1], [0, 0], 32, 65, [*range(66), 130]) is None
    for edges in ([], [1, 128], [0, 60, 60, 128], [0, 129], [0, 127], [0, 7, -1, 128]):
        assert planner([0, 1], [0, 0], 32, 64, edges) is None
    assert planner([0, 1], [0, 0], 32, 64, range(129)) is not None


def relative_costs(cp, heads, tokens, mode):
    # Use the device integer task budget as a reference for the amount
    # of suffix work exposed when resident kernels run without helpers.
    pair = mode == 4
    width = 2 if pair else 1
    costs = {}
    if (not pair or heads % 32 == 0) and (mode != 6 or heads % 16 == 0):
        costs[16] = 0.0
    for main, bias, wave, depth, block in (
        (20, 0.150231260399, 0.81372222337, -0.006975316017, 0.083725709136),
        (24, 0.287935410862, 0.906756196747, -0.002978632104, -2.54372585515),
    ):
        if mode == 5 or (main == 20 and (mode == 6 or (pair and heads % 40))):
            continue
        change = math.ceil(heads / (width * main)) / math.ceil(heads / (width * 16)) - 1
        costs[main] = bias + wave * change + depth * math.log2(cp) + block * 64 / tokens
        if mode in (4, 6) and main == 24:
            prep, finish = (707, 169) if pair else (631, 235)
            units = (tokens // 128 * (prep + finish) - 775) // (3 * prep + finish)
            tail = 128 * max(units, 0) if tokens % 128 == 0 else 0
            costs[main] += (0.110802511819 * tail / width + 0.038402159939 * math.log2(cp) * tokens) / 8192
    return {main: cost for main, cost in costs.items() if cost > -1}


def expected_primary(cp, heads, tokens, mode):
    costs = relative_costs(cp, heads, tokens, mode)
    return min(costs, key=costs.get)


@pytest.mark.parametrize("heads", [24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128])
def test_mix_waves(planner, heads):
    for cp in (2, 5, 8, 16, 32, 64, 128):
        pe = list(reversed(range(cp)))
        hosts = [r // 16 for r in range(cp)]
        for n in (127, 2048, 3072, 4096, 5120, 16384):
            mode, _, main, _, _, _ = planner(pe, hosts, heads, n, [0, n * cp], full=True)
            assert main in relative_costs(cp, heads, n, mode)
            if mode == 4:
                assert main == 24 or heads % (2 * main) == 0
            if mode == 6:
                assert main == 24 or (main == 16 and heads % 16 == 0)
            if mode == 5:
                assert main == 16
            if cp > 16:
                assert mode == 1
            if mode in (4, 6):
                # Every short last wave covers both members of each pair once.
                width = main * 2 if mode == 4 else main
                seen = []
                for start in range(0, heads, width):
                    step = min(width, heads - start) // 2
                    seen.extend(start + j + side * step for j in range(step) for side in range(2))
                assert sorted(seen) == list(range(heads))


@pytest.mark.parametrize("cp,hv,n,mode,main", [
    (2, 64, 2048, 4, 16),   # paired heads need two waves in both splits
    (2, 96, 2048, 4, 24),   # three waves become two
    (8, 96, 2048, 6, 24),   # short Columns retains the wave-count advantage
    (8, 96, 8192, 6, 16),   # longer Columns benefits from assisted Prepare
    (2, 56, 2048, 3, 20),   # direct after calibrating Stream handoffs
    (2, 40, 2048, 4, 20),   # a complete assisted pair wave
    (4, 64, 2048, 4, 16),
    (16, 96, 2048, 1, 24),  # compare actual relative costs across algorithms
    (64, 96, 8192, 1, 24),  # multi-host scan
])
def test_resident_cost_regression(planner, cp, hv, n, mode, main):
    selected, _, groups, *_ = planner(list(range(cp)), [i // 16 for i in range(cp)], hv, n, [0, cp * n], full=True)
    assert selected == mode
    assert groups == main


def test_remote_rounds_depend_on_sequences_and_pe_mapping(planner):
    pe = list(range(8))
    hosts = [0] * 4 + [1] * 4
    n = 2048

    def schedule(mapping, edges):
        plans = {planner(mapping, hosts, 32, n, edges, r, full=True)[:4] for r in pe}
        assert len(plans) == 1
        return plans.pop()

    edges = [0, 4 * n, 8 * n]
    assert schedule(pe, edges)[3] is False
    assert schedule(pe, [0, 8 * n])[3] is True
    assert schedule([0, 4, 1, 5, 2, 6, 3, 7], edges)[3] is True
