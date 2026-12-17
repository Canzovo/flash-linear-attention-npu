# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Cross-check the C++ Host dispatch and every descriptor without CANN or a device."""
import ctypes as ct
from pathlib import Path
import subprocess

import pytest

from _kda_cp_plan import build_plan
from direct_policy import DirectPolicy, ScanComparison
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
using namespace FlashKdaCp::Host;
extern "C" int compute(int size, int rank, int *pe, int *nodes, int heads, int tokens,
                       int count, int64_t *edges, Plan *out)
{
    return BuildPlan({size, rank, pe, nodes}, {heads, tokens, count, edges}, *out);
}
""", encoding="utf-8")
    lib = tmp / "plan.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                    "-I", HOST, HOST / "plan.cpp", shim, "-o", lib], check=True)
    compute = ct.CDLL(str(lib)).compute
    i32 = ct.c_int32
    ptr = ct.POINTER(i32)
    compute.argtypes = [i32, i32, ptr, ptr, i32, i32, i32, ct.POINTER(ct.c_int64), ptr]

    def invoke(pe, nodes, heads, tokens, edges, rank=0):
        world = len(pe)
        out = (i32 * (4 + 323 + 64 * 14))()
        if not compute(world, rank, (i32 * world)(*pe), (i32 * world)(*nodes), heads, tokens,
                       len(edges), (ct.c_int64 * len(edges))(*edges), out):
            return None
        return out[0], bool(out[1]), out[2], out[4:4 + out[3]]

    return invoke


@pytest.fixture(scope="module")
def reference():
    # The previous Python policy and calibration are a test oracle only.
    policy = DirectPolicy(CAL / "a3_direct.csv", CAL / "a3_stream.csv", CAL / "a3_columns.csv")
    scan = ScanComparison(CAL / "a3_scan_e4a.csv")

    def select(plan, heads, nodes):
        if len(set(nodes)) > 1:
            return 1, False
        direct = policy.choose(plan, heads, dynamic=True)
        if scan.use_scan(plan, heads, direct, dynamic=True):
            return 1, False
        mode = 6 if direct.columns else 5 if direct.stream else 4 if direct.paired else 3
        return mode, direct.local_first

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
    mode, local = reference(plan, heads, nodes)
    for rank, part in enumerate(plan.partitions):
        longest = max(s.stop - s.start for s in part.segments)
        assert planner(pe, nodes, heads, tokens, edges, rank) == (
            mode, local, longest, descriptor(plan, rank, heads, tokens, mode, local))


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