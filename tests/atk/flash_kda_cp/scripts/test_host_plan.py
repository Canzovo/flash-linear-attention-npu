# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Cross-check the C++ Host dispatch and every descriptor without CANN or a device."""
import ctypes as ct
from pathlib import Path
import subprocess

import pytest

from _kda_cp_plan import build_plan
from matrix import cases
from scan_links import cut_order, scan_links

HERE = Path(__file__).resolve().parent
HOST = HERE.parents[3] / "fla/ops/ascendc/cp/flash_kda_cp/op_host"
STATE = 2 * (128 // 64) ** 2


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
    out[4 + plan.words] = static_cast<int>(plan.split);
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

    def invoke(pe, nodes, heads, tokens, edges, rank=0):
        world = len(pe)
        out = (i32 * (5 + 323 + 64 * 14))()
        primary = compute(world, rank, (i32 * world)(*pe), (i32 * world)(*nodes), heads, tokens,
                          len(edges), (ct.c_int64 * len(edges))(*edges), out)
        if not primary:
            return None
        assert primary in legal(out[0], heads)
        invoke.policy = out[4 + out[3]]
        if invoke.policy in (5, 6):
            assert (primary, out[0]) == (16, 6 if invoke.policy == 5 else 1)
        elif invoke.policy == 4:
            assert primary != 24
        else:
            assert invoke.policy == policy_for(edges, world, tokens, heads, out[0], primary)
        return out[0], bool(out[1]), primary, out[2], out[4:4 + out[3]]

    return invoke


def tile_work(mode):
    """Block geometry for a 64-row tile and 128-wide keys and values."""
    d = 128 // 64
    state = d * d
    relay = 0x26000 // (64 * 64 * 2)  # AIV/AIC workspace per lane in BF16 tiles
    prep = 4 * d + 1 + 6 * d + 1 + 2 * relay
    products = 3 * state + d
    shared = 3 * d + 1
    private = 2 * d + 3 * state
    step = max(products, shared + private)
    update = 3 * state
    cost = {"direct": step + update, "pair": 2 * max(step, update),
            "columns": max(products, 2 * shared + private, update),
            "summary": max(4 * state, 8 * state), "entry": 0}
    return prep * (2 if mode == "pair" else 1), cost[mode]


def prepare_split(tokens, heads, workers, helpers, mode, *, bank=False, policy=3):
    """Reference tile counts for the integer Host and device split."""
    if not (0 < tokens <= 10240 and 24 <= heads <= 128 and heads % 8 == 0
            and (workers, helpers) in ((16, 8), (20, 4), (24, 0))):
        raise ValueError("unsupported Prepare geometry")
    if mode not in ("direct", "pair", "columns", "summary", "entry"):
        raise ValueError("unknown Prepare use")
    if bank and (tokens > 8192 or mode not in ("summary", "entry")):
        raise ValueError("no disjoint early bank")
    if not helpers or tokens % 128 or tokens < 256:
        return 0, 0
    jobs = tokens // 128
    fan = workers // helpers
    if policy == 5 and mode == "columns":
        prep = tile_work("columns")[0]
        unique = tile_work("direct")[1] - 3 * (128 // 64) ** 2
        candidates = [i for i in range(jobs) if (jobs - i) * (prep + unique) >= (i * fan + fan - 1) * prep]
        return max(candidates, default=0) * 128, 0
    if policy == 6:
        if bank and heads > workers and heads % workers == 0:
            waves = heads // workers
            prep, output = tile_work("direct")
            merge = tile_work("summary")[1] + 8 * (128 // 64) if mode == "summary" else 0

            def largest(front):
                for i in reversed(range(1, jobs)):
                    time = ((jobs - i) * (prep + merge) - (fan * i + fan - 1) * prep) * waves
                    if 2 * time >= merge * waves + 2 * front * prep * (waves - 1):
                        return i
                return 0

            initial = largest(0)
            if not initial:
                return 0, 0
            front = 0
            for t in range(1, min(jobs - initial, 17)):
                if (t + 1) * fan * prep <= jobs * output + initial * merge:
                    front = t
            suffix = largest(front)
            return (suffix * 128, front * 128) if suffix else (0, 0)
        policy = 4
    if policy == 4:
        prep, consume = tile_work(mode)

        def feasible(tail, front):
            prefix = jobs - tail
            until_join = 2 * (prefix - front) * prep + (2 * prefix - (mode == "summary")) * consume
            helper = 2 * (tail * fan + fan - 1) * prep
            return until_join >= helper

        suffix = next((t for t in range(jobs - 1, 0, -1) if feasible(t, 0)), 0)
        front = 0
        if bank and heads > workers and suffix:
            for k in range(1, min(16, jobs - suffix - 1) + 1):
                if k * fan * prep <= jobs * tile_work("direct")[1] and feasible(1, k):
                    front = k
            suffix = next(t for t in range(suffix, 0, -1) if feasible(t, front))
        return suffix * 128, front * 128
    if policy in (3, 5):
        # Exhaustively minimize the two serialized loads independently of the C++ shortcut.
        suffix = min(range(jobs), key=lambda n: (max(jobs - n, fan * n), n != 0, -n))
    elif policy:
        suffix = (jobs + (fan if policy == 2 else 0)) // (fan + 1)
    else:
        suffix = 0
    front = 0
    if bank and heads > workers and suffix:
        front = min(16, jobs - suffix - 1, max(0, jobs - suffix - fan * suffix) // fan)
    return suffix * 128, front * 128


def policy_for(edges, world, tokens, heads, route, main):
    if main == 24:
        return 0
    width = 5120 if route == 4 else 10240
    required = set()
    for r in range(world):
        points = [0] + [e - r * tokens for e in edges if r * tokens < e < (r + 1) * tokens] + [tokens]
        if route == 1 and (len(points) > 2 or 8192 < tokens < width):
            continue
        for a, b in zip(points, points[1:]):
            for start in range(a, b, width):
                n = min(b - start, width)
                lo, hi, best = [prepare_split(n, heads, main, 24 - main, "direct", policy=i)[0]
                                for i in (1, 2, 3)]
                if lo != hi:
                    required.add(1 if best == lo else 2)
                if route == 1:
                    break
    return 3 if len(required) > 1 else next(iter(required), 1)


def legal(mode, heads):
    if mode == 4:
        return [m for m in (16, 20, 24) if m == 24 or heads % (2 * m) == 0]
    if mode == 6:
        return [24] if heads % 16 else [16, 24]
    return [16, 20, 24]


def work(n, heads, main, active, mode, unit, policy, bank=False):
    if main == 24:
        return 0, 0, 0
    tail, front = prepare_split(n, heads, main, 24 - main, mode, bank=bank, policy=policy)
    # Enumerate the owners assigned to the busiest helper.
    count = min(active, main // (24 - main))
    ready = sum(tail // 64 * unit for i in range(count)) if tail else 0
    if tail:
        ready += 2 * (count - 1) * unit
        if mode == "summary":
            ready += tile_work("summary")[1]
    return tail // 64, front // 64, ready


def recurrence(plan, heads, main, mode, local, policy):
    pair = mode == 4
    kind = {3: "direct", 4: "pair", 6: "columns"}[mode]
    unit, finish = tile_work(kind)
    d = 128 // 64
    if mode == 4:
        reads = 3 * d + 1 + d + d * d
        finish = 2 * max(3 * d * d + 2 * d, reads, STATE + d, 3 * d * d)
    if mode == 6:
        shared = 3 * d + 1
        finish = max(shared + 2 * d + 3 * d * d, 2 * shared + d + d * d + STATE // 2)
    resident = finish
    lanes = 2 if pair else 1
    stride = main * (2 if pair else 1)
    width = 5120 if pair else 10240
    clock = [0] * len(plan.partitions)
    order = [cut_order(plan, r, True, local_first=local) for r in range(len(clock))]
    for h in range(0, heads, stride):
        active = min(heads - h, stride) // (2 if pair else 1)
        pending = set()
        tasks = [list(reversed(seq)) for seq in order]
        while any(tasks):
            before = sum(map(len, tasks))
            for r, queue in enumerate(tasks):
                if not queue or r in pending:
                    continue
                seg = plan.partitions[r].segments[queue[-1]]
                chain = plan.chains[seg.seq]
                receive = seg != chain[0]
                if receive and r - 1 not in pending:
                    continue
                queue.pop()
                for start in range(seg.start, seg.stop, width):
                    span = min(seg.stop - start, width)
                    elements = (4 * 64 * 128 + 64 * 64) * ((span + 63) // 64)
                    size = elements * 2 * active * lanes
                    finish = resident if size <= 192 * 1024 * 1024 else tile_work(kind)[1]
                    tail, _, wait = work(span, heads, main, active, kind, unit, policy)
                    prefix = ((span + 63) // 64) - tail
                    issue = clock[r] + lanes * STATE + (4 if mode == 6 else 0)
                    end = issue + prefix * unit
                    if start == seg.start and receive:
                        if mode == 6 and tail and size <= 192 * 1024 * 1024 and clock[r - 1] > end:
                            paired_reads = 2 * (3 * d + 1) + d + d * d
                            finish = max(3 * d * d + 2 * d, paired_reads)
                        end = max(end, clock[r - 1]) + STATE * lanes
                        clock[r - 1] = end
                        pending.remove(r - 1)
                    clock[r] = max(end + prefix * finish, issue + wait) + tail * finish + lanes * STATE
                if seg != chain[-1]:
                    n = seg.stop - seg.start
                    if (mode == 3 and len(plan.chains) == 1
                            and 8192 < n < 10240 and n % 128):
                        clock[r] += 128 * tile_work("direct")[1]
                    pending.add(r)
            assert sum(map(len, tasks)) < before
        assert not pending
    return max(clock)


def doubling(plan, heads, main, tokens, policy, staged=False):
    unit, finish = tile_work("direct")
    clock = [0] * len(plan.partitions)
    deep = (all(len(p.segments) == 1 for p in plan.partitions)
            and any(len(chain) >= 8 for chain in plan.chains))
    for h in range(0, heads, main):
        active = min(main, heads - h)
        future = (heads - h - active) // main
        for chain in plan.chains:
            ack = {}
            for seg in chain:
                r, n = seg.rank, seg.stop - seg.start
                summary = seg != chain[-1]
                tail = early = wait = 0
                if len(plan.partitions[r].segments) == 1 and (n <= 8192 or n >= 10240):
                    tail, early, wait = work(min(10240, n), heads, main, active,
                                             "summary" if summary else "entry", unit, policy, n <= 8192)
                # Deep chains can keep their tail in a second allocation.
                retain = deep and 10240 < n <= 32768
                spills = max(0, (seg.chunks - 129) // 32) if summary and not retain else 0
                can_save = tail and 10240 < n <= 16384
                banks = min(spills, future * (tokens // 7232)) if can_save else 0
                prefix = min(160, seg.chunks) - tail
                post = seg.chunks - prefix - tail
                merge = tile_work("summary")[1] if summary else 0
                if staged and summary:
                    merge += 8 * (128 // 64)
                    if tail:
                        wait += 8 * (128 // 64)
                ready = (prefix - (early if h else 0)) * unit + prefix * merge
                clock[r] += (STATE + max(wait, ready) + post * (unit + merge)
                             + tail * merge + banks * 32 * (3 * (128 // 64) + 2) + (spills - banks) * 32 * unit)
            # Snapshot the whole round before making any received state visible.
            steps = [1 << j for j in range(max(0, len(chain) - 2).bit_length())]
            for step in steps + [None]:
                owners = chain if step is None else chain[:-1]
                half = STATE // 2 if step is None else STATE
                compose = 0 if step is None else max(2 * (128 // 64) ** 3, 6 * STATE)
                edges = [(a.rank, b.rank) for a, b in zip(owners, owners[step or 1:])]
                for src, _ in edges:
                    clock[src] += half
                snapshot = clock.copy()
                for src, dst in edges:
                    clock[dst] = max(snapshot[src], snapshot[dst]) + half + compose
                    ack[src] = max(ack.get(src, 0), clock[dst])
            for seg in chain:
                r = seg.rank
                clock[r] = max(clock[r], ack.get(r, 0)) + seg.chunks * finish + STATE
    return max(clock)


def stripe_span(plan, nodes):
    world = len(nodes)
    if world % 8 or (world < 64 and world not in (16, 32)):
        return 0
    if plan.rank_to_pe != tuple(range(world)) or any(len(p.segments) != 1 for p in plan.partitions):
        return 0
    if any(len(set(nodes[i:i+8])) != 1 for i in range(0, world, 8)):
        return 0
    lengths = list(map(len, plan.chains))
    return max(lengths) if min(lengths) >= 4 and max(lengths) > 8 else 0


def tree_delta(span, heads, main, tokens, chains):
    distances = max(0, (span - 1).bit_length() - 5)
    waves = (heads + main - 1) // main
    blocks = (tokens + 63) // 64
    tail = heads % main != 0 and (chains > 1 or tokens % 128 != 0 or waves > 4)
    pressure = 1 + (main < 24) + tail + (main < 24 and waves > 4)
    credit = (12 + 4 * ((1 << distances) - 1) - 6 * (span > 16 and waves < 3)) * STATE
    return waves * (pressure * blocks - credit)


@pytest.fixture(scope="module")
def reference():
    def select(plan, heads, nodes, tokens):
        scores = {}
        blocks = (tokens + 63) // 64
        reorder = any(len(p.segments) > 1 and len(plan.chains[p.segments[0].seq]) > 1
                      and len(plan.chains[p.segments[-1].seq]) == 1 for p in plan.partitions)
        exposed = 0
        for part in plan.partitions:
            first, last = part.segments[0], part.segments[-1]
            chain = plan.chains[first.seq]
            if (first != last and len(chain) == 2 and chain[-1] == first
                    and len(plan.chains[last.seq]) == 1 and chain[0].chunks <= first.chunks):
                exposed = max(exposed, (last.stop - first.stop + 63) // 64)
        fragmented = any(len(p.segments) > 1 for p in plan.partitions)
        if len(set(nodes)) == 1:
            aligned = all((s.stop - s.start) % 128 == 0 for chain in plan.chains for s in chain)
            for mode in ([3, 4, 6] if aligned else [3]):
                for main in legal(mode, heads):
                    alternatives = [3, 4, 5] if (mode, main) == (6, 16) else [3, 4]
                    for policy in ([0] if main == 24 else alternatives):
                        for local in (False, True):
                            cost = recurrence(plan, heads, main, mode, local, policy)
                            if mode == 3 and local:
                                cost += exposed * (tile_work("direct")[1] - 12)
                            if local and (not reorder or cost >= recurrence(plan, heads, main, mode, False, policy)):
                                continue
                            if mode == 4 and (local or (fragmented and main == 24)):
                                cost -= blocks * 12
                            if mode == 4 and blocks >= 160 and (len(plan.chains) == 1 or local):
                                cost -= max(0, heads // (2 * main) - 1) * max(0, blocks - 80) * 12
                            scores[mode, local, main, policy, False] = cost
        resident = (tokens <= 8192 and tokens % 128 == 0 and max(map(len, plan.chains)) >= 8
                    and all(len(p.segments) == 1 for p in plan.partitions))
        span = stripe_span(plan, nodes)
        for main in legal(1, heads):
            policies = [0] if main == 24 else [3, 4]
            if main == 16 and heads % 16 == 0 and tokens <= 8192:
                policies.append(6)
            waves = (heads + main - 1) // main
            for policy in policies:
                score = doubling(plan, heads, main, tokens, policy, staged=resident)
                if resident:
                    relay = blocks + 16 if len(nodes) > 8 else 0
                    score += waves * ((224 + relay if main < 24 else 0) - blocks * 16)
                scores[1, False, main, policy, False] = score
                if span and main != 20:
                    scores[1, False, main, policy, True] = score + tree_delta(span, heads, main, tokens, len(plan.chains))
        key = min(scores, key=scores.get)
        select.policy = key[3] if key[3] >= 4 else None
        select.multi = key[4]
        return key[:3]

    return select


def descriptor(plan, rank, heads, tokens, mode, local, primary=None, hosts=None):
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
    world = len(plan.partitions)
    span = stripe_span(plan, hosts) if hosts else 0
    if mode == 1 and primary in (16, 24) and span and tree_delta(span, heads, primary, tokens, len(plan.chains)) < 0:
        # Derive all fields from independent sequence chains, including
        # the distance wires that cross a reset within an eight-rank stripe.
        base = rank - rank % 8
        first = [r - p.pre_num_ranks[0] for r, p in enumerate(plan.partitions)]
        live = sum(1 << i for i, p in enumerate(plan.partitions[base:base+8]) if p.post_num_ranks[0])
        sends = [int(base > 0 and r < world and first[r] < base)
                 for r in (base + 8, base + 16, base + 32, base + 64)]
        data[8:24] = [rank, world // 8, *(r - base for r in first[base:base+8]),
                      first[base-1] if base else 0, live, *sends]
    data.extend(scan_links(plan, rank, order=order) if mode == 1 else [0] * len(order))
    return data


@pytest.mark.parametrize("case", [c for suite in ("main", "extended", "16k", "extended-16k") for c in cases(suite)])
def test_matrix(planner, reference, case):
    world, heads, tokens = case["cp"], case["heads"], case["tokens"]
    pe = list(range(world))
    nodes = [i // 16 for i in pe]
    edges = case["cu_seqlens"]
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    mode, local, main = reference(plan, heads, nodes, tokens)
    for rank, part in enumerate(plan.partitions):
        longest = max(s.stop - s.start for s in part.segments)
        assert planner(pe, nodes, heads, tokens, edges, rank) == (
            mode, local, main, longest, descriptor(plan, rank, heads, tokens, mode, local, main, nodes))
        assert (planner.policy if planner.policy >= 4 else None) == reference.policy


@pytest.mark.parametrize("nodes", [[0, 0, 0], [0, 1, 0]])
def test_permuted_pe_partial_chunks(planner, nodes):
    pe = [1, 2, 0]
    edges = [0, 17, 1027, 3075]
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    chosen = set()
    for rank in range(3):
        mode, local, _, _, data = planner(pe, nodes, 32, 1025, edges, rank)
        assert mode in ((1,) if len(set(nodes)) > 1 else (1, 3))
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


@pytest.mark.parametrize("heads", [24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128])
def test_mix_waves(planner, reference, heads):
    for cp in (2, 5, 8, 16, 32, 64, 128):
        pe = list(reversed(range(cp)))
        hosts = [r // 16 for r in range(cp)]
        for n in (127, 2048, 3072, 4096, 5120, 16384):
            mode, local, main, _, _ = planner(pe, hosts, heads, n, [0, n * cp])
            plan = build_plan([0, n * cp], pe, hosts_by_pe=hosts)
            assert (mode, local, main) == reference(plan, heads, hosts, n)
            assert (planner.policy if planner.policy >= 4 else None) == reference.policy
            if mode == 4:
                assert main == 24 or heads % (2 * main) == 0
            if mode == 6:
                assert main == 24 or (main == 16 and heads % 16 == 0)
            assert mode in (1, 3, 4, 6)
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
    (2, 64, 2048, 4, 16),
    (2, 96, 2048, 4, 24),
    (8, 96, 2048, 6, 24),
    (8, 96, 8192, 6, 16),
    (2, 56, 2048, 6, 24),
    (2, 40, 2048, 4, 20),
    (4, 64, 2048, 6, 16),
    (8, 64, 2048, 6, 16),
    (8, 64, 4096, 6, 16),
    (8, 64, 8192, 1, 16),
    (8, 96, 4096, 6, 16),
    (16, 96, 2048, 1, 24),  # compare critical paths across algorithms
    (64, 96, 8192, 1, 24),  # multi-host scan
])
def test_resident_cost_regression(planner, reference, cp, hv, n, mode, main):
    hosts = [i // 16 for i in range(cp)]
    plan = build_plan([0, cp * n], list(range(cp)), hosts_by_pe=hosts)
    assert reference(plan, hv, hosts, n) == (mode, False, main)
    selected, _, groups, *_ = planner(list(range(cp)), [i // 16 for i in range(cp)], hv, n, [0, cp * n])
    assert selected == mode
    assert groups == main


@pytest.mark.parametrize("pe", [list(range(8)), [0, 4, 1, 5, 2, 6, 3, 7]])
@pytest.mark.parametrize("ends", [[0, 4, 8], [0, 8]])
def test_multi_host_scan_links(planner, pe, ends):
    hosts = [0] * 4 + [1] * 4
    n = 2048
    edges = [i * n for i in ends]
    plan = build_plan(edges, pe, hosts_by_pe=hosts)
    for rank in range(len(pe)):
        mode, local, _, _, data = planner(pe, hosts, 32, n, edges, rank)
        assert (mode, local) == (1, False)
        assert data == descriptor(plan, rank, 32, n, mode, local)


@pytest.mark.parametrize("cp,heads,tokens,packed,expected", [
    (2, 48, 5120, True, (4, False, 24)),
    (2, 48, 6144, False, (6, False, 24)),
    (4, 128, 5120, True, (4, True, 16)),
    (2, 128, 6144, False, (6, False, 16)),
    (4, 64, 8192, True, (6, True, 16)),
    (4, 96, 8192, True, (6, True, 16)),
])
def test_intermediate_lengths(planner, reference, cp, heads, tokens, packed, expected):
    total = cp * tokens
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    plan = build_plan(edges, list(range(cp)), hosts_by_pe=[0] * cp)
    assert reference(plan, heads, [0] * cp, tokens) == expected
    for rank in range(cp):
        assert planner(list(range(cp)), [0] * cp, heads, tokens, edges, rank)[:3] == expected


def test_all_specializations_reachable(planner):
    seen = set()
    pipeline = set()
    extras = set()
    for cp in (2, 4, 8, 16):
        pe = list(range(cp))
        for heads in range(24, 129, 8):
            for tokens in (1, 32, 64, 128, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 10240, 12288, 16384):
                total = cp * tokens
                # A short independent piece leaves complete later ranks
                # available for Direct helpers but rules out two-head execution.
                edges = [[0, total], [0, 1, total]]
                if total >= 16:
                    edges.append([0, total // 16, 3 * total // 16, 13 * total // 16, total])
                for cuts in edges:
                    mode, _, main, *_ = planner(pe, [0] * cp, heads, tokens, cuts)
                    seen.add((mode, main))
                    if planner.policy in (5, 6):
                        extras.add((mode, main, planner.policy))
                    if planner.policy == 4:
                        pipeline.add((mode, main))
    assert extras == {(6, 16, 5), (1, 16, 6)}
    assert pipeline == {(mode, main) for mode, main in seen if main != 24}
    assert seen == {(mode, main) for mode in (1, 3, 4, 6) for main in (16, 20, 24)
                    if (mode, main) != (6, 20)}


def test_integer_split(tmp_path):
    """Compare all complete windows plus unaligned boundaries to the shared C++ code."""
    src = tmp_path / "split.cpp"
    src.write_text("""
#include "prepare_split.h"
using namespace FlashKdaCp;
extern "C" int split(int n, int h, int m, int use, int bank, int policy)
{
    const auto p = SplitPrepare(n, h, m, 24 - m, static_cast<PrepUse>(use), bank, 64, 32,
                                static_cast<PrepPolicy>(policy));
    return p.tail * 65536 + p.front;
}
""", encoding="utf-8")
    lib = tmp_path / "split.so"
    subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-I", HOST.parent / "op_kernel",
                    src, "-o", lib], check=True)
    split = ct.CDLL(str(lib)).split
    split.argtypes = [ct.c_int] * 6
    for h in range(24, 129, 8):
        for m in (16, 20, 24):
            for use, kind in enumerate(("direct", "pair", "columns", "summary", "entry")):
                for n in [1, 63, 127, 129, 255, 8191, 8193, 10239, *range(128, 10241, 128)]:
                    bank = kind in ("summary", "entry") and n <= 8192
                    policies = [0] if m == 24 else [1, 2, 3, 4]
                    if m == 16 and kind == "columns":
                        policies.append(5)
                    if m == 16 and kind in ("summary", "entry"):
                        policies.append(6)
                    for policy in policies:
                        tail, front = divmod(split(n, h, m, use, bank, policy), 65536)
                        assert (tail, front) == prepare_split(n, h, m, 24 - m, kind, bank=bank, policy=policy)
                        assert tail + front < n and front <= 2048 and tail % 128 == front % 128 == 0
                        if not bank or h <= m:
                            assert front == 0
                        if not tail or m == 24:
                            assert (tail, front) == (0, 0)


@pytest.mark.parametrize("tokens", [
    1, 17, 63, 64, 65, 127, 128, 129, 5119, 5120, 5121, 8191, 8192, 8193,
    16383, 16384, 16385, 32768, 49152, 65535, 65536, 65537, 98304, 131072, 262144,
])
def test_window_boundaries(planner, reference, tokens):
    for world in (2, 16, 32):
        pe = list(range(world))
        nodes = [r // 16 for r in pe]
        total = world * tokens
        for edges in ([0, total], [0, 1, total]):
            plan = build_plan(edges, pe, hosts_by_pe=nodes)
            expected = reference(plan, 128, nodes, tokens)
            for rank in (0, world - 1):
                mode, local, main, _, meta = planner(pe, nodes, 128, tokens, edges, rank)
                assert (mode, local, main) == expected
                assert meta[:2] == [tokens, 128]


@pytest.mark.parametrize("tokens", [(1 << 31) - 1, (1 << 31) - 128])
def test_wide_global_edges(planner, tokens):
    world = 128
    pe = list(range(world))
    nodes = [r // 16 for r in pe]
    total = world * tokens
    edges = [0, tokens + 7, total - 33, total]
    for rank, boundary in ((1, 7), (world - 1, tokens - 33)):
        mode, _, _, longest, meta = planner(pe, nodes, 128, tokens, edges, rank)
        assert mode == 1
        assert meta[:5] == [tokens, 128, 2, 0, boundary]
        assert meta[8:10] == [boundary, tokens]
        assert longest == max(boundary, tokens - boundary)
    assert planner(pe, nodes, 128, tokens, [0, total - 1]) is None
    assert planner(pe, nodes, 128, tokens, [0, total + 1]) is None
    assert planner(pe, nodes, 128, 0, [0, 0]) is None


@pytest.mark.parametrize("world", [16, 24, 32, 56, 64, 72, 128])
@pytest.mark.parametrize("variant", ["dense", "reset", "inside", "reverse", "split", "long"])
def test_stripe_descriptor(planner, world, variant):
    pe = list(range(world))
    nodes = [r // 8 for r in pe]
    n = 8193 if variant == "long" else 2048
    edges = [0, n * world]
    if variant == "reset":
        edges[1:1] = [n, 7 * n, 8 * n, 10 * n, (world - 1) * n]
    elif variant == "inside":
        edges.insert(1, n + 1)
    elif variant == "reverse":
        pe.reverse()
    elif variant == "split":
        nodes[-1] += 1
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    for rank in range(world):
        mode, local, primary, _, data = planner(pe, nodes, 32, n, edges, rank)
        assert data == descriptor(plan, rank, 32, n, mode, local, primary, nodes)
        if variant == "dense" and world in (16, 64, 128):
            assert data[9] == world // 8


@pytest.mark.parametrize("world,heads,n,packed,multi", [
    (16, 96, 4096, False, True),
    (16, 128, 8192, False, False),
    (32, 32, 2048, False, False),
    (32, 64, 2048, False, True),
    (32, 64, 4096, False, True),
    (32, 64, 4097, False, False),
    (32, 96, 2048, True, False),
    (32, 128, 2048, False, True),
    (32, 128, 8192, False, False),
    (64, 96, 4096, True, True),
    (64, 128, 8192, False, False),
    (64, 128, 8192, True, False),
    (128, 128, 4096, True, False),
])
def test_scan_keys(planner, world, heads, n, packed, multi):
    ranks = list(range(world))
    hosts = [i // 16 for i in ranks]
    total = n * world
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    for rank in ranks:
        route, _, _, _, data = planner(ranks, hosts, heads, n, edges, rank)
        assert route == 1
        assert data[9] == (world // 8 if multi else 0)


def test_scan_tail_capacity(tmp_path):
    src = tmp_path / "tail.cpp"
    src.write_text("""
#include "plan.h"
#include "scan_layout.h"
#include <cassert>
using namespace FlashKdaCp;
int main()
{
    for (int n = 0; n <= 32768; ++n) {
        int tiles = ScanTail::ExtraTiles(n, 64, 160, 128);
        assert(tiles == (n <= 10240 ? 0 : (n <= 16384 ? 96 : 352)));
        assert((160 + tiles) * 64 >= n);
    }
    static_assert(ScanTail::ExtraTiles(INT32_MAX, 64, 160, 128) == 0);
    Host::Plan plan{};
    assert(!plan.OutgoingTokens());
    plan.route = FLASH_KDA_CP_SCAN;
    plan.meta[2] = 2;
    plan.meta[8] = 65;
    plan.meta[9] = 16384;
    plan.meta[11] = 1;
    assert(plan.OutgoingTokens() == 16319);
    plan.meta[11] = -1;
    assert(!plan.OutgoingTokens());
    plan.meta[11] = 0;
    plan.route = FLASH_KDA_CP_DIRECT;
    assert(!plan.OutgoingTokens());
}
""", encoding="utf-8")
    exe = tmp_path / "tail"
    subprocess.run(["g++", "-std=c++17", "-I", HOST, "-I", HOST.parent / "op_kernel",
                    src, "-o", exe], check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("cp,hv,tokens,packed,route,main", [
    (6, 80, 20480, False, 6, 16),
    (12, 80, 24576, True, 6, 16),  # fragmented ranks share a single collective plan
    (4, 32, 32768, False, 6, 16),  # retain the short chain's Columns choice
    (8, 128, 32768, False, 1, 24),
    (16, 128, 8192, True, 6, 16),  # no tail allocation
    (16, 128, 16384, True, 1, 24),
    (16, 128, 32768, True, 1, 24),
    (32, 128, 32768, False, 1, 24),
    (128, 128, 32768, True, 1, 24),
])
def test_long_retained_policy(planner, reference, cp, hv, tokens, packed, route, main):
    total = tokens * cp
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    pe = list(range(cp))
    hosts = [r // 16 for r in pe]
    plan = build_plan(edges, pe, hosts_by_pe=hosts)
    expected = (route, False, main)
    assert reference(plan, hv, hosts, tokens) == expected
    for rank in pe:
        assert planner(pe, hosts, hv, tokens, edges, rank)[:3] == expected


@pytest.mark.parametrize("cp", [5, 6, 7, 8])
@pytest.mark.parametrize("tokens", [10240, 10241, 16384, 16385, 32768, 32769])
def test_scan_replay_boundaries(planner, reference, cp, tokens):
    pe, hosts, edges = list(range(cp)), [0] * cp, [0, tokens * cp]
    plan = build_plan(edges, pe, hosts_by_pe=hosts)
    expected = reference(plan, 128, hosts, tokens)
    for rank in pe:
        assert planner(pe, hosts, 128, tokens, edges, rank)[:3] == expected


@pytest.mark.parametrize("cp", [2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("heads", [32, 64, 96, 128])
@pytest.mark.parametrize("tokens", [2048, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("packed", [False, True])
def test_joint_candidates(planner, reference, cp, heads, tokens, packed):
    pe = list(range(cp))
    nodes = [r // 16 for r in pe]
    total = cp * tokens
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    plan = build_plan(edges, pe, hosts_by_pe=nodes)
    expected = reference(plan, heads, nodes, tokens)
    for rank in range(cp):
        mode, local, main, _, data = planner(pe, nodes, heads, tokens, edges, rank)
        assert (mode, local, main) == expected
        assert (planner.policy if planner.policy >= 4 else None) == reference.policy
        assert data == descriptor(plan, rank, heads, tokens, mode, local, main, nodes)
        assert (mode == 1 and data[2] == 1 and data[9] > 0) == reference.multi


@pytest.mark.parametrize("cp,hv,n,packed,expected", [
    (2, 72, 10239, False, (1, False, 24)),
    (4, 88, 10239, False, (1, False, 24)),
    (2, 72, 10240, False, (6, False, 24)),
    (4, 88, 10241, False, (3, False, 24)),
    (2, 48, 8191, True, (3, False, 24)),
    (2, 48, 8193, True, (3, True, 24)),
    (4, 72, 8191, True, (3, True, 24)),
    (16, 128, 98304, False, (1, False, 24)),
    (64, 128, 98304, False, (1, False, 24)),
    (128, 128, 98304, False, (1, False, 24)),
])
def test_handoff_and_replay_cost(planner, reference, cp, hv, n, packed, expected):
    total = n * cp
    edges = [0, total // 16, 3 * total // 16, 13 * total // 16, total] if packed else [0, total]
    pe = list(range(cp))
    hosts = [i // 16 for i in pe]
    plan = build_plan(edges, pe, hosts_by_pe=hosts)
    assert reference(plan, hv, hosts, n) == expected
    for rank in pe:
        assert planner(pe, hosts, hv, n, edges, rank)[:3] == expected
