# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch

from _kda_cp_plan import build_plan, local_neighbors
from matrix import cases
from scan_links import fixed_cuts
from reference import Inputs, apply, compose, prepare, recurrent, scan, summarize, transform


def sample(n, *, heads=1, retention=0.9999):
    generator = torch.Generator().manual_seed(413)
    shape = (n, heads, 128)
    q, k, v, g, beta = (torch.randn(s, generator=generator, dtype=torch.bfloat16)
                        for s in [shape] * 4 + [shape[:-1]])
    if retention is not None:
        g = torch.full(shape, math.log(retention), dtype=torch.float32)
    return Inputs(q, k, v, g, beta)


def inputs(n, **kwargs):
    return transform(sample(n, **kwargs), normalize=True, sigmoid_beta=True)


@pytest.mark.parametrize("world", [2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("layout", ["contiguous", "zigzag"])
@pytest.mark.parametrize("width", [1, 63, 64, 65, 100, 127, 128, 129])
def test_partition(world, layout, width):
    parts = 2 if layout == "zigzag" else 1
    total = world * width * parts
    edges = sorted({0, 1, width, total // 2 + 1, total - 1, total})
    pes = tuple(reversed(range(world)))
    plan = build_plan(edges, pes, layout=layout)
    assert plan is build_plan(edges.copy(), pes, layout=layout)
    for i, chain in enumerate(plan.chains):
        assert chain[0].start == edges[i] and chain[-1].stop == edges[i + 1]
        assert all(l.stop == r.start for l, r in zip(chain, chain[1:]))
        for seg in chain:
            assert seg.seq == i and seg.start // width == (seg.stop - 1) // width == seg.slot
            expected = seg.slot if parts == 1 else min(seg.slot, parts * world - 1 - seg.slot)
            assert seg.rank == expected
            assert seg.chunks == (seg.stop - seg.start + 63) // 64
    for r, p in enumerate(plan.partitions):
        assert p.cu_seqlens[0] == 0 and p.cu_seqlens[-1] == width * parts
        assert p.cu_seqlens[p.front_num_seqs] == width
        links = local_neighbors(p.cu_seqlens, r, world, p.pre_num_ranks, p.post_num_ranks, layout=layout)
        slots = (r, 2 * world - 1 - r)[:parts]
        for slot, (prev, nxt) in zip(slots, links):
            assert prev == (None if slot * width in edges else slot - 1)
            assert nxt == (None if (slot + 1) * width in edges else slot + 1)


def test_topology_and_turnaround():
    plan = build_plan([0, 800], (3, 0, 2, 1), layout="zigzag", hosts_by_pe=(0, 0, 1, 1))
    assert [s.rank for s in plan.chains[0]] == [0, 1, 2, 3, 3, 2, 1, 0]
    assert [len(g) for g in plan.groups[0]] == [1, 1, 1, 2, 1, 1, 1]
    assert plan.partitions[3].cu_seqlens == (0, 100, 200)
    assert plan.partitions[0].pre_num_ranks == (0, 7)
    assert plan.partitions[0].post_num_ranks == (7, 0)
    assert build_plan([0, 800], range(4), layout="zigzag") is not plan


@pytest.mark.parametrize("edges,pes,layout", [
    ([0, 0], (0, 1), "contiguous"), ([0, 9], (0, 1), "contiguous"),
    ([0, 6], (0, 1), "zigzag"), ([0, 8], (1, 1), "contiguous"),
    ([0, 8], (0, 1), "invalid"), ([0, 8.0], (0, 1), "contiguous"),
    ([0, 8], (0,), "contiguous"), ([1, 8], (0, 1), "contiguous"),
])
def test_invalid_plans(edges, pes, layout):
    with pytest.raises((ValueError, TypeError)):
        build_plan(edges, pes, layout=layout)


def test_reject_ambiguous_dependencies():
    with pytest.raises(ValueError):
        local_neighbors((0, 100), 1, 2, None, None)
    with pytest.raises(ValueError):
        local_neighbors((0, 40, 100), 1, 2, (0, 0), (0, 0), layout="zigzag")
    with pytest.raises(ValueError):
        local_neighbors((0, 50, 100), 1, 2, (1, 0), (1, 0), layout="zigzag")


@pytest.mark.parametrize("edges,world,layout", [
    ([0, 200], 2, "contiguous"), ([0, 63, 65, 128, 257, 520], 4, "contiguous"),
    ([0, 1, 129, 339, 516], 2, "zigzag"), ([0, 520], 4, "zigzag"),
    ([0, 512, 1024, 2048], 4, "contiguous"), ([0, 35], 7, "contiguous"),
    ([0, 128], 128, "contiguous"), ([0, 256], 128, "zigzag"),
])
def test_exact_recurrence(edges, world, layout):
    x = inputs(edges[-1])
    plan = build_plan(edges, range(world), layout=layout, hosts_by_pe=[r // 3 for r in range(world)])
    checkpoints = [seg.start for chain in plan.chains for seg in chain]
    expected, initial, tails = recurrent(x, edges, capture=checkpoints)
    for path, cut in [("C0", 0), ("C1", 1), ("C1", 2), ("C1", 3), ("C1", 4), ("C2", 0), ("C3", 0)]:
        out, entries, exits = scan(x, plan, path, quarter=cut)
        torch.testing.assert_close(out, expected)
        for chain in plan.chains:
            for seg in chain:
                torch.testing.assert_close(entries[seg], initial[seg.start])
            torch.testing.assert_close(exits[chain[-1]], tails[chain[-1].seq])
        if edges == [0, 200]:
            torch.testing.assert_close(out[99:101], expected[99:101])
            assert plan.chains[0][1].chunks == 2 and torch.count_nonzero(initial[100])


@pytest.mark.parametrize("retention", [0.9, 0.99, 0.999, 0.9999])
def test_mixed_precision(retention):
    x = transform(sample(520, retention=retention), normalize=True, sigmoid_beta=True, mixed=True)
    plan = build_plan((0, 520), range(2))
    seg = plan.chains[0][0]
    assert seg.cuts() == (0, 1, 2, 3)
    blocks = [prepare(x, t, min(t + 64, 260), 0, mixed=True, scale=128**-0.5) for t in range(0, 260, 64)]
    hm = summarize(blocks, torch.zeros(128, 128))
    a, b = torch.eye(128), torch.zeros(128, 128)
    for block in blocks:
        for t in (block.w, block.kg, block.u):
            assert torch.equal(t, t.bfloat16().float())
        a = block.decay * a - block.kg.T @ (block.w @ a)
        residual = block.u - block.w @ b.bfloat16().float()
        b = block.decay * b + block.kg.T @ residual.bfloat16().float()
    assert torch.equal(hm, torch.cat((b, a), dim=1))
    reference = scan(x, plan, "C0", mixed=True)
    for strategy in ("C1", "C2", "C3"):
        out, entries, _ = scan(x, plan, strategy, mixed=True)
        assert torch.equal(entries[plan.chains[0][1]][0], b)
        assert torch.isfinite(out).all()
        if strategy != "C1":
            assert torch.equal(out, reference[0])


@pytest.mark.parametrize("quarter,count", [(2, 2), (4, 5)])
def test_c1_uses_fixed_cut_and_preserves_sent_tail(quarter, count):
    x = transform(sample(780), normalize=True, sigmoid_beta=True, mixed=True)
    plan = build_plan((0, 780), range(3))
    _, mid, last = plan.chains[0]
    assert [fixed_cuts(plan, r, quarter) for r in range(3)] == [[0], [count], [0]]
    with pytest.raises(ValueError):
        fixed_cuts(plan, 1, 5)
    out, entries, exits = scan(x, plan, "C1", mixed=True, quarter=quarter)
    blocks = [prepare(x, t, min(t + 64, mid.stop), 0, mixed=True, scale=128**-0.5)
              for t in range(mid.start, mid.stop, 64)]
    state = apply(summarize(blocks[:count], torch.zeros(128, 128)), entries[mid][0])
    for block in blocks[count:]:
        state, _ = block.step(state)
    assert torch.equal(entries[last][0], state) and torch.equal(exits[mid][0], state)
    h = entries[mid][0]
    for j, block in enumerate(blocks[:count]):
        h, expected = block.step(h)
        t = mid.start + 64 * j
        assert torch.equal(out[t:t + len(expected), 0], expected)


def test_noncommuting_summary():
    gen = torch.Generator().manual_seed(17)
    l, r = [torch.randn(128, 256, dtype=torch.float64, generator=gen) for _ in range(2)]
    h = torch.eye(128, dtype=torch.float64)
    torch.testing.assert_close(apply(compose(l, r), h), apply(r, apply(l, h)))
    assert not torch.equal(compose(r, l), compose(l, r))


def test_gate_modes():
    raw = sample(130, heads=2, retention=None)
    a = torch.tensor([0., 0.7])
    bias = torch.linspace(-2, 2, 256)
    z = raw.gate.double() + bias.view(2, 128).double()
    assert torch.equal(transform(raw).gate, raw.gate.double())
    for mode in ("safe", "softplus"):
        x = transform(raw, normalize=True, sigmoid_beta=True, gate_mode=mode,
                      lower_bound=-5., dt_bias=bias, a_log=a)
        s = a.double().exp().view(2, 1)
        expected = -5 * (s * z).sigmoid() if mode == "safe" else -s * torch.logaddexp(z, z.new_zeros(()))
        torch.testing.assert_close(x.gate, expected)
        out, _, _ = scan(x, build_plan([0, 130], (0, 1)), "C2")
        torch.testing.assert_close(out, recurrent(x, (0, 130))[0])
    with pytest.raises(ValueError):
        transform(raw, gate_mode="softplus")


def test_gate_extremes():
    raw = sample(130)
    raw.gate[:, :, 0::3] = -10000
    raw.gate[:, :, 1::3] = 10000
    raw.gate[:, :, 2::3] = 0
    for mode in ("safe", "softplus"):
        x = transform(raw, normalize=True, sigmoid_beta=True, gate_mode=mode, lower_bound=-5.,
                      a_log=torch.tensor([100.]), mixed=True)
        out, _, _ = scan(x, build_plan((0, 130), (0, 1)), "C3", mixed=True)
        assert torch.isfinite(out).all()


@pytest.mark.skipif("FLA_SOURCE" not in os.environ, reason="set FLA_SOURCE to the pinned FLA checkout")
def test_pinned_fla_naive():
    path = Path(os.environ["FLA_SOURCE"]) / "fla/ops/kda/naive.py"
    spec = importlib.util.spec_from_file_location("fla_naive", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    x = inputs(200, heads=2)
    ref, _, states = recurrent(x, [0, 200])
    out, state = mod.naive_recurrent_kda(*(t.float().unsqueeze(0) for t in x), output_final_state=True)
    torch.testing.assert_close(out[0], ref.float())
    torch.testing.assert_close(state, states.float())


@pytest.mark.parametrize("suite,count", [("main", 54), ("16k", 18), ("extended", 72), ("extended-16k", 24)])
def test_matrix(suite, count):
    rows = list(cases(suite))
    assert len(rows) == len({(r["cp"], r["heads"], r["layout"], r["tokens"]) for r in rows}) == count
    worlds = (16, 32, 64, 128) if suite in ("extended", "extended-16k") else (2, 4, 8)
    assert {r["cp"] for r in rows} == set(worlds)
    for world in worlds:
        selected = [r for r in rows if r["cp"] == world]
        assert {r["heads"] for r in selected} == {32, 64, 96}
        lengths = {16384} if suite in ("16k", "extended-16k") else {2048, 4096, 8192}
        assert {r["tokens"] for r in selected} == lengths
        assert len(selected) == 6 * len(lengths)
    for case in rows:
        plan = build_plan(case["cu_seqlens"], range(case["cp"]))
        assert all(p.cu_seqlens[-1] == case["tokens"] for p in plan.partitions)
        assert all(seg.stop % 64 == 0 for chain in plan.chains for seg in chain)


@pytest.mark.parametrize("n", [65, 129, 257])
def test_bf16_summary_restarts_with_true_a(n):
    x = transform(sample(n, retention=0.9999), normalize=True, sigmoid_beta=True, mixed=True)
    blocks = [prepare(x, t, min(t + 64, n), 0, mixed=True, scale=128**-0.5) for t in range(0, n, 64)]
    zero = torch.zeros(128, 128)
    hm = summarize(blocks, zero, bf16_summary=True)
    control = summarize(blocks, zero)
    assert torch.equal(hm[:, :128], control[:, :128])
    a = torch.eye(128)
    for i, block in enumerate(blocks):
        # Device Prepare stores the negative weight. Exercise the identity
        # shortcut once, then explicitly round the true preceding state.
        signed = -block.w if i == 0 else -block.w @ a.bfloat16().float()
        a = block.decay * a + block.kg.T @ signed.bfloat16().float()
    assert torch.equal(hm[:, 128:], a)
    assert not torch.equal(hm[:, 128:], control[:, 128:])
    h = torch.linspace(-1., 1., 128 * 128).view(128, 128)
    assert torch.equal(apply(hm, h), a @ h + hm[:, :128])


def test_fp64_scan_ignores_summary_rounding():
    x = transform(sample(195), normalize=True, sigmoid_beta=True)
    plan = build_plan((0, 195), range(3))
    a, _, _ = scan(x, plan, "C3")
    b, _, _ = scan(x, plan, "C3", bf16_summary=True)
    assert a.dtype == torch.float64 and torch.equal(a, b)
