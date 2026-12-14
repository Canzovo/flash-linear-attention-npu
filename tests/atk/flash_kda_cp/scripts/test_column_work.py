# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
import pytest
import torch

from column_work import (balanced_report, balanced_stripes, cooperative_report, cooperative_stripes,
                         merge, replay, replay_split, report, stripes, work)
from reference import Inputs, apply, compose, prepare, summarize, transform


@pytest.mark.parametrize("width", (128, 64, 32, 16))
@pytest.mark.parametrize("tail", (True, False))
def test_scheduling(width, tail):
    for groups in (16, 20):
        for heads in (1, 15, 16, 17, 31, 32, 64, 96, 128):
            jobs = stripes(heads, groups, width, tail_only=tail)
            assert len({(j.wave, j.group) for j in jobs}) == len(jobs)
            assert all(0 <= j.group < groups for j in jobs)
            assert [(j.head, c) for j in jobs for c in range(j.start, j.stop)] == [
                (h, c) for h in range(heads) for c in range(128)]
            for j in jobs:
                span = 128 if tail and j.head < heads // groups * groups else width
                assert j.stop - j.start == span


def test_costs():
    assert len(list(report())) == 192
    for n in (1, 64, 65, 129, 8192):
        whole = work(32, 20, 128, n)
        full = work(32, 20, 32, n)
        tail = work(32, 20, 32, n, tail_only=True)
        assert whole.peak_columns == 256
        assert full.waves == 7 and full.peak_columns == 224
        assert tail.waves == 4 and tail.peak_columns == 224
        assert full.u_bytes == tail.u_bytes == whole.u_bytes == 2 * 128 * 32 * n
        assert full.shared_bytes == whole.shared_bytes * 4
        assert tail.shared_bytes * 32 == whole.shared_bytes * 68
        assert whole.repeated_bytes == 0
        assert full.repeated_bytes == 3 * whole.shared_bytes
    assert work(1, 1, 128, 65).shared_bytes == 2 * (3 * 65 * 128 + 4096 + 1)
    assert work(96, 16, 16, 128, tail_only=True) == work(96, 16, 128, 128)


@pytest.mark.parametrize("args", ((0,16,32,1), (128,21,32,1), (2,2,8,63), (1,2,32,0),
                                  (1.0,2,32,64), (1,2,True,64)))
def test_invalid(args):
    with pytest.raises(ValueError):
        work(*args)


@pytest.mark.parametrize("mixed", (False, True))
@pytest.mark.parametrize("width", (128, 64, 32, 16))
@pytest.mark.parametrize("length", (1, 63, 64, 65, 129))
def test_column_recurrence(mixed, width, length):
    rng = torch.Generator().manual_seed(413 + length)
    raw = Inputs(*(torch.randn(length, 1, 128, generator=rng) for _ in range(4)),
                 torch.randn(length, 1, generator=rng))
    x = transform(raw, normalize=True, sigmoid_beta=True, mixed=mixed,
                  gate_mode="safe", lower_bound=-5)
    entry = torch.randn(128, 128, generator=rng, dtype=x.q.dtype)
    blocks = [prepare(x, i, min(length, i+64), 0, mixed=mixed, scale=128**-0.5)
              for i in range(0, length, 64)]
    expected = summarize(blocks, torch.zeros_like(entry))
    outputs = []
    h = entry
    for block in blocks:
        h, out = block.step(h)
        outputs.append(out)
    summary, output, final = replay(blocks, entry, width)
    torch.testing.assert_close(summary, expected)
    torch.testing.assert_close(output, torch.cat(outputs))
    torch.testing.assert_close(final, h)
    torch.testing.assert_close(apply(summary, entry), apply(expected, entry))
    if width != 128:
        combined, y, last = replay_split(blocks, entry, width)
        torch.testing.assert_close(combined, expected)
        torch.testing.assert_close(y, torch.cat(outputs))
        torch.testing.assert_close(last, h)
    second = summarize(blocks[::-1], torch.zeros_like(entry))
    torch.testing.assert_close(merge(summary, second, width), compose(expected, second))


@pytest.mark.parametrize("width", (128, 64, 32, 16))
def test_merge_order(width):
    # A cyclic permutation forces updates across every stripe boundary.
    rng = torch.Generator().manual_seed(113)
    left = torch.randint(-4, 5, (128, 256), generator=rng).float()
    right = torch.cat((torch.full((128, 128), 2.), torch.eye(128).roll(1, 0)), dim=1)
    expected = left.roll(1, 0)
    expected[:, :128] += 2
    assert torch.equal(merge(left, right, width), expected)
    assert not torch.equal(merge(right, left, width), expected)


def test_invalid_segment():
    with pytest.raises(ValueError):
        replay([], torch.eye(128), 32)
    with pytest.raises(ValueError):
        merge(torch.eye(128), torch.eye(128), 32)


@pytest.mark.parametrize("width", (128, 64, 32, 16))
def test_column_budget(width):
    for groups in (1, 3, 7, 16, 20):
        for heads in (1, 5, 16, 17, 32, 64, 96, 127, 128):
            jobs = balanced_stripes(heads, groups, width)
            assert jobs == balanced_stripes(heads, groups, width)
            assert len({(j.group, j.wave) for j in jobs}) == len(jobs)
            loads = [0] * groups
            span = [0] * heads
            for j in sorted(jobs, key=lambda item: (item.head, item.start)):
                assert 0 <= j.group < groups and 0 <= j.head < heads
                assert j.start == span[j.head] and j.stop <= 128
                size = j.stop - j.start
                assert size in (128, 64, 32, 16) and size >= width and j.start % size == 0
                loads[j.group] += size
                span[j.head] = j.stop
            assert span == [128] * heads
            budget = ((heads * (128 // width) + groups - 1) // groups) * width
            assert max(loads) == budget
            # At size s, the excess of required s-slots over available
            # s-slots is a lower bound on the number of necessary splits.
            splits = sum(max(0, heads*(128//s) - groups*(budget//s))
                         for s in (128, 64, 32) if s > width)
            assert len(jobs) == heads + splits


def test_balanced_table():
    rows = list(balanced_report())
    assert len(rows) == 96
    for row in rows:
        common = work(row["heads"], row["groups"], row["width"], row["tokens"])
        assert row["peak_columns"] == common.peak_columns
        assert row["u_bytes"] == common.u_bytes
        assert row["shared_bytes"] <= common.shared_bytes
        if (row["heads"],row["groups"],row["width"]) == (32,20,32):
            assert (row["n128"],row["n64"],row["n32"],row["n16"]) == (20,20,8,0)


@pytest.mark.parametrize("width", (64, 32, 16))
@pytest.mark.parametrize("slots", (1, 2, 4))
def test_helper_columns(width, slots):
    for heads in (16, 17, 19, 23, 31, 32, 64, 96, 128):
        tasks = cooperative_stripes(heads, width, slots)
        assert len({(j.group, j.wave) for j in tasks}) == len(tasks)
        for h in range(heads):
            pieces = [j for j in tasks if j.head == h]
            primary = pieces[0]
            assert primary.group == h % 16 and primary.wave == h // 16
            assert [col for j in pieces for col in range(j.start, j.stop)] == list(range(128))
            if h % 4 >= 4 - slots:
                assert len(pieces) == 2 and pieces[1].group == 16 + h % 16 // 4
                assert pieces[1].start == 128 - width
            else:
                assert len(pieces) == 1
        for g in range(16, 20):
            queue = [j for j in tasks if j.group == g]
            assert [j.wave for j in queue] == list(range(len(queue)))


@pytest.mark.parametrize("args", ((8,32,1),(32,128,1),(32,16,5),(16,64,True),(16,64,0)))
def test_invalid_cooperation(args):
    with pytest.raises(ValueError):
        cooperative_stripes(*args)


def test_helper_traffic():
    rows = list(cooperative_report())
    assert len(rows) == 45
    for r in rows:
        n = r["heads"]
        tokens = r["tokens"]
        assert r["helper_tasks"] == n * r["slots"] // 4
        assert r["repeated_bytes"] == r["helper_tasks"] * tokens * (3*128+64) * 2
        assert r["u_bytes"] == n * tokens * 128 * 2
        peak = 112 if r["slots"] == 4 else 128
        assert r["peak_columns"] == peak * (n // 16)
