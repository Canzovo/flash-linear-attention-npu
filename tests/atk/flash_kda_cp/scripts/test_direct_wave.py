# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Synthetic elapsed-time fixtures exercise the dependency graph only."""
import pytest

from _kda_cp_plan import build_plan
from direct_wave import WaveCost, pair_eligible, project
from scan_links import cut_order
from schedule import direct_windows, prepare_split


def test_dense_overlaps_prepare_and_only_pays_for_the_chain_once():
    plan = build_plan((0, 3 * 512), [2, 0, 1])
    costs = WaveCost(10, 0, 2, 1, 0)
    result = project(plan, 32, costs, {(2, 0): 1, (0, 1): 1})
    # First-wave end before Ack: 34, 43, 52. Next-wave arrivals: 51, 60, 68.
    assert result.end_us == (61, 70, 78)
    assert result.first_wait_us == (0, 8, 17)
    assert result.wait_us == (0, 8, 18)
    assert result.ack_wait_us == (1, 0, 0)
    assert result.slow_rank == 2


def test_sender_waits_for_consumer_and_keeps_local_work():
    # Both ends have local work. The first rank has an outgoing 64-token
    # segment and must wait for Ack before working on the other 192 tokens.
    plan = build_plan((0, 192, 512), [0, 1])
    timing = project(plan, 32, WaveCost(0, 0, 2, 1, 0), {(0, 1): 1})
    assert timing.ack_wait_us == (5, 0)
    assert timing.end_us == (31, 26)


def test_send_first_can_unblock_an_earlier_chain():
    plan = build_plan((0, 384, 768), [0, 1, 2])
    result = project(plan, 32, WaveCost(0, 0, 1, 1, 0), {(0, 1): 0, (1, 2): 0})
    assert result.end_us == (16, 18, 18)


def test_long_windows_only_prepare_the_first_window_before_receiving():
    plan = build_plan((0, 2 * 16384), [0, 1])
    costs = WaveCost(0, 0, 1, 1, 1)
    original = project(plan, 32, costs, {(0, 1): 0}, cache_tiles=128, window_helpers=False)
    assisted = project(plan, 32, costs, {(0, 1): 0}, cache_tiles=128)
    wide = project(plan, 32, costs, {(0, 1): 0})
    assert original.first_wait_us[1] == 512
    assert assisted.first_wait_us[1] == 384
    assert wide.first_wait_us[1] == 352


@pytest.mark.parametrize("bad", [None, -1, float("nan"), float("inf")])
def test_incomplete_link_calibration(bad):
    plan = build_plan((0, 128), [1, 0])
    with pytest.raises(ValueError):
        project(plan, 32, WaveCost(0, 0, 1, 1, 0), {(1, 0): bad})


def test_no_unsupported_routes():
    costs = WaveCost(0, 0, 1, 1, 0)
    with pytest.raises(ValueError):
        project(build_plan((0, 128), [1, 0], layout="zigzag"), 32, costs, {})
    with pytest.raises(ValueError):
        project(build_plan((0, 128), [1, 0]), 20, costs, {})


@pytest.mark.parametrize("tokens,expected", [
    (63, [(63, 0)]), (512, [(512, 128)]), (8193, [(8193, 0)]),
    (8320, [(8320, 2048)]), (10240, [(10240, 2560)]), (10241, [(10240, 2560), (1, 0)]),
    (16383, [(10240, 2560), (6143, 0)]), (16384, [(10240, 2560), (6144, 1536)]),
])
def test_direct_windows(tokens, expected):
    assert list(direct_windows(tokens)) == expected
    assert sum(n for n, _ in expected) == tokens


def test_window_boundaries_do_not_issue_extra_handoffs():
    plan = build_plan((0, 32768), (1, 0))
    timing = project(plan, 32, WaveCost(0, 0, 0, 0, 0), {(1, 0): 4})
    assert timing.end_us == (8, 8)
    assert timing.wait_us == (0, 0)


@pytest.mark.parametrize("tokens,sizes", [
    (5120, [5120]), (5248, [5120, 128]), (6144, [5120, 1024]),
    (8192, [5120, 3072]), (10240, [5120, 5120]),
    (10368, [5120, 5120, 128]), (16384, [5120, 5120, 5120, 1024]),
])
def test_pair_windows_keep_one_handoff_per_segment(tokens, sizes):
    plan = build_plan((0, 2 * tokens), [1, 0])
    assert pair_eligible(plan)
    assert [span for span, _ in direct_windows(tokens, mode="pair")] == sizes
    cost = WaveCost(0, 1, 0, 0, 0)
    timing = project(plan, 32, cost, {(1, 0): 3}, paired=True)
    assert timing.end_us == (len(sizes) + 3, 2 * len(sizes) + 2)


def test_pair_requires_global_alignment():
    plan = build_plan((0, 512, 769, 1024), [1, 0])
    assert not pair_eligible(plan)
    with pytest.raises(ValueError, match="aligned"):
        project(plan, 32, WaveCost(0, 0, 1, 1, 0), {}, paired=True)


def test_pair_costs_cover_both_heads_and_both_messages():
    plan = build_plan((0, 1024), [1, 0])
    costs = WaveCost(10, 0, 2, 1, 0)
    result = project(plan, 32, costs, {(1, 0): 3}, paired=True)
    assert result.end_us == (37, 45)
    assert result.first_wait_us == (0, 8)
    with pytest.raises(ValueError, match="aligned"):
        project(plan, 32, costs, {(1, 0): 3}, paired=True, cache_tiles=128)


def test_terminal_work_can_hide_wait_or_delay_the_sender():
    costs = WaveCost(0, 0, 1, 1, 0)
    links = {(0, 1): 0, (1, 2): 0}
    plan = build_plan((0, 1280, 1408, 1536), [0, 1, 2])
    assert cut_order(plan, 2, True, local_first=True) == [1, 2, 0]
    before = project(plan, 32, costs, links, paired=True)
    after = project(plan, 32, costs, links, paired=True, local_first=True)
    assert before.first_wait_us[2] - after.first_wait_us[2] == 8
    assert max(before.end_us) - max(after.end_us) == 8
    # Both ranks have 384 independent tokens, so delaying the Ack
    # serializes the sender's local work after the receiver's local work.
    plan = build_plan((0, 384, 640, 1024), [0, 1])
    before = project(plan, 32, costs, links, paired=True)
    after = project(plan, 32, costs, links, paired=True, local_first=True)
    assert after.ack_wait_us[0] > before.ack_wait_us[0]
    assert max(after.end_us) > max(before.end_us)


def test_terminal_order_does_not_move_sends_or_affect_default():
    plan = build_plan((0, 768, 1280, 1536), [2, 1, 0])
    assert cut_order(plan, 1, True, local_first=True) == [1, 0]
    assert cut_order(plan, 2, True) == [0, 1]
    assert cut_order(plan, 2, True, local_first=True) == [1, 0]
    with pytest.raises(ValueError):
        cut_order(plan, 2, local_first=True)
    with pytest.raises(ValueError):
        cut_order(plan, 2, True, require_incoming=True, local_first=True)


@pytest.mark.parametrize("tokens", [127, 128, 384, 2048, 4096, 8192, 10240, 10241, 16384])
def test_eight_helper_windows(tokens):
    windows = list(direct_windows(tokens, helpers=8, heads=64))
    assert sum(span for span, _ in windows) == tokens
    for span, suffix in windows:
        assert 0 <= suffix < span <= 160 * 64 and suffix % 128 == 0
        if span % 128:
            assert suffix == 0
        else:
            assert suffix == prepare_split(span, 64, 16, 8, "direct")[0]
            assert (span - suffix) % 128 == 0


def test_eight_helper_column_pairs():
    # Each column pair waits for both slots of its own helper.
    for helpers in (4, 8):
        fanout = 16 // helpers
        for team in range(8):
            worker = 2 * team
            helper, slot = divmod(worker, fanout)
            assert helper < helpers and slot + 1 < fanout
            for side in range(2):
                assert helper * fanout + slot + side == worker + side
    with pytest.raises(ValueError):
        list(direct_windows(4096, helpers=8, cache_tiles=128))
    with pytest.raises(ValueError):
        list(direct_windows(4096, helpers=6))


@pytest.mark.parametrize("heads", [32, 64, 96])
@pytest.mark.parametrize("mode", ["direct", "pair", "columns", "summary", "entry"])
def test_prepare_split_lifetime(heads, mode):
    for pairs in range(1, 81):
        tokens = pairs * 128
        bank = pairs <= 64 and mode in ("summary", "entry")
        tail, front = prepare_split(tokens, heads, 16, 8, mode, bank=bank)
        assert tail % 128 == front % 128 == 0
        assert tail + front < tokens and 0 <= front <= 2048 and tail >= 0
        assert not front or (tail and bank)
        prev = set()
        for wave in range(heads // 16):
            early = front // 64 if wave else 0
            slots = [128 + i if wave % 2 and i < early else i for i in range(2 * pairs)]
            assert not prev.intersection(slots[:early])
            assert len(set(slots)) == 2 * pairs and max(slots) < 160
            assert slots[2 * pairs - tail // 64:] == list(range(2 * pairs - tail // 64, 2 * pairs))
            prev = set(slots)


def test_prepare_split_changes_with_work():
    def split(h, helpers):
        return prepare_split(4096, h, 16, helpers, "summary", bank=True)
    assert split(32, 8) != split(96, 8)
    assert split(64, 4)[0] < split(64, 8)[0]
    assert prepare_split(4095, 64, 16, 8, "direct") == (0, 0)
    with pytest.raises(ValueError):
        prepare_split(10240, 64, 16, 8, "summary", bank=True)
