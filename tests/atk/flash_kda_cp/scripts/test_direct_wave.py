# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Synthetic elapsed-time fixtures exercise the dependency graph only."""
import pytest

from _kda_cp_plan import build_plan
from direct_wave import WaveCost, pair_eligible, project
from scan_links import cut_order
from schedule import direct_windows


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


def test_pair_needs_alignment_and_capacity_globally():
    assert pair_eligible(build_plan((0, 10240), [1, 0]))
    for edges in ((0, 10496), (0, 512, 769, 1024)):
        plan = build_plan(edges, [1, 0])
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
