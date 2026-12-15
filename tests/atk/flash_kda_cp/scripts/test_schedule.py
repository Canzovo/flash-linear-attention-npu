# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""All timings here are synthetic unit-test fixtures, never calibration data."""
import pytest

from _kda_cp_plan import build_plan
from schedule import (Candidate, Evidence, LinkTiming, Uncalibrated, cached_arena_bytes,
                      family_wave, prepare_front, prepare_suffix, select)


def evidence(duration, repeats=5, *, passed=True, tail=True):
    return Evidence(passed, True, 192 << 20, (duration,) * repeats, (100,) * repeats, tail)


def test_admission():
    assert evidence(95).eligible(200 << 20)
    assert not evidence(98).eligible(200 << 20)
    assert evidence(98, 10).eligible(200 << 20)
    assert not evidence(98.1, 10).eligible(200 << 20)
    assert not evidence(30, 10, tail=False).eligible(200 << 20)
    assert not evidence(30, passed=False).eligible(200 << 20)
    assert not evidence(20).eligible(100 << 20)
    assert not evidence(float("nan")).eligible(200 << 20)


def test_scan_critical_path():
    plan = build_plan((0, 400), range(4), hosts_by_pe=(0, 0, 1, 1))
    stages = {(name, 100, 4): 5 for name in ("direct_prepare", "scan_prepare", "scan_prepare_summary")}
    stages.update({(name, 100, 4): 1 for name in ("direct_finish", "scan_finish")})
    stages.update({(name, 0, 4): 1 for name in ("compose", "apply")})
    links = {(i, j, k, 4): k for i in range(4) for j in range(4) for k in (1, 2)}
    direct, tree, doubling = Candidate("C0"), Candidate("C2"), Candidate("C3")
    eligible = {direct: evidence(100), tree: evidence(90), doubling: evidence(90)}
    best, scores = select(plan, 0, 4, 4, stages, links, eligible, direct)
    assert best == direct
    assert scores == {direct: 12, tree: 15, doubling: 13}
    del links[1, 3, 2, 4]
    assert tree not in select(plan, 0, 4, 4, stages, links, eligible, direct)[1]
    with pytest.raises(Uncalibrated):
        select(plan, 0, 5, 4, stages, links, eligible, direct)


def test_fixed_cut_overlap():
    plan = build_plan((0, 768), range(3))
    cut = Candidate("C1", 2)
    direct = Candidate("C0")
    stages = {("direct_prepare", 256, 1): 10, ("direct_finish", 256, 1): 20,
              ("cut_prepare", 256, 1): 10, ("finish", 256, 1): 20,
              ("finish", 128, 1): 10, ("summary", 128, 1): 10,
              ("apply", 0, 1): 1, ("replay", 128, 1): 10}
    links = {(0, 1, 1, 1): 1, (1, 2, 1, 1): 1}
    best, scores = select(plan, 0, 1, 1, stages, links, {cut: evidence(90), direct: evidence(100)}, direct)
    assert best == cut
    assert scores == {direct: 72, cut: 63}


@pytest.mark.parametrize("n, suffix", [(127, 0), (512, 128), (639, 0), (640, 128), (2048, 512),
                                     (4096, 1024), (8192, 2048), (8193, 0), (16384, 0)])
def test_prepare_split(n, suffix):
    assert prepare_suffix(n, 1) == suffix
    assert not prepare_suffix(n, 2)
    if suffix:
        assert suffix % 128 == (n - suffix) % 128 == 0
        assert 0 <= n - 4 * suffix < 512
        front = prepare_front(n, 1)
        assert 0 <= n - 8 * front < 1024
        assert front % 128 == 0 and front + suffix < n
    assert prepare_front(n, 2) == 0
    if n > 4096:
        assert not prepare_suffix(n, 1, 64)


def test_helper_constraints():
    for args in [("C0", 16, 4), ("C2", 15, 4), ("C3", 20, 4), ("C3", 16, 1), ("C3", 21, 0)]:
        with pytest.raises(ValueError):
            Candidate(args[0], workers=args[1], helpers=args[2])
    with pytest.raises(ValueError):
        prepare_suffix(2048, 1, 96)


def test_cooperative_prepare_calibration():
    plan = build_plan((0, 4096), range(2))
    plain = Candidate("C3", workers=16)
    split = Candidate("C3", workers=16, helpers=4)
    checks = {plain: evidence(100), split: evidence(90)}
    links = {(0, 1, 1, 16): 1}
    stages = {("scan_prepare_summary", 2048, 16): 10, ("scan_prepare", 2048, 16): 6,
              ("scan_finish", 2048, 16): 4}
    args = (stages, links, checks, plain)
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})
    stages.update({("assisted_scan_prepare_summary", 2048, 16): 8,
                   ("assisted_scan_prepare", 2048, 16): 5})
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})
    stages.update({("pipelined_scan_prepare_summary", 2048, 16): 7,
                   ("pipelined_scan_prepare", 2048, 16): 4})
    assert select(plan, 0, 32, 20, *args) == (split, {plain: 30, split: 25})
    assert select(plan, 0, 32, 19, *args) == (plain, {plain: 30})
    # Last wave has only one head. Require a separate calibration for it.
    with pytest.raises(Uncalibrated):
        select(plan, 0, 33, 20, *args)
    checks[split] = evidence(90, passed=False)
    assert select(plan, 0, 32, 20, *args) == (plain, {plain: 30})


def test_partial_partition_only_offloads_unbroken_rank():
    plan = build_plan((0, 1024, 4096), (0, 1))
    split = Candidate("C3", workers=16, helpers=4)
    stages = {("scan_prepare_summary", 1024, 16): 12, ("assisted_scan_prepare", 2048, 16): 6,
              ("scan_finish", 1024, 16): 2, ("scan_finish", 2048, 16): 4}
    links = {(0, 1, 1, 16): 1}
    checks = {split: evidence(100)}
    assert select(plan, 1, 16, 20, stages, links, checks, split) == (split, {split: 17})
    with pytest.raises(Uncalibrated):
        select(plan, 0, 16, 20, stages, links, checks, split)


def test_cut_helpers_never_overlap_replayed_prefix():
    plan = build_plan((0, 4096), range(2))
    cut = Candidate("C1", 3, workers=16, helpers=4)
    stages = {("assisted_cut_prepare", 2048, 16): 10, ("finish", 2048, 16): 2}
    links = {(0, 1, 1, 16): 1}
    assert select(plan, 0, 32, 20, stages, links, {cut: evidence(100)}, cut)[0] == cut
    for n in range(128, 8193, 128):
        assert n * 3 // 4 <= n - prepare_suffix(n, 1)


def test_cached_symmetric_heap():
    ordinary = Candidate("C3", workers=20)
    staged = Candidate("C3", workers=20, qg_in_output=True)
    assert cached_arena_bytes(ordinary, 20, 64) == 20 * 6_836_224 + 131_072
    assert cached_arena_bytes(ordinary, 20) == 20 * 11_587_584 + 131_072
    assert cached_arena_bytes(staged, 20) == 190_267_392
    tree = Candidate("C2", workers=16, helpers=4)
    assert cached_arena_bytes(tree, 20) == 16 * (11_587_584 + 787_456) + 4 * 626_688 + 131_072
    for invalid in (Candidate("C0"), Candidate("C3", workers=16, helpers=4)):
        with pytest.raises(ValueError):
            cached_arena_bytes(invalid, 16)
    with pytest.raises(ValueError):
        cached_arena_bytes(staged, 20, 32)


@pytest.mark.parametrize("args", [dict(kind="C0"), dict(kind="C2"), dict(kind="C3", state_slots=2)])
def test_unsupported_qg_storage(args):
    with pytest.raises(ValueError):
        Candidate(qg_in_output=True, **args)
    with pytest.raises(ValueError):
        Candidate("C3", qg_in_output=1)


def test_last_wave_uses_full_output_stride():
    plan = build_plan((0, 16384), (0, 1))
    plain = Candidate("C3", workers=20)
    staged = Candidate("C3", workers=20, qg_in_output=True)
    evidence_by_plan = {plain: evidence(100), staged: evidence(90)}
    stages = {(name, 8192, active): 1 for active in (16, 20)
              for name in ("scan_prepare_summary", "scan_prepare", "scan_finish")}
    links = {(0, 1, 1, active): 1 for active in (16, 20)}
    args = (plan, 0, 96, 20, stages, links, evidence_by_plan, plain)
    # Full storage cannot fit at 128 tiles even with optimistic evidence.
    # The staged kernel has no independent calibration yet.
    with pytest.raises(Uncalibrated):
        select(*args)
    assert select(*args, cache_tiles=64) == (plain, {plain: 15})
    for key in list(stages):
        stages[key + ("qg_in_output", 96 if key[2] == 20 else 16)] = 2
    with pytest.raises(Uncalibrated):
        select(*args)
    for name in ("scan_prepare_summary", "scan_prepare", "scan_finish"):
        stages[name, 8192, 16, "qg_in_output", 96] = 3
    assert select(*args) == (staged, {staged: 4 * 5 + 7})
    with pytest.raises(Uncalibrated):
        select(*args, budget=191 << 20)


def test_staged_cut_requires_replay_measurement():
    plan = build_plan((0, 3072), range(3))
    staged = Candidate("C1", 2, workers=16, qg_in_output=True)
    links = {(0, 1, 1, 16): 1, (1, 2, 1, 16): 1}
    stages = {("summary", 512, 16): 1, ("apply", 0, 16): 1, ("replay", 512, 16): 1}
    for name, size in (("cut_prepare", 1024), ("finish", 1024), ("finish", 512)):
        stages[name, size, 16, "qg_in_output", 16] = 1
    args = (plan, 0, 16, 20, stages, links, {staged: evidence(100)}, staged)
    with pytest.raises(Uncalibrated):
        select(*args)
    stages["replay", 512, 16, "qg_in_output", 16] = 1
    assert select(*args) == (staged, {staged: 7})


@pytest.mark.parametrize("kwargs", [dict(kind="C0"), dict(kind="C1"), dict(kind="C3", state_slots=2),
                                    dict(kind="C2", qg_in_output=True), dict(kind="C3", qg_in_output=True)])
def test_unsupported_scan_pipeline(kwargs):
    with pytest.raises(ValueError):
        Candidate(scan_pipeline=True, **kwargs)
    with pytest.raises(ValueError):
        Candidate("C3", scan_pipeline=1)


def test_matrix_prefix_acks_precede_local_output():
    plan = build_plan((0, 400), (2, 0, 3, 1))
    variant = Candidate("C3", scan_pipeline=True)
    stages = {(name, length, 4, "C3_pipeline"): duration for name, length, duration in (
        ("scan_prepare_summary", 100, 5), ("scan_prepare", 100, 2),
        ("compose", 0, 3), ("scan_finish", 100, 1))}
    links = {(a, b, 2, 4, "C3_pipeline"): LinkTiming(2, 1, 4) for a, b in ((2, 0), (0, 3), (2, 3))}
    links.update({(a, b, 1, 4, "C3_pipeline"): LinkTiming(1, 2, 1) for a, b in ((2, 0), (0, 3), (3, 1))})
    args = (plan, 0, 4, 4, stages, links, {variant: evidence(100)}, variant)
    # At Shift entry the clocks are [9,11,15,2]. The last release is at
    # 19, followed by output. A retry cannot reuse any unacknowledged slot.
    assert select(*args) == (variant, {variant: 20})
    links[2, 3, 2, 4, "C3_pipeline"] = LinkTiming(2, 1, 100)
    assert select(*args) == (variant, {variant: 116})
    # Only PE 2 finishes its first wave at 116. Other PEs can
    # prepare the next head before that Ack, saving two units.
    assert select(plan, 0, 8, 4, *args[4:]) == (variant, {variant: 230})
    links[2, 3, 2, 4, "deferred"] = links.pop((2, 3, 2, 4, "C3_pipeline"))
    with pytest.raises(Uncalibrated):
        select(*args)


def test_pipeline_calibration_includes_scan_family():
    plan = build_plan((0, 200), (1, 0), hosts_by_pe=(0, 1))
    tree = Candidate("C2", scan_pipeline=True)
    stages = {(name, length, 2, "C2_pipeline"): 1 for name, length in (
        ("scan_prepare_summary", 100), ("scan_finish", 100), ("compose", 0))}
    links = {(1, 0, k, 2, "C2_pipeline"): k for k in (1, 2)}
    args = (plan, 0, 2, 2, stages, links, {tree: evidence(100)}, tree)
    assert select(*args) == (tree, {tree: 6})
    stages["compose", 0, 2, "C3_pipeline"] = stages.pop(("compose", 0, 2, "C2_pipeline"))
    with pytest.raises(Uncalibrated):
        select(*args)


@pytest.mark.parametrize("kind,depth", [("C0", 1), ("C1", 2), ("C3", 3),
                                         ("C2", False), ("C2", 0), ("C2", 5), ("C2", 2.5)])
def test_reject_incompatible_depth(kind, depth):
    with pytest.raises(ValueError, match="depth"):
        Candidate(kind, local_levels=depth)


def test_depth_costs_and_missing_links():
    plan = build_plan((0, 1024), range(8), hosts_by_pe=(0,) * 8)
    shallow, mid, full = [Candidate("C2", scan_pipeline=True, local_levels=d) for d in (1, 2, 4)]
    stages, links = {}, {}
    checks = {shallow: evidence(80), mid: evidence(90), full: evidence(100)}
    args = plan, 0, 2, 2, stages, links, checks, full
    for depth in (4, 2, 1):
        tag = ("C2_pipeline",) + (("local_levels", depth) if depth < 4 else ())
        for name, length, duration in (("scan_prepare_summary", 128, 4), ("scan_finish", 128, 5),
                                       ("compose", 0, 2), ("apply", 0, 3)):
            stages[(name, length, 2) + tag] = duration
        for i in range(8):
            for j in range(8):
                for matrices in (1, 2):
                    links[(i, j, matrices, 2) + tag] = 1
        if depth == 4:
            assert select(*args) == (full, {full: 30})
    # Three composing rounds total. A single root needs no final shift.
    assert select(*args) == (shallow, {shallow: 23, mid: 27, full: 30})
    links.pop((1, 5, 2, 2, "C2_pipeline", "local_levels", 1))
    assert select(*args) == (mid, {mid: 27, full: 30})
    stages.pop(("apply", 0, 2, "C2_pipeline", "local_levels", 2))
    assert select(*args) == (full, {full: 30})


@pytest.mark.parametrize("duration,expected", [(99, "plain"), (98, "staged"), (96, "staged")])
@pytest.mark.parametrize("reverse", [False, True])
def test_small_gain_prefers_fewer_options(duration, expected, reverse):
    plan = build_plan((0, 4096), range(2))
    plain = Candidate("C3")
    staged = Candidate("C3", workers=16, qg_in_output=True)
    direct = Candidate("C0")
    entries = [(direct, evidence(100)), (plain, evidence(90)), (staged, evidence(85))]
    stages = {("direct_prepare", 2048, 16): 120, ("direct_finish", 2048, 16): 0}
    for name in ("scan_prepare", "scan_prepare_summary", "scan_finish"):
        stages[name, 2048, 16] = 0 if name == "scan_finish" else 100
        stages[name, 2048, 16, "qg_in_output", 16] = 0 if name == "scan_finish" else duration
    links = {(0, 1, 1, 16): 0}

    def choose():
        return select(plan, 0, 16, 16, stages, links, dict(entries[::-1] if reverse else entries), direct)

    choice, scores = choose()
    assert scores == {plain: 100, staged: duration, direct: 120}
    assert choice == (plain if expected == "plain" else staged)

    # A simplification cannot replace a valid incumbent on a sub-2% estimate.
    stages["direct_prepare", 2048, 16] = 102
    assert choose()[0] == staged
    stages["direct_prepare", 2048, 16] = duration + 1
    assert choose()[0] == direct

    stages["direct_prepare", 2048, 16] = 120
    entries[1] = (plain, evidence(90, tail=False))
    assert choose()[0] == staged


def family(kind="C3", quarter=0):
    return Candidate(kind, quarter=quarter, workers=16, helpers=4, family=True)


def test_shared_arena():
    for kind in ("C1", "C2", "C3"):
        assert cached_arena_bytes(family(kind), 20) == 200_179_712
        with pytest.raises(ValueError):
            cached_arena_bytes(family(kind), 20, 64)
        with pytest.raises(ValueError):
            cached_arena_bytes(family(kind), 19)
    for options in (dict(scan_pipeline=True), dict(qg_in_output=True), dict(state_slots=2)):
        with pytest.raises(ValueError):
            Candidate("C3", workers=16, helpers=4, family=True, **options)
    with pytest.raises(ValueError):
        Candidate("C1", family=True)


@pytest.mark.parametrize("heads,tiles", [(32, 10240), (64, 18432), (96, 26624)])
def test_family_long_sequence(heads, tiles):
    plan = build_plan((0, 32768), (1, 0))
    first, last = plan.chains[0]
    for kind, seg, expected in (("C2", last, tiles), ("C3", first, tiles), ("C3", last, 256 * heads)):
        waves = [family_wave(plan, seg, family(kind), heads, h) for h in range(0, heads, 16)]
        assert sum(w.prepare_tiles for w in waves) == expected
        assert all(w.helper_front == 0 and w.helper_suffix == 3072 for w in waves)
        assert waves[-1].saved_banks == 0


@pytest.mark.parametrize("tokens,banks", [(8193, 0), (10240, 0), (10241, 1), (12288, 1),
                                          (12289, 1), (14337, 1), (14463, 1), (14464, 2), (16384, 2)])
def test_family_partial_wave(tokens, banks):
    plan = build_plan((0, 2 * tokens), (0, 1))
    wave = family_wave(plan, plan.chains[0][0], family(), 17, 0)
    assert wave.saved_banks == banks
    assert family_wave(plan, plan.chains[0][0], family(), 17, 16).saved_banks == 0


def test_family_segment_roles():
    plan = build_plan((0, 512, 3 * 16384), (1, 0, 2))
    first, middle, last = plan.chains[1]
    part = family_wave(plan, first, family(), 64, 0)
    assert (part.local_tokens, part.local_start, part.segments) == (16384, 512, 2)
    assert part.saved_banks == part.helper_suffix == 0
    assert part.prepare_tiles == 16 * (248 + 96)
    for seg, prefix in ((first, 0), (middle, 192), (last, 0)):
        cut = family_wave(plan, seg, family("C1", 3), 64, 0)
        assert cut.summary_tiles == prefix
        assert cut.helper_suffix == (3968, 0, 4096)[seg.rank]
        assert cut.prepare_tiles == 16 * (seg.chunks + prefix)
    with pytest.raises(ValueError):
        family_wave(plan, first, family(), 64, 1)


def test_family_stage_and_link_calibration():
    plan = build_plan((0, 8192), (1, 0))
    variant = family()
    timings = {}
    for start, prefix in ((0, "assisted_"), (16, "pipelined_")):
        for seg, stage in zip(plan.chains[0], ("scan_prepare_summary", "scan_prepare")):
            wave = family_wave(plan, seg, variant, 32, start)
            assert (wave.helper_suffix, wave.helper_front) == (1024, 768 if start else 0)
            for name, value in ((prefix + stage, 3), ("scan_finish", 2)):
                timings[name, 4096, 16, wave, "family_C3"] = value
    link = {(1, 0, 1, 16, "family_C3"): LinkTiming(1, 1, 1)}
    args = (plan, 0, 32, 20, timings, link, {variant: evidence(100)}, variant)
    assert select(*args) == (variant, {variant: 16})
    with pytest.raises(Uncalibrated):
        select(*args, cache_tiles=64)
    with pytest.raises(Uncalibrated):
        select(plan, 0, 64, *args[3:])
    link[1, 0, 1, 16, "C3_pipeline"] = link.pop((1, 0, 1, 16, "family_C3"))
    with pytest.raises(Uncalibrated):
        select(*args)


@pytest.mark.parametrize("kind,elapsed", [("C1", 8), ("C2", 10)])
def test_shared_direct_and_tree(kind, elapsed):
    plan = build_plan((0, 8192), (1, 0), hosts_by_pe=(0, 0))
    variant = family(kind)
    key = "family_" + kind
    timings = {}
    links = {}
    if kind == "C1":
        stages = {"assisted_cut_prepare": 3, "finish": 2}
        links[1, 0, 1, 16, key] = 1
    else:
        stages = {"assisted_scan_prepare_summary": 3, "scan_finish": 1}
        timings["compose", 0, 16, key] = 1
        timings["apply", 0, 16, key] = 2
        links[1, 0, 2, 16, key] = 2
        links[0, 1, 1, 16, key] = 1
    for seg in plan.chains[0]:
        wave = family_wave(plan, seg, variant, 16, 0)
        for stage, duration in stages.items():
            timings[stage, 4096, 16, wave, key] = duration
    args = (plan, 0, 16, 20, timings, links, {variant: evidence(100)}, variant)
    assert select(*args) == (variant, {variant: elapsed})
    with pytest.raises(Uncalibrated):
        select(plan, 0, 16, 19, *args[4:])
