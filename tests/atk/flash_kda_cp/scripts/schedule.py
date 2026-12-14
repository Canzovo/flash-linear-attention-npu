# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Offline critical path estimates for the contiguous, single-kernel prototypes.

Supply one validated calibration for a fixed SoC, gate, dtype, version and
topology. Stage latencies are *elapsed* microseconds for a complete head wave,
including overlapping pipes, launch skew within the wave and cache policy.
Link latencies include ready and acknowledgement. No calibration is bundled.
"""
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Candidate:
    kind: str
    quarter: int = 0
    workers: int = 0  # zero uses the caller's available core count
    helpers: int = 0

    def __post_init__(self):
        if self.kind not in {"C0", "C1", "C2", "C3"}:
            raise ValueError("unknown scan")
        if self.quarter not in range(4) or (self.kind != "C1" and self.quarter):
            raise ValueError("invalid cut")
        if type(self.workers) is not int or not 0 <= self.workers <= 20:
            raise ValueError("invalid worker count")
        if type(self.helpers) is not int or self.helpers not in (0, 4):
            raise ValueError("invalid helper count")
        if self.helpers and (self.kind not in ("C1", "C2", "C3") or self.workers != 16):
            raise ValueError("four helpers require 16 workers and a cached kernel")


@dataclass(frozen=True)
class Evidence:
    accuracy: bool
    channels: bool
    peak_bytes: int
    timings: tuple
    reference: tuple
    tail_ok: bool

    def eligible(self, budget, incumbent=False):
        if not self.accuracy or not self.channels or not self.tail_ok or not 0 < self.peak_bytes <= budget:
            return False
        if len(self.timings) != len(self.reference) or len(self.timings) < 5:
            return False
        if not all(isfinite(t) and t > 0 for t in self.timings + self.reference):
            return False
        if incumbent:
            return True
        ref = median(Decimal(str(t)) for t in self.reference)
        elapsed = median(Decimal(str(t)) for t in self.timings)
        return elapsed * 100 <= 95 * ref or (len(self.timings) >= 10 and elapsed * 100 <= 98 * ref)


class Uncalibrated(Exception):
    """A stage, topology edge or exact concurrency is missing."""


def _latency(table, key):
    value = table.get(key)
    if value is None or not isfinite(value) or value < 0:
        raise Uncalibrated(key)
    return value


def prepare_suffix(tokens, segments, cache_tiles=128):
    """Return the helper's token count, matching two-lane Prepare in KdaCpScan."""
    if cache_tiles not in (64, 128):
        raise ValueError("unsupported tile capacity")
    if segments != 1 or not 0 < tokens <= 64 * cache_tiles or tokens % 128:
        return 0
    # Each helper serves four heads. Split both ranges into whole lane pairs.
    return tokens // (4 * 128) * 128


def prepare_front(tokens, segments, cache_tiles=128):
    """Next head's prefix can use the retired portion of its predecessor's cache."""
    if not prepare_suffix(tokens, segments, cache_tiles):
        return 0
    return tokens // (8 * 128) * 128


def _wave(chain, runs, pes, variant, active, stages, links, available, assisted):
    def cost(stage, length=0):
        return _latency(stages, (stage, length, active))

    def transfer(i, j, matrices=1):
        source, target = pes[chain[i].rank], pes[chain[j].rank]
        if source == target:
            return 0
        return _latency(links, (source, target, matrices, active))

    def exchange(clock, edges, matrices):
        # The consumer must have arrived to acknowledge a producer. A round
        # can read only the preceding interval, including for skewed arrivals.
        ready = clock.copy()
        for a, b in edges:
            at = max(clock[a], clock[b]) + transfer(a, b, matrices)
            ready[a], ready[b] = max(ready[a], at), max(ready[b], at)
        return ready

    sizes = [seg.stop - seg.start for seg in chain]
    n = len(chain)
    direct = variant.kind in ("C0", "C1")
    if direct:
        done = []
        sent = 0
        for i, size in enumerate(sizes):
            cut = chain[i].chunks * variant.quarter // 4 * 64 if 0 < i < n-1 else 0
            prep = "direct_prepare" if variant.kind == "C0" else "cut_prepare"
            if assisted[i]:
                prep = assisted[i] + prep
            at = available[i] + cost(prep, size)
            if cut:
                at += cost("summary", cut)
            # Previous rank can be in flight while this rank prepares.
            if i:
                at = max(sent, at) + transfer(i-1, i)
                done[i-1] += at - sent
            if cut:
                at += cost("apply")
            sent = at + cost("direct_finish" if variant.kind == "C0" else "finish", size-cut)
            done.append(sent + (cost("replay", cut) if cut else 0))
        return done

    tree = variant.kind == "C2"
    clock = []
    for i, size in enumerate(sizes):
        constructs = n > 1 and (tree or i < n - 1)
        stage = "scan_prepare_summary" if constructs else "scan_prepare"
        if assisted[i]:
            stage = assisted[i] + stage
        clock.append(available[i] + cost(stage, size))
    levels = []
    if tree:
        groups = [[seg.slot-chain[0].slot for seg in run] for run in runs]
        if len(groups) > 8 or any(len(group) > 16 for group in groups):
            raise Uncalibrated("unsupported tree shape")
        while any(len(group) > 1 for group in groups):
            edges = [(a, b) for group in groups for a, b in zip(group[::2], group[1::2])]
            levels.append(edges)
            clock = exchange(clock, edges, 2)
            for _, b in edges:
                clock[b] += cost("compose")
            groups = [g[1::2] + (g[-1:] if len(g) % 2 else []) for g in groups]
        roots = [group[0] for group in groups]
        scan = roots
    else:
        roots = list(range(n))
        scan = roots[:-1]
    distance = 1
    while distance < len(scan):
        edges = list(zip(scan, scan[distance:]))
        clock = exchange(clock, edges, 2)
        for _, b in edges:
            clock[b] += cost("compose")
        distance *= 2
    clock = exchange(clock, zip(roots, roots[1:]), 1)
    for edges in reversed(levels):
        clock = exchange(clock, ((b, a) for a, b in edges), 1)
        for _, b in edges:
            clock[b] += cost("apply")
    return [at + cost("scan_finish", size) for at, size in zip(clock, sizes)]


def select(plan, seq, heads, cores, stages, links, evidence, incumbent, budget=200 << 20, *, cache_tiles=128):
    """Return a proposed strategy and estimates. Never launch or inspect tensors."""
    if plan.layout != "contiguous" or not 0 <= seq < len(plan.chains) or min(heads, cores) <= 0:
        raise ValueError("unsupported plan")
    chain = plan.chains[seq]
    scores = {}
    for candidate, checks in evidence.items():
        if not checks.eligible(budget, candidate == incumbent):
            continue
        workers = candidate.workers or cores
        if workers + candidate.helpers > cores:
            continue
        assisted = [False] * len(chain)
        if candidate.helpers:
            if heads < workers or checks.peak_bytes < (192 << 20):
                continue
            sizes = [(seg.stop - seg.start, len(plan.partitions[seg.rank].segments)) for seg in chain]
            assisted = ["assisted_" if prepare_suffix(n, count, cache_tiles) else "" for n, count in sizes]
            following = ["pipelined_" if candidate.kind != "C1" and prepare_front(n, count, cache_tiles) else mode
                         for (n, count), mode in zip(sizes, assisted)]
            if not any(assisted):
                continue
        done = [0.0] * len(chain)
        try:
            for start in range(0, heads, workers):
                modes = following if start and candidate.helpers else assisted
                done = _wave(chain, plan.groups[seq], plan.rank_to_pe, candidate,
                             min(workers, heads-start), stages, links, done, modes)
        except Uncalibrated:
            continue
        scores[candidate] = max(done)
    if not scores:
        raise Uncalibrated("no eligible, fully calibrated path")
    best = min(scores, key=lambda c: (scores[c], c != incumbent, c.kind, c.quarter, c.workers, c.helpers))
    if incumbent in scores and scores[best] > 0.98 * scores[incumbent]:
        best = incumbent
    return best, scores
