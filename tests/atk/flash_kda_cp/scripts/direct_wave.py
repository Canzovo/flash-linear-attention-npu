# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Offline C1 zero-cut wave model. Elapsed costs include overlapping instructions."""
from dataclasses import dataclass
from math import isfinite

from scan_links import cut_order
from schedule import direct_windows, prepare_split


@dataclass(frozen=True)
class WaveCost:
    setup: float
    segment: float
    prepare: float
    finish: float
    unassisted: float

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in vars(self).values()):
            raise ValueError("expected nonnegative finite microseconds")


@dataclass(frozen=True)
class Projection:
    end_us: tuple
    wait_us: tuple
    ack_wait_us: tuple
    first_wait_us: tuple

    @property
    def slow_rank(self):
        return max(range(len(self.end_us)), key=self.end_us.__getitem__)


def pair_eligible(plan):
    """Each rank must admit aligned windows for the two heads."""
    return plan.layout == "contiguous" and all(
        all((seg.stop - seg.start) % 128 == 0
            for seg in part.segments)
        for part in plan.partitions
    )


def project(plan, heads, costs, links, *, workers=16, cache_tiles=160, window_helpers=True,
            paired=False, local_first=False, helpers=4):
    """Model send-first with blocking FP32 handoffs on a fixed topology.

    links maps directed physical PE pairs to the elapsed ready/copy/ack time.
    Paired waves still use 16 workers. Each worker interleaves two heads.
    Supply elapsed costs and link latency for the entire pair in that case.
    For a split segment only its first window can prepare before H arrives.
    Per-rank wait values are diagnostics, never summed across ranks for latency.
    """
    if plan.layout != "contiguous" or heads not in (32, 64, 96):
        raise ValueError("requires a calibrated contiguous family")
    if workers != 16 or cache_tiles not in (128, 160) or (cache_tiles > 128 and not window_helpers):
        raise ValueError("unsupported C1 cache layout or group count")
    if helpers not in (4, 8) or (helpers == 8 and (not window_helpers or cache_tiles != 160)):
        raise ValueError("unsupported Prepare helper layout")
    if paired and (cache_tiles != 160 or not pair_eligible(plan)):
        raise ValueError("paired waves need two aligned heads on every rank")
    pes = plan.rank_to_pe
    n = len(pes)
    end = [costs.setup] * n
    wait = [0.0] * n
    first = [0.0] * n
    ack = [0.0] * n
    order = [cut_order(plan, r, True, local_first=local_first) for r in range(n)]
    stride = 2 * workers if paired else workers
    for wave in range(0, heads, stride):
        # A send blocks the source until its consumer has also arrived.
        # A rank with two independent segments can send before receiving.
        cursor = [0] * n
        blocked = set()
        remaining = sum(map(len, order))
        while remaining:
            before = remaining
            for r, part in enumerate(plan.partitions):
                if r in blocked or cursor[r] == len(order[r]):
                    continue
                seg = part.segments[order[r][cursor[r]]]
                chain = plan.chains[seg.seq]
                pos = seg.slot - chain[0].slot
                prev = chain[pos - 1].rank if pos else None
                if pos and prev not in blocked:
                    continue
                length = seg.stop - seg.start
                windows = direct_windows(length, cache_tiles, window_helpers=window_helpers,
                                         mode="pair" if paired else "direct")
                for index, (size, suffix) in enumerate(windows):
                    blocks = (size + 63) // 64
                    prep = blocks * (costs.prepare + (0 if suffix else costs.unassisted))
                    if paired and helpers == 8:
                        # The paired fit includes a quarter-tail helper share.
                        # Model one exposed head at the shared join. Price
                        # the extra offloaded tiles on that head using
                        # the fitted cost per foreground tile of one head.
                        tail, _ = prepare_split(size, heads, workers, helpers, "pair")
                        extra = (tail - suffix) // 64
                        foreground = blocks - suffix // 64
                        prep -= extra * blocks * costs.prepare / (2 * foreground)
                    at = end[r] + costs.segment + prep
                    if not index and pos:
                        blocked.remove(prev)
                        edge = pes[prev], pes[r]
                        latency = links.get(edge)
                        if latency is None or not isfinite(latency) or latency < 0:
                            raise ValueError("missing or invalid directed link calibration")
                        handoff = max(at, end[prev]) + latency
                        stall = max(0.0, end[prev] - at)
                        wait[r] += stall
                        if wave == 0:
                            first[r] += stall
                        ack[prev] += max(0.0, at - end[prev])
                        at = handoff
                        end[prev] = at
                    end[r] = at + blocks * costs.finish
                if pos + 1 < len(chain):
                    blocked.add(r)
                remaining -= 1
                cursor[r] += 1
            if before == remaining:
                raise ValueError("unresolvable send-first dependencies")
        if blocked:
            raise ValueError("unconsumed state")
    return Projection(tuple(end), tuple(wait), tuple(ack), tuple(first))
