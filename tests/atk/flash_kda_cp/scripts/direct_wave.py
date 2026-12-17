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
class StreamCost:
    prepare_setup: float
    prepare_block: float
    finish_setup: float
    finish_block: float

    def __post_init__(self):
        if (any(not isfinite(x) or x < 0 for x in vars(self).values())
                or min(self.prepare_block, self.finish_block) <= 0):
            raise ValueError("invalid producer or consumer costs")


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
    """Both heads must fit the shared cache on every rank of a direct wave."""
    return plan.layout == "contiguous" and all(
        all(2 * (seg.stop - seg.start) <= 160 * 64 and (seg.stop - seg.start) % 128 == 0
            for seg in part.segments)
        for part in plan.partitions
    )


def project(plan, heads, costs, links, *, workers=16, cache_tiles=160, window_helpers=True,
            paired=False, local_first=False, stream=None, helpers=4):
    """Model send-first with blocking FP32 handoffs on a fixed topology.

    links maps directed physical PE pairs to the elapsed ready/copy/ack time.
    Paired waves still use 16 workers. Each worker interleaves two heads.
    Supply elapsed costs and link latency for the entire pair in that case.
    For a split segment only its first window can prepare before H arrives.
    A dedicated stream uses four consumers of paired heads. Two
    independent producer pairs alternate between successive windows.
    In this mode the receive can overlap Prepare. Report only the
    uncovered part of the handoff, including its own delay.
    helpers identifies the shared build, including for Stream which
    launches dedicated producers instead of using the Prepare helpers.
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
    if stream and (paired or local_first or cache_tiles != 160):
        raise ValueError("streaming requires the shared send-first build")
    pes = plan.rank_to_pe
    n = len(pes)
    end = [costs.setup] * n
    wait = [0.0] * n
    first = [0.0] * n
    ack = [0.0] * n
    order = [cut_order(plan, r, True, local_first=local_first) for r in range(n)]
    stride = 2 * workers if paired else workers
    if stream:
        stride = 8
        ready = [[costs.setup] * 2 for _ in range(n)]
        released = [[costs.setup] * 4 for _ in range(n)]
        sequence = [0] * n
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
                if stream:
                    windows = ((min(length - i, 4096), 0) for i in range(0, length, 4096))
                else:
                    windows = direct_windows(length, cache_tiles, window_helpers=window_helpers)
                for index, (size, suffix) in enumerate(windows):
                    blocks = (size + 63) // 64
                    if stream:
                        # The two heads have the same geometry. Each pair of
                        # producers waits for the previous reader of its slot.
                        slot = sequence[r] % 4
                        producer = slot % 2
                        start = max(ready[r][producer], released[r][slot])
                        produced = start + stream.prepare_setup + blocks * stream.prepare_block
                        ready[r][producer] = produced
                        at = end[r]
                        if helpers == 8 and cursor[r] and index == 0:
                            # The stream fit covers one sequence per wave. A new
                            # descriptor restarts both state lanes on the consumer.
                            # Use the measured paired segment cost once here, before
                            # the receive. Producer progress can still hide it.
                            at += costs.segment
                    else:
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
                        stall = max(0.0, handoff - max(at, produced)) if stream else max(0.0, end[prev] - at)
                        wait[r] += stall
                        if wave == 0:
                            first[r] += stall
                        ack[prev] += max(0.0, at - end[prev])
                        at = handoff
                        end[prev] = at
                    if stream:
                        end[r] = max(produced, at) + stream.finish_setup + stream.finish_block * blocks
                        released[r][slot] = end[r]
                        sequence[r] += 1
                    else:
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
