# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Offline critical path estimates for the contiguous, single-kernel prototypes.

Supply one validated calibration for a fixed SoC, gate, dtype, version and
topology. Stage latencies are *elapsed* microseconds for a complete head wave,
including overlapping pipes, launch skew within the wave and cache policy.
Blocking link latencies include ready and acknowledgement. Deferred sends use
separate timings for the put, receiver and returned acknowledgement. No calibration
is bundled.
"""
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from statistics import median

from scan_links import LOCAL_LEVELS, local_subtrees


@dataclass(frozen=True)
class Candidate:
    kind: str
    quarter: int = 0
    workers: int = 0  # zero uses the caller's available core count
    helpers: int = 0
    state_slots: int = 0  # zero uses the original blocking handoff
    qg_in_output: bool = False  # experimental strided storage for complete tiles
    scan_pipeline: bool = False  # TEST_SCAN_PIPELINE in the bridge
    local_levels: int = LOCAL_LEVELS  # C2 reduction depth within each host run
    family: bool = False  # TEST_CP_FAMILY fixes the cache and protocol for each scan

    def __post_init__(self):
        if type(self.family) is not bool or (self.family and (
                self.kind == "C0" or self.workers != 16 or self.helpers != 4 or
                self.local_levels != LOCAL_LEVELS or self.scan_pipeline or self.qg_in_output or self.state_slots)):
            raise ValueError("invalid shared C1/C2/C3 build")
        if (type(self.local_levels) is not int or not 1 <= self.local_levels <= LOCAL_LEVELS or
                (self.kind != "C2" and self.local_levels != LOCAL_LEVELS)):
            raise ValueError("invalid local tree depth")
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
        if type(self.state_slots) is not int or self.state_slots not in (0, 2, 3, 4):
            raise ValueError("invalid state ring depth")
        if self.state_slots and self.kind not in ("C1", "C3"):
            raise ValueError("state rings require C1 or C3")
        if type(self.qg_in_output) is not bool:
            raise ValueError("invalid Qg placement")
        if self.qg_in_output and (self.kind not in ("C1", "C3") or self.state_slots):
            raise ValueError("output staging requires a blocking C1 or C3 build")
        if type(self.scan_pipeline) is not bool:
            raise ValueError("invalid scan pipeline")
        if self.scan_pipeline and (self.kind not in ("C2", "C3") or self.qg_in_output or self.state_slots):
            raise ValueError("the scan pipeline requires a C2 or C3 matrix build")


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


@dataclass(frozen=True)
class LinkTiming:
    """Microseconds. Send through Ready, receiver acquisition, then Ack propagation.

    Acquisition includes copying H for a shift. A doubling receiver consumes
    the two incoming matrices in place, so its compose cost is charged separately.
    """
    send: float
    receive: float
    ack: float

    def __post_init__(self):
        if not all(isfinite(t) and t >= 0 for t in (self.send, self.receive, self.ack)):
            raise ValueError("invalid deferred link timing")


class _Window:
    """One sequence. Logical ranks keep private progress across head waves."""

    def __init__(self, depth, pes, links, protocol="deferred"):
        self.protocol = protocol
        self.depth = depth
        self.pes = pes
        self.links = links
        self.release = {}
        self.drain = 0.0
        self.wave = 0

    def send(self, source, target, matrices, active, at):
        # Summary channels have one slot per distance. The final H shift
        # has a separate ring even when it uses the very same pair of PEs.
        slot = self.wave % self.depth if matrices == 1 else 0
        edge = self.pes[source], self.pes[target], matrices
        key = (*edge, active, self.protocol)
        timing = self.links.get(key)
        if not isinstance(timing, LinkTiming):
            raise Uncalibrated(key)
        lease = (*edge, slot)
        ready = max(at, self.release.get(lease, 0.0)) + timing.send
        return ready, timing, lease

    def consume(self, message, at, compose=0):
        ready, timing, lease = message
        done = max(at, ready) + timing.receive + compose
        self.release[lease] = done + timing.ack
        self.drain = max(self.drain, self.release[lease])
        return done

    def finish_prefix(self, clock):
        # MatrixPrefix drains every outgoing slot after Shift and before
        # the local output. Waiting on a global maximum would put a barrier
        # between unrelated ranks. There is one logical slot per PE here.
        pending = {}
        for (pe, _, _, _), end in self.release.items():
            pending[pe] = max(pending.get(pe, 0), end)
        return [max(t, pending.get(pe, 0)) for t, pe in zip(clock, self.pes)]

    def exchange(self, clock, edges, matrices, active, compose=0):
        # Issue *all* puts using pre-merge timestamps. Do not let the
        # destination forward its new prefix in the same doubling round.
        result = clock.copy()
        messages = {}
        for source, target in edges:
            message = self.send(source, target, matrices, active, clock[source])
            result[source] = message[0]
            messages[target] = message
        for target, message in messages.items():
            result[target] = self.consume(message, result[target], compose)
        return result


def cached_arena_bytes(candidate, cores, cache_tiles=128):
    """Minimum arena inside the symmetric heap, excluding optional ring slots."""
    if candidate.kind == "C0" or cache_tiles not in (64, 128):
        raise ValueError("expected a cached kernel with 64 or 128 tiles")
    groups = candidate.workers or cores
    if not 1 <= groups <= 20 or groups + candidate.helpers > cores:
        raise ValueError("invalid group allocation")
    # Each full tile has W, U, Kg, Qg, Aqk in BF16 plus 128 FP32 gates.
    # The fixed term contains Prepare scratch, state, channels and padding.
    row = 64 * 128 * 2
    group = 2_084_864 + cache_tiles * (4 * row + 64 * 64 * 2 + 128 * 4)
    if candidate.family and cache_tiles != 128:
        raise ValueError("the shared build has 128 primary tiles")
    if candidate.qg_in_output or candidate.family:
        group -= (cache_tiles - 1) * row  # one private tile for partial rows
    if candidate.family:
        # Extra 32 tiles without Qg. Both directions, the local turn and
        # channel padding coexist with all four left subtree slots.
        group += 32 * (3 * row + 64 * 64 * 2 + 128 * 4) + 3 * 65_536 + 4096
    if candidate.kind == "C2" or candidate.family:
        group += 787_456
    return groups * group + candidate.helpers * (622_592 + 4096) + 131_072


def prepare_suffix(tokens, segments, cache_tiles=128):
    """Return the helper's token count, matching two-lane Prepare in KdaCpScan."""
    if cache_tiles not in (64, 128):
        raise ValueError("unsupported tile capacity")
    if segments != 1 or not 0 < tokens <= 64 * cache_tiles or tokens % 128:
        return 0
    # Each helper serves four heads. Split both ranges into whole lane pairs.
    return tokens // (4 * 128) * 128


def prepare_split(tokens, heads, workers, helpers, mode, *, bank=False):
    """Predict (suffix, early prefix) in tokens for the A3 work-sharing build."""
    if not (0 < tokens <= 10240 and 24 <= heads <= 128 and heads % 8 == 0
            and (workers, helpers) in ((16, 4), (16, 8), (20, 4))):
        raise ValueError("unsupported Prepare geometry")
    if mode not in ("direct", "pair", "columns", "summary", "entry"):
        raise ValueError("unknown Prepare use")
    if bank and (tokens > 8192 or mode not in ("summary", "entry")):
        raise ValueError("no disjoint early bank")
    if tokens % 128 or tokens < 256:
        return 0, 0
    jobs = tokens // 128
    width = workers * (2 if mode == "pair" else 1)
    waves = (heads + width - 1) // width
    active = min(heads, workers)
    fan = (active + helpers - 1) // helpers
    prep = {"pair": 707, "columns": 631}.get(mode, 651)
    consume = {"pair": 169, "columns": 235, "summary": 519, "entry": 0, "direct": 309}[mode]
    lag = (fan - 1) * 775 + (consume // 2 if mode == "summary" else 0)
    rate = prep + consume
    budget = jobs * rate - lag
    if budget <= 0:
        return 0, 0
    suffix = budget // (rate + fan * prep)
    front = 0
    if bank and waves > 1 and suffix:
        available = jobs * 309 + suffix * consume - fan * 775
        if available > 0:
            front = min(16, available // (fan * prep), jobs - suffix - 1)
            suffix = (budget - prep * front * (waves - 1) // waves) // (rate + fan * prep)
            if suffix <= 0:
                return 0, 0
    return suffix * 128, front * 128


def direct_windows(tokens, cache_tiles=160, *, window_helpers=True, helpers=4, heads=None, mode="direct"):
    """Yield (tokens, helper tokens) for zero-cut C1, including the old control."""
    if tokens <= 0 or cache_tiles not in (128, 160) or (not window_helpers and cache_tiles != 128):
        raise ValueError("unsupported direct window")
    if helpers not in (4, 8) or (helpers == 8 and cache_tiles != 160):
        raise ValueError("expected a supported direct Prepare configuration")
    width = cache_tiles * 64 // (2 if mode == "pair" else 1)
    for start in range(0, tokens, width):
        span = min(width, tokens - start)
        assist = (window_helpers or tokens <= width) and span % 128 == 0
        suffix = prepare_split(span, heads, 16, helpers, mode)[0] if helpers == 8 else span // 512 * 128
        yield span, suffix if assist else 0


def prepare_front(tokens, segments, cache_tiles=128):
    """Next head's prefix can use the retired portion of its predecessor's cache."""
    if not prepare_suffix(tokens, segments, cache_tiles):
        return 0
    return tokens // (8 * 128) * 128


@dataclass(frozen=True)
class FamilyWave:
    """Resource counts, never latency estimates. Cells are measured separately."""
    heads: int
    start: int
    local_tokens: int
    local_start: int
    segments: int
    summary_tiles: int
    helper_suffix: int
    helper_front: int
    prepare_tiles: int
    saved_banks: int


def family_wave(plan, segment, variant, heads, start):
    """Describe one 16-head wave of the shared 128+32 tile test build."""
    if (not variant.family or plan.layout != "contiguous" or not 16 <= heads <= 128 or
            plan.boundaries[-1] > 16384 * len(plan.rank_to_pe) or
            start not in range(0, heads, 16)):
        raise ValueError("unsupported family wave")
    chain = plan.chains[segment.seq]
    parts = plan.partitions[segment.rank].segments
    tokens = sum(s.stop - s.start for s in parts)
    size = segment.stop - segment.start
    count = segment.chunks
    active = min(16, heads - start)
    cut = variant.kind == "C1"
    blocks = banks = front = 0
    if cut:
        interior = segment not in (chain[0], chain[-1])
        summary = count * variant.quarter // 4 if interior else 0
        # A nonzero prefix must survive until replay. A zero cut owns
        # the entire bank and counts assistance across all windows.
        suffix = prepare_suffix(size, 1) if summary else sum(n for _, n in direct_windows(size))
        if count > 128:
            blocks = summary * active
    else:
        need = len(chain) > 1 and (variant.kind == "C2" or segment != chain[-1])
        summary = count if need else 0
        suffix = prepare_suffix(size, len(parts))
        if suffix and start:
            front = size * 3 // (16 * 128) * 128
        if len(parts) == 1 and size >= 160 * 64:
            suffix = 48 * 64
        if need and count > 128:
            # The final spare batch remains in the cache. Borrow only rows of
            # heads still owned by this worker. A partial wave can be uneven.
            evicted = (count - 129) // 32
            if suffix and count <= 256:
                banks = sum(min(evicted, ((heads - h - 1) // 16) * (tokens // 7232))
                            for h in range(start, start + active))
            blocks = (evicted * active - banks) * 32
    return FamilyWave(heads, start, tokens, segment.local_start, len(parts), summary, suffix,
                      front, active * count + blocks, banks)


def _wave(chain, runs, pes, variant, active, stages, links, available, assisted, window, heads, waves=None):
    # Never borrow a blocking or state-ring calibration. The two pipeline
    # kernels use a common slot layout but distinct send and merge protocols.
    pipeline_key = (variant.kind + "_pipeline",) if variant.scan_pipeline else ()

    if variant.family:
        pipeline_key = ("family_" + variant.kind,)

    # Maintain existing keys for the original four-level bridge. Shorter
    # trees have different concurrency and need their own measured timings.
    if variant.local_levels != LOCAL_LEVELS:
        pipeline_key += ("local_levels", variant.local_levels)

    def cost(stage, length=0, rank=None):
        key = (stage, length, active)
        # Output is BSND. On a partial last wave, the physical stride still
        # depends on the full head count. Never borrow contiguous copy costs.
        if variant.qg_in_output and ("prepare" in stage or stage in ("finish", "replay", "scan_finish")):
            key += ("qg_in_output", heads)
        if waves is not None and rank is not None:
            key += (waves[rank],)
        return _latency(stages, key + pipeline_key)

    def transfer(i, j, matrices=1):
        source, target = pes[chain[i].rank], pes[chain[j].rank]
        if source == target:
            return 0
        return _latency(links, (source, target, matrices, active) + pipeline_key)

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
        message = None
        for i, size in enumerate(sizes):
            cut = chain[i].chunks * variant.quarter // 4 * 64 if 0 < i < n-1 else 0
            prep = "direct_prepare" if variant.kind == "C0" else "cut_prepare"
            if assisted[i]:
                prep = assisted[i] + prep
            at = available[i] + cost(prep, size, i)
            if cut:
                at += cost("summary", cut, i)
            # Previous rank can be in flight while this rank prepares.
            if i:
                if window is None:
                    at = max(sent, at) + transfer(i-1, i)
                    done[i-1] += at - sent
                else:
                    at = window.consume(message, at)
            if cut:
                at += cost("apply")
            sent = at + cost("direct_finish" if variant.kind == "C0" else "finish", size-cut, i)
            if window is not None and i + 1 < n:
                message = window.send(i, i+1, 1, active, sent)
                sent = message[0]
            done.append(sent + (cost("replay", cut, i) if cut else 0))
        return done

    tree = variant.kind == "C2"
    clock = []
    for i, size in enumerate(sizes):
        constructs = n > 1 and (tree or i < n - 1)
        stage = "scan_prepare_summary" if constructs else "scan_prepare"
        if assisted[i]:
            stage = assisted[i] + stage
        clock.append(available[i] + cost(stage, size, i))
    levels = []
    if tree:
        try:
            subtrees = local_subtrees(runs, variant.local_levels)
        except ValueError as exc:
            raise Uncalibrated("unsupported tree shape") from exc
        groups = [[seg.slot-chain[0].slot for seg in run] for run in subtrees]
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
        if window is None:
            clock = exchange(clock, edges, 2)
            for _, b in edges:
                clock[b] += cost("compose")
        else:
            clock = window.exchange(clock, edges, 2, active, cost("compose"))
        distance *= 2
    shifts = zip(roots, roots[1:])
    clock = exchange(clock, shifts, 1) if window is None else window.exchange(clock, shifts, 1, active)
    if (variant.scan_pipeline or variant.family) and not tree:
        clock = window.finish_prefix(clock)
    for edges in reversed(levels):
        clock = exchange(clock, ((b, a) for a, b in edges), 1)
        for _, b in edges:
            clock[b] += cost("apply")
    return [at + cost("scan_finish", sizes[i], i) for i, at in enumerate(clock)]


@dataclass(frozen=True)
class ScanCost:
    """Effective elapsed microseconds for the 16+4 shared scan build.

    Prepare, summary and finish are per main-group tile. A saved bank
    includes its spill and restore. Supply costs fitted for the same
    layout, topology, concurrency and binary as the link measurements.
    """
    setup: float
    segment: float
    prepare: float
    summary: float
    bank: float
    finish: float
    compose: float
    apply: float

    def __post_init__(self):
        if any(not isfinite(t) or t < 0 for t in vars(self).values()):
            raise ValueError("expected nonnegative finite microseconds")


def project_scan(plan, heads, kind, costs, links):
    """Return per-rank finish times for all sequences in physical processing order.

    This is an offline estimate, independent of strategy admission. Links
    have the same keys as select(). C2 uses blocking times, C3 uses
    LinkTiming including the acknowledgement. Each sequence finishes its
    local transfers before the next segment reuses the same channel.
    """
    if kind not in ("C2", "C3") or heads not in (32, 64, 96) or plan.layout != "contiguous":
        raise ValueError("expected a contiguous shared C2 or C3 plan")
    variant = Candidate(kind, workers=16, helpers=4, family=True)
    pes = plan.rank_to_pe
    protocol = "family_" + kind
    end = [costs.setup] * len(pes)
    for start in range(0, heads, variant.workers):
        for seq, chain in enumerate(plan.chains):
            waves = [family_wave(plan, seg, variant, heads, start) for seg in chain]
            stages = {("compose", 0, 16, protocol): costs.compose,
                      ("apply", 0, 16, protocol): costs.apply}
            modes = []
            for seg, wave in zip(chain, waves):
                mode = "pipelined_" if wave.helper_front else "assisted_" if wave.helper_suffix else ""
                modes.append(mode)
                # Supported HVs fill every wave. A helper's front and suffix
                # are already accounted for by the fitted main-group cost.
                tiles = (wave.prepare_tiles // 16 -
                         (wave.helper_suffix + wave.helper_front) // 64)
                banks = wave.saved_banks // 16
                stage = "scan_prepare_summary" if wave.summary_tiles else "scan_prepare"
                key = (seg.stop - seg.start, 16, wave, protocol)
                stages[(mode + stage, *key)] = (costs.segment + tiles * costs.prepare +
                                                wave.summary_tiles * costs.summary + banks * costs.bank)
                stages[("scan_finish", *key)] = costs.finish * seg.chunks
            # Only ranks in this chain advance. Independent segments on
            # other ranks do not inherit this sequence's maximum.
            window = None
            if kind == "C3":
                window = _Window(1, [pes[s.rank] for s in chain], links, protocol)
            done = _wave(chain, plan.groups[seq], pes, variant, 16, stages, links,
                         [end[s.rank] for s in chain], modes, window, heads, waves)
            for seg, at in zip(chain, done):
                end[seg.rank] = at
    return tuple(end)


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
        if workers > 20 or workers + candidate.helpers > cores:
            continue
        if candidate.family and (cache_tiles != 128 or not 16 <= heads <= 128 or
                                 plan.boundaries[-1] > 16384 * len(plan.rank_to_pe)):
            continue
        if candidate.kind != "C0":
            heap = 192 << 20
            if checks.peak_bytes < heap or cached_arena_bytes(candidate, cores, cache_tiles) >= heap:
                continue
        assisted = [False] * len(chain)
        if candidate.helpers and not candidate.family:
            if heads < workers:
                continue
            sizes = [(seg.stop - seg.start, len(plan.partitions[seg.rank].segments)) for seg in chain]
            assisted = ["assisted_" if prepare_suffix(n, count, cache_tiles) else "" for n, count in sizes]
            following = ["pipelined_" if candidate.kind != "C1" and prepare_front(n, count, cache_tiles) else mode
                         for (n, count), mode in zip(sizes, assisted)]
            if not any(assisted):
                continue
        done = [0.0] * len(chain)
        window = None
        if (candidate.scan_pipeline or candidate.family) and candidate.kind == "C3":
            protocol = "family_C3" if candidate.family else "C3_pipeline"
            window = _Window(1, [plan.rank_to_pe[s.rank] for s in chain], links, protocol)
        elif candidate.state_slots:
            window = _Window(candidate.state_slots, [plan.rank_to_pe[s.rank] for s in chain], links)
        try:
            for start in range(0, heads, workers):
                waves = None
                if candidate.family:
                    waves = [family_wave(plan, seg, candidate, heads, start) for seg in chain]
                    modes = ["pipelined_" if w.helper_front else "assisted_" if w.helper_suffix else ""
                             for w in waves]
                else:
                    modes = following if start and candidate.helpers else assisted
                done = _wave(chain, plan.groups[seq], plan.rank_to_pe, candidate,
                             min(workers, heads-start), stages, links, done, modes, window, heads, waves)
                if window is not None:
                    window.wave += 1
        except Uncalibrated:
            continue
        scores[candidate] = max(max(done), window.drain) if window is not None else max(done)
    if not scores:
        raise Uncalibrated("no eligible, fully calibrated path")

    def priority(c):
        return (scores[c], c != incumbent, c.kind, c.quarter, c.workers, c.helpers, c.state_slots,
                c.qg_in_output, c.scan_pipeline, c.local_levels, c.family)

    best = min(scores, key=priority)

    def worthwhile(faster, slower):
        # Include exactly 2%. A fallback must clear the incumbent independently.
        return 100 * Decimal(str(scores[faster])) <= 98 * Decimal(str(scores[slower]))

    if incumbent in scores and (best == incumbent or not worthwhile(best, incumbent)):
        return incumbent, scores

    def options(c):
        return c.helpers, c.state_slots, c.qg_in_output, c.scan_pipeline, c.family

    def simpler(a, b):
        # Compare only the same scan, cut, tree and effective worker count.
        # Removing an option must not require adding a different one.
        return (a.kind == b.kind and a.quarter == b.quarter and a.local_levels == b.local_levels and
                (a.workers or cores) == (b.workers or cores) and options(a) != options(b) and
                all(x <= y for x, y in zip(options(a), options(b))))

    # Always bound the total trade-off by the fastest estimate, even if several
    # optional stages can be removed one by one.
    close = [c for c in scores if simpler(c, best) and not worthwhile(best, c)
             and (incumbent not in scores or worthwhile(c, incumbent))]
    if close:
        best = min((c for c in close if not any(simpler(o, c) for o in close)), key=priority)
    return best, scores
