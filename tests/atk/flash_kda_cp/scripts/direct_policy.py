# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Frozen one-host C1 and C3 calibration for the experimental benchmark bridge."""
import csv
from dataclasses import dataclass
from math import isfinite
from statistics import median

from schedule import LinkTiming, ScanCost, project_scan
from direct_wave import StreamCost, WaveCost, pair_eligible, project


@dataclass(frozen=True)
class DirectChoice:
    paired: bool
    local_first: bool
    end_us: float
    stream: bool = False
    columns: bool = False


def _faster(elapsed, selected, dynamic, legacy_margin=1.0):
    if dynamic:
        return elapsed < selected.end_us
    return elapsed * legacy_margin <= 0.95 * selected.end_us


class DirectPolicy:
    """Fit files summarize dense trials only. No lookups by benchmark shape."""

    def __init__(self, table, stream_table=None, column_table=None):
        with open(table, newline="") as f:
            rows = list(csv.DictReader(f))
        folds = [(int(r["k"]), int(r["excluded_hv"])) for r in rows]
        if sorted(folds) != [(k, h) for k in (1, 2) for h in (32, 64, 96)]:
            raise ValueError("expected three distinct dense calibration folds per strategy")
        self.costs = {}
        for k in (1, 2):
            group = [r for r in rows if int(r["k"]) == k]

            def pooled(col):
                vals = [float(r[col]) for r in group]
                if any(not isfinite(x) or x < 0 for x in vals):
                    raise ValueError("invalid direct calibration")
                return median(vals)

            costs = WaveCost(*(pooled(col) for col in ("setup", "segment", "prepare", "finish", "unassisted")))
            delay = pooled("delay")
            if min(costs.prepare, costs.finish, delay) <= 0:
                raise ValueError("expected positive block and link costs")
            self.costs[k] = costs, delay

        self.stream = None
        if stream_table is not None:
            with open(stream_table, newline="") as f:
                rows = list(csv.DictReader(f))
            if sorted(int(r["excluded_hv"]) for r in rows) != [32, 64, 96]:
                raise ValueError("incomplete producer calibration")
            costs, delay = self.costs[2]
            if any(float(r["setup"]) != costs.setup or float(r["delay"]) != delay for r in rows):
                raise ValueError("calibration belongs to a different handoff model")
            folds = [StreamCost(**{k: float(r[k]) for k in StreamCost.__annotations__}) for r in rows]
            self.stream = StreamCost(**{k: median(getattr(r, k) for r in folds) for k in vars(folds[0])})

        self.columns = None
        if column_table is not None:
            if self.stream is None:
                raise ValueError("column calibration requires both previous models")
            with open(column_table, newline="") as f:
                rows = list(csv.DictReader(f))
            if sorted(int(r["excluded_hv"]) for r in rows) != [32, 64, 96]:
                raise ValueError("incomplete column calibration")
            setup, delay = self.costs[1][0].setup, self.costs[2][1]
            if any(int(r["capacity"]) != 160 or float(r["setup"]) != setup or
                   float(r["delay"]) != delay for r in rows):
                raise ValueError("incompatible column calibration")
            margins = {float(r["overrun_p90"]) for r in rows}
            if len(margins) != 1 or any(not isfinite(m) or m < 1 for m in margins):
                raise ValueError("invalid relative overrun calibration")
            self.column_margin = margins.pop()
            folds = [WaveCost(setup, float(r["window"]), float(r["prepare"]), float(r["finish"]), 0)
                     for r in rows]
            if any(min(c.prepare, c.finish) <= 0 for c in folds):
                raise ValueError("expected positive per-block costs")
            self.columns = WaveCost(setup, median(c.segment for c in folds), median(c.prepare for c in folds),
                                    median(c.finish for c in folds), 0)

    def options(self, plan, heads, *, dynamic=False):
        if any(len(chain) != 1 for chain in plan.groups) or plan.layout != "contiguous":
            raise ValueError("expected a single-host contiguous plan")
        ranks = plan.rank_to_pe
        for paired in (False, True):
            if paired and not pair_eligible(plan):
                continue
            costs, delay = self.costs[2 if paired else 1]
            links = dict.fromkeys(zip(ranks, ranks[1:]), delay)
            for local in (False, True):
                timing = project(plan, heads, costs, links, paired=paired, local_first=local,
                                 helpers=8 if dynamic else 4)
                yield DirectChoice(paired, local, max(timing.end_us))

    def choose(self, plan, heads, *, dynamic=False):
        # Dynamic workspace builds use 16+8. Keep legacy calibration and
        # screening for the older 16+4 bridge.
        if dynamic:
            selected = min(self.options(plan, heads, dynamic=True), key=lambda x: x.end_us)
        else:
            selected = self._resident(plan, heads)
        if self.stream is not None:
            costs, delay = self.costs[2]
            ranks = plan.rank_to_pe
            links = dict.fromkeys(zip(ranks, ranks[1:]), delay)
            timing = project(plan, heads, costs, links, stream=self.stream, helpers=8 if dynamic else 4)
            elapsed = max(timing.end_us)
            if _faster(elapsed, selected, dynamic):
                selected = DirectChoice(False, False, elapsed, stream=True)
            # One worker prepares one head and consumes two half-width
            # states. Each head owns a cache. Guard all ranks together.
            if self.columns and all((s.stop - s.start) % 128 == 0 for p in plan.partitions for s in p.segments):
                elapsed = max(project(plan, heads, self.columns, links, cache_tiles=160).end_us)
                if _faster(elapsed, selected, dynamic, self.column_margin):
                    return DirectChoice(False, False, elapsed, columns=True)
        return selected

    def _resident(self, plan, heads):
        options = list(self.options(plan, heads))
        best = min(x.end_us for x in options)
        # Preserve the default below the existing 5% screening margin.
        # Prefer fewer changes within 2% of the fastest projection.
        if best > 0.95 * options[0].end_us:
            return options[0]
        return next(x for x in options if x.end_us <= min(1.02 * best, 0.95 * options[0].end_us))


class ScanComparison:
    """Compare an existing direct plan with a whole-chain doubling scan."""

    def __init__(self, table):
        with open(table, newline="") as f:
            folds = list(csv.DictReader(f))
        if sorted(int(r["excluded_hv"]) for r in folds) != [32, 64, 96]:
            raise ValueError("expected three scan calibration folds")

        def pooled(name):
            values = [float(r[name]) for r in folds]
            if any(not isfinite(v) or v < 0 for v in values):
                raise ValueError("invalid scan calibration")
            return median(values)

        # Prepare is fitted with a helper covering one quarter of the tiles.
        # project_scan already discounts the tiles assigned to helpers.
        merge = pooled("merge")
        self.cost = ScanCost(pooled("setup"), pooled("scan_segment"), pooled("prepare") * 4 / 3,
                             pooled("summary"), pooled("bank"), pooled("finish"), merge, merge / 2)
        self.latency = pooled("latency")
        if min(self.cost.prepare, self.cost.finish, self.cost.summary, merge, self.latency) <= 0:
            raise ValueError("expected positive stage and link costs")

    def get(self, key):
        # The shared C3 kernel sends one H or both matrices of a summary.
        _, _, matrices, _, protocol = key
        if protocol != "family_C3" or matrices not in (1, 2):
            raise ValueError("unexpected scan transfer")
        half = self.latency * matrices / 2
        return LinkTiming(half, half, 0.0)

    def use_scan(self, plan, heads, direct, *, dynamic=False):
        if any(len(runs) != 1 for runs in plan.groups):
            raise ValueError("expected a single-host plan")
        end = project_scan(plan, heads, "C3", self.cost, self)
        return _faster(max(end), direct, dynamic)
