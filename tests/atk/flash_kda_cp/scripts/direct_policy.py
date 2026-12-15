# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Frozen one-host C1 calibration for the experimental benchmark bridge."""
import csv
from dataclasses import dataclass
from math import isfinite
from statistics import median

from direct_wave import StreamCost, WaveCost, pair_eligible, project


@dataclass(frozen=True)
class DirectChoice:
    paired: bool
    local_first: bool
    end_us: float
    stream: bool = False


class DirectPolicy:
    """Fit files summarize dense trials only. No lookups by benchmark shape."""

    def __init__(self, table, stream_table=None):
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

    def options(self, plan, heads):
        if any(len(chain) != 1 for chain in plan.groups) or plan.layout != "contiguous":
            raise ValueError("expected a single-host contiguous plan")
        ranks = plan.rank_to_pe
        for paired in (False, True):
            if paired and not pair_eligible(plan):
                continue
            costs, delay = self.costs[2 if paired else 1]
            links = dict.fromkeys(zip(ranks, ranks[1:]), delay)
            for local in (False, True):
                timing = project(plan, heads, costs, links, paired=paired, local_first=local)
                yield DirectChoice(paired, local, max(timing.end_us))

    def choose(self, plan, heads):
        selected = self._resident(plan, heads)
        if self.stream is not None:
            costs, delay = self.costs[2]
            ranks = plan.rank_to_pe
            links = dict.fromkeys(zip(ranks, ranks[1:]), delay)
            elapsed = max(project(plan, heads, costs, links, stream=self.stream).end_us)
            if elapsed <= 0.95 * selected.end_us:
                return DirectChoice(False, False, elapsed, stream=True)
        return selected

    def _resident(self, plan, heads):
        options = list(self.options(plan, heads))
        best = min(x.end_us for x in options)
        # Preserve the default below the existing 5% screening margin.
        # Prefer fewer changes within 2% of the fastest projection.
        if best > 0.95 * options[0].end_us:
            return options[0]
        return next(x for x in options if x.end_us <= min(1.02 * best, 0.95 * options[0].end_us))
