"""Parse per-rank msprof CSVs from relay_case.py --profile.

Pass a reference run directory and/or fused run directories as arguments.
Use --csv to save both phases, or --self-test for CPU-only parser tests.
"""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import unittest


PHASES = ("warmup", "measured")
PREPARE = "ChunkKdaFwdPrepare"
FINALIZE = "ChunkKdaFwdFinalize"
FWD_H = "ChunkFwdH"
GATHER = "hcom_allGather_"
NAMES = {
    PREPARE: "prepare",
    "PreProcessFwdKernelMerged": "summary",
    GATHER: "allgather",
    "MergeFwdBwdKernel": "prefix",
    FWD_H: "fwdh",
    FINALIZE: "finalize",
}


def duration(rows):
    values = [Decimal(row["Task Duration(us)"].strip()) for row in rows]
    if not all(value.is_finite() and value >= 0 for value in values) or sum(values) <= 0:
        raise ValueError(f"invalid task durations: {values}")
    return sum(values)


def parse_rank(rows, variant, fused_op):
    """Exclude barriers and unrelated setup tasks. Include baseline packing and copies."""
    base = variant == "reference"
    names = [row["OP Type"].strip() for row in rows]
    starts = [i for i, name in enumerate(names) if name == (PREPARE if base else fused_op)]
    if len(starts) != 2:
        raise ValueError(f"expected warmup and measured calls, found {len(starts)}")
    result = []
    for start, limit in zip(starts, [starts[1], len(rows)]):
        end = start
        if base:
            end = names.index(FINALIZE, start, limit)
            block = names[start:end + 1]
            if block.count(GATHER) != 1 or block.count(FWD_H) != 1 or block.index(GATHER) > block.index(FWD_H):
                raise ValueError("expected one AllGather before one ChunkFwdH")
        timed = rows[start:end + 1]
        sums = {f"{key}_us": Decimal(0) for key in [*NAMES.values(), "other", "fused"]}
        for op in timed:
            name = op["OP Type"].strip()
            key = next((key for tag, key in NAMES.items() if name.startswith(tag)), "other") if base else "fused"
            sums[f"{key}_us"] += Decimal(op["Task Duration(us)"].strip())
        result.append(dict(total_us=duration(timed), **sums))
    return result


def slowest(rows):
    return max(rows, key=lambda row: row["total_us"])


def report(directory, fused_op):
    files = list(directory.glob("*-measured-rank0.json"))
    if len(files) != 1:
        raise ValueError(f"{directory}: missing or ambiguous rank 0 metadata")
    meta = json.loads(files[0].read_text())
    variant = meta["variant"]
    if variant not in ("reference", "fused") or meta["cp"] not in (2, 4, 8):
        raise ValueError(f"unsupported variant or world size in {files[0]}")
    phases = {phase: [] for phase in PHASES}
    for rank in range(meta["cp"]):
        paths = list((directory / f"rank{rank}").glob("**/mindstudio_profiler_output/op_summary_*.csv"))
        if len(paths) != 1:
            raise ValueError(f"{directory}: rank {rank} has {len(paths)} op_summary files")
        with paths[0].open(encoding="utf-8-sig", newline="") as source:
            timing = parse_rank(list(csv.DictReader(source)), variant, fused_op)
        for phase, times in zip(PHASES, timing):
            record = json.loads((directory / f"{variant}-{phase}-rank{rank}.json").read_text())
            if (record["rank"] != rank or record["phase"] != phase or
                    any(record[k] != meta[k] for k in ("variant", "cp", "hv", "tokens", "layout", "edges"))):
                raise ValueError(f"{directory}: inconsistent {phase} rank {rank} metadata")
            if not record["finite"]:
                raise ValueError(f"{directory}: non-finite {phase} rank {rank} output")
            phases[phase].append(dict(run=directory.name, variant=variant, cp=meta["cp"], hv=meta["hv"],
                                      tokens=meta["tokens"], layout=meta["layout"], phase=phase, rank=rank,
                                      **times, exact=record.get("exact"), repeat_exact=record["repeat_exact"],
                                      rel_l2=record.get("rel_l2"), max_abs=record.get("max_abs")))
    for phase, ranks in phases.items():
        worst = slowest(ranks)
        for row in ranks:
            row.update(slowest_rank=worst["rank"], slowest_us=worst["total_us"])
            yield row
        totals = ", ".join(f"r{r['rank']}={r['total_us']}" for r in ranks)
        print(f"{directory.name} {variant} cp={meta['cp']} hv={meta['hv']} T={meta['tokens']} "
              f"{phase} {totals} slowest=r{worst['rank']} {worst['total_us']} us")


class TestProfile(unittest.TestCase):
    @staticmethod
    def event(op, us):
        return {"OP Type": op, "Task Duration(us)": str(us)}

    def test_reference(self):
        event = self.event
        call = [event(PREPARE, "1.20"), event("ZerosLike", "0.05"), event(GATHER, 2),
                event("MergeFwdBwdKernel_1", 3), event(FWD_H, 4), event(FINALIZE, 5)]
        rows = [event("hcom_allReduce_", 200), *call, event("Pack", 300), *call]
        data = parse_rank(rows, "reference", "")
        self.assertEqual(data[1]["total_us"], Decimal("15.25"))
        self.assertEqual(data[1]["other_us"], Decimal("0.05"))
        self.assertEqual(data[1]["prefix_us"], 3)
        with self.assertRaises(ValueError):
            parse_rank([r for r in rows if r["OP Type"] != GATHER], "reference", "")

    def test_fused(self):
        events = [self.event("FlashKdaCpA2", 99), self.event("Pack", 300),
                  self.event("FlashKdaCpA2", "6.70")]
        records = parse_rank(events, "fused", "FlashKdaCpA2")
        self.assertEqual(records[1]["fused_us"], Decimal("6.70"))
        self.assertEqual(slowest([records[1], {"total_us": 7}])["total_us"], 7)
        with self.assertRaises(ValueError):
            parse_rank(events[:2], "fused", "FlashKdaCpA2")
        with self.assertRaises(ValueError):
            parse_rank([*events[:2], self.event("FlashKdaCpA2", -1)], "fused", "FlashKdaCpA2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--fused-op", default="FlashKdaCpA2")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=["relay_profile.py"])
    if not args.runs:
        parser.error("supply at least one relay_case.py --out directory")
    rows = [row for run in args.runs for row in report(run, args.fused_op)]
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
