"""Pair relay_case profiles with the P0 matrices without changing their acceptance status.

Use --pair REFERENCE FUSED once per measurement and choose a fresh --out directory.
The two sides must come from the same configuration and input seeds. A candidate
is a reproducible, bit-exact observation, not a formal accuracy or performance verdict.
"""

import argparse
from contextlib import redirect_stdout
import csv
from decimal import Decimal
import json
from pathlib import Path
import re

from relay_profile import FINALIZE, PHASES, PREPARE, duration, report


DOCS = Path(__file__).resolve().parents[1] / "docs"
PIPES = (
    "aicore_time(us)", "aic_mac_time(us)", "aic_scalar_time(us)", "aic_mte1_time(us)",
    "aic_mte2_time(us)", "aic_fixpipe_time(us)", "aiv_time(us)", "aiv_vec_time(us)",
    "aiv_scalar_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)", "cube_utilization(%)",
)
CONFIG = ("cp", "hv", "tokens", "layout", "edges")
STAGES = ("prepare_us", "summary_us", "allgather_us", "prefix_us", "fwdh_us", "finalize_us", "other_us")


def matrix_index(soc, nodes, *, files=("matrix.csv", "matrix_16k.csv")):
    cases = {}
    for name in files:
        with (DOCS / name).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["soc"] != soc or int(r["nodes"]) != nodes:
                    continue
                if (r["hk"] != r["hv"] or r["layout"] != "contiguous" or r["tensor_layout"] != "BNSD"
                        or r["dtype"] != "BF16" or r["profile_id"] != "P0" or r["baseline"] != "multistage_CP"):
                    continue
                layout = "packed" if int(r["packed"]) else "dense"
                key = (int(r["cp"]), int(r["hv"]), int(r["local_tokens"]), layout,
                       tuple(map(int, r["cu"].split())))
                if key in cases:
                    raise ValueError(f"ambiguous matrix entry for {key}")
                cases[key] = dict(case=r["case"], matrix=name, soc=soc, nodes=nodes,
                                  cp=key[0], hv=key[1], tokens=key[2], layout=layout, cu=r["cu"],
                                  target_ratio=Decimal(r["target_ratio"]))
    return cases


def metadata(directory, variant, phase, rank):
    record = json.loads((directory / f"{variant}-{phase}-rank{rank}.json").read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) or record["finite"] is not True:
        raise ValueError(f"invalid {variant} {phase} output for rank {rank}")
    return record


def checked_number(value):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("expected a finite, non-negative measurement")
    return number


def measured_ops(directory, variant, rank, fused_op, total):
    # Slice the same prepare-to-finalize interval as relay_profile.report.
    files = list((directory / f"rank{rank}").glob("**/mindstudio_profiler_output/op_summary_*.csv"))
    if len(files) != 1:
        raise ValueError(f"expected one {variant} profile for rank {rank}")
    with files[0].open(encoding="utf-8-sig", newline="") as source:
        ops = list(csv.DictReader(source))
    names = [r["OP Type"].strip() for r in ops]
    start_op = PREPARE if variant == "reference" else fused_op
    _, start = [i for i, name in enumerate(names) if name == start_op]
    end = names.index(FINALIZE, start) if variant == "reference" else start
    block = ops[start:end + 1]
    if duration(block) != total:
        raise ValueError(f"inconsistent {variant} duration for rank {rank}")
    devices = {str(row.get("Device_id", "")).strip() for row in block} - {"", "N/A"}
    if len(devices) > 1:
        raise ValueError(f"multiple devices recorded for {variant} rank {rank}")
    details = []
    for index, op in enumerate(block):
        name = op["OP Type"].strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("unexpected operator type in profile")
        fields = {"OP Type": name, "Task Duration(us)": checked_number(op["Task Duration(us)"])}
        for key in PIPES:
            value = (op.get(key) or "").strip()
            fields[key] = "" if value in ("", "N/A", "NA", "-") else checked_number(value)
        details.append(dict(rank=rank, variant=variant, task=index, **fields))
    return devices, details


def compare_pair(pair_id, reference, fused, cases, fused_op):
    with redirect_stdout(None):  # Directory labels are private.
        timing = [{(r["phase"], r["rank"]): r for r in report(directory, fused_op)}
                  for directory in (reference, fused)]
    first = metadata(reference, "reference", "warmup", 0)
    key = (first["cp"], first["hv"], first["tokens"], first["layout"], tuple(first["edges"]))
    if key not in cases:
        raise ValueError(f"pair {pair_id} does not match a P0 matrix case")
    info = dict(pair=pair_id, **cases[key])
    values, pipes = [], []
    for rank in range(first["cp"]):
        previous = [None, None]
        for phase in PHASES:
            where = f"pair {pair_id} rank {rank} {phase}"
            base = metadata(reference, "reference", phase, rank)
            got = metadata(fused, "fused", phase, rank)
            if any(record[k] != first[k] for k in CONFIG for record in (base, got)):
                raise ValueError(f"{where}: configuration mismatch")
            if base["seed"] != got["seed"] or base["seed"] != first["seed"] + rank:
                raise ValueError(f"{where}: input seed mismatch")
            if base["sha256"] != got["reference_sha256"]:
                raise ValueError(f"{where}: baseline SHA-256 mismatch")
            for i, record in enumerate((base, got)):
                repeated = None if previous[i] is None else previous[i] == record["sha256"]
                if record["repeat_exact"] is not repeated:
                    raise ValueError(f"{where}: inconsistent repeat_exact")
                previous[i] = record["sha256"]
            exact = base["sha256"] == got["sha256"]
            rel, peak = checked_number(got["rel_l2"]), checked_number(got["max_abs"])
            if got["exact"] is not exact or (exact and (rel or peak)):
                raise ValueError(f"{where}: inconsistent exact comparison")
            b, f = (side[phase, rank] for side in timing)
            row = dict(info, phase=phase, rank=rank, seed=base["seed"], base_us=b["total_us"],
                       fused_us=f["total_us"], ratio=f["total_us"] / b["total_us"],
                       base_repeat_exact=base["repeat_exact"], repeat_exact=got["repeat_exact"],
                       exact=exact, rel_l2=rel, max_abs=peak, base_sha256=base["sha256"],
                       fused_sha256=got["sha256"], same_device="", **{k: b[k] for k in STAGES})
            if phase == "measured":
                devices = []
                for source, metrics in ((reference, b), (fused, f)):
                    ids, detail = measured_ops(source, metrics["variant"], rank, fused_op, metrics["total_us"])
                    devices.append(ids)
                    pipes.extend(dict(info, **task) for task in detail)
                row["same_device"] = devices[0] == devices[1] if all(devices) else "unknown"
            values.append(row)

    measured = [r for r in values if r["phase"] == "measured"]
    base_max = max(measured, key=lambda r: r["base_us"])
    fused_max = max(measured, key=lambda r: r["fused_us"])
    ratio = fused_max["fused_us"] / base_max["base_us"]
    base_repeat = all(r["base_repeat_exact"] for r in measured)
    repeat = all(r["repeat_exact"] for r in measured)
    exact = all(r["exact"] for r in values)
    same = all(r["same_device"] is True for r in measured)
    comparison = "faster" if ratio < 1 else "slower" if ratio > 1 else "equal"
    eligible = exact and base_repeat and repeat and same
    target = "not_eligible" if not eligible else "candidate" if ratio <= info["target_ratio"] else "miss"
    summary = dict(info, base_slowest_rank=base_max["rank"], base_us=base_max["base_us"],
                   fused_slowest_rank=fused_max["rank"], fused_us=fused_max["fused_us"], ratio=ratio,
                   comparison=comparison, same_devices=same, base_repeat_exact=base_repeat,
                   repeat_exact=repeat, exact=exact, rel_l2=max(r["rel_l2"] for r in values),
                   max_abs=max(r["max_abs"] for r in values), target_result=target)
    return values, summary, pipes


def aggregate(args):
    cases = matrix_index(args.soc, args.nodes)
    tables = {"per_rank.csv": [], "summary.csv": [], "pipe.csv": []}
    for i, (base, fused) in enumerate(args.pair, 1):
        ranks, summary, pipes = compare_pair(i, base, fused, cases, args.fused_op)
        tables["per_rank.csv"].extend(ranks)
        tables["summary.csv"].append(summary)
        tables["pipe.csv"].extend(pipes)
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in tables):
        raise FileExistsError("use a fresh --out directory to preserve existing reports")
    for name, rows in tables.items():
        with (args.out / name).open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for s in tables["summary.csv"]:
        print(f"{s['pair']} {s['case']} base={s['base_us']} us fused={s['fused_us']} us "
              f"ratio={s['ratio']:.6f} exact={s['exact']} target={s['target_result']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", type=Path, nargs=2, metavar=("REFERENCE", "FUSED"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--soc", choices=("A2", "A3"), default="A2")
    parser.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fused-op", default="FlashKdaCpA2")
    aggregate(parser.parse_args())
