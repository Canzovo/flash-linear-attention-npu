"""Pair relay_batch profiles, validating every rank and both phases.

Repeat --pair REFERENCE FUSED for disjoint subsets. Missing or invalid profiles
are never counted as a speedup. A candidate is a bit-exact observation only.
Pass --matrix 16k to report the independent 140-case collection, without a
group pass threshold. Untagged plans belong to the main matrix.
"""
import argparse
import csv
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import re

from relay_batch import MATRICES, folder, matrix, read_json
from relay_case import partition
from relay_profile import NAMES, PHASES, PREPARE
from relay_report import PIPES, STAGES, checked_number


FUSED = "FlashKdaCpA2"
DURATION = "Task Duration(us)"
START = "Task Start Time(us)"
INFO = ("case", "nodes", "cp", "hv", "tokens", "layout", "cu", "target_ratio")
SUMMARY = (*INFO, "status", "reason", "base_slowest_rank", "base_us", "fused_slowest_rank", "fused_us",
           "ratio", "reduction", "base_start_spread_us", "fused_start_spread_us", "same_device",
           "exact", "base_repeat_exact", "repeat_exact", "max_rel_l2", "max_abs", "single_kernel")
PER_RANK = ("case", "rank", "phase", "seed", "base_us", "fused_us", "ratio", *STAGES, "fused_kernel_us",
            "fused_extra_us", "fused_extra_tasks", "same_device", "exact", "base_repeat_exact", "repeat_exact",
            "rel_l2", "max_abs", "input_sha256", "base_sha256", "fused_sha256")
PIPE = ("case", "rank", "variant", "task", "OP Type", DURATION, *PIPES)


class Invalid(ValueError):
    """A short, path-free reason for rejecting data."""


def require(test, reason):
    if not test:
        raise Invalid(reason)


def load_plan(root, variant, cases, suite="main"):
    plan = read_json(root / "plan.json")
    require(plan.get("matrix", "main") == suite, "incompatible matrix")
    names = plan["cases"]
    require(plan["variant"] == variant and type(plan["seed"]) is int, "invalid plan")
    require(names and len(set(names)) == len(names) and set(names) <= cases.keys(), "invalid case selection")
    require(len({(cases[n]["nodes"], cases[n]["cp"]) for n in names}) == 1, "mixed topologies")
    return plan


def stage(name):
    if name == FUSED:
        return "fused"
    return next((v for k, v in NAMES.items() if name.startswith(k)), "other")


def split_events(rows, count):
    blocks = []
    current = None
    for row in rows:
        name = row["OP Type"].strip()
        if name == "Sin":
            require(current is None, "nested start marker")
            current = []
        elif name == "Cos":
            require(current, "unpaired or empty end marker")
            blocks.append(current)
            current = None
        elif current is not None:
            current.append(row)
        else:
            require(stage(name) == "other", "operator outside markers")
    require(current is None and len(blocks) == count, "incomplete or extra measurements")
    return blocks


@lru_cache(maxsize=64)
def events(directory, names):
    if not (directory / "application.ok").is_file():
        raise FileNotFoundError
    files = list((directory / "trace").glob("**/mindstudio_profiler_output/op_summary_*.csv"))
    if not files:
        raise FileNotFoundError
    require(len(files) == 1, "ambiguous op_summary")
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        keys = [(name, phase) for name in names for phase in PHASES]
        return dict(zip(keys, split_events(csv.DictReader(f), len(keys))))


def measure(block, case, rank, variant):
    base = variant == "reference"
    local, pre, post = partition(list(map(int, case["cu"].split())), rank, case["tokens"])
    planned = ["prepare"] + ["summary"] * bool(post) + ["allgather"] + ["prefix"] * bool(pre) + ["fwdh", "finalize"]
    times = dict.fromkeys((*STAGES, "fused_us"), Decimal(0))
    devices, stages, pipe = set(), [], []
    for i, op in enumerate(block):
        name = op["OP Type"].strip()
        require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name), "invalid OP Type")
        op_stage = stage(name)
        dt = checked_number(op[DURATION])
        require(dt > 0, "empty duration")
        if op_stage != "other":
            stages.append(op_stage)
        times[f"{op_stage}_us"] += dt
        devices.add(op["Device_id"].strip())
        if name in (PREPARE, FUSED):
            shape = f"1,{case['hv']},{case['tokens']},128"
            dims = op["Input Shapes"].strip(' "').split(";")
            require(dims.count(shape) == 4 and dims[6 if base else 8] == str(len(local)),
                    "profile shape or local boundary mismatch")
        fields = {"OP Type": name, DURATION: dt}
        for key in PIPES:
            value = (op.get(key) or "").strip()
            fields[key] = "" if value in ("", "N/A", "NA", "-") else checked_number(value)
        pipe.append(dict(case=case["case"], rank=rank, variant=variant, task=i, **fields))
    require(stages == (planned if base else ["fused"]), "wrong kernel or collective sequence")
    require(len(devices) == 1 and next(iter(devices)).isdigit(), "invalid device metadata")
    return dict(total=sum(times.values()), start=checked_number(block[0][START]), device=devices.pop(),
                times=times, pipe=pipe)


def read_side(root, plan, case, names, rank):
    directory = folder(root, case["hv"], rank)
    blocks = events(directory, names)
    previous = None
    values = {}
    for phase in PHASES:
        key = case["case"], phase
        meta = read_json(directory / f"{case['case']}-{phase}.json")
        expected = dict(case=case["case"], rank=rank, variant=plan["variant"], phase=phase, finite=True,
                        edges=list(map(int, case["cu"].split())), seed=plan["seed"] + rank)
        require(all(meta[k] == v for k, v in expected.items()), "invalid metadata or nonfinite output")
        for field in ("sha256", "input_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", meta[field]), "invalid digest")
        repeated = None
        if previous:
            require(meta["input_sha256"] == previous["input_sha256"], "changed input between phases")
            repeated = meta["sha256"] == previous["sha256"]
        require(meta["repeat_exact"] is repeated, "inconsistent repeat flag")
        previous = meta
        values[phase] = (meta, measure(blocks[key], case, rank, plan["variant"]))
    return values


def compare(case, sides, cases):
    rows, pipe = [], []
    starts = {"base": [], "fused": []}
    for rank in range(case["cp"]):
        parts = []
        for root, plan in sides:
            names = tuple(name for name in plan["cases"] if cases[name]["hv"] == case["hv"])
            parts.append(read_side(root, plan, case, names, rank))
        for phase in PHASES:
            (base, b), (got, f) = (p[phase] for p in parts)
            require(base["input_sha256"] == got["input_sha256"] and base["seed"] == got["seed"],
                    "input mismatch")
            require(got["reference_sha256"] == base["sha256"], "reference digest mismatch")
            exact = base["sha256"] == got["sha256"]
            rel, peak = checked_number(got["rel_l2"]), checked_number(got["max_abs"])
            require(got["exact"] is exact and (not exact or (rel == peak == 0)), "inconsistent error metrics")
            rows.append(dict(case=case["case"], rank=rank, phase=phase, seed=base["seed"],
                             base_us=b["total"], fused_us=f["total"], ratio=f["total"] / b["total"],
                             **{k: b["times"][k] for k in STAGES}, fused_kernel_us=f["times"]["fused_us"],
                             fused_extra_us=f["times"]["other_us"], fused_extra_tasks=len(f["pipe"]) - 1,
                             same_device=b["device"] == f["device"], exact=exact,
                             base_repeat_exact=base["repeat_exact"], repeat_exact=got["repeat_exact"],
                             rel_l2=rel, max_abs=peak, input_sha256=base["input_sha256"],
                             base_sha256=base["sha256"], fused_sha256=got["sha256"]))
            if phase == "measured":
                pipe.extend(b["pipe"] + f["pipe"])
                starts["base"].append(b["start"])
                starts["fused"].append(f["start"])

    measured = [row for row in rows if row["phase"] == "measured"]
    result = dict(exact=all(r["exact"] for r in rows), same_device=all(r["same_device"] for r in rows),
                  max_rel_l2=max(r["rel_l2"] for r in rows), max_abs=max(r["max_abs"] for r in rows),
                  single_kernel=all(r["fused_extra_tasks"] == 0 for r in rows))
    for key in ("base_repeat_exact", "repeat_exact"):
        result[key] = all(row[key] for row in measured)
    for prefix, times in starts.items():
        field = f"{prefix}_us"
        slowest = max(measured, key=lambda r: r[field])
        result[field] = slowest[field]
        result[f"{prefix}_slowest_rank"] = slowest["rank"]
        # Host timestamps from distinct nodes need not share an origin.
        if case["nodes"] == 1:
            result[f"{prefix}_start_spread_us"] = max(times) - min(times)
    ratio = result["fused_us"] / result["base_us"]
    eligible = all(result[k] for k in ("same_device", "exact", "base_repeat_exact", "repeat_exact", "single_kernel"))
    status = "candidate" if ratio <= case["target_ratio"] else "miss"
    result.update(status=status if eligible else "not_eligible", ratio=ratio, reduction=1 - ratio)
    return result, rows, pipe


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(pairs, out, suite="main"):
    events.cache_clear()
    cases = matrix(suite)
    summary = {name: dict(status="not_measured", **{k: c[k] for k in INFO}) for name, c in cases.items()}
    ranks, pipes = [], []
    errors = (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError, IndexError, csv.Error)
    bad_plans = 0
    for index, (ref, trial) in enumerate(pairs, 1):
        try:
            fplan = load_plan(trial, "fused", cases, suite)
        except errors:
            print(f"pair {index} missing or invalid fused plan")
            bad_plans += 1
            continue
        try:
            bplan = load_plan(ref, "reference", cases, suite)
        except errors:
            bplan = None
        for name in fplan["cases"]:
            row = summary[name]
            require(row["status"] == "not_measured", f"duplicate case {name}")
            try:
                require(bplan and name in bplan["cases"], "missing reference plan or case")
                result, rs, ps = compare(cases[name], ((ref, bplan), (trial, fplan)), cases)
            except errors as exc:
                if isinstance(exc, FileNotFoundError):
                    row.update(status="missing", reason="missing profile, completion marker or record")
                else:
                    row.update(status="invalid", reason=str(exc) if isinstance(exc, Invalid) else "invalid data")
            else:
                row.update(result)
                ranks.extend(rs)
                pipes.extend(ps)
    out.mkdir(exist_ok=False, parents=True)
    write_csv(out / "summary.csv", SUMMARY, summary.values())
    write_csv(out / "per_rank.csv", PER_RANK, ranks)
    write_csv(out / "pipe.csv", PIPE, pipes)
    states = [r["status"] for r in summary.values()]
    if suite == "main":
        target = (len(states) * 4 + 4) // 5
        print(f"A2 candidates {states.count('candidate')}/{len(states)} (80% requires {target})")
    else:
        measured = [r for r in summary.values() if "ratio" in r]
        eligible = [r for r in measured if r["status"] in ("candidate", "miss")]
        counts = dict(matrix=suite, total=len(states), measured=len(measured),
                      exact=sum(r["exact"] for r in measured), eligible=len(eligible),
                      candidates=states.count("candidate"), regressions=sum(r["ratio"] > 1 for r in eligible),
                      not_eligible=states.count("not_eligible"), invalid=states.count("invalid"),
                      missing=states.count("missing"), not_measured=states.count("not_measured"),
                      invalid_plans=bad_plans)
        write_csv(out / "coverage.csv", list(counts), [counts])
        print(f"A2 16K candidates {counts['candidates']}/{len(states)}, "
              f"measured {len(measured)}, eligible regressions {counts['regressions']}")
    print(" ".join(f"{s}={states.count(s)}" for s in sorted(set(states))))
    return int(bool(bad_plans or {"invalid", "missing", "not_eligible"}.intersection(states)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", choices=MATRICES, default="main")
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(report(args.pair, args.out, args.matrix))
