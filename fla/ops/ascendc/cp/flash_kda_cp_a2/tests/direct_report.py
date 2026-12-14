"""Audit a direct SHMEM run against the matched NPU three-stage CP run."""
import argparse
import csv
from decimal import Decimal as D
import json
from pathlib import Path
from statistics import median

from direct_cp import plan
import relay_batch_report as report


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def host_windows(trace, jobs, fused, inline=False, init_markers=False):
    with trace.open(encoding="utf-8") as f:
        events = json.load(f, parse_float=D)

    def start(x):
        return D(x["ts"])

    def finish(x):
        return start(x) + D(x["dur"])

    apis = [x for x in events if x["ph"] == "X" and x["name"].startswith("AscendCL@")]
    require(not any("aclrtValueWait" in x["name"] or "aclrtValueWrite" in x["name"] for x in apis),
            "unexpected external pre-submit fence")
    collectives = [x["name"] for x in apis if x["name"].startswith("AscendCL@hcom_")]
    expected = [] if fused else ["AscendCL@hcom_allGather_"] * (2 * len(jobs))
    require(collectives == expected, ("unexpected host collectives", set(collectives)))
    sync = "AscendCL@aclrtSynchronizeDeviceWithTimeout"
    sin, cos = "AscendCL@aclnnInplaceSin", "AscendCL@aclnnInplaceCos"
    query = "AscendCL@" + ("aclnnFlashKdaCpA2" if fused else "aclnnChunkKdaFwdPrepare") + "GetWorkspaceSize"
    last = "AscendCL@" + ("aclnnFlashKdaCpA2" if fused else "aclnnChunkKdaFwdFinalize")
    tracked = {sync, sin, cos, query, last}
    rows = sorted((x for x in apis if x["name"] in tracked), key=start)
    if init_markers:
        # Consume only one verified, otherwise empty, instrumentation pair.
        j = next(i for i,x in enumerate(rows) if x["name"] != sync)
        a, b, c = rows[j:j+3]
        require((a["name"], b["name"], c["name"]) == (sin, cos, sync)
                and a["tid"] == b["tid"] and a["pid"] == b["pid"] == c["pid"]
                and finish(a) <= start(b) and finish(b) <= start(c)
                and finish(c) <= start(rows[j+3]), "incorrect marker initialization")
        rows = rows[j+3:]
    flags = [x["name"] for x in rows]
    anchors = [i for i, value in enumerate(flags) if value == sin]
    if fused and inline and init_markers:
        require(len(anchors)==flags.count(cos)==flags.count(last)==2*len(jobs),
                "missing rolling anchors")
        spans=[]
        consumed = set()
        for k,j in enumerate(anchors):
            job = jobs[k//2]
            close = flags.index(cos,j)
            seq = rows[j:close+1]
            measured = bool(k % 2)
            names = [e["name"] for e in seq]
            needs = k == 0
            if measured:
                require(names==[sin,sync,last,query,sync,cos],(job["case"],"unexpected measured schedule",names))
            else:
                first_cost=D(0)
                if needs:
                    lo=0 if not k else flags.index(cos,anchors[k-1])+1
                    early=[i for i in range(lo,j) if flags[i]==query]
                    require(len(early)==1,(job["case"],"missing initial plan",early))
                    e=rows[early[0]]
                    require(e["tid"]==seq[1]["tid"] and e["pid"]==seq[1]["pid"]
                            and finish(e)<=start(seq[0]) and (not k or finish(rows[lo-1])<=start(e)),
                            (job["case"],"initial plan outside session"))
                    consumed.add(early[0])
                    first_cost=D(e["dur"])
                    require(names==[sin,last,query,cos],(job["case"],"first plan not consumed",names))
                elif job["hv"] != jobs[k//2-1]["hv"]:
                    require(names==[sin,query,last,query,cos],(job["case"],"missing resize query",names))
                else:
                    require(names in ([sin,query,last,query,cos],[sin,last,query,cos]),
                            (job["case"],"warm schedule",names))
            consumed.update(range(j,close+1))
            require(len({e["pid"] for e in seq})==1 and seq[0]["tid"]==seq[-1]["tid"] and
                    len({e["tid"] for e in seq[1:-1]})==1 and
                    all(finish(a)<=start(b) for a,b in zip(seq,seq[1:])), "threads/order")
            if measured:
                _,left,launch,prep,right,_=seq
                spans.append(dict(begin=finish(left),query=start(prep),launch=start(launch),end=finish(right),
                                  to_query_us=start(prep)-finish(left),
                                  to_launch_us=start(launch)-finish(left),
                                  post_query_us=D(prep["dur"]),context_query_us=first_cost,
                                  submit_us=start(right)-finish(left),sync_us=D(right["dur"]),
                                  e2e_us=finish(right)-finish(left)))
        require(all(i in consumed or name==sync for i,name in enumerate(flags)), "extra query or launch")
        return spans
    require(len(anchors) == flags.count(cos) == flags.count(query) == flags.count(last) == 2 * len(jobs),
            "incomplete host anchors")
    spans = []
    # The consumer queue may process Cos after the caller has begun
    # preparing the next warmup. Check the two threads independently.
    launches = [x for x in rows if x["name"] in (sin, last, cos)]
    require([x["name"] for x in launches] == [sin, last, cos] * (2 * len(jobs)),
            "launch thread marker mismatch")
    queries = [x for x in rows if x["name"] == query]
    for j, (job, i) in enumerate(zip(jobs, anchors[1::2])):
        require(flags[i:i+5] == [sin, sync, query, last, sync],
                (job["case"], "unexpected host event order", flags[i:i+6]))
        marker, left, prep, kernel, right = rows[i:i+5]
        close = launches[6*j+5]
        require(prep is queries[2*j+1] and kernel is launches[6*j+4] and
                marker["tid"] == close["tid"] and
                kernel["tid"] == (prep["tid"] if inline else marker["tid"]) and
                len({e["pid"] for e in (marker, left, prep, kernel, right, close)}) == 1 and
                finish(right) <= start(close), "measured phase mismatch")
        if rows[i+5] is not close:
            require(j+1 < len(jobs) and rows[i+5] is queries[2*j+2] and rows[i+6] is close and
                    start(rows[i+5]) >= finish(right) and rows[i+5]["tid"] == right["tid"],
                    "extra event before matching end marker")
        require(left["tid"] == right["tid"] == prep["tid"] and left["pid"] == right["pid"],
                "sync thread changed")
        require(finish(left) <= start(prep) < finish(kernel) <= start(right) <= finish(right),
                "inconsistent host interval")
        spans.append(dict(begin=finish(left), query=start(prep), launch=start(kernel), end=finish(right),
                          to_launch_us=start(kernel)-finish(left),
                          to_query_us=start(prep)-finish(left),
                          submit_us=start(right)-finish(left), sync_us=D(right["dur"]),
                          e2e_us=finish(right)-finish(left)))
    return spans


def parse(root, rank, jobs, variant, inline=False, init_markers=False):
    folder = root / f"rank{rank}"
    require((folder / "complete.ok").is_file(), (variant, rank, "session close failed"))
    trace, = (folder / "trace").glob("**/mindstudio_profiler_output/msprof_*.json")
    ops, = trace.parent.glob("op_summary_*.csv")
    rows = read_csv(ops)
    fused = variant == "fused"
    hcom = [x["OP Type"].strip() for x in rows if x["OP Type"].strip().startswith("hcom_")]
    require(hcom == ([] if fused else ["hcom_allGather_"] * (2 * len(jobs))),
            "unexpected device collective")
    if init_markers:
        j = next(i for i,x in enumerate(rows) if x["OP Type"].strip() in ("Sin","Cos"))
        require([x["OP Type"].strip() for x in rows[j:j+2]] == ["Sin","Cos"]
                and rows[j]["Device_id"] == rows[j+1]["Device_id"], "invalid device warm markers")
        rows = rows[:j] + rows[j+2:]
    blocks = report.split_events(rows, 2 * len(jobs))
    windows = host_windows(trace, jobs, fused, inline, init_markers)
    out = []
    for j, job in enumerate(jobs):
        k = job["case"]
        item = json.loads((folder / (k + ".json")).read_text())
        require(item["case"] == k and item["rank"] == rank and item["finite"]
                and item["repeat_exact"] and item["sha256"] == item["warm_sha256"],
                (k, rank, "invalid outputs"))
        case = dict(job, cu=" ".join(map(str, job["edges"])))
        warm, measured = [report.measure(b, case, rank, variant) for b in blocks[j*2:j*2+2]]
        require(warm["device"] == measured["device"], "device changed")
        if fused:
            require(len(measured["pipe"]) == len(warm["pipe"]) == 1, "extra fused task")
        item.update(windows[j], device=measured["device"], task_us=measured["total"],
                    warmup_task_us=warm["total"], pipe=measured["pipe"])
        out.append(item)
    return out


def compare(prefix, n, suite, prepared=False, warm_allocator=False, inline_fused=False, init_markers=False):
    jobs = plan(n, suite)
    variants = {}
    for tag, variant in (("base", "reference"), ("fused", "fused")):
        use_prefix=prefix
        root = Path(f"{use_prefix}{suite}_{variant}{n}")
        expected = dict(variant=variant, suite=suite, jobs=jobs)
        if prepared:
            expected["prepared"] = True
        if init_markers:
            expected["init_markers"] = True
        if warm_allocator:
            require(prepared, "allocator warmup requires prepared fixtures")
            expected["warm_allocator"] = True
        require(json.loads((root / "plan.json").read_text()) == expected,
                "plan mismatch")
        variants[tag] = [parse(root, rank, jobs, variant, inline_fused and tag == "fused", init_markers) for rank in range(n)]
    results, detail, stages = [], [], []
    for pos, job in enumerate(jobs):
        k = job["case"]
        row = {c: v for c, v in job.items() if c != "edges"}
        row["cu"] = " ".join(map(str, job["edges"]))
        for rank in range(n):
            base, fused = (variants[tag][rank][pos] for tag in ("base", "fused"))
            for c in ("case", "rank", "device", "input_sha256", "sha256", "warm_sha256"):
                require(base[c] == fused[c], (k, rank, "pair mismatch", c))
            record = dict(case=k, rank=rank, device=base["device"], input_sha256=base["input_sha256"],
                          output_sha256=base["sha256"])
            for tag, part in (("base", base), ("fused", fused)):
                for c, val in part.items():
                    if c.endswith("_us"):
                        record[tag+"_"+c] = val
                stages.extend(part["pipe"])
            detail.append(record)
        for tag in ("base", "fused"):
            a = [r[pos] for r in variants[tag]]
            for key in ("task", "e2e"):
                slow = max(a, key=lambda x: x[key+"_us"])
                row[tag+"_"+key+"_us"] = slow[key+"_us"]
                row[tag+"_"+key+"_rank"] = slow["rank"]
            row[tag+"_submit_us"] = slow["submit_us"]
            row[tag+"_sync_us"] = slow["sync_us"]
            # Diagnostic only. Within one host, compare queue time and
            # the first op-specific Host API; never align NPU clocks.
            row[tag+"_start_delta_us"] = max(x["begin"] for x in a) - min(x["begin"] for x in a)
            row[tag+"_query_delta_us"] = max(x["query"] for x in a) - min(x["query"] for x in a)
            row[tag+"_launch_delta_us"] = max(x["launch"] for x in a) - min(x["launch"] for x in a)
            row[tag+"_group_us"] = max(x["end"] for x in a) - min(x["begin"] for x in a)
            row[tag+"_lag_launch_us"] = D(0)
            if job["lag_us"]:
                lag = a[job["lag_rank"]]
                row[tag+"_lag_launch_us"] = lag["launch"]-min(x["launch"] for x in a if x is not lag)
                require(lag["to_launch_us"] >= job["lag_us"] - 10, "missing delay")
        for key in ("task", "e2e", "group"):
            row[key+"_speedup"] = row["base_"+key+"_us"]/row["fused_"+key+"_us"]
        row["exact"] = True
        results.append(row)
    return results, detail, stages

def summary(rows, group, metric):
    speed = [r[metric+"_speedup"] for r in rows]
    sums = [sum(r[side+"_"+metric+"_us"] for r in rows) for side in ("base", "fused")]
    return dict(group=group, metric=metric, cases=len(rows),
                base_mean_us=round(sums[0]/len(rows), 3), fused_mean_us=round(sums[1]/len(rows), 3),
                aggregate=round(sums[0]/sums[1], 6), median=round(median(speed), 6),
                reduction_pct=round((1-sums[1]/sums[0])*100, 4), minimum=round(min(speed), 6),
                gt2=sum(v > 2 for v in speed), ge2=sum(v >= 2 for v in speed), regressions=sum(v < 1 for v in speed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="d37_")
    p.add_argument("--prepared", action="store_true")
    p.add_argument("--warm-allocator", action="store_true")
    p.add_argument("--inline-fused", action="store_true", help="require fused launch on the query thread")
    p.add_argument("--suite", choices=("smoke", "main", "stagger", "16k"), required=True)
    p.add_argument("--cp", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-markers", action="store_true", required=True)
    args = p.parse_args()
    data, ranks, pipes = [], [], []
    for n in args.cp:
        cases, details, ops = compare(args.prefix, n, args.suite, args.prepared,
                                              args.warm_allocator, args.inline_fused, args.init_markers)
        data.extend(cases)
        ranks.extend(details)
        pipes.extend(ops)
    require(len({r["case"] for r in data}) == len(data), "duplicate case")
    groups = [("all", data)]
    for col in ("cp", "tokens", "layout", "hv", "lag_us"):
        values = sorted({r[col] for r in data})
        if len(values) > 1:
            for value in values:
                groups.append((f"{col}={value}", [r for r in data if r[col] == value]))
    stats = [summary(rows, name, metric) for name, rows in groups for metric in ("e2e", "task", "group")]
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, items in [("cases", data), ("ranks", ranks), ("tasks", pipes), ("summary", stats)]:
        save(args.out / (filename+".csv"), items)
    print("exact", len(data), "rank pairs", len(ranks))
    for row in stats[:3]:
        print(row)


if __name__ == "__main__":
    main()
