# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Exercise C1 or C3 tile reuse across layout, gate, wave and capacity changes."""
import argparse
import json
import os
from pathlib import Path

from matrix import SYNTHETIC_GATES as ALL_GATES, set_gate

# Cover the 128-tile boundary and subsequent wraps of the 32-tile bank.
# Packed sequences also cross the same boundaries with partial last tiles.
CASES = ((32, 63), (32, 64), (32, 65), (64, 127), (64, 128), (64, 129),
         (32, 511), (32, 512), (32, 1024), (64, 1152), (96, 2048),
         (64, 8064), (32, 8191), (96, 8192), (32, 8193), (32, 8320),
         (32, 10239), (32, 10240), (32, 10241), (32, 12289), (32, 14337),
         (32, 16383), (32, 16384))

# One more evicted bank at 12289 and 14337, two banks per future head at 14464.
BANK_CASES = tuple((64, n) for n in (12288, 12289, 14336, 14337, 14463, 14464, 14465))

# A 160-tile first pass leaves up to three complete 32-tile batches at the
# receiver. Include two head counts with more than one future head per worker.
RECEIVER_CASES = ((64, 12287), (64, 16383), (64, 16384), (96, 16384))


def cases(world, shapes=CASES):
    if world < 2 or world > 128:
        raise ValueError("expected a distributed CP group")
    for heads, n in shapes:
        length = n * world
        for layout, edges in (("dense", (0, length)), ("packed", (0, 37, length - 43, length))):
            yield dict(cp=world, tokens=n, heads=heads, layout=layout, cu_seqlens=edges,
                       gate="G0", seed=413, partition_layout="contiguous")


DEFAULT_GATES = ("G0", "G6")


def run(reverse, gates=DEFAULT_GATES, cut=None, matrix=CASES, *, native=False, local_first=False,
        direct_table=None, pair_heads=False, hosts_by_pe=None, stream_table=None, column_table=None):
    import torch
    from matrix import g0_npu_inputs
    from paired import Bridge, digest

    pe, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    topology = tuple(reversed(range(world))) if reverse else tuple(range(world))
    rank = topology.index(pe)
    scan = 1 if cut is None else 3
    session = Bridge(rank, world, scan, cut=cut, rank_to_pe=topology, send_first=cut is not None,
                     native=native, local_first=local_first, hosts_by_pe=hosts_by_pe,
                     direct_table=direct_table, pair_heads=pair_heads, stream_table=stream_table,
                     column_table=column_table)
    shapes = list(cases(world, matrix))
    records = {}
    # A local mismatch must not strand peers in the next collective. Defer
    # value checks until close, but let runtime and transport errors propagate.
    failures = []
    try:
        # Recreate inputs on the reverse visit, after unrelated heads and
        # segment layouts have reused both the cache and the communication slots.
        for visit, sequence in enumerate((shapes, reversed(shapes))):
            for case in sequence:
                for gate in gates:
                    inputs = g0_npu_inputs(case, rank)
                    set_gate(inputs[3], gate)
                    fingerprint = digest(inputs)
                    session.prepare(case, inputs[0].device)
                    y = session(inputs, dict(case, gate=gate), rank)
                    finite = bool(torch.isfinite(y).all().item())
                    key = case["heads"], case["tokens"], case["layout"], gate
                    record = dict(pe=pe, rank=rank, world=world, heads=key[0], tokens=key[1],
                                  layout=key[2], gate=gate, cu_seqlens=list(case["cu_seqlens"]),
                                  inputs=fingerprint, output=digest((y,)))
                    if cut is not None:
                        record.update(scan=scan, cut=cut, send_first=True)
                    after = digest(inputs)
                    first = records.setdefault(key, record)
                    if session.last_scan != scan or not finite or after != fingerprint or first != record:
                        failures.append(dict(visit=visit, observed=record, first=first, finite=finite,
                                             actual_scan=session.last_scan, expected_scan=scan, inputs_after=after))
                    del inputs, y
        if len(session.cache) != len(shapes) or len(records) != len(gates) * len(shapes):
            raise ValueError("unexpected plan or record count")
    finally:
        session.close()
    if failures:
        with Path(f"cache-failures-{pe}.jsonl").open("x") as out:
            for failure in failures:
                print(json.dumps(failure), file=out)
        raise ValueError(f"{len(failures)} failed cache checks on PE {pe}")
    with Path(f"cache-{pe}.jsonl").open("x") as out:
        for row in records.values():
            print(json.dumps(row), file=out)
    print("validated", pe, flush=True)


def audit(directory, world, reverse, gates=DEFAULT_GATES, cut=None, matrix=CASES):
    shapes = list(cases(world, matrix))
    expected = [(x["heads"], x["tokens"], x["layout"], gate) for x in shapes for gate in gates]
    edges = [list(x["cu_seqlens"]) for x in shapes for _ in gates]
    rows = []
    for pe in range(world):
        if f"validated {pe}" not in (directory / f"rank{pe}").read_text().splitlines():
            raise ValueError("incomplete worker")
        records = [json.loads(v) for v in (directory / f"cache-{pe}.jsonl").read_text().splitlines()]
        if [(r["heads"], r["tokens"], r["layout"], r["gate"]) for r in records] != expected:
            raise ValueError("unexpected cache sequence")
        for row, expected_edges in zip(records, edges):
            # Earlier captures predate boundary recording. Do not infer their
            # boundaries from the tensor hash or silently equate missing fields.
            if "cu_seqlens" in row and row["cu_seqlens"] != expected_edges:
                raise ValueError("cache input sequence boundaries differ")
            if (row["pe"], row["rank"], row["world"]) != (pe, world - 1 - pe if reverse else pe, world):
                raise ValueError("unexpected topology")
            if cut is None:
                if any(k in row for k in ("scan", "cut", "send_first")):
                    raise ValueError("expected original C3 trace")
            elif (row.get("scan") != 3 or type(row.get("cut")) is not int or
                  row["cut"] != cut or row.get("send_first") is not True):
                raise ValueError("incorrect fixed-cut trace")
            for name in ("inputs", "output"):
                if len(row[name]) != 64 or len(bytes.fromhex(row[name])) != 32:
                    raise ValueError("bad digest")
        rows.extend(records)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosts-by-pe", type=int, nargs="+")
    parser.add_argument("--direct-table", type=Path)
    parser.add_argument("--stream-table", type=Path)
    parser.add_argument("--column-table", type=Path)
    parser.add_argument("--pair-heads", action="store_true")
    parser.add_argument("--local-first", action="store_true", help="C1 terminal receive after local sequences")
    parser.add_argument("--native", action="store_true", help="Exercise the optional ATen adapter")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"))
    parser.add_argument("--world", type=int)
    parser.add_argument("--all-gates", action="store_true", help="Also check G3, G4, G5, G7 and G8")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--cut", type=int, choices=range(5), help="Use a C1 prefix in quarters and send first")
    suite.add_argument("--bank-boundaries", dest="matrix", action="store_const", const=BANK_CASES,
                       help="Check long C2/C3 cache edges using the C3 bridge")
    suite.add_argument("--receiver-boundaries", dest="matrix", action="store_const", const=RECEIVER_CASES,
                       help="Check trailing full batches at the end of a long C3 chain")
    parser.set_defaults(matrix=CASES)
    args = parser.parse_args(argv)
    if (args.pair_heads or args.direct_table) and args.cut != 0:
        parser.error("paired waves require --cut 0")
    if args.column_table and not args.stream_table:
        parser.error("column-table requires stream-table")
    if args.stream_table and not args.direct_table:
        parser.error("stream-table requires direct-table")
    if args.direct_table and (args.local_first or args.pair_heads):
        parser.error("direct-table decides both local order and pairing")
    if args.direct_table and (not args.hosts_by_pe or len(set(args.hosts_by_pe)) != 1):
        parser.error("direct-table requires an explicit single-host mapping")
    if args.local_first and args.cut != 0:
        parser.error("--local-first requires --cut 0")
    if args.compare:
        if not args.world or args.compare[0].resolve() == args.compare[1].resolve():
            parser.error("supply a world and distinct measurements")
    return args


if __name__ == "__main__":
    args = parse_args()
    matrix = args.matrix
    gates = ALL_GATES if args.all_gates else DEFAULT_GATES
    if args.compare:
        a, b = (audit(d, args.world, args.reverse, gates, args.cut, matrix) for d in args.compare)
        if a != b:
            mismatch = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            raise ValueError(f"fingerprint mismatch at record {mismatch}")
        print(len(a), "matched records")
    else:
        run(args.reverse, gates, args.cut, matrix, native=args.native, local_first=args.local_first,
            direct_table=args.direct_table, pair_heads=args.pair_heads, hosts_by_pe=args.hosts_by_pe,
            stream_table=args.stream_table, column_table=args.column_table)
