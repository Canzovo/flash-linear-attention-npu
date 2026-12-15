# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Audit the experimental C3 transport. No device access or online selection."""
import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from scan_links import LEVELS, scan_links

WORKERS = 16
MATRIX_BYTES = 128 * 128 * 4


@dataclass(frozen=True)
class Packet:
    wave: int
    first: int
    count: int
    sender: int
    ticket: int


def packets(heads, width, dedicated=0, epoch=1):
    """One active doubling edge. The first head names a packet's control slot."""
    if type(heads) is not int or not 1 <= heads <= 128:
        raise ValueError("invalid number of heads")
    if type(epoch) is not int or not 1 <= epoch <= 0xffffff:
        raise ValueError("invalid epoch")
    if type(width) is not int or width not in (1, 2, 4, 8, 16):
        raise ValueError("packet must fit a resident head wave")
    if type(dedicated) is not int or dedicated not in (0, 1, 2, 4) or (dedicated and width != 1):
        raise ValueError("dedicated senders use one head per packet")
    result = []
    for wave in range(0, heads, WORKERS):
        active = min(WORKERS, heads - wave)
        for worker in range(0, active, width):
            count = min(width, active - worker)
            sender = worker % dedicated if dedicated else worker
            result.append(Packet(wave, worker, count, sender, (epoch - 1) * 128 + wave + worker + 1))
    return tuple(result)


@dataclass(frozen=True)
class Traffic:
    rank: int
    pe: int
    send_levels: int
    receive_levels: int
    messages: int
    receives: int
    summary_bytes: int
    busiest_sender_bytes: int
    shift_bytes: int


@dataclass(frozen=True)
class ScanEdge:
    source: int
    target: int
    distance: int  # Zero denotes the final exclusive Shift.
    cross_host: bool


def peer_edges(plan, hosts_by_pe):
    """Enumerate C3 sends for one head, using physical PEs for both endpoints."""
    if plan.layout != "contiguous":
        raise ValueError("C3 requires contiguous segments")
    hosts = tuple(hosts_by_pe)
    if len(hosts) != len(plan.rank_to_pe) or any(type(h) is not int or h < 0 for h in hosts):
        raise ValueError("expected a nonnegative host index for each PE")
    edges = []
    for rank, partition in enumerate(plan.partitions):
        source = plan.rank_to_pe[rank]
        links = scan_links(plan, rank)
        for i, segment in enumerate(partition.segments):
            start = (2 * i + 1) * LEVELS
            for level, target in enumerate(links[start:start + LEVELS]):
                if target >= 0:
                    edges.append(ScanEdge(source, target, 1 << level, hosts[source] != hosts[target]))
            chain = plan.chains[segment.seq]
            following = segment.slot - chain[0].slot + 1
            if following < len(chain):
                target = plan.rank_to_pe[chain[following].rank]
                edges.append(ScanEdge(source, target, 0, hosts[source] != hosts[target]))
    return tuple(edges)


def traffic(plan, heads, width, dedicated=0, *, last_wave=False):
    """Count actual FP32 payloads. Shift has a distinct pair of half-state slots."""
    if plan.layout != "contiguous":
        raise ValueError("the device doubling protocol needs contiguous slots")
    layout = packets(heads, width, dedicated)
    if last_wave:
        layout = tuple(item for item in layout if item.wave == layout[-1].wave)
    volume = Counter()
    for item in layout:
        volume[item.sender] += item.count * 2 * MATRIX_BYTES
    peers = [scan_links(plan, i) for i in range(len(plan.partitions))]
    rows = []
    for rank, part in enumerate(plan.partitions):
        tx, rx = set(), set()
        shifts = 0
        for i, segment in enumerate(part.segments):
            chain = plan.chains[segment.seq]
            shifts += int(segment != chain[-1])
            start = i * LEVELS * 2
            for level in range(LEVELS):
                for offset, seen in ((0, rx), (LEVELS, tx)):
                    if peers[rank][start + offset + level] < 0:
                        continue
                    if level in seen:
                        raise ValueError("two segments share a level and direction")
                    seen.add(level)
        if shifts > 1:
            raise ValueError("two segments need the same shift slot")
        rows.append(Traffic(rank, plan.rank_to_pe[rank], len(tx), len(rx), len(tx) * len(layout),
                            len(rx) * len(layout), len(tx) * sum(volume.values()),
                            len(tx) * max(volume.values()), shifts * sum(volume.values()) // 2))
    if sum(r.messages for r in rows) != sum(r.receives for r in rows):
        raise ValueError("unmatched sends")
    return rows


def check_probe(plan, heads, width, samples):
    """Compare the final wave's per-PE, per-lane counters to the actual plan."""
    layout = packets(heads, width)
    final = layout[-1].wave
    senders = {p.sender for p in layout if p.wave == final}
    expected = {}
    for row in traffic(plan, heads, width, last_wave=True):
        for worker in range(heads - final):
            for lane in (0, 1):
                tx = row.send_levels if lane == 0 and worker in senders else 0
                expected[row.rank, worker, lane] = (final + worker + 1, tx, row.receive_levels)
    for record in samples:
        key = tuple(int(record[k]) for k in ("rank", "worker", "lane"))
        counts = tuple(int(record[k]) for k in ("ticket", "sent", "received"))
        if int(record["width"]) != width or expected.pop(key, None) != counts:
            raise ValueError(f"unexpected packet counter at {key}")
    if expected:
        raise ValueError("missing packet counters")


def check_dense_probes(source):
    from _kda_cp_plan import build_plan

    plan = build_plan((0, 16 * 8192), range(16))
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    widths = {int(r["width"]) for r in rows}
    if widths != {1, 2, 4, 8, 16}:
        raise ValueError("invalid probe series")
    for width in widths:
        check_probe(plan, 96, width, (r for r in rows if int(r["width"]) == width))


def export(destination):
    from _kda_cp_plan import build_plan
    from matrix import cases

    configs = [(width, 0) for width in (1, 2, 4, 8, 16)] + [(1, n) for n in (1, 2, 4)]
    with destination.open("w", newline="") as stream:
        writer = None
        for index, case in enumerate(cases("extended")):
            world = case["cp"]
            if world not in (16, 64) or case["tokens"] != 8192:
                continue
            plan = build_plan(case["cu_seqlens"], range(world))
            for width, dedicated in configs:
                if (world == 64 and dedicated) or (world == 16 and width > 1):
                    continue
                for row in traffic(plan, case["heads"], width, dedicated):
                    data = dict(index=index, cp=world, heads=case["heads"], layout=case["layout"],
                                width=width, dedicated=dedicated, **asdict(row))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=data)
                        writer.writeheader()
                    writer.writerow(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", type=Path, help="validate the CP16 diagnostic records first")
    args = parser.parse_args()
    if args.probe:
        check_dense_probes(args.probe)
    export(args.out)
