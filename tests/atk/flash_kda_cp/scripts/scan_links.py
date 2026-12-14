# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Per-segment FP32 message peers for an inclusive doubling scan, followed by a shift."""

LEVELS = 7


def scan_links(plan, rank):
    if plan.layout != "contiguous":
        raise ValueError("doubling requires one logical slot per rank")
    peers = []
    for segment in plan.partitions[rank].segments:
        chain = plan.chains[segment.seq]
        position = segment.slot - chain[0].slot
        # The final segment only needs its entry. It does not send a summary.
        count = len(chain) - 1
        for direction in (-1, 1):
            for level in range(LEVELS):
                peer = position + direction * (1 << level)
                if position < count and 0 <= peer < count:
                    peers.append(plan.rank_to_pe[chain[peer].rank])
                else:
                    peers.append(-1)
    return peers
