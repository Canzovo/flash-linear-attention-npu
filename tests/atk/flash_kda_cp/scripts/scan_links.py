# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Per-segment FP32 message peers for an inclusive doubling scan, followed by a shift."""

LEVELS = 7


def scan_links(plan, rank, *, order=None):
    if plan.layout != "contiguous":
        raise ValueError("doubling requires one logical slot per rank")
    peers = []
    # Each descriptor owns a left/right table. Only reorder descriptors,
    # retaining each chain's logical slot and exclusive Shift endpoints.
    segments = plan.partitions[rank].segments
    for i in (range(len(segments)) if order is None else order):
        segment = segments[i]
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


LOCAL_LEVELS = 4


def local_subtrees(runs, levels=LOCAL_LEVELS):
    """Preserve logical order and never merge across a physical host run."""
    if type(levels) is not int or not 1 <= levels <= LOCAL_LEVELS:
        raise ValueError("invalid local tree depth")
    if len(runs) > 8 or any(not 1 <= len(run) <= 16 for run in runs):
        raise ValueError("tree supports at most eight contiguous runs of up to sixteen ranks")
    width = 1 << levels
    groups = [run[i:i + width] for run in runs for i in range(0, len(run), width)]
    if len(groups) > 1 << (LEVELS - levels):
        raise ValueError("too many roots for doubling")
    return groups


def tree_links(plan, rank, owner=(1 << LOCAL_LEVELS) - 1, *, levels=LOCAL_LEVELS):
    """Bit d picks the first (0) or second (1) representative at local depth d.

    The default keeps the rightmost representative. Local receive and send
    fields encode edge direction. The chosen side fixes operand order.
    A shorter local tree splits each physical run into adjacent subtrees.
    The remaining slots implement doubling over the ordered representatives.
    """
    if type(owner) is not int or not 0 <= owner < 1 << LOCAL_LEVELS:
        raise ValueError("invalid local owner mask")
    if plan.layout != "contiguous":
        raise ValueError("the device tree needs one logical slot per rank")
    table = []
    for segment in plan.partitions[rank].segments:
        groups = local_subtrees(plan.groups[segment.seq], levels)
        me = plan.rank_to_pe[rank]
        left, right = [-1] * LEVELS, [-1] * LEVELS
        roots = []
        for group in groups:
            nodes = [plan.rank_to_pe[x.rank] for x in group]
            if owner == (1 << LOCAL_LEVELS) - 1 and me not in nodes:
                roots.append(nodes[-1])
                continue
            for depth in range(levels):
                if len(nodes) == 1:
                    break
                side = (owner >> depth) & 1
                parents = []
                for pair in zip(nodes[::2], nodes[1::2]):
                    parent, child = pair[side], pair[1 - side]
                    if me == child:
                        right[depth] = parent
                    elif me == parent:
                        left[depth] = child
                    parents.append(parent)
                nodes = parents + (nodes[-1:] if len(nodes) % 2 else [])
            roots.append(nodes[0])
        prev_root = next_root = -1
        if me in roots:
            index = roots.index(me)
            if index:
                prev_root = roots[index - 1]
            if index + 1 < len(roots):
                next_root = roots[index + 1]
            for depth in range(levels, LEVELS):
                distance = 1 << (depth - levels)
                if index >= distance:
                    left[depth] = roots[index - distance]
                if index + distance < len(roots):
                    right[depth] = roots[index + distance]
        table.extend(left + right + [int(me in roots), prev_root, next_root])
    return table


def fixed_cuts(plan, rank, quarter):
    """Only interior segments can expedite a handoff by applying a summary."""
    if quarter not in range(5):
        raise ValueError("invalid fixed cut")
    cuts = []
    for seg in plan.partitions[rank].segments:
        chain = plan.chains[seg.seq]
        interior = chain[0].slot < seg.slot < chain[-1].slot
        cuts.append(seg.chunks * quarter // 4 if interior else 0)
    return cuts


def cut_order(plan, rank, send_first=False, *, require_incoming=False, local_first=False):
    """Return local indices only. Preserve logical peers, positions and channels."""
    if local_first and (not send_first or require_incoming):
        raise ValueError("local-first needs the direct send-first order")
    part = plan.partitions[rank]
    order = list(range(len(part.segments)))
    if send_first:
        if plan.layout != "contiguous":
            raise ValueError("send-first requires contiguous partitions")
        # C3 waits for Shift acknowledgements. Without an incoming entry
        # to wait for, keep independent work ahead of that potential stall.
        first = part.segments[0]
        if require_incoming and first == plan.chains[first.seq][0]:
            return order
        # Only the final local sequence can continue on the next rank.
        # When distinct from the first, it starts here with zero H.
        # Issue that independent segment before waiting for an entry.
        if len(order) > 1 and part.segments[-1] != plan.chains[part.segments[-1].seq][-1]:
            order.insert(0, order.pop())
        elif local_first and len(order) > 1 and first != plan.chains[first.seq][0]:
            # Only the first segment needs an incoming state. Without
            # an outgoing edge, every other sequence is wholly local.
            order.append(order.pop(0))
    return order


def tree_wave_safe(plan):
    """A slot may change peer only within one communicating sequence."""
    if plan.layout != "contiguous":
        return False
    return all(sum(len(plan.chains[seg.seq]) > 1 for seg in part.segments) <= 1
               for part in plan.partitions)
