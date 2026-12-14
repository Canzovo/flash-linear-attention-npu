# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""E02 CPU reference and static column partition analysis for one KDA segment."""
import csv
from dataclasses import asdict, dataclass, replace
import sys


@dataclass(frozen=True)
class Stripe:
    head: int
    start: int
    stop: int
    group: int
    wave: int


def _validate(heads, groups, width):
    if any(type(x) is not int for x in (heads, groups, width)):
        raise ValueError("integer dimensions required")
    if not 1 <= heads <= 128 or not 1 <= groups <= 20 or width not in (16, 32, 64, 128):
        raise ValueError("unsupported partition")


def balanced_stripes(heads, groups, width):
    """Pack whole heads first, then halve only tasks that cannot fit.

    Each group runs its own ordered queue; wave is local to that group.
    The limit is the least possible peak in multiples of the minimum width.
    At each size, assigning one piece consumes one slot of that size and
    exactly two slots at the next size, independent of the chosen group.
    """
    _validate(heads, groups, width)
    units = heads * (128 // width)
    budget = ((units + groups - 1) // groups) * width
    loads = [0] * groups
    lengths = [0] * groups
    tasks = []
    pending = [(head, 0) for head in range(heads)]
    size = 128
    while pending:
        if size < width:
            raise RuntimeError("insufficient column budget")
        halves = []
        for head, start in pending:
            g = min(range(groups), key=loads.__getitem__)
            if loads[g] + size <= budget:
                tasks.append(Stripe(head, start, start + size, g, lengths[g]))
                lengths[g] += 1
                loads[g] += size
            else:
                halves.extend(((head, start), (head, start + size // 2)))
        pending = halves
        size //= 2
    return tuple(tasks)


def stripes(heads, groups, width, *, tail_only=False):
    """Split columns, never the K reduction. All tasks of one wave have equal width."""
    _validate(heads, groups, width)
    whole = heads // groups * groups if tail_only else 0
    tasks = [Stripe(h, 0, 128, h % groups, h // groups) for h in range(whole)]
    for head in range(whole, heads):
        for col in range(0, 128, width):
            i = len(tasks)
            tasks.append(Stripe(head, col, col + width, i % groups, i // groups))
    return tuple(tasks)


@dataclass(frozen=True)
class Work:
    tasks: int
    waves: int
    peak_columns: int
    idle_columns: int
    shared_bytes: int
    repeated_bytes: int
    u_bytes: int


def work(heads, groups, width, tokens, *, tail_only=False):
    """Count logical BF16 operand reads in Finish with no inter-group sharing.

    Assume balanced KDA heads with all inputs ready. Excludes Prepare, SHMEM,
    gate, output and state traffic, cache hits, padding and synchronization.
    """
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("invalid length")
    jobs = stripes(heads, groups, width, tail_only=tail_only)
    return _count(jobs, heads, groups, tokens)


def _count(jobs, heads, groups, tokens):
    columns = [0] * groups
    for job in jobs:
        columns[job.group] += job.stop - job.start
    # W, Kg, Qg are rows x 128. Aqk is rows x rows, including a partial tail.
    full, last = divmod(tokens, 64)
    common = 2 * (3 * tokens * 128 + full * 64 * 64 + last * last)
    return Work(len(jobs), max(j.wave for j in jobs) + 1, max(columns),
                max(columns) * groups - sum(columns),
                len(jobs) * common, (len(jobs) - heads) * common,
                2 * tokens * sum(columns))


def replay(blocks, entry, width):
    """Reassemble [B | A], output and final H from independent column recurrences."""
    import torch

    if not blocks or tuple(entry.shape) != (128, 128):
        raise ValueError("expected a nonempty segment and a K-first state")
    eye = torch.eye(128, dtype=entry.dtype, device=entry.device)
    aa, bb, outputs, finals = [], [], [], []
    for job in stripes(1, 1, width):
        columns = slice(job.start, job.stop)
        a, h = eye[:, columns], entry[:, columns]
        b = torch.zeros_like(h)
        pieces = []
        for block in blocks:
            part = replace(block, u=block.u[:, columns])
            a = part.advance_a(a)
            b, _ = part.step(b)
            h, output = part.step(h)
            pieces.append(output)
        aa.append(a)
        bb.append(b)
        finals.append(h)
        outputs.append(torch.cat(pieces))
    return torch.cat(bb + aa, dim=1), torch.cat(outputs, dim=1), torch.cat(finals, dim=1)


def merge(left, right, width):
    """Keep A_R intact. All columns of A_R contribute to every output stripe."""
    import torch

    if any(tuple(x.shape) != (128, 256) for x in (left, right)):
        raise ValueError("expected K-first [B,A] summaries")
    a_right = right[:, 128:]
    bb, aa = [], []
    for job in stripes(1, 1, width):
        col = slice(job.start, job.stop)
        bb.append(a_right @ left[:, col] + right[:, col])
        aa.append(a_right @ left[:, 128 + job.start:128 + job.stop])
    return torch.cat(bb + aa, dim=1)


def balanced_report():
    from itertools import product
    from matrix import HEADS

    for heads, groups, width, tokens in product(
            HEADS, (16, 20), (128, 64, 32, 16), (2048, 4096, 8192, 16384)):
        tasks = balanced_stripes(heads, groups, width)
        sizes = {f"n{w}":sum(t.stop - t.start == w for t in tasks) for w in (128, 64, 32, 16)}
        row = _count(tasks, heads, groups, tokens)
        yield dict(heads=heads, groups=groups, width=width, tokens=tokens, **sizes, **asdict(row))


def report():
    from itertools import product
    from matrix import HEADS

    for heads, groups, width, tail, tokens in product(
            HEADS, (16, 20), (128, 64, 32, 16), (False, True), (2048, 4096, 8192, 16384)):
        row = work(heads, groups, width, tokens, tail_only=tail)
        yield dict(heads=heads, groups=groups, width=width, tail_only=tail, tokens=tokens,
                   **asdict(row))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced", action="store_true", help="mix widths down to the column limit")
    rows = list(balanced_report() if parser.parse_args().balanced else report())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
