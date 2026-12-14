# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Offline checks for the two prefix banks in the C3 Prepare overlap experiment."""
import csv
import sys
from dataclasses import asdict, dataclass

from schedule import Candidate, cached_arena_bytes, prepare_suffix

# Each helper serves four heads. Only an aligned resident segment is eligible.
MAIN = 16
HELPERS = 4
TILE = 64
RESIDENT = 128
BANK = 32
RATIOS = ((1, 8), (3, 16), (7, 32), (1, 4))


@dataclass(frozen=True)
class Partition:
    wave: int
    tiles: int
    prefix: int
    suffix: int
    bank: int

    @property
    def middle(self):
        return self.tiles - self.prefix - self.suffix

    def locations(self):
        """Physical indices in token order for both the summary and the output."""
        start = RESIDENT if self.bank else 0
        return (*range(start, start + self.prefix), *range(self.prefix, self.tiles))


def partitions(heads, tokens, ratio, segments=1):
    """Return an empty tuple when the device uses the ordinary cache path."""
    if any(type(n) is not int or n <= 0 for n in (heads, tokens, segments)):
        raise ValueError("positive dimensions required")
    if ratio not in RATIOS or heads > 128:
        raise ValueError("unsupported ratio or head count")
    suffix = prepare_suffix(tokens, segments) // TILE
    if not suffix or heads < MAIN:
        return ()
    num, den = ratio
    prefix = tokens * num // (2 * TILE * den) * 2
    if prefix > BANK:
        raise ValueError("prefix exceeds the second bank")
    return tuple(Partition(w, tokens // TILE, prefix if w else 0, suffix, w % 2)
                 for w in range((heads + MAIN - 1) // MAIN))


def arena_bytes():
    """Combined C2/C3 library. Keep the original 128-tile capacity for a segment."""
    c2 = Candidate("C2", workers=MAIN, helpers=HELPERS)
    ordinary = cached_arena_bytes(c2, MAIN + HELPERS)
    qg = TILE * 128 * 2
    extra = 3 * qg + TILE * TILE * 2 + 128 * 4  # W, U, Kg, Aqk and gate
    # Keep one Qg tile in private memory for a possible partial last chunk.
    return ordinary + MAIN * (BANK * extra - (RESIDENT - 1) * qg)


def replay(parts):
    """Run each helper prefix as soon as the current suffix is complete.

    The worker can still be using all current tiles then. Preparing the next
    suffix requires the next Ready, which follows the current final output.
    """
    memory = [None] * (RESIDENT + BANK)
    published = [None, None]
    for i, part in enumerate(parts):
        order = part.locations()
        if part.wave != i or len(order) != part.tiles or len(set(order)) != part.tiles:
            raise ValueError("invalid partition")
        if part.prefix and published[part.bank] != i:
            raise ValueError("wrong prefix ticket")
        for t in range(part.prefix, part.tiles):
            memory[order[t]] = (i, t)
        if i + 1 < len(parts):
            nxt = parts[i+1]
            for t, pos in enumerate(nxt.locations()[:nxt.prefix]):
                memory[pos] = (i+1, t)
            published[nxt.bank] = i + 1
        if any(memory[pos] != (i, t) for t, pos in enumerate(order)):
            raise ValueError("a live tile was overwritten")


def rows():
    for hv in (32, 64, 96):
        for tokens in (2048, 4096, 8192):
            for ratio in RATIOS:
                parts = partitions(hv, tokens, ratio)
                replay(parts)
                for part in parts:
                    yield dict(heads=hv, tokens=tokens, num=ratio[0], den=ratio[1],
                               **asdict(part), middle=part.middle,
                               per_helper=4*(part.prefix + part.suffix),
                               allocated_bytes=arena_bytes())


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, fieldnames=list(next(rows())))
    writer.writeheader()
    writer.writerows(rows())
