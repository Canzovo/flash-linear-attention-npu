"""Host partition metadata for the contiguous Flash GDN CP forward path."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class FlashGdnCpPartition:
    local_cu_seqlens: tuple[int, ...] | None
    pre: int
    post: int
    has_cross_rank_sequences: bool
    tail_pre: int

    def scan_rounds(self, rank: int, world_size: int):
        """Yield (round distance, send peer, receive peer, merge into tail)."""
        distance = 1
        while distance < world_size:
            destination = rank + distance if self.post >= distance else None
            source = rank - distance if self.pre >= distance else None
            # The tail is either the initial segment or starts on this rank.
            # Only merge if a later round will forward the larger interval.
            merge_tail = self.tail_pre >= distance and self.post >= 2 * distance
            yield distance, destination, source, merge_tail
            distance *= 2


def build_partition(cu_seqlens, *, rank: int, world_size: int) -> FlashGdnCpPartition:
    """Build the local metadata from a checked host copy of the global boundaries."""
    if world_size < 2 or not 0 <= rank < world_size:
        raise ValueError("invalid context parallel rank or group size")
    if cu_seqlens is None:
        return FlashGdnCpPartition(None, rank, world_size - 1 - rank, True, rank)

    boundaries = tuple(index(value) for value in cu_seqlens)
    if len(boundaries) < 2 or boundaries[0] != 0 or any(
        left >= right for left, right in zip(boundaries, boundaries[1:])
    ):
        raise ValueError("cu_seqlens must start at zero and be strictly increasing")
    total = boundaries[-1]
    if total % world_size:
        raise ValueError("total token count must be divisible by the CP group size")
    count = total // world_size
    if count > 2**31 - 1:
        raise ValueError("local token count exceeds the INT32 metadata range")

    start, stop = rank * count, (rank + 1) * count
    first = bisect_right(boundaries, start) - 1
    last = bisect_left(boundaries, stop) - 1
    local = (0, *(point - start for point in boundaries[first + 1:last + 1]), count)
    pre = rank - boundaries[first] // count
    post = (boundaries[last + 1] - 1) // count - rank
    aligned_boundaries = sum(point % count == 0 for point in boundaries[1:-1])
    return FlashGdnCpPartition(
        local, pre, post, aligned_boundaries != world_size - 1,
        rank - boundaries[last] // count,
    )
