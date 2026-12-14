"""Context metadata for KDA CP, shared by the native and FLA-style interfaces.

The host partitioner accepts both FLA layouts. A kernel must separately validate
that it supports the requested layout, boundaries and data types.
"""
from bisect import bisect_left, bisect_right
from dataclasses import InitVar, dataclass, replace
import operator

import torch
import torch.distributed as dist


def _options(use_tf32x3_affine_chain, kwargs):
    if use_tf32x3_affine_chain is False:
        raise ValueError("CP requires FP32 affine state on Ascend")
    if kwargs:
        raise TypeError(f"unknown CP options {sorted(kwargs)}")


@dataclass
class FLACPContext:
    group: object | None = None
    cu_seqlens: torch.Tensor | None = None
    cu_seqlens_cpu: torch.Tensor | None = None
    is_last_rank: bool | None = None
    pre_num_ranks: int | None = None
    is_first_rank: bool | None = None
    post_num_ranks: int | None = None
    conv1d_kernel_size: int | None = None
    pre_num_conv_tokens: int | None = None
    use_tf32x3_affine_chain: InitVar[bool] = True
    pre_num_ranks_dev: torch.Tensor | None = None
    post_num_ranks_dev: torch.Tensor | None = None
    layout: str = "contiguous"
    part_len: int | None = None
    front_num_seqs: int | None = None
    pre_num_ranks_by_part: tuple[int, int] | None = None
    post_num_ranks_by_part: tuple[int, int] | None = None
    is_first_by_part: tuple[bool, bool] | None = None
    is_last_by_part: tuple[bool, bool] | None = None
    pre_num_conv_tokens_by_part: tuple[int, int] | None = None

    def __post_init__(self, use_tf32x3_affine_chain):
        _options(use_tf32x3_affine_chain, {})

    @property
    def num_seqs(self):
        return len(self.cu_seqlens) - 1 if self.cu_seqlens is not None else 0

    @property
    def is_cp_enabled(self):
        return self.group is not None

    def copy_for_backward(self):
        copies = {name: x.clone() for name in ("cu_seqlens", "cu_seqlens_cpu")
                  if (x := getattr(self, name)) is not None}
        return replace(self, **copies)


def _edges(values):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or values.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected a one-dimensional integer boundary tensor")
        values = values.tolist()
    return [operator.index(x) for x in values]


def _partition(edges, size, rank, layout):
    if layout not in ("contiguous", "zigzag"):
        raise ValueError("expected contiguous or zigzag layout")
    if not 1 <= size <= 128 or not 0 <= rank < size:
        raise ValueError("invalid CP size or rank")
    parts = size * (2 if layout == "zigzag" else 1)
    if (len(edges) < 2 or edges[0] != 0 or edges[-1] % parts or edges[-1] < parts
            or any(i >= j for i, j in zip(edges, edges[1:]))):
        raise ValueError("expected increasing boundaries from zero and equal part lengths")
    if edges[-1] // size >= 2**31:
        raise ValueError("local boundaries overflow int32")
    length = edges[-1] // parts
    layout_slots = (rank,) if parts == size else (rank, parts - rank - 1)
    local = [0]
    pre, post, conv = [], [], []
    front = 0
    for offset, slot in enumerate(layout_slots):
        start, stop = length * slot, length * (slot + 1)
        # Strict interior intersections. A sequence ending exactly on a
        # partition boundary contributes to only one of its neighboring slots.
        i, j = bisect_right(edges, start), bisect_left(edges, stop)
        local.extend(offset * length + value - start for value in edges[i:j])
        local.append((offset + 1) * length)
        if offset == 0:
            front = len(local) - 1
        pre.append(slot - edges[i - 1] // length)
        post.append((edges[j] - 1) // length - slot)
        conv.append(start - edges[i - 1])
    if layout == "contiguous":
        return local, dict(pre_num_ranks=pre[0], post_num_ranks=post[0],
                           is_first_rank=not pre[0], is_last_rank=not post[0],
                           pre_num_conv_tokens=conv[0])
    return local, dict(part_len=length, front_num_seqs=front, pre_num_ranks_by_part=tuple(pre),
                       post_num_ranks_by_part=tuple(post), is_first_by_part=tuple(x == 0 for x in pre),
                       is_last_by_part=tuple(x == 0 for x in post), pre_num_conv_tokens_by_part=tuple(conv))


def get_cp_cu_seqlens(cu_seqlens, cu_seqlens_cpu=None, world_size=None, rank=None, group=None,
                      conv1d_kernel_size=None, use_tf32x3_affine_chain=True, layout="contiguous", **kwargs):
    _options(use_tf32x3_affine_chain, kwargs)
    if world_size is None:
        if group is None:
            raise ValueError("a process group or explicit CP size and rank is required")
        world_size, rank = dist.get_world_size(group=group), dist.get_rank(group=group)
    if rank is None:
        raise ValueError("missing CP rank")
    # With a CPU mirror there is no device readback on this metadata path.
    edges = _edges(cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu)
    local, meta = _partition(edges, operator.index(world_size), operator.index(rank), layout)
    host = torch.tensor(local, dtype=torch.int32, device="cpu")
    return FLACPContext(group=group, cu_seqlens=host.to(cu_seqlens.device, non_blocking=True),
                        cu_seqlens_cpu=host, conv1d_kernel_size=conv1d_kernel_size, layout=layout, **meta)


def build_cp_context(cu_seqlens, group, conv1d_kernel_size=None, cu_seqlens_cpu=None,
                     use_tf32x3_affine_chain=True, layout="contiguous", **kwargs):
    return get_cp_cu_seqlens(cu_seqlens, cu_seqlens_cpu, group=group,
                            conv1d_kernel_size=conv1d_kernel_size,
                            use_tf32x3_affine_chain=use_tf32x3_affine_chain, layout=layout, **kwargs)
