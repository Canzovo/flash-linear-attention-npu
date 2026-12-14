"""A2/A3 aligned chunk64 KDA with a persistent SHMEM context-parallel session."""
from array import array
import ctypes
import hashlib
from dataclasses import dataclass, field
from threading import Lock, current_thread
import math
import os
from pathlib import Path
from typing import NamedTuple
import operator

import torch
import torch.distributed as dist
from .ops.ascendc import _stable
from .kda_cp_context import (
    FLACPContext, _edges, _partition, build_cp_context, get_cp_cu_seqlens,
)

__all__ = [
    "FLACPContext", "build_cp_context", "get_cp_cu_seqlens",
    "FlashKdaCpContext", "FlashKdaCpFwdResult", "FlashKdaCpSession",
    "build_flash_kda_cp_context", "create_flash_kda_cp_session", "flash_kda_cp",
]


class FlashKdaCpFwdResult(NamedTuple):
    out: torch.Tensor
    final_state: torch.Tensor | None
    H0: torch.Tensor | None
    aqk: torch.Tensor | None
    akk: torch.Tensor | None
    gk: torch.Tensor | None
    w: torch.Tensor | None
    qg: torch.Tensor | None
    kg: torch.Tensor | None
    v_new: torch.Tensor | None
    h: torch.Tensor | None
    q_hat: torch.Tensor | None
    k_hat: torch.Tensor | None
    q_rstd: torch.Tensor | None
    k_rstd: torch.Tensor | None
    beta_eff: torch.Tensor | None


def _checked(status, operation):
    if status:
        raise RuntimeError(f"KDA CP {operation} returned {status}")


def _host_library():
    name = "libkcp_shmem_forward_host.so"
    for vendor in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        candidate = Path(vendor) / "op_api/lib" / name
        if candidate.is_file():
            lib = ctypes.CDLL(str(candidate))
            break
    else:
        lib = ctypes.CDLL(name)
    u, ptr, size = ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t
    for symbol, result, args in (
        ("uid", ctypes.c_int, [ptr, size]),
        ("initialize_windows", ctypes.c_int, [ptr, size, u, u, u, u, u, ctypes.c_bool]),
        ("allocate_forward", ptr, [u, u, u]),
        ("context_forward", ctypes.c_int, [ptr, u, u, u, u, u, ptr]),
        ("check_forward", ctypes.c_int, [ptr, u, u, u, u]),
        ("finalize", ctypes.c_int, [ptr]),
    ):
        func = getattr(lib, "kcp_shmem_" + symbol)
        func.restype, func.argtypes = result, args
    return lib


def _group_records(session, record):
    """Reduce disjoint CP-rank rows. No reductions of lengths across ranks."""
    rows = [(0,) * len(record)] * session.size
    rows[session.rank] = record
    data = torch.tensor(rows, device=session._metadata_device, dtype=torch.int32)
    dist.all_reduce(data, op=dist.ReduceOp.SUM, group=session.group)
    return data.cpu().tolist()


def _agree(session, label, metadata, error):
    # All peers participate even when one peer could not parse its inputs.
    code = (0 if error is None else 1 if isinstance(error, TypeError)
            else 2 if isinstance(error, (ValueError, OverflowError)) else 3)
    rows = _group_records(session, (code, *metadata))
    for rank, (status, *_) in enumerate(rows):
        if status:
            kind = (TypeError, ValueError, RuntimeError)[status - 1]
            raise kind(f"invalid CP {label} metadata on group rank {rank}") from error
    return [row[1:] for row in rows]


def _node_metadata():
    # torchrun GROUP_RANK identifies the worker group on a node. With
    # homogeneous contiguous launchers, the world rank also identifies its
    # local block. Never use group rank or CP size alone for this decision.
    local = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    if not 0 <= local < 2**31 or (not local and "LOCAL_WORLD_SIZE" in os.environ):
        raise ValueError("invalid LOCAL_WORLD_SIZE")
    if "GROUP_RANK" in os.environ:
        node = int(os.environ["GROUP_RANK"])
        if not 0 <= node < 2**31:
            raise ValueError("invalid GROUP_RANK")
        return (local, 1, node, 0, 0, 0)
    if local:
        return (local, 2, dist.get_rank() // local, 0, 0, 0)
    # Non-torchrun launchers may omit both fields. Share a short digest
    # only within the CP group. Different container names are conservative.
    name = os.uname().nodename.encode()
    return (0, 3, *hashlib.blake2s(name, digest_size=4).digest())


def _relay_route(rows):
    if any(r[:3] != rows[0][:3] for r in rows):
        raise ValueError("all CP ranks must agree on heads, proxy request and SHMEM engine")
    if any(r[4] != rows[0][4] for r in rows):
        raise ValueError("inconsistent CP node metadata")
    heads, requested, proxy, local, kind = rows[0][:5]
    if kind == 2 and any(r[3] != local for r in rows):
        raise ValueError("heterogeneous LOCAL_WORLD_SIZE requires GROUP_RANK")
    cross = any(r[5:] != rows[0][5:] or 0 < r[3] < len(rows) for r in rows)
    engine = requested or (3 if cross else 1)
    mode = 6 if cross or proxy or engine != 1 else 5
    return mode, engine, cross


def _relay_window_bytes(heads, mode):
    if mode == 6:
        return min(heads, 19) * ((129 << 10) + 4 * 64)
    return min(heads, 20) * (129 << 10)


class FlashKdaCpSession:
    """Bind the group once. Mode 6 reserves one Cube group for communication."""

    _variable_heads = False

    def __init__(self, group, heads):
        self.group = group
        self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
        if not 2 <= self.size <= 128 or not 0 <= self.rank < self.size:
            raise ValueError("expected membership in a 2..128 rank CP group")
        self.stream = torch.npu.current_stream()
        self.device = torch.device("npu", torch.npu.current_device())
        self._calls = Lock()
        self._retire = None
        self._creator = current_thread()
        self._prime = None
        self._direct_stream = None
        self._bound_raw_stream = int(self.stream.npu_stream)
        self.epoch = 0
        self.arena = None
        native_group = str(dist.get_backend(group)).lower() == "hccl"
        self._metadata_device = self.device if native_group else torch.device("cpu")
        error = None
        metadata = (0,) * 9
        try:
            opt = os.getenv("FLA_KDA_CP_PREDICT","0")
            if opt not in ("0","1"):
                raise ValueError("FLA_KDA_CP_PREDICT must be 0 or 1")
            if opt == "1":
                lib = _stable._launcher_lib()
                start, finish = lib.fla_kcp_prediction_open, lib.fla_kcp_prediction_close
                start.argtypes, start.restype = [ctypes.c_void_p], ctypes.c_int
                finish.argtypes, finish.restype = [ctypes.c_void_p], ctypes.c_int
                self._format = _stable._modules()[1].get_npu_format
                if not _stable._enqueues_launch():
                    self._direct_stream = _stable._barrier_stream_fn()
                self._planned_op = _stable._bound_op("npu_flash_kda_cp_bnsd")
                self._prime = _stable._bound_op("npu_flash_kda_cp_prime")
                self._checked_op = None
                try:
                    schema = str(torch._C._dispatch_find_schema_or_throw("npu::get_npu_format", "").schema())
                except (AttributeError, RuntimeError):
                    schema = None
                # Older launchers keep the fully validated Python path.
                checks_device = getattr(lib, "fla_kcp_checked_device_v1", None)
                if (schema == "npu::get_npu_format(Tensor input) -> int"
                        and checks_device is not None and checks_device() == 1):
                    self._checked_op = _stable._bound_op("npu_flash_kda_cp_bnsd_checked")
            heads = operator.index(heads)
            raw = os.environ.get("FLA_KDA_CP_SHMEM_ENGINE")
            requested = int(raw) if raw is not None else 0
            proxy = int(os.environ.get("FLA_KDA_CP_RELAY_PROXY", "0"))
            if not 1 <= heads <= 128 or (raw is not None and requested not in (1, 2, 3)):
                raise ValueError("invalid value head count or SHMEM engine")
            if proxy not in (0, 1):
                raise ValueError("FLA_KDA_CP_RELAY_PROXY must be 0 or 1")
            self.lib = _host_library()
            # The existing group agreement compares the first field on
            # every peer before bootstrap. A negative capacity is reserved
            # for the internal variable-head protocol. Fixed sessions keep
            # their existing positive value and exact partition row width.
            agreed_heads = -heads if self._variable_heads else heads
            metadata = (agreed_heads, requested, proxy, *_node_metadata())
        except Exception as exc:
            error = exc
        rows = _agree(self, "session", metadata, error)
        self.mode, self.engine, self.cross_node = _relay_route(rows)
        if self._variable_heads and (heads < 20 or self.mode != 5 or
                                     self.engine != 1 or self.cross_node):
            raise ValueError("a capacity view requires a local full-width relay")
        self.num_heads = heads
        # Group rank zero can have a nonzero world rank.
        src = dist.get_global_rank(group, 0) if group is not None else 0
        uid = ctypes.create_string_buffer(4096)
        if self.rank == 0:
            try:
                _checked(self.lib.kcp_shmem_uid(uid, len(uid)), "unique ID")
            except Exception as exc:
                error = exc
        # Broadcast a success flag with the original opaque UID. No peer enters
        # native initialization if the group root failed to obtain the UID.
        packet = torch.tensor([int(error is not None), *uid.raw], dtype=torch.uint8, device=self._metadata_device)
        dist.broadcast(packet, src=src, group=group)
        payload = packet.cpu().tolist()
        if payload[0]:
            raise RuntimeError("CP group root failed to create the SHMEM unique ID") from error
        ctypes.memmove(uid, bytes(payload[1:]), len(uid))
        # Bootstrap and cleanup are collective. Never let a rank enter
        # symmetric allocation if another returned a failed init status.
        self._route = f"mode {self.mode}, engine {self.engine}"
        if self.cross_node and self.engine == 1:
            self._route += ", cross-node MTE requires a direct peer link, check reachability or use engine 2/3"
        try:
            _checked(self.lib.kcp_shmem_initialize_windows(
                uid, len(uid), self.rank, self.size, self.engine, heads, self.mode, False), "init")
        except Exception as exc:
            error = exc
        _agree(self, f"SHMEM init ({self._route})", (), error)
        try:
            self.arena = self.lib.kcp_shmem_allocate_forward(self.size, heads, self.mode)
            if not self.arena:
                raise MemoryError("SHMEM window allocation failed")
            words = (ctypes.c_int64 * (5 + self.size))()
            words[5:] = list(range(self.size))
            _checked(self.lib.kcp_shmem_context_forward(
                self.arena, self.rank, self.size, self.rank, heads, self.mode, words), "window")
            if words[0] != self.mode or words[3] != _relay_window_bytes(heads, self.mode):
                raise RuntimeError("incompatible SHMEM relay window")
            self.window_bytes = int(words[3])
            self.comm = torch.tensor(list(words), device=self.device, dtype=torch.int64)
            if opt == "1":
                self._window_key = self.comm.data_ptr()
                _checked(start(self._window_key), "open inline CP plan")
                self._retire = finish
        except Exception as exc:
            error = exc
        status = _group_records(self, (int(error is not None), int(bool(self.arena))))
        for rank, (failed, _) in enumerate(status):
            if failed:
                # Free is symmetric: if allocation itself failed on a peer,
                # all ranks finalize the heap without a partial free.
                if self._retire is not None:
                    self._retire(self._window_key)
                    self._retire = None
                arena, self.arena = self.arena, None
                self.lib.kcp_shmem_finalize(arena if all(r[1] for r in status) else None)
                raise RuntimeError(f"SHMEM window failed on group rank {rank} ({self._route})") from error

    def close(self):
        with self._calls:
            self._close()

    def _close(self):
        if self.arena is None:
            return
        retired = 0
        if self._retire is not None:
            if self._creator is not current_thread() or torch.npu.current_device() != self.device.index:
                raise RuntimeError("close a planned CP session on its creating thread and device")
            retired = self._retire(self._window_key)
            self._retire = None
        self.stream.synchronize()
        arena, self.arena = self.arena, None
        error = None
        try:
            _checked(self.lib.kcp_shmem_check_forward(
                arena, self.size, self.num_heads, self.mode, self.epoch), "completion")
        except Exception as exc:
            error = exc
        try:
            _checked(self.lib.kcp_shmem_finalize(arena), "finalize")
        except Exception as exc:
            if error is None:
                error = exc
        if retired and error is None:
            error = RuntimeError(f"CP plan release returned {retired}")
        _agree(self, f"SHMEM completion or finalize ({self._route})", (), error)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def create_flash_kda_cp_session(*, cp_group, num_heads):
    return FlashKdaCpSession(cp_group, num_heads)


@dataclass(frozen=True)
class FlashKdaCpContext:
    session: FlashKdaCpSession
    offsets: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    tokens: int
    segments: int
    chunks: int
    exchange: int
    _pre: int = field(init=False, repr=False, compare=False)
    _post: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        # These validated host spans stay constant throughout a bound partition.
        object.__setattr__(self, "_pre", int(self.pre[0]))
        object.__setattr__(self, "_post", int(self.post[0]))


    @property
    def _heads(self):
        return self.session.num_heads


class _WindowSession(FlashKdaCpSession):
    """Single-node session with a fixed full worker footprint.

    Bind the same ordered partitions on all peers. At each epoch, submit
    the same active head count and partition across ranks. Binding is
    collective. Forward never performs a new host agreement.
    """
    _variable_heads = True


def _window_session(*, cp_group, num_heads):
    return _WindowSession(cp_group, num_heads)


def _active_count(session, heads):
    active = operator.index(heads)
    if not 1 <= active <= session.num_heads:
        raise ValueError("active heads outside CP capacity")
    if active != session.num_heads and (not session._variable_heads or
            _relay_window_bytes(active, 5) != _relay_window_bytes(session.num_heads, 5)):
        raise ValueError("incompatible local CP window")
    return active


@dataclass(frozen=True)
class _WindowContext(FlashKdaCpContext):
    _active: int

    def __post_init__(self):
        super().__post_init__()
        if not self.session._variable_heads:
            raise ValueError("window context needs a variable session")
        object.__setattr__(self, "_active", _active_count(self.session, self._active))

    @property
    def _heads(self):
        return self._active


def _relay_partition(cu_seqlens, session, partition_layout, cu_seqlens_cpu):
    signature = (-1,) * 8
    if partition_layout != "contiguous":
        raise ValueError("the device relay supports contiguous CP partitions only")
    if isinstance(cu_seqlens, FLACPContext):
        ctx = cu_seqlens
        if ctx.layout != partition_layout or cu_seqlens_cpu is not None:
            raise ValueError("expected a contiguous FLA context without extra boundaries")
        group = dist.group.WORLD if session.group is None else session.group
        if ctx.group is not group or ctx.group is None or ctx.cu_seqlens_cpu is None:
            raise ValueError("a local FLA context must use the session's process group")
        # Already local. Splitting a second time would lose cross-rank state.
        local = _edges(ctx.cu_seqlens_cpu)
        pre, post = operator.index(ctx.pre_num_ranks), operator.index(ctx.post_num_ranks)
        if not (0 <= pre <= session.rank and 0 <= post < session.size - session.rank):
            raise ValueError("invalid prefix or suffix span in the FLA context")
    else:
        ends = _edges(cu_seqlens)
        if cu_seqlens_cpu is not None and _edges(cu_seqlens_cpu) != ends:
            raise ValueError("inconsistent cu_seqlens mirrors")
        local, meta = _partition(ends, session.size, session.rank, partition_layout)
        signature = tuple(hashlib.blake2s(array("q", ends), digest_size=8).digest())
        pre, post = meta["pre_num_ranks"], meta["post_num_ranks"]
    if (len(local) < 2 or local[0] != 0 or local[-1] >= 2**31
            or any(a >= b or b % 64 for a, b in zip(local, local[1:]))):
        raise ValueError("BT64 relay requires increasing and 64-token aligned fragments")
    return local, pre, post, signature


def build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous", cu_seqlens_cpu=None):
    """Collectively bind global boundaries or rank-local contiguous FLA contexts.

    Each rank participates once per construction. Reuse a bound context freely
    for the same partition. Execution adds no metadata collectives.
    """
    return _bind_window_context(cu_seqlens, session=session, heads=session.num_heads,
                                partition_layout=partition_layout, cu_seqlens_cpu=cu_seqlens_cpu)


def _bind_window_context(cu_seqlens, *, session, heads, partition_layout="contiguous", cu_seqlens_cpu=None):
    """Keep the capacity immutable and validate the active count at bind."""
    error = None
    variable = session._variable_heads
    metadata = (0,) * (14 if variable else 13)
    try:
        if not session.arena:
            raise RuntimeError("closed relay session")
        active = _active_count(session, heads)
        local, pre, post, signature = _relay_partition(cu_seqlens, session, partition_layout, cu_seqlens_cpu)
        metadata = (local[-1], pre, post, len(local) - 1, session.epoch, *signature)
        if variable:
            metadata += (active,)
    except Exception as exc:
        error = exc
    rows = _agree(session, "partition", metadata, error)
    if any((r[0], r[4]) != (rows[0][0], rows[0][4]) for r in rows):
        raise ValueError("all CP ranks must agree on local length and session epoch")
    if variable:
        if any(r[-1] != rows[0][-1] for r in rows):
            raise ValueError("all CP ranks must agree on active heads")
        rows = [r[:-1] for r in rows]
    # A local FLA context may lack the global boundaries. Only compare
    # signatures from ranks that actually supplied the global representation.
    if len({tuple(r[5:]) for r in rows if r[5] >= 0}) > 1:
        raise ValueError("inconsistent global CP boundaries")
    for left, right in zip(rows, rows[1:]):
        # Two consecutive shards continue the same sequence iff the left
        # suffix and the right prefix both cross the cut. A reset anywhere
        # inside the adjacent shard limits its contribution to one rank.
        if left[2] or right[1]:
            expected_pre = 1 + (left[1] if left[3] == 1 else 0)
            expected_post = 1 + (right[2] if right[3] == 1 else 0)
            if right[1] != expected_pre or left[2] != expected_post:
                raise ValueError("inconsistent CP prefix and suffix spans across ranks")
    args = (
        session, torch.tensor(local, dtype=torch.int32, device=session.device),
        _stable._host_ints([pre]), _stable._host_ints([post]),
        local[-1], len(local)-1, local[-1] // 64, session.mode)
    partition = _WindowContext(*args, active) if variable else FlashKdaCpContext(*args)
    # Use the first fully validated partition only. No extra collective or
    # cross-stream dependency. No tensor contents are read in this query.
    if session._prime is not None:
        with session._calls:
            if (session._prime is not None and session.arena and session.epoch == 0
                    and session._creator is current_thread()
                    and session.device.index == torch.npu.current_device()):
                prime, session._prime = session._prime, None
                prime(session.comm, partition.offsets, partition._pre, partition._post,
                      partition._heads, partition.tokens, partition.exchange,
                      128**-0.5, -5.0, session._bound_raw_stream)
    return partition


_NO_CP_CACHES = (None,) * 15


def flash_kda_cp(q,k,v,g,beta,*,cp_context,A_log=None,dt_bias=None,initial_state=None,scale=None,
                 layout="BNSD",use_qk_l2norm_in_kernel=True,use_gate_in_kernel=True,
                 use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,lower_bound=None,
                 output_final_state=False,return_intermediate_states=False,disable_recompute=False,
                 state_v_first=False,safe_gate=True):
    ctx = cp_context
    session = ctx.session
    with session._calls:
        if (not session.arena or torch.npu.current_device() != session.device.index
                or session.comm.device != session.device):
            raise RuntimeError("KDA CP needs its open session on the bound stream")
        if (layout != "BNSD" or initial_state is not None or dt_bias is not None
                or output_final_state or return_intermediate_states or disable_recompute
                or state_v_first or allow_neg_eigval):
            raise ValueError("this kernel implements aligned BNSD output-only KDA forward")
        if not (safe_gate and use_gate_in_kernel and use_qk_l2norm_in_kernel and use_beta_sigmoid_in_kernel):
            raise ValueError("this kernel requires safe gate, Q/K normalization and beta sigmoid")
        if A_log is None:
            raise ValueError("expected contiguous FP32 A_log[HV] on the session device")
        if torch.is_grad_enabled() and any(x.requires_grad for x in (q,k,v,g,beta,A_log)):
            raise ValueError("A2 chunk64 CP supports inference only")
        scale = 128**-0.5 if scale is None else float(scale)
        lower = -5.0 if lower_bound is None else float(lower_bound)
        if not math.isfinite(scale) or not -5.0 <= lower < 0.0:
            raise ValueError("expected finite query scale and lower_bound in [-5, 0)")
        epoch = session.epoch + 1
        if epoch > 2**31-1:
            raise OverflowError("SHMEM epoch exhausted")
        if session._retire is not None:
            if session._creator is not current_thread():
                raise RuntimeError("use a planned CP session on its creating thread")
            fmt = session._format
            device = session.device
            # Keep subclass dispatch in Python. The native path checks each
            # current tensor again, never relying on a previous format.
            inputs = (q,k,v,g,beta,A_log,ctx.offsets,session.comm)
            native = session._checked_op is not None
            # Never rely on the negative bit surviving dispatcher handling.
            # Metadata-only inputs may select the Meta kernel before the
            # checked NPU implementation runs. Reject them explicitly.
            tensor_type = torch.Tensor
            for x in inputs:
                if type(x) is not tensor_type:
                    native = False
                    break
                if x.is_neg() or x.is_meta:
                    raise ValueError("planned CP requires ordinary ND, NCHW, NCDHW or NCL tensor storage")
            if native:
                op = session._checked_op
            else:
                for x in inputs:
                    if x.device != device or x.is_neg():
                        raise ValueError("planned CP requires ordinary ND, NCHW, NCDHW or NCL tensor storage")
                for x in inputs:
                    if fmt(x) not in (0, 2, 30, 47):
                        raise ValueError("planned CP requires ordinary ND, NCHW, NCDHW or NCL tensor storage")
                op = session._planned_op
        else:
            op = _stable._bound_op("npu_flash_kda_cp_bnsd")
        # Never reuse a raw stream pointer. Other Python calls above can
        # change the current device or stream, even for a planned session.
        read_stream = session._direct_stream
        if read_stream is not None and session._retire is not None:
            active_device = torch.npu.current_device()
            if active_device != session.device.index:
                raise RuntimeError("KDA CP needs its open session on the bound stream")
            stream = int(read_stream(active_device))
        else:
            stream = _stable._current_stream_ptr()
        if stream != session._bound_raw_stream:
            raise RuntimeError("KDA CP needs its open session on the bound stream")
        try:
            out = op(q, k, v, g, beta, A_log, ctx.offsets, session.comm, ctx._pre, ctx._post,
                     ctx._heads, ctx.tokens, ctx.exchange, epoch, scale, lower, stream)
        except (RuntimeError, ValueError) as exc:
            if "expected contiguous BF16 BNSD" in str(exc) or "planned CP requires ordinary" in str(exc):
                raise ValueError(str(exc)) from exc
            raise
        session.epoch = epoch
        return FlashKdaCpFwdResult(out, *_NO_CP_CACHES)
