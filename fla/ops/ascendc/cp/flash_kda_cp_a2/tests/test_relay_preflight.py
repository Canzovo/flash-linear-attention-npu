"""CPU-only CP preflight tests. Uses real Gloo with virtual SHMEM/NPU devices.

Run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and GLOO_SOCKET_IFNAME=lo.
The second pass emulates HCCL tensor placement over the same CPU Gloo group.
"""
import argparse
import ctypes
from datetime import timedelta
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest import TestCase

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class VirtualTorch:
    int32, int64, uint8 = torch.int32, torch.int64, torch.uint8
    virtual = SimpleNamespace(index=0)
    bfloat16, float32 = torch.bfloat16, torch.float32
    is_grad_enabled = staticmethod(lambda: False)

    @staticmethod
    def empty(shape, *, dtype, device):
        return SimpleNamespace(shape=shape, dtype=dtype, device=device, is_contiguous=lambda: True)

    stream = SimpleNamespace(npu_stream=37, synchronize=lambda: None)
    npu = SimpleNamespace(current_stream=lambda: VirtualTorch.stream, current_device=lambda: 0)

    @classmethod
    def device(cls, dev, *args):
        return cls.virtual if dev == "npu" else torch.device(dev, *args)

    def tensor(self, data, *, dtype, device):
        if dtype == self.int64:
            assert device is self.virtual
            return SimpleNamespace(device=device, values=tuple(data))
        if dtype != self.int64:  # Tables, UID or local offsets.
            if dtype == self.uint8 or isinstance(data[0], tuple):
                assert (device is self.virtual) == self.hccl, "metadata on wrong device"
            else:
                assert device is self.virtual
        assert device is self.virtual or device.type == "cpu"
        return torch.tensor(data, dtype=dtype, device="cpu")


class Collective:
    group = dist.group
    get_rank = staticmethod(dist.get_rank)
    get_global_rank = staticmethod(dist.get_global_rank)
    get_world_size = staticmethod(dist.get_world_size)
    ReduceOp = dist.ReduceOp

    def __init__(self, backend):
        self.backend = backend
        self.reductions = self.broadcasts = 0

    def get_backend(self, group):
        return self.backend

    def all_reduce(self, x, op, group):
        assert x.dtype == torch.int32 and op == dist.ReduceOp.SUM
        assert x.shape[0] == dist.get_world_size(group)
        assert all(not row.any() for i,row in enumerate(x) if i != dist.get_rank(group))
        self.reductions += 1
        dist.all_reduce(x, op=op, group=group)

    def broadcast(self, x, src, group):
        self.broadcasts += 1
        assert x.dtype == torch.uint8
        dist.broadcast(x, src=src, group=group)

    def all_gather(self, *args, **kwargs):
        raise AssertionError("unexpected AllGather")


class Native:
    def __init__(self):
        self.fail_uid = False
        self.inject = ""
        self.init = self.close = self.allocated = 0
        self.checks = []

    def kcp_shmem_uid(self, buf, size):
        if self.fail_uid:
            return -1
        ctypes.memset(buf, 37, size)
        return 0

    def kcp_shmem_initialize_windows(self, uid, size, rank, world, engine, heads, mode, reverse):
        assert uid.raw == bytes([37])*4096 and size == 4096 and not reverse
        self.init += 1
        self.route = (world, heads, engine, mode)
        return -1 if self.inject == "init" else 0

    def kcp_shmem_allocate_forward(self, world, heads, mode):
        self.allocated += 1
        assert self.route == (world, heads, self.route[2], mode)
        return None if self.inject == "allocate" else 1

    def kcp_shmem_context_forward(self, arena, rank, world, pe, heads, mode, words):
        assert arena == 1 and rank == pe and mode in (5, 6)
        assert list(words[5:]) == list(range(world))
        size = min(heads, 20)*132096 if mode == 5 else min(heads, 19)*132352
        words[:5] = (mode, rank, arena, size, heads)
        if self.inject == "stale":
            words[3] = min(heads, 20)*132096
        return -1 if self.inject == "context" else 0

    def kcp_shmem_check_forward(self, arena, world, heads, mode, epoch):
        assert self.route == (world, heads, self.route[2], mode)
        self.checks.append((mode, epoch))
        if self.inject == "raise":
            raise RuntimeError("mock native check error")
        return -3 if self.inject == "check" else 0

    def kcp_shmem_finalize(self, arena):
        self.close += 1
        self.freed = arena
        return -1 if self.inject == "finalize" else 0


def load(repo):
    package = ModuleType("probe")
    package.__path__ = [str(repo / "torch_custom/fla_npu/fla_npu")]
    sys.modules["probe"] = package
    sys.modules["probe.ops"] = ModuleType("probe.ops")
    sys.modules["probe.ops.ascendc"] = ModuleType("probe.ops.ascendc")
    sys.modules["probe.ops.ascendc"]._stable = SimpleNamespace(_host_ints=lambda v: tuple(v))
    return importlib.import_module("probe.cp")


def exercise(cp, backend, rank):
    check = TestCase()
    native = Native()
    cp.dist, cp.torch = Collective(backend), VirtualTorch()
    cp.torch.hccl = backend == "hccl"
    cp._host_library = lambda: native
    create = cp.create_flash_kda_cp_session
    bind = cp.build_flash_kda_cp_context
    os.environ["FLA_KDA_CP_SHMEM_ENGINE"] = "1"
    for key in ("LOCAL_WORLD_SIZE", "GROUP_RANK", "FLA_KDA_CP_RELAY_PROXY"):
        os.environ.pop(key, None)
    for value, error in (("28",TypeError), (32,ValueError)):
        with check.assertRaises(error):
            create(cp_group=None,num_heads=value if rank == 1 else 28)
    for invalid in ("bad", "2"):
        os.environ["FLA_KDA_CP_SHMEM_ENGINE"] = invalid if rank == 2 else "1"
        with check.assertRaises(ValueError):
            create(cp_group=None,num_heads=28)
    os.environ["FLA_KDA_CP_SHMEM_ENGINE"] = "1"
    if rank == 1:
        cp._host_library = lambda: (_ for _ in ()).throw(OSError("missing host library"))
    with check.assertRaises(RuntimeError):
        create(cp_group=None,num_heads=28)
    cp._host_library = lambda: native
    assert cp.dist.broadcasts == 0
    native.fail_uid = True
    with check.assertRaisesRegex(RuntimeError,"unique ID"):
        create(cp_group=None,num_heads=28)
    assert cp.dist.broadcasts == 1 and native.init == 0
    native.fail_uid = False
    with create(cp_group=None,num_heads=28) as session:
        edges = [0,384,1152,4992,6144]
        packed = [[0,384,1152,2048],[0,2048],[0,896,2048]][rank]
        dense = [0,6144]
        group = dist.group.WORLD
        local = cp.build_cp_context(torch.tensor(edges), group)
        for data in (edges, local.copy_for_backward(), local if rank == 1 else edges):
            ctx = bind(data, session=session)
            assert ctx.offsets.tolist() == packed and ctx.tokens == 2048
            assert ctx.pre == (rank,) and ctx.post == (2-rank,)
        ctx = bind([0,2048,4096,6144],session=session)
        assert ctx.offsets.tolist() == [0,2048] and ctx.pre == ctx.post == (0,)
        assert bind(dense,session=session).pre == (rank,)
        # Packed resets on both sides of the same rank. Its first and
        # last segments belong to different cross-rank chains.
        ctx = bind([0,2112,4032,6144],session=session)
        assert ctx.pre == (int(rank>0),) and ctx.post == (int(rank<2),)
        with check.assertRaisesRegex(ValueError, "rank 1"):
            bind([0,2111,6144] if rank == 1 else dense, session=session)
        with check.assertRaisesRegex(ValueError, "rank 1"):
            bind(dense,session=session,partition_layout="zigzag" if rank==1 else "contiguous")
        with check.assertRaisesRegex(ValueError, "global"):
            bind([0,128 if rank==1 else 64,6144],session=session)
        with check.assertRaisesRegex(ValueError, "rank 1"):
            bind(dense,session=session,cu_seqlens_cpu=[0,12288] if rank==1 else dense)

        def manual(length=2048, pre=rank, post=2-rank):
            return cp.FLACPContext(group=group,cu_seqlens_cpu=torch.tensor([0,length]),
                                  pre_num_ranks=pre,post_num_ranks=post)
        assert bind(manual(),session=session).tokens == 2048
        with check.assertRaisesRegex(ValueError,"local length"):
            bind(manual(2112 if rank==1 else 2048),session=session)
        with check.assertRaisesRegex(ValueError,"spans"):
            bind(manual(pre=0 if rank==1 else rank),session=session)
        with check.assertRaisesRegex(ValueError,"spans"):
            bind(manual(pre=1 if rank==2 else rank),session=session)
        with check.assertRaisesRegex(TypeError,"rank 1"):
            bind(manual(post=None if rank==1 else 2-rank),session=session)
        session.epoch = int(rank == 1)
        with check.assertRaisesRegex(ValueError,"epoch"):
            bind(dense,session=session)
        session.epoch = 0
        assert bind(dense,session=session).post == (2-rank,)
    assert native.init == native.close == 1
    assert cp.dist.reductions == 27, cp.dist.reductions
    # The unchanged fixed-session suite above still expects 27 reductions.
    import dataclasses
    with check.assertRaises(ValueError):
        (create if rank==1 else cp._window_session)(cp_group=None,num_heads=28)
    with check.assertRaises(ValueError):
        cp._window_session(cp_group=None,num_heads=19)
    os.environ["FLA_KDA_CP_RELAY_PROXY"]="1"
    with check.assertRaises(ValueError):
        cp._window_session(cp_group=None,num_heads=28)
    os.environ.pop("FLA_KDA_CP_RELAY_PROXY")
    assert native.init == native.close == 1
    with cp._window_session(cp_group=None,num_heads=28) as session:
        checks_at_entry=cp.dist.reductions
        def sized(n):
            return cp._bind_window_context(edges,session=session,heads=n)
        small,wide=sized(20),sized(28)
        assert small._heads==20 and wide._heads==28 and session.num_heads==28
        assert small.session is wide.session is session and session.epoch==0
        assert dataclasses.replace(small)._heads==20 and dataclasses.replace(wide)._heads==28
        with check.assertRaises(ValueError):
            dataclasses.replace(small,_active=29)
        with check.assertRaisesRegex(ValueError,"active heads"):
            sized(21 if rank==1 else 20)
        for invalid in (0,19,29):
            with check.assertRaisesRegex(ValueError,"rank 1"):
                sized(invalid if rank==1 else 20)
        with check.assertRaisesRegex(ValueError,"active heads"):
            bind(edges,session=session) if rank==1 else sized(20)
        assert cp.dist.reductions==checks_at_entry+7
        print("capacity checks passed",rank,flush=True)
    assert native.init == native.close == 2
    verify_routes(cp, rank)
    cp._host_library = lambda: native
    # Subgroup root is world rank 1. No default-group metadata collective
    # may occur here, because rank 0 does not participate.
    sub = dist.new_group([1,2],backend="gloo",timeout=timedelta(seconds=15))
    if rank:
        with create(cp_group=sub,num_heads=28) as session:
            assert bind([0,4096], session=session).tokens == 2048
            ctx = cp.FLACPContext(group=sub,cu_seqlens_cpu=torch.tensor([0,2048 if rank==1 else 2112]),
                                  pre_num_ranks=rank-1,post_num_ranks=2-rank)
            with check.assertRaisesRegex(ValueError,"local length"):
                bind(ctx, session=session)
        # The subgroup is no larger than one host. Global ranks 1 and
        # 2 nevertheless cross a host boundary with two local ranks.
        os.environ["LOCAL_WORLD_SIZE"] = "2"
        os.environ.pop("FLA_KDA_CP_SHMEM_ENGINE", None)
        with create(cp_group=sub, num_heads=20) as session:
            assert session.cross_node and (session.engine, session.mode) == (3, 6)
        os.environ["LOCAL_WORLD_SIZE"] = "4"
        with create(cp_group=sub, num_heads=20) as session:
            assert not session.cross_node and (session.engine, session.mode) == (1, 5)
        dist.destroy_process_group(sub)
    dist.barrier()
    if rank == 0:
        print(f"{backend} preflight PASS, world and subgroup routing, native errors and dispatch", flush=True)


def verify_routes(cp, rank):
    check = TestCase()
    create = cp.create_flash_kda_cp_session
    native = Native()
    cp._host_library = lambda: native
    engine_key, proxy_key = "FLA_KDA_CP_SHMEM_ENGINE", "FLA_KDA_CP_RELAY_PROXY"
    local_key, group_key = "LOCAL_WORLD_SIZE", "GROUP_RANK"

    def setup(engine=None, proxy=None, local=None, group=None):
        for key, value in zip((engine_key, proxy_key, local_key, group_key), (engine, proxy, local, group)):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)

    # A rank-local invalid or inconsistent request must fail before a UID.
    broadcasts = cp.dist.broadcasts
    setup()
    os.environ["FLA_KDA_CP_PREDICT"] = "9" if rank == 1 else "0"
    with check.assertRaisesRegex(ValueError, "rank 1"):
        create(cp_group=None, num_heads=28)
    os.environ["FLA_KDA_CP_PREDICT"] = "1" if rank == 2 else "0"
    with check.assertRaisesRegex(RuntimeError, "rank 2"):
        create(cp_group=None, num_heads=28)
    os.environ.pop("FLA_KDA_CP_PREDICT")
    for kwargs in (
        dict(proxy=2 if rank == 1 else 0),
        dict(proxy=int(rank == 2)),
        dict(engine=0 if rank == 1 else 1),
        dict(local=0 if rank == 2 else 4),
        dict(local=4 if rank == 0 else 3),
        dict(group=0 if rank == 1 else None),
    ):
        setup(**kwargs)
        with check.assertRaises(ValueError):
            create(cp_group=None, num_heads=28)
    assert native.init == 0 and cp.dist.broadcasts == broadcasts

    # No devices or buffers are involved. Check the real wrapper's operator
    # argument positions and stream without changing the forward schema.
    calls = []
    def bind(name):
        def submit(*args):
            calls.append((name, args))
            return cp.torch.empty((1, args[11], args[10], 128), dtype=torch.bfloat16, device=args[0].device)
        return submit
    cp._stable._bound_op = bind
    cp._stable._current_stream_ptr = lambda: cp.torch.stream.npu_stream
    for heads, kwargs, cross, engine, mode in (
        (20, {}, False, 1, 5),
        (28, dict(engine=1, local=3), False, 1, 5),
        (32, dict(proxy=1), False, 1, 6),
        (40, dict(engine=2), False, 2, 6),
        (56, dict(engine=3, proxy=0), False, 3, 6),
        (60, dict(engine=1, local=2), True, 1, 6),
        (64, dict(local=1), True, 3, 6),
        (80, dict(group=rank//2, local=4), True, 3, 6),
        (84, dict(group=4, local=4), False, 1, 5),
        (96, dict(engine=2, group=rank, local=1), True, 2, 6),
    ):
        setup(**kwargs)
        with create(cp_group=None, num_heads=heads) as session:
            assert (session.cross_node, session.engine, session.mode) == (cross, engine, mode)
            assert native.route == (3, heads, engine, mode)
            assert session.window_bytes == (2641920 if mode == 5 else 2514688)
            # Session binding freezes routing despite subsequent env changes.
            setup(engine=0, proxy=2, local=0)
            ctx = cp.build_flash_kda_cp_context([0, 6144], session=session)
            assert ctx.exchange == mode
            before = cp.dist.reductions
            shape = (1, heads, 2048, 128)
            q = cp.torch.empty(shape, dtype=torch.bfloat16, device=session.device)
            beta = cp.torch.empty(shape[:-1], dtype=torch.bfloat16, device=session.device)
            alpha = cp.torch.empty((heads,), dtype=torch.float32, device=session.device)
            assert (ctx._pre, ctx._post) == (rank, 2-rank)
            # The current stream is checked again on every call. Rejection must
            # not consume an epoch or submit any work.
            saved = len(calls)
            cp.torch.stream.npu_stream = 99
            with check.assertRaises(RuntimeError):
                cp.flash_kda_cp(q, q, q, q, beta, cp_context=ctx, A_log=alpha)
            cp.torch.stream.npu_stream = 37
            assert len(calls) == saved and session.epoch == 0
            with check.assertRaises(ValueError):
                cp.flash_kda_cp(q, q, q, q, beta, cp_context=ctx, A_log=alpha, lower_bound=0.0)
            assert len(calls) == saved and session.epoch == 0
            for epoch in (1, 2):
                result = cp.flash_kda_cp(q, q, q, q, beta, cp_context=ctx, A_log=alpha)
                assert len(result) == 16 and result[1:] == (None,)*15
                assert result.out.shape == (1, 2048, heads, 128)
                name, args = calls[-1]
                assert name == "npu_flash_kda_cp_bnsd" and args[7] is session.comm
                assert len(args) == 17 and args[6] is ctx.offsets
                assert args[8:14] == (rank, 2-rank, heads, 2048, mode, epoch)
                assert args[14:] == (128**-0.5, -5.0, 37)
                assert session.epoch == epoch
            assert cp.dist.reductions == before
        with check.assertRaises(RuntimeError):
            cp.flash_kda_cp(q, q, q, q, beta, cp_context=ctx, A_log=alpha)
        assert native.checks[-1] == (mode, 2)
        session.close()
    assert native.init == native.allocated == native.close == 10 and len(calls) == 20

    setup(engine=1, local=2)
    for fail in ("init", "allocate", "context", "stale", "check", "raise", "finalize"):
        native = Native()
        native.inject = fail if rank == 1 else ""
        with check.assertRaisesRegex(RuntimeError, "cross-node MTE"):
            with create(cp_group=None, num_heads=28) as session:
                assert fail in ("check", "raise", "finalize")
                session.epoch = 3
        if fail == "init":
            assert native.allocated == native.close == 0
        else:
            assert native.allocated == native.close == 1
            assert native.freed == (None if fail == "allocate" else 1)
    setup()


def worker(rank, repo, file):
    dist.init_process_group("gloo",init_method=file,world_size=3,rank=rank,timeout=timedelta(seconds=25))
    try:
        cp = load(repo)
        exercise(cp,"gloo",rank)
        exercise(cp,"hccl",rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[6])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        init = (Path(temp)/"store").as_uri()
        mp.start_processes(worker,args=(args.repo.resolve(),init),nprocs=3,join=True,start_method="fork")
