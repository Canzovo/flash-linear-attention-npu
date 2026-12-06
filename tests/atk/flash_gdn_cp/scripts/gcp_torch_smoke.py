"""Verify the ACLNN FlashGdnCpFwd operator on the current Torch NPU stream."""
import argparse
import ctypes as c
import math
import os

import torch
import torch_npu

P = c.c_void_p
I64 = c.c_int64
U64 = c.c_uint64


class Acl:
    def __init__(self):
        meta = c.CDLL("libnnopbase.so")
        self.create_tensor = meta.aclCreateTensor
        self.create_tensor.argtypes = [P, U64, c.c_int, P, I64, c.c_int, P, U64, P]
        self.create_tensor.restype = P
        self.destroy_tensor = meta.aclDestroyTensor
        self.destroy_tensor.argtypes = [P]
        self.create_int = meta.aclCreateIntArray
        self.create_int.argtypes = [P, U64]
        self.create_int.restype = P
        self.destroy_int = meta.aclDestroyIntArray
        self.destroy_int.argtypes = [P]
        ops = c.CDLL(os.environ["FLA_GDN_CP_OPAPI_LIB"])
        self.query = ops.aclnnFlashGdnCpFwdGetWorkspaceSize
        self.query.argtypes = [P] * 11 + [I64] * 4 + [c.c_char_p, c.c_double] + [c.c_bool] * 6 + [P] * 14
        self.run = ops.aclnnFlashGdnCpFwd
        self.run.argtypes = [P, U64, P, P]

    def tensor(self, tensor):
        shape = (I64 * tensor.ndim)(*tensor.shape)
        strides = (I64 * tensor.ndim)(*tensor.stride())
        dtype = {torch.bfloat16: 27, torch.float32: 0, torch.int64: 9, torch.int32: 3}[tensor.dtype]
        result = self.create_tensor(shape, tensor.ndim, dtype, strides, 0, 2, shape, tensor.ndim, tensor.data_ptr())
        if result is None:
            raise RuntimeError("aclCreateTensor failed")
        return result

    @staticmethod
    def check(status):
        if status != 0:
            recent = c.CDLL("libascendcl.so").aclGetRecentErrMsg
            recent.restype = c.c_char_p
            raise RuntimeError(f"FlashGdnCpFwd ACL status {status}: {recent()}")

    def launch(self, tensors, context, rank, ranks, epoch, cu=None, partition=None):
        v = tensors[2]
        b, hv, tokens, dim = v.shape
        out = torch.empty((b, tokens, hv, dim), dtype=v.dtype, device=v.device)
        args = [self.tensor(x) for x in (*tensors, context, out)]
        boundaries = self.tensor(cu) if cu is not None else None
        pre = self.create_int((I64 * 1)(partition.pre if partition is not None else rank), 1)
        post = self.create_int((I64 * 1)(partition.post if partition is not None else ranks - 1 - rank), 1)
        try:
            size = U64()
            executor = P()
            self.check(self.query(
                *args[:5], None, None, boundaries, pre, post, args[5], 0, 0, 1, epoch, b"BNSD", 1 / math.sqrt(128),
                True, False, True, False, False, False, args[6], *([None] * 11), c.byref(size), c.byref(executor)
            ))
            workspace = torch.empty(size.value, dtype=torch.uint8, device=v.device)
            self.check(self.run(workspace.data_ptr(), size, executor, torch.npu.current_stream().npu_stream))
            return out
        finally:
            if boundaries is not None:
                self.destroy_tensor(boundaries)
            for tensor in args:
                self.destroy_tensor(tensor)
            self.destroy_int(pre)
            self.destroy_int(post)


def inputs(tokens, hk, hv, rank):
    rng = torch.Generator().manual_seed(7342 + rank)
    q = (torch.randn((1, hk, tokens, 128), generator=rng) * 0.05).bfloat16()
    k = (torch.randn((1, hk, tokens, 128), generator=rng) * 0.05).bfloat16()
    v = (torch.randn((1, hv, tokens, 128), generator=rng) * 0.05).bfloat16()
    g = -0.005 - 0.01 * torch.rand((1, hv, tokens), generator=rng)
    beta = (torch.randn((1, hv, tokens), generator=rng) * 0.1).bfloat16()
    return q, k, v, g, beta


def golden(tokens, hk, hv, rank, cu_seqlens=None):
    state = torch.zeros((hv, 128, 128), dtype=torch.float64)
    mapping = torch.arange(hv) // (hv // hk)
    starts = set(cu_seqlens or ())
    result = []
    for source in range(rank + 1):
        q, k, v, g, beta = (x[0].double() for x in inputs(tokens, hk, hv, source))
        q = (q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()).bfloat16().double()[mapping]
        k = (k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()).bfloat16().double()[mapping]
        for t in range(tokens):
            if source * tokens + t in starts:
                state.zero_()
            qt, kt = q[:, t], k[:, t]
            state = state * g[:, t, None, None].exp()
            predicted = torch.einsum("hk,hkv->hv", kt, state)
            residual = beta[:, t, None].sigmoid() * (v[:, t] - predicted)
            state.add_(torch.einsum("hk,hv->hkv", kt, residual))
            if source == rank:
                result.append(torch.einsum("hk,hkv->hv", qt, state) / math.sqrt(128))
    return torch.stack(result)[None, ...]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=35, help="Local sequence length")
    parser.add_argument("--cu-seqlens", nargs="+", type=int, help="Global packed sequence boundaries")
    parser.add_argument("--hk", type=int, default=1)
    parser.add_argument("--hv", type=int, default=2)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--stable", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--schedule", choices=("ag", "ptp", "balance", "ptp-balance"), default="ag")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    partition = None
    cu = None
    if args.cu_seqlens is not None:
        from fla_npu.ops.ascendc._flash_gdn_cp_partition import build_partition
        if args.cu_seqlens[-1] != args.tokens * args.ranks:
            parser.error("cu-seqlens must cover all local shards")
        partition = build_partition(args.cu_seqlens, rank=args.rank, world_size=args.ranks)
        cu = torch.tensor(partition.local_cu_seqlens, dtype=torch.int32, device=device)
    acl = Acl()
    if args.stable:
        from fla_npu.ops.ascendc._stable import _op, _current_stream_ptr
        os.environ["FLA_NPU_OP_API_LIBS"] = os.environ["FLA_GDN_CP_OPAPI_LIB"]
        stable_launch = _op("npu_flash_gdn_cp")
    values = [x.to(device) for x in inputs(args.tokens, args.hk, args.hv, args.rank)]
    host = (I64 * (5 + args.ranks))()
    session = c.CDLL(os.environ["FLA_GDN_CP_SESSION_LIB"])
    session.FlashGdnCpTestOpenMode.argtypes = [c.c_int, c.c_int, c.c_int, c.c_char_p, P, c.c_int]
    session.FlashGdnCpTestClose.argtypes = [U64]
    session.FlashGdnCpTestBarrier.argtypes = []
    mode = {"ag": 1, "ptp": 2, "balance": 3, "ptp-balance": 4}[args.schedule]
    acl.check(session.FlashGdnCpTestOpenMode(args.rank, args.ranks, args.hv, args.endpoint.encode(), host, mode))
    try:
        context = torch.tensor(list(host), dtype=torch.int64, device=device)
        for epoch in range(1, 2 + args.warmup if args.bench else 3):
            if args.bench and args.warmup and epoch == args.warmup + 1:
                acl.check(session.FlashGdnCpTestBarrier())
            print(f"rank={args.rank} calling epoch={epoch}", flush=True)
            if args.stable:
                packed = (cu, partition.pre, partition.post) if partition is not None else ()
                out = stable_launch(*values, context, args.rank, args.ranks, epoch,
                                    1 / math.sqrt(128), _current_stream_ptr(), *packed)
            else:
                out = acl.launch(values, context, args.rank, args.ranks, epoch, cu, partition)
            torch.npu.synchronize()
            if args.bench:
                assert torch.isfinite(out[0, -1]).all().item()
            else:
                expected = golden(args.tokens, args.hk, args.hv, args.rank, args.cu_seqlens)
                actual = out.cpu().double()
                print(f"rank={args.rank} epoch={epoch} max_abs={(expected - actual).abs().max().item():.8g}", flush=True)
                torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.02)
        print(f"PASS rank={args.rank}", flush=True)
    finally:
        acl.check(session.FlashGdnCpTestClose(host[2]))


if __name__ == "__main__":
    main()
