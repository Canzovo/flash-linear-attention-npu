"""Profile the existing GDN BT64 three-operator CP baseline."""
import argparse
import ctypes
import math
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu
from fla_npu.ops import ascendc


def inputs(tokens, hk, hv, rank, device, match_bf16_beta=False):
    rng = torch.Generator().manual_seed(7342 + rank)
    def bf16(shape, gain):
        return (torch.randn(shape, generator=rng) * gain).to(torch.bfloat16).to(device)
    q = bf16((1, hk, tokens, 128), 0.05)
    k = bf16((1, hk, tokens, 128), 0.05)
    v = bf16((1, hv, tokens, 128), 0.05)
    g = (-0.005 - 0.01 * torch.rand((1, hv, tokens), generator=rng)).to(device)
    # The BT64 Prepare OpDef selects the gate and beta dtypes together.
    beta = torch.randn((1, hv, tokens), generator=rng) * 0.1
    if match_bf16_beta:
        beta = beta.bfloat16().float()
    beta = beta.to(device)
    return q, k, v, g, beta


class ShmemGather:
    def __init__(self, lib, rank, size, bytes_per_rank, endpoint):
        self.lib = ctypes.CDLL(lib)
        addr = ctypes.c_void_p
        integer = ctypes.c_int
        self.lib.FlashGdnCpBenchOpen.argtypes = [
            integer, integer, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(addr)
        ]
        self.lib.FlashGdnCpBenchAllGather.argtypes = [
            addr, addr, addr, ctypes.c_size_t, integer, integer, addr
        ]
        self.lib.FlashGdnCpBenchClose.argtypes = [addr]
        self.arena = addr()
        self.rank, self.size = rank, size
        self.bytes = bytes_per_rank
        self.check(self.lib.FlashGdnCpBenchOpen(
            rank, size, endpoint.encode(), bytes_per_rank, ctypes.byref(self.arena)
        ))

    @staticmethod
    def check(result):
        if result != 0:
            raise RuntimeError(f"SHMEM baseline transport failed with error {result}")

    def __call__(self, output, input):
        self.check(self.lib.FlashGdnCpBenchAllGather(
            self.arena, input.data_ptr(), output.data_ptr(), self.bytes,
            self.rank, self.size, torch.npu.current_stream().npu_stream
        ))

    def close(self):
        self.check(self.lib.FlashGdnCpBenchClose(self.arena))


def baseline(tensors, metadata, rank, size, gather):
    q, k, v, g, beta = tensors
    qh, kh, _, _, _, prefix_g, w, u, _ = ascendc.npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta, chunk_size=64, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, output_a=False)
    hm = ascendc.npu_pre_process_fwd_kernel_merged(kh, w, u, prefix_g, cu_seqlens=metadata)
    gathered = torch.empty((size, *hm.shape[1:]), dtype=hm.dtype, device=hm.device)
    gather(gathered, hm.contiguous())
    entry = torch.zeros(hm.shape[:-1] + (128,), dtype=hm.dtype, device=hm.device)
    if rank:
        ascendc.npu_merge_fwd_bwd_kernel(entry[0], gathered, rank, rank, forward=True)
    h, vnew, _ = ascendc.npu_chunk_fwd_h(
        kh, w, u, g=prefix_g, initial_state=entry,
        output_final_state=False, chunk_size=64)
    return ascendc.npu_chunk_fwd_o(
        qh, kh, vnew, h, 1 / math.sqrt(128), g=prefix_g,
        chunk_size=64, output_layout="BSND")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--hk", type=int, default=16)
    p.add_argument("--hv", type=int, default=32)
    p.add_argument("--devices", required=True, help="Local physical device IDs in process order")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--match-bf16-beta", action="store_true", help="Match the chunk32 BF16 beta values")
    p.add_argument("--shmem-bridge", help="Use the independently built SHMEM transport for this baseline")
    p.add_argument("--shmem-endpoint", default="tcp://127.0.0.1:28985")
    args = p.parse_args()
    device_idx = int(args.devices.split(",")[int(os.environ["LOCAL_RANK"])])
    torch.npu.set_device(device_idx)
    device = torch.device("npu", device_idx)
    dist.init_process_group("gloo" if args.shmem_bridge else "hccl", timeout=timedelta(seconds=120))
    shmem = None
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        if args.tokens % size:
            raise ValueError("global sequence length must be divisible by CP")
        count = args.tokens // size
        tensors = inputs(count, args.hk, args.hv, rank, device, args.match_bf16_beta)
        meta = [0, count]
        gather = dist.all_gather_into_tensor
        if args.shmem_bridge:
            shmem = ShmemGather(args.shmem_bridge, rank, size, args.hv * 128 * 256 * 4, args.shmem_endpoint)
            gather = shmem
        for _ in range(args.warmup):
            baseline(tensors, meta, rank, size, gather)
        torch.npu.synchronize()
        dist.barrier()
        out = baseline(tensors, meta, rank, size, gather)
        torch.npu.synchronize()
        assert out.shape == (1, count, args.hv, 128)
        assert torch.isfinite(out[0, -1]).all().item()
        print(f"baseline PASS tokens={args.tokens} cp={size} rank={rank}", flush=True)
    finally:
        if shmem is not None:
            torch.npu.synchronize()
            shmem.close()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
