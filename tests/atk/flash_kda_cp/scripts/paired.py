# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Paired Safe Gate measurements with the five flashserve operators on the same tensors."""
import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch
import torch_npu
import torch.distributed as dist
from fla_npu.ops import ascendc as ops

from _kda_cp_plan import build_plan
from matrix import SUITES, SYNTHETIC_GATES, cases, g0_npu_inputs, set_gate
from scan_links import LOCAL_LEVELS, cut_order, fixed_cuts, scan_links, tree_links
from scan_policy import ScanPolicy


def baseline(inputs, case, rank):
    q, k, v, g, beta, alpha = inputs
    heads, tokens, world = case["heads"], case["tokens"], case["cp"]
    start = rank * tokens
    stop = start + tokens
    edges = case["cu_seqlens"]
    cu = [0] + [p - start for p in edges if start < p < stop] + [tokens]
    pre = rank - max(p for p in edges if p <= start) // tokens
    post = (min(p for p in edges if p >= stop) - 1) // tokens - rank
    gk, aqk, _, w, u, _, kg, qs, *_ = ops.chunk_kda_fwd_prepare(
        q, k, v, g, beta, 128**-0.5, layout="BNSD", cu_seqlens=cu,
        backward_mode="forward", safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        A_log=alpha, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_exp2=True)
    summary = torch.zeros(heads, 128, 256, dtype=torch.float32, device=q.device)
    if post:
        summary = ops.pre_process_fwd_kernel_merged(
            kg, w, u, gk=gk, cu_seqlens=cu[-2:], chunk_size=64)[0]
    packets = [torch.empty_like(summary) for _ in range(world)]
    dist.all_gather(packets, summary.contiguous())
    initial = torch.zeros(len(cu) - 1, heads, 128, 128, dtype=torch.float32, device=q.device)
    if pre:
        ops.merge_fwd_bwd_kernel(initial[0], torch.stack(packets), pre, rank,
                                 forward=True, state_v_first=False)
    h, vn, _ = ops.chunk_fwd_h(kg, w, u, gk=gk, initial_state=initial, cu_seqlens=cu,
                               save_new_value=True, output_final_state=False, use_exp2=True)
    return ops.chunk_kda_fwd_finalize(qs, aqk, vn, h, cu_seqlens=cu, output_layout="BSND")


def check(rc):
    if rc:
        raise RuntimeError(f"native operation failed with status {rc}")


class Bridge:
    """One device and one stream. The input tensors are owned by the caller."""

    def __init__(self, rank, world, scan, hosts_by_pe=None, cut=None, rank_to_pe=None, policy=None,
                 send_first=False, native=False, local_first=False, direct_table=None, pair_heads=False,
                 stream_table=None, column_table=None, scan_comparison=None, route_mask=None):
        self.rank_to_pe = tuple(range(world)) if rank_to_pe is None else tuple(rank_to_pe)
        if sorted(self.rank_to_pe) != list(range(world)):
            raise ValueError("invalid SHMEM PE mapping")
        if send_first and scan not in (1, 3):
            raise ValueError("send-first requires C1 or C3")
        if local_first and (scan != 3 or cut != 0 or not send_first):
            raise ValueError("local-first requires zero cut and send-first")
        self.local_first = local_first
        self.send_first = send_first
        self.cut = cut
        self.hosts_by_pe = tuple(hosts_by_pe) if hosts_by_pe is not None else None
        self.policy = None
        if policy is not None:
            if scan != 0 or cut is not None or not self.hosts_by_pe:
                raise ValueError("adaptive scans require topology and no forced path")
            self.policy = ScanPolicy(policy, os.environ["KDA_BRIDGE"], self.rank_to_pe, self.hosts_by_pe)
        self.last_scan = scan
        self.scan = scan
        self.rank, self.world = rank, world
        self.lib = ct.CDLL(os.environ["KDA_BRIDGE"])
        if column_table and (not stream_table or getattr(self.lib, "kda_column_tiles", lambda: 0)() != 160):
            raise ValueError("column table requires 160-tile columns and stream calibration")
        if stream_table and (not direct_table or getattr(self.lib, "kda_stream_tiles", lambda: 0)() != 64):
            raise ValueError("stream table requires the 64-tile stream and direct calibration")
        self.scan_comparison = None
        if scan_comparison is not None:
            if not column_table or not hasattr(self.lib, "kda_family_bytes"):
                raise ValueError("scan comparison requires the calibrated shared C1/C3 build")
            from direct_policy import ScanComparison
            self.scan_comparison = ScanComparison(scan_comparison)
        self.direct = None
        self.pair_heads = pair_heads
        if direct_table or pair_heads:
            if scan != 3 or cut != 0 or not send_first or (direct_table and (local_first or pair_heads)):
                raise ValueError("expected direct zero-cut experiment")
            if not hasattr(self.lib, "kda_pair_tiles") or self.lib.kda_pair_tiles() != 160:
                raise ValueError("expected paired head bridge")
            if direct_table:
                from direct_policy import DirectPolicy
                if not self.hosts_by_pe or len(self.hosts_by_pe) != world or len(set(self.hosts_by_pe)) != 1:
                    raise ValueError("requires an explicit single-host mapping")
                self.direct = DirectPolicy(direct_table, stream_table, column_table)
        if self.policy and self.policy.family and not hasattr(self.lib, "kda_family_bytes"):
            raise ValueError("calibrated C1 requires the shared family build")
        if self.cut == 4 and (scan != 3 or not getattr(self.lib, "kda_whole_cut", lambda: 0)()):
            raise ValueError("full prefix needs the isolated C1 handoff build")
        # Depth is immutable throughout a session. The original bridge has
        # four local levels and does not expose the experimental query.
        query_depth = getattr(self.lib, "kda_tree_depth", None)
        self.tree_depth = LOCAL_LEVELS if query_depth is None else query_depth()
        if not 1 <= self.tree_depth <= LOCAL_LEVELS:
            raise ValueError("unsupported local scan depth")
        self.lib.kda_init.argtypes = [ct.c_int, ct.c_int, ct.c_char_p]
        self.lib.kda_forward.argtypes = [ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_uint32] + [ct.c_void_p] * 8
        self.native = None
        if native:
            if not scan and self.policy is None:
                raise ValueError("native adapter requires a C1, C2 or C3 plan")
            path = Path(os.environ["KDA_BRIDGE"]).resolve().with_name("kda_native.so")
            spec = importlib.util.spec_from_file_location("kda_native", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if module.launch_address() != ct.cast(self.lib.kda_forward, ct.c_void_p).value:
                raise ValueError("native adapter and SHMEM session use different bridges")
            self.native = module.forward
        self.workspace = hasattr(self.lib, "kda_reserve")
        self.prepared = None
        self.sizes = {}
        self.allocation = {}
        address = os.environ["BOOTSTRAP"].encode()
        if self.workspace:
            self.lib.kda_open.argtypes = [ct.c_int, ct.c_int, ct.c_char_p, ct.c_int]
            self.lib.kda_reserve.argtypes = [ct.c_int] * 6 + [ct.POINTER(ct.c_uint64)]
            if not self.policy and scan not in (1, 2, 3):
                raise ValueError("dynamic workspace requires C1, C2 or C3")
            routes = 7 if self.policy else 5 if self.scan_comparison else (1 << (scan - 1))
            check(self.lib.kda_open(self.rank_to_pe[rank], world, address,
                                    routes if route_mask is None else route_mask))
        else:
            check(self.lib.kda_init(self.rank_to_pe[rank], world, address))
        self.cache = {}

    def view(self, case, device):
        n, heads = case["tokens"], case["heads"]
        # Scope real device, fixed safe-gate mode, build and policy to this session.
        # Gate test distribution has no role in planning.
        key = (tuple(case["cu_seqlens"]), heads, n, case["partition_layout"], device,
               self.rank_to_pe, self.hosts_by_pe, self.scan, self.cut, self.send_first, self.local_first,
               self.direct, self.pair_heads, self.scan_comparison)
        cached = self.cache.get(key)
        if cached is None:
            plan = build_plan(key[0], self.rank_to_pe, layout=key[3], hosts_by_pe=self.hosts_by_pe)
            scan = self.policy.route(plan, heads) if self.policy else self.scan
            part = plan.partitions[self.rank]
            if len(part.segments) > 64 or part.cu_seqlens[-1] != n:
                raise ValueError("invalid local partition")
            data = [n, heads, len(part.segments)]
            # The calibrated C1 entry always denotes zero cut with independent
            # outgoing segments first. Store the effective mode with its device plan.
            cut = 0 if self.policy and scan == 3 else self.cut
            send_first = (scan == 3) if self.policy else self.send_first
            local, pair, stream, columns = self.local_first, False, False, False
            if self.direct:
                choice = self.direct.choose(plan, heads, dynamic=self.workspace)
                if self.scan_comparison and self.scan_comparison.use_scan(
                        plan, heads, choice, dynamic=self.workspace):
                    scan, cut, send_first = 1, None, False
                else:
                    local, pair, stream = choice.local_first, choice.paired, choice.stream
                    columns = choice.columns
            elif self.pair_heads:
                from direct_wave import pair_eligible
                pair = pair_eligible(plan)
            order = cut_order(plan, self.rank, send_first, require_incoming=scan == 1,
                              local_first=local)
            for i in order:
                seg = part.segments[i]
                chain = plan.chains[seg.seq]
                j = seg.slot - chain[0].slot
                data.extend([seg.local_start, part.cu_seqlens[i+1],
                             self.rank_to_pe[chain[j-1].rank] if j else -1,
                             self.rank_to_pe[chain[j+1].rank] if j+1 < len(chain) else -1,
                             int(i >= part.front_num_seqs)])
            data.extend([0] * (323 - len(data)))
            if scan == 3:
                cuts = fixed_cuts(plan, self.rank, cut)
                data.extend(cuts[i] for i in order)
            elif scan == 2:
                data.extend(tree_links(plan, self.rank, levels=self.tree_depth))
            elif scan:
                data.extend(scan_links(plan, self.rank, order=order))
            meta = torch.tensor(data, dtype=torch.int32, device=device)
            if self.workspace:
                longest = max(b - a for a, b in zip(part.cu_seqlens, part.cu_seqlens[1:]))
                self.sizes[meta.data_ptr()] = (longest, len(part.segments) == 1, data[6] >= 0)
            cached = self.cache[key] = (scan, meta, cut, send_first, local, pair, stream, columns)
        self.last_scan, meta, self.last_cut, self.last_send_first, self.last_local, self.last_pair, self.last_stream, self.last_columns = cached
        return meta

    def prepare(self, case, device):
        if not self.workspace:
            return
        meta = self.view(case, device)
        if self.prepared is meta:
            return
        # The session owns one stream. Never rewrite GM addresses while
        # a consumer from the previous plan could still be running.
        torch.npu.current_stream(device).synchronize()
        h, n = case["heads"], case["tokens"]
        sizes = self.sizes[meta.data_ptr()]
        data = (ct.c_uint64 * 8)()
        self.prepared = None
        check(self.lib.kda_reserve(self.launch_scan, h, n, *sizes, data))
        self.prepared = meta
        self.allocation = dict(zip(("local_bytes", "symmetric_bytes", "heap_bytes", "runtime_extra_bytes",
                                    "slots", "helpers", "levels", "channel_stride"), data))
        self.allocation.update(longest=sizes[0], input_bytes=h*n*(4*128+1)*2+h*4,
                               output_bytes=h*n*128*2, plan_bytes=meta.numel()*4)
        if not self.allocation["symmetric_bytes"] <= self.allocation["heap_bytes"]:
            raise RuntimeError("invalid symmetric layout")

    def active_view(self, case, device):
        meta = self.view(case, device)
        if self.workspace and meta is not self.prepared:
            raise RuntimeError("prepare the workspace before changing plans")
        return meta

    @property
    def launch_scan(self):
        return 6 if self.last_columns else 5 if self.last_stream else 4 if self.last_pair else self.last_scan

    def __call__(self, inputs, case, rank):
        h, n = case["heads"], case["tokens"]
        q = inputs[0]
        shape = (1, h, n, 128)
        if (case["gate"] not in SYNTHETIC_GATES or not 1 <= h <= 128 or not 0 < n <= 16384 or
                rank != self.rank or case["cp"] != self.world or len(inputs) != 6 or
                q.device.type != "npu"):
            raise ValueError("benchmark expects Safe Gate BNSD and matching rank/device")
        if self.native is not None:
            # The adapter checks all tensor metadata and allocates a new output
            # on every call. Only the existing session plan is cached.
            meta = self.active_view(case, q.device)
            return self.native(*inputs, meta, h, n, self.launch_scan)
        if any(
                t.device != q.device or not t.is_contiguous() or t.shape != s or t.dtype != d
                for t, s, d in zip(inputs, [shape]*4 + [shape[:-1], (h,)],
                                   [torch.bfloat16]*5 + [torch.float32])):
            raise ValueError("benchmark expects Safe Gate BNSD and matching rank/device")
        meta = self.active_view(case, q.device)
        out = torch.empty((1, n, h, 128), dtype=q.dtype, device=q.device)
        stream = torch.npu.current_stream(q.device)
        check(self.lib.kda_forward(stream.npu_stream, h, 2, self.launch_scan, *(t.data_ptr() for t in inputs),
                                   out.data_ptr(), meta.data_ptr()))
        return out

    def close(self):
        torch.npu.synchronize()
        check(self.lib.kda_close())


def digest(tensors):
    hasher = hashlib.sha256()
    for x in tensors:
        hasher.update(memoryview(x.cpu().contiguous().view(torch.uint8).numpy()).cast("B"))
    return hasher.hexdigest()


def main(bridge_type=Bridge, case_factory=cases):
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", nargs="+", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--scan", action="store_const", dest="scan", const=1, default=0)
    strategy.add_argument("--tree", action="store_const", dest="scan", const=2)
    strategy.add_argument("--cut", type=int, choices=range(5), help="Fixed prefix in quarters")
    strategy.add_argument("--policy", type=Path, help="Offline C2/C3 calibration for this benchmark build")
    parser.add_argument("--native", action="store_true", help="Use the optional ATen adapter for the same bridge")
    parser.add_argument("--scan-comparison", type=Path, help="Compare the selected one-host C1 with C3")
    parser.add_argument("--column-table", type=Path, help="Optional resident V-slice model")
    parser.add_argument("--stream-table", type=Path, help="Optional cost model for dedicated producers")
    parser.add_argument("--direct-table", type=Path, help="One-host direct wave calibration")
    parser.add_argument("--pair-heads", action="store_true", help="Interleave eligible complete segments")
    parser.add_argument("--local-first", action="store_true",
                        help="In C1 zero-cut, process local sequences before a terminal receive")
    parser.add_argument("--send-first", action="store_true", help="C1/C3 independent outgoing segment first")
    parser.add_argument("--hosts-by-pe", type=int, nargs="+",
                        help="Physical host index of each SHMEM PE in launcher order")
    parser.add_argument("--gate", choices=SYNTHETIC_GATES, default="G0")
    parser.add_argument("--suite", choices=SUITES, default="main")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if args.cut is not None:
        args.scan = 3
    if args.scan_comparison and not args.column_table:
        parser.error("scan-comparison requires column-table")
    if args.column_table and not args.stream_table:
        parser.error("column-table requires stream-table")
    if args.stream_table and not args.direct_table:
        parser.error("stream-table requires direct-table")
    if (args.direct_table or args.pair_heads) and (args.cut != 0 or not args.send_first):
        parser.error("paired waves require --cut 0 --send-first")
    if args.direct_table and (args.local_first or args.pair_heads or not args.hosts_by_pe or
                              len(args.hosts_by_pe) != world or len(set(args.hosts_by_pe)) != 1):
        parser.error("direct-table needs one host and no fixed order or pairing override")
    if args.local_first and (args.cut != 0 or not args.send_first):
        parser.error("--local-first requires --cut 0 --send-first")
    topology = tuple(args.hosts_by_pe) if args.hosts_by_pe else None
    if (args.scan == 2 or args.policy) and (not topology or len(topology) != world or min(topology) < 0):
        parser.error("tree benchmark requires one nonnegative host index per PE")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    print("start", rank, world, ops.__file__, flush=True)
    dist.init_process_group(backend="hccl")
    hosts = dist.new_group(backend="gloo")
    # Prime the process group only. Neither path's KDA operators nor plans run here.
    dist.barrier()
    torch.npu.synchronize()
    fused = bridge_type(rank, world, args.scan, topology, args.cut, policy=args.policy,
                   send_first=args.send_first, native=args.native, local_first=args.local_first,
                   direct_table=args.direct_table, pair_heads=args.pair_heads, stream_table=args.stream_table,
                   column_table=args.column_table, scan_comparison=args.scan_comparison)
    sync = ct.CDLL("libascendcl.so").aclrtSynchronizeDeviceWithTimeout
    sync.argtypes = [ct.c_int32]
    matrix = list(case_factory(args.suite))
    for index in args.select:
        case = matrix[index]
        if world != case["cp"]:
            raise ValueError("the selected case belongs to another CP group")
        inputs = g0_npu_inputs(case, rank)
        set_gate(inputs[3], args.gate)
        case = dict(case, gate=args.gate)
        print("case", index, case, flush=True)
        fingerprint = digest(inputs)
        fused.prepare(case, inputs[0].device)
        if fused.workspace:
            with Path(f"workspace-{rank}.jsonl").open("a") as handle:
                print(json.dumps(dict(index=index, rank=rank, world=world, layout=case["layout"],
                                      heads=case["heads"], tokens=case["tokens"], mode=fused.launch_scan,
                                      **fused.allocation)), file=handle)
        first = {}
        for iteration in range(args.repeat + 1):
            pair = [("base", baseline), ("fused", fused)]
            if iteration % 2:
                pair.reverse()
            outputs = {}
            for variant, invoke in pair:
                torch.npu.synchronize()
                dist.barrier(group=hosts)
                check(sync(60000))
                result = invoke(inputs, case, rank)
                # Drain torch_npu's dispatch queue too. Both endpoints are recorded by msprof.
                torch.npu.synchronize()
                check(sync(60000))
                if result.shape != (1, case["tokens"], case["heads"], 128) or result.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected result {result.shape} {result.dtype}")
                outputs[variant] = result.cpu().contiguous()
                del result
            current = {name: digest([cpu]) for name, cpu in outputs.items()}
            if iteration == 0:
                first = current
            a, b = (outputs[name].float() for name in ("base", "fused"))
            delta = b - a
            row = dict(index=index, suite=args.suite, gate=args.gate, scan=fused.last_scan, cut=fused.last_cut,
                       send_first=fused.last_send_first, local_first=fused.last_local, pair_heads=fused.last_pair,
                       stream_heads=fused.last_stream, column_heads=fused.last_columns,
                       heads=case["heads"], tokens=case["tokens"], layout=case["layout"],
                       rank=rank, iteration=iteration, order=[v for v, _ in pair],
                       inputs=fingerprint, outputs=current, stable=current == first,
                       abs_max=delta.abs().max().item(), l2_diff=delta.norm().item(),
                       l2_base=a.norm().item(), finite=bool(torch.isfinite(delta).all()))
            if not row["stable"] or not row["finite"]:
                torch.save(outputs, f"failure-{index}-{iteration}-{rank}.pt")
            with Path(f"records-{rank}.jsonl").open("a") as handle:
                print(json.dumps(row), file=handle)
            print("pair", iteration, row["abs_max"], row["stable"], flush=True)
            del outputs, a, b, delta
        if digest(inputs) != fingerprint:
            raise RuntimeError("the input was modified")
        del inputs
    dist.barrier(group=hosts)
    fused.close()
    dist.destroy_process_group()
    print("validated", rank)


if __name__ == "__main__":
    main()
