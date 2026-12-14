"""Single-node rank-local launch checks for the Stable ABI adapter (torchrun)."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from fla_npu import cp


@torch.no_grad()
def check():
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise RuntimeError("two ranks required")
    # The real caller stream is deliberately different from the default stream.
    saved = torch.npu.current_stream()
    active = torch.npu.Stream()
    with torch.npu.stream(active):
        with cp.create_flash_kda_cp_session(cp_group=None, num_heads=20) as session:
            ctx = cp.build_flash_kda_cp_context([0, 256, 768, 3328, 4096], session=session)
            shape = (1, 20, 2048, 128)
            q = torch.ones(shape, device="npu", dtype=torch.bfloat16)
            value = torch.zeros_like(q)
            beta = torch.zeros(shape[:-1], dtype=q.dtype, device=q.device)
            alpha = torch.zeros(20, dtype=torch.float32, device=q.device)

            def run(key=q, a=alpha):
                return cp.flash_kda_cp(q, key, value, q, beta, A_log=a, cp_context=ctx).out

            for bad in (lambda: run(q[:, :, :-1]), lambda: run(q.float()),
                        lambda: run(q.transpose(2, 3).contiguous().transpose(2, 3)),
                        lambda: run(q, alpha.bfloat16()), lambda: run(q, alpha[:-1])):
                try:
                    bad()
                except ValueError:
                    pass
                else:
                    raise AssertionError("invalid input accepted")
                assert session.epoch == 0
            with torch.npu.stream(saved):
                try:
                    run()
                except RuntimeError as e:
                    assert "bound stream" in str(e)
                else:
                    raise AssertionError("accepted wrong stream")
            assert session.epoch == 0
            # The same q is passed in three slots. Both exceptional and
            # successful exits must drop every input handle exactly once.
            if session._retire is not None:
                assert session._checked_op is not None
                # Exercise each public check with independent invalid inputs.
                # Include mixed-device, metadata-only and negative view cases.
                cpu = torch.ones(shape, dtype=q.dtype, device="cpu")
                empty = torch.empty(shape, dtype=q.dtype, device="meta")
                neg = torch._neg_view(alpha)
                assert neg.is_neg()
                for kind, invoke in (("CPU key",lambda:run(cpu)),("meta key",lambda:run(empty)),
                                     ("negative view",lambda:run(q,neg))):
                    refs0 = [x._use_count() for x in (q, alpha, cpu, empty, neg)]
                    for _ in range(8):
                        try:
                            invoke()
                        except ValueError as exc:
                            assert "planned CP requires ordinary" in str(exc), str(exc)
                        else:
                            raise AssertionError("accepted "+kind)
                    assert session.epoch == 0
                    assert refs0 == [x._use_count() for x in (q, alpha, cpu, empty, neg)]
                    print(kind+" rejected",rank,flush=True)
                original = session._format
                calls = []
                def observed(t):
                    calls.append(t.device)
                    return original(t)
                session._format = observed
                saved_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
                try:
                    torch.npu.config.allow_internal_format = True
                    nz = torch_npu.npu_format_cast(q, 29)
                    assert int(original(nz)) == 29, original(nz)
                    nq = (q._use_count(),nz._use_count(),value._use_count())
                    for _ in range(32):
                        try:
                            run(nz)
                        except ValueError as exc:
                            assert "planned CP requires ordinary" in str(exc), str(exc)
                        else:
                            raise AssertionError("blocked format accepted")
                    assert nq == (q._use_count(),nz._use_count(),value._use_count())
                    print("32 format exceptions released",rank,flush=True)
                finally:
                    torch.npu.config.allow_internal_format = saved_format
                assert not calls and session.epoch == 0
                print("native format rejection verified",rank,flush=True)
            refs = (q, value, beta, alpha, ctx.offsets, session.comm)
            def counts():
                return tuple(x._use_count() for x in refs)
            active.synchronize()
            before = counts()
            for _ in range(64):
                try:
                    run(q, alpha[:-1])
                except ValueError:
                    pass
                else:
                    raise AssertionError("invalid A_log accepted")
            assert session.epoch == 0
            assert counts() == before, (counts(), before)
            print("64 invalid calls released", rank, flush=True)
            # The following pair has no intervening synchronization. Each forward depends on the
            # immediately preceding producer and must preserve the first output.
            value.fill_(1.0)
            first = run()
            value.zero_()
            second = run()
            assert first.data_ptr() != second.data_ptr()
            assert session.epoch == 2
            assert first.isfinite().all().item() and first.count_nonzero().item()
            assert second.count_nonzero().item() == 0
            # Rebinding all data addresses, then changing attributes and boundaries
            # must not use a stale descriptor, even when shapes stay identical.
            replaced = [x.clone() for x in (q,q,value,q,beta,alpha)]
            replaced[2].fill_(1)
            third = cp.flash_kda_cp(*replaced[:5], A_log=replaced[5], cp_context=ctx).out
            assert torch.equal(third, first)
            dense = cp.build_flash_kda_cp_context([0,4096], session=session)
            fourth = cp.flash_kda_cp(*replaced[:5], A_log=replaced[5], scale=0.25,
                                     lower_bound=-4.0, cp_context=dense).out
            assert fourth.isfinite().all().item() and fourth.count_nonzero().item()
            assert second.count_nonzero().item() == 0 and session.epoch == 4
            fifth = run()
            assert session.epoch == 5 and fifth.count_nonzero().item() == 0
            base = torch.zeros((2,*shape),device=q.device,dtype=q.dtype)
            base[1].copy_(q)
            assert base[1].storage_offset() and base[1].is_contiguous()
            value.fill_(1)
            assert torch.equal(run(base[1]), first)
            assert torch.equal(run(),first)
            assert torch.equal(run(),first)
            assert session.epoch == 8
            assert first.count_nonzero().item() and not second.count_nonzero().item()
            assert (session._retire is not None) == (os.environ["FLA_KDA_CP_PREDICT"]=="1")
            active.synchronize()
            ref0 = counts()
            allocated = torch.npu.memory_allocated()
            for _ in range(32):
                out = run()
                assert out.data_ptr() not in (first.data_ptr(), second.data_ptr())
                assert out._use_count() == 1
                del out
            active.synchronize()
            assert session.epoch == 40
            assert counts() == ref0, (counts(), ref0)
            assert torch.npu.memory_allocated() == allocated, (torch.npu.memory_allocated(),allocated)
            assert torch.equal(first, third) and not second.count_nonzero().item()
            print("32 repeated outputs released", rank, flush=True)
            if session._retire is not None:
                assert not calls
                key = torch.nn.Parameter(q, requires_grad=False)
                assert torch.equal(run(key), first)
                assert session.epoch == 41 and len(calls) == 8
                print("subclass fallback verified",rank,flush=True)
        try:
            run()
        except RuntimeError as e:
            assert "open session" in str(e)
        else:
            raise AssertionError("closed session accepted")
        if os.environ["FLA_KDA_CP_PREDICT"]=="1":
            # Simulate an older launcher's capability surface while keeping
            # the loaded binary and every actual launch from this same build.
            load = cp._stable._launcher_lib
            class BeforeDeviceGuard:
                def __getattr__(self, key):
                    if key=="fla_kcp_checked_device_v1":raise AttributeError(key)
                    return getattr(load(),key)
            cp._stable._launcher_lib=BeforeDeviceGuard
            try:
                legacy=cp.create_flash_kda_cp_session(cp_group=None,num_heads=20)
            finally:
                cp._stable._launcher_lib=load
            with legacy as session:
                assert session._checked_op is None and session._retire is not None
                ctx=cp.build_flash_kda_cp_context([0,256,768,3328,4096],session=session)
                calls.clear()
                session._format=observed
                try:
                    run(cpu)
                except ValueError as exc:
                    assert "planned CP requires ordinary" in str(exc)
                else:
                    raise AssertionError("fallback accepted a CPU tensor")
                assert not calls and session.epoch==0
                assert torch.equal(run(),first)
                assert len(calls)==8 and session.epoch==1
                print("missing capability fallback verified",rank,flush=True)
    print("CP host checks passed", rank, flush=True)


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        check()
    finally:
        dist.destroy_process_group()
