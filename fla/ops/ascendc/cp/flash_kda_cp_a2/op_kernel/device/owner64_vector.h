// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "owner64_matrix.h"

namespace Kcp64 {
// Preserve prefetched Q[0,16), K[16,32), G[64,96) and beta in Small
// across state updates (KiB). U/X use [32,48), shadow [48,64), and
// H, delta, residual [96,176). Decay uses retired Small scratch [178,181).
// No communication is allowed while a prefetched tile is live.
class VectorState {
    static constexpr unsigned halfState=kSquare/2, rows=kFeature/2;
    static_assert(176*1024 == KdaPrepare::Arch22::UbSmall);
    static_assert(178*1024 + 576*sizeof(float) <
        KdaPrepare::Arch22::UbSmall+KdaPrepare::Arch22::ALogCacheSmall*sizeof(float));
    TEventID load_,store_,storeV_,storeMte2_,readFree_;
    template<HardEvent Event> __aicore__ inline void Fence(TEventID id) {
        SetFlag<Event>(id);
        WaitFlag<Event>(id);
    }
    __aicore__ inline LocalTensor<float> H() {
        return LocalTensor<float>(TPosition::VECCALC,98304,halfState);
    }
public:
    __aicore__ inline void Init(TPipe& p) {
        load_=p.AllocEventID<HardEvent::MTE2_V>();
        store_=p.AllocEventID<HardEvent::V_MTE3>();
        storeV_=p.AllocEventID<HardEvent::MTE3_V>();
        storeMte2_=p.AllocEventID<HardEvent::MTE3_MTE2>();
        readFree_=p.AllocEventID<HardEvent::V_MTE2>();
    }
    __aicore__ inline void Finish(TPipe& p) {
        p.ReleaseEventID<HardEvent::MTE2_V>(load_);
        p.ReleaseEventID<HardEvent::V_MTE3>(store_);
        p.ReleaseEventID<HardEvent::MTE3_V>(storeV_);
        p.ReleaseEventID<HardEvent::MTE3_MTE2>(storeMte2_);
        p.ReleaseEventID<HardEvent::V_MTE2>(readFree_);
    }
    __aicore__ inline void Begin(__gm__ Scratch& tmp,unsigned lane,bool resume) {
        // The first cold score uses H as scratch. Retire V even on a
        // zero start before an input DMA can reuse LowWork as U.
        Fence<HardEvent::V_MTE2>(readFree_);
        if (resume) {
            DataCopy(H(),Gm<float>(Addr(tmp.carryE))[lane*halfState],halfState);
            Fence<HardEvent::MTE2_V>(load_);
        } else {
            Duplicate(H(),0.0F,halfState);
            PipeBarrier<PIPE_V>();
        }
    }
    // Begin already zeroed H. Keep the FP32 addition here so even the
    // first carry has exactly the same arithmetic boundary as Step.
    template<class Preparation>
    __aicore__ inline void First(Preparation& prep,__gm__ Scratch& tmp,
                                 unsigned lane,bool needNext) {
        CrossCoreSetFlag<2,PIPE_MTE3>(2);
        prep.NextPositive(0);
        prep.NextNegative(0);
        Fence<HardEvent::V_MTE2>(readFree_);
        CrossCoreWaitFlag<2,PIPE_MTE2>(3);
        if (needNext) {
            LocalTensor<float> delta(TPosition::VECCALC,131072,halfState);
            DataCopy(delta,Gm<float>(Addr(tmp.de))[lane*halfState],halfState);
            Fence<HardEvent::MTE2_V>(load_);
            Add(H(),H(),delta,halfState);
            PipeBarrier<PIPE_V>();
        }
        prep.FinishPanel();
    }
    template<class Preparation>
    __aicore__ inline void Step(Preparation& prep,__gm__ Scratch& tmp,__gm__ Band& r,unsigned slot,
                               unsigned lane,bool needNext,bool stagedH) {
        auto e=H();
        LocalTensor<float> delta(TPosition::VECCALC,131072,halfState);
        LocalTensor<float> v(TPosition::VECCALC,163840,rows);
        LocalTensor<bfloat16_t> shadow(TPosition::VECCALC,49152,halfState);
        LocalTensor<float> decay(TPosition::VECCALC,182272,576);
        LocalTensor<bfloat16_t> u(TPosition::VECCALC,32768,rows);
        LocalTensor<bfloat16_t> x(TPosition::VECCALC,40960,rows);
        // With a staged BF16 shadow the Cube does not consume any of
        // Work[8192..16384). Issue the next score operands while it
        // finishes the current inverse and W/U. The P load below acquires
        // their vector readers, and retains the widened K for K-minus.
        // U aliases the low portion of the last denominator or the
        // FP32 solve. Retire that reader before the disjoint lookahead.
        if (stagedH) Fence<HardEvent::V_MTE2>(readFree_);
        const bool ahead=stagedH && prep.NextPositive(slot,true);
        if (stagedH) {
            CrossCoreWaitFlag<2,PIPE_MTE2>(6);
            if (ahead) prep.PublishPositive(slot);
        }
        // U, decay and Z use different banks. Issue U and decay while the
        // vector pipe is producing the history shadow on the other path.
        DataCopy(u,Gm<bfloat16_t>(Addr(r.u[slot]))[lane*rows],rows);
        if (needNext) DataCopy(decay,Gm<float>(Addr(r.decay[slot]))[lane*64],64);
        if (!stagedH) {
            Cast(shadow,e,RoundMode::CAST_RINT,halfState);
            Fence<HardEvent::V_MTE3>(store_);
            DataCopy(Gm<bfloat16_t>(Addr(tmp.h))[lane*halfState],shadow,halfState);
            CrossCoreSetFlag<2,PIPE_MTE3>(0);
        }
        Fence<HardEvent::MTE2_V>(load_);
        Cast(v,u,RoundMode::CAST_NONE,rows);
        if (needNext) Brcb(decay[64],decay,8,{1,8});
        PipeBarrier<PIPE_V>();
        // The state shadow is already available for a staged projection.
        // Prioritize the X store in that case, then run decay under delta.
        if (!stagedH && needNext) {
            const BinaryRepeatParams repeat{1,1,0,16,16,1};
            for(unsigned c=0;c<128;c+=64) Mul(e[c],e[c],decay[64],64,64,repeat);
            PipeBarrier<PIPE_V>();
        }
        // Release FP32 panel scratch before the DMA of W @ H.
        if (ahead || (!stagedH && prep.NextPositive(slot))) Fence<HardEvent::V_MTE2>(readFree_);
        CrossCoreWaitFlag<2,PIPE_MTE2>(1);
        DataCopy(delta,Gm<float>(Addr(tmp.p))[lane*rows],rows);
        Fence<HardEvent::MTE2_V>(load_);
        Sub(v,v,delta,rows);
        PipeBarrier<PIPE_V>();
        Cast(x,v,RoundMode::CAST_RINT,rows);
        Fence<HardEvent::V_MTE3>(store_);
        DataCopy(Gm<bfloat16_t>(Addr(tmp.x))[lane*rows],x,rows);
        CrossCoreSetFlag<2,PIPE_MTE3>(2);
        if (stagedH && needNext) {
            const BinaryRepeatParams repeat{1,1,0,16,16,1};
            for(unsigned c=0;c<128;c+=64) Mul(e[c],e[c],decay[64],64,64,repeat);
            PipeBarrier<PIPE_V>();
        }
        prep.NextNegative(slot);
        // Protect the delta UB bank (also used for P) before its next DMA.
        Fence<HardEvent::V_MTE2>(readFree_);
        CrossCoreWaitFlag<2,PIPE_MTE2>(3);
        if (needNext) {
            DataCopy(delta,Gm<float>(Addr(tmp.de))[lane*halfState],halfState);
            Fence<HardEvent::MTE2_V>(load_);
            Add(e,e,delta,halfState);
            PipeBarrier<PIPE_V>();
        }
        prep.FinishPanel();
        // Flag 3 follows the Cube's X load. Both shadow and X stores have
        // retired at this point. H and delta are private until the next
        // step publishes its shadow or the band ends.
    }
    __aicore__ inline void End(__gm__ Scratch &tmp,unsigned lane,bool hasNext) {
        if (!hasNext) {
            // Store the exact carry only when a segment needs a relay.
            Fence<HardEvent::V_MTE3>(store_);
            DataCopy(Gm<float>(Addr(tmp.carryE))[lane*halfState],H(),halfState);
        } else {
            // Only this BF16 Cube input crosses GM between local bands.
            LocalTensor<bfloat16_t> shadow(TPosition::VECCALC,49152,halfState);
            Cast(shadow,H(),RoundMode::CAST_RINT,halfState);
            Fence<HardEvent::V_MTE3>(store_);
            DataCopy(Gm<bfloat16_t>(Addr(tmp.h))[lane*halfState],shadow,halfState);
        }
        Fence<HardEvent::MTE3_V>(storeV_);
        Fence<HardEvent::MTE3_MTE2>(storeMte2_);
    }
};
} // namespace Kcp64
