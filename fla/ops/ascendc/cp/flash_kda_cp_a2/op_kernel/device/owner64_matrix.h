// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_prepare_vector.h"
#include "chunk_kda_fwd_prepare_cube.h"
#include "../flash_kda_cp_a2_tiling.h"

namespace Kcp64 {
using namespace AscendC;
using KdaPrepare::Arch22::Gm;
constexpr uint32_t kDim = 128, kRows = 64, kFeature = kDim*kRows, kSquare = kDim*kDim;
constexpr uint32_t kWOffset = 192 * 1024;
static_assert(KdaPrepare::Arch22::L1Bytes <= kWOffset);

// Head-contiguous bands. The two virtual prepare lanes are consecutive
// chunks of the same real head, not two different physical owners.
struct Band {
    bfloat16_t u[kOwnerBand][kFeature], kg[kOwnerBand][kFeature];
    bfloat16_t q[kOwnerBand][kFeature], aq[kOwnerBand][kRows*kRows];
    float decay[kOwnerBand][kDim];
};
// A band has one prepare work item (one 64-token chunk per AIV).
// IdentityOnce and the data path use only slot 0 in this specialization.
struct Scratch {
    uint8_t prepare[KdaPrepare::Arch22::SlotBytes];
    float carryE[kSquare];
    bfloat16_t h[kSquare], x[kFeature];
    float p[kFeature], de[kSquare];
    Band band;
};
static_assert(kOwnerBand == 2);
static_assert(sizeof(Scratch) <= kOwnerGroupsBytes);

template<class T> __aicore__ inline GM_ADDR Addr(__gm__ T* p) { return reinterpret_cast<GM_ADDR>(p); }
__aicore__ inline LocalTensor<bfloat16_t> WTile(unsigned slot) {
    return LocalTensor<bfloat16_t>(TPosition::A1,kWOffset+slot*kFeature*2,kFeature);
}
// One TPipe per worker owns all buffers. The prepare and state phases
// have disjoint lifetimes. The W tiles live above both input regions.
__aicore__ inline void BindBand(KdaPrepare::PrepareKernelArgs& a,
    const KcpShmem::GatherForward& p, __gm__ Scratch& tmp) {
    auto& b=tmp.band;
    a.workspace=Addr(tmp.prepare);
    a.w=nullptr;
    a.u=Addr(b.u[0]); a.kg=Addr(b.kg[0]); a.aqk=Addr(b.aq[0]);
    a.qgScaled=Addr(b.q[0]); a.gk=Addr(b.decay[0]);
    auto& t=a.tiling;
    t.batch=t.seqNum=t.totalChunks=t.usedCoreNum=1;
    t.seqLen=kRows;
    t.qkHeadNum=t.valueHeadNum=t.headsPerPartition=2;
    t.gateMode=2; t.normMode=t.betaMode=1; t.useExp2=true;
    t.lowerBound=p.lowerBound; t.scale=p.queryScale;
    t.ownerWOffset=kWOffset;
}
__aicore__ inline void SelectBand(KdaPrepare::PrepareKernelArgs& a,
    const KcpShmem::GatherForward& p,unsigned head,unsigned token) {
    const uint64_t tokenIndex=uint64_t{head}*p.tokens+token;
    const uint64_t feature=tokenIndex*kDim*2;
    a.q=p.q+feature; a.k=p.k+feature; a.v=p.v+feature; a.rawGate=p.gate+feature;
    a.beta=p.beta+tokenIndex*2; a.aLog=p.alpha+head*sizeof(float);
}

// Each matmul uses physically disjoint L1 inputs and L0C accumulators.
// The second output product keeps the history accumulator in L0C.
class Matrices {
    TEventID mte2_mte1_,mte1_mte2_,mte1_m_,m_mte1_,m_fix_,fix_m_;
    template<HardEvent Event> __aicore__ inline void Fence(TEventID id) {
        SetFlag<Event>(id);
        WaitFlag<Event>(id);
    }
public:
    __aicore__ inline void Init(TPipe& pipe) {
        mte2_mte1_=pipe.AllocEventID<HardEvent::MTE2_MTE1>();
        mte1_mte2_=pipe.AllocEventID<HardEvent::MTE1_MTE2>();
        mte1_m_=pipe.AllocEventID<HardEvent::MTE1_M>();
        m_mte1_=pipe.AllocEventID<HardEvent::M_MTE1>();
        m_fix_=pipe.AllocEventID<HardEvent::M_FIX>();
        fix_m_=pipe.AllocEventID<HardEvent::FIX_M>();
    }
    __aicore__ inline void Finish(TPipe& pipe) {
        pipe.ReleaseEventID<HardEvent::MTE2_MTE1>(mte2_mte1_);
        pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(mte1_mte2_);
        pipe.ReleaseEventID<HardEvent::MTE1_M>(mte1_m_);
        pipe.ReleaseEventID<HardEvent::M_MTE1>(m_mte1_);
        pipe.ReleaseEventID<HardEvent::M_FIX>(m_fix_);
        pipe.ReleaseEventID<HardEvent::FIX_M>(fix_m_);
    }
    __aicore__ inline void ReadND(LocalTensor<bfloat16_t> dst, GM_ADDR src,unsigned rows,unsigned cols,unsigned stride) {
        Nd2NzParams cp{}; cp.ndNum=1; cp.nValue=rows; cp.dValue=cols;
        cp.srcDValue=stride; cp.dstNzC0Stride=rows; cp.dstNzNStride=1;
        DataCopy(dst,Gm<bfloat16_t>(src),cp);
    }
    template<class T,int R,int N,bool Retire=true> __aicore__ inline void Store(GM_ADDR addr,unsigned at=0,unsigned stride=N) {
        auto f=FixpipeParamsV220(N,R,R,stride,false);
        f.quantPre=sizeof(T)==4?QuantMode_t::NoQuant:QuantMode_t::F322BF16;
        Fixpipe<T,float,CFG_ROW_MAJOR>(Gm<T>(addr),LocalTensor<float>(TPosition::CO1,0,32768)[at],f);
        if constexpr (Retire) Fence<HardEvent::FIX_M>(fix_m_);
    }
    // Zero incoming history gives X=U. This is only a candidate packet.
    // The owner always computes the actual segment and checks every FP32 bit.
    __aicore__ inline void Estimate(__gm__ Scratch& tmp, unsigned slot) {
        auto& r=tmp.band;
        LocalTensor<bfloat16_t> a(TPosition::A2,0,8192),b(TPosition::B2,0,8192);
        LocalTensor<bfloat16_t> kg(TPosition::A1,224*1024,8192),u(TPosition::A1,240*1024,8192);
        ReadND(kg,Addr(r.kg[slot]),64,128,128);
        ReadND(u,Addr(r.u[slot]),64,128,128);
        Fence<HardEvent::MTE2_MTE1>(mte2_mte1_);
        PackA<128,64,true>(a,kg);
        PackB<64>(b,u);
        Fence<HardEvent::MTE1_MTE2>(mte1_mte2_);
        Fence<HardEvent::MTE1_M>(mte1_m_);
        Dot<128,64>(LocalTensor<float>(TPosition::CO1,0,16384),a,b);
        Fence<HardEvent::M_MTE1>(m_mte1_);
        Fence<HardEvent::M_FIX>(m_fix_);
        Store<float,128,128>(Addr(tmp.carryE));
        CrossCoreSetFlag<2,PIPE_FIX>(14);
    }
    template<unsigned R,unsigned K,bool Trans=false>
    __aicore__ inline void PackA(LocalTensor<bfloat16_t> a,LocalTensor<bfloat16_t> l) {
        LoadData2DParams la{};
        la.ifTranspose=Trans;
        if constexpr (Trans) {
            // Kg is a contiguous NZ sequence. Transpose each fractal in place
            // in the sequence while loading the entire 128 x 64 left operand.
            la.repeatTimes=(R/16)*(K/16); la.srcStride=1;
            LoadData(a,l,la);
        } else {
            la.repeatTimes=K/16; la.srcStride=R/16;
            for(unsigned row=0;row<R;row+=16) LoadData(a[row*K],l[row*16],la);
        }
    }
    template<unsigned K>
    __aicore__ inline void PackB(LocalTensor<bfloat16_t> b,LocalTensor<bfloat16_t> r) {
        LoadData3DParamsV2<bfloat16_t> lb{};lb.l1H=1;lb.l1W=K;lb.channelSize=128;
        lb.kExtension=128;lb.mExtension=K;lb.strideW=lb.strideH=lb.filterW=lb.filterH=1;
        lb.dilationFilterW=lb.dilationFilterH=1;lb.enTranspose=true;
        LoadData(b,r,lb);
    }
    template<unsigned R,unsigned K>
    __aicore__ inline void Dot(LocalTensor<float> c,LocalTensor<bfloat16_t> a,
                               LocalTensor<bfloat16_t> b,bool init=true) {
        MmadParams params{};params.m=R;params.k=K;params.n=128;params.cmatrixInitVal=init;
        Mmad(c,a,b,params);
    }
    // The first block of a sequence starting on this rank has no incoming state. The
    // already rounded U is the complete X. Its GM writer is Wu's Fixpipe,
    // so consume the AIV's release of that publication before reading U.
    __aicore__ inline void First(__gm__ Scratch& tmp,__gm__ Band& r,
                                GM_ADDR out,unsigned outStride,bool needNext) {
        LocalTensor<bfloat16_t> a(TPosition::A2,0,32768),b(TPosition::B2,0,32768);
        LocalTensor<float> c(TPosition::CO1,0,32768);
        LocalTensor<bfloat16_t> l(TPosition::A1,224*1024,45056);
        auto kg=l[24576], aq=l[32768], x=l[36864];
        if (needNext) ReadND(kg,Addr(r.kg[0]),64,128,128);
        ReadND(aq,Addr(r.aq[0]),64,64,64);
        CrossCoreWaitFlag<2,PIPE_MTE2>(2);
        ReadND(x,Addr(r.u[0]),64,128,128);
        Fence<HardEvent::MTE2_MTE1>(mte2_mte1_);
        if (needNext) PackA<128,64,true>(a[16384],kg);
        PackA<64,64>(a[24576],aq);
        PackB<64>(b[16384],x);
        Fence<HardEvent::MTE1_MTE2>(mte1_mte2_);
        Fence<HardEvent::MTE1_M>(mte1_m_);
        if (needNext) {
            Dot<128,64>(c[16384],a[16384],b[16384]);
            Fence<HardEvent::M_FIX>(m_fix_);
            Store<float,128,128,false>(Addr(tmp.de),16384);
        }
        CrossCoreSetFlag<2,PIPE_FIX>(3);
        Dot<64,64>(c[8192],a[24576],b[16384]);
        Fence<HardEvent::M_MTE1>(m_mte1_);
        Fence<HardEvent::M_FIX>(m_fix_);
        Store<bfloat16_t,64,128>(out,8192,outStride);
    }
    template<class Preparation>
    __aicore__ inline void Step(Preparation& prep,__gm__ Scratch& tmp,__gm__ Band& r,unsigned slot,
        GM_ADDR out,unsigned outStride,bool needNext,bool stagedH,bool early) {
        // The 910B owner uses 56/64 KiB L0A, 48/64 KiB L0B and 128 KiB L0C.
        // W,Q,Kg,Aqk and H,X have distinct input banks. P and the history
        // projection share no C bytes with the FP32 state increment.
        LocalTensor<bfloat16_t> a(TPosition::A2,0,32768),b(TPosition::B2,0,32768);
        LocalTensor<float> c(TPosition::CO1,0,32768);
        LocalTensor<bfloat16_t> l(TPosition::A1,224*1024,45056);
        auto q=l, h=l[8192], kg=l[24576], aq=l[32768], x=l[36864];
        if (!stagedH) ReadND(q,Addr(r.q[slot]),64,128,128);
        PackA<64,128>(a,WTile(slot));
        if (!stagedH) {
            CrossCoreWaitFlag<2,PIPE_MTE2>(0);
            ReadND(h,Addr(tmp.h),128,128,128);
        }
        Fence<HardEvent::MTE2_MTE1>(mte2_mte1_);
        if (!stagedH) {
            if (needNext) ReadND(kg,Addr(r.kg[slot]),64,128,128);
            ReadND(aq,Addr(r.aq[slot]),64,64,64);
        }
        PackB<128>(b,h);
        Fence<HardEvent::MTE1_M>(mte1_m_);
        Dot<64,128>(c,a,b);
        PackA<64,128>(a[8192],q);
        Fence<HardEvent::M_FIX>(m_fix_);
        Store<float,64,128,false>(Addr(tmp.p));
        CrossCoreSetFlag<2,PIPE_FIX>(1);
        Fence<HardEvent::MTE1_M>(mte1_m_);
        Dot<64,128>(c[8192],a[8192],b);
        Fence<HardEvent::MTE2_MTE1>(mte2_mte1_);
        if (needNext) PackA<128,64,true>(a[16384],kg);
        PackA<64,64>(a[24576],aq);
        if (early) {
            prep.EarlyScores();
            // QH has finished reading the W/Q and H input banks before
            // their reuse. Retire the P store before writing its C bank.
            Fence<HardEvent::M_MTE1>(m_mte1_);
            Fence<HardEvent::FIX_M>(fix_m_);
            prep.EarlyProducts();
        }
        CrossCoreWaitFlag<2,PIPE_MTE2>(2);
        ReadND(x,Addr(tmp.x),64,128,128);
        Fence<HardEvent::MTE2_MTE1>(mte2_mte1_);
        if (early) prep.EarlyUpper();
        PackB<64>(b[16384],x);
        Fence<HardEvent::MTE1_MTE2>(mte1_mte2_);
        Fence<HardEvent::MTE1_M>(mte1_m_);
        if (needNext) {
            Dot<128,64>(c[16384],a[16384],b[16384]);
            Fence<HardEvent::M_FIX>(m_fix_);
            Store<float,128,128,false>(Addr(tmp.de),16384);
        }
        // X is already resident. Vector may update H while Cube completes O.
        CrossCoreSetFlag<2,PIPE_FIX>(3);
        Dot<64,64>(c[8192],a[24576],b[16384],false);
        Fence<HardEvent::M_MTE1>(m_mte1_);
        Fence<HardEvent::M_FIX>(m_fix_);
        Store<bfloat16_t,64,128>(out,8192,outStride);
        // The next iteration can load its private Q/W immediately. Its
        // first shared read (H) and all subsequent GM updates are gated
        // by publication 0. A new prepare also acquires publication 0.
    }
};
} // namespace Kcp64
