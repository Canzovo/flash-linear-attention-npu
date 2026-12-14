// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "relay_proxy.h"
#include "../device/owner64_vector.h"

namespace KcpShmem {
// Relay v2 uses two independent 64-row DMAs. Only the two matching READYs
// together allow the Cube projection to consume the state. No summary gather.
template<bool Cube, bool Proxy>
class HeadOwner64 {
    const GatherForward& p_;
    const uint32_t worker_, lane_;
    __gm__ Kcp64::Scratch& tmp_;
    bool healthy_ = true;
    using Prep=typename std::conditional<Cube,KdaPrepare::Arch22::Cube<1,2,true>,
        KdaPrepare::Arch22::Vector<1,2,bfloat16_t,bfloat16_t,true>>::type;
    using State=typename std::conditional<Cube,Kcp64::Matrices,Kcp64::VectorState>::type;
    KdaPrepare::PrepareKernelArgs args_{};
    Prep prepare_;
    State stage_;
    TPipe* pipe_;
    // Per AIV, at most one outstanding H packet. A READY or ACK for another
    // head in the same epoch must never release this slot.
    uint32_t pendingHead_ = 0;
    bool pending_ = false;
    // A tail wave has 4x5 or 6x3 (head columns x contiguous ranges)
    // per column. Rotate their order by rank so the last local producer
    // and the next rank's first consumer always have the same worker id.
    static constexpr uint32_t columnsDefault=4, partsDefault=5;
    static constexpr uint32_t grid=columnsDefault*partsDefault;
    bool wide_=false;
    bool localIn_=false,localOut_=false;
    // Phase is encoded in the head tag. Epoch remains a separate word.
    static constexpr uint32_t confirmed = 256U;
    static constexpr uint32_t corrected = 512U;
    static constexpr uint32_t halfBytes = kState / 2;
    static constexpr uint32_t ctrl = 2 * kState;

    __aicore__ inline GM_ADDR Slot() const {
        return p_.arena + static_cast<uint64_t>(worker_) * kRelaySlot;
    }
    __aicore__ inline GM_ADDR Signal(uint32_t offset) const {
        return Slot() + ctrl + offset + lane_ * 64;
    }
    __aicore__ inline GM_ADDR Neighbor(bool next) const {
        const auto idx=wide_ ? (worker_+(next ? 6U : 12U))%18U
                             : (worker_+(next ? 4U : 16U))%20U;
        return p_.arena+static_cast<uint64_t>(idx)*kRelaySlot;
    }
    // Incoming packets from an adjacent local partition stay in the
    // producer's TX. A separate READY line prevents the tail overtaking
    // a pending remote packet from the preceding full wave.
    __aicore__ inline GM_ADDR Source() const {
        return localIn_ ? Neighbor(false)+kState : Slot();
    }
    __aicore__ inline GM_ADDR InReady() const {
        return Signal(localIn_ ? 128 : 0);
    }
    uint32_t ticket_=0;
    bool proxyAlive_=true;
    __aicore__ inline void SubmitProxy(uint32_t action) {
        if (!healthy_ && action!=RelayProxy::kStop) action|=RelayProxy::kFailed;
        proxyAlive_=proxyAlive_ && RelayProxy::Submit(p_,worker_,lane_,ticket_,action);
        healthy_=healthy_ && proxyAlive_;
    }
    __aicore__ inline void Ack(uint32_t tag) {
        const auto stamp=healthy_ ? p_.epoch : kError;
        if (localIn_) Mark(Neighbor(false)+ctrl+256+lane_*64,stamp,tag);
        else if constexpr (Proxy) SubmitProxy(tag|RelayProxy::kAck);
        else Publish(Signal(256),Signal(640),stamp,p_.rankToPe[p_.rank-1],tag);
    }
    __aicore__ inline void Ready(uint32_t tag) {
        const auto stamp=healthy_ ? p_.epoch : kError;
        if (localOut_) Mark(Neighbor(true)+ctrl+128+lane_*64,stamp,tag);
        else if constexpr (Proxy) {
            const bool data=healthy_ && (tag<=128 || (tag&corrected));
            SubmitProxy(tag|(data ? RelayProxy::kPayload : 0U));
        } else Publish(Signal(0),Signal(512),stamp,p_.rankToPe[p_.rank+1],tag);
    }
    __aicore__ inline void StagePacket() {
        CopyRows(Slot()+kState,Kcp64::Addr(tmp_.carryE));
        if (!localOut_ && !Proxy)
            PutBytes(Slot()+lane_*halfBytes,Slot()+kState+lane_*halfBytes,halfBytes,
                     p_.rankToPe[p_.rank+1]);
    }
    // Transport runs only after the low preparation buffers have retired.
    __aicore__ inline bool Await(GM_ADDR addr, uint32_t head, bool* changed=nullptr) {
        LocalTensor<uint32_t> line(TPosition::VECCALC, 0, kLine / 4);
        const auto start = GetSystemCycle();
        do {
            DataCopy(line, Kcp64::Gm<uint32_t>(addr), kLine / 4);
            PipeBarrier<PIPE_ALL>();
            const uint32_t epoch = line.GetValue(0);
            if (epoch == kError) return false;
            const uint32_t tag = line.GetValue(1);
            if (epoch == p_.epoch && (tag & ~corrected) == head + 1) {
                if (changed) *changed = (tag & corrected) != 0;
                return true;
            }
        } while (GetSystemCycle() - start < kWaitCycles);
        return false;
    }
    __aicore__ inline void CopyRows(GM_ADDR dst, GM_ADDR src) {
        LocalTensor<float> buffer(TPosition::VECCALC, 0, halfBytes / 4);
        const uint32_t offset = lane_ * halfBytes;
        DataCopy(buffer,Kcp64::Gm<float>(src + offset),halfBytes / 4);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Kcp64::Gm<float>(dst + offset),buffer,halfBytes / 4);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Receive(uint32_t head) {
        healthy_ = healthy_ && Await(InReady(),head);
        if (healthy_) CopyRows(Kcp64::Addr(tmp_.carryE),Source());
        Ack(head+1);
    }
    __aicore__ inline void RetireSend() {
        if (pending_) {
            const bool consumed = Await(Signal(256), pendingHead_);
            healthy_ = healthy_ && consumed;
            pending_ = false;
        }
    }
    __aicore__ inline void Send(uint32_t head) {
        // Tx storage and the remote Rx slot belong to the previous packet
        // until both the local quiet and the matching receiver ACK complete.
        RetireSend();
        if (healthy_) StagePacket();
        Ready(head+1);
        pendingHead_ = head;
        pending_ = healthy_;
    }
    // Compare the two raw FP32 halfwords. OR-fold their integer differences,
    // including sign bits and subnormals. No tolerance, hash or sampled rows.
    template<HardEvent E> __aicore__ inline void Sync(TPipe& pipe) {
        auto id=pipe.AllocEventID<E>();
        SetFlag<E>(id);
        WaitFlag<E>(id);
        pipe.ReleaseEventID<E>(id);
    }
    __aicore__ inline bool Changed() {
        constexpr unsigned n=halfBytes/2;
        auto& pipe=*pipe_;
        LocalTensor<uint16_t> a(TPosition::VECCALC,0,n);
        LocalTensor<uint16_t> b(TPosition::VECCALC,halfBytes,n);
        LocalTensor<uint16_t> c(TPosition::VECCALC,2*halfBytes,n);
        DataCopy(a,Kcp64::Gm<uint16_t>(Slot()+kState)[lane_*n],n);
        DataCopy(b,Kcp64::Gm<uint16_t>(Kcp64::Addr(tmp_.carryE))[lane_*n],n);
        Sync<HardEvent::MTE2_V>(pipe);
        // Each signed difference is in [-65535,65535]. Both saturation
        // and truncation to int16 produce zero only for equal words.
        Sub(c.ReinterpretCast<int16_t>(),a.ReinterpretCast<int16_t>(),
            b.ReinterpretCast<int16_t>(),n);
        PipeBarrier<PIPE_V>();
        Or(b,c,c[n/2],n/2);
        PipeBarrier<PIPE_V>();
        Or(a,b,b[n/4],n/4);
        PipeBarrier<PIPE_V>();
        // Keep the vector destination disjoint from the two source slices.
        for (unsigned count=n/8; count>=32; count/=4) {
            Or(b,a,a[count],count);
            PipeBarrier<PIPE_V>();
            if (count==32) break;
            Or(a,b,b[count/2],count/2);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::V_S>(pipe);
        auto words=b.ReinterpretCast<uint32_t>();
        uint32_t mask=0;
        for(unsigned i=0; i<16; ++i) mask |= words.GetValue(i);
        return mask != 0;
    }
    __aicore__ inline void Confirm(uint32_t head) {
        RetireSend();
        const bool changed = healthy_ && Changed();
        if (changed) StagePacket();
        const uint32_t id=head+confirmed;
        Ready((id+1) | (changed ? corrected : 0));
        pendingHead_=id;
        pending_=healthy_;
    }
    __aicore__ inline bool ReadDecision(uint32_t lane) {
        auto f=Kcp64::Gm<uint32_t>(Slot()+ctrl+384+lane*64);
        DataCacheCleanAndInvalid<uint32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(f);
        return f.GetValue(0)!=0;
    }
    __aicore__ inline bool CheckInput(uint32_t head) {
        const uint32_t id=head+confirmed;
        if constexpr (!Cube) {
            bool changed=false;
            healthy_ = healthy_ && Await(InReady(),id,&changed);
            Mark(Signal(384),changed ? 1U : 0U);
            CrossCoreSetFlag<2,PIPE_MTE3>(12);
            CrossCoreWaitFlag<2,PIPE_MTE2>(13);
        } else {
            CrossCoreWaitFlag<2,PIPE_MTE2>(12);
            CrossCoreSetFlag<2,PIPE_FIX>(13);
        }
        const bool redo=ReadDecision(0) || ReadDecision(1);
        if constexpr (!Cube) {
            // Unchanged lanes keep their original RX half, changed lanes have
            // been replaced. Release neither RX half before copying the state.
            if (redo && healthy_) CopyRows(Kcp64::Addr(tmp_.carryE),Source());
            Ack(id+1);
        }
        return redo;
    }
    // Place each internal boundary at the closest whole band. Rounding
    // every cut down puts the last surplus band on the sender for every
    // head and every rank. The two ranks agree on the endpoint owners;
    // the largest local width stays ceil(bands/parts).
    __aicore__ inline uint32_t Cut(uint32_t bands,uint32_t index,uint32_t parts) const {
        return (bands*index+parts/2)/parts;
    }
    // Tail: keep the first and last workers fixed. Snap at most one
    // internal cut to a natural packed boundary. Both neighbours run
    // the same deterministic search once, before entering the head loop.
    // For floor/ceil original widths with an unchanged ceil bound, only
    // a one-band shift is possible. Never displace a natural cut.
    __aicore__ inline void TailRange(__gm__ const int32_t* offsets,uint32_t bands,
                                    uint32_t part,uint32_t parts,uint32_t& first,uint32_t& last) const {
        constexpr uint32_t band=Kcp64::kRows*kOwnerBand;
        if (p_.segments<=1 || bands%parts==0) return;
        const uint32_t high=(bands+parts-1)/parts;
        const uint32_t low=bands/parts>1 ? bands/parts-1 : 1;
        for (uint32_t j=1;j<parts;++j) {
            const uint32_t left=Cut(bands,j-1,parts);
            const uint32_t cut=Cut(bands,j,parts);
            const uint32_t right=Cut(bands,j+1,parts);
            const bool earlier=cut-left>low && right-cut<high;
            const bool later=right-cut>low && cut-left<high;
            if (!earlier && !later) continue;
            uint32_t a=1,b=p_.segments;
            const uint32_t center=cut*band;
            while (a<b) {
                const uint32_t mid=a+(b-a)/2;
                if (static_cast<uint32_t>(offsets[mid])<center-band) a=mid+1;
                else b=mid;
            }
            bool before=false,natural=false,after=false;
            for (;a<p_.segments;++a) {
                const uint32_t at=offsets[a];
                if (at>center+band) break;
                if (at==center-band) before=true;
                if (at==center) natural=true;
                if (at==center+band) after=true;
            }
            if (natural || (!(earlier && before) && !(later && after))) continue;
            const uint32_t chosen=earlier && before ? center-band : center+band;
            if (part==j) first=chosen;
            if (part+1==j) last=chosen;
            break;
        }
    }
    __aicore__ inline void Segment(uint32_t head,uint32_t begin,uint32_t end,
                                  bool incoming,bool outgoing) {
        using namespace Kcp64;
        constexpr uint32_t step=kOwnerBand*kRows;
        bool estimate=outgoing;
        bool replay=false, prefetched=false;
        // Only the final chunk contributes to the candidate. For a
        // short segment prepare the whole pair once and keep its W/U.
        uint32_t token=estimate && end-begin>step ? end-kRows : begin;
        while (true) {
            const uint32_t left=(end-token)/kRows;
            const uint32_t count=left < kOwnerBand ? left : kOwnerBand;
            SelectBand(args_,p_,head,token);
            const bool stagedH=!estimate && token!=begin;
            const bool nextBand=!estimate && left>count;
            const bool earlyReceive=nextBand && token==begin && incoming && !replay;
            // A one-chunk estimate only consumes U and Kg. A short estimate
            // may feed the real state update, which still needs W on receipt.
            const bool skipProjection=token==begin ? !incoming : estimate;
            if constexpr (Cube) {
                prepare_.OwnerProcess(count,stagedH?Addr(tmp_.h):nullptr,skipProjection);
            } else {
                prepare_.OwnerIssue(count,prefetched,skipProjection);
                // Both lower-panel paths have drained Q before issuing
                // flag 4. Consume the incoming candidate before OwnerNext
                // reuses the low UB for Q. The FP32 half is parked in
                // carryE while Cube completes the inverse and W/U.
                if (earlyReceive) {
                    Sync<HardEvent::V_MTE2>(*pipe_);
                    Receive(head);
                }
                prefetched=nextBand;
                uint32_t next=0;
                if (prefetched) {
                    next=(left-count)<kOwnerBand ? left-count : kOwnerBand;
                    SelectBand(args_,p_,head,token+step);
                }
                prepare_.OwnerNext(next);
                if (!stagedH) CrossCoreWaitFlag<2,PIPE_MTE3>(6);
            }
            if (estimate) {
                if constexpr (Cube) {
                    // Prepare's U is a FIX-to-GM result. The AIV has
                    // consumed its completion (flag 6), now release MTE2.
                    CrossCoreWaitFlag<2,PIPE_MTE2>(15);
                    stage_.Estimate(tmp_,count-1);
                } else {
                    CrossCoreSetFlag<2,PIPE_MTE3>(15);
                    CrossCoreWaitFlag<2,PIPE_MTE2>(14);
                    Send(head);
                }
                estimate=false;
                if (token!=begin) {
                    token=begin;
                    continue;
                }
                // The estimate retires all L0 users and only touches L1
                // above the resident W tiles. Receive or zero-init replaces
                // its temporary carry before the first real state step.
            }
            if constexpr (!Cube) {
                // Short estimates must still publish before receiving.
                if (token==begin && incoming && !replay && !earlyReceive) Receive(head);
                if (!stagedH) stage_.Begin(tmp_,lane_,incoming && healthy_);
            }
            for (uint32_t j=0; j<count; ++j) {
                const uint32_t at=token+j*kRows;
                const bool advance=at+kRows<end || outgoing;
                if constexpr (Cube) {
                    const uint64_t index=(static_cast<uint64_t>(at)*p_.heads+head)*kDim;
                    const bool early=nextBand && left-count>=kOwnerBand && j==1;
                    if (!incoming && at==begin) {
                        stage_.First(tmp_,tmp_.band,p_.output+index*2,p_.heads*kDim,advance);
                    } else {
                        stage_.Step(prepare_,tmp_,tmp_.band,j,p_.output+index*2,p_.heads*kDim,advance,stagedH && j==0,early);
                    }
                } else {
                    if (!incoming && at==begin) {
                        stage_.First(prepare_,tmp_,lane_,advance);
                    } else {
                        stage_.Step(prepare_,tmp_,tmp_.band,j,lane_,advance,stagedH && j==0);
                    }
                }
            }
            if constexpr (!Cube) {
                if (left>count || outgoing) stage_.End(tmp_,lane_,left>count);
            }
            token+=step;
            if (token<end) continue;
            if (incoming && !replay && CheckInput(head)) {
                token=begin;
                replay=true;
                continue;
            }
            if constexpr (!Cube) {
                if (outgoing) Confirm(head);
            }
            break;
        }
    }

public:
    __aicore__ HeadOwner64(const GatherForward& p,GM_ADDR ws,uint32_t worker,uint32_t lane)
        : p_(p),worker_(worker),lane_(lane),
          tmp_(*reinterpret_cast<__gm__ Kcp64::Scratch*>(ws + uint64_t{worker}*kOwnerGroupsBytes)),prepare_(args_) {}
    __aicore__ inline void Run() {
        TPipe pipe;
        pipe_=&pipe;
        if constexpr (Proxy && !Cube) SyncAll<true>();
        Kcp64::BindBand(args_,p_,tmp_);
        prepare_.Init(args_,&pipe);
        stage_.Init(pipe);
        auto offsets = reinterpret_cast<__gm__ const int32_t*>(p_.offsets);
        // Schedule every full wave as before. Share partially occupied
        // waves only when their worst partition, including an extra prediction
        // per split, requires fewer bands than the original whole-head wave.
        constexpr uint32_t step=kOwnerBand*Kcp64::kRows;
        const uint32_t tail=p_.heads%p_.workers;
        const uint32_t bands=p_.tokens/step;
        // Compare the maximum band count plus a prediction per wave.
        // Use only group-invariant sizes. A tie keeps all workers active.
        const uint32_t work5=(tail/4)*((bands+4)/5+1);
        const uint32_t work3=(tail/6)*((bands+2)/3+1);
        const bool eligible=p_.workers==grid && tail && p_.tokens%step==0;
        const bool use5=eligible && tail%4==0 && bands>=5 && work5<bands;
        wide_=eligible && tail%6==0 && bands>=3 && work3<bands && (!use5 || work3<work5);
        const bool split=use5 || wide_;
        const uint32_t columns=wide_ ? 6U : columnsDefault;
        const uint32_t parts=wide_ ? 3U : partsDefault;
        const bool participating=worker_<columns*parts;
        const uint32_t full=split ? p_.heads-tail : p_.heads;
        const uint32_t part=(worker_/columns+p_.rank)%parts;
        uint32_t beginTail=Cut(bands,part,parts)*step;
        uint32_t endTail=Cut(bands,part+1,parts)*step;
        if (split && participating) TailRange(offsets,bands,part,parts,beginTail,endTail);
        uint32_t h=worker_;
        while (h<p_.heads) {
            const bool partial=split && h>=full;
            const auto begin=partial ? beginTail : 0U;
            const auto end=partial ? endTail : p_.tokens;
            localIn_=partial && part!=0;
            localOut_=partial && part+1<parts;
            if constexpr (!Cube) prepare_.BeginHead(p_.alpha+h*sizeof(float));
            for (uint32_t remaining=p_.segments; remaining!=0; --remaining) {
                const uint32_t seg=remaining-1;
                const uint32_t a=offsets[seg], b=offsets[seg+1];
                if (a>=end || b<=begin) continue;
                const bool incoming=a<begin || (a==0 && p_.firstSource<p_.rank);
                const bool outgoing=b>end || (b==p_.tokens && p_.postNumRanks!=0);
                Segment(h,a<begin?begin:a,b>end?end:b,incoming,outgoing);
            }
            if (partial) h+=columns;
            else {
                h+=p_.workers;
                // Inactive workers must still retire the previous full wave.
                if (split && h>=full) h=participating ? full+worker_%columns : p_.heads;
            }
        }
        stage_.Finish(pipe);
        if constexpr (Cube) prepare_.Finish();
        if constexpr (!Cube) {
            // No credits can leak into the next epoch or session teardown.
            RetireSend();
            if constexpr (Proxy) SubmitProxy(RelayProxy::kStop);
            Mark(Signal(768),healthy_ ? p_.epoch : kError);
            SyncAll<true>();
            if (!Proxy && worker_==0 && lane_==0) {
                // Each pair of 64-byte done records is contiguous. Read
                // just those records across the worker slots after SyncAll.
                // Scratch at UB offset zero is idle until CompleteRelay.
                constexpr uint32_t pairBytes=128;
                constexpr uint32_t stride=(kRelaySlot-pairBytes)/32;
                static_assert(kRelaySlot%32==0 && stride<=65535);
                static_assert(2*kState+768+pairBytes<=kRelaySlot);
                LocalTensor<uint32_t> marks(TPosition::VECCALC,0,kRelayGroups*pairBytes/4);
                DataCopyParams gather{static_cast<uint16_t>(p_.workers),4,
                                      static_cast<uint16_t>(stride),0};
                DataCopy(marks,Kcp64::Gm<uint32_t>(p_.arena+ctrl+768),gather);
                PipeBarrier<PIPE_ALL>();
                uint32_t diff=0;
                for (uint32_t j=0; j<p_.workers; ++j) {
                    diff|=marks.GetValue(j*32)^p_.epoch;
                    diff|=marks.GetValue(j*32+16)^p_.epoch;
                }
                PipeBarrier<PIPE_ALL>();
                bool success=true;
                if (diff) {
                    // A stale or failed lane keeps the original wait policy.
                    for (uint32_t j=0; j<p_.workers; ++j) {
                        auto done=p_.arena+uint64_t{j}*kRelaySlot+ctrl+768;
                        success=success && Wait(done,p_.epoch) && Wait(done+64,p_.epoch);
                    }
                }
                CompleteRelay(p_.arena+p_.window.completed,success ? p_.epoch : kError);
            }
        }
    }
};
template<bool Proxy>
__aicore__ inline void RunOwner64(const GatherForward& p,GM_ADDR ws) {
    if ASCEND_IS_AIC {
        if (Proxy && GetBlockIdx()==p.controlWorker) return;
        HeadOwner64<true,Proxy>(p,ws,GetBlockIdx(),0).Run();
    }
    if ASCEND_IS_AIV {
        const uint32_t worker=GetBlockIdx()/GetSubBlockNum();
        if constexpr (Proxy) {
            if (worker==p.controlWorker) {
                RelayProxy::Run(p);
                return;
            }
        }
        HeadOwner64<false,Proxy>(p,ws,worker,GetSubBlockIdx()).Run();
    }
}
} // namespace KcpShmem
