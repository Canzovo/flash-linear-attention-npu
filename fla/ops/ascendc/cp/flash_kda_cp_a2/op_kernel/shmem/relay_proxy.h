// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "forward_exchange.h"

namespace KcpShmem {
// SHMEM 1.7 does not support concurrent RDMA writes to the same PE.
// Only this group runs the blocking put operations. Each compute AIV owns
// one request line and observes a different response line. Commands are
// single 32-bit words. Scratch, payload and remote signal stay disjoint.
namespace RelayProxy {
constexpr uint32_t kTagMask=1023, kPayload=1024, kAck=2048, kFailed=4096;
constexpr uint32_t kTicket=65536, kStop=8192;
constexpr uint32_t kMaxLanes=2*(kRelayGroups-1);
constexpr uint32_t kCtrl=2*kState;
constexpr uint32_t kHalfBytes=kState/2;
constexpr uint32_t kLineWords=kRequestLine/sizeof(uint32_t);
static_assert(kMaxLanes<=64 && kLineWords==16);

__aicore__ inline GM_ADDR Request(const GatherForward& p, uint32_t who) {
    return p.arena+p.window.scratch+uint64_t{who}*kRequestLine;
}
__aicore__ inline GM_ADDR Response(const GatherForward& p, uint32_t who) {
    return Request(p,who+2*p.workers);
}

__aicore__ inline bool Submit(const GatherForward& p,uint32_t worker,uint32_t lane,
                               uint32_t& ticket,uint32_t action) {
    const uint32_t who=worker*2+lane;
    const uint32_t word=(++ticket)*kTicket+action;
    Mark(Request(p,who),word);
    return Wait(Response(p,who),word);
}

__aicore__ inline void Reset(const GatherForward& p) {
    // A pair of SyncAll calls brackets each invocation, so stale tickets
    // from an earlier launch cannot be mistaken for fresh submissions.
    const uint32_t words=4*p.workers*kLineWords;
    LocalTensor<uint32_t> empty(TPosition::VECCALC,32768,4*(kRelayGroups-1)*kLineWords);
    GlobalTensor<uint32_t> box;
    box.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(Request(p,0)));
    Duplicate(empty,uint32_t{0},words);
    PipeBarrier<PIPE_ALL>();
    DataCopy(box,empty,words);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Forward(const GatherForward& p,uint32_t who,uint32_t command) {
    const bool ack=(command&kAck)!=0;
    const uint32_t pe=p.rankToPe[ack?p.rank-1:p.rank+1];
    const uint32_t tag=command&kTagMask;
    const uint32_t stamp=(command&kFailed)?kError:p.epoch;
    auto slot=p.arena+uint64_t{who/2}*kRelaySlot;
    const uint32_t lane=who%2;
    if (command&kPayload) {
        const uint32_t off=lane*kHalfBytes;
        // Blocking put completes just the selected peer before publication.
        aclshmem_putmem(slot+off,slot+kState+off,kHalfBytes,pe);
    }
    auto flags=slot+kCtrl+lane*64;
    auto staging=flags+(ack?640:512);
    Mark(staging,stamp,tag);
    aclshmem_putmem(flags+(ack?256:0),staging,kLine,pe);
}

__aicore__ inline bool Progress(const GatherForward& p) {
    // The SHMEM MTE helper uses low UB. The snapshot survives those
    // transfers in its own region, far below the RDMA helper's scratch.
    const uint32_t lanes=2*p.workers;
    LocalTensor<uint32_t> list(TPosition::VECCALC,32768,kMaxLanes*kLineWords);
    GlobalTensor<uint32_t> box;
    box.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(Request(p,0)));
    uint32_t last[kMaxLanes]{};
    uint32_t pending=lanes;
    auto start=GetSystemCycle();
    while (pending) {
        DataCopy(list,box,lanes*kLineWords);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t who=0;who<lanes;++who) {
            const uint32_t word=list.GetValue(who*kLineWords);
            if (!word || word==last[who]) continue;
            const auto action=word%kTicket;
            const bool ack=(action&kAck)!=0;
            if (word/kTicket!=last[who]/kTicket+1 || (last[who]&kStop)) return false;
            if (action==kStop) {
                --pending;
            } else {
                if (!(action&kTagMask) || (action&kStop) ||
                    (ack ? (p.rank==0 || (action&kPayload)) : (p.rank+1>=p.ranks))) return false;
                Forward(p,who,action);
            }
            Mark(Response(p,who),word);
            last[who]=word;
            start=GetSystemCycle();
        }
        // Last scalar reader retires before the next MTE2 snapshot.
        PipeBarrier<PIPE_ALL>();
        if (GetSystemCycle()-start>=kWaitCycles) return false;
    }
    return true;
}

__aicore__ inline void Run(const GatherForward& p) {
    TPipe pipe;
    const bool owner=GetSubBlockIdx()==0;
    if (owner) Reset(p);
    SyncAll<true>();
    bool ok=true;
    if (owner) ok=Progress(p);
    SyncAll<true>();
    if (owner) {
        for(uint32_t i=0;i<p.workers && ok;++i) {
            auto done=p.arena+uint64_t{i}*kRelaySlot+kCtrl+768;
            ok=Wait(done,p.epoch) && Wait(done+64,p.epoch);
        }
        CompleteRelay(p.arena+p.window.completed,ok?p.epoch:kError);
    }
}
} // namespace RelayProxy
} // namespace KcpShmem
