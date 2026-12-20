// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

template<bool StateOnly>
__aicore__ inline void MrCombine(__gm__ ScanGroup& group, __gm__ Summary& right, __gm__ Summary& left, __gm__ Summary& result)
{
    if ASCEND_IS_AIC {
        TPipe pipe;
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        // R after L. Consume A_R twice before overwriting it.
        MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.b), Bytes(group.cache.delta));
        if constexpr (!StateOnly) {
            MatFp32<K, K>(pipe, Bytes(right.a), Bytes(left.a), Bytes(result.a));
        }
        CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        const int row = GetSubBlockIdx() * HALF_H;
        LocalTensor<float> b(TPosition::VECCALC, 0, HALF_H);
        LocalTensor<float> product(TPosition::VECCALC, 32768, HALF_H);
        CrossCoreSetFlag<2, PIPE_MTE3>(0);
        DataCopy(b, Gm<float>(Bytes(right.b))[row], HALF_H);
        CrossCoreWaitFlag<2, PIPE_MTE2>(1);
        DataCopy(product, Gm<float>(Bytes(group.cache.delta))[row], HALF_H);
        Fence<HardEvent::MTE2_V>(pipe);
        Add(b, b, product, HALF_H);
        Fence<HardEvent::V_MTE3>(pipe);
        auto dst = Bytes(result.b);
        DataCopy(Gm<float>(dst)[row], b, HALF_H);
        Fence<HardEvent::MTE3_MTE2>(pipe);
        Fence<HardEvent::MTE3_V>(pipe);
    }
}

// A3 C3 experiment. Eight adjacent ranks own eight head stripes. Each MIX
// group transforms one leaf of its local stripe, then returns the exclusive
// state to the original head owner. The host validates physical rank order.
__aicore__ inline GM_ADDR MrSlot(__gm__ ScanGroup& g, int d)
{
    return Bytes(g.cache.slots[d]);
}

__aicore__ inline __gm__ Summary& MrData(__gm__ ScanGroup& g, int d)
{
    return *reinterpret_cast<__gm__ Summary*>(MrSlot(g, d));
}

__aicore__ inline __gm__ int32_t* MrFlag(__gm__ ScanGroup& g, int id)
{
    return reinterpret_cast<__gm__ int32_t*>(g.cutPadding + (2 * id + GetSubBlockIdx()) * LINE_BYTES);
}

__aicore__ inline StateChannel MrWire(GM_ADDR p)
{
    return StateChannel(p, sizeof(Summary) + GetSubBlockIdx() * 2 * LINE_BYTES);
}

__aicore__ inline void MrSend(GM_ADDR slot, __gm__ Summary& data, int pe, int token)
{
    int off = GetSubBlockIdx() * STATE_BYTES;
    aclshmem_putmem_signal(slot + off, Bytes(&data) + off, STATE_BYTES,
                           MrWire(slot).ready, token, ACLSHMEM_SIGNAL_SET, pe);
}

// The wire uses one matrix per lane, whereas vector addition reads
// half of B per lane. Lane 1 must observe B's ready line before issuing
// its own MTE2 load, even when A has already arrived.
__aicore__ inline void MrReceive(GM_ADDR slot, int token, __gm__ ScanGroup& g)
{
    LocalWait(MrWire(slot).ready, token, g);
    if (GetSubBlockIdx() == 1) {
        LocalWait(StateChannel(slot, sizeof(Summary)).ready, token, g);
    }
}

// A combined B was written by two lanes. Retire both halves before
// lane 0 forwards the full matrix, including between doubling rounds.
__aicore__ inline void MrForward(GM_ADDR slot, __gm__ Summary& data, int peer, int token)
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
        MrSend(slot, data, peer, token);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        CrossCoreSetFlag<2, PIPE_MTE2>(7);
    }
}

// Slot zero is the scatter payload. Each Sklansky level reads an immutable
// earlier version. Nodes that skip a level retain their old version.
__aicore__ inline int MrVersion(int leaf, int first, int levels)
{
    for (int d = levels - 1; d >= 0; --d) {
        int step = 1 << d;
        if ((leaf & step) && first < (leaf & -step)) return d + 1;
    }
    return 0;
}

#ifndef FLA_CP_MR_RADIX4
__aicore__ inline void MultiRoot(__gm__ ScanGroup* workers, int worker, GM_ADDR zero,
                                 const __gm__ View& view, int ticket)
{
    const auto* m = reinterpret_cast<const __gm__ int32_t*>(&view.parts[1]);
    const int rank = m[0], nodes = m[1], node = rank / 8, base = node * 8;
    const int r = rank % 8, k = worker % 8, root = base + k;
    const int token = ticket - k;
    auto* stripe = workers + worker - k;
    auto& g = stripe[k];
    auto& last = stripe[7];
    const int lane = GetSubBlockIdx(), off = lane * STATE_BYTES / 2;
    const int first = m[2 + k], previous = m[10];
    const int mask = m[11]; // bit i is set when leaf i sends to i+1
    const bool active = mask & (1 << k);
    const bool carry = m[2] < 0;
    const bool send = mask & (1 << r);
    if (send) MrForward(MrSlot(stripe[r], 0), g.right, root, token);
    if ASCEND_IS_AIV {
        if (active) MrReceive(MrSlot(g, 0), token, g);
    }
    int version = 0;
    if (active) {
        for (int d = 0; d < 3; ++d) {
            const int step = 1 << d, mid = (k & -step) - 1;
            if (!(k & step) || first > mid) continue;
            auto& src = stripe[mid];
            const int lv = MrVersion(mid, first, d);
            if ASCEND_IS_AIV {
                LocalWait(lv ? MrFlag(src, lv) : MrWire(MrSlot(src, 0)).ready, token, g);
            }
            // The last level has no local readers. Use the retired send bank.
            auto& dst = d == 2 ? g.right : MrData(g, d + 1);
            MrCombine<false>(g, MrData(g, version), MrData(src, lv), dst);
            version = d + 1;
            if ASCEND_IS_AIV {
                if (d < 2) LocalSignal(MrFlag(g, version), token);
            }
        }
    }
    auto& local = version == 3 ? g.right : MrData(g, version);
    // Shift the group totals one group before recursive doubling. The
    // destination now owns the exclusive group prefix. At a packed reset
    // the right operand is independent of all earlier groups.
    if (k == 7 && nodes > 1) {
        auto entry = MrSlot(last, 3);
        if (active) MrForward(entry, local, rank + 8, token);
        if ASCEND_IS_AIV {
            if (carry) MrReceive(entry, token, g);
        }
        if (carry) {
            auto& state = MrData(last, 3);
            for (int d = 0; (1 << d) < nodes - 1; ++d) {
                int dist = 8 << d;
                auto slot = MrSlot(stripe[d], 3);
                bool tx = base + dist < nodes * 8 && m[12 + d];
                bool rx = base - dist > previous;
                if (tx) MrForward(slot, state, rank + dist, token);
                if ASCEND_IS_AIV {
                    if (rx) LocalWait(MrWire(slot).ready, token, g);
                }
                if (rx) {
                    Combine<false>(g, state, MrData(stripe[d], 3));
                    if ASCEND_IS_AIV { MrWire(slot).Release(rank - dist, token); }
                }
            }
            if ASCEND_IS_AIV { LocalSignal(MrFlag(last, 3), token); }
        }
    }
    if (k < 7 && active && first < 0) {
        if ASCEND_IS_AIV { LocalWait(MrFlag(last, 3), token, g); }
        MrCombine<true>(g, local, MrData(last, 3), g.right);
    }
    if ASCEND_IS_AIV {
        // Gather just B, shifted by one leaf. Slot reuse requires both
        // the remote copy acknowledgement and retirement of local readers.
        const int dst = (k + 1) % 8;
        const bool publish = k == 7 ? carry : active;
        const bool receive = view.parts[0].from >= 0;
        StateChannel out(stripe[r].cache.shift[lane], STATE_BYTES / 2);
        StateChannel in(g.cache.shift[lane], STATE_BYTES / 2);
        if (publish) {
            auto b = k == 7 ? MrSlot(last, 3) : (first < 0 ? Bytes(g.right.b) : Bytes(local.b));
            out.Send(b + off, STATE_BYTES / 2, base + dst, token);
        }
        if (receive) {
            LocalWait(in.ready, token, g);
            CopyHalf(Bytes(g.left.b) + off, in.data);
            in.Release(root, token);
        } else {
            CopyHalf(Bytes(g.left.b) + off, zero + off);
        }
        if (publish) LocalWait(out.ack, token, g);
        if (k != 7) {
            LocalSignal(MrFlag(g, 4), token);
            LocalWait(MrFlag(last, 5), token, g);
        } else {
            for (int j = 0; j < 7; ++j) LocalWait(MrFlag(stripe[j], 4), token, g);
            if (carry) {
                MrWire(MrSlot(last, 3)).Release(rank - 8, token);
                for (int d = 0; (1 << d) < nodes - 1; ++d) {
                    if (m[12 + d]) LocalWait(MrWire(MrSlot(stripe[d], 3)).ack, token, g);
                }
            }
            if (active) LocalWait(MrWire(MrSlot(last, 3)).ack, token, g);
            LocalSignal(MrFlag(last, 5), token);
        }
        if (active) MrWire(MrSlot(g, 0)).Release(root, token);
        if (send) LocalWait(MrWire(MrSlot(stripe[r], 0)).ack, token, g);
    }
}
#else
constexpr int MrWidth=8, MrLevels=3;
__aicore__ inline void MrJoin()
{
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<2, PIPE_MTE3>(6);
        CrossCoreWaitFlag<2, PIPE_MTE2>(7);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<2, PIPE_MTE2>(6);
        CrossCoreSetFlag<2, PIPE_MTE2>(7);
    }
}
__aicore__ inline GM_ADDR GatherSlot(__gm__ ScanGroup& g,int lane)
{
    return g.cache.shift[MR_WHOLE ? 0 : lane];
}
__aicore__ inline void MrDrainInter(__gm__ ScanGroup* stripe,const __gm__ int32_t* m,int rank,int token)
{
    auto& last=stripe[MrWidth-1];
    for(int i=0;i<7;++i) {
        if (m[24]&(1<<i)) LocalWait(MrWire(MrSlot(stripe[i ? i-1 : MrWidth-1],MrLevels)).ack,token,last);
    }
}

__aicore__ inline void MultiRoot(__gm__ ScanGroup* workers, int worker, GM_ADDR zero,
                                 const __gm__ View& view, int ticket)
{
    const auto* m = reinterpret_cast<const __gm__ int32_t*>(&view.parts[1]);
    const int rank = m[0], nodes = m[1], node = rank / MrWidth, base = node * MrWidth;
    const int r = rank % MrWidth, k = worker % MrWidth, root = base + k;
    const int token = ticket - k;
    auto* stripe = workers + worker - k;
    auto& g = stripe[k];
    auto& last = stripe[MrWidth-1];
    const int lane = GetSubBlockIdx(), off = lane * STATE_BYTES / 2;
    const int first = m[2 + k], previous = m[MrWidth+2];
    const int mask = m[MrWidth+3]; // bit i is set when leaf i sends to i+1
    const bool active = mask & (1 << k);
    const bool carry = m[2] < 0;
    const bool send = mask & (1 << r);
    if (send) {
        if (MR_WHOLE) {
            MrJoin();
            if ASCEND_IS_AIV {
                if (!lane) MrWire(MrSlot(stripe[r],0)).Send(Bytes(&g.right),sizeof(Summary),root,token);
            }
        } else MrForward(MrSlot(stripe[r],0),g.right,root,token);
    }
    if ASCEND_IS_AIV {
        if (active) {
            if (MR_WHOLE) LocalWait(StateChannel(MrSlot(g,0),sizeof(Summary)).ready,token,g);
            else MrReceive(MrSlot(g,0),token,g);
        }
    }
    int version = 0;
    if (active) {
        for (int d = 0; d < MrLevels; ++d) {
            const int step = 1 << d, mid = (k & -step) - 1;
            if (!(k & step) || first > mid) continue;
            auto& src = stripe[mid];
            const int lv = MrVersion(mid, first, d);
            if ASCEND_IS_AIV {
                LocalWait(lv ? MrFlag(src, lv) : StateChannel(MrSlot(src,0),sizeof(Summary)+(MR_WHOLE ? 0 : lane*2*LINE_BYTES)).ready, token, g);
            }
            // The last level has no local readers. Use the retired send bank.
            auto& dst = d == MrLevels-1 ? g.right : MrData(g, d + 1);
            MrCombine<false>(g, MrData(g, version), MrData(src, lv), dst);
            version = d + 1;
            if ASCEND_IS_AIV {
                if (d < MrLevels-1) LocalSignal(MrFlag(g, version), token);
            }
        }
    }
    auto& local = version == MrLevels ? g.right : MrData(g, version);
    // Exclusive radix-4. First send up to four adjacent endpoints,
    // then send disjoint four-group windows at distances 4,8,12.
    if (k == MrWidth-1 && nodes > 1) {
        for (int phase = 0; phase < 2; ++phase) {
            if (phase && nodes <= 5) break;
            const int start = phase ? 4 : 0;
            const int stop = phase ? 7 : 4;
            const int bits = phase ? 112 : 15;
            if (m[24] & bits) {
                MrJoin();
                if ASCEND_IS_AIV {
                    for (int i=start;i<stop;++i) {
                        const int bit=1<<i;
                        if (!(m[24]&bit)) continue;
                        const int jump = phase ? 4*(i-3) : i+1;
                        auto data = phase ? MrSlot(last,MrLevels) : Bytes(&local);
                        auto dst = MrSlot(stripe[i ? i-1 : MrWidth-1],MrLevels);
                        const int size = (MR_E && (m[26]&bit)) ? STATE_BYTES/2 : STATE_BYTES;
                        aclshmem_putmem_signal(dst+lane*size,data+lane*size,size,
                                               MrWire(dst).ready,token,ACLSHMEM_SIGNAL_SET,rank+jump*MrWidth);
                    }
                }
            }
            for (int i=start;i<stop;++i) {
                const int bit=1<<i;
                if (!(m[25]&bit)) continue;
                auto& owner=stripe[i ? i-1 : MrWidth-1];
                if ASCEND_IS_AIV { MrReceive(MrSlot(owner,MrLevels),token,g); }
                if (i) {
                    auto& state = MrData(last,MrLevels);
                    if (MR_E && (m[27]&bit)) {
                        MrCombine<true>(g,state,MrData(owner,MrLevels),state);
                    } else {
                        MrCombine<false>(g,state,MrData(owner,MrLevels),state);
                    }
                    if ASCEND_IS_AIV {
                        const int jump = phase ? 4*(i-3) : i+1;
                        MrWire(MrSlot(owner,MrLevels)).Release(rank-jump*MrWidth,token);
                    }
                }
            }
        }
        if ASCEND_IS_AIV {
            if (carry) LocalSignal(MrFlag(last,6),token);
        }
    }
    if (k < MrWidth-1 && active && first < 0) {
        if ASCEND_IS_AIV { LocalWait(MrFlag(last, 6), token, g); }
        MrCombine<true>(g, local, MrData(last, MrLevels), g.right);
    }
    const int dst = (k+1)%MrWidth;
    const bool publish = k==MrWidth-1 ? carry : active;
    const bool receive = view.parts[0].from >= 0;
    if (MR_WHOLE && publish) MrJoin();
    if ASCEND_IS_AIV {
        StateChannel out(GatherSlot(stripe[r],lane), MR_WHOLE ? STATE_BYTES : STATE_BYTES/2);
        StateChannel in(GatherSlot(g,lane), MR_WHOLE ? STATE_BYTES : STATE_BYTES/2);
        if (publish && (!MR_WHOLE || lane==0)) {
            auto b = k==MrWidth-1 ? MrSlot(last,MrLevels) : (first<0 ? Bytes(g.right.b) : Bytes(local.b));
            out.Send(b+off, MR_WHOLE ? STATE_BYTES : STATE_BYTES/2,base+dst,token);
        }
        if (receive) {
            LocalWait(in.ready,token,g);
            CopyHalf(Bytes(g.left.b)+off,in.data+(MR_WHOLE ? off : 0));
            if (!MR_WHOLE) in.Release(root,token);
        } else {
            CopyHalf(Bytes(g.left.b)+off,zero+off);
        }
    }
    if (MR_WHOLE && receive) MrJoin();
    if ASCEND_IS_AIV {
        StateChannel out(GatherSlot(stripe[r],lane), MR_WHOLE ? STATE_BYTES : STATE_BYTES/2);
        if (MR_WHOLE && receive && !lane) StateChannel(GatherSlot(g,lane),STATE_BYTES).Release(root,token);
        if (!MR_LATE && publish && (!MR_WHOLE || !lane)) LocalWait(out.ack,token,g);
        if (k!=MrWidth-1) {
            LocalSignal(MrFlag(g,4),token);
            LocalWait(MrFlag(last,5),token,g);
        } else {
            for (int j=0;j<MrWidth-1;++j) LocalWait(MrFlag(stripe[j],4),token,g);
            if (carry) MrWire(MrSlot(last,MrLevels)).Release(rank-MrWidth,token);
            if (!MR_LATE) MrDrainInter(stripe,m,rank,token);
            LocalSignal(MrFlag(last,5),token);
        }
        if (active && (!MR_WHOLE || !lane)) MrWire(MrSlot(g,0)).Release(root,token);
        if (MR_LATE && k==MrWidth-1) MrDrainInter(stripe,m,rank,token);
        if (MR_LATE && publish && (!MR_WHOLE || !lane)) LocalWait(out.ack,token,g);
        if (send && (!MR_WHOLE || !lane)) LocalWait(MrWire(MrSlot(stripe[r],0)).ack,token,g);
    }
}
#endif  // FLA_CP_MR_RADIX4
