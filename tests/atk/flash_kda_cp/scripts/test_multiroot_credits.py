# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
"""Check the actual MultiRoot credit addresses without emulating matrix math."""
from pathlib import Path
import subprocess

HOST = Path(__file__).resolve().parents[4] / "fla/ops/ascendc/cp/flash_kda_cp/op_host"


def test_multiroot_credits(tmp_path):
    src = tmp_path / "credits.cpp"
    src.write_text(r"""
#include <array>
#include <cassert>
#include <cstring>
#include <set>
#include <utility>
#include "plan.h"
#include "scan_layout.h"
using namespace FlashKdaCp;
#define __aicore__
#define __gm__
#define ASCEND_IS_AIC (false)
#define ASCEND_IS_AIV (true)
using GM_ADDR = unsigned char*;
constexpr int K=128, HALF_H=8192, STATE_BYTES=65536, LINE_BYTES=64, LANE_BYTES=32896;
constexpr int PIPE_FIX=0, PIPE_MTE2=1, PIPE_MTE3=2, ACLSHMEM_SIGNAL_SET=0;
struct TPipe {};
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_V, V_MTE3, MTE3_MTE2, MTE3_V };
template<class T> struct LocalTensor { LocalTensor(TPosition, int, int) {} };
template<int, int> void CrossCoreSetFlag(int) {}
template<int, int> void CrossCoreWaitFlag(int) {}
template<int, int> void MatFp32(TPipe&, GM_ADDR, GM_ADDR, GM_ADDR) {}
template<HardEvent> void Fence(TPipe&) {}
template<class T> T* Gm(GM_ADDR p) { return reinterpret_cast<T*>(p); }
template<class T> GM_ADDR Bytes(T* p) { return reinterpret_cast<GM_ADDR>(p); }
void Add(...) {}
void DataCopy(...) {}
void CopyHalf(...) {}
void LocalSignal(...) {}
struct Summary { float b[2*HALF_H], a[2*HALF_H]; };
struct ScanGroup {
    struct { GM_ADDR slots; float delta[2*HALF_H]; } cache;
    unsigned char pad[4096];
    Summary left, right;
};
struct Part { int start,stop,from,to,part; };
struct View { int n,h,count; Part parts[64]; };
constexpr int span=MultiRootLayout::Lanes*LANE_BYTES;
alignas(64) unsigned char memory[8][span];
ScanGroup groups[8];
int rank, lane;
int GetSubBlockIdx() { return lane; }
using Address = std::pair<int,int32_t*>;
std::set<Address> expected, released, waited;
std::set<int32_t*> lines;
void record(GM_ADDR p, int peer) {
    // The sender's credit line must name the destination, independent
    // of how fast any of the other seven receivers release their copy.
    int offset = (reinterpret_cast<uintptr_t>(p)-reinterpret_cast<uintptr_t>(memory)) % span;
    auto addr = Gm<int32_t>(memory[peer%8]+offset+LINE_BYTES);
    assert(expected.emplace(rank,addr).second);
}
void aclshmem_putmem_signal(GM_ADDR,GM_ADDR,int,int32_t* ready,int,int,int peer) {
    if (peer/8 == rank/8) record(Bytes(ready),peer);
}
struct StateChannel {
    GM_ADDR data;
    int32_t *ready,*ack;
    StateChannel(GM_ADDR p,int size):data(p),ready(Gm<int32_t>(p+size)),ack(Gm<int32_t>(p+size+64)) {}
    void Send(GM_ADDR,int,int peer,int) { record(Bytes(ready),peer); }
    void Release(int peer,int) {
        if (peer/8 == rank/8) assert(released.emplace(peer,ack).second);
    }
};
void LocalWait(int32_t* word,int,ScanGroup&) {
    if (lines.count(word)) assert(waited.emplace(rank,word).second);
}
#include "c3_multiroot.h"
void check(int world,bool packed) {
    expected.clear(); released.clear(); waited.clear();
    int pe[128],host[128];
    for (int i=0;i<world;++i) { pe[i]=i; host[i]=i/16; }
    const int64_t length=world*4096;
    int64_t dense[]={0,length};
    int64_t edges[]={0,length/16,3*length/16,13*length/16,length};
    for (rank=0;rank<world;++rank) {
        Host::Plan plan{};
        assert(Host::BuildPlan({world,rank,pe,host},{96,4096,packed?5:2,packed?edges:dense},plan));
        View view{};
        std::memcpy(&view,plan.meta,sizeof(view));
        assert(plan.UsesMultiRoot() && view.parts[1].stop==world/8);
        for (lane=0;lane<2;++lane)
            for (int k=0;k<8;++k) MultiRoot(groups,k,memory[0],view,1+k);
    }
    assert(!expected.empty() && expected==released && expected==waited);
}
int main() {
    for (int i=0;i<8;++i) {
        groups[i].cache.slots=memory[i]+span;
        for (lane=0;lane<2;++lane) {
            lines.insert(MrWire(MrSlot(groups[i],0)).ack);
            lines.insert(StateChannel(MrShift(groups[i],lane),STATE_BYTES/2).ack);
        }
    }
    for (int world: {16,32,64,128}) check(world,false);
    for (int world: {64,128}) check(world,true);
}
""", encoding="utf-8")
    binary = tmp_path / "credits"
    subprocess.run(["g++", "-std=c++17", "-I", HOST, "-I", HOST.parent / "op_kernel",
                    src, HOST / "plan.cpp", "-o", binary], check=True)
    subprocess.run([binary], cwd=tmp_path, check=True)
