// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "flash_kda_cp.h"
#include "plan.h"

#include <algorithm>
#include <cstring>
#include "acl/acl.h"

extern "C" {
int kda_open(int rank, int world, const char *endpoint, int routes);
int kda_reserve_mix(int primary, int scan, int heads, int tokens, int longest, int single,
                    int outgoingTokens, uint64_t *result, FlashKdaCp::PrepPolicy policy);
int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta, uint8_t *aLog,
                uint8_t *out, uint8_t *meta, bool multiRoot);
int kda_close();
void *kda_error_line();
}

namespace {
using namespace FlashKdaCp::Host;
constexpr int ScanMask = 1;
constexpr int DirectMask = 4;
constexpr int SafeGate = 2;
constexpr size_t MetaBytes = MaxWords * sizeof(int32_t);

// Each queued plan copy owns a pinned slot
// until an event *after* its launch and status copy has completed.
constexpr int Depth = 64;
constexpr int StatusBytes = 64;
constexpr int CopyBytes = (MetaBytes + 63) / 64 * 64;
constexpr int SlotBytes = CopyBytes + StatusBytes;
constexpr int Poisoned = -10;
// One collective per process, as required by the SHMEM transport.
// The caller serializes operations and keeps the same device and stream.
struct Session {
    FlashKdaCpTopology topology{};
    int32_t pe[MaxRanks];
    int32_t host[MaxRanks];
    aclrtStream stream = nullptr;
    void *meta = nullptr;
    int heads = 0;
    int route = 0;
    Plan plan{};
    FlashKdaCpInfo info{};
    void *pinned = nullptr;
    aclrtEvent events[Depth]{};
    int first = 0, queued = 0, error = 0;
    bool dirty = true;

    uint8_t *Slot(int i) { return static_cast<uint8_t *>(pinned) + i * SlotBytes; }
    int Fail(int rc)
    {
        if (rc && !error) error = rc;
        return error;
    }
    int Poll(bool makeSpace)
    {
        if (error) return error;
        while (queued) {
            aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
            int rc = aclrtQueryEventStatus(events[first], &status);
            if (rc) return Fail(rc);
            if (status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                if (!makeSpace || queued < Depth) break;
                // Bounded backpressure on the oldest slot only.
                rc = aclrtSynchronizeEventWithTimeout(events[first], 60000);
                if (rc) return Fail(rc);
            }
            if (*reinterpret_cast<int32_t *>(Slot(first) + CopyBytes)) return Fail(Poisoned);
            first = (first + 1) % Depth;
            --queued;
        }
        return 0;
    }
    int Release()
    {
        int rc = 0;
        for (auto event : events) if (event) rc |= aclrtDestroyEvent(event);
        if (pinned) rc |= aclrtFreeHost(pinned);
        if (meta) rc |= aclrtFree(meta);
        return rc;
    }
};
Session session{};

uint8_t *DevicePtr(const void *address)
{
    return static_cast<uint8_t *>(const_cast<void *>(address));
}
} // namespace

int FlashKdaCpOpen(const FlashKdaCpTopology *t, const char *endpoint, void *stream)
{
    bool singleHost;
    if (session.stream || !t || !stream || !endpoint || !*endpoint || !ValidTopology(*t, singleHost)) {
        return -1;
    }
    const int mask = ScanMask | (singleHost ? DirectMask : 0);
    int rc = kda_open(t->rankToPe[t->rank], t->world, endpoint, mask);
    if (rc) return rc;
    rc = aclrtMalloc(&session.meta, CopyBytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (!rc) rc = aclrtMallocHost(&session.pinned, Depth * SlotBytes);
    for (auto &event : session.events) {
        if (rc) break;
        rc = aclrtCreateEventExWithFlag(&event, ACL_EVENT_SYNC);
    }
    if (rc) {
        session.Release();
        session = {};
        kda_close();
        return rc;
    }
    std::copy_n(t->rankToPe, t->world, session.pe);
    std::copy_n(t->hostByPe, t->world, session.host);
    session.topology = {t->world, t->rank, session.pe, session.host};
    session.stream = stream;
    return 0;
}

int FlashKdaCpPrepare(const FlashKdaCpShape *shape, FlashKdaCpInfo *info)
{
    session.route = 0;
    if (!session.stream || !shape || !info) return -1;
    *info = {};
    if (session.error) return session.error;
    Plan plan;
    try {
        if (!BuildPlan(session.topology, *shape, plan)) return -1;
    } catch (...) {
        return -2;
    }
    const bool same = session.plan.words == plan.words &&
        session.plan.split == plan.split && session.plan.primary == plan.primary && session.plan.route == plan.route &&
        session.plan.localFirst == plan.localFirst &&
        std::memcmp(session.plan.meta, plan.meta, plan.words * sizeof(int32_t)) == 0;
    if (!same) {
        uint64_t sizes[8]{};
        int rc = kda_reserve_mix(plan.primary, plan.route, shape->heads, shape->tokens, plan.longest,
                                 plan.meta[2] == 1, plan.OutgoingTokens(), sizes, plan.split);
        if (rc) return rc;
        session.plan = plan;
        session.dirty = true;
        session.info = {plan.route, plan.localFirst, 24, static_cast<int32_t>(sizes[5]), sizes[0], sizes[1]};
    }
    *info = session.info;
    session.heads = shape->heads;
    session.route = plan.route;
    return 0;
}

int FlashKdaCpForward(const void *q, const void *k, const void *v, const void *g,
                      const void *beta, const void *aLog, void *output)
{
    if (!session.route) return -1;
    int rc = session.Poll(true);
    if (rc) return rc;
    const int i = (session.first + session.queued) % Depth;
    auto *slot = session.Slot(i);
    if (session.dirty) {
        const size_t bytes = session.plan.words * sizeof(int32_t);
        std::memcpy(slot, session.plan.meta, bytes);
        rc = aclrtMemcpyAsync(session.meta, CopyBytes, slot, bytes, ACL_MEMCPY_HOST_TO_DEVICE, session.stream);
        if (rc) return session.Fail(rc);
        session.dirty = false;
    }
    rc = kda_forward(session.stream, session.heads, SafeGate, session.route, DevicePtr(q),
                       DevicePtr(k), DevicePtr(v), DevicePtr(g), DevicePtr(beta), DevicePtr(aLog),
                       DevicePtr(output), DevicePtr(session.meta), session.plan.UsesMultiRoot());
    if (rc) return session.Fail(rc);
    rc = aclrtMemcpyAsync(slot + CopyBytes, StatusBytes, kda_error_line(), StatusBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST, session.stream);
    if (!rc) rc = aclrtRecordEvent(session.events[i], session.stream);
    if (rc) return session.Fail(rc);
    ++session.queued;
    return 0;
}

int FlashKdaCpCheck()
{
    return session.stream ? session.Poll(false) : -1;
}

int FlashKdaCpClose()
{
    if (!session.stream) return -1;
    int rc = aclrtSynchronizeStream(session.stream);
    if (!rc) rc = session.Poll(false);
    const int release = session.Release();
    const int close = kda_close();
    session = {};
    return rc ? rc : (release ? release : close);
}