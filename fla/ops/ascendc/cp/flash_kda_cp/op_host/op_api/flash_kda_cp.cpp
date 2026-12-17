// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include "flash_kda_cp.h"
#include "plan.h"

#include <algorithm>
#include "acl/acl.h"

extern "C" {
int kda_open(int rank, int world, const char *endpoint, int routes);
int kda_reserve_plan(int primary, int scan, int heads, int tokens, int longest, int single,
                    int summary, bool pipeline, uint64_t *result);
int kda_forward(aclrtStream stream, int heads, uint32_t gate, uint32_t scan,
                uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *g, uint8_t *beta, uint8_t *aLog,
                uint8_t *out, uint8_t *meta);
int kda_close();
}

namespace {
using namespace FlashKdaCp::Host;
constexpr int ScanMask = 1;
constexpr int DirectMask = 4;
constexpr int SafeGate = 2;
constexpr size_t MetaBytes = MaxWords * sizeof(int32_t);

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
    rc = aclrtMalloc(&session.meta, MetaBytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (rc) {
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
    Plan plan;
    try {
        if (!BuildPlan(session.topology, *shape, plan)) return -1;
    } catch (...) {
        return -2;
    }
    // Wait before rebinding the workspace or overwriting device descriptors.
    int rc = aclrtSynchronizeStream(session.stream);
    if (rc) return rc;
    uint64_t sizes[8]{};
    rc = kda_reserve_plan(plan.primary, plan.route, shape->heads, shape->tokens, plan.longest,
                         plan.meta[2] == 1, plan.meta[6] >= 0, plan.pipeline, sizes);
    if (rc) return rc;
    rc = aclrtMemcpy(session.meta, MetaBytes, plan.meta, plan.words * sizeof(int32_t),
                     ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc) return rc;
    session.heads = shape->heads;
    session.route = plan.route;
    *info = {plan.route, plan.localFirst, plan.route == FLASH_KDA_CP_STREAM ? 20 : 24,
             static_cast<int32_t>(sizes[5]), sizes[0], sizes[1]};
    return 0;
}

int FlashKdaCpForward(const void *q, const void *k, const void *v, const void *g,
                      const void *beta, const void *aLog, void *output)
{
    if (!session.route) return -1;
    return kda_forward(session.stream, session.heads, SafeGate, session.route, DevicePtr(q),
                       DevicePtr(k), DevicePtr(v), DevicePtr(g), DevicePtr(beta), DevicePtr(aLog),
                       DevicePtr(output), DevicePtr(session.meta));
}

int FlashKdaCpClose()
{
    if (!session.stream) return -1;
    int rc = aclrtSynchronizeStream(session.stream);
    const int release = aclrtFree(session.meta);
    const int close = kda_close();
    session = {};
    return rc ? rc : (release ? release : close);
}