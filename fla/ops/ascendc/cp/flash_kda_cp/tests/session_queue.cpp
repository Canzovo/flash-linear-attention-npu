// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Compile with the real Host API and planner, without linking the NPU runtime.
// Model a deferred stream: DMA reads source memory only at event retirement.
#include "op_api/flash_kda_cp.h"
#include "../op_kernel/prepare_policy.h"
#include "acl/acl.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <vector>
namespace {
struct Event { bool done; };
std::deque<std::function<void()>> queue;
std::vector<int> observed;
alignas(64) int32_t poison[16]{};
int uploads = 0, drains = 0, waits = 0;
void Step()
{
    assert(!queue.empty());
    queue.front()();
    queue.pop_front();
}
}
extern "C" {
aclError aclrtMalloc(void **p, size_t n, aclrtMemMallocPolicy) { *p = std::malloc(n); return 0; }
aclError aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return 0; }
aclError aclrtFree(void *p) { std::free(p); return 0; }
aclError aclrtFreeHost(void *p) { std::free(p); return 0; }
aclError aclrtCreateEventExWithFlag(aclrtEvent *e, uint32_t)
{
    *e = new Event{};
    return 0;
}
aclError aclrtDestroyEvent(aclrtEvent e) { delete static_cast<Event *>(e); return 0; }
aclError aclrtRecordEvent(aclrtEvent e, aclrtStream)
{
    auto *ev = static_cast<Event *>(e);
    ev->done = false;
    queue.emplace_back([ev]() { ev->done = true; });
    return 0;
}
aclError aclrtQueryEventStatus(aclrtEvent e, aclrtEventRecordedStatus *state)
{
    *state = static_cast<Event *>(e)->done ? ACL_EVENT_RECORDED_STATUS_COMPLETE : ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return 0;
}
aclError aclrtSynchronizeEventWithTimeout(aclrtEvent e, int32_t)
{
    ++waits;
    while (!static_cast<Event *>(e)->done) Step();
    return 0;
}
aclError aclrtSynchronizeStream(aclrtStream)
{
    ++drains;
    while (!queue.empty()) Step();
    return 0;
}
aclError aclrtMemcpyAsync(void *dst, size_t cap, const void *src, size_t size, aclrtMemcpyKind kind, aclrtStream)
{
    assert(size <= cap);
    if (kind == ACL_MEMCPY_HOST_TO_DEVICE) ++uploads;
    queue.emplace_back([=]() { std::memcpy(dst, src, size); });
    return 0;
}
int kda_open(int, int, const char *, int) { poison[0] = 0; return 0; }
int kda_close() { return 0; }
void *kda_error_line() { return poison; }
int kda_reserve_mix(int primary, int, int, int, int, int, int, uint64_t *, FlashKdaCp::PrepPolicy policy)
{
    assert((primary == 24) == (policy == FlashKdaCp::PrepPolicy::None));
    return 0;
}
int kda_forward(aclrtStream, int, uint32_t, uint32_t, uint8_t *, uint8_t *, uint8_t *,
                uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *meta, bool multiRoot)
{
    assert(!multiRoot);
    queue.emplace_back([=]() { observed.push_back(*reinterpret_cast<int *>(meta)); });
    return 0;
}
}
int main()
{
    int pe[] = {0, 1}, host[] = {0, 0};
    FlashKdaCpTopology top{2, 0, pe, host};
    FlashKdaCpInfo info{};
    auto prepare = [&](int n) {
        int64_t cu[] = {0, int64_t(n) * 2};
        FlashKdaCpShape shape{32, n, 2, cu};
        return FlashKdaCpPrepare(&shape, &info);
    };
    auto send = [&]() { return FlashKdaCpForward(pe, pe, pe, pe, pe, pe, pe); };
    assert(!FlashKdaCpOpen(&top, "test", pe));
    assert(prepare(0) && send());
    for (int i = 0; i < 150; ++i) {
        int n = i % 2 ? 1 : (i % 4 ? 16384 : INT32_MAX);
        assert(!prepare(n) && !prepare(n) && !send());
    }
    assert(!prepare(1) && !send());
    assert(waits > 0 && drains == 0 && uploads == 150 && observed.size() < 150);
    while (!queue.empty()) Step();
    assert(!FlashKdaCpCheck() && observed.size() == 151);
    for (int i = 0; i < 150; ++i) assert(observed[i] == (i % 2 ? 1 : (i % 4 ? 16384 : INT32_MAX)));
    assert(observed.back() == 1);
    poison[0] = 1;
    assert(!send());
    while (!queue.empty()) Step();
    assert(FlashKdaCpCheck() && send() && prepare(2048) && FlashKdaCpClose());
    assert(!FlashKdaCpOpen(&top, "test", pe));
    assert(!prepare(32) && !send() && !FlashKdaCpClose());
    assert(observed.back() == 32);
}
