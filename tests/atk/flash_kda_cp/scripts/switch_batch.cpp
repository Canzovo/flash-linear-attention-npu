// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Timed C ABI caller. Pass preallocated contiguous tensor buffers.
#include "op_api/flash_kda_cp.h"
#include <acl/acl.h>
#include <chrono>
#include <dlfcn.h>

struct Call {
    FlashKdaCpShape shape;
    void *data[7];
    FlashKdaCpInfo info;
};

extern "C" int RunSwitches(void *lib, aclrtStream stream, Call *calls, int count, int loops,
                           int reuse, double *times)
{
    auto prepare = reinterpret_cast<decltype(&FlashKdaCpPrepare)>(dlsym(lib, "FlashKdaCpPrepare"));
    auto forward = reinterpret_cast<decltype(&FlashKdaCpForward)>(dlsym(lib, "FlashKdaCpForward"));
    auto check = reinterpret_cast<int (*)()>(dlsym(lib, "FlashKdaCpCheck"));
    if (!prepare || !forward || count < 1 || loops < 1 || (reuse && count != 1)) return -1;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (int i = 0; i < loops; ++i) {
        for (int j = 0; j < count; ++j) {
            auto &call = calls[j];
            if (!reuse) {
                int rc = prepare(&call.shape, &call.info);
                if (rc) return rc;
            }
            auto x = call.data;
            int rc = forward(x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
            if (rc) return rc;
        }
    }
    auto issued = Clock::now();
    int rc = aclrtSynchronizeStream(stream);
    if (!rc && check) rc = check();
    auto stop = Clock::now();
    double n = count * loops;
    times[0] = std::chrono::duration<double, std::micro>(stop - start).count() / n;
    times[1] = std::chrono::duration<double, std::micro>(issued - start).count() / n;
    return rc;
}
