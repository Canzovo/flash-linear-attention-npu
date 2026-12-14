// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
namespace KcpShmem {
struct ForwardCaches {
    GM_ADDR h0;
    GM_ADDR aqk;
    GM_ADDR akk;
    GM_ADDR gk;
    GM_ADDR w;
    GM_ADDR qg;
    GM_ADDR kg;
    GM_ADDR vNew;
    GM_ADDR h;
    GM_ADDR qHat;
    GM_ADDR kHat;
    GM_ADDR qRstd;
    GM_ADDR kRstd;
    GM_ADDR betaEff;
    uint32_t chunks;
};

}
