// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cmath>
#include <cstring>
#include <initializer_list>
#include "aclnn_flash_kda_cp_fwd.h"
#include "opdev/format_utils.h"
#include "opdev/op_errno.h"
#include "opdev/tensor_view_utils.h"
#include "../../op_kernel/shmem/kcp_shmem_context.h"

extern "C" {
aclnnStatus aclnnFlashKdaCpA2GetWorkspaceSize(
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    bool, int64_t, double, double, int64_t, int64_t, int64_t, int64_t, bool, bool, int64_t, int64_t,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*,
    uint64_t*, aclOpExecutor**);
aclnnStatus aclnnFlashKdaCpA2(void*, uint64_t, aclOpExecutor*, aclrtStream);
}

namespace {
int64_t GatherLayout(const char* layout)
{
    if (!layout) {
        return -1;
    }
    const char* layouts[] = {"BNSD", "BSND", "TND", "NTD"};
    for (int64_t i = 0; i < 4; ++i) {
        if (std::strcmp(layout, layouts[i]) == 0) {
            return i;
        }
    }
    return -1;
}
} // namespace

extern "C" {
// Used by the Stable loader to distinguish this query ABI from older OPPs
// exporting the same public symbol.
void flaKcpNamedForwardCacheAbi() {}

aclnnStatus aclnnFlashKdaCpFwdGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* gate,
    const aclTensor* beta, const aclTensor* aLog, const aclTensor* bias, const aclTensor* localCuSeqlens,
    const aclIntArray* preNumRanksByPart, const aclIntArray* postNumRanksByPart, const aclTensor* commContext,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch,
    const char* layout, double scale, double lowerBound, bool stateVFirst, bool safeGate, bool useGateInKernel,
    bool useQkL2NormInKernel, bool useBetaSigmoidInKernel, bool disableRecompute,
    aclTensor* out, aclTensor* finalState, aclTensor* H0, aclTensor* aqk, aclTensor* akk,
    aclTensor* gk, aclTensor* w, aclTensor* qg, aclTensor* kg, aclTensor* vNew, aclTensor* h,
    aclTensor* qHat, aclTensor* kHat, aclTensor* qRstd, aclTensor* kRstd, aclTensor* betaEff,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    using namespace KcpShmem;
    if (!q || !k || !v || !gate || !beta || !localCuSeqlens || !preNumRanksByPart ||
        !postNumRanksByPart || !commContext || !out || !workspaceSize || !executor) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const auto inputLayout = GatherLayout(layout);
    if (inputLayout < 0) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const size_t ndim = inputLayout < 2 ? 4 : 3;
    const size_t headAxis[] = {1, 2, 1, 0}; // BNSD, BSND, TND, NTD
    const auto axis = headAxis[inputLayout];
    const auto& qs = q->GetViewShape();
    const auto& ks = k->GetViewShape();
    const auto& vs = v->GetViewShape();
    if (qs.GetDimNum() != ndim || ks.GetDimNum() != ndim || vs.GetDimNum() != ndim ||
        qs.GetDim(axis) < 1 || qs.GetDim(axis) != ks.GetDim(axis) || qs.GetDim(axis) != vs.GetDim(axis)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& commShape = commContext->GetViewShape();
    const auto& boundsShape = localCuSeqlens->GetViewShape();
    if (epoch < 1 || epoch > kMaxHostEpoch || partitionLayout != 0 || frontNumSeqs != 0 ||
        (exchangeMode < kExchangeNone || exchangeMode > kExchangeRelayProxy) ||
        inputLayout < 0 || !std::isfinite(static_cast<float>(scale)) ||
        !(lowerBound >= -5.0 && lowerBound <= 0.0) ||
        (!useGateInKernel && lowerBound != 0.0) ||
        (useGateInKernel && lowerBound == 0.0 && (safeGate || !aLog)) ||
        commShape.GetDimNum() != 1 || commShape.GetDim(0) < kForwardWindowHeader + 2 ||
        commContext->GetDataType() != op::DataType::DT_INT64 || !op::IsContiguous(commContext) ||
        boundsShape.GetDimNum() != 1 || boundsShape.GetDim(0) < 2 ||
        localCuSeqlens->GetDataType() != op::DataType::DT_INT32 || !op::IsContiguous(localCuSeqlens) ||
        preNumRanksByPart->Size() != 1 || postNumRanksByPart->Size() != 1) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t ranks = commShape.GetDim(0) - kForwardWindowHeader;
    const int64_t pre = preNumRanksByPart->GetData()[0];
    const int64_t post = postNumRanksByPart->GetData()[0];
    if ((exchangeMode == kExchangeRelayV2 || exchangeMode == kExchangeRelayProxy) &&
        (ranks > 128 || inputLayout != 0 || !aLog || bias || !safeGate || !useGateInKernel ||
         !useQkL2NormInKernel || !useBetaSigmoidInKernel || stateVFirst || finalState || H0 || h ||
         disableRecompute || qs.GetDim(0) != 1 || qs.GetDim(2) < 1 || qs.GetDim(2) % 64 ||
         qs.GetDim(3) != 128 || qs.GetDim(1) > 128)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (pre < 0 || pre >= ranks || post < 0 || post >= ranks ||
        (exchangeMode == kExchangeNone && (pre != 0 || post != 0))) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const bool save = H0 != nullptr;
    if ((disableRecompute && !save) ||
        (aqk != nullptr) != save || (akk != nullptr) != save ||
        (qHat != nullptr) != (save && useQkL2NormInKernel) || (kHat != nullptr) != (save && useQkL2NormInKernel) ||
        (qRstd != nullptr) != (save && useQkL2NormInKernel) || (kRstd != nullptr) != (save && useQkL2NormInKernel) ||
        (betaEff != nullptr) != (save && useBetaSigmoidInKernel) || (disableRecompute && !h) || (save && exchangeMode == kExchangeScan)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    for (const auto* cache : {gk, w, qg, kg, vNew}) {
        if ((cache != nullptr) != disableRecompute) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    for (const auto* cache : {H0, aqk, akk, gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff}) {
        if (cache && !op::IsContiguous(cache)) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (h && h->GetViewShape().GetDimNum() != 4) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t savedChunks = h ? h->GetViewShape().GetDim(0) : 0;
    const int64_t features = (useQkL2NormInKernel ? 4 : 0) | (useGateInKernel ? 8 : 0) |
                             (useBetaSigmoidInKernel ? 16 : 0) | (stateVFirst ? 32 : 0) | (safeGate ? 64 : 0);
    return aclnnFlashKdaCpA2GetWorkspaceSize(commContext, q, k, v, gate, beta, aLog, bias,
        localCuSeqlens, finalState != nullptr, epoch, scale, lowerBound, inputLayout, pre, post,
        exchangeMode, save, disableRecompute, savedChunks, features, out, finalState, H0, aqk, akk,
        gk, w, qg, kg, vNew, h, qHat, kHat, qRstd, kRstd, betaEff, workspaceSize, executor);
}

aclnnStatus aclnnFlashKdaCpFwd(void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnFlashKdaCpA2(workspace, workspaceSize, executor, stream);
}
} // extern "C"
