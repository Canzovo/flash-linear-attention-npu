#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "aclnn_flash_gdn_cp_fwd.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
OP_TYPE_REGISTER(FlashGdnCp);

bool HasShape(const aclTensor *tensor, DataType type, std::initializer_list<int64_t> dims)
{
    if (tensor == nullptr || tensor->GetDataType() != type || !IsContiguous(tensor) ||
        IsPrivateFormat(tensor->GetStorageFormat()) || IsPrivateFormat(tensor->GetViewFormat())) {
        return false;
    }
    const auto &shape = tensor->GetViewShape();
    if (shape.GetDimNum() != dims.size() || tensor->GetStorageShape() != shape || tensor->GetViewOffset() != 0) {
        return false;
    }
    size_t axis = 0;
    for (auto dim : dims) {
        if (shape.GetDim(axis++) != dim) {
            return false;
        }
    }
    return true;
}

aclnnStatus FlashGdnCp(const aclTensor *q, const aclTensor *k, const aclTensor *v,
                         const aclTensor *gate, const aclTensor *beta, const aclTensor *commContext,
                         const aclTensor *cu, int64_t pre, int64_t post, int64_t epoch, float scale, aclTensor *out, aclOpExecutor *executor)
{
    L0_DFX(FlashGdnCp, q, k, v, gate, beta, commContext, cu, pre, post, epoch, scale, out);
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashGdnCp, OP_INPUT(q, k, v, gate, beta, commContext, cu),
                                      OP_OUTPUT(out), OP_ATTR(pre, epoch, scale, post));
}
}

aclnnStatus aclnnFlashGdnCpFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *gate, const aclTensor *beta,
    const aclTensor *aLog, const aclTensor *bias, const aclTensor *localCuSeqlens,
    const aclIntArray *preNumRanksByPart, const aclIntArray *postNumRanksByPart, const aclTensor *commContext,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch, const char *layout,
    double scale, bool useQkL2normInKernel, bool useGateInKernel, bool useBetaSigmoidInKernel,
    bool allowNegEigval, bool stateVFirst, bool disableRecompute, aclTensor *out,
    aclTensor *h0, aclTensor *akk, aclTensor *gCumsum, aclTensor *w, aclTensor *vNew, aclTensor *h,
    aclTensor *qHat, aclTensor *kHat, aclTensor *qRstd, aclTensor *kRstd, aclTensor *betaEff,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    CHECK_COND(q && k && v && gate && beta && commContext && out && workspaceSize && executor &&
               layout && preNumRanksByPart && postNumRanksByPart,
               ACLNN_ERR_PARAM_NULLPTR, "Missing FlashGdnCp required argument.");
    CHECK_COND(partitionLayout == 0 && frontNumSeqs == 0 && exchangeMode == 1 &&
               std::strcmp(layout, "BNSD") == 0,
               ACLNN_ERR_PARAM_INVALID, "The current FlashGdnCp kernel requires contiguous BNSD AllGather.");
    CHECK_COND(useQkL2normInKernel && !useGateInKernel && useBetaSigmoidInKernel &&
               !allowNegEigval && !stateVFirst && !disableRecompute,
               ACLNN_ERR_PARAM_INVALID, "The current kernel requires L2 and beta sigmoid with preprocessed gate.");
    (void)aLog;
    (void)bias;
    CHECK_COND(!h0 && !akk && !gCumsum && !w && !vNew && !h && !qHat && !kHat && !qRstd && !kRstd && !betaEff,
               ACLNN_ERR_PARAM_INVALID, "The current kernel supports inference outputs.");
    CHECK_COND(epoch > 0 && epoch <= std::numeric_limits<int32_t>::max() && std::isfinite(static_cast<float>(scale)),
               ACLNN_ERR_PARAM_INVALID, "Invalid epoch or scale.");
    CHECK_COND(q->GetViewShape().GetDimNum() == 4 && v->GetViewShape().GetDimNum() == 4,
               ACLNN_ERR_PARAM_INVALID, "q and v must have rank four.");
    const int64_t hk = q->GetViewShape().GetDim(1);
    const int64_t hv = v->GetViewShape().GetDim(1);
    const int64_t tokens = v->GetViewShape().GetDim(2);
    CHECK_COND(hk > 0 && hv >= hk && hv % hk == 0 && hv <= UINT32_MAX && tokens > 0 && tokens <= UINT32_MAX,
               ACLNN_ERR_PARAM_INVALID, "Invalid token or head counts.");
    CHECK_COND(HasShape(q, DataType::DT_BF16, {1, hk, tokens, 128}) &&
               HasShape(k, DataType::DT_BF16, {1, hk, tokens, 128}) &&
               HasShape(v, DataType::DT_BF16, {1, hv, tokens, 128}) &&
               HasShape(gate, DataType::DT_FLOAT, {1, hv, tokens}) &&
               HasShape(beta, DataType::DT_BF16, {1, hv, tokens}) &&
               HasShape(out, DataType::DT_BF16, {1, tokens, hv, 128}),
               ACLNN_ERR_PARAM_INVALID, "Invalid FlashGdnCp tensor layout, shape or dtype.");
    CHECK_COND(preNumRanksByPart->Size() == 1 && postNumRanksByPart->Size() == 1 &&
               commContext->GetViewShape().GetDimNum() == 1,
               ACLNN_ERR_PARAM_INVALID, "Invalid communication context shape.");
    const int64_t ranks = commContext->GetViewShape().GetDim(0) - 5;
    const int64_t pre = (*preNumRanksByPart)[0];
    const int64_t post = (*postNumRanksByPart)[0];
    if (localCuSeqlens) {
        const auto &shape = localCuSeqlens->GetViewShape();
        CHECK_COND(shape.GetDimNum() == 1 && shape.GetDim(0) >= 2 && shape.GetDim(0) <= tokens + 1 &&
                   tokens <= INT32_MAX && HasShape(localCuSeqlens, DataType::DT_INT32, {shape.GetDim(0)}),
                   ACLNN_ERR_PARAM_INVALID, "Invalid packed boundary tensor.");
    }
    CHECK_COND(ranks >= 2 && ranks <= INT32_MAX && pre >= 0 && pre < ranks && post >= 0 && post < ranks &&
               (localCuSeqlens || pre + post == ranks - 1) &&
               HasShape(commContext, DataType::DT_INT64, {5 + ranks}),
               ACLNN_ERR_PARAM_INVALID, "Invalid predecessor or successor count.");

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    const auto result = FlashGdnCp(q, k, v, gate, beta, commContext, localCuSeqlens, pre, post, epoch,
                                     static_cast<float>(scale), out, uniqueExecutor.get());
    if (result != ACLNN_SUCCESS) {
        return result;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFlashGdnCpFwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
