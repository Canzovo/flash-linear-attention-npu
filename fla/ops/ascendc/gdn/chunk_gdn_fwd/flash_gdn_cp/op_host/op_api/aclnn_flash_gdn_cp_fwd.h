#ifndef ACLNN_FLASH_GDN_CP_FWD_H
#define ACLNN_FLASH_GDN_CP_FWD_H
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnCpFwdGetWorkspaceSize(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *gate, const aclTensor *beta,
    const aclTensor *aLog, const aclTensor *bias, const aclTensor *localCuSeqlens,
    const aclIntArray *preNumRanksByPart, const aclIntArray *postNumRanksByPart, const aclTensor *commContext,
    int64_t partitionLayout, int64_t frontNumSeqs, int64_t exchangeMode, int64_t epoch, const char *layout,
    double scale, bool useQkL2normInKernel, bool useGateInKernel, bool useBetaSigmoidInKernel,
    bool allowNegEigval, bool stateVFirst, bool disableRecompute, aclTensor *out,
    aclTensor *h0, aclTensor *akk, aclTensor *gCumsum, aclTensor *w, aclTensor *vNew, aclTensor *h,
    aclTensor *qHat, aclTensor *kHat, aclTensor *qRstd, aclTensor *kRstd, aclTensor *betaEff,
    uint64_t *workspaceSize, aclOpExecutor **executor);
__attribute__((visibility("default"))) aclnnStatus aclnnFlashGdnCpFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
