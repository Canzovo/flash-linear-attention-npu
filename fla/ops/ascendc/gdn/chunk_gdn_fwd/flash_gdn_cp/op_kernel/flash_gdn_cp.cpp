#include "kernel_operator.h"
#include "gdn_cp_tiling_key.h"
#include "gdn_cp_tiling_data.h"
#include "arch35/gdn_cp_dense.h"

template <bool DENSE_ALL_GATHER>
__global__ __aicore__ void flash_gdn_cp(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR beta,
                                          GM_ADDR context, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FlashGdnCpTilingData);
    auto data = reinterpret_cast<__gm__ const FlashGdnCpTilingData *>(tiling);
    auto comm = reinterpret_cast<__gm__ const int64_t *>(context);
    const int64_t mode = comm[0];
    const bool scan = mode == 2 || mode == 4;
    const auto dense = FlashGdnCp::DenseHeadWindow(data->ranks, data->valueHeads);
    const auto scanLayout = FlashGdnCp::ScanHeadWindow(data->ranks, data->valueHeads);
    const uint64_t flagsOffset = scan ? scanLayout.Bytes() : dense.Bytes();
    const uint64_t required = scan ? FlashGdnCp::ScanWindowBytes(data->ranks, data->valueHeads) :
                                     FlashGdnCp::DenseWindowBytes(data->ranks, data->valueHeads);
    const FlashGdnCp::DenseLaunch p{data->valueHeads, data->keyHeads, data->tokens, data->computeGroups,
                                  data->rank, data->ranks, data->generation, data->scale, flagsOffset,
                                  context + 5 * sizeof(int64_t), mode == 3 || mode == 4};
    if (mode < 1 || mode > 4 || comm[1] != p.rank || comm[2] == 0 || comm[4] != p.valueHeads ||
        comm[3] < static_cast<int64_t>(required)) {
        return;
    }
    GM_ADDR arena = reinterpret_cast<GM_ADDR>(comm[2]);
    GM_ADDR initial = AscendC::GetUserWorkspace(workspace);
    GM_ADDR finalScratch = initial + p.valueHeads * FlashGdnCp::kMatrixElements * sizeof(float);
    if (scan) {
        FlashGdnCp::RunDense<true>(q, k, v, gate, beta, arena, initial, out, finalScratch, p);
    } else {
        FlashGdnCp::RunDense<false>(q, k, v, gate, beta, arena, initial, out, finalScratch, p);
    }
}
