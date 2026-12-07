#include "kernel_operator.h"
#include "gdn_cp_tiling_key.h"
#include "gdn_cp_tiling_data.h"
#include "arch35/gdn_cp_dense.h"

template <bool DENSE_ALL_GATHER>
__global__ __aicore__ void flash_gdn_cp(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate, GM_ADDR beta,
                                          GM_ADDR context, GM_ADDR cu, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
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
    const uint32_t rank = static_cast<uint32_t>(comm[1]);
    if (comm[1] < 0 || rank >= data->ranks || data->pre > rank || data->post >= data->ranks - rank ||
        (DENSE_ALL_GATHER && rank != data->pre)) {
        return;
    }
    const FlashGdnCp::DenseLaunch p{data->valueHeads, data->keyHeads, data->tokens, data->computeGroups,
                                  rank, data->ranks, data->generation, data->scale, flagsOffset,
                                  context + 5 * sizeof(int64_t), mode == 3 || mode == 4,
                                  data->pre, data->post, data->segments > 1 ? 0U : data->pre};
    if (mode < 1 || mode > 4 || comm[2] == 0 || comm[4] != p.valueHeads ||
        comm[3] < static_cast<int64_t>(required)) {
        return;
    }
    GM_ADDR arena = reinterpret_cast<GM_ADDR>(comm[2]);
    GM_ADDR initial = AscendC::GetUserWorkspace(workspace);
    GM_ADDR finalScratch = initial + p.valueHeads * FlashGdnCp::kMatrixElements * sizeof(float);
    if (scan) {
        FlashGdnCp::RunDense<true, !DENSE_ALL_GATHER>(q, k, v, gate, beta, arena, initial, out, finalScratch, p, cu, data->segments);
    } else if (data->computeGroups + 1 == data->valueHeads) {
        // The launched block dimension includes the former communication group.
        auto shared = p;
        shared.computeGroups = data->valueHeads;
        FlashGdnCp::RunDense<false, !DENSE_ALL_GATHER, true>(
            q, k, v, gate, beta, arena, initial, out, finalScratch, shared, cu, data->segments);
    } else {
        FlashGdnCp::RunDense<false, !DENSE_ALL_GATHER>(q, k, v, gate, beta, arena, initial, out, finalScratch, p, cu, data->segments);
    }
}
