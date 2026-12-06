#include <algorithm>
#include <cstring>

#include "acl/acl_rt.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/gdn_cp_tiling_data.h"
#include "../op_kernel/gdn_cp_tiling_key.h"
#include "../op_kernel/arch35/gdn_cp_shmem_window.h"

namespace optiling {
namespace {
struct FlashGdnCpCompileInfo {};

ge::graphStatus ParseFlashGdnCp(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileFlashGdnCp(gert::TilingContext *context)
{
    const auto &q = context->GetInputShape(0)->GetStorageShape();
    const auto &v = context->GetInputShape(2)->GetStorageShape();
    const auto &comm = context->GetInputShape(5)->GetStorageShape();
    const auto *attrs = context->GetAttrs();
    const auto pre = *attrs->GetInt(0);
    const auto epoch = *attrs->GetInt(1);
    const auto scale = *attrs->GetFloat(2);
    const auto *cu = context->GetOptionalInputShape(6);
    const uint32_t segments = cu ? static_cast<uint32_t>(cu->GetStorageShape().GetDim(0) - 1) : 0;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t cores = platform.GetCoreNumAic();
    if (cores < 2) {
        int32_t device = -1;
        int64_t cube = 0;
        int64_t vector = 0;
        if (aclrtGetDevice(&device) == ACL_SUCCESS &&
            aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube) == ACL_SUCCESS &&
            aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector) == ACL_SUCCESS) {
            cores = static_cast<uint32_t>(std::min(cube, vector / 2));
        }
    }
    if (cores < 2) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t heads = static_cast<uint32_t>(v.GetDim(1));
    const uint32_t computeGroups = std::min(heads, cores - 1);
    FlashGdnCpTilingData tiling{heads, static_cast<uint32_t>(q.GetDim(1)),
        static_cast<uint32_t>(v.GetDim(2)), computeGroups, static_cast<uint32_t>(pre),
        static_cast<uint32_t>(comm.GetDim(0) - 5), static_cast<int32_t>(epoch), scale,
        static_cast<uint32_t>(*attrs->GetInt(3)), segments};
    auto *raw = context->GetRawTilingData();
    if (raw->GetCapacity() < sizeof(tiling)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    context->SetBlockDim(computeGroups + 1);
    context->SetTilingKey(GET_TPL_TILING_KEY(segments == 0));
    context->GetWorkspaceSizes(1)[0] =
        platform.GetLibApiWorkSpaceSize() + 2 * heads * FlashGdnCp::kMatrixElements * sizeof(float);
    return ge::GRAPH_SUCCESS;
}
}
IMPL_OP_OPTILING(FlashGdnCp).Tiling(TileFlashGdnCp).TilingParse<FlashGdnCpCompileInfo>(ParseFlashGdnCp);
}
