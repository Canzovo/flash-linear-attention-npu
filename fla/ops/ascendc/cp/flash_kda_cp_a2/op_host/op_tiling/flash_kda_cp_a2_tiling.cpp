// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/flash_kda_cp_a2_tiling.h"
#include "../../op_kernel/flash_kda_cp_a2_tiling_key.h"
#include "../../op_kernel/shmem/forward_window.h"

namespace optiling {
namespace {
bool Matches(const gert::StorageShape* shape, std::initializer_list<int64_t> expected, bool origin = false)
{
    if (!shape) {
        return false;
    }
    const auto& dims = origin ? shape->GetOriginShape() : shape->GetStorageShape();
    if (dims.GetDimNum() != expected.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dim : expected) {
        if (dims.GetDim(index++) != dim) {
            return false;
        }
    }
    return true;
}

bool GatherStrides(const gert::TilingContext* context, size_t index, size_t headAxis, size_t tokenAxis,
                   uint64_t* canonical)
{
    const auto& shape = context->GetInputShape(index)->GetOriginShape();
    const auto* strides = context->GetInputStride(index);
    const auto dims = shape.GetDimNum();
    const bool explicitStrides = strides != nullptr && strides->GetDimNum() != 0;
    if (explicitStrides && strides->GetDimNum() != dims) {
        return false;
    }
    struct Axis { uint64_t stride; uint64_t dim; };
    Axis axes[4];
    uint64_t dense = 1;
    for (size_t axis = dims; axis > 0; --axis) {
        const auto i = axis - 1;
        const auto stride = explicitStrides ? strides->GetStride(i) : static_cast<int64_t>(dense);
        const auto dim = shape.GetDim(i);
        if (stride <= 0 || dim <= 0 || dense > uint64_t{std::numeric_limits<int64_t>::max()} / dim) {
            return false;
        }
        axes[i] = {static_cast<uint64_t>(stride), static_cast<uint64_t>(dim)};
        dense *= static_cast<uint64_t>(dim);
    }
    canonical[0] = axes[headAxis].stride;
    canonical[1] = axes[tokenAxis].stride;
    canonical[2] = index == 5 ? 1 : axes[dims - 1].stride;
    std::sort(axes, axes + dims, [](const Axis& a, const Axis& b) { return a.stride < b.stride; });
    uint64_t span = 1;
    constexpr uint64_t maximum = std::numeric_limits<int64_t>::max() / sizeof(float);
    for (size_t i = 0; i < dims; ++i) {
        const auto& axis = axes[i];
        if ((axis.dim > 1 && axis.stride < span) || (axis.dim - 1) > (maximum - span) / axis.stride) {
            return false;
        }
        span += (axis.dim - 1) * axis.stride;
    }
    return true;
}

ge::graphStatus TileKcpShmem(gert::TilingContext* context)
{
    using namespace KcpShmem;
    const auto* q = context->GetInputShape(1);
    const auto* gate = context->GetInputDesc(4);
    const auto* beta = context->GetInputDesc(5);
    const auto* bounds = context->GetInputShape(8);
    const auto* comm = context->GetInputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* td = context->GetTilingData<FlashKdaCpA2Tiling>();
    if (!q || !gate || !beta || !bounds || !comm || !attrs || !td ||
        bounds->GetStorageShape().GetDimNum() != 1 || comm->GetOriginShape().GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }

    const auto* saveFinal = attrs->GetAttrPointer<bool>(0);
    const auto* epoch = attrs->GetAttrPointer<int64_t>(1);
    const auto* scale = attrs->GetAttrPointer<float>(2);
    const auto* lowerBound = attrs->GetAttrPointer<float>(3);
    const auto* layout = attrs->GetAttrPointer<int64_t>(4);
    const auto* pre = attrs->GetAttrPointer<int64_t>(5);
    const auto* post = attrs->GetAttrPointer<int64_t>(6);
    const auto* exchange = attrs->GetAttrPointer<int64_t>(7);
    const auto* saveTraining = attrs->GetAttrPointer<bool>(8);
    const auto* disableRecompute = attrs->GetAttrPointer<bool>(9);
    const auto* savedChunks = attrs->GetAttrPointer<int64_t>(10);
    const auto* features = attrs->GetAttrPointer<int64_t>(11);
    const auto* alpha = context->GetOptionalInputShape(6);
    const int64_t world = comm->GetOriginShape().GetDim(0) - kForwardWindowHeader;
    if (world < 2 || world > 128 ||
        !saveFinal || !epoch || *epoch < 1 || *epoch > kMaxHostEpoch ||
        !scale || !std::isfinite(*scale) || !lowerBound || !(*lowerBound >= -5.0f && *lowerBound <= 0.0f) || !features ||
        !layout || *layout < 0 || *layout > 3 || !pre || !post || !exchange ||
        !saveTraining || !disableRecompute || !savedChunks ||
        *pre < 0 || *pre >= world || *post < 0 || *post >= world ||
        *exchange < kExchangeNone || *exchange > kExchangeRelayProxy ||
        (*exchange == kExchangeNone && (*pre != 0 || *post != 0))) {
        return ge::GRAPH_FAILED;
    }
    const bool packed = *layout >= 2;
    const bool tokenMajor = *layout == 1 || *layout == 2;
    const size_t headAxis = (packed ? 0 : 1) + (tokenMajor ? 1 : 0);
    const size_t tokenAxis = (packed ? 0 : 1) + (tokenMajor ? 0 : 1);
    const auto& qShape = q->GetOriginShape();
    if (qShape.GetDimNum() != (packed ? 3 : 4)) {
        return ge::GRAPH_FAILED;
    }
    const auto* v = context->GetInputShape(3);
    if (!v || v->GetOriginShape().GetDimNum() != qShape.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    const int64_t keyHeads = qShape.GetDim(headAxis);
    const int64_t heads = v->GetOriginShape().GetDim(headAxis);
    const int64_t tokens = qShape.GetDim(tokenAxis);
    const int64_t segments = bounds->GetStorageShape().GetDim(0) - 1;
    if (heads < 1 || heads > 128 || keyHeads < 1 || heads != keyHeads || segments < 1 || segments > tokens ||
        tokens > std::numeric_limits<int32_t>::max() ||
        segments > std::numeric_limits<uint32_t>::max() / heads) {
        return ge::GRAPH_FAILED;
    }
    const int64_t first = tokenMajor ? tokens : heads;
    const int64_t second = tokenMajor ? heads : tokens;
    for (size_t input = 1; input <= 4; ++input) {
        const auto* shape = context->GetInputShape(input);
        const int64_t inputHeads = input <= 2 ? keyHeads : heads;
        const int64_t dim0 = tokenMajor ? tokens : inputHeads;
        const int64_t dim1 = tokenMajor ? inputHeads : tokens;
        if (!(packed ? Matches(shape, {dim0, dim1, 128}, true) :
                        Matches(shape, {1, dim0, dim1, 128}, true))) {
            return ge::GRAPH_FAILED;
        }
    }

    const auto* bias = context->GetOptionalInputShape(7);
    const auto* betaShape = context->GetInputShape(5);
    const auto* outShape = context->GetOutputShape(0);
    if (!(packed ? Matches(betaShape, {first, second}, true) : Matches(betaShape, {1, first, second}, true)) ||
        (alpha && !Matches(alpha, {heads})) ||
        (bias && !Matches(bias, {heads, 128})) ||
        !(packed ? Matches(outShape, {tokens, heads, 128}) : Matches(outShape, {1, tokens, heads, 128})) ||
        (*saveFinal && !Matches(context->GetOutputShape(1), {segments, heads, 128, 128}))) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto arch = platform.GetCurNpuArch();
    const bool arch22 = arch == NpuArch::DAV_2201;
    if (*saveTraining) {
        if (
            !Matches(context->GetOutputShape(2), {1, heads, 128, 128}) ||
            !Matches(context->GetOutputShape(3), {1, heads, tokens, 32}) ||
            !Matches(context->GetOutputShape(4), {1, heads, tokens, 32}) ||
            ((*features & 4) && !Matches(context->GetOutputShape(11), {1, keyHeads, tokens, 128})) ||
            ((*features & 4) && !Matches(context->GetOutputShape(12), {1, keyHeads, tokens, 128})) ||
            ((*features & 4) && !Matches(context->GetOutputShape(13), {1, keyHeads, tokens})) ||
            ((*features & 4) && !Matches(context->GetOutputShape(14), {1, keyHeads, tokens})) ||
            ((*features & 16) && !Matches(context->GetOutputShape(15), {1, heads, tokens}))) {
            return ge::GRAPH_FAILED;
        }
    }
    if (*savedChunks != 0) {
        if ( *savedChunks < (tokens + 31) / 32 ||
            *savedChunks > (tokens + 31 * segments) / 32 || *savedChunks > tokens ||
            !Matches(context->GetOutputShape(10), {*savedChunks, heads, 128, 128})) {
            return ge::GRAPH_FAILED;
        }
    } else if (*disableRecompute) {
        return ge::GRAPH_FAILED;
    }
    if (*disableRecompute) {
        if (!*saveTraining) return ge::GRAPH_FAILED;
        for (size_t output = 5; output <= 9; ++output) {
            if (!Matches(context->GetOutputShape(output), {1, heads, tokens, 128})) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    // Native v2 H relay. Only exposed on the validated aligned BF16 route.
    if (!arch22 || *layout != 0 || tokens % 64 || *features != (4 | 8 | 16 | 64) ||
        !alpha || bias || (*exchange != kExchangeRelayV2 && *exchange != kExchangeRelayProxy) || *saveFinal || *saveTraining ||
        *savedChunks || *disableRecompute || gate->GetDataType() != ge::DT_BF16 ||
        beta->GetDataType() != ge::DT_BF16 || (*pre + *post >= world && segments == 1)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t cores = platform.GetCoreNumAic();
    // Slot routing must not depend on a rank-local core count.
    const uint32_t proxy = *exchange == kExchangeRelayProxy;
    const uint32_t workers = std::min(static_cast<uint32_t>(heads), kRelayGroups - proxy);
    const uint32_t blocks = workers + proxy;
    if (cores < blocks) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t controlWorker = workers;
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!workers || !workspace || context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    *td = {static_cast<uint32_t>(tokens), static_cast<uint32_t>(world), static_cast<uint32_t>(segments),
           static_cast<uint32_t>(heads), workers, controlWorker, static_cast<uint32_t>(*epoch), static_cast<uint32_t>(*features), bias != nullptr,
           *saveFinal, 0, static_cast<uint32_t>(*pre), static_cast<uint32_t>(*post),
           static_cast<uint32_t>(*exchange), *scale, *lowerBound, *saveTraining, *disableRecompute,
           static_cast<uint32_t>(*savedChunks), {}, 0};
    for (size_t input = 1; input <= 5; ++input) {
        auto* strides = td->inputStrides[input - 1];
        if (!GatherStrides(context, input, headAxis, tokenAxis, strides)) {
            return ge::GRAPH_FAILED;
        }
        const uint64_t width = input == 5 ? 1 : 128;
        td->useInputStrides |= strides[0] != uint64_t{td->tokens} * width || strides[1] != width || strides[2] != 1;
    }
    td->systemWorkspace = arch22 ? platform.GetLibApiWorkSpaceSize() : 0;
    if (td->useInputStrides) return ge::GRAPH_FAILED;
    workspace[0] = td->systemWorkspace + uint64_t{workers} * kOwnerGroupsBytes;
    context->SetBlockDim(blocks);
    context->SetTilingKey(GET_TPL_TILING_KEY(64, static_cast<uint32_t>(*exchange)));
    context->GetRawTilingData()->SetDataSize(sizeof(*td));
    return ge::GRAPH_SUCCESS;
}
} // namespace
IMPL_OP_OPTILING(FlashKdaCpA2).Tiling(TileKcpShmem);
} // namespace optiling
