// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Test-only ATen adapter for the same session and kernel. The caller owns all inputs.
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern "C" int kda_forward(aclrtStream, int, uint32_t, uint32_t, uint8_t*, uint8_t*, uint8_t*,
                           uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*);

namespace {
at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                   const at::Tensor& gate, const at::Tensor& beta, const at::Tensor& alpha,
                   const at::Tensor& plan, int h, int n, int scan)
{
    const auto device = q.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && (h == 32 || h == 64 || h == 96)
                && n > 0 && n <= 16384 && scan >= 1 && scan != 5 && scan <= 6, "invalid CP launch");
    auto checked = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == device && t.is_contiguous() && t.sizes().equals(shape) &&
                    t.scalar_type() == dtype, "invalid CP tensor");
        return static_cast<uint8_t*>(t.data_ptr());
    };
    auto qptr = checked(q, at::kBFloat16, {1, h, n, 128});
    auto kptr = checked(k, at::kBFloat16, {1, h, n, 128});
    auto vptr = checked(v, at::kBFloat16, {1, h, n, 128});
    auto gptr = checked(gate, at::kBFloat16, {1, h, n, 128});
    auto bptr = checked(beta, at::kBFloat16, {1, h, n});
    auto aptr = checked(alpha, at::kFloat, {h});
    TORCH_CHECK(plan.dim() == 1 && plan.numel() > 323, "invalid session plan");
    auto mp = checked(plan, at::kInt, {plan.numel()});
    auto y = at::empty({1, n, h, 128}, q.options());
    const auto stream = c10_npu::getCurrentNPUStream(device.index()).stream();
    const auto rc = kda_forward(stream, h, 2, scan, qptr, kptr, vptr, gptr, bptr, aptr,
                                static_cast<uint8_t*>(y.data_ptr()), mp);
    TORCH_CHECK(rc == 0, "CP launch failed ", rc);
    return y;
}
}
PYBIND11_MODULE(kda_native, m)
{
    m.def("forward", &forward);
    // Reject accidental mixing of two sessions before initializing SHMEM.
    m.def("launch_address", [] { return reinterpret_cast<uintptr_t>(&kda_forward); });
}
