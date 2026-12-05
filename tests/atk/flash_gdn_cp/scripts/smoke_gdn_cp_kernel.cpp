#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "utils.h"
#define FLASH_GDN_CP_STANDALONE
#include "gdn_cp_dense.h"

extern "C" [[bisheng::core_ratio(1,2)]] __global__ __aicore__
void FlashGdnCpDense(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR arena,
                     GM_ADDR initial, GM_ADDR o, GM_ADDR finalScratch, FlashGdnCp::DenseLaunch p)
{
    FlashGdnCp::RunDense(q, k, v, g, beta, arena, initial, o, finalScratch, p);
}

namespace {
uint32_t valueHeads = 2;
uint32_t keyHeads = 1;
constexpr uint32_t kWidth = 128;
constexpr uint32_t kState = kWidth * kWidth;
constexpr float kScale = 0.125f;

void Check(int error, const char *operation)
{
    if (error != 0) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(error));
    }
}

#define CHECK(expr) Check((expr), #expr)

uint16_t Round(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float Widen(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t Q(uint32_t t, uint32_t d)
{
    return Round(d < 5 ? 0.1f * static_cast<float>(1 + (5 * t + 3 * d) % 7) : 0.0f);
}

uint16_t K(uint32_t t, uint32_t d)
{
    return Round(d < 5 ? 0.12f * static_cast<float>(1 + (7 * t + 2 * d) % 9) : 0.0f);
}

uint16_t V(uint32_t t, uint32_t h, uint32_t d)
{
    return Round(d < 7 ? 0.017f * static_cast<float>(static_cast<int>((3 * t + 5 * d + 7 * h) % 23) - 11)
                       : 0.0f);
}

float G(uint32_t t, uint32_t h)
{
    return -0.013f * static_cast<float>(1 + (t + h) % 5);
}

uint16_t Beta(uint32_t t, uint32_t h)
{
    return Round(0.14f * static_cast<float>(static_cast<int>((t + 3 * h) % 13) - 6));
}

std::vector<double> Normalized(uint32_t t, uint16_t (*get)(uint32_t, uint32_t))
{
    std::vector<double> vector(kWidth);
    double ss = 1e-6;
    for (uint32_t d = 0; d < kWidth; ++d) {
        vector[d] = Widen(get(t, d));
        ss += vector[d] * vector[d];
    }
    const double rstd = 1.0 / std::sqrt(ss);
    for (auto &value : vector) {
        value = Widen(Round(value * rstd));
    }
    return vector;
}

void Golden(uint32_t rank, uint32_t tokens, std::vector<double> &initial, std::vector<double> &output)
{
    for (uint32_t h = 0; h < valueHeads; ++h) {
        std::vector<double> state(kState, 0.0);
        for (uint32_t t = 0; t < (rank + 1) * tokens; ++t) {
            if (t == rank * tokens) {
                std::copy(state.begin(), state.end(), initial.begin() + h * kState);
            }
            const auto q = Normalized(t, Q);
            const auto k = Normalized(t, K);
            const double d = std::exp(G(t, h));
            const double b = 1.0 / (1.0 + std::exp(-Widen(Beta(t, h))));
            for (uint32_t col = 0; col < kWidth; ++col) {
                double projected = 0;
                for (uint32_t row = 0; row < kWidth; ++row) {
                    auto &s = state[row * kWidth + col];
                    s *= d;
                    projected += k[row] * s;
                }
                const auto residual = b * (Widen(V(t, h, col)) - projected);
                double out = 0;
                for (uint32_t row = 0; row < kWidth; ++row) {
                    auto &s = state[row * kWidth + col];
                    s += k[row] * residual;
                    out += q[row] * s;
                }
                if (t >= rank * tokens) {
                    output[((t - rank * tokens) * valueHeads + h) * kWidth + col] = kScale * out;
                }
            }
        }
    }
}

template <typename T>
uint8_t *Upload(const std::vector<T> &values)
{
    const auto size = values.size() * sizeof(T);
    void *device = nullptr;
    CHECK(aclrtMalloc(&device, size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(device, size, values.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    return static_cast<uint8_t *>(device);
}

template <typename T>
void Download(std::vector<T> &values, const uint8_t *device)
{
    const auto size = values.size() * sizeof(T);
    CHECK(aclrtMemcpy(values.data(), size, device, size, ACL_MEMCPY_DEVICE_TO_HOST));
}
}

int main(int argc, char **argv)
{
    try {
        if (argc != 6 && argc != 8) {
            throw std::runtime_error("usage: ranks rank device tcp://ip:port local_tokens [key_heads value_heads]");
        }
        const uint32_t ranks = std::stoul(argv[1]);
        const uint32_t rank = std::stoul(argv[2]);
        const int device = std::stoi(argv[3]);
        const uint32_t tokens = std::stoul(argv[5]);
        const bool benchmark = argc == 8;
        if (benchmark) {
            keyHeads = std::stoul(argv[6]);
            valueHeads = std::stoul(argv[7]);
        }
        if (ranks < 2 || rank >= ranks || tokens == 0) {
            throw std::runtime_error("invalid shape or rank");
        }
        if (keyHeads == 0 || valueHeads < keyHeads || valueHeads % keyHeads != 0) {
            throw std::runtime_error("invalid heads");
        }
        const uint32_t computeGroups = std::min(valueHeads, 16U);
        CHECK(aclInit(nullptr));
        CHECK(aclrtSetDevice(device));
        aclshmemx_init_attr_t attr{};
        aclshmemx_uniqueid_t uid{};
        test_set_attr(rank, ranks, 64 * 1024 * 1024, argv[4], uid, &attr);
        CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr));
        aclrtStream stream = nullptr;
        CHECK(aclrtCreateStream(&stream));
        const FlashGdnCp::ShmemWindow layout{ranks, 1, valueHeads};
        const uint64_t bytes = layout.Bytes() + 3 * valueHeads * FlashGdnCp::kSignalStride;
        auto arena = static_cast<uint8_t *>(aclshmem_malloc(bytes));
        if (arena == nullptr) {
            throw std::runtime_error("SHMEM allocation failed");
        }
        CHECK(aclrtMemset(arena, bytes, 0, bytes));
        std::vector<uint16_t> q(keyHeads * tokens * kWidth);
        std::vector<uint16_t> k(q.size());
        std::vector<uint16_t> v(valueHeads * tokens * kWidth);
        std::vector<uint16_t> beta(valueHeads * tokens);
        std::vector<float> g(beta.size());
        for (uint32_t i = 0; i < tokens; ++i) {
            const uint32_t t = rank * tokens + i;
            for (uint32_t h = 0; h < valueHeads; ++h) {
                beta[h * tokens + i] = Beta(t, h);
                g[h * tokens + i] = G(t, h);
                for (uint32_t d = 0; d < kWidth; ++d) {
                    v[(h * tokens + i) * kWidth + d] = V(t, h, d);
                }
            }
            for (uint32_t h = 0; h < keyHeads; ++h) {
                for (uint32_t d = 0; d < kWidth; ++d) {
                    q[(h * tokens + i) * kWidth + d] = Q(t + h, d);
                    k[(h * tokens + i) * kWidth + d] = K(t + h, d);
                }
            }
        }
        std::vector<float> initial(valueHeads * kState, 0.0f);
        std::vector<uint16_t> output(v.size(), 0);
        auto qDev = Upload(q);
        auto kDev = Upload(k);
        auto vDev = Upload(v);
        auto gDev = Upload(g);
        auto betaDev = Upload(beta);
        auto initialDev = Upload(initial);
        auto outputDev = Upload(output);
        auto finalDev = Upload(initial);
        std::vector<double> expectedInitial(benchmark ? 0 : initial.size());
        std::vector<double> expectedOutput(benchmark ? 0 : output.size());
        if (!benchmark) {
            Golden(rank, tokens, expectedInitial, expectedOutput);
        }
        aclshmem_barrier_all();
        double stateError = 0;
        double outputError = 0;
        uint32_t nonFinite = 0;
        for (int32_t generation = 1; generation <= (benchmark ? 1 : 2); ++generation) {
            const FlashGdnCp::DenseLaunch params{valueHeads, keyHeads, tokens, computeGroups, rank, ranks, generation,
                                                 kScale, layout.Bytes()};
            std::cout << "rank " << rank << " launch generation " << generation << std::endl;
            FlashGdnCpDense<<<computeGroups + 1, nullptr, stream>>>(qDev, kDev, vDev, gDev, betaDev, arena,
                                                          initialDev, outputDev, finalDev, params);
            CHECK(aclrtSynchronizeStream(stream));
            if (benchmark) {
                break;
            }
            Download(initial, initialDev);
            Download(output, outputDev);
            for (uint32_t i = 0; i < initial.size(); ++i) {
                nonFinite += !std::isfinite(initial[i]);
                stateError = std::max(stateError, std::abs(expectedInitial[i] - initial[i]));
            }
            for (uint32_t i = 0; i < output.size(); ++i) {
                nonFinite += !std::isfinite(Widen(output[i]));
                outputError = std::max(outputError, std::abs(expectedOutput[i] - Widen(output[i])));
            }
        }
        aclshmem_barrier_all();
        std::cout << "rank " << rank << " H0_max_abs=" << stateError << " out_max_abs=" << outputError
                  << " non_finite=" << nonFinite << std::endl;
        for (auto addr : {qDev, kDev, vDev, gDev, betaDev, initialDev, outputDev, finalDev}) {
            CHECK(aclrtFree(addr));
        }
        aclshmem_free(arena);
        CHECK(aclrtDestroyStream(stream));
        CHECK(aclshmem_finalize());
        CHECK(aclrtResetDevice(device));
        CHECK(aclFinalize());
        return stateError < 1e-5 && outputError < 0.004 && nonFinite == 0 ? 0 : 2;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
