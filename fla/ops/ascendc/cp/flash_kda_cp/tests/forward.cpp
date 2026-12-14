// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include "acl/acl.h"
#include "../op_kernel/flash_kda_cp_tiling_key.h"
#include "../op_kernel/flash_kda_cp.h"

using namespace FlashKdaCp;
#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, int(rc)); return 1; } } while (0)

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "usage: forward rank world device tcp://host:port\n");
        return 2;
    }
    const int rank = std::atoi(argv[1]);
    const int size = std::atoi(argv[2]);
    const int device = std::atoi(argv[3]);
    aclshmemx_init_attr_t attr{};
    if (rank < 0 || rank >= size || size < 2 || size > 128 || device < 0 ||
        std::strlen(argv[4]) >= sizeof(attr.ip_port)) {
        return 2;
    }
    std::ifstream in("input" + std::to_string(rank), std::ios::binary);
    View view{};
    in.read(reinterpret_cast<char*>(&view), sizeof(view));
    if (!in || view.tokens < 1 || view.tokens > 16384 || view.heads < 1 || view.heads > 128 ||
        view.segments < 1 || view.segments > MAX_SEGMENTS) {
        return 4;
    }
    int next = 0;
    for (int i = 0; i < view.segments; ++i) {
        const auto& seg = view.parts[i];
        if (seg.start != next || seg.stop <= seg.start || seg.stop > view.tokens ||
            seg.part < 0 || seg.part > 1 || seg.from < -1 || seg.from >= size || seg.to < -1 ||
            seg.to >= size || (seg.from == rank && i == 0)) {
            return 5;
        }
        next = seg.stop;
    }
    if (next != view.tokens) {
        return 6;
    }
    const size_t outputBytes = view.tokens * view.heads * K * 2;
    const size_t inputBytes = outputBytes * 4 + ((view.tokens * view.heads * 2 + 31) / 32) * 32 + view.heads * 4;
    std::vector<uint8_t> data(inputBytes);
    in.read(reinterpret_cast<char*>(data.data()), data.size());
    uint32_t mode = 0;
    in.read(reinterpret_cast<char*>(&mode), sizeof(mode));
    if (!in || mode > 2 || in.peek() != std::ifstream::traits_type::eof()) {
        return 7;
    }
    const auto key = GET_TPL_TILING_KEY(mode, 0, 0);
    if (key != GET_TPL_TILING_KEY(TEST_GATE, 0, 0)) {
        std::fprintf(stderr, "input gate mode does not match the compiled specialization\n");
        return 7;
    }
    std::printf("gate=%u key=%llu\n", mode, static_cast<unsigned long long>(key));
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    uid.my_pe = attr.my_pe = rank;
    uid.n_pes = attr.n_pes = size;
    attr.comm_args = &uid;
    std::strcpy(attr.ip_port, argv[4]);
    attr.local_mem_size = 64ULL << 20;
    attr.option_attr = {int((1 << 16) + sizeof(attr)), ACLSHMEM_DATA_OP_MTE, 30, 30, 30};
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr));
    static_assert(TEST_GROUPS > 0 && TEST_GROUPS <= MAX_GROUPS);
    const int groups = view.heads < TEST_GROUPS ? view.heads : TEST_GROUPS;
    auto* arena = static_cast<uint8_t*>(aclshmem_calloc(1, groups * GROUP_BYTES));
    if (!arena) {
        return 8;
    }
    const size_t statesBytes = static_cast<size_t>(view.segments) * view.heads * STATE_BYTES;
    void* storage = nullptr;
    CHECK(aclrtMalloc(&storage, inputBytes + outputBytes + 2 * statesBytes + sizeof(View) + 64, ACL_MEM_MALLOC_HUGE_FIRST));
    auto* output = static_cast<uint8_t*>(storage);
    auto* input = output + outputBytes;
    auto* entries = input + ((inputBytes + 63) / 64) * 64;
    auto* tails = entries + statesBytes;
    auto* meta = tails + statesBytes;
    CHECK(aclrtMemcpy(input, inputBytes, data.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(meta, sizeof(View), &view, sizeof(View), ACL_MEMCPY_HOST_TO_DEVICE));
    const auto ffts = util_get_ffts_config();
    for (int epoch = 1; epoch <= 3; ++epoch) {
        KdaC0<TEST_GATE><<<groups, nullptr, stream>>>(ffts, arena, input, input + outputBytes,
            input + 2 * outputBytes, input + 3 * outputBytes, input + 4 * outputBytes,
            input + inputBytes - view.heads * 4, output, meta, entries, tails, epoch, groups);
    }
    CHECK(aclrtSynchronizeStreamWithTimeout(stream, 30000));
    int errors[2] = {};
    for (int group = 0; group < groups; ++group) {
        for (int lane = 0; lane < 2; ++lane) {
            int code = 0;
            auto* word = arena + group * GROUP_BYTES + ARENA + lane * LINE_BYTES;
            CHECK(aclrtMemcpy(&code, sizeof(code), word, sizeof(code), ACL_MEMCPY_DEVICE_TO_HOST));
            errors[lane] |= code;
        }
    }
    std::ofstream out("output" + std::to_string(rank), std::ios::binary);
    CHECK(aclrtMemcpy(data.data(), outputBytes, output, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    out.write(reinterpret_cast<char*>(data.data()), outputBytes);
    data.resize(2 * statesBytes);
    CHECK(aclrtMemcpy(data.data(), data.size(), entries, data.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    out.write(reinterpret_cast<char*>(data.data()), data.size());
    out.close();
    CHECK(aclrtFree(storage));
    aclshmem_free(arena);
    CHECK(aclshmem_finalize());
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    std::printf("forward pe=%d errors=%d,%d\n", rank, errors[0], errors[1]);
    return !out || errors[0] || errors[1];
}
