// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>
#include "acl/acl.h"
#include "../op_kernel/state_channel.h"

using namespace FlashKdaCp;
constexpr int ROUNDS = 8;
constexpr uint32_t PAYLOAD = 2 * STATE_BYTES;
constexpr uint32_t SLOT = PAYLOAD + 2 * LINE_BYTES;
constexpr uint32_t SLOTS = 2;

__global__ __aicore__ void Probe(GM_ADDR arena, GM_ADDR src, GM_ADDR history, int32_t ticket)
{
    AscendC::TPipe pipe;
    if ASCEND_IS_AIV {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        const int rank = aclshmem_my_pe();
        const int size = aclshmem_n_pes();
        const int next = (rank + 1) % size;
        const int prev = (rank + size - 1) % size;
        StateChannel slot(arena + ((ticket - 1) % SLOTS) * SLOT, PAYLOAD);
        if (ticket > SLOTS && !slot.Wait(slot.ack, ticket - SLOTS)) {
            return;
        }
        slot.Send(src, PAYLOAD, next, ticket);
        if (!slot.Wait(slot.ready, ticket)) {
            return;
        }
        // Take a private snapshot before Ack. The host checks every word after all launches.
        aclshmem_putmem_nbi(history, slot.data, PAYLOAD, rank);
        aclshmem_quiet();
        slot.Release(prev, ticket);
        if (ticket > ROUNDS - SLOTS && !slot.Wait(slot.ack, ticket)) {
            return;
        }
    }
}

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, int(rc)); return 1; } } while (0)

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::fprintf(stderr, "usage: transport rank world device tcp://host:port\n");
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
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    aclshmemx_uniqueid_t uid = ACLSHMEM_UNIQUEID_INITIALIZER;
    uid.my_pe = attr.my_pe = rank;
    uid.n_pes = attr.n_pes = size;
    attr.comm_args = &uid;
    std::strcpy(attr.ip_port, argv[4]);
    attr.local_mem_size = 32ULL << 20;
    attr.option_attr = {int((1 << 16) + sizeof(attr)), ACLSHMEM_DATA_OP_MTE, 30, 30, 30};
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr));
    constexpr size_t batch = ROUNDS * PAYLOAD;
    auto* arena = static_cast<uint8_t*>(aclshmem_calloc(1, SLOTS * SLOT + 2 * batch));
    if (!arena) {
        return 3;
    }
    auto* src = arena + SLOTS * SLOT;
    auto* history = src + batch;
    std::vector<float> words(batch / sizeof(float));
    for (size_t i = 0; i < words.size(); ++i) {
        words[i] = float(i + 1) * ((rank & 1) ? -1.f : 1.f) + float(rank * 1024);
    }
    CHECK(aclrtMemcpy(src, batch, words.data(), batch, ACL_MEMCPY_HOST_TO_DEVICE));
    for (int i = 0; i < ROUNDS; ++i) {
        if (rank == i % size) {
            usleep(20000);
        }
        Probe<<<1, nullptr, stream>>>(arena, src + i * PAYLOAD, history + i * PAYLOAD, i + 1);
    }
    CHECK(aclrtSynchronizeStreamWithTimeout(stream, 30000));
    CHECK(aclrtMemcpy(words.data(), batch, history, batch, ACL_MEMCPY_DEVICE_TO_HOST));
    const int prev = (rank + size - 1) % size;
    int errors = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        const float expected = float(i + 1) * ((prev & 1) ? -1.f : 1.f) + float(prev * 1024);
        if (words[i] != expected && ++errors == 1) {
            std::fprintf(stderr, "pe=%d word=%zu got=%g expected=%g\n", rank, i, words[i], expected);
        }
    }
    int32_t ack = 0;
    for (int i = 0; i < SLOTS; ++i) {
        CHECK(aclrtMemcpy(&ack, sizeof(ack), arena + i * SLOT + PAYLOAD + LINE_BYTES,
                          sizeof(ack), ACL_MEMCPY_DEVICE_TO_HOST));
        errors += ack != ROUNDS - SLOTS + 1 + i;
    }
    aclshmem_free(arena);
    CHECK(aclshmem_finalize());
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    std::printf("transport pe=%d size=%d rounds=%d errors=%d\n", rank, size, ROUNDS, errors);
    return errors != 0;
}
