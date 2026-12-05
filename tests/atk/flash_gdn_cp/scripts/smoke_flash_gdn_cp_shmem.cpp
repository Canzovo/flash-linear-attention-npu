#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"
#include "utils.h"
#include "gdn_cp_shmem_exchange.h"

using FlashGdnCp::kRecordBytes;
using FlashGdnCp::ShmemMailbox;
using FlashGdnCp::ShmemWindow;

#define CHECK(result) do { if (const int error = (result); error != 0) { \
    std::cerr << #result << " failed: " << error << std::endl; return 1; } } while (0)

extern "C" [[bisheng::core_ratio(0,1)]] __global__ __aicore__
void FlashGdnCpMailboxSmoke(GM_ADDR arena, GM_ADDR verdict, uint32_t rank, uint32_t size,
                            uint32_t generation)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    const uint32_t peer = (rank + 1) % size;
    const uint32_t source = (rank + size - 1) % size;
    ShmemMailbox mailbox(arena, ShmemWindow{size, 1, 1}, rank);
    while (!mailbox.TrySend(peer, peer, 0, 1, generation, generation - 1)) {}
    GM_ADDR record = nullptr;
    do {
        record = mailbox.TryReceive(source, 0, generation);
    } while (record == nullptr);
    auto data = reinterpret_cast<__gm__ float *>(record);
    AscendC::GlobalTensor<float> payload;
    payload.SetGlobalBuffer(data, kRecordBytes / sizeof(float));
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(payload);
    uint32_t failures = 0;
    for (uint32_t i = 0; i < kRecordBytes / sizeof(float); ++i) {
        if (payload.GetValue(i) != static_cast<float>(generation * 65536 + source * 4096 + i)) {
            ++failures;
        }
    }
    mailbox.Acknowledge(source, 0, generation);
    while (!mailbox.HasAck(peer, 0, generation)) {}
    AscendC::GlobalTensor<uint32_t> status;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(verdict), 1);
    status.SetValue(0, failures);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE>(status);
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        std::cerr << "usage: smoke ranks rank device tcp://ip:port\n";
        return 1;
    }
    const uint32_t size = std::atoi(argv[1]);
    const uint32_t rank = std::atoi(argv[2]);
    const int device = std::atoi(argv[3]);
    if (size < 2 || rank >= size) {
        return 1;
    }
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    test_set_attr(rank, size, 32 * 1024 * 1024, argv[4], uid, &attr);
    CHECK(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    const ShmemWindow layout{size, 1, 1};
    auto arena = static_cast<uint8_t *>(aclshmem_malloc(layout.Bytes()));
    if (arena == nullptr) {
        return 1;
    }
    void *verdict = nullptr;
    CHECK(aclrtMalloc(&verdict, 32, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemset(arena, layout.Bytes(), 0, layout.Bytes()));
    aclshmem_barrier_all();
    std::vector<float> local(kRecordBytes / sizeof(float));
    uint32_t failures = 0;
    for (uint32_t gen = 1; gen <= 4; ++gen) {
        for (uint32_t i = 0; i < local.size(); ++i) {
            local[i] = static_cast<float>(gen * 65536 + rank * 4096 + i);
        }
        CHECK(aclrtMemcpy(arena + layout.Tx(0), kRecordBytes, local.data(), kRecordBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE));
        FlashGdnCpMailboxSmoke<<<1, nullptr, stream>>>(arena, static_cast<uint8_t *>(verdict), rank, size, gen);
        CHECK(aclrtSynchronizeStream(stream));
        CHECK(aclrtMemcpy(&failures, sizeof(failures), verdict, sizeof(failures), ACL_MEMCPY_DEVICE_TO_HOST));
        if (failures != 0) {
            std::cerr << "rank " << rank << " generation " << gen << ": " << failures << " mismatches\n";
            return 2;
        }
    }
    aclshmem_barrier_all();
    aclshmem_free(arena);
    CHECK(aclrtFree(verdict));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclshmem_finalize());
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
    std::cout << "rank " << rank << " PASS: four generations, 128 KiB each\n";
    return 0;
}
