#include <cstdint>
#include <cstring>

#include "acl/acl.h"
#include "shmem.h"
#include "gdn_cp_shmem_window.h"

// Test bootstrap. Rank assignment, endpoint, and call order are owned by the harness.
extern "C" int FlashGdnCpTestOpen(int32_t rank, int32_t ranks, int32_t heads,
                                  const char *endpoint, int64_t *context)
{
    const FlashGdnCp::ShmemWindow layout{static_cast<uint64_t>(ranks), 1, static_cast<uint64_t>(heads)};
    const auto bytes = layout.Bytes() + 3 * heads * FlashGdnCp::kSignalStride;
    aclshmemx_init_attr_t attrs{};
    aclshmemx_uniqueid_t uid{};
    if (std::strlen(endpoint) >= sizeof(attrs.ip_port)) {
        return -1;
    }
    std::strcpy(attrs.ip_port, endpoint);
    attrs.my_pe = rank;
    attrs.n_pes = ranks;
    const auto heapBytes = bytes + 32 * 1024 * 1024;
    attrs.local_mem_size = (heapBytes + ACLSHMEM_PAGE_SIZE - 1) / ACLSHMEM_PAGE_SIZE * ACLSHMEM_PAGE_SIZE;
    attrs.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    attrs.option_attr.shm_init_timeout = 60;
    attrs.option_attr.shm_create_timeout = 60;
    attrs.option_attr.control_operation_timeout = 60;
    attrs.comm_args = &uid;
    const auto init = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attrs);
    if (init != 0) {
        return init;
    }
    auto arena = aclshmem_malloc(bytes);
    if (arena == nullptr) {
        aclshmem_finalize();
        return -1;
    }
    const auto reset = aclrtMemset(arena, bytes, 0, bytes);
    if (reset != 0) {
        aclshmem_free(arena);
        aclshmem_finalize();
        return reset;
    }
    aclshmem_barrier_all();
    context[0] = 1;
    context[1] = rank;
    context[2] = reinterpret_cast<int64_t>(arena);
    context[3] = bytes;
    context[4] = heads;
    for (int32_t i = 0; i < ranks; ++i) {
        context[5 + i] = i;
    }
    return 0;
}

extern "C" int FlashGdnCpTestClose(uint64_t arena)
{
    aclshmem_barrier_all();
    aclshmem_free(reinterpret_cast<void *>(arena));
    return aclshmem_finalize();
}
