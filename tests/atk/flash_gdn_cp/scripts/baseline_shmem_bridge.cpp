#include <cstdint>
#include <cstring>
#include <limits>

#include "acl/acl.h"
#include "shmem.h"

// Test-only SHMEM transport for the chunk64 decomposed CP baseline.
extern "C" int FlashGdnCpBenchOpen(int rank, int size, const char *endpoint, size_t bytes, void **arena)
{
    if (rank < 0 || rank >= size || size < 2 || endpoint == nullptr || arena == nullptr || bytes == 0 ||
        bytes > std::numeric_limits<size_t>::max() / size || std::strlen(endpoint) >= ACLSHMEM_MAX_IP_PORT_LEN) {
        return -1;
    }
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    attr.my_pe = rank;
    attr.n_pes = size;
    attr.comm_args = &uid;
    attr.local_mem_size = 32 * 1024 * 1024 + bytes * size;
    std::strcpy(attr.ip_port, endpoint);
    int rc = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
    if (rc != ACLSHMEM_SUCCESS) {
        return rc;
    }
    *arena = aclshmem_malloc(bytes * size);
    if (*arena == nullptr) {
        aclshmem_finalize();
        return -1;
    }
    aclshmem_barrier_all();
    return ACLSHMEM_SUCCESS;
}

extern "C" int FlashGdnCpBenchAllGather(void *arena, void *input, void *output, size_t bytes,
                                       int rank, int size, aclrtStream stream)
{
    auto slot = static_cast<uint8_t *>(arena) + rank * bytes;
    int rc = aclrtMemcpyAsync(slot, bytes, input, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    if (rc != ACL_SUCCESS) {
        return rc;
    }
    for (int peer = 0; peer < size; ++peer) {
        if (peer != rank) {
            aclshmemx_putmem_on_stream(slot, input, bytes, peer, stream);
        }
    }
    aclshmemx_barrier_all_on_stream(stream);
    const size_t total = bytes * size;
    rc = aclrtMemcpyAsync(output, total, arena, total, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    if (rc == ACL_SUCCESS) {
        aclshmemx_barrier_all_on_stream(stream);
    }
    return rc;
}

extern "C" int FlashGdnCpBenchClose(void *arena)
{
    aclshmem_barrier_all();
    aclshmem_free(arena);
    return aclshmem_finalize();
}
