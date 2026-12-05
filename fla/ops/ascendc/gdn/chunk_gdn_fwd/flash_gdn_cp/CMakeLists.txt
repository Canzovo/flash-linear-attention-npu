# FlashGdnCpFwd compiles against the configured SHMEM source tree.
if(DEFINED ENV{FLA_GDN_CP_SHMEM_SOURCE} AND NOT "$ENV{FLA_GDN_CP_SHMEM_SOURCE}" STREQUAL "")
    add_subdirectory(op_host)
endif()
