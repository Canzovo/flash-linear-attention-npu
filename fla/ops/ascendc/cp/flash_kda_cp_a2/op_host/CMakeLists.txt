# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
set(_shmem "$ENV{SHMEM_ROOT}")
if(NOT _shmem)
    if("flash_kda_cp_a2" IN_LIST ASCEND_OP_NAME)
        message(FATAL_ERROR "Set SHMEM_ROOT to the built SHMEM v1.7.0 source tree")
    endif()
    return()
endif()
file(STRINGS "${_shmem}/VERSION" _shmem_version LIMIT_COUNT 1)
if(NOT _shmem_version STREQUAL "1.7.0")
    message(FATAL_ERROR "KCP SHMEM forward requires SHMEM v1.7.0")
endif()

add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE flash_kda_cp_a2_def.cpp)
endif()
add_modules_sources(OPTYPE flash_kda_cp_a2 ACLNNTYPE aclnn)
add_ops_compile_options(OP_NAME FlashKdaCpA2 OPTIONS
    "-I${CMAKE_CURRENT_SOURCE_DIR}/../../../kda/chunk_kda_fwd_prepare/op_kernel/arch22"
    "-I${_shmem}/include" "-I${_shmem}/src" "-I${_shmem}/src/device"
    --cce-auto-sync=off -Wno-deprecated-declarations)

if(BUILD_OPEN_PROJECT AND NOT ENABLE_BUILT_IN)
    set(SHMEM_ROOT "$ENV{SHMEM_ROOT}")
    add_subdirectory(../op_kernel/shmem/forward_host ${CMAKE_CURRENT_BINARY_DIR}/shmem_forward_host)
    add_dependencies(op_host_aclnn kcp_shmem_forward_host)
    set(_session_dest "packages/vendors/${VENDOR_NAME}_transformer/op_api/lib")
    install(TARGETS kcp_shmem_forward_host LIBRARY DESTINATION "${_session_dest}")
    get_filename_component(_shmem_lib_dir "${SHMEM_LIBRARY}" DIRECTORY)
    install(DIRECTORY "${_shmem_lib_dir}/" DESTINATION "${_session_dest}"
            FILES_MATCHING PATTERN "*.so" PATTERN "*.so.*")
endif()
