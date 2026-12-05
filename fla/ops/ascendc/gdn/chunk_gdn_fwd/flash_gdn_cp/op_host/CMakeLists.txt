add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE flash_gdn_cp_def.cpp)
endif()

add_modules_sources(OPTYPE flash_gdn_cp ACLNNTYPE aclnn_exclude)
set(shmem_src "$ENV{FLA_GDN_CP_SHMEM_SOURCE}")
add_ops_compile_options(
    OP_NAME FlashGdnCp
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
            -I${shmem_src}/include -I${shmem_src}/src/device -I${shmem_src}/src
            -I${CMAKE_CURRENT_SOURCE_DIR}/../../chunk_gated_delta_rule_fwd/op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_chunk32
            -DACLSHMEM_SOC_950 -DCATLASS_ARCH=3510
)
