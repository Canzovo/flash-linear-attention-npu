#!/usr/bin/env bash
# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
sdk=${ASCEND_HOME_PATH:?source CANN first}
root=${SHMEM_ROOT:?set SHMEM_ROOT to the built SHMEM v1.7.0 tree}
name=${1:-transport}
case "$name" in
    transport|forward|bridge) ;;
    *) exit 2 ;;
esac
gate=${TEST_GATE:-2}
case "$gate" in
    0|1|2) ;;
    *) exit 2 ;;
esac
prepare="$here/../../../kda/chunk_kda_fwd_prepare/op_kernel"
groups=${TEST_GROUPS:-20}
[[ "$groups" =~ ^([1-9]|1[0-9]|20)$ ]] || exit 2
scan=${TEST_SCAN:-0}
[[ "$scan" == 0 || "$scan" == 1 || "$scan" == 2 || "$scan" == 3 ]] || exit 2
tiles=${TEST_CACHE_TILES:-64}
[[ "$tiles" == 64 || "$tiles" == 128 ]] || exit 2
helpers=${TEST_PREP_HELPERS:-0}
if [[ "$helpers" != 0 ]]; then
    [[ ( "$helpers" == 4 || ( "$helpers" == 8 && "${TEST_CP_COLUMNS:-0}" == 1 ) ) && "$groups" == 16 && "$scan" != 0 && "$name" == bridge ]] || exit 2
fi
family=${TEST_CP_FAMILY:-0}
if [[ "$family" != 0 ]]; then
    [[ "$family" == 1 && "$name" == bridge && "$scan" == 2 && "${TEST_CP_OVERLAP:-0}" == 1 &&
        "${TEST_SCAN_PIPELINE:-0}" == 2 && "${TEST_CUT_PARTS:-0}" == 0 ]] || exit 2
fi
parts=${TEST_CUT_PARTS:-0}
if [[ "$parts" != 0 ]]; then
    [[ ( "$parts" == 1 || "$parts" == 2 ) && "$scan" == 3 && "$helpers" == 4 ]] || exit 2
fi
pipeline=${TEST_SCAN_PIPELINE:-0}
if [[ "$pipeline" != 0 ]]; then
    [[ ( "$pipeline" == 1 || "$pipeline" == 2 ) && "$name" == bridge ]] || exit 2
    # The fixed-cut variant prefetches only its local prefix summary.
    [[ "$scan" == 1 || "$scan" == 2 || ( "$scan" == 3 && "$parts" == 2 && "$pipeline" == 2 ) ]] || exit 2
fi
local_x=${TEST_LOCAL_X:-0}
if [[ "$local_x" != 0 ]]; then
    [[ "$local_x" == 1 && "$scan" != 0 && "$name" == bridge ]] || exit 2
fi
if [[ "$family" == 1 ]]; then
    # C1 uses helpers per segment. The C2/C3 entry points keep their existing tiling keys.
    parts=2
fi
compile=(-DTEST_LOCAL_X="$local_x" -DTEST_SCAN_PIPELINE="$pipeline" -DTEST_CUT_PARTS="$parts" -DTEST_SCAN="$scan" -DTEST_CACHE_TILES="$tiles" -DTEST_PREP_HELPERS="$helpers")
case "${TEST_CP_BF16_SUMMARY:-0}" in
    0) ;;
    1) [[ "$family" == 1 && "$local_x" == 1 && "$helpers" == 8 ]] || exit 2
       compile+=(-DFLA_CP_BF16_SUMMARY) ;;
    *) exit 2 ;;
esac
if [[ "${TEST_CP_DYNAMIC:-0}" == 1 ]]; then
    [[ "$family" == 1 && "$helpers" == 8 && "${TEST_CP_STREAM:-0}" == 1 ]] || exit 2
    compile+=(-DFLA_CP_DYNAMIC)
fi
# Isolated benchmark variants. Keep all default and non-CP builds unchanged.
case "${TEST_CP_OVERLAP:-0}" in
    0) ;;
    1)
        [[ $name == bridge && $gate == 2 && ( $helpers == 4 || $helpers == 8 ) && $tiles == 128 && $local_x == 1 ]] || exit 2
        compile+=(-DFLA_CP_OVERLAP)
        case "$scan/$pipeline/$parts" in
            2/2/0) compile+=(-DFLA_CP_OVERLAP_SCAN) ;;
            2/2/2) [[ "$family" == 1 ]] || exit 2
                   compile+=(-DFLA_CP_OVERLAP_SCAN -DFLA_CP_FAMILY) ;;
            3/0/2) ;;
            *) exit 2 ;;
        esac ;;
    *) exit 2 ;;
esac
case "${TEST_CP_PAIR:-0}" in
    0) ;;
    1) [[ "$family" == 1 ]] || exit 2
       compile+=(-DFLA_CP_PAIR) ;;
    *) exit 2 ;;
esac
case "${TEST_CP_STREAM:-0}" in
    0) ;;
    1) [[ "${TEST_CP_PAIR:-0}" == 1 ]] || exit 2
       compile+=(-DFLA_CP_STREAM) ;;
    *) exit 2 ;;
esac
link=()
target=$name
source_file="$here/$name.cpp"
if [[ $name == bridge ]]; then
    compile+=(-fPIC)
    link+=(-shared)
    source_file="$here/../op_host/launch.cpp"
    target=libkda_cp.so
fi
case "${TEST_CP_COLUMNS:-0}" in
    0) ;;
    1) [[ ${TEST_CP_STREAM:-0} == 1 ]] || exit 2
       compile+=(-DFLA_CP_COLUMNS) ;;
    *) exit 2 ;;
esac
bisheng "${compile[@]}" -DTEST_GATE="$gate" -DTEST_GROUPS="$groups" -I"$prepare" \
    -Wno-macro-redefined -Wno-ignored-attributes -O2 -std=c++17 -xasc \
    --npu-arch=dav-2201 --cce-auto-infer-kernel-type=false \
    -I"$root/include" -I"$root/src" -I"$root/src/device" -I"$sdk/include" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw" -I"$sdk/aarch64-linux/tikcpp/tikcfw/impl" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw/interface" -DFFTS_CONFIG=1 \
    -c "$source_file" -o "$name.o"
bisheng "${link[@]}" --cce-fatobj-link --npu-arch=dav-2201 "$name.o" -L"$root/build/lib" -L"$sdk/lib64" \
    -lshmem -lshmem_utils -lascendcl -lruntime -lstdc++ -lm -ldl -lpthread -o "$target"
