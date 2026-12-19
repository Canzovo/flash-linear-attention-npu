#!/usr/bin/env bash
# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
# Standalone A3 operator. Build out of tree with the active CANN toolchain.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sdk=${ASCEND_HOME_PATH:?source the CANN environment}
shmem=${SHMEM_ROOT:?set SHMEM_ROOT to the SHMEM v1.7.0 build}
out=${1:?provide an output directory}
mkdir -p "$out/include" "$out/lib"
cd "$out"
prepare="$here/../op_kernel/prepare"
defs=(-DTEST_GATE=2 -DTEST_GROUPS=16 -DTEST_PREP_HELPERS=8 -DTEST_CACHE_TILES=128
      -DTEST_SCAN=2 -DTEST_CUT_PARTS=2 -DTEST_SCAN_PIPELINE=2 -DTEST_LOCAL_X=1
      -DFLA_CP_SESSION -DFLA_CP_MIX -DFLA_CP_DYNAMIC -DFLA_CP_BF16_SUMMARY -DFLA_CP_OVERLAP -DFLA_CP_OVERLAP_SCAN
      -DFLA_CP_FAMILY -DFLA_CP_PAIR -DFLA_CP_COLUMNS)
flags=(-std=c++17 -O2 -fPIC)
compile_variant() {
    bisheng "${defs[@]}" "${flags[@]}" -I"$prepare" -xasc --npu-arch=dav-2201 \
    --cce-auto-infer-kernel-type=false -Wno-macro-redefined -Wno-ignored-attributes \
    -I"$shmem/include" -I"$shmem/src" -I"$shmem/src/device" -I"$sdk/include" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw" -I"$sdk/aarch64-linux/tikcpp/tikcfw/impl" \
    -I"$sdk/aarch64-linux/tikcpp/tikcfw/interface" -DFFTS_CONFIG=1 \
    -c "$@"
}
pids=()
for primary in 16 24; do
    split=Lookahead
    if ((primary == 24)); then split=None; fi
    compile_variant -DFLA_CP_MR_EXPERIMENT -DLaunchVariant=LaunchMr -DKdaCpScan=KdaCpScanMR \
        -DFLASH_KDA_CP_PRIMARY="$primary" -DFLASH_KDA_CP_VARIANT=FLASH_KDA_CP_SCAN \
        -DFLASH_KDA_CP_SPLIT="$split" "$here/launch_variant.cpp" -o "mr_$primary.o" &
    pids+=("$!")
done
for rev in 2 3 4 5; do
    state=1; late=0; whole=0
    if ((rev==2)); then state=0; fi
    if ((rev>=4)); then late=1; fi
    if ((rev==5)); then whole=1; fi
    for primary in 16 24; do
        split=Lookahead
        if ((primary==24)); then split=None; fi
        compile_variant -DFLA_CP_MR_RADIX4 -DMR_E=$state -DMR_LATE=$late -DMR_WHOLE=$whole \
            -DFLA_CP_MR_EXPERIMENT -DLaunchVariant=LaunchRev$rev -DKdaCpScan=KdaCpScanRev$rev \
            -DFLASH_KDA_CP_PRIMARY="$primary" -DFLASH_KDA_CP_VARIANT=FLASH_KDA_CP_SCAN \
            -DFLASH_KDA_CP_SPLIT="$split" "$here/launch_variant.cpp" -o "rev${rev}_$primary.o" &
        pids+=("$!")
    done
done
compile_variant -DFLA_CP_MR_RADIX4 -DMR_E=0 -DMR_LATE=0 -DMR_WHOLE=0 -DFLA_CP_MR_EXPERIMENT -DFLA_CP_SEPARATE_VARIANTS "$here/launch.cpp" -o launch.o &
pids+=("$!")
g++ -std=c++17 -fPIC -O2 -ffp-contract=off -DFLA_CP_MR_EXPERIMENT -I"$sdk/include" -I"$here" -c "$here/plan.cpp" -o plan.o
for pid in "${pids[@]}"; do wait "$pid"; done
bisheng -shared --cce-fatobj-link --npu-arch=dav-2201 launch.o rev[2345]_??.o mr_16.o mr_24.o ../build/variant_*.o plan.o ../build/flash_kda_cp.o \
    -L"$shmem/build/lib" -L"$sdk/lib64" -lshmem -lshmem_utils -lascendcl -lruntime \
    -lstdc++ -lm -ldl -lpthread -Wl,--version-script="$here/exports.map" \
    -o lib/libflash_kda_cp.so
