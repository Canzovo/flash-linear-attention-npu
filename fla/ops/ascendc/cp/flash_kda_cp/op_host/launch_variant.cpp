// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Compile each device specialization independently, then link a single session library.
#include "acl/acl.h"
#include "../op_kernel/c3.h"
#include "launch_variant.h"

namespace FlashKdaCp {
template void LaunchVariant<FLASH_KDA_CP_VARIANT, FLASH_KDA_CP_PRIMARY, PrepPolicy::FLASH_KDA_CP_SPLIT,
                            FLASH_KDA_CP_MULTI_ROOT, FLASH_KDA_CP_RAGGED>(
    const ForwardArgs &);
} // namespace FlashKdaCp
