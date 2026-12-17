// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

namespace FlashKdaCp {
ASCENDC_TPL_ARGS_DECL(FlashKdaCp,
    ASCENDC_TPL_UINT_DECL(Gate, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2),
    ASCENDC_TPL_UINT_DECL(Scan, 3, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7),
    ASCENDC_TPL_UINT_DECL(PrepareHelpers, 4, ASCENDC_TPL_UI_LIST, 0, 4, 8));
ASCENDC_TPL_SEL(
#ifdef FLA_CP_MIX
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 7),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 0, 4, 8)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 4, 6),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 0)),
#endif
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 0)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Gate, ASCENDC_TPL_UI_LIST, 0, 1, 2),
                         ASCENDC_TPL_UINT_SEL(Scan, ASCENDC_TPL_UI_LIST, 1, 2, 3, 4, 5, 6),
                         ASCENDC_TPL_UINT_SEL(PrepareHelpers, ASCENDC_TPL_UI_LIST, 4, 8)));
} // namespace FlashKdaCp
