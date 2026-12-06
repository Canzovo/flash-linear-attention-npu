#ifndef FLASH_GDN_CP_TILING_DATA_H
#define FLASH_GDN_CP_TILING_DATA_H

#include <cstdint>

struct FlashGdnCpTilingData {
    uint32_t valueHeads;
    uint32_t keyHeads;
    uint32_t tokens;
    uint32_t computeGroups;
    uint32_t pre;
    uint32_t ranks;
    int32_t generation;
    float scale;
    uint32_t post;
    uint32_t segments;
};
#endif
