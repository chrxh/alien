#pragma once

#include "MetalTypes.h"

namespace AlienMetal
{
    enum : UInt
    {
        STATISTICS_ENERGY_WORDS = 10,
        STATISTICS_INVALID_TYPE = 1,
        STATISTICS_INVALID_CREATURE = 2,
        STATISTICS_INVALID_GENOME = 4,
        STATISTICS_INVALID_COLOR = 8,
        STATISTICS_CPU_ENERGY = 16,
        STATISTICS_ZERO_CELL_ID = 32
    };

    struct StatisticsBlockData
    {
        UInt typeCounts[4];
        UInt energy[STATISTICS_ENERGY_WORDS];
    };

    struct StatisticsCreatureData
    {
        UInt firstObjectIndex;
        UInt energy[STATISTICS_ENERGY_WORDS];
    };

#ifndef __METAL_VERSION__
    static_assert(sizeof(StatisticsBlockData) == 56 && sizeof(StatisticsCreatureData) == 44);
#endif
}
