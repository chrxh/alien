#pragma once

#include <stdint.h>

struct ArraySizesForGpuEntities
{
    uint64_t objectArray = 0;
    uint64_t energyArray = 0;
    uint64_t heap = 0;
    uint64_t spawningPointArray = 0;

    bool operator==(ArraySizesForGpuEntities const& other) const = default;
};
