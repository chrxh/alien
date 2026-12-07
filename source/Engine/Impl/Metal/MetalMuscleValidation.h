#pragma once

#include <cmath>
#include <span>
#include <stdexcept>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline void validateMuscleCells(std::span<MuscleCellData const> muscles)
    {
        for (auto const& muscle : muscles)
        {
            if (muscle.mode >= MUSCLE_MODE_COUNT || muscle.forward > 1
                || !std::isfinite(muscle.maxDeviation) || !std::isfinite(muscle.ratio) || !std::isfinite(muscle.initialValue)
                || !std::isfinite(muscle.lastActualDistance) || !std::isfinite(muscle.lastDelta)
                || !std::isfinite(muscle.lastMovement.x) || !std::isfinite(muscle.lastMovement.y))
            {
                throw std::invalid_argument("Invalid Metal muscle settings or process state");
            }
        }
    }
}
