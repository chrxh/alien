#pragma once

#include <Data/SimulationParameters.h>

#include "MetalPhysics.h"

namespace AlienMetal
{
    class MetalPhysicsSettingsConverter
    {
    public:
        static PhysicsSettings convert(IntVector2D const& worldSize, SimulationParameters const& parameters, std::uint64_t initialTimestep = 0);
    };
}
