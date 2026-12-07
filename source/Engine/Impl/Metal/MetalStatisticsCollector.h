#pragma once

#include <span>

#include <Data/Descs.h>
#include <Engine/Interface/StatisticsEntry.h>

#include "MetalPhysics.h"

namespace AlienMetal
{
    class MetalStatisticsCollector
    {
    public:
        static StatisticsEntry collect(ContentDesc const& scene, std::span<LineageEventTotals const> events);
        static StatisticsEntry collect(MetalPhysics const& physics, std::span<LineageEventTotals const> events);
        static StatisticsEntry collect(SceneView const& scene, std::span<LineageEventTotals const> events);
    };
}
