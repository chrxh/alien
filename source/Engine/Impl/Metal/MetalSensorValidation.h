#pragma once

#include <cmath>
#include <span>
#include <stdexcept>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline void validateSensorCell(SensorCellData const& sensor)
    {
        if (sensor.mode > SENSOR_CREATURE || (sensor.flags & ~(SENSOR_AUTO_TRIGGER | SENSOR_TAG_FOR_ATTACKERS)) != 0
            || sensor.minRange > 65535 || sensor.maxRange > 65535 || sensor.lastMatchCreatureIdPart > 65535 || sensor.lastMatchAvailable > 1
            || sensor.restrictToColors > 65535 || sensor.restrictToLineage > 2 || sensor.minNumCells > 65535 || sensor.maxNumCells > 65535
            || !std::isfinite(sensor.lastMatchPosition.x) || !std::isfinite(sensor.lastMatchPosition.y) || !std::isfinite(sensor.minDensity))
        {
            throw std::invalid_argument("Invalid Metal sensor settings or process state");
        }
    }

    inline void validateSensorCells(std::span<SensorCellData const> sensors)
    {
        for (auto const& sensor : sensors)
        {
            validateSensorCell(sensor);
        }
    }
}
