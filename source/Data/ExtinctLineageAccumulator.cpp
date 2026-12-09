#include "ExtinctLineageAccumulator.h"

namespace
{
    uint64_t toColorGroupKey(uint32_t lineageId, uint32_t colorBitset)
    {
        return (static_cast<uint64_t>(colorBitset) << 32) | lineageId;
    }
}

void ExtinctLineageAccumulator::addExtinctLineageValues(DataPointCollection& dataPoints)
{
    std::unordered_map<uint64_t, AccumulatedValues> colorGroupValues;
    for (auto const& [lineageId, colorGroups] : dataPoints.lineageColorGroups) {
        for (auto const& colorGroup : colorGroups) {
            auto& values = colorGroupValues[toColorGroupKey(lineageId, colorGroup.colorBitset)];
            values.numCreatedCreatures = colorGroup.numCreatedCreatures;
            values.totalMutations = colorGroup.totalMutations;
            values.totalAttackedEnergy = colorGroup.totalAttackedEnergy;
            values.totalMuscleActivity = colorGroup.totalMuscleActivity;
        }
    }

    // Archive color groups that disappeared; the engine keeps the color groups of a lineage until the lineage becomes extinct
    for (auto const& [key, lastValues] : _lastColorGroupValues) {
        if (colorGroupValues.contains(key)) {
            continue;
        }
        auto& extinctValues = _extinctValues[static_cast<uint32_t>(key >> 32)];
        extinctValues.numCreatedCreatures += lastValues.numCreatedCreatures;
        extinctValues.totalMutations += lastValues.totalMutations;
        extinctValues.totalAttackedEnergy += lastValues.totalAttackedEnergy;
        extinctValues.totalMuscleActivity += lastValues.totalMuscleActivity;
    }
    _lastColorGroupValues = std::move(colorGroupValues);

    // Add the archived values back to dataPoints
    for (auto const& [colorBitset, extinctValues] : _extinctValues) {
        auto& colorPoint = dataPoints.overall[colorBitset];
        colorPoint.numCreatedCreatures += extinctValues.numCreatedCreatures;
        colorPoint.totalMutations += extinctValues.totalMutations;
        colorPoint.totalAttackedEnergy += extinctValues.totalAttackedEnergy;
        colorPoint.totalMuscleActivity += extinctValues.totalMuscleActivity;
    }
}

void ExtinctLineageAccumulator::reset()
{
    _lastColorGroupValues.clear();
    _extinctValues.clear();
}
