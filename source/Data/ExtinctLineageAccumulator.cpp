#include "ExtinctLineageAccumulator.h"

void ExtinctLineageAccumulator::addExtinctLineageValues(DataPointCollection& dataPoints)
{
    // Archive color groups that disappeared; the engine keeps the color groups of a lineage until the lineage becomes extinct
    auto const& colorGroups = dataPoints.lineageColorGroups;
    auto colorGroupIt = colorGroups.begin();
    for (auto const& [key, lastValues] : _lastColorGroupValues) {
        while (colorGroupIt != colorGroups.end() && colorGroupIt->getKey() < key) {
            ++colorGroupIt;
        }
        if (colorGroupIt != colorGroups.end() && colorGroupIt->getKey() == key) {
            continue;
        }
        auto& extinctValues = _extinctValues[static_cast<uint32_t>(key)];
        extinctValues.numCreatedCreatures += lastValues.numCreatedCreatures;
        extinctValues.totalMutations += lastValues.totalMutations;
        extinctValues.totalAttackedEnergy += lastValues.totalAttackedEnergy;
        extinctValues.totalMuscleActivity += lastValues.totalMuscleActivity;
    }

    _lastColorGroupValues.clear();
    for (auto const& colorGroup : colorGroups) {
        auto& [key, values] = _lastColorGroupValues.emplace_back();
        key = colorGroup.getKey();
        values.numCreatedCreatures = colorGroup.dataPoint.numCreatedCreatures;
        values.totalMutations = colorGroup.dataPoint.totalMutations;
        values.totalAttackedEnergy = colorGroup.dataPoint.totalAttackedEnergy;
        values.totalMuscleActivity = colorGroup.dataPoint.totalMuscleActivity;
    }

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
