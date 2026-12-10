#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "DataPointCollection.h"

// The accumulated counters of the overall statistics (numCreatedCreatures, totalMutations, totalAttackedEnergy,
// totalMuscleActivity) are summed up from the color groups of the currently living lineages only, so they would drop as
// soon as a lineage becomes extinct although they are meant to increase monotonically. This class remembers the last
// known counters of the color groups of extinct lineages and adds them back.
// Note: a lineage id that reappears after its extinction (only possible for imported objects) is counted twice.
class ExtinctLineageAccumulator
{
public:
    // Retires the color groups that are no longer present and adds the counters of all retired ones to the overall data
    void addExtinctLineageValues(DataPointCollection& dataPoints);

    // Discards the extinct lineages, e.g. after a different simulation has been loaded
    void reset();

private:
    struct AccumulatedValues
    {
        double numCreatedCreatures = 0;
        double totalMutations = 0;
        double totalAttackedEnergy = 0;
        double totalMuscleActivity = 0;
    };

    struct ColorGroupValues
    {
        uint64_t key = 0;  // See LineageColorGroupDataPoint::getKey
        AccumulatedValues values;
    };

    std::vector<ColorGroupValues> _lastColorGroupValues;             // Sorted by key
    std::unordered_map<uint32_t, AccumulatedValues> _extinctValues;  // Key: color bitset
};
