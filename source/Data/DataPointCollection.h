#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>
#include <span>

// Summable statistics of all creatures sharing one colorBitset; the fields mirror the aggregatable part of
// LineageDataPoint (everything except colorBitset and representativeCellId) so that the same metric derivation
// serves single lineages and color-filtered overall statistics
struct ColorOverallDataPoint
{
    double numCreatures = 0;
    double numGenomes = 0;
    double numBodyForms = 0;
    double sumCreatureCells = 0;
    double sumCreatureGenerations = 0;
    double sumGenomeNodes = 0;
    double sumMutationRates = 0;
    double sumCreatureEnergy = 0;
    double numCreatedCreatures = 0;
    double totalMutations = 0;
    double totalAttackedEnergy = 0;
    double totalMuscleActivity = 0;

    ColorOverallDataPoint operator+(ColorOverallDataPoint const& other) const;
    ColorOverallDataPoint operator/(double divisor) const;
};

struct LineageDataPoint
{
    uint32_t colorBitset = 0;
    uint64_t representativeCellId = 0;   // Cell of a creature with the highest generation; only meaningful in recent samples
    uint32_t maxCreatureGeneration = 0;  // Only meaningful in recent samples
    double numCreatures = 0;
    double numGenomes = 0;
    double numBodyForms = 0;
    double sumCreatureCells = 0;
    double sumCreatureGenerations = 0;
    double sumGenomeNodes = 0;
    double sumMutationRates = 0;
    double sumCreatureEnergy = 0;

    double numCreatedCreatures = 0;
    double totalMutations = 0;
    double totalAttackedEnergy = 0;
    double totalMuscleActivity = 0;

    LineageDataPoint operator+(LineageDataPoint const& other) const;
    LineageDataPoint operator/(double divisor) const;
};

// Creatures of a lineage that share the genome colors in dataPoint.colorBitset
struct LineageColorGroupDataPoint
{
    uint32_t lineageId = 0;
    LineageDataPoint dataPoint;

    // Lineage id in the upper and color bitset in the lower half, so that the keys are ordered by lineage first
    uint64_t getKey() const { return (static_cast<uint64_t>(lineageId) << 32) | dataPoint.colorBitset; }
};

struct DataPointCollection
{
    double timestep = 0;
    double systemClock = 0;

    // Overall statistics broken down by the genome colors of the creatures; overall statistics for a color filter are
    // assembled by summing the buckets whose colorBitset has no colors outside the filter
    std::unordered_map<uint32_t, ColorOverallDataPoint> overall;
    std::unordered_map<uint32_t, LineageDataPoint> lineages;
    std::vector<LineageColorGroupDataPoint> lineageColorGroups;  // Lineages broken down by the genome colors of their creatures, sorted by key

    std::span<LineageColorGroupDataPoint const> getLineageColorGroups(uint32_t lineageId) const;

    DataPointCollection operator+(DataPointCollection const& other) const;
    DataPointCollection operator/(double divisor) const;
};
