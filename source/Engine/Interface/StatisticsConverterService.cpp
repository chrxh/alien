#include "StatisticsConverterService.h"

#include <chrono>

#include <Base/Definitions.h>

namespace
{
    LineageDataPoint toLineageDataPoint(LineageStatisticsEntry const& entry)
    {
        LineageDataPoint result;
        result.colorBitset = entry.colorBitset;
        result.representativeCellId = entry.representativeCellId;
        result.maxCreatureGeneration = entry.maxCreatureGeneration;
        result.numCreatures = toDouble(entry.numCreatures);
        result.numGenomes = toDouble(entry.numGenomes);
        result.numBodyForms = toDouble(entry.numBodyForms);
        result.sumCreatureCells = toDouble(entry.sumCreatureCells);
        result.sumCreatureGenerations = toDouble(entry.sumCreatureGenerations);
        result.sumGenomeNodes = toDouble(entry.sumGenomeNodes);
        result.sumMutationRates = toDouble(entry.sumMutationRates);
        result.sumCreatureEnergy = toDouble(entry.sumCreatureEnergy);
        result.numCreatedCreatures = toDouble(entry.numCreatedCreatures);
        result.totalMutations = entry.totalMutations;
        result.totalAttackedEnergy = entry.totalAttackedEnergy;
        result.totalMuscleActivity = entry.totalMuscleActivity;
        return result;
    }
}

DataPointCollection StatisticsConverterService::convert(StatisticsEntry const& statisticsEntry, uint64_t timestep)
{
    DataPointCollection result;
    result.timestep = toDouble(timestep);

    auto now = std::chrono::system_clock::now();
    auto unixEpoch = std::chrono::time_point<std::chrono::system_clock>();
    result.systemClock = toDouble(std::chrono::duration_cast<std::chrono::seconds>(now - unixEpoch).count());

    result.lineages.reserve(statisticsEntry.lineageEntries.size());
    for (auto const& entry : statisticsEntry.lineageEntries) {
        result.lineages[entry.lineageId] = toLineageDataPoint(entry);
    }
    result.lineageColorGroups.reserve(statisticsEntry.colorGroupEntries.size());
    for (auto const& entry : statisticsEntry.colorGroupEntries) {
        auto point = toLineageDataPoint(entry);
        result.lineageColorGroups.push_back({entry.lineageId, point});

        // Aggregate the color group into the overall bucket of its colorBitset; the object counts are not per-color
        // (they also cover non-creature objects) and are read live from the engine instead
        auto& colorPoint = result.overall[entry.colorBitset];
        colorPoint.numCreatures += point.numCreatures;
        colorPoint.numGenomes += point.numGenomes;
        colorPoint.numBodyForms = toDouble(statisticsEntry.numBodyFormsByColorBitset.at(entry.colorBitset));
        colorPoint.sumCreatureCells += point.sumCreatureCells;
        colorPoint.sumCreatureGenerations += point.sumCreatureGenerations;
        colorPoint.sumGenomeNodes += point.sumGenomeNodes;
        colorPoint.sumMutationRates += point.sumMutationRates;
        colorPoint.sumCreatureEnergy += point.sumCreatureEnergy;
        colorPoint.numCreatedCreatures += point.numCreatedCreatures;
        colorPoint.totalMutations += point.totalMutations;
        colorPoint.totalAttackedEnergy += point.totalAttackedEnergy;
        colorPoint.totalMuscleActivity += point.totalMuscleActivity;
    }

    return result;
}
