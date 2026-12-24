#include "SimulationStatistics.cuh"

#include <algorithm>
#include <tuple>

namespace
{
    std::vector<LineageStatisticsEntry> aggregateLineages(std::vector<LineageStatisticsEntry> const& sortedColorGroupEntries)
    {
        std::vector<LineageStatisticsEntry> result;
        result.reserve(sortedColorGroupEntries.size());
        for (auto const& group : sortedColorGroupEntries) {
            if (result.empty() || result.back().lineageId != group.lineageId) {
                LineageStatisticsEntry lineage;
                lineage.lineageId = group.lineageId;
                result.emplace_back(lineage);
            }
            auto& lineage = result.back();
            if (group.numCreatures > 0) {
                lineage.colorBitset |= group.colorBitset;
                if (lineage.representativeCellId == 0 || group.maxCreatureGeneration > lineage.maxCreatureGeneration) {
                    lineage.representativeCellId = group.representativeCellId;
                    lineage.maxCreatureGeneration = group.maxCreatureGeneration;
                }
            }
            lineage.numCreatures += group.numCreatures;
            lineage.numGenomes += group.numGenomes;
            lineage.sumCreatureCells += group.sumCreatureCells;
            lineage.sumCreatureGenerations += group.sumCreatureGenerations;
            lineage.sumGenomeNodes += group.sumGenomeNodes;
            lineage.sumMutationRates += group.sumMutationRates;
            lineage.sumCreatureEnergy += group.sumCreatureEnergy;
            lineage.numBodyForms += group.numBodyForms;
            lineage.numCreatedCreatures += group.numCreatedCreatures;
            lineage.totalMutations += group.totalMutations;
            lineage.totalAttackedEnergy += group.totalAttackedEnergy;
            lineage.totalMuscleActivity += group.totalMuscleActivity;
        }
        return result;
    }
}

void SimulationStatistics::init()
{
    CudaMemoryManager::getInstance().acquireMemory<StatisticsControl>(1, _control);
    CudaMemoryManager::getInstance().acquireMemory<TimestepStatistics>(1, _timestepStatistics);
    CudaMemoryManager::getInstance().acquireMemory<LineageStatisticsEntry>(LineageStatisticsEntriesCapacity, _lineageStatisticsEntries);
    _lineageMap.init();
    for (auto& map : _accumulatorMaps) {
        map.init();
    }

    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_control, 0, sizeof(StatisticsControl)));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_timestepStatistics, 0, sizeof(TimestepStatistics)));
}

void SimulationStatistics::free()
{
    CudaMemoryManager::getInstance().freeMemory(_control);
    CudaMemoryManager::getInstance().freeMemory(_timestepStatistics);
    CudaMemoryManager::getInstance().freeMemory(_lineageStatisticsEntries);
    _lineageMap.free();
    for (auto& map : _accumulatorMaps) {
        map.free();
    }
}

StatisticsEntry SimulationStatistics::getStatisticsEntry() const
{
    OverallStatistics overall;
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&overall, &_timestepStatistics->overall, sizeof(OverallStatistics), cudaMemcpyDeviceToHost));

    StatisticsEntry result;
    result.objectStatistics = overall.objectStatistics;
    std::ranges::copy(overall.numBodyFormsByColorBitset, result.numBodyFormsByColorBitset.begin());

    auto numEntries = std::min(readControl().numCompactedLineageEntries, static_cast<uint32_t>(LineageStatisticsEntriesCapacity));
    result.colorGroupEntries.resize(numEntries);
    if (numEntries > 0) {
        CHECK_FOR_DEVICE_ERRORS(
            cudaMemcpy(result.colorGroupEntries.data(), _lineageStatisticsEntries, sizeof(LineageStatisticsEntry) * numEntries, cudaMemcpyDeviceToHost));
    }
    std::ranges::sort(result.colorGroupEntries, [](auto const& lhs, auto const& rhs) {
        return std::tie(lhs.lineageId, lhs.colorBitset) < std::tie(rhs.lineageId, rhs.colorBitset);
    });
    result.lineageEntries = aggregateLineages(result.colorGroupEntries);
    return result;
}

bool SimulationStatistics::isLineageAccumulatorGCNeeded() const
{
    auto numUsedSlots = _accumulatorMaps[readControl().activeAccumulatorMapIndex].readNumUsedSlots();
    return numUsedSlots > static_cast<uint32_t>(AccumulatorMap::Capacity * AccumulatorGCLoadFactor);
}

SimulationStatistics::StatisticsControl SimulationStatistics::readControl() const
{
    StatisticsControl result;
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, _control, sizeof(StatisticsControl), cudaMemcpyDeviceToHost));
    return result;
}
