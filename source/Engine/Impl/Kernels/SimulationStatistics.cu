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
            lineage.numOverallBodyForms += group.numOverallBodyForms;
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
    CudaMemoryManager::getInstance().acquireMemory<ObjectStatisticsEntry>(1, _objectStatisticsEntry);
    CudaMemoryManager::getInstance().acquireMemory<LineageStatisticsEntry>(LineageStatisticsEntriesCapacity, _lineageStatisticsEntries);
    _lineageMap.init();
    for (auto& map : _accumulatorMaps) {
        map.init();
    }

    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_control, 0, sizeof(StatisticsControl)));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_objectStatisticsEntry, 0, sizeof(ObjectStatisticsEntry)));
}

void SimulationStatistics::free()
{
    CudaMemoryManager::getInstance().freeMemory(_control);
    CudaMemoryManager::getInstance().freeMemory(_objectStatisticsEntry);
    CudaMemoryManager::getInstance().freeMemory(_lineageStatisticsEntries);
    _lineageMap.free();
    for (auto& map : _accumulatorMaps) {
        map.free();
    }
}

std::shared_ptr<SimulationStatistics::Download> SimulationStatistics::startDownload(uint32_t numExpectedLineageEntries) const
{
    auto result = std::make_shared<Download>();
    result->lineageEntries.resize(std::min(numExpectedLineageEntries, static_cast<uint32_t>(LineageStatisticsEntriesCapacity)));

    auto download = [](void* target, void const* source, size_t size) {
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpyAsync(target, source, size, cudaMemcpyDeviceToHost, nullptr));
    };
    download(&result->control, _control, sizeof(StatisticsControl));
    download(&result->objectStatistics, _objectStatisticsEntry, sizeof(ObjectStatisticsEntry));
    for (size_t i = 0; i < result->numUsedAccumulatorSlots.size(); ++i) {
        download(&result->numUsedAccumulatorSlots.at(i), _accumulatorMaps[i].getNumUsedSlotsPointer(), sizeof(uint32_t));
    }
    download(result->lineageEntries.data(), _lineageStatisticsEntries, sizeof(LineageStatisticsEntry) * result->lineageEntries.size());
    result->event.record(nullptr);
    return result;
}

StatisticsEntry SimulationStatistics::getStatisticsEntry(Download const& download) const
{
    download.event.wait();

    StatisticsEntry result;
    result.objectStatistics = download.objectStatistics;
    result.colorGroupEntries = download.lineageEntries;

    auto numDownloadedEntries = result.colorGroupEntries.size();
    result.colorGroupEntries.resize(std::min(download.control.numCompactedLineageEntries, static_cast<uint32_t>(LineageStatisticsEntriesCapacity)));
    if (result.colorGroupEntries.size() > numDownloadedEntries) {
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(
            result.colorGroupEntries.data(),
            _lineageStatisticsEntries,
            sizeof(LineageStatisticsEntry) * result.colorGroupEntries.size(),
            cudaMemcpyDeviceToHost));
    }
    std::ranges::sort(result.colorGroupEntries, [](auto const& lhs, auto const& rhs) {
        return std::tie(lhs.lineageId, lhs.colorBitset) < std::tie(rhs.lineageId, rhs.colorBitset);
    });
    result.lineageEntries = aggregateLineages(result.colorGroupEntries);
    return result;
}

bool SimulationStatistics::isLineageAccumulatorGCNeeded(Download const& download)
{
    return download.numUsedAccumulatorSlots.at(download.control.activeAccumulatorMapIndex)
        > static_cast<uint32_t>(AccumulatorMap::Capacity * AccumulatorGCLoadFactor);
}
