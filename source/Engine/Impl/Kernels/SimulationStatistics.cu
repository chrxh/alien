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

StatisticsEntry SimulationStatistics::getStatisticsEntry() const
{
    StatisticsEntry result;
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result.objectStatistics, _objectStatisticsEntry, sizeof(ObjectStatisticsEntry), cudaMemcpyDeviceToHost));

    auto numEntries = std::min(readControl().numCompactedLineageEntries, static_cast<uint32_t>(LineageStatisticsEntriesCapacity));
    result.colorGroupEntries.resize(numEntries);
    if (numEntries > 0) {
        CHECK_FOR_DEVICE_ERRORS(
            cudaMemcpy(result.colorGroupEntries.data(), _lineageStatisticsEntries, sizeof(LineageStatisticsEntry) * numEntries, cudaMemcpyDeviceToHost));
    }
    processLineageEntries(result);
    return result;
}

bool SimulationStatistics::isLineageAccumulatorGCNeeded() const
{
    return isGCNeeded(_accumulatorMaps[readControl().activeAccumulatorMapIndex].readNumUsedSlots());
}

#ifdef USE_WEBGPU
namespace
{
    enum DownloadedRegion
    {
        DownloadedRegion_Control,
        DownloadedRegion_ObjectStatistics,
        DownloadedRegion_NumUsedSlots,
        DownloadedRegion_LineageEntries = DownloadedRegion_NumUsedSlots + 2
    };
}

SimulationStatistics::Download SimulationStatistics::startDownload(uint32_t numExpectedLineageEntries) const
{
    Download result;
    result.maxLineageEntries = std::min(numExpectedLineageEntries, static_cast<uint32_t>(LineageStatisticsEntriesCapacity));
    result.content.add(_control, sizeof(StatisticsControl));
    result.content.add(_objectStatisticsEntry, sizeof(ObjectStatisticsEntry));
    for (auto const& map : _accumulatorMaps) {
        result.content.add(map.getNumUsedSlotsPointer(), sizeof(uint32_t));
    }
    result.content.add(_lineageStatisticsEntries, sizeof(LineageStatisticsEntry) * result.maxLineageEntries);
    result.content.start();
    return result;
}

StatisticsEntry SimulationStatistics::getStatisticsEntry(Download& download) const
{
    CHECK_FOR_DEVICE_ERRORS(download.content.wait());

    auto numEntries = static_cast<StatisticsControl const*>(download.content.getContent(DownloadedRegion_Control))->numCompactedLineageEntries;
    if (numEntries > download.maxLineageEntries) {
        return getStatisticsEntry();
    }
    StatisticsEntry result;
    result.objectStatistics = *static_cast<ObjectStatisticsEntry const*>(download.content.getContent(DownloadedRegion_ObjectStatistics));
    auto entries = static_cast<LineageStatisticsEntry const*>(download.content.getContent(DownloadedRegion_LineageEntries));
    result.colorGroupEntries.assign(entries, entries + numEntries);
    processLineageEntries(result);
    return result;
}

bool SimulationStatistics::isLineageAccumulatorGCNeeded(Download const& download)
{
    auto activeMapIndex = static_cast<StatisticsControl const*>(download.content.getContent(DownloadedRegion_Control))->activeAccumulatorMapIndex;
    return isGCNeeded(*static_cast<uint32_t const*>(download.content.getContent(DownloadedRegion_NumUsedSlots + activeMapIndex)));
}
#endif

void SimulationStatistics::processLineageEntries(StatisticsEntry& entry)
{
    std::ranges::sort(entry.colorGroupEntries, [](auto const& lhs, auto const& rhs) {
        return std::tie(lhs.lineageId, lhs.colorBitset) < std::tie(rhs.lineageId, rhs.colorBitset);
    });
    entry.lineageEntries = aggregateLineages(entry.colorGroupEntries);
}

bool SimulationStatistics::isGCNeeded(uint32_t numUsedSlots)
{
    return numUsedSlots > static_cast<uint32_t>(AccumulatorMap::Capacity * AccumulatorGCLoadFactor);
}

SimulationStatistics::StatisticsControl SimulationStatistics::readControl() const
{
    StatisticsControl result;
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, _control, sizeof(StatisticsControl), cudaMemcpyDeviceToHost));
    return result;
}
