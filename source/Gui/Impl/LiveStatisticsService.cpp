#include "LiveStatisticsService.h"

#include <algorithm>
#include <ranges>
#include <utility>

#include <Base/Definitions.h>

#include <Engine/Interface/StatisticsConverterService.h>

namespace
{
    auto constexpr MaxSampleCount = 20000;  // Hard cap to bound memory when the simulation stalls

    void discardColorGroups(DataPointCollection& dataPoint)
    {
        if (!dataPoint.lineageColorGroups.empty()) {
            std::exchange(dataPoint.lineageColorGroups, {});  // Unlike clear(), this also releases the buckets
        }
    }
}

void LiveStatisticsService::addDataPoint(LiveStatisticsHistory& history, StatisticsEntry const& statisticsEntry, uint64_t timestep)
{
    discardFuture(history, toDouble(timestep));
    truncate(history);

    auto newDataPoint = StatisticsConverterService::get().convert(statisticsEntry, timestep);
    _extinctLineageAccumulator.addExtinctLineageValues(newDataPoint);
    history.getDataRef().emplace_back(newDataPoint);
    discardOutdatedColorGroups(history);
}

void LiveStatisticsService::clear(LiveStatisticsHistory& history)
{
    history.getDataRef().clear();
    _extinctLineageAccumulator.reset();
}

void LiveStatisticsService::discardFuture(LiveStatisticsHistory& history, double timestep)
{
    // A flashback or step back moves the time backwards without starting a new session; the samples of the discarded
    // future would otherwise overlap the new ones in the plots and serve as rate references with negative time deltas
    auto& dataPoints = history.getDataRef();
    if (dataPoints.empty() || dataPoints.back().timestep <= timestep) {
        return;
    }
    std::erase_if(dataPoints, [&](DataPointCollection const& dataPoint) { return dataPoint.timestep > timestep; });

    // The archived counters of extinct lineages belong to the discarded future
    _extinctLineageAccumulator.reset();
}

void LiveStatisticsService::truncate(LiveStatisticsHistory& history)
{
    // Keep the samples of the "Last time steps" window, with a hard count cap to bound memory if the
    // simulation stalls (timestep barely advancing over real time)
    auto& dataPoints = history.getDataRef();
    if (dataPoints.size() <= 1) {
        return;
    }
    auto const& back = dataPoints.back();

    size_t windowStartIndex = 0;  // Oldest sample still needed by the window
    while (windowStartIndex + 1 < dataPoints.size() && back.timestep - dataPoints.at(windowStartIndex).timestep > MaxLiveSteps) {
        ++windowStartIndex;
    }

    // Also keep a rate reference for the oldest sample of the window; otherwise the rate plots would start
    // with a gap once the window is set to its maximum span
    auto firstIndex = windowStartIndex;
    while (firstIndex > 0 && dataPoints.at(firstIndex).timestep + RateAveragingTimesteps > dataPoints.at(windowStartIndex).timestep) {
        --firstIndex;
    }
    if (toInt(dataPoints.size()) > MaxSampleCount) {
        firstIndex = std::max(firstIndex, dataPoints.size() - MaxSampleCount);
    }
    dataPoints.erase(dataPoints.begin(), dataPoints.begin() + firstIndex);
}

void LiveStatisticsService::discardOutdatedColorGroups(LiveStatisticsHistory& history)
{
    // The color groups are only needed for the current values of the lineage table, which refer to the newest sample
    // and its rate reference; the older samples would otherwise multiply the memory consumption. While the timestep
    // does not advance, e.g. in pause mode, each sample replaces its predecessor as a rate reference.
    auto& dataPoints = history.getDataRef();
    if (dataPoints.size() >= 2) {
        auto& previousDataPoint = dataPoints.at(dataPoints.size() - 2);
        if (previousDataPoint.timestep == dataPoints.back().timestep) {
            discardColorGroups(previousDataPoint);
        }
    }
    auto rateReferenceTimestep = dataPoints.back().timestep - RateAveragingTimesteps;
    for (auto&& [dataPoint, nextDataPoint] : std::views::zip(dataPoints, dataPoints | std::views::drop(1))) {
        if (nextDataPoint.timestep > rateReferenceTimestep) {
            break;
        }
        discardColorGroups(dataPoint);
    }
}
