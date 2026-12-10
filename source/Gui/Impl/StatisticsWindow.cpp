#include "StatisticsWindow.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <ctime>
#include <limits>
#include <ranges>
#include <utility>
#include <cstdio>

#include <imgui.h>
#include <implot.h>

#include <Fonts/IconsFontAwesome5.h>

#include <Base/Definitions.h>
#include <Base/GlobalSettings.h>
#include <Base/StringHelper.h>

#include <Data/Descs.h>
#include <Data/ObjectColoring.h>
#include <Data/SimulationParametersTypes.h>

#include <Engine/Interface/SimulationFacade.h>

#include "AlienGui.h"
#include "GenomeEditorWindow.h"
#include "LiveStatisticsService.h"
#include "OverlayController.h"
#include "StyleService.h"

namespace
{
    auto constexpr LiveStatisticsDeltaTime = 50;  // In millisec
    auto constexpr RateAveragingTimesteps = LiveStatisticsService::RateAveragingTimesteps;

    int constexpr AllColorsFilter = (1 << MAX_COLORS) - 1;
    auto constexpr FilterChipPadding = 8.0f;
    auto constexpr FilterChipSpacing = 6.0f;
    auto constexpr FilterChipSwatchTextSpacing = 6.0f;
    auto constexpr LineageChipSize = 11.0f;
    auto constexpr LineageChipSpacing = 6.0f;
    auto constexpr LineageHueShift = 0.03f;    // Hue offset between consecutive plot rows of a lineage
    auto constexpr LineageBrightening = 1.5f;  // The identifying colors of the renderer are too dark on the dark GUI background
    auto constexpr LineageSaturationFactor = 0.85f;
    auto constexpr SwatchSize = 11.0f;
    auto constexpr SwatchGap = 3.0f;
    auto constexpr SwatchGaugeBackgroundAlpha = 0.3f;
    auto constexpr SwatchGaugeOutlineAlpha = 0.85f;

    int constexpr LineageColumn = 0;
    int constexpr CustomizationsColumn = 1;
    int constexpr FirstMetricColumn = 2;
    int constexpr NumColumns = FirstMetricColumn + StatisticsWindow::NumMetrics;
    int constexpr CreaturesMetric = 0;
    auto constexpr PlotLabelColumnWidth = 150.0f;
    auto constexpr MinPlotHeight = 40.0f;
    auto constexpr MaxPlotHeight = 300.0f;
    auto constexpr TimeAxisExtraHeight = 20.0f;
    auto constexpr DefaultTimelinesHeight = 380.0f;
    auto constexpr MinTimelinesHeight = 100.0f;
    auto constexpr MinLineageTableHeight = 40.0f;
    auto constexpr SeparatorHeight = 5.0f;  // Height of AlienGui::MovableHorizontalSeparator

    struct MetricDef
    {
        char const* tableHeader;
        char const* plotName;
        int tableDecimals;
        int plotDecimals;
        float tableColumnWidth;
    };

    // The last four metrics are rates per 1K time steps, both in the table and in the timeline plots;
    // the attack and muscle rates are additionally averaged over the creatures
    MetricDef const Metrics[StatisticsWindow::NumMetrics] = {
        {"Creatures", "Creatures", 0, 0, 140.0f},
        {"Avg cells", "Avg cells", 1, 1, 82.0f},
        {"Avg nodes", "Avg nodes", 1, 1, 82.0f},
        {"Avg generation", "Avg generation", 0, 0, 105.0f},
        {"Avg mut. rate", "Avg mutation rate", 4, 4, 105.0f},
        {"Internal energy", "Internal energy", 0, 0, 105.0f},
        {"Created /1K", "Created /1K", 2, 2, 105.0f},
        {"Mutations /1K", "Mutations /1K", 4, 4, 105.0f},
        {"Avg attacks /1K", "Avg attacks /1K", 2, 2, 105.0f},
        {"Avg muscles /1K", "Avg muscles /1K", 2, 2, 105.0f},
    };

    ImColor toImColor(uint32_t rgb)
    {
        return ImColor(toInt((rgb >> 16) & 0xff), toInt((rgb >> 8) & 0xff), toInt(rgb & 0xff));
    }

    ImColor getLineageColor(int64_t lineageId, int hueShiftSteps = 0)
    {
        auto rgb = ObjectColoring::getColorFromId(toUInt32(lineageId));
        float h, s, v;
        ObjectColoring::rgbToHsv(toFloat((rgb >> 16) & 0xff) / 255.0f, toFloat((rgb >> 8) & 0xff) / 255.0f, toFloat(rgb & 0xff) / 255.0f, h, s, v);
        h = std::fmod(h + toFloat(hueShiftSteps) * LineageHueShift, 1.0f);
        return ImColor::HSV(h, s * LineageSaturationFactor, std::min(1.0f, v * LineageBrightening));
    }

    ImColor getOverallPlotColor(int metricIndex)
    {
        return ImColor(ImPlot::GetColormapColor(metricIndex % ImPlot::GetColormapSize(ImPlotColormap_Cool), ImPlotColormap_Cool));
    }

    ImColor getPlotColor(int64_t lineageId, int metricIndex)
    {
        return lineageId < 0 ? getOverallPlotColor(metricIndex) : getLineageColor(lineageId, metricIndex);
    }

    std::string formatMetricValue(double value, int decimals)
    {
        if (std::isnan(value)) {
            return "-";
        }
        if (value >= toDouble(Infinity<float>::value)) {  // Parameters use FLT_MAX to represent infinity
            return "infinity";
        }
        return StringHelper::format(value, decimals);
    }

    std::string convertSystemClockToString(double systemClock)
    {
        auto time_t = static_cast<std::time_t>(systemClock);
        std::tm* tm = std::localtime(&time_t);

        char buffer[100];
        std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", tm);
        return std::string(buffer);
    }

    void rightAlignedText(std::string const& text, float rightMargin = 0.0f)
    {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x - rightMargin);
        ImGui::TextUnformatted(text.c_str());
    }

    ImColor withAlpha(ImColor color, float alpha)
    {
        color.Value.w = alpha;
        return color;
    }

    // A color that only some of the creatures have is drawn as a gauge that their share fills from the bottom
    void drawColorSwatch(ImDrawList* drawList, ImVec2 const& pos, uint32_t rgb, double share)
    {
        auto size = scale(SwatchSize);
        auto rounding = scale(3.0f);
        auto maxPos = ImVec2{pos.x + size, pos.y + size};
        auto color = toImColor(rgb);
        if (share >= 1.0) {
            drawList->AddRectFilled(pos, maxPos, color, rounding);
            return;
        }
        drawList->AddRectFilled(pos, maxPos, withAlpha(color, SwatchGaugeBackgroundAlpha), rounding);
        drawList->PushClipRect({pos.x, maxPos.y - size * toFloat(share)}, maxPos, true);
        drawList->AddRectFilled(pos, maxPos, color, rounding);
        drawList->PopClipRect();
        drawList->AddRect(pos, maxPos, withAlpha(color, SwatchGaugeOutlineAlpha), rounding);
    }

    float drawColorSwatches(
        ImDrawList* drawList,
        ImVec2 const& pos,
        int colorBitset,
        float lineHeight,
        std::array<uint32_t, MAX_COLORS> const& cellColors,
        float maxX = FLT_MAX,
        bool rightAligned = false,
        StatisticsWindow::ColorDistribution const* colorDistribution = nullptr)
    {
        auto swatchSize = scale(SwatchSize);
        auto gap = scale(SwatchGap);
        auto offsetY = (lineHeight - swatchSize) / 2;
        auto count = std::popcount(static_cast<unsigned>(colorBitset) & ((1u << MAX_COLORS) - 1));
        auto startX = pos.x;
        if (rightAligned && count > 0) {
            auto swatchesWidth = count * swatchSize + (count - 1) * gap;
            startX = std::max(pos.x, maxX - swatchesWidth);
        }
        auto x = startX;
        drawList->PushClipRect({pos.x, pos.y}, {maxX, pos.y + lineHeight}, true);
        for (int i = 0; i < MAX_COLORS; ++i) {
            if (colorBitset & (1 << i)) {
                drawColorSwatch(drawList, {x, pos.y + offsetY}, cellColors.at(i), colorDistribution ? colorDistribution->getShare(i) : 1.0);
                x += swatchSize + gap;
            }
        }
        drawList->PopClipRect();
        return x - startX;
    }

    // The accumulated statistics restart at zero when a saved simulation is loaded, which makes the rate incomputable
    // for the samples whose reference still lies before the loading; NaN lets the callers hold the last known rate
    double calcRate(double accumValue, double lastAccumValue, double delta)
    {
        if (delta <= 0 || accumValue < lastAccumValue) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return (accumValue - lastAccumValue) / delta;
    }

    // Holds the last known value as long as the metric is not computable; a leading gap remains unset
    void appendMetricValue(std::vector<double>& series, double value)
    {
        series.emplace_back(std::isnan(value) && !series.empty() ? series.back() : value);
    }

    std::unordered_map<uint32_t, ColorOverallDataPoint> const& overallDataOf(DataPointCollection const& sample)
    {
        return sample.overall;
    }

    std::unordered_map<uint32_t, ColorOverallDataPoint> const& overallDataOf(ColorSamples const& sample)
    {
        return sample.data;
    }

    // Works on any data point that carries the aggregatable creature fields (LineageDataPoint or the
    // summed per-color ColorOverallDataPoint), so the same metric derivation serves single lineages and
    // color-filtered overall statistics
    template <typename DataPoint>
    double getAggregatableMetricValue(DataPoint const& entry, DataPoint const* lastEntry, double rateDelta, int metricIndex)
    {
        switch (metricIndex) {
        case 0:
            return entry.numCreatures;
        case 1:
            return entry.numCreatures > 0 ? entry.sumCreatureCells / entry.numCreatures : 0.0;
        case 2:
            return entry.numGenomes > 0 ? entry.sumGenomeNodes / entry.numGenomes : 0.0;
        case 3:
            return entry.numCreatures > 0 ? entry.sumCreatureGenerations / entry.numCreatures : 0.0;
        case 4:
            return entry.numGenomes > 0 ? entry.sumMutationRates / entry.numGenomes : 0.0;
        case 5:
            return entry.sumCreatureEnergy;
        case 6:
            return lastEntry ? calcRate(entry.numCreatedCreatures, lastEntry->numCreatedCreatures, rateDelta) : std::numeric_limits<double>::quiet_NaN();
        case 7:
            return lastEntry ? calcRate(entry.totalMutations, lastEntry->totalMutations, rateDelta) : std::numeric_limits<double>::quiet_NaN();
        case 8:
            return lastEntry && entry.numCreatures > 0 ? calcRate(entry.totalAttackedEnergy, lastEntry->totalAttackedEnergy, rateDelta) / entry.numCreatures
                                                       : std::numeric_limits<double>::quiet_NaN();
        case 9:
            return lastEntry && entry.numCreatures > 0 ? calcRate(entry.totalMuscleActivity, lastEntry->totalMuscleActivity, rateDelta) / entry.numCreatures
                                                       : std::numeric_limits<double>::quiet_NaN();
        default:
            return 0.0;
        }
    }

    double getLineageSampleMetricValue(LineageSample const& sample, LineageSample const* referenceSample, int metricIndex)
    {
        auto deltaKSteps = referenceSample ? (sample.timestep - referenceSample->timestep) / 1000.0 : 0.0;
        return getAggregatableMetricValue(sample.data, referenceSample ? &referenceSample->data : nullptr, deltaKSteps, metricIndex);
    }

    // A creature passes if its genome has no colors outside the filter
    bool passesColorFilter(int colorBitset, int colorFilter)
    {
        return (colorBitset & ~colorFilter) == 0;
    }

    // Sum of the per-color buckets that pass the filter; every creature falls into exactly one bucket
    ColorOverallDataPoint aggregateFilteredColors(std::unordered_map<uint32_t, ColorOverallDataPoint> const& data, int colorFilter)
    {
        ColorOverallDataPoint result;
        for (auto const& [colorBitset, dataPoint] : data) {
            if (passesColorFilter(static_cast<int>(colorBitset), colorFilter)) {
                result = result + dataPoint;
            }
        }
        return result;
    }

    template <typename Sample>
    double getFilteredOverallMetricValue(Sample const& sample, Sample const* referenceSample, int colorFilter, int metricIndex)
    {
        auto aggregate = aggregateFilteredColors(overallDataOf(sample), colorFilter);
        ColorOverallDataPoint referenceAggregate;
        ColorOverallDataPoint const* reference = nullptr;
        auto deltaKSteps = 0.0;
        if (referenceSample) {
            referenceAggregate = aggregateFilteredColors(overallDataOf(*referenceSample), colorFilter);
            reference = &referenceAggregate;
            deltaKSteps = (sample.timestep - referenceSample->timestep) / 1000.0;
        }
        return getAggregatableMetricValue(aggregate, reference, deltaKSteps, metricIndex);
    }

    LineageDataPoint const* findLineageEntry(DataPointCollection const& sample, uint32_t lineageId)
    {
        auto it = sample.lineages.find(lineageId);
        return it != sample.lineages.end() ? &it->second : nullptr;
    }

    // Sum over the creatures of a lineage that pass the filter; empty if the sample holds no data of the lineage
    std::optional<LineageDataPoint> getFilteredLineageEntry(DataPointCollection const& sample, uint32_t lineageId, int colorFilter)
    {
        if (colorFilter == AllColorsFilter) {
            if (auto const* entry = findLineageEntry(sample, lineageId)) {
                return *entry;
            }
            return std::nullopt;
        }
        auto colorGroupsIt = sample.lineageColorGroups.find(lineageId);
        if (colorGroupsIt == sample.lineageColorGroups.end()) {
            return std::nullopt;
        }
        LineageDataPoint result;
        for (auto const& colorGroup : colorGroupsIt->second) {
            if (passesColorFilter(toInt(colorGroup.colorBitset), colorFilter)) {
                result = result + colorGroup;
            }
        }
        return result;
    }

    int formatTimestepsInThousands(double value, char* buff, int size, void*)
    {
        return snprintf(buff, size, "%s", StringHelper::formatInThousands(value).c_str());
    }

    // Most recent sample that is at least RateAveragingTimesteps older; falls back to the oldest sample
    size_t findRateReferenceIndex(std::vector<DataPointCollection> const& history, double timestep)
    {
        size_t result = 0;
        for (size_t i = 0; i < history.size(); ++i) {
            if (history.at(i).timestep + RateAveragingTimesteps > timestep) {
                break;
            }
            result = i;
        }
        return result;
    }

    // Builds the x points and metric series of one timeline; reference samples for the rate metrics are selected
    // via a trailing window of RateAveragingTimesteps time steps
    template <typename Target, typename Sample, typename MetricEvaluator>
    void buildPlotSeries(Target& target, std::vector<Sample> const& source, size_t firstIndex, MetricEvaluator const& evaluateMetric)
    {
        target.series = {};
        target.timePoints.clear();
        target.systemClockPoints.clear();

        size_t referenceIndex = 0;  // Reference samples may also lie before the visible range
        for (auto sampleIndex = firstIndex; sampleIndex < source.size(); ++sampleIndex) {
            auto const& sample = source.at(sampleIndex);
            while (referenceIndex + 1 < sampleIndex && source.at(referenceIndex + 1).timestep + RateAveragingTimesteps <= sample.timestep) {
                ++referenceIndex;
            }
            // Rates over references younger than the averaging window would produce spikes at the left plot border; NaN suppresses those samples
            auto const& referenceSample = source.at(referenceIndex);
            auto referenceIsOldEnough = referenceIndex < sampleIndex && referenceSample.timestep + RateAveragingTimesteps <= sample.timestep;
            auto const* reference = referenceIsOldEnough ? &referenceSample : nullptr;
            target.timePoints.emplace_back(sample.timestep);
            target.systemClockPoints.emplace_back(sample.systemClock);
            for (int i = 0; i < StatisticsWindow::NumMetrics; ++i) {
                appendMetricValue(target.series.at(i), evaluateMetric(sample, reference, i));
            }
        }
    }
}

void StatisticsWindow::ColorDistribution::add(uint32_t genomeColorBitset, double numCreaturesWithGenomeColors)
{
    for (auto&& [color, value] : numCreaturesWithColor | std::views::enumerate) {
        if ((genomeColorBitset & (1u << color)) != 0) {
            value += numCreaturesWithGenomeColors;
        }
    }
    numCreatures += numCreaturesWithGenomeColors;
}

double StatisticsWindow::ColorDistribution::getShare(int color) const
{
    return numCreatures > 0 ? numCreaturesWithColor.at(color) / numCreatures : 0.0;
}

StatisticsWindow::StatisticsWindow()
    : AlienWindow("Statistics", "windows.statistics", false, true, {60.0f, 60.0f}, {700.0f, 910.0f}, {700.0f, 500.0f})
{}

void StatisticsWindow::initIntern()
{
    _timelinesHeight = GlobalSettings::get().getValue("windows.statistics.timelines height", scale(DefaultTimelinesHeight))
        * WindowController::get().getContentScaleCorrection();
    _timelineMode = GlobalSettings::get().getValue("windows.statistics.timeline mode", _timelineMode);
    _lastSteps = GlobalSettings::get().getValue("windows.statistics.last steps", _lastSteps);
    _plotHeight = GlobalSettings::get().getValue("windows.statistics.plot height", _plotHeight);
    _colorFilter = GlobalSettings::get().getValue("windows.statistics.color filter", _colorFilter);
    if (_colorFilter == 0) {  // An empty filter would show no lineages after a restart
        _colorFilter = AllColorsFilter;
    }
    _sortColumnIndex = GlobalSettings::get().getValue("windows.statistics.sort column", _sortColumnIndex);
    _sortAscending = GlobalSettings::get().getValue("windows.statistics.sort ascending", _sortAscending);
    validateAndCorrect();
}

void StatisticsWindow::shutdownIntern()
{
    GlobalSettings::get().setValue("windows.statistics.timelines height", _timelinesHeight);
    GlobalSettings::get().setValue("windows.statistics.timeline mode", _timelineMode);
    GlobalSettings::get().setValue("windows.statistics.last steps", _lastSteps);
    GlobalSettings::get().setValue("windows.statistics.plot height", _plotHeight);
    GlobalSettings::get().setValue("windows.statistics.color filter", _colorFilter);
    GlobalSettings::get().setValue("windows.statistics.sort column", _sortColumnIndex);
    GlobalSettings::get().setValue("windows.statistics.sort ascending", _sortAscending);
}

void StatisticsWindow::processBackground()
{
    auto timepoint = std::chrono::steady_clock::now();
    auto duration =
        _lastTimepoint.has_value() ? static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(timepoint - *_lastTimepoint).count()) : 0;
    if (_lastTimepoint && duration <= LiveStatisticsDeltaTime) {
        return;
    }
    _lastTimepoint = timepoint;

    auto sessionId = _SimulationFacade::get()->getSessionId();
    if (_lastSessionId.has_value() && *_lastSessionId != sessionId) {
        LiveStatisticsService::get().clear(_liveHistory);
    }
    _lastSessionId = sessionId;

    auto statisticsEntry = _SimulationFacade::get()->getStatisticsEntry();
    _lastStatisticsEntry = statisticsEntry;  // Latest raw snapshot for the header cards
    LiveStatisticsService::get().addDataPoint(_liveHistory, statisticsEntry, _SimulationFacade::get()->getCurrentTimestep());
}

void StatisticsWindow::processIntern()
{
    // Scale the plot section proportionally when the window is resized
    auto windowHeight = ImGui::GetWindowSize().y;
    if (_lastWindowHeight.has_value() && *_lastWindowHeight > 0 && *_lastWindowHeight != windowHeight) {
        _timelinesHeight *= windowHeight / *_lastWindowHeight;
        validateAndCorrect();
    }
    _lastWindowHeight = windowHeight;

    updateCellColors();
    updateDisplayData();
    processHeader();
    processFilterBar();
    limitTimelinesHeight();

    if (ImGui::BeginChild("##lineageTable", {0, -_timelinesHeight})) {
        processLineageTable();
    }
    ImGui::EndChild();

    AlienGui::MovableHorizontalSeparator(AlienGui::MovableHorizontalSeparatorParameters().additive(false), _timelinesHeight);

    // Apply selection changes from the table immediately; otherwise the plots are empty for one frame
    updateDisplayData();

    if (ImGui::BeginChild("##timelineSection", {0, 0})) {
        processTimelineSection();
    }
    ImGui::EndChild();
}

void StatisticsWindow::updateCellColors()
{
    auto const& customizationColors = _SimulationFacade::get()->getSimulationParameters().customizationColors.value;
    for (int i = 0; i < MAX_COLORS; ++i) {
        _cellColors.at(i) = customizationColors.values[i].toRgbColor();
    }
}

void StatisticsWindow::updateDisplayData()
{
    updateTableData();
    updatePlotData();
}

void StatisticsWindow::updateTableData()
{
    auto const& liveHistory = _liveHistory.getDataRef();
    auto liveBackTimestep = !liveHistory.empty() ? liveHistory.back().timestep : -1.0;
    if (_lastTableTimestep.has_value() && *_lastTableTimestep == liveBackTimestep && _lastTableColorFilter == _colorFilter) {
        return;
    }
    _lastTableTimestep = liveBackTimestep;
    _lastTableColorFilter = _colorFilter;

    // Table rows from the latest live sample (rates per 1K time steps)
    _lineages.clear();
    _numLineagesByColor.fill(0);
    if (liveHistory.empty()) {
        return;
    }
    auto const& lastSample = liveHistory.back();
    auto referenceIndex = findRateReferenceIndex(liveHistory, lastSample.timestep);
    auto addCreatures = [this](LineageDisplayData& displayData, uint32_t genomeColorBitset, double numCreatures) {
        if (numCreatures == 0) {
            return;
        }
        if (passesColorFilter(toInt(genomeColorBitset), _colorFilter)) {
            displayData.colorBitset |= toInt(genomeColorBitset);
            displayData.colorDistribution.add(genomeColorBitset, numCreatures);
        } else {
            displayData.excludedCreatures.add(genomeColorBitset, numCreatures);
        }
    };
    for (auto const& [lineageId, lineageEntry] : lastSample.lineages) {
        for (auto&& [color, numLineages] : _numLineagesByColor | std::views::enumerate) {
            if ((lineageEntry.colorBitset & (1u << color)) != 0) {
                ++numLineages;
            }
        }

        // A lineage is listed if at least one of its creatures passes the color filter, and only these creatures are counted
        auto entry = getFilteredLineageEntry(lastSample, lineageId, _colorFilter);
        if (!entry || entry->numCreatures == 0) {
            continue;
        }
        LineageDisplayData lineage;
        lineage.id = toInt(lineageId);
        lineage.representativeCellId = entry->representativeCellId;
        if (auto colorGroupsIt = lastSample.lineageColorGroups.find(lineageId); colorGroupsIt != lastSample.lineageColorGroups.end()) {
            for (auto const& colorGroup : colorGroupsIt->second) {
                addCreatures(lineage, colorGroup.colorBitset, colorGroup.numCreatures);
            }
        }
        std::optional<LineageDataPoint> referenceEntry;
        auto referenceTimestep = 0.0;
        for (auto sampleIndex = referenceIndex; sampleIndex + 1 < liveHistory.size(); ++sampleIndex) {  // Young lineages: use their oldest sample
            referenceEntry = getFilteredLineageEntry(liveHistory.at(sampleIndex), lineageId, _colorFilter);
            if (referenceEntry) {
                referenceTimestep = liveHistory.at(sampleIndex).timestep;
                break;
            }
        }
        for (int i = 0; i < NumMetrics; ++i) {
            lineage.currentValues.at(i) =
                getAggregatableMetricValue(*entry, referenceEntry ? &*referenceEntry : nullptr, (lastSample.timestep - referenceTimestep) / 1000.0, i);
        }
        _lineages.emplace_back(std::move(lineage));
    }
    sortLineages();

    // Current values for the table summary row
    DataPointCollection const* referenceDataPoints = liveHistory.size() >= 2 ? &liveHistory.at(referenceIndex) : nullptr;
    for (int i = 0; i < NumMetrics; ++i) {
        _allLineages.currentValues.at(i) = getFilteredOverallMetricValue(lastSample, referenceDataPoints, _colorFilter, i);
    }

    _allLineages.colorBitset = 0;
    _allLineages.colorDistribution = {};
    _allLineages.excludedCreatures = {};
    for (auto const& [colorBitset, dataPoint] : lastSample.overall) {
        addCreatures(_allLineages, colorBitset, dataPoint.numCreatures);
    }
}

void StatisticsWindow::sortLineages()
{
    std::sort(_lineages.begin(), _lineages.end(), [column = _sortColumnIndex, ascending = _sortAscending](auto const& lhs, auto const& rhs) {
        if (column == LineageColumn) {
            return ascending ? lhs.id < rhs.id : lhs.id > rhs.id;
        }
        if (column == CustomizationsColumn) {
            if (lhs.colorBitset != rhs.colorBitset) {
                return ascending ? lhs.colorBitset < rhs.colorBitset : lhs.colorBitset > rhs.colorBitset;
            }
            return lhs.id < rhs.id;
        }
        auto lhsValue = lhs.currentValues.at(column - FirstMetricColumn);
        auto rhsValue = rhs.currentValues.at(column - FirstMetricColumn);
        auto lhsIsNan = std::isnan(lhsValue);
        auto rhsIsNan = std::isnan(rhsValue);
        if (lhsIsNan || rhsIsNan) {
            if (lhsIsNan != rhsIsNan) {
                return rhsIsNan;  // Rows without a value are sorted to the bottom
            }
            return lhs.id < rhs.id;
        }
        if (lhsValue != rhsValue) {
            return ascending ? lhsValue < rhsValue : lhsValue > rhsValue;
        }
        return lhs.id < rhs.id;
    });
}

void StatisticsWindow::updatePlotData()
{
    // The long-term history carries per-lineage data and is therefore expensive to copy; process it under its mutex instead
    if (_timelineMode == TimelineMode_EntireHistory) {
        auto const& statisticsHistory = _SimulationFacade::get()->getStatisticsHistory();
        std::lock_guard lock(statisticsHistory.getMutex());
        rebuildPlotSeries(statisticsHistory.getDataRef());
    } else {
        rebuildPlotSeries(_liveHistory.getDataRef());
    }
}

void StatisticsWindow::rebuildPlotSeries(std::vector<DataPointCollection> const& source)
{
    // Rebuild only when the underlying data or view settings have changed
    auto sourceBackTimestep = !source.empty() ? source.back().timestep : -1.0;
    RebuildKey key{_timelineMode, _lastSteps, _colorFilter, sourceBackTimestep, _selectedLineageIds};
    if (_lastRebuildKey && *_lastRebuildKey == key) {
        return;
    }
    _lastRebuildKey = std::move(key);

    size_t firstIndex = 0;
    if (!source.empty()) {
        auto startTimestep = source.back().timestep - toDouble(_lastSteps);
        while (firstIndex < source.size() && source.at(firstIndex).timestep < startTimestep) {
            ++firstIndex;
        }
        // Keep one sample left of the visible range so the lines extend beyond the left plot border
        // (they are clipped there); otherwise a flickering gap remains between border and first sample
        if (firstIndex > 0) {
            --firstIndex;
        }
    }

    // "all lineages" series honoring the color filter (the current values are maintained by updateTableData)
    _allLineages.id = -1;
    buildPlotSeries(_allLineages, source, firstIndex, [colorFilter = _colorFilter](auto const& sample, auto const* reference, int metricIndex) {
        return getFilteredOverallMetricValue(sample, reference, colorFilter, metricIndex);
    });

    // Per-lineage series for the selected lineages
    _plottedLineages.clear();
    for (auto const& selectedId : _selectedLineageIds) {
        LineageDisplayData lineage;
        lineage.id = selectedId;
        struct RateReference
        {
            double timestep = 0;
            LineageDataPoint const* entry = nullptr;
        };
        std::vector<RateReference> rateReferences;  // Already visited samples containing the lineage; may also lie before the visible range
        size_t rateReferenceIndex = 0;
        for (size_t sampleIndex = 0; sampleIndex < source.size(); ++sampleIndex) {
            auto const& sample = source.at(sampleIndex);
            auto const* entry = findLineageEntry(sample, toUInt32(selectedId));
            if (!entry) {
                continue;
            }
            lineage.colorBitset = toInt(entry->colorBitset);
            while (rateReferenceIndex + 1 < rateReferences.size()
                   && rateReferences.at(rateReferenceIndex + 1).timestep + RateAveragingTimesteps <= sample.timestep) {
                ++rateReferenceIndex;
            }
            if (sampleIndex >= firstIndex) {
                lineage.timePoints.emplace_back(sample.timestep);
                lineage.systemClockPoints.emplace_back(sample.systemClock);
                // Rates over references younger than the averaging window would produce spikes at the left plot border; NaN suppresses those samples
                auto referenceIsOldEnough =
                    !rateReferences.empty() && rateReferences.at(rateReferenceIndex).timestep + RateAveragingTimesteps <= sample.timestep;
                auto const* lastEntry = referenceIsOldEnough ? rateReferences.at(rateReferenceIndex).entry : nullptr;
                auto deltaKSteps = referenceIsOldEnough ? (sample.timestep - rateReferences.at(rateReferenceIndex).timestep) / 1000.0 : 0.0;
                for (int i = 0; i < NumMetrics; ++i) {
                    appendMetricValue(lineage.series.at(i), getAggregatableMetricValue(*entry, lastEntry, deltaKSteps, i));
                }
            }
            rateReferences.push_back({sample.timestep, entry});
        }
        if (lineage.colorBitset == 0) {
            for (auto const& tableLineage : _lineages) {
                if (tableLineage.id == selectedId) {
                    lineage.colorBitset = tableLineage.colorBitset;
                }
            }
        }
        _plottedLineages.emplace_back(std::move(lineage));
    }
}

void StatisticsWindow::rebuildPlotSeries(StatisticsHistoryData const& source)
{
    // Rebuild only when the underlying data or view settings have changed; the lineage timelines are
    // sampled independently of the overall timeline and therefore contribute their own back times
    auto sourceBackTimestep = !source.colors.empty() ? source.colors.back().timestep : -1.0;
    std::vector<double> lineageBackTimesteps;
    lineageBackTimesteps.reserve(_selectedLineageIds.size());
    for (auto const& selectedId : _selectedLineageIds) {
        auto timelineIt = source.lineages.find(toUInt32(selectedId));
        lineageBackTimesteps.emplace_back(timelineIt != source.lineages.end() && !timelineIt->second.empty() ? timelineIt->second.back().timestep : -1.0);
    }
    RebuildKey key{_timelineMode, _lastSteps, _colorFilter, sourceBackTimestep, _selectedLineageIds, std::move(lineageBackTimesteps)};
    if (_lastRebuildKey && *_lastRebuildKey == key) {
        return;
    }
    _lastRebuildKey = std::move(key);

    // "all lineages" series honoring the color filter (the current values are maintained by updateTableData)
    _allLineages.id = -1;
    buildPlotSeries(_allLineages, source.colors, 0, [colorFilter = _colorFilter](auto const& sample, auto const* reference, int metricIndex) {
        return getFilteredOverallMetricValue(sample, reference, colorFilter, metricIndex);
    });

    // Per-lineage series for the selected lineages
    _plottedLineages.clear();
    for (auto const& selectedId : _selectedLineageIds) {
        LineageDisplayData lineage;
        lineage.id = selectedId;
        if (auto timelineIt = source.lineages.find(toUInt32(selectedId)); timelineIt != source.lineages.end() && !timelineIt->second.empty()) {
            lineage.colorBitset = toInt(timelineIt->second.back().data.colorBitset);
            buildPlotSeries(lineage, timelineIt->second, 0, getLineageSampleMetricValue);
        }
        if (lineage.colorBitset == 0) {
            for (auto const& tableLineage : _lineages) {
                if (tableLineage.id == selectedId) {
                    lineage.colorBitset = tableLineage.colorBitset;
                }
            }
        }
        _plottedLineages.emplace_back(std::move(lineage));
    }
}

void StatisticsWindow::processHeader()
{
    auto const& style = ImGui::GetStyle();
    auto cardWidth = (ImGui::GetContentRegionAvail().x - 3 * style.ItemSpacing.x) / 6;
    auto cardHeight =
        style.WindowPadding.y * 2 + ImGui::GetTextLineHeight() * 3 + StyleService::get().getLargeFont()->FontSize + style.ItemSpacing.y * 3 + scale(6.0f);

    // The header shows the current global state; object counts and the total energy cover all objects and thus come
    // from the raw engine snapshot, while the creature counts are accumulated over the lineages of that same snapshot
    auto const& objectStatistics = _lastStatisticsEntry.objectStatistics;

    auto numCreatures = 0.0;
    for (auto const& entry : _lastStatisticsEntry.lineageEntries) {
        numCreatures += toDouble(entry.numCreatures);
    }

    auto solids = toDouble(objectStatistics.numSolidObjects);
    auto fluids = toDouble(objectStatistics.numFluidObjects);
    auto cells = toDouble(objectStatistics.numCellObjects);
    auto freeCells = toDouble(objectStatistics.numFreeCellObjects);
    auto energyParticles = toDouble(objectStatistics.numEnergyParticles);
    processCard(
        "Entities",
        formatMetricValue(solids + fluids + cells + freeCells + energyParticles, 0),
        {{"Solids", formatMetricValue(solids, 0)},
         {"Fluids", formatMetricValue(fluids, 0)},
         {"Cells", formatMetricValue(cells, 0)},
         {"Free cells", formatMetricValue(freeCells, 0)},
         {"Energy particles", formatMetricValue(energyParticles, 0)}},
        cardWidth * 2,
        cardHeight);
    ImGui::SameLine();

    auto numLineages = toDouble(_lastStatisticsEntry.lineageEntries.size());
    auto numLineagesAbove5Percent = 0;
    auto numLineagesAbove1Percent = 0;
    for (auto const& entry : _lastStatisticsEntry.lineageEntries) {
        if (toDouble(entry.numCreatures) >= numCreatures / 20) {
            ++numLineagesAbove5Percent;
        }
        if (toDouble(entry.numCreatures) >= numCreatures / 100) {
            ++numLineagesAbove1Percent;
        }
    }
    processCard(
        "Lineages",
        formatMetricValue(numLineages, 0),
        {{"> 1% creatures", formatMetricValue(toDouble(numLineagesAbove1Percent), 0)},
         {"> 5% creatures", formatMetricValue(toDouble(numLineagesAbove5Percent), 0)}},
        cardWidth,
        cardHeight);
    ImGui::SameLine();

    processCard("Creatures", formatMetricValue(numCreatures, 0), {}, cardWidth, cardHeight);
    ImGui::SameLine();

    auto internalEnergy = objectStatistics.totalInternalEnergy;
    auto externalEnergy = toDouble(_SimulationFacade::get()->getSimulationParameters().externalEnergy.value);
    processCard(
        "Total energy",
        formatMetricValue(internalEnergy + externalEnergy, 0),
        {{"Internal energy", formatMetricValue(internalEnergy, 0)}, {"External energy", formatMetricValue(externalEnergy, 0)}},
        cardWidth * 2,
        cardHeight);
}

void StatisticsWindow::processCard(
    std::string const& label,
    std::string const& value,
    std::vector<std::pair<std::string, std::string>> const& subValues,
    float width,
    float height)
{
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, scale(6.0f));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, (ImU32)Const::StatisticsCardBackgroundColor);
    ImGui::PushStyleColor(ImGuiCol_Border, (ImU32)Const::StatisticsCardBorderColor);
    if (ImGui::BeginChild(("##card" + label).c_str(), {width, height}, true, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        ImGui::PushStyleColor(ImGuiCol_Text, (ImU32)Const::TextDecentColor);
        AlienGui::Text(label);
        ImGui::PopStyleColor();

        ImGui::PushFont(StyleService::get().getLargeFont());
        AlienGui::Text(value);
        ImGui::PopFont();

        auto firstSubValue = true;
        for (auto const& [subLabel, subValue] : subValues) {
            if (!firstSubValue) {
                ImGui::SameLine(0, scale(18.0f));
            }
            firstSubValue = false;

            // Draw an ellipsis instead of sub-values that do not fit into the card
            auto groupWidth = std::max(ImGui::CalcTextSize(subLabel.c_str()).x, ImGui::CalcTextSize(subValue.c_str()).x);
            if (ImGui::GetContentRegionAvail().x < groupWidth) {
                ImGui::PushStyleColor(ImGuiCol_Text, (ImU32)Const::TextDecentColor);
                AlienGui::Text("...");
                ImGui::PopStyleColor();
                break;
            }

            ImGui::BeginGroup();
            ImGui::PushStyleColor(ImGuiCol_Text, (ImU32)Const::TextDecentColor);
            AlienGui::Text(subLabel);
            ImGui::PopStyleColor();
            AlienGui::Text(subValue);
            ImGui::EndGroup();
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar();
}

namespace
{
    float calcFilterChipWidth(std::string const& text, bool hasSwatch)
    {
        auto width = scale(FilterChipPadding) * 2 + ImGui::CalcTextSize(text.c_str()).x;
        if (hasSwatch) {
            width += scale(SwatchSize);
            if (!text.empty()) {
                width += scale(FilterChipSwatchTextSpacing);
            }
        }
        return width;
    }

    bool filterChip(std::string const& text, bool selected, int colorBitset, std::array<uint32_t, MAX_COLORS> const& cellColors)
    {
        auto const& style = ImGui::GetStyle();
        auto pos = ImGui::GetCursorScreenPos();
        auto size = ImVec2{calcFilterChipWidth(text, colorBitset != 0), ImGui::GetFrameHeight()};
        auto clicked = ImGui::InvisibleButton("##chip", size);

        auto drawList = ImGui::GetWindowDrawList();
        auto maxPos = ImVec2{pos.x + size.x, pos.y + size.y};
        if (selected) {
            drawList->AddRectFilled(pos, maxPos, Const::AccentDeepColor, style.FrameRounding);
            drawList->AddRect(pos, maxPos, Const::AccentLineColor, style.FrameRounding);
        } else {
            drawList->AddRectFilled(pos, maxPos, ImGui::GetColorU32(ImGui::IsItemHovered() ? ImGuiCol_ButtonHovered : ImGuiCol_Button), style.FrameRounding);
        }

        auto textPosX = pos.x + scale(FilterChipPadding);
        if (colorBitset != 0) {
            drawColorSwatches(drawList, {textPosX, pos.y}, colorBitset, size.y, cellColors);
            textPosX += scale(SwatchSize + FilterChipSwatchTextSpacing);
        }
        drawList->AddText({textPosX, pos.y + style.FramePadding.y}, selected ? (ImU32)Const::TextStrongColor : ImGui::GetColorU32(ImGuiCol_Text), text.c_str());
        return clicked;
    }

    std::string getNumLineagesTooltip(uint64_t numLineages)
    {
        if (numLineages == 0) {
            return "No lineage has this customization";
        }
        return StringHelper::formatCount(numLineages, "lineage") + (numLineages == 1 ? " has" : " have") + " this customization";
    }

    void processExcludedCreaturesTooltip(
        StatisticsWindow::ColorDistribution const& excludedCreatures,
        double numCreatures,
        int colorFilter,
        std::array<uint32_t, MAX_COLORS> const& cellColors)
    {
        auto numExcludedCreatures = toUInt32(excludedCreatures.numCreatures);
        AlienGui::Text(
            StringHelper::format(numExcludedCreatures) + " of " + StringHelper::formatCount(toUInt32(numCreatures), "creature")
            + (numExcludedCreatures == 1 ? " of this lineage is not counted" : " of this lineage are not counted"));
        AlienGui::Text(numExcludedCreatures == 1 ? "because its genome has other colors:" : "because their genomes have other colors:");

        auto drawList = ImGui::GetWindowDrawList();
        auto lineHeight = ImGui::GetTextLineHeight();
        auto swatchSize = scale(SwatchSize);
        for (auto&& [color, rgb] : cellColors | std::views::enumerate) {
            auto numCreaturesWithColor = excludedCreatures.numCreaturesWithColor.at(color);
            if ((colorFilter & (1 << color)) != 0 || numCreaturesWithColor == 0) {
                continue;
            }
            auto pos = ImGui::GetCursorScreenPos();
            drawColorSwatch(drawList, {pos.x, pos.y + (lineHeight - swatchSize) / 2}, rgb, 1.0);
            ImGui::Dummy({swatchSize, lineHeight});
            ImGui::SameLine();
            AlienGui::Text(StringHelper::formatCount(toUInt32(numCreaturesWithColor), "creature"));
        }
    }

    void processColorDistributionTooltip(
        int colorBitset,
        StatisticsWindow::ColorDistribution const& colorDistribution,
        std::array<uint32_t, MAX_COLORS> const& cellColors)
    {
        auto drawList = ImGui::GetWindowDrawList();
        auto lineHeight = ImGui::GetTextLineHeight();
        auto swatchSize = scale(SwatchSize);
        for (auto&& [color, rgb] : cellColors | std::views::enumerate) {
            if ((colorBitset & (1 << color)) == 0) {
                continue;
            }
            auto pos = ImGui::GetCursorScreenPos();
            drawColorSwatch(drawList, {pos.x, pos.y + (lineHeight - swatchSize) / 2}, rgb, colorDistribution.getShare(toInt(color)));
            ImGui::Dummy({swatchSize, lineHeight});
            ImGui::SameLine();
            AlienGui::Text(
                StringHelper::format(toUInt32(colorDistribution.numCreaturesWithColor.at(color))) + " of "
                + StringHelper::formatCount(toUInt32(colorDistribution.numCreatures), "creature"));
        }
    }
}

void StatisticsWindow::processFilterBar()
{
    ImGui::Spacing();
    AlienGui::Separator();

    auto rightEdge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    ImGui::AlignTextToFramePadding();
    AlienGui::Text("Filter by customization");
    AlienGui::HelpMarker(
        "Every cell has one of ten customization colors, and many simulation parameters can be set per color. Select colors to count only the creatures "
        "whose genome has no other colors. A lineage is listed if at least one of its creatures is counted.");
    ImGui::SameLine(0, scale(12.0f));

    // Deselecting a color also deselects All
    ImGui::PushID("all");
    if (filterChip("All", _colorFilter == AllColorsFilter, 0, _cellColors)) {
        _colorFilter = _colorFilter == AllColorsFilter ? 0 : AllColorsFilter;
    }
    ImGui::PopID();

    // A selected color without lineages stays listed so that it can be deselected, unless every color is selected
    auto selectsEveryColor = _colorFilter == AllColorsFilter;
    std::vector<int> listedColors;
    auto listedColorBitset = 0;
    auto widthWithCounts = 0.0f;
    for (auto const& [color, numLineages] : _numLineagesByColor | std::views::enumerate) {
        auto isSelected = (_colorFilter & (1 << color)) != 0;
        if (numLineages > 0 || (isSelected && !selectsEveryColor)) {
            listedColors.emplace_back(toInt(color));
            listedColorBitset |= 1 << color;
            widthWithCounts += scale(FilterChipSpacing) + calcFilterChipWidth(StringHelper::format(numLineages), true);
        }
    }
    auto showCounts = widthWithCounts <= rightEdge - ImGui::GetItemRectMax().x;

    for (auto const& color : listedColors) {
        auto numLineages = _numLineagesByColor.at(color);
        ImGui::SameLine(0, scale(FilterChipSpacing));
        ImGui::PushID(color);
        if (filterChip(showCounts ? StringHelper::format(numLineages) : "", (_colorFilter & (1 << color)) != 0, 1 << color, _cellColors)) {
            _colorFilter = (_colorFilter & listedColorBitset) ^ (1 << color);
        }
        ImGui::PopID();
        AlienGui::Tooltip(AlienGui::TooltipParameters().text(getNumLineagesTooltip(numLineages)));
    }
    ImGui::Spacing();
}

void StatisticsWindow::limitTimelinesHeight()
{
    // The separator can only be dragged as far as the sections can actually shrink. Without clamping here, the height would keep
    // accumulating invisibly and the separator would not react until the same distance has been dragged back.
    auto minHeight = scale(MinTimelinesHeight);
    auto maxHeight = std::max(minHeight, ImGui::GetContentRegionAvail().y - scale(MinLineageTableHeight + SeparatorHeight));
    _timelinesHeight = std::clamp(_timelinesHeight, minHeight, maxHeight);
}

void StatisticsWindow::processLineageTable()
{
    auto flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX | ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable;
    if (ImGui::BeginTable("##lineageList", NumColumns, flags)) {
        ImGui::TableSetupScrollFreeze(1, 2);
        ImGui::TableSetupColumn("Lineage", ImGuiTableColumnFlags_WidthFixed, scale(150.0f));
        ImGui::TableSetupColumn("Customizations", ImGuiTableColumnFlags_WidthFixed, scale(105.0f));
        for (auto const& metric : Metrics) {
            ImGui::TableSetupColumn(metric.tableHeader, ImGuiTableColumnFlags_WidthFixed, scale(metric.tableColumnWidth));
        }

        auto drawList = ImGui::GetWindowDrawList();

        // The creatures column ends with the genome button. If creatures of a lineage are not counted because of the color filter,
        // the counted ones are followed by the total of the lineage; all counts are shifted left by the widest total.
        // The totals are left out if they do not fit next to the widest count, which is the one of the summary row.
        auto genomeButtonWidth = ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize() * 0.75f, FLT_MAX, 0.0f, ICON_FA_DNA).x + scale(6.0f);
        auto getNumCreatures = [](LineageDisplayData const& lineage) {
            return lineage.colorDistribution.numCreatures + lineage.excludedCreatures.numCreatures;
        };
        auto getTotalText = [](double numCreatures) { return " / " + StringHelper::format(toUInt32(numCreatures)); };
        auto maxLineageTotal = 0.0;
        for (auto const& lineage : _lineages) {
            if (lineage.excludedCreatures.numCreatures > 0) {
                maxLineageTotal = std::max(maxLineageTotal, getNumCreatures(lineage));
            }
        }
        auto totalTextWidth = maxLineageTotal > 0 ? ImGui::CalcTextSize(getTotalText(maxLineageTotal).c_str()).x : 0.0f;
        auto countTextWidth =
            ImGui::CalcTextSize(formatMetricValue(_allLineages.currentValues.at(CreaturesMetric), Metrics[CreaturesMetric].tableDecimals).c_str()).x;

        auto processMetrics = [&](LineageDisplayData const& lineage, bool isLineage) {
            for (int i = 0; i < NumMetrics; ++i) {
                ImGui::TableSetColumnIndex(i + FirstMetricColumn);
                auto text = formatMetricValue(lineage.currentValues.at(i), Metrics[i].tableDecimals);
                if (i != CreaturesMetric) {
                    rightAlignedText(text);
                    continue;
                }
                auto countRightMargin = genomeButtonWidth + scale(5.0f);
                auto totalsFit = countTextWidth + totalTextWidth <= ImGui::GetContentRegionAvail().x - countRightMargin;
                auto hasExcludedCreatures = isLineage && lineage.excludedCreatures.numCreatures > 0;
                ImGui::BeginGroup();
                rightAlignedText(text, countRightMargin + (totalsFit ? totalTextWidth : 0.0f));
                if (totalsFit && hasExcludedCreatures) {
                    ImGui::SameLine(0, 0);
                    ImGui::PushStyleColor(ImGuiCol_Text, Const::TextDimColor.Value);
                    ImGui::TextUnformatted(getTotalText(getNumCreatures(lineage)).c_str());
                    ImGui::PopStyleColor();
                }
                ImGui::EndGroup();
                if (hasExcludedCreatures) {
                    AlienGui::Tooltip(AlienGui::TooltipParameters().contentFunc(
                        [&] { processExcludedCreaturesTooltip(lineage.excludedCreatures, getNumCreatures(lineage), _colorFilter, _cellColors); }));
                }
            }
        };

        auto processColorSwatches = [&](LineageDisplayData const& lineage) {
            if (lineage.colorBitset == 0) {
                return;
            }
            ImGui::TableSetColumnIndex(CustomizationsColumn);
            auto pos = ImGui::GetCursorScreenPos();
            auto width = ImGui::GetContentRegionAvail().x;
            drawColorSwatches(drawList, pos, lineage.colorBitset, ImGui::GetTextLineHeight(), _cellColors, pos.x + width, true, &lineage.colorDistribution);
            ImGui::Dummy({width, ImGui::GetTextLineHeight()});
            AlienGui::Tooltip(AlienGui::TooltipParameters().contentFunc(
                [&] { processColorDistributionTooltip(lineage.colorBitset, lineage.colorDistribution, _cellColors); }));
        };

        // Header row: all labels are left-aligned and clamped to the visible part of each column, which can be
        // partially hidden behind the frozen lineage column or cut off at the right window border
        ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
        ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, Const::TableHeaderColor);
        for (int column = 0; column < NumColumns; ++column) {
            ImGui::TableSetColumnIndex(column);
            ImGui::PushID(column);
            std::string label = ImGui::TableGetColumnName(column);
            if (column == _sortColumnIndex) {
                label += _sortAscending ? " " ICON_FA_CARET_UP : " " ICON_FA_CARET_DOWN;
            }
            auto textWidth = ImGui::CalcTextSize(label.c_str()).x;
            auto cellPos = ImGui::GetCursorScreenPos();
            auto cellMaxX = cellPos.x + ImGui::GetContentRegionAvail().x;
            if (ImGui::Selectable("##header", false)) {
                if (column == _sortColumnIndex) {
                    _sortAscending = !_sortAscending;
                } else {
                    _sortColumnIndex = column;
                    _sortAscending = column < FirstMetricColumn;  // Metric columns show the largest values on top by default
                }
                sortLineages();
            }
            auto visibleMinX = std::max(cellPos.x, drawList->GetClipRectMin().x);
            auto visibleMaxX = std::min(cellMaxX, drawList->GetClipRectMax().x);
            auto textPosX = std::clamp(cellPos.x, visibleMinX, std::max(visibleMinX, visibleMaxX - textWidth));
            drawList->AddText({textPosX, cellPos.y}, ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
            ImGui::PopID();
        }

        // Summary row
        ImGui::TableNextRow();
        ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, Const::StatisticsSummaryRowColor);
        ImGui::TableSetColumnIndex(LineageColumn);
        auto allSelected = _selectedLineageIds.empty();
        if (AlienGui::TableRowSelectable("##rowAll", allSelected)) {
            _selectedLineageIds.clear();
        }
        ImGui::SameLine(0, 0);

        // Draw the pin icon slightly smaller and shifted so it aligns nicely with the row text
        auto iconSize = ImGui::GetFontSize() * 0.75f;
        auto iconPos = ImGui::GetCursorScreenPos();
        drawList->AddText(
            ImGui::GetFont(),
            iconSize,
            {iconPos.x + scale(2.0f), iconPos.y + (ImGui::GetTextLineHeight() - iconSize) / 2 + scale(1.0f)},
            ImGui::GetColorU32(ImGuiCol_Text),
            ICON_FA_THUMBTACK);
        auto iconWidth = ImGui::GetFont()->CalcTextSizeA(iconSize, FLT_MAX, 0.0f, ICON_FA_THUMBTACK).x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + iconWidth + scale(7.0f));
        AlienGui::Text("All filtered (" + std::to_string(_lineages.size()) + ")");
        processColorSwatches(_allLineages);
        processMetrics(_allLineages, false);

        // Lineage rows
        for (auto const& lineage : _lineages) {
            ImGui::PushID(toInt(lineage.id));
            ImGui::TableNextRow();

            // Genome button at the right edge of the creatures column, shrunk like the pin icon and bottom-aligned within the row;
            // submitted before the row selectable, otherwise the selectable resets the hover timer and the tooltip never shows
            ImGui::TableSetColumnIndex(FirstMetricColumn + CreaturesMetric);
            auto lineHeight = ImGui::GetTextLineHeight();
            ImGui::SetWindowFontScale(0.75f);
            ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {scale(3.0f), 0.0f});
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - genomeButtonWidth);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + lineHeight - ImGui::GetTextLineHeight());
            auto triggerOpenGenome =
                AlienGui::ActionButton(AlienGui::ActionButtonParameters()
                                           .buttonText(ICON_FA_DNA)
                                           .tooltip("Open the genome of a representative creature (highest generation) in the genome editor"));
            ImGui::PopStyleVar();
            ImGui::SetWindowFontScale(1.0f);
            if (triggerOpenGenome && lineage.representativeCellId != 0) {
                onOpenRepresentativeGenome(lineage.representativeCellId);
            }

            // The lineage color corresponds to the rendering of the simulation with lineage coloring enabled
            ImGui::TableSetColumnIndex(LineageColumn);
            AlienGui::Chip(AlienGui::ChipParameters().dotColor(getLineageColor(lineage.id)).dotSize(LineageChipSize).spacing(LineageChipSpacing));
            AlienGui::Text("Lineage #" + std::to_string(lineage.id));
            ImGui::SameLine();
            auto selected = _selectedLineageIds.contains(lineage.id);
            if (AlienGui::TableRowSelectable("##row", selected)) {
                if (ImGui::GetIO().KeyCtrl) {
                    if (selected) {
                        _selectedLineageIds.erase(lineage.id);
                    } else {
                        _selectedLineageIds.insert(lineage.id);
                    }
                } else {
                    _selectedLineageIds.clear();
                    _selectedLineageIds.insert(lineage.id);
                }
            }

            processColorSwatches(lineage);
            processMetrics(lineage, true);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
}

void StatisticsWindow::onOpenRepresentativeGenome(uint64_t cellId)
{
    auto inspectedData = _SimulationFacade::get()->getInspectedSimulationData({cellId});
    for (auto const& object : inspectedData._objects) {
        if (object._id == cellId && object.getObjectType() == ObjectType_Cell) {
            auto const& creature = inspectedData.getCreatureRef(object.getCellRef()._creatureId);
            GenomeEditorWindow::get().openTab(inspectedData.getGenomeRef(creature._genomeId), false, true, creature._lineageId);
            return;
        }
    }
    printOverlayMessage("The creature no longer exists");
}

void StatisticsWindow::processTimelineSection()
{
    processTimelineHeader();

    // Rebuild the plot series right after the header widgets changed the horizon; otherwise the widened
    // x-axis shows a gap on the left for one frame because the series are still trimmed to the old horizon
    updatePlotData();

    std::vector<LineageDisplayData const*> plottedLineages;
    if (_selectedLineageIds.empty()) {
        plottedLineages.emplace_back(&_allLineages);
    } else {
        for (auto const& lineage : _plottedLineages) {
            plottedLineages.emplace_back(&lineage);
        }
    }

    // The time axis is pinned below the scrolling plot area so it stays visible in every mode; reserve its full
    // height (axis plot + table cell padding + item spacing), otherwise the section gets its own scrollbar
    auto const& style = ImGui::GetStyle();
    auto timeAxisHeight = scale(TimeAxisExtraHeight) + style.CellPadding.y * 2.0f + style.ItemSpacing.y;
    auto scrollbarWidth = 0.0f;
    if (ImGui::BeginChild("##timelinePlots", {0, -timeAxisHeight})) {
        processTimelinePlots(plottedLineages);
        if (ImGui::GetScrollMaxY() > 0.0f) {
            scrollbarWidth = ImGui::GetStyle().ScrollbarSize;
        }
    }
    ImGui::EndChild();
    processTimeAxis(plottedLineages, scrollbarWidth);
}

void StatisticsWindow::processTimelineHeader()
{
    ImGui::Spacing();

    std::vector<std::string> modeValues{"Last time steps", "Entire history"};
    AlienGui::Switcher(AlienGui::SwitcherParameters().name("Mode").width(260.0f).textWidth(45.0f).values(modeValues), &_timelineMode);

    // Sliders keep their default width and only shrink when the window gets too narrow
    auto numSliders = _timelineMode == TimelineMode_EntireHistory ? 1.0f : 2.0f;
    ImGui::SameLine(0, scale(20.0f));
    AlienGui::VerticalSeparator();
    ImGui::SameLine(0, scale(20.0f));
    auto sliderWidth = std::clamp((ImGui::GetContentRegionAvail().x - scale(20.0f) * (numSliders - 1.0f)) / numSliders, scale(140.0f), scale(320.0f));
    if (_timelineMode == TimelineMode_LastSteps) {
        if (ImGui::BeginChild("##lastSteps", {sliderWidth, ImGui::GetFrameHeight()})) {
            AlienGui::SliderInt(
                AlienGui::SliderIntParameters().name("Steps").min(1000).max(LiveStatisticsService::MaxLiveSteps).logarithmic(true).textWidth(100.0f),
                &_lastSteps);
            validateAndCorrect();
        }
        ImGui::EndChild();
        ImGui::SameLine(0, scale(20.0f));
        AlienGui::VerticalSeparator();
        ImGui::SameLine(0, scale(20.0f));
    }
    if (ImGui::BeginChild("##plotHeight", {sliderWidth, ImGui::GetFrameHeight()})) {
        AlienGui::SliderFloat(
            AlienGui::SliderFloatParameters().name("Plot height").min(MinPlotHeight).max(MaxPlotHeight).format("%.0f").textWidth(100.0f), &_plotHeight);
        validateAndCorrect();
    }
    ImGui::EndChild();
    ImGui::Spacing();
}

void StatisticsWindow::processTimelinePlots(std::vector<LineageDisplayData const*> const& plottedLineages)
{
    // Labels and current values are placed to the right of the widgets, matching the general ALIEN layout
    if (ImGui::BeginTable("##plots", 2, ImGuiTableFlags_None)) {
        ImGui::TableSetupColumn("##plot");
        ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, scale(PlotLabelColumnWidth));
        for (int i = 0; i < NumMetrics; ++i) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            processTimelinePlot(plottedLineages, i);

            ImGui::TableSetColumnIndex(1);
            AlienGui::Text(Metrics[i].plotName);
            for (auto const* lineage : plottedLineages) {
                ImGui::PushFont(StyleService::get().getMediumBoldFont());
                ImGui::PushStyleColor(ImGuiCol_Text, (ImU32)getPlotColor(lineage->id, i));
                auto const& series = lineage->series.at(i);
                AlienGui::Text(!series.empty() ? formatMetricValue(series.back(), Metrics[i].plotDecimals) : "-");
                ImGui::PopStyleColor();
                ImGui::PopFont();
            }
        }
        ImGui::EndTable();
    }
}

void StatisticsWindow::processTimelinePlot(std::vector<LineageDisplayData const*> const& plottedLineages, int metricIndex)
{
    auto [minTime, maxTime] = computePlotTimeRange(plottedLineages);
    auto upperBound = 0.0;
    for (auto const* lineage : plottedLineages) {
        if (lineage->timePoints.size() < 2) {
            continue;
        }
        for (auto const& value : lineage->series.at(metricIndex)) {
            if (std::isfinite(value)) {
                upperBound = std::max(upperBound, value);
            }
        }
    }
    upperBound *= 1.35;

    ImGui::PushID(metricIndex);
    ImPlot::PushStyleColor(ImPlotCol_FrameBg, (ImU32)ImColor(0.0f, 0.0f, 0.0f, ImGui::GetStyle().Alpha));
    ImPlot::PushStyleColor(ImPlotCol_PlotBg, (ImU32)ImColor(0.0f, 0.0f, 0.0f, ImGui::GetStyle().Alpha));
    ImPlot::PushStyleColor(ImPlotCol_PlotBorder, (ImU32)ImColor(0.3f, 0.3f, 0.3f, ImGui::GetStyle().Alpha));
    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0, 0));
    ImPlot::SetNextAxesLimits(minTime, maxTime, 0, upperBound + NEAR_ZERO, ImGuiCond_Always);

    if (ImPlot::BeginPlot(
            "##plot", ImVec2(-1, scale(_plotHeight)), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText)) {
        ImPlot::SetupAxis(ImAxis_X1, "", ImPlotAxisFlags_NoTickLabels);
        ImPlot::SetupAxis(ImAxis_Y1, "", ImPlotAxisFlags_NoTickLabels);
        ImPlot::SetupAxisFormat(ImAxis_Y1, "");
        for (auto const* lineage : plottedLineages) {
            auto count = toInt(lineage->timePoints.size());
            auto const& series = lineage->series.at(metricIndex);

            // Rate series start with NaN samples until a sufficiently old rate reference exists; skip them
            auto offset = 0;
            while (offset < count && std::isnan(series.at(offset))) {
                ++offset;
            }
            count -= offset;
            if (count < 2) {
                continue;
            }
            ImGui::PushID(toInt(lineage->id) + 1);
            auto color = getPlotColor(lineage->id, metricIndex);
            ImPlot::PushStyleColor(ImPlotCol_Line, (ImU32)color);
            ImPlot::PushStyleColor(ImPlotCol_Fill, (ImU32)color);
            ImPlot::PlotLine("##line", lineage->timePoints.data() + offset, series.data() + offset, count);
            ImPlot::PushStyleVar(ImPlotStyleVar_FillAlpha, 0.5f * ImGui::GetStyle().Alpha);
            ImPlot::PlotShaded("##shaded", lineage->timePoints.data() + offset, series.data() + offset, count);
            ImPlot::PopStyleVar();
            ImPlot::PopStyleColor(2);
            if (ImGui::GetStyle().Alpha == 1.0f) {
                ImPlot::Annotation(
                    lineage->timePoints.back(),
                    series.back(),
                    color,
                    ImVec2(-10.0f, 10.0f),
                    true,
                    "%s",
                    formatMetricValue(series.back(), Metrics[metricIndex].plotDecimals).c_str());
            }
            ImGui::PopID();
        }
        if (ImGui::GetStyle().Alpha == 1.0f && ImPlot::IsPlotHovered() && plottedLineages.size() == 1 && plottedLineages.front()->timePoints.size() >= 2) {
            auto const* lineage = plottedLineages.front();
            drawValuesAtMouseCursor(
                lineage->series.at(metricIndex),
                lineage->timePoints,
                lineage->systemClockPoints,
                minTime,
                maxTime,
                upperBound + NEAR_ZERO,
                Metrics[metricIndex].plotDecimals);
        }
        ImPlot::EndPlot();
    }
    ImPlot::PopStyleVar();
    ImPlot::PopStyleColor(3);
    ImGui::PopID();
}

std::pair<double, double> StatisticsWindow::computePlotTimeRange(std::vector<LineageDisplayData const*> const& plottedLineages) const
{
    auto minTime = std::numeric_limits<double>::max();
    auto maxTime = std::numeric_limits<double>::lowest();
    auto hasData = false;
    for (auto const* lineage : plottedLineages) {
        if (lineage->timePoints.size() < 2) {
            continue;
        }
        hasData = true;
        minTime = std::min(minTime, lineage->timePoints.front());
        maxTime = std::max(maxTime, lineage->timePoints.back());
    }
    if (!hasData) {
        minTime = 0.0;
        maxTime = 1.0;
    } else if (_timelineMode == TimelineMode_LastSteps) {
        minTime = maxTime - toDouble(_lastSteps);
    }
    return {minTime, maxTime};
}

void StatisticsWindow::processTimeAxis(std::vector<LineageDisplayData const*> const& plottedLineages, float rightMargin)
{
    auto [minTime, maxTime] = computePlotTimeRange(plottedLineages);

    // The label column mirrors the plot table above (widened by the scrollbar if present) so the axis stays aligned with the plots
    if (ImGui::BeginTable("##timeAxis", 2, ImGuiTableFlags_None)) {
        ImGui::TableSetupColumn("##axis");
        ImGui::TableSetupColumn("##label", ImGuiTableColumnFlags_WidthFixed, scale(PlotLabelColumnWidth) + rightMargin);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);

        ImPlot::PushStyleColor(ImPlotCol_FrameBg, (ImU32)ImColor(0.0f, 0.0f, 0.0f, 0.0f));
        ImPlot::PushStyleColor(ImPlotCol_PlotBg, (ImU32)ImColor(0.0f, 0.0f, 0.0f, 0.0f));
        ImPlot::PushStyleColor(ImPlotCol_PlotBorder, (ImU32)ImColor(0.0f, 0.0f, 0.0f, 0.0f));
        ImPlot::PushStyleColor(ImPlotCol_AxisText, (ImU32)Const::TextDecentColor);
        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(0, 0));
        ImPlot::SetNextAxesLimits(minTime, maxTime, 0, 1.0, ImGuiCond_Always);
        if (ImPlot::BeginPlot("##timeAxis", ImVec2(-1, scale(TimeAxisExtraHeight)), ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs)) {
            ImPlot::SetupAxis(ImAxis_X1, "", ImPlotAxisFlags_NoHighlight);
            ImPlot::SetupAxisFormat(ImAxis_X1, formatTimestepsInThousands, nullptr);
            ImPlot::SetupAxis(ImAxis_Y1, "", ImPlotAxisFlags_NoTickLabels | ImPlotAxisFlags_NoTickMarks | ImPlotAxisFlags_NoHighlight);
            ImPlot::EndPlot();
        }
        ImPlot::PopStyleVar();
        ImPlot::PopStyleColor(4);
        ImGui::EndTable();
    }
}

void StatisticsWindow::drawValuesAtMouseCursor(
    std::vector<double> const& series,
    std::vector<double> const& timePoints,
    std::vector<double> const& systemClockPoints,
    double startTime,
    double endTime,
    double upperBound,
    int fracPartDecimals)
{
    auto count = toInt(timePoints.size());

    auto mousePos = ImPlot::GetPlotMousePos();
    mousePos.x = std::max(startTime, std::min(endTime, mousePos.x));
    mousePos.y = series.at(0);
    auto systemClockEntry = systemClockPoints.at(0);
    for (int i = 1; i < count; ++i) {
        if (timePoints.at(i) > mousePos.x) {
            mousePos.y = series.at(i);
            systemClockEntry = systemClockPoints.at(i);
            break;
        }
    }
    auto valueAtCursor = mousePos.y;  // May be NaN for rate series without a sufficiently old rate reference
    mousePos.y = std::isnan(mousePos.y) ? 0.0 : std::max(0.0, std::min(upperBound, mousePos.y));

    ImPlot::PushStyleColor(ImPlotCol_InlayText, ImColor::HSV(0.0f, 0.0f, 1.0f).Value);
    ImPlot::PlotText(ICON_FA_GENDERLESS, mousePos.x, mousePos.y, {scale(1.0f), scale(2.0f)});
    ImPlot::PopStyleColor();

    ImPlot::PushStyleColor(ImPlotCol_Line, ImColor::HSV(0.0f, 0.0f, 1.0f).Value);
    ImPlot::PlotInfLines("", &mousePos.x, 1);
    ImPlot::PopStyleColor();

    char label[256];
    auto leftSideFactor = mousePos.x > (startTime + endTime) / 2 ? -1.0f : 1.0f;
    auto dateTimeString = systemClockEntry != 0 ? convertSystemClockToString(systemClockEntry) : std::string("-");
    snprintf(
        label,
        sizeof(label),
        "Time step: %s\nTimestamp: %s\nValue: %s",
        StringHelper::format(toFloat(mousePos.x), 0).c_str(),
        dateTimeString.c_str(),
        formatMetricValue(valueAtCursor, fracPartDecimals).c_str());
    ImPlot::PlotText(label, mousePos.x, upperBound, {leftSideFactor * (scale(5.0f) + ImGui::CalcTextSize(label).x / 2), scale(28.0f)});
}

void StatisticsWindow::validateAndCorrect()
{
    _timelinesHeight = std::max(scale(MinTimelinesHeight), _timelinesHeight);
    _timelineMode = std::clamp(_timelineMode, static_cast<TimelineMode>(TimelineMode_LastSteps), static_cast<TimelineMode>(TimelineMode_EntireHistory));
    _lastSteps = std::clamp(_lastSteps, 1000, LiveStatisticsService::MaxLiveSteps);
    _plotHeight = std::clamp(_plotHeight, MinPlotHeight, MaxPlotHeight);
    _sortColumnIndex = std::clamp(_sortColumnIndex, 0, NumColumns - 1);
    _colorFilter &= AllColorsFilter;
}
