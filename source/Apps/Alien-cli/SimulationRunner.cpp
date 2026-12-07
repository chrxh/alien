#include "SimulationRunner.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

#include <Base/ExitScopeGuard.h>

#include <ConsoleUi/ConsoleInput.h>
#include <ConsoleUi/ConsoleLiveOutput.h>
#include <ConsoleUi/ConsoleSimulationPanel.h>

#include <Engine/Interface/SimulationFacade.h>

#include "PeriodicUploader.h"
#include "SimulationRecorder.h"

namespace
{
    auto constexpr StatusUpdateInterval = std::chrono::milliseconds(100);
    auto constexpr MaxChunkGrowth = 4;

    uint64_t calcNextChunkSize(uint64_t chunkSize, std::chrono::steady_clock::duration const& chunkDuration)
    {
        auto maximum = chunkSize > std::numeric_limits<uint64_t>::max() / MaxChunkGrowth
            ? std::numeric_limits<uint64_t>::max() : chunkSize * MaxChunkGrowth;
        auto microseconds = std::chrono::duration_cast<std::chrono::microseconds>(chunkDuration).count();
        if (microseconds <= 0) {
            return maximum;
        }
        auto targetMicroseconds = std::chrono::duration_cast<std::chrono::microseconds>(StatusUpdateInterval).count();
        auto scaled = toDouble(chunkSize) * toDouble(targetMicroseconds) / toDouble(microseconds);
        return scaled >= toDouble(maximum) ? maximum : std::max(uint64_t(1), static_cast<uint64_t>(scaled));
    }

    bool isStopRequested()
    {
        auto pressedCharacter = ConsoleInput::readPressedCharacter();
        return ConsoleInput::isQuitRequested() || pressedCharacter == 'q' || pressedCharacter == 'Q';
    }
}

uint64_t SimulationRunner::calcTimestepsWithLiveOutput(
    SimulationFacade const& simulationFacade,
    std::optional<uint64_t> timesteps,
    ConsoleLiveOutput& liveOutput,
    PeriodicUploader* periodicUploader,
    SimulationRecorder* recorder,
    std::optional<uint32_t> durationSeconds)
{
    ConsoleSimulationStatus status;
    status.startTimestep = simulationFacade->getCurrentTimestep();
    status.timestep = status.startTimestep;
    if (timesteps.has_value()) {
        if (*timesteps > std::numeric_limits<uint64_t>::max() - status.startTimestep)
        {
            throw std::overflow_error("The requested number of simulation steps would overflow the timestep.");
        }
        status.endTimestep = status.startTimestep + *timesteps;
    }
    auto startRealTime = simulationFacade->getRealTime();

    auto startTimepoint = std::chrono::steady_clock::now();
    auto lastUpdateTimepoint = startTimepoint;
    auto chunkSize = uint64_t(1);
    auto timestepsSinceUpdate = uint64_t(0);

    ConsoleInput::begin();
    ExitScopeGuard closeOutput([&]
    {
        ConsoleInput::end();
        liveOutput.close();
    });
    while ((!status.endTimestep.has_value() || status.timestep < *status.endTimestep)
        && (!durationSeconds || std::chrono::steady_clock::now() - startTimepoint < std::chrono::seconds(*durationSeconds)))
    {
        auto chunk = status.endTimestep.has_value() ? std::min(chunkSize, *status.endTimestep - status.timestep) : chunkSize;
        if (recorder)
        {
            chunk = recorder->limitChunk(chunk);
        }

        auto chunkStartTimepoint = std::chrono::steady_clock::now();
        simulationFacade->calcTimesteps(chunk);
        auto now = std::chrono::steady_clock::now();

        status.timestep += chunk;
        timestepsSinceUpdate += chunk;
        chunkSize = calcNextChunkSize(chunk, now - chunkStartTimepoint);

        auto stopRequested = isStopRequested();
        auto finished = stopRequested || (status.endTimestep.has_value() && status.timestep >= *status.endTimestep)
            || (durationSeconds && now - startTimepoint >= std::chrono::seconds(*durationSeconds));
        if (recorder)
        {
            simulationFacade->setRealTime(startRealTime + std::chrono::duration_cast<std::chrono::milliseconds>(now - startTimepoint));
            recorder->process(std::chrono::duration_cast<std::chrono::milliseconds>(now - startTimepoint), finished);
            now = std::chrono::steady_clock::now();
        }
        if (now - lastUpdateTimepoint < StatusUpdateInterval && !finished) {
            continue;
        }
        auto intervalMicroseconds = std::chrono::duration_cast<std::chrono::microseconds>(now - lastUpdateTimepoint).count();
        lastUpdateTimepoint = now;

        status.realTime = startRealTime + std::chrono::duration_cast<std::chrono::milliseconds>(now - startTimepoint);
        simulationFacade->setRealTime(status.realTime);
        status.tps = intervalMicroseconds > 0 ? toFloat(timestepsSinceUpdate) * 1.0e6f / toFloat(intervalMicroseconds) : 0.0f;
        timestepsSinceUpdate = 0;

        auto statistics = simulationFacade->getStatisticsEntry();
        status.numCells = statistics.objectStatistics.numCellObjects;
        status.numCreatures = 0;
        for (auto const& lineage : statistics.lineageEntries) {
            status.numCreatures += lineage.numCreatures;
        }
        status.numLineages = toUInt32(statistics.lineageEntries.size());

        auto lines = ConsoleSimulationPanel::fitsIntoConsole() ? ConsoleSimulationPanel::create(status) : std::vector<std::string>();
        liveOutput.update(lines, ConsoleSimulationPanel::createPlainLine(status));

        if (periodicUploader) {
            periodicUploader->process();
        }
        if (stopRequested) {
            break;
        }
    }
    if (periodicUploader) {
        periodicUploader->waitForPendingUpload();
    }
    if (recorder)
    {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTimepoint);
        simulationFacade->setRealTime(startRealTime + elapsed);
        recorder->finish(elapsed);
    }
    return status.timestep - status.startTimestep;
}
