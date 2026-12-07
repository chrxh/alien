#pragma once

#include <cstdint>
#include <optional>

#include <Engine/Interface/Definitions.h>

class ConsoleLiveOutput;
class PeriodicUploader;
class SimulationRecorder;

class SimulationRunner
{
public:
    static uint64_t calcTimestepsWithLiveOutput(
        SimulationFacade const& simulationFacade,
        std::optional<uint64_t> timesteps,
        ConsoleLiveOutput& liveOutput,
        PeriodicUploader* periodicUploader,
        SimulationRecorder* recorder = nullptr,
        std::optional<uint32_t> durationSeconds = std::nullopt);
};
