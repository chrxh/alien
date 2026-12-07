#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <optional>

#include <Data/Descs.h>
#include <Engine/Interface/Definitions.h>

struct CommandLineArguments;

class SimulationRecorder
{
public:
    SimulationRecorder(SimulationFacade facade, CommandLineArguments const& arguments, SimulationDesc const& input);

    uint64_t limitChunk(uint64_t requested) const;
    void process(std::chrono::milliseconds elapsed, bool finished);
    void finish(std::chrono::milliseconds elapsed);

private:
    void writeStatistics(std::chrono::milliseconds elapsed);
    void writeCheckpoint(std::chrono::milliseconds elapsed);
    void flush();

    SimulationFacade _facade;
    std::filesystem::path _directory;
    std::ofstream _output;
    uint64_t _startTimestep;
    uint64_t _statisticsInterval;
    std::optional<uint64_t> _checkpointInterval;
    uint32_t _keepCheckpoints;
    uint64_t _checkpointNumber = 0;
    std::optional<uint64_t> _lastStatisticsTimestep;
    std::optional<uint64_t> _lastCheckpointTimestep;
    std::deque<std::filesystem::path> _checkpoints;
    SimulationDesc _metadata;
};
