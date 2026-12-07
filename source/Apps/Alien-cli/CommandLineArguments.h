#pragma once

#include <cstdint>
#include <optional>
#include <string>

struct CommandLineArguments
{
    static constexpr uint32_t MAX_RETAINED_CHECKPOINTS = 1000;

    std::string inputFilename;
    std::string outputFilename;
    std::optional<uint64_t> timesteps;
    std::optional<uint32_t> durationSeconds;
    std::string recordingDirectory;
    uint64_t statisticsInterval = 100;
    std::optional<uint64_t> checkpointInterval;
    uint32_t keepCheckpoints = 3;
    std::string userName;
    std::string password;
    std::string uploadName;
    std::optional<int> uploadInterval;
    bool debugMode = false;
    bool plainOutput = false;
    bool noCountAsActive = false;
};
