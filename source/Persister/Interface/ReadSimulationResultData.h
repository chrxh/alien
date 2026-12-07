#pragma once

#include <filesystem>
#include <memory>

class ContentSource;

#include <Data/Descs.h>

struct ReadSimulationResultData
{
    std::filesystem::path filename;
    SimulationDesc simulationDesc;
    std::shared_ptr<ContentSource> contentSource;
};
