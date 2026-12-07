#pragma once

#include <string>
#include <memory>

class ContentSource;

#include <Network/Definitions.h>

#include <Data/Descs.h>
#include <Data/GenomeDesc.h>

struct DownloadNetworkResourceResultData
{
    std::string resourceId;
    std::string resourceName;
    std::string resourceVersion;
    NetworkResourceType resourceType = NetworkResourceType_Simulation;
    std::variant<SimulationDesc, GenomeDesc> resourceData;
    std::shared_ptr<ContentSource> contentSource;
};
