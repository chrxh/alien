#pragma once

#include <string>

#include <Base/Cache.h>

#include <Data/Descs.h>

class ContentSource;
struct StreamedDownload
{
    SimulationDesc metadata;
    std::shared_ptr<ContentSource> content;
};

class _DownloadCache : public Cache<std::string, SimulationDesc, 5>
{
public:
    Cache<std::string, std::shared_ptr<StreamedDownload>, 5> streamed;
};
using DownloadCache = std::shared_ptr<_DownloadCache>;
