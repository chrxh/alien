#pragma once

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Engine/Interface/TestData/PhysicsReferenceCases.h>
#include <Persister/Interface/SerializerService.h>

namespace PhysicsReference
{
    inline std::vector<Case> loadCaptureCases(int argc, char** argv)
    {
        auto cases = createCases();
        if (argc >= 3)
        {
            std::erase_if(cases, [&](auto const& fixture) { return !fixture.name.starts_with(argv[2]); });
        }
        if (argc == 5)
        {
            if (std::string(argv[3]) != "--physics-replay" || cases.size() != 1)
            {
                throw std::invalid_argument("Physics replay requires --physics-replay and a prefix selecting exactly one case");
            }
            ContentDesc content;
            if (!SerializerService::get().deserializeContentFromFile(content, argv[4]))
            {
                throw std::runtime_error("Could not read the native reference snapshot");
            }
            for (auto& object : content._objects)
            {
                if (object.getObjectType() == ObjectType_Cell)
                {
                    object.getCellRef()._constructor.reset();
                }
            }
            auto& fixture = cases.at(0);
            fixture.content = std::move(content);
            fixture.name += "_physics_replay";
            fixture.initialTimestep = 0;
            fixture.snapshotSteps = {0, 1, 2, 3, 6, 24};
        }
        else if (argc == 4 && std::string(argv[3]).starts_with("--"))
        {
            throw std::invalid_argument("Physics replay requires a native snapshot filename");
        }
        return cases;
    }

    inline void saveCaptureSnapshot(int argc, char** argv, Case const& fixture, ContentDesc const& content, int step)
    {
        if (argc != 4)
        {
            return;
        }
        auto directory = std::filesystem::path(argv[3]);
        std::filesystem::create_directories(directory);
        auto path = directory / (fixture.name + "-" + std::to_string(step) + ".content");
        if (!SerializerService::get().serializeContentToFile(path, content))
        {
            throw std::runtime_error("Could not save the native reference snapshot");
        }
    }
}
