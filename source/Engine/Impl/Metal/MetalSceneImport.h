#pragma once

#include <Data/ContentSource.h>

#include "MetalPhysics.h"
#include "MetalSceneConverter.h"

namespace AlienMetal
{
    class MetalSceneImport
    {
    public:
        static constexpr std::size_t BATCH_SIZE = 1024;
        MetalSceneImport(ContentSource const& source, PhysicsSettings settings);
        void upload(MetalPhysics& physics) const;
        ContentDesc takeMetadata();
        MetalSceneConverter::ObjectMetadata takeObjectMetadata();

    private:
        void objectBatches(std::function<void(ContentDesc const&, std::vector<UInt> const&)> const& visitor) const;
        void energyBatches(std::function<void(ContentDesc const&)> const& visitor) const;
        UInt objectIndex(uint64_t id) const;
        ContentSource const& _source;
        ContentDesc _metadata;
        MetalSceneConverter::ObjectMetadata _objectMetadata;
        std::unordered_map<uint64_t, UInt> _creatures;
        std::unordered_map<uint64_t, UInt> _genomes;
        std::vector<std::pair<uint64_t, UInt>> _objectIds;
        MetalPhysics::ImportSizes _sizes;
    };
}
