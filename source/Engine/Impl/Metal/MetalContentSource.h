#pragma once

#include <unordered_set>

#include <Data/ContentSource.h>

#include "MetalSceneConverter.h"

namespace AlienMetal
{
    class MetalContentSource final : public ContentSource
    {
    public:
        static constexpr std::size_t OBJECT_BATCH_SIZE = 1024;
        MetalContentSource(
            ContentDesc const& metadata,
            MetalSceneConverter::ObjectMetadata const& objects,
            SceneView view,
            std::vector<uint64_t> energyIds,
            std::vector<uint64_t>& energyOrder);
        std::size_t getNumObjects() const override;
        std::size_t getNumEnergies() const override;
        std::size_t getNumCreatures() const override;
        std::size_t getNumGenomes() const override;
        void forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const override;
        void forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const override;
        void forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const override;
        void forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const override;

    private:
        ContentDesc const& _metadata;
        MetalSceneConverter::ObjectMetadata const& _objects;
        SceneView _view;
        std::vector<uint64_t> _energyIds;
        std::vector<std::size_t> _energyOrder;
        std::unordered_set<uint64_t> _creatures;
        std::unordered_set<uint64_t> _genomes;
    };
}
