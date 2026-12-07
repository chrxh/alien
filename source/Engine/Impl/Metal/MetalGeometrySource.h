#pragma once

#include <unordered_map>
#include <vector>
#include <span>

#include <Engine/Interface/GeometrySceneSource.h>
#include <Engine/Interface/SimulationSelection.h>

#include "MetalSceneView.h"

namespace AlienMetal
{
    class MetalGeometrySource : public GeometrySceneSource
    {
    public:
        MetalGeometrySource(
            SceneView const& scene,
            std::span<uint64_t const> energyIds,
            SimulationSelection const& selection,
            std::unordered_map<uint64_t, float> const& fluidGlow,
            std::vector<uint64_t>& energyOrder);

        size_t getNumObjects() const override;
        GeometryObjectData getObject(size_t index) const override;
        bool hasIndexedConnections() const override;
        std::optional<GeometryIndexedConnectionStorage> getIndexedConnectionStorage() const override;
        uint64_t getConnectionTarget(size_t objectIndex, size_t connectionIndex) const override;
        size_t getNumEnergies() const override;
        GeometryEnergyData getEnergy(size_t index) const override;

    private:
        SceneView _scene;
        std::span<uint64_t const> _energyIds;
        std::vector<size_t> _energyIndices;
        SimulationSelection const& _selection;
        std::unordered_map<uint64_t, float> const& _fluidGlow;
    };
}
