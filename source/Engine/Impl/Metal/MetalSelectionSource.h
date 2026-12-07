#pragma once

#include <optional>
#include <utility>
#include <vector>

#include <Engine/Interface/SelectionSceneSource.h>

#include "MetalEnergyOrder.h"
#include "MetalSceneView.h"

namespace AlienMetal
{
    class MetalSelectionSource : public SelectionSceneSource
    {
    public:
        MetalSelectionSource(SceneView const& scene, std::vector<uint64_t> energyIds, std::vector<uint64_t>& energyOrder)
            : _scene(scene)
            , _energyIds(std::move(energyIds))
            , _energyOrder(energyOrder)
        {
            if (scene.properties.size() != getNumObjects() || scene.objectEnergies.size() != getNumObjects()
                || scene.energies.size() != _energyIds.size())
            {
                throw std::logic_error("Metal selection planes do not match the live scene");
            }
        }

        size_t getNumObjects() const override
        {
            return _scene.particles.size();
        }

        size_t getNumEnergies() const override
        {
            return _scene.energies.size();
        }

        uint64_t getObjectId(size_t index) const override
        {
            if (index >= getNumObjects())
            {
                throw std::out_of_range("Metal selection object exceeds live storage");
            }
            return _scene.objectEnergies[index].id;
        }

        SelectionObjectData getObject(size_t index) const override
        {
            auto id = getObjectId(index);
            auto const& particle = _scene.particles[index];
            auto const& properties = _scene.properties[index];
            if (properties.type >= ObjectType_Count || particle.connectionCount > CONNECTION_LIMIT
                || uint64_t(particle.connectionStart) + particle.connectionCount > _scene.connections.size())
            {
                throw std::logic_error("Invalid Metal object properties during selection");
            }
            return {id, {particle.position.x, particle.position.y}, {particle.velocity.x, particle.velocity.y},
                ObjectType(properties.type), uint64_t(properties.creatureIdLow) | (uint64_t(properties.creatureIdHigh) << 32),
                particle.connectionCount};
        }

        size_t getConnectionTarget(size_t objectIndex, size_t connectionIndex) const override
        {
            getObjectId(objectIndex);
            auto const& particle = _scene.particles[objectIndex];
            if (connectionIndex >= particle.connectionCount || uint64_t(particle.connectionStart) + connectionIndex >= _scene.connections.size())
            {
                throw std::out_of_range("Metal selection connection exceeds live storage");
            }
            auto target = _scene.connections[particle.connectionStart + connectionIndex].particleIndex;
            if (target >= getNumObjects())
            {
                throw std::out_of_range("Metal selection connection target exceeds live storage");
            }
            return target;
        }

        uint64_t getEnergyId(size_t index) const override
        {
            return _energyIds.at(energyIndex(index));
        }

        SelectionEnergyData getEnergy(size_t index) const override
        {
            auto source = energyIndex(index);
            auto const& energy = _scene.energies[source];
            return {_energyIds.at(source), {energy.position.x, energy.position.y}, {energy.velocity.x, energy.velocity.y}};
        }

    private:
        size_t energyIndex(size_t index) const
        {
            if (index >= getNumEnergies())
            {
                throw std::out_of_range("Metal selection energy exceeds live storage");
            }
            if (!_energyIndices)
            {
                _energyIndices = updateEnergyOrder(_energyIds, _energyOrder);
            }
            return _energyIndices->at(index);
        }

        SceneView _scene;
        std::vector<uint64_t> _energyIds;
        std::vector<uint64_t>& _energyOrder;
        mutable std::optional<std::vector<size_t>> _energyIndices;
    };
}
