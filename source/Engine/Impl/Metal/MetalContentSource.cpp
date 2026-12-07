#include "MetalContentSource.h"

#include <algorithm>
#include <stdexcept>

#include "MetalEnergyOrder.h"

namespace AlienMetal
{
    MetalContentSource::MetalContentSource(
        ContentDesc const& metadata,
        MetalSceneConverter::ObjectMetadata const& objects,
        SceneView view,
        std::vector<uint64_t> energyIds,
        std::vector<uint64_t>& energyOrder)
        : _metadata(metadata)
        , _objects(objects)
        , _view(view)
        , _energyIds(std::move(energyIds))
    {
        _energyOrder = updateEnergyOrder(_energyIds, energyOrder);
        for (std::size_t i = 0; i < view.particles.size(); ++i)
        {
            if (view.properties[i].type == CELL_PARTICLE)
            {
                auto index = view.cellStates[i].creatureIndex;
                if (index >= view.creatureStates.size())
                {
                    throw std::invalid_argument("The streamed Metal scene has an invalid creature index");
                }
                auto const& creature = view.creatureStates[index];
                _creatures.insert(creature.id);
                _genomes.insert(creature.genomeId);
            }
        }
        for (auto id : _genomes)
        {
            if (id != 0 && std::ranges::none_of(_metadata._genomes, [&](auto const& genome) { return genome._id == id; }))
            {
                throw std::invalid_argument("The streamed Metal scene is missing genome metadata");
            }
        }
        if (std::ranges::none_of(_metadata._genomes, [](auto const& genome) { return genome._id == 0; }))
        {
            _genomes.erase(0);
        }
    }

    std::size_t MetalContentSource::getNumObjects() const
    {
        return _view.particles.size();
    }
    std::size_t MetalContentSource::getNumEnergies() const
    {
        return _view.energies.size();
    }
    std::size_t MetalContentSource::getNumCreatures() const
    {
        return _creatures.size();
    }
    std::size_t MetalContentSource::getNumGenomes() const
    {
        return _genomes.size();
    }

    void MetalContentSource::forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const
    {
        std::vector<UInt> selected;
        selected.reserve(OBJECT_BATCH_SIZE);
        for (std::size_t start = 0; start < _view.particles.size(); start += OBJECT_BATCH_SIZE)
        {
            auto count = std::min(OBJECT_BATCH_SIZE, _view.particles.size() - start);
            selected.clear();
            for (std::size_t i = 0; i < count; ++i)
            {
                selected.push_back(UInt(start + i));
            }
            auto content = MetalSceneConverter::getSubsetScene(_metadata, _objects, _view, _energyIds, selected, {});
            if (content._objects.size() != count)
            {
                throw std::runtime_error("The streamed Metal batch has an inconsistent object count");
            }
            for (std::size_t i = 0; i < count; ++i)
            {
                auto const& particle = _view.particles[start + i];
                auto& object = content._objects.at(i);
                object._connections.clear();
                object._connections.reserve(particle.connectionCount);
                for (UInt j = 0; j < particle.connectionCount; ++j)
                {
                    auto const& connection = _view.connections[particle.connectionStart + j];
                    if (connection.particleIndex >= _view.objectEnergies.size())
                    {
                        throw std::invalid_argument("The streamed Metal connection references an invalid object");
                    }
                    object._connections.push_back(ConnectionDesc()
                                                      .objectId(_view.objectEnergies[connection.particleIndex].id)
                                                      .distance(connection.distance)
                                                      .angleFromPrevious(connection.angleFromPrevious));
                }
                visitor(object);
            }
        }
    }

    void MetalContentSource::forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const
    {
        for (auto index : _energyOrder)
        {
            auto const& energy = _view.energies[index];
            auto value = EnergyDesc()
                             .id(_energyIds.at(index))
                             .pos({energy.position.x, energy.position.y})
                             .vel({energy.velocity.x, energy.velocity.y})
                             .energy(energy.energy)
                             .color(int(energy.color));
            visitor(value);
        }
    }

    void MetalContentSource::forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const
    {
        for (auto const& creature : _metadata._creatures)
        {
            if (_creatures.contains(creature._id))
            {
                visitor(creature);
            }
        }
    }

    void MetalContentSource::forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const
    {
        for (auto const& genome : _metadata._genomes)
        {
            if (_genomes.contains(genome._id))
            {
                visitor(genome);
            }
        }
    }
}
