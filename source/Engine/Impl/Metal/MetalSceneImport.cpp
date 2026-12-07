#include "MetalSceneImport.h"
#include "MetalPackedCellStorage.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace AlienMetal
{
    namespace
    {
        UInt checkedCount(std::size_t count, UInt limit = INVALID_INDEX - 1)
        {
            if (count > limit)
            {
                throw std::length_error("The streamed simulation exceeds Metal index limits");
            }
            return UInt(count);
        }

        void addCount(UInt& count, std::size_t increment)
        {
            count = checkedCount(std::uint64_t(count) + increment);
        }
    }

    MetalSceneImport::MetalSceneImport(ContentSource const& source, PhysicsSettings settings)
        : _source(source)
    {
        _sizes.objects = checkedCount(source.getNumObjects(), (INVALID_INDEX - 1) / CONNECTION_LIMIT);
        _sizes.energies = checkedCount(source.getNumEnergies());
        checkedCount(source.getNumCreatures());
        checkedCount(source.getNumGenomes());
        source.forEachGenome(
            [&](GenomeDesc const& value)
            {
                if (!_genomes.emplace(value._id, checkedCount(_metadata._genomes.size())).second)
                {
                    throw std::invalid_argument("Duplicate genome in streamed simulation");
                }
                _metadata._genomes.push_back(value);
            });
        source.forEachCreature(
            [&](CreatureDesc const& value)
            {
                if (!_creatures.emplace(value._id, checkedCount(_metadata._creatures.size())).second)
                {
                    throw std::invalid_argument("Duplicate creature in streamed simulation");
                }
                if (value._genomeId != 0 && !_genomes.contains(value._genomeId))
                {
                    throw std::invalid_argument("Missing genome in streamed simulation");
                }
                _metadata._creatures.push_back(value);
            });
        if (_metadata._creatures.size() != source.getNumCreatures() || _metadata._genomes.size() != source.getNumGenomes())
        {
            throw std::invalid_argument("The streamed metadata count changed");
        }
        std::vector<UInt> members(_metadata._creatures.size());
        std::unordered_set<uint64_t> implicit;
        _objectIds.reserve(_sizes.objects);
        source.forEachObject(
            [&](ObjectDesc const& value)
            {
                if (_objectIds.size() >= _sizes.objects)
                {
                    throw std::invalid_argument("The streamed object count changed");
                }
                _objectIds.emplace_back(value._id, UInt(_objectIds.size()));
                if (value.getObjectType() == ObjectType_Cell)
                {
                    auto id = value.getCellRef()._creatureId;
                    auto [entry, inserted] = _creatures.emplace(id, checkedCount(_metadata._creatures.size()));
                    if (inserted)
                    {
                        implicit.insert(id);
                        _metadata._creatures.push_back(CreatureDesc().id(id));
                        members.push_back(0);
                    }
                    addCount(members.at(entry->second), 1);
                }
                if (value._connections.size() > CONNECTION_LIMIT)
                {
                    throw std::invalid_argument("Too many connections in streamed simulation");
                }
            });
        if (_objectIds.size() != _sizes.objects)
        {
            throw std::invalid_argument("The streamed object count changed");
        }
        std::ranges::sort(_objectIds);
        for (std::size_t i = 1; i < _objectIds.size(); ++i)
        {
            if (_objectIds.at(i - 1).first == _objectIds.at(i).first)
            {
                throw std::invalid_argument("Duplicate object ID in streamed simulation");
            }
        }
        for (std::size_t i = 0; i < members.size(); ++i)
        {
            auto& creature = _metadata._creatures.at(i);
            if (implicit.contains(creature._id) || creature._numCells == 0)
            {
                creature._numCells = members.at(i);
            }
            else if (creature._numCells < 0 || std::uint64_t(creature._numCells) < members.at(i))
            {
                throw std::invalid_argument("The streamed creature has an inconsistent cell count");
            }
        }
        std::vector<uint64_t> energyIds;
        energyIds.reserve(_sizes.energies);
        source.forEachEnergy(
            [&](EnergyDesc const& value)
            {
                if (energyIds.size() >= _sizes.energies)
                {
                    throw std::invalid_argument("The streamed energy count changed");
                }
                auto object = std::ranges::lower_bound(_objectIds, value._id, {}, &std::pair<uint64_t, UInt>::first);
                if (object != _objectIds.end() && object->first == value._id)
                {
                    throw std::invalid_argument("An energy and object share an ID in streamed simulation");
                }
                energyIds.push_back(value._id);
            });
        std::ranges::sort(energyIds);
        if (energyIds.size() != _sizes.energies || std::ranges::adjacent_find(energyIds) != energyIds.end())
        {
            throw std::invalid_argument("Invalid energy IDs in streamed simulation");
        }
        // Validate before replacing the live world; no simulation steps run here.
        auto extent = UInt(std::ceil(std::max({128.0f, settings.neighborRadius * 4, settings.smoothingLength})));
        settings.worldWidth = extent;
        settings.worldHeight = extent;
        settings.layers.clear();
        settings.sources.clear();
        settings.genomeGrowthReserveBytes = 0;
        MetalPhysics validator(settings);
        validator.setScene(MetalSceneConverter::toBuffers(_metadata));
        objectBatches(
            [&](ContentDesc const& batch, std::vector<UInt> const&)
            {
                auto metadata = MetalSceneConverter::captureObjectMetadata(batch);
                _objectMetadata.cells.merge(metadata.cells);
                _objectMetadata.fluidGlow.merge(metadata.fluidGlow);
                validator.setScene(MetalSceneConverter::toBuffers(batch));
                auto view = validator.getSceneView();
                for (std::size_t i = 0; i < view.particles.size(); ++i)
                {
                    addCount(_sizes.networks, view.neuralNetworkIndices[i] != 0);
                    addCount(_sizes.sensorStates, view.sensorCellIndices[i] >= PACKED_CELL_SHARED_SLOTS);
                    if (view.properties[i].type == CELL_PARTICLE)
                    {
                        auto type = view.signalCells[i].type;
                        addCount(_sizes.sensors, type == SIGNAL_SENSOR_CELL);
                        addCount(_sizes.attackers, type == SIGNAL_ATTACKER_CELL);
                        addCount(_sizes.injectors, type == SIGNAL_INJECTOR_CELL);
                        addCount(_sizes.muscles, type == SIGNAL_MUSCLE_CELL);
                    }
                }
                addCount(_sizes.entries, view.signalEntries.size());
            });
        energyBatches([&](ContentDesc const& batch) { validator.setScene(MetalSceneConverter::toBuffers(batch)); });
    }

    UInt MetalSceneImport::objectIndex(uint64_t id) const
    {
        auto found = std::ranges::lower_bound(_objectIds, id, {}, &std::pair<uint64_t, UInt>::first);
        if (found == _objectIds.end() || found->first != id)
        {
            throw std::invalid_argument("A streamed connection references a missing object");
        }
        return found->second;
    }

    void MetalSceneImport::objectBatches(std::function<void(ContentDesc const&, std::vector<UInt> const&)> const& visitor) const
    {
        ContentDesc batch;
        batch._objects.reserve(BATCH_SIZE);
        auto flush = [&]
        {
            if (batch._objects.empty())
            {
                return;
            }
            std::unordered_set<uint64_t> creatures, genomes;
            std::vector<UInt> indices;
            for (auto const& object : batch._objects)
            {
                if (object.getObjectType() == ObjectType_Cell && creatures.insert(object.getCellRef()._creatureId).second)
                {
                    auto index = _creatures.at(object.getCellRef()._creatureId);
                    auto const& creature = _metadata._creatures.at(index);
                    batch._creatures.push_back(creature);
                    indices.push_back(index);
                    if (auto genome = _genomes.find(creature._genomeId); genome != _genomes.end() && genomes.insert(creature._genomeId).second)
                    {
                        batch._genomes.push_back(_metadata._genomes.at(genome->second));
                    }
                }
            }
            visitor(batch, indices);
            batch._objects.clear();
            batch._creatures.clear();
            batch._genomes.clear();
        };
        std::size_t count = 0;
        _source.forEachObject(
            [&](ObjectDesc const& value)
            {
                if (count >= _sizes.objects || objectIndex(value._id) != count)
                {
                    throw std::invalid_argument("The streamed object order changed after validation");
                }
                std::unordered_set<uint64_t> connections;
                for (auto const& connection : value._connections)
                {
                    objectIndex(connection._objectId);
                    if (!connections.insert(connection._objectId).second || connection._objectId == value._id || !std::isfinite(connection._distance)
                        || connection._distance < 0 || !std::isfinite(connection._angleFromPrevious) || connection._angleFromPrevious < 0)
                    {
                        throw std::invalid_argument("Invalid connection in streamed simulation");
                    }
                }
                batch._objects.push_back(value);
                batch._objects.back()._connections.clear();
                ++count;
                if (batch._objects.size() == BATCH_SIZE)
                {
                    flush();
                }
            });
        flush();
        if (count != _sizes.objects)
        {
            throw std::invalid_argument("The streamed object count changed after validation");
        }
    }

    void MetalSceneImport::energyBatches(std::function<void(ContentDesc const&)> const& visitor) const
    {
        ContentDesc batch;
        batch._energies.reserve(BATCH_SIZE);
        std::size_t count = 0;
        _source.forEachEnergy(
            [&](EnergyDesc const& value)
            {
                ++count;
                if (count > _sizes.energies)
                {
                    throw std::invalid_argument("The streamed energy count changed after validation");
                }
                batch._energies.push_back(value);
                if (batch._energies.size() == BATCH_SIZE)
                {
                    visitor(batch);
                    batch._energies.clear();
                }
            });
        if (!batch._energies.empty())
        {
            visitor(batch);
        }
        if (count != _sizes.energies)
        {
            throw std::invalid_argument("The streamed energy count changed after validation");
        }
    }

    void MetalSceneImport::upload(MetalPhysics& physics) const
    {
        physics.setScene(MetalSceneConverter::toBuffers(_metadata));
        physics.reserveSceneImport(_sizes);
        objectBatches([&](ContentDesc const& batch, std::vector<UInt> const& indices)
                      { physics.appendImportedScene(MetalSceneConverter::toBuffers(batch), indices); });
        energyBatches([&](ContentDesc const& batch) { physics.appendImportedScene(MetalSceneConverter::toBuffers(batch), {}); });
        std::vector<UInt> counts;
        std::vector<Connection> connections;
        counts.reserve(BATCH_SIZE);
        connections.reserve(BATCH_SIZE * CONNECTION_LIMIT);
        UInt first = 0;
        auto flush = [&]
        {
            physics.setImportedConnections(first, counts, connections);
            first += UInt(counts.size());
            counts.clear();
            connections.clear();
        };
        _source.forEachObject(
            [&](ObjectDesc const& value)
            {
                if (objectIndex(value._id) != first + counts.size() || value._connections.size() > CONNECTION_LIMIT)
                {
                    throw std::invalid_argument("The streamed topology changed after validation");
                }
                counts.push_back(UInt(value._connections.size()));
                for (auto const& connection : value._connections)
                {
                    connections.push_back({objectIndex(connection._objectId), connection._distance, connection._angleFromPrevious});
                }
                connections.resize(counts.size() * CONNECTION_LIMIT);
                if (counts.size() == BATCH_SIZE)
                {
                    flush();
                }
            });
        if (!counts.empty())
        {
            flush();
        }
        if (first != _sizes.objects)
        {
            throw std::invalid_argument("The streamed topology is incomplete");
        }
        physics.finishSceneImport();
    }

    ContentDesc MetalSceneImport::takeMetadata()
    {
        return std::move(_metadata);
    }
    MetalSceneConverter::ObjectMetadata MetalSceneImport::takeObjectMetadata()
    {
        return std::move(_objectMetadata);
    }
}
