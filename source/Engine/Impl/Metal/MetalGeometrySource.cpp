#include "MetalGeometrySource.h"
#include "MetalEnergyOrder.h"

#include <stdexcept>

namespace AlienMetal
{
    MetalGeometrySource::MetalGeometrySource(
        SceneView const& scene,
        std::span<uint64_t const> energyIds,
        SimulationSelection const& selection,
        std::unordered_map<uint64_t, float> const& fluidGlow,
        std::vector<uint64_t>& energyOrder)
        : _scene(scene)
        , _energyIds(energyIds)
        , _selection(selection)
        , _fluidGlow(fluidGlow)
    {
        auto count = scene.particles.size();
        if (scene.properties.size() != count || scene.objectEnergies.size() != count || scene.cellStates.size() != count || scene.neuralStates.size() != count
            || scene.signalCells.size() != count || !scene.hasCompleteNeuralNetworks() || scene.energies.size() != energyIds.size())
        {
            throw std::logic_error("Metal geometry planes do not match the live scene");
        }
        _energyIndices = updateEnergyOrder(energyIds, energyOrder);
    }

    size_t MetalGeometrySource::getNumObjects() const
    {
        return _scene.particles.size();
    }
    bool MetalGeometrySource::hasIndexedConnections() const
    {
        return true;
    }
    std::optional<GeometryIndexedConnectionStorage> MetalGeometrySource::getIndexedConnectionStorage() const
    {
        static_assert(offsetof(Connection, particleIndex) == 0 && sizeof(UInt) == sizeof(uint32_t));
        return GeometryIndexedConnectionStorage{std::as_bytes(_scene.connections), sizeof(Connection)};
    }

    size_t MetalGeometrySource::getNumEnergies() const
    {
        return _scene.energies.size();
    }

    GeometryObjectData MetalGeometrySource::getObject(size_t index) const
    {
        if (index >= getNumObjects())
        {
            throw std::out_of_range("Metal geometry object index exceeds live storage");
        }
        auto const& particle = _scene.particles[index];
        auto const& properties = _scene.properties[index];
        auto const& energy = _scene.objectEnergies[index];
        auto const& neural = _scene.neuralStates[index];
        if (properties.type >= ObjectType_Count || properties.color >= MAX_COLORS || particle.connectionCount > CONNECTION_LIMIT
            || uint64_t(particle.connectionStart) + particle.connectionCount > _scene.connections.size())
        {
            throw std::logic_error("Invalid Metal object properties during geometry extraction");
        }
        GeometryObjectData result{
            .id = energy.id,
            .position = {particle.position.x, particle.position.y},
            .velocity = {particle.velocity.x, particle.velocity.y},
            .energy = energy.energy,
            .type = ObjectType(properties.type),
            .color = int(properties.color),
            .connectionCount = particle.connectionCount,
            .connectionStart = particle.connectionStart,
            .state = {
                .selected = _selection.getObjectSelection(energy.id),
                .event = CellEvent(neural.event),
                .eventCounter = static_cast<uint8_t>(neural.eventCounter),
                .eventPosition = {neural.eventPosition.x, neural.eventPosition.y},
                .highlightIntensity = static_cast<uint8_t>(neural.highlightIntensity),
                .signal = neural.activity.signals[0]}};
        if (result.type == ObjectType_Cell)
        {
            auto const& state = _scene.cellStates[index];
            auto const& signal = _scene.signalCells[index];
            auto creatureId = uint64_t(properties.creatureIdLow) | (uint64_t(properties.creatureIdHigh) << 32);
            if (state.creatureIndex >= _scene.creatureStates.size() || _scene.creatureStates[state.creatureIndex].id != creatureId
                || signal.type >= CellType_Count)
            {
                throw std::logic_error("Invalid Metal cell metadata during geometry extraction");
            }
            result.creatureId = creatureId;
            result.hasCreature = true;
            result.lineageId = _scene.creatureStates[state.creatureIndex].lineageId;
            result.cellType = CellType(signal.type);
            result.connectionWeights = _scene.getNeuralNetwork(index).connectionWeights;
            result.energy = energy.usableEnergy + energy.energy;
            if ((state.flags & BIOLOGY_CONSTRUCTOR) != 0)
            {
                result.energy += state.constructorReservedEnergy;
            }
            if (signal.type == SIGNAL_DEPOT_CELL)
            {
                result.energy += signal.depotStored;
            }
        }
        else if (result.type == ObjectType_Fluid)
        {
            if (auto glow = _fluidGlow.find(energy.id); glow != _fluidGlow.end())
            {
                result.glow = glow->second;
            }
        }
        return result;
    }

    uint64_t MetalGeometrySource::getConnectionTarget(size_t objectIndex, size_t connectionIndex) const
    {
        if (objectIndex >= getNumObjects())
        {
            throw std::out_of_range("Metal geometry connection object exceeds live storage");
        }
        auto const& particle = _scene.particles[objectIndex];
        if (connectionIndex >= particle.connectionCount || uint64_t(particle.connectionStart) + connectionIndex >= _scene.connections.size())
        {
            throw std::out_of_range("Metal geometry connection exceeds live storage");
        }
        return _scene.connections[particle.connectionStart + connectionIndex].particleIndex;
    }

    GeometryEnergyData MetalGeometrySource::getEnergy(size_t index) const
    {
        if (index >= getNumEnergies())
        {
            throw std::out_of_range("Metal geometry energy index exceeds live storage");
        }
        auto sourceIndex = _energyIndices.at(index);
        auto const& energy = _scene.energies[sourceIndex];
        auto id = _energyIds[sourceIndex];
        return {id, {energy.position.x, energy.position.y}, {energy.velocity.x, energy.velocity.y}, energy.energy, _selection.getEnergySelection(id)};
    }
}
