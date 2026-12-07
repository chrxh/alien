#include "SimulationSelection.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include <Base/Math.h>

#include "InspectedEntityIds.h"

namespace
{
    float modulo(float value, float period)
    {
        auto result = std::fmod(value, period);
        return result < 0 ? result + period : result;
    }

    void validateWorld(IntVector2D const& size)
    {
        if (size.x <= 0 || size.y <= 0)
        {
            throw std::invalid_argument("Selection requires a positive world size");
        }
    }

    RealVector2D direction(RealVector2D const& delta, IntVector2D const& size)
    {
        return {
            std::fma(-float(size.x), std::nearbyint(delta.x * (1.0f / size.x)), delta.x),
            std::fma(-float(size.y), std::nearbyint(delta.y * (1.0f / size.y)), delta.y)};
    }

    float distance(RealVector2D const& first, RealVector2D const& second, IntVector2D const& size)
    {
        auto delta = direction(first - second, size);
        return std::sqrt(delta.x * delta.x + delta.y * delta.y);
    }

    bool between(float start, float end, float value, float period)
    {
        if (end - start >= period)
        {
            return true;
        }
        start = modulo(start, period);
        end = modulo(end, period);
        value = modulo(value, period);
        if (start == end && start != value)
        {
            return false;
        }
        if (value < start)
        {
            value += period;
            end += period;
        }
        if (end < value)
        {
            end += period;
        }
        return end - start < period;
    }

    RealVector2D flatten(RealVector2D const& position, RealVector2D const& reference, IntVector2D const& size)
    {
        return {
            position.x + std::floor((reference.x - position.x + size.x / 2.0f) / size.x) * size.x,
            position.y + std::floor((reference.y - position.y + size.y / 2.0f) / size.y) * size.y};
    }

    ContentDesc subset(ContentDesc const& scene, std::unordered_set<uint64_t> const& objectIds, std::unordered_set<uint64_t> const& energyIds)
    {
        ContentDesc result;
        std::unordered_set<uint64_t> creatureIds;
        std::unordered_set<uint64_t> genomeIds;
        for (auto const& source : scene._objects)
        {
            if (!objectIds.contains(source._id))
            {
                continue;
            }
            auto object = source;
            object._connections.clear();
            float droppedAngle = 0;
            for (auto connection : source._connections)
            {
                if (!objectIds.contains(connection._objectId))
                {
                    droppedAngle += connection._angleFromPrevious;
                    continue;
                }
                connection._angleFromPrevious += droppedAngle;
                droppedAngle = 0;
                object._connections.emplace_back(connection);
            }
            if (!object._connections.empty())
            {
                object._connections.front()._angleFromPrevious += droppedAngle;
            }
            if (object.getObjectType() == ObjectType_Cell)
            {
                creatureIds.insert(object.getCellRef()._creatureId);
            }
            result._objects.emplace_back(std::move(object));
        }
        for (auto const& energy : scene._energies)
        {
            if (energyIds.contains(energy._id))
            {
                result._energies.emplace_back(energy);
            }
        }
        for (auto const& creature : scene._creatures)
        {
            if (creatureIds.contains(creature._id))
            {
                result._creatures.emplace_back(creature);
                genomeIds.insert(creature._genomeId);
            }
        }
        for (auto const& genome : scene._genomes)
        {
            if (genomeIds.contains(genome._id))
            {
                result._genomes.emplace_back(genome);
            }
        }
        return result;
    }
}

void SimulationSelection::clear()
{
    _objects.clear();
    _energies.clear();
}

void SimulationSelection::retainLiveEntities(ContentDesc const& scene)
{
    if (!_objects.empty())
    {
        auto missingObjects = _objects;
        for (auto const& object : scene._objects)
        {
            missingObjects.erase(object._id);
            if (missingObjects.empty())
            {
                break;
            }
        }
        for (auto const& [id, state] : missingObjects)
        {
            _objects.erase(id);
        }
    }
    if (!_energies.empty())
    {
        auto missingEnergies = _energies;
        for (auto const& energy : scene._energies)
        {
            missingEnergies.erase(energy._id);
            if (missingEnergies.empty())
            {
                break;
            }
        }
        for (auto id : missingEnergies)
        {
            _energies.erase(id);
        }
    }
}

void SimulationSelection::update(ContentDesc const& scene)
{
    retainLiveEntities(scene);
    std::erase_if(_objects, [](auto const& item) { return item.second != 1; });
    std::unordered_map<uint64_t, ObjectDesc const*> byId;
    for (auto const& object : scene._objects)
    {
        byId.emplace(object._id, &object);
    }
    std::vector<uint64_t> queue;
    for (auto const& [id, selected] : _objects)
    {
        queue.emplace_back(id);
    }
    for (size_t i = 0; i < queue.size(); ++i)
    {
        for (auto const& connection : byId.at(queue.at(i))->_connections)
        {
            if (_objects.try_emplace(connection._objectId, 2).second)
            {
                queue.emplace_back(connection._objectId);
            }
        }
    }
}

void SimulationSelection::switchSelection(ContentDesc const& scene, IntVector2D const& worldSize, RealVector2D const& position, float radius)
{
    validateWorld(worldSize);
    for (auto const& object : scene._objects)
    {
        if (getObjectSelection(object._id) == 1 && distance(position, object._pos, worldSize) < radius)
        {
            return;
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (getEnergySelection(energy._id) == 1 && distance(position, energy._pos, worldSize) < radius)
        {
            return;
        }
    }
    clear();
    for (auto const& object : scene._objects)
    {
        if (distance(position, object._pos, worldSize) < radius)
        {
            _objects.emplace(object._id, 1);
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (distance(position, energy._pos, worldSize) < radius)
        {
            _energies.insert(energy._id);
        }
    }
    update(scene);
}

void SimulationSelection::swapSelection(ContentDesc const& scene, IntVector2D const& worldSize, RealVector2D const& position, float radius)
{
    validateWorld(worldSize);
    std::erase_if(_objects, [](auto const& item) { return item.second == 2; });
    for (auto const& object : scene._objects)
    {
        if (distance(position, object._pos, worldSize) < radius)
        {
            if (!_objects.erase(object._id))
            {
                _objects.emplace(object._id, 1);
            }
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (distance(position, energy._pos, worldSize) < radius)
        {
            if (!_energies.erase(energy._id))
            {
                _energies.insert(energy._id);
            }
        }
    }
    update(scene);
}

void SimulationSelection::setSelection(ContentDesc const& scene, IntVector2D const& worldSize, RealVector2D const& start, RealVector2D const& end)
{
    validateWorld(worldSize);
    clear();
    auto inside = [&](RealVector2D const& position)
    { return between(start.x, end.x, position.x, float(worldSize.x)) && between(start.y, end.y, position.y, float(worldSize.y)); };
    for (auto const& object : scene._objects)
    {
        if (inside(object._pos))
        {
            _objects.emplace(object._id, 1);
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (inside(energy._pos))
        {
            _energies.insert(energy._id);
        }
    }
    update(scene);
}

uint8_t SimulationSelection::getObjectSelection(uint64_t id) const
{
    auto found = _objects.find(id);
    return found == _objects.end() ? 0 : found->second;
}

uint8_t SimulationSelection::getEnergySelection(uint64_t id) const
{
    return _energies.contains(id) ? 1 : 0;
}

SelectionShallowData SimulationSelection::getShallowData(ContentDesc const& scene, IntVector2D const& worldSize, bool borderlessRendering) const
{
    validateWorld(worldSize);
    if (scene._objects.size() > std::numeric_limits<uint32_t>::max())
    {
        throw std::length_error("Selection object indices exceed 32 bits");
    }
    if (_objects.empty() && _energies.empty())
    {
        return {};
    }
    float cosX = 0, sinX = 0, cosY = 0, sinY = 0;
    auto accumulate = [&](RealVector2D const& position)
    {
        auto x = position.x / worldSize.x * (2.0f * Const::Pi);
        auto y = position.y / worldSize.y * (2.0f * Const::Pi);
        cosX += std::cos(x);
        sinX += std::sin(x);
        cosY += std::cos(y);
        sinY += std::sin(y);
    };
    std::unordered_map<uint64_t, size_t> indices;
    for (size_t i = 0; i < scene._objects.size(); ++i)
    {
        auto const& object = scene._objects.at(i);
        indices.emplace(object._id, i);
        if (getObjectSelection(object._id))
        {
            accumulate(object._pos);
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (getEnergySelection(energy._id))
        {
            accumulate(energy._pos);
        }
    }
    auto mean = [](float sine, float cosine, float size)
    {
        auto value = std::atan2(sine, cosine) / (2.0f * Const::Pi) * size;
        return value < 0 ? value + size : value;
    };
    RealVector2D reference{mean(sinX, cosX, float(worldSize.x)), mean(sinY, cosY, float(worldSize.y))};
    std::vector<std::optional<RealVector2D>> positions(scene._objects.size());
    std::unordered_set<size_t> visited;
    for (size_t root = 0; root < scene._objects.size(); ++root)
    {
        if (!getObjectSelection(scene._objects.at(root)._id) || visited.contains(root))
        {
            continue;
        }
        std::vector<size_t> component{root};
        visited.insert(root);
        auto anchor = root;
        auto key = [&](size_t i)
        {
            auto bits = std::bit_cast<uint32_t>(distance(scene._objects.at(i)._pos, reference, worldSize));
            return (uint64_t(bits) << 32) | uint64_t(i);
        };
        for (size_t i = 0; i < component.size(); ++i)
        {
            auto index = component.at(i);
            if (key(index) < key(anchor))
            {
                anchor = index;
            }
            for (auto const& connection : scene._objects.at(index)._connections)
            {
                auto neighbor = indices.at(connection._objectId);
                if (getObjectSelection(connection._objectId) && visited.insert(neighbor).second)
                {
                    component.emplace_back(neighbor);
                }
            }
        }
        positions.at(anchor) = flatten(scene._objects.at(anchor)._pos, reference, worldSize);
        std::vector<size_t> queue{anchor};
        for (size_t i = 0; i < queue.size(); ++i)
        {
            auto index = queue.at(i);
            auto const& object = scene._objects.at(index);
            for (auto const& connection : object._connections)
            {
                auto neighbor = indices.at(connection._objectId);
                if (getObjectSelection(connection._objectId) && !positions.at(neighbor))
                {
                    positions.at(neighbor) = *positions.at(index) + direction(scene._objects.at(neighbor)._pos - object._pos, worldSize);
                    queue.emplace_back(neighbor);
                }
            }
        }
    }
    SelectionShallowData result;
    std::unordered_set<uint64_t> creatures;
    auto bounds = [](float& minX, float& minY, float& maxX, float& maxY, RealVector2D const& position, bool first)
    {
        minX = first ? position.x : std::min(minX, position.x);
        minY = first ? position.y : std::min(minY, position.y);
        maxX = first ? position.x : std::max(maxX, position.x);
        maxY = first ? position.y : std::max(maxY, position.y);
    };
    auto collect = [&](RealVector2D const& position, RealVector2D const& velocity, bool direct, bool object)
    {
        if (direct)
        {
            bounds(result.minPosX, result.minPosY, result.maxPosX, result.maxPosY, position, result.numObjects + result.numEnergyParticles == 0);
            result.centerPosX += position.x;
            result.centerPosY += position.y;
            result.centerVelX += velocity.x;
            result.centerVelY += velocity.y;
        }
        bounds(
            result.clusterMinPosX,
            result.clusterMinPosY,
            result.clusterMaxPosX,
            result.clusterMaxPosY,
            position,
            result.numClusterCells + result.numEnergyParticles == 0);
        result.clusterCenterPosX += position.x;
        result.clusterCenterPosY += position.y;
        result.clusterCenterVelX += velocity.x;
        result.clusterCenterVelY += velocity.y;
        if (object)
        {
            result.numObjects += direct ? 1 : 0;
            ++result.numClusterCells;
        }
        else
        {
            ++result.numEnergyParticles;
        }
    };
    for (size_t i = 0; i < scene._objects.size(); ++i)
    {
        auto const& object = scene._objects.at(i);
        auto selected = getObjectSelection(object._id);
        if (selected)
        {
            collect(positions.at(i).value(), object._vel, selected == 1, true);
            if (selected == 1 && object.getObjectType() == ObjectType_Cell)
            {
                creatures.insert(object.getCellRef()._creatureId);
            }
        }
    }
    for (auto const& energy : scene._energies)
    {
        if (getEnergySelection(energy._id))
        {
            collect(flatten(energy._pos, reference, worldSize), energy._vel, true, false);
        }
    }
    result.numCreatures = static_cast<int>(creatures.size());
    auto finalize = [&](int count, float& x, float& y, float& vx, float& vy, float& minX, float& minY, float& maxX, float& maxY)
    {
        if (count == 0)
        {
            return;
        }
        x /= count;
        y /= count;
        vx /= count;
        vy /= count;
        if (!borderlessRendering)
        {
            auto correctedX = modulo(x, float(worldSize.x));
            auto correctedY = modulo(y, float(worldSize.y));
            minX += correctedX - x;
            maxX += correctedX - x;
            minY += correctedY - y;
            maxY += correctedY - y;
            x = correctedX;
            y = correctedY;
        }
    };
    finalize(
        result.numObjects + result.numEnergyParticles,
        result.centerPosX,
        result.centerPosY,
        result.centerVelX,
        result.centerVelY,
        result.minPosX,
        result.minPosY,
        result.maxPosX,
        result.maxPosY);
    finalize(
        result.numClusterCells + result.numEnergyParticles,
        result.clusterCenterPosX,
        result.clusterCenterPosY,
        result.clusterCenterVelX,
        result.clusterCenterVelY,
        result.clusterMinPosX,
        result.clusterMinPosY,
        result.clusterMaxPosX,
        result.clusterMaxPosY);
    return result;
}

ContentDesc SimulationSelection::getSelectedData(ContentDesc const& scene, bool includeClusters) const
{
    std::unordered_set<uint64_t> objects;
    for (auto const& [id, selected] : _objects)
    {
        if (includeClusters || selected == 1)
        {
            objects.insert(id);
        }
    }
    return subset(scene, objects, _energies);
}

ContentDesc SimulationSelection::getInspectedData(ContentDesc const& scene, std::vector<uint64_t> const& ids)
{
    if (ids.size() > Const::MaxInspectedObjects)
    {
        return {};
    }
    std::unordered_set<uint64_t> requested;
    for (auto id : ids)
    {
        if (id == Const::MaxInspectedObjects_Break)
        {
            break;
        }
        requested.insert(id);
    }
    std::unordered_set<uint64_t> objects;
    for (auto const& object : scene._objects)
    {
        if (requested.contains(object._id)
            || std::ranges::any_of(object._connections, [&](auto const& connection) { return requested.contains(connection._objectId); }))
        {
            objects.insert(object._id);
        }
    }
    return subset(scene, objects, requested);
}

void SimulationSelection::retainLiveEntities(SelectionSceneSource const& scene)
{
    if (!_objects.empty())
    {
        auto missingObjects = _objects;
        for (size_t i = 0; i < scene.getNumObjects(); ++i)
        {
            missingObjects.erase(scene.getObjectId(i));
            if (missingObjects.empty())
            {
                break;
            }
        }
        for (auto const& [id, state] : missingObjects)
        {
            _objects.erase(id);
        }
    }
    if (!_energies.empty())
    {
        auto missingEnergies = _energies;
        for (size_t i = 0; i < scene.getNumEnergies(); ++i)
        {
            missingEnergies.erase(scene.getEnergyId(i));
            if (missingEnergies.empty())
            {
                break;
            }
        }
        for (auto id : missingEnergies)
        {
            _energies.erase(id);
        }
    }
}

void SimulationSelection::update(SelectionSceneSource const& scene)
{
    retainLiveEntities(scene);
    std::erase_if(_objects, [](auto const& item) { return item.second != 1; });
    if (_objects.empty())
    {
        return;
    }
    std::vector<size_t> queue;
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        if (getObjectSelection(scene.getObjectId(i)) == 1)
        {
            queue.push_back(i);
        }
    }
    for (size_t i = 0; i < queue.size(); ++i)
    {
        auto index = queue.at(i);
        auto object = scene.getObject(index);
        for (size_t j = 0; j < object.connectionCount; ++j)
        {
            auto target = scene.getConnectionTarget(index, j);
            if (_objects.try_emplace(scene.getObjectId(target), 2).second)
            {
                queue.push_back(target);
            }
        }
    }
}

void SimulationSelection::switchSelection(SelectionSceneSource const& scene, IntVector2D const& worldSize, RealVector2D const& position, float radius)
{
    validateWorld(worldSize);
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        auto object = scene.getObject(i);
        if (getObjectSelection(object.id) == 1 && distance(position, object.position, worldSize) < radius)
        {
            return;
        }
    }
    for (size_t i = 0; i < scene.getNumEnergies(); ++i)
    {
        auto energy = scene.getEnergy(i);
        if (getEnergySelection(energy.id) == 1 && distance(position, energy.position, worldSize) < radius)
        {
            return;
        }
    }
    clear();
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        auto object = scene.getObject(i);
        if (distance(position, object.position, worldSize) < radius)
        {
            _objects.emplace(object.id, 1);
        }
    }
    for (size_t i = 0; i < scene.getNumEnergies(); ++i)
    {
        auto energy = scene.getEnergy(i);
        if (distance(position, energy.position, worldSize) < radius)
        {
            _energies.insert(energy.id);
        }
    }
    update(scene);
}

void SimulationSelection::swapSelection(SelectionSceneSource const& scene, IntVector2D const& worldSize, RealVector2D const& position, float radius)
{
    validateWorld(worldSize);
    std::erase_if(_objects, [](auto const& item) { return item.second == 2; });
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        auto object = scene.getObject(i);
        if (distance(position, object.position, worldSize) < radius)
        {
            if (!_objects.erase(object.id))
            {
                _objects.emplace(object.id, 1);
            }
        }
    }
    for (size_t i = 0; i < scene.getNumEnergies(); ++i)
    {
        auto energy = scene.getEnergy(i);
        if (distance(position, energy.position, worldSize) < radius)
        {
            if (!_energies.erase(energy.id))
            {
                _energies.insert(energy.id);
            }
        }
    }
    update(scene);
}

void SimulationSelection::setSelection(SelectionSceneSource const& scene, IntVector2D const& worldSize, RealVector2D const& start, RealVector2D const& end)
{
    validateWorld(worldSize);
    clear();
    auto inside = [&](RealVector2D const& position)
    { return between(start.x, end.x, position.x, float(worldSize.x)) && between(start.y, end.y, position.y, float(worldSize.y)); };
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        auto object = scene.getObject(i);
        if (inside(object.position))
        {
            _objects.emplace(object.id, 1);
        }
    }
    for (size_t i = 0; i < scene.getNumEnergies(); ++i)
    {
        auto energy = scene.getEnergy(i);
        if (inside(energy.position))
        {
            _energies.insert(energy.id);
        }
    }
    update(scene);
}

void SimulationSelection::selectIds(SelectionSceneSource const& scene, std::vector<uint64_t> const& objects, std::vector<uint64_t> const& energies)
{
    clear();
    for (auto id : objects)
    {
        _objects.emplace(id, 1);
    }
    _energies.insert(energies.begin(), energies.end());
    update(scene);
}

SimulationSelection::TransformData SimulationSelection::getTransformData(SelectionSceneSource const& scene, IntVector2D const& worldSize) const
{
    TransformData result;
    result.shallow = getShallowData(scene, worldSize, true, &result);
    return result;
}

SelectionShallowData SimulationSelection::getShallowData(SelectionSceneSource const& scene, IntVector2D const& worldSize, bool borderlessRendering) const
{
    return getShallowData(scene, worldSize, borderlessRendering, nullptr);
}

SelectionShallowData SimulationSelection::getShallowData(
    SelectionSceneSource const& scene, IntVector2D const& worldSize, bool borderlessRendering, TransformData* transform) const
{
    validateWorld(worldSize);
    if (scene.getNumObjects() > std::numeric_limits<uint32_t>::max())
    {
        throw std::length_error("Selection object indices exceed 32 bits");
    }
    if (_objects.empty() && _energies.empty())
    {
        return {};
    }
    float cosX = 0, sinX = 0, cosY = 0, sinY = 0;
    auto accumulate = [&](RealVector2D const& position)
    {
        auto x = position.x / worldSize.x * (2.0f * Const::Pi);
        auto y = position.y / worldSize.y * (2.0f * Const::Pi);
        cosX += std::cos(x);
        sinX += std::sin(x);
        cosY += std::cos(y);
        sinY += std::sin(y);
    };
    std::vector<SelectionObjectData> objects;
    std::vector<size_t> sourceIndices;
    std::unordered_map<size_t, size_t> indices;
    objects.reserve(_objects.size());
    sourceIndices.reserve(_objects.size());
    indices.reserve(_objects.size());
    for (size_t i = 0; i < scene.getNumObjects(); ++i)
    {
        if (getObjectSelection(scene.getObjectId(i)))
        {
            auto object = scene.getObject(i);
            indices.emplace(i, objects.size());
            objects.push_back(object);
            sourceIndices.push_back(i);
            accumulate(object.position);
        }
    }
    std::vector<SelectionEnergyData> energies;
    energies.reserve(_energies.size());
    if (!_energies.empty())
    {
        for (size_t i = 0; i < scene.getNumEnergies(); ++i)
        {
            if (getEnergySelection(scene.getEnergyId(i)))
            {
                auto energy = scene.getEnergy(i);
                energies.push_back(energy);
                accumulate(energy.position);
            }
        }
    }
    auto mean = [](float sine, float cosine, float size)
    {
        auto value = std::atan2(sine, cosine) / (2.0f * Const::Pi) * size;
        return value < 0 ? value + size : value;
    };
    RealVector2D reference{mean(sinX, cosX, float(worldSize.x)), mean(sinY, cosY, float(worldSize.y))};
    std::vector<std::optional<RealVector2D>> positions(objects.size());
    std::unordered_set<size_t> visited;
    for (size_t root = 0; root < objects.size(); ++root)
    {
        if (!getObjectSelection(objects.at(root).id) || visited.contains(root))
        {
            continue;
        }
        std::vector<size_t> component{root};
        visited.insert(root);
        auto anchor = root;
        auto key = [&](size_t i)
        {
            auto bits = std::bit_cast<uint32_t>(distance(objects.at(i).position, reference, worldSize));
            return (uint64_t(bits) << 32) | uint64_t(sourceIndices.at(i));
        };
        for (size_t i = 0; i < component.size(); ++i)
        {
            auto index = component.at(i);
            if (key(index) < key(anchor))
            {
                anchor = index;
            }
            for (size_t j = 0; j < objects.at(index).connectionCount; ++j)
            {
                auto found = indices.find(scene.getConnectionTarget(sourceIndices.at(index), j));
                if (found == indices.end())
                {
                    continue;
                }
                auto neighbor = found->second;
                if (visited.insert(neighbor).second)
                {
                    component.emplace_back(neighbor);
                }
            }
        }
        positions.at(anchor) = flatten(objects.at(anchor).position, reference, worldSize);
        std::vector<size_t> queue{anchor};
        for (size_t i = 0; i < queue.size(); ++i)
        {
            auto index = queue.at(i);
            auto const& object = objects.at(index);
            for (size_t j = 0; j < object.connectionCount; ++j)
            {
                auto found = indices.find(scene.getConnectionTarget(sourceIndices.at(index), j));
                if (found == indices.end())
                {
                    continue;
                }
                auto neighbor = found->second;
                if (!positions.at(neighbor))
                {
                    positions.at(neighbor) = *positions.at(index) + direction(objects.at(neighbor).position - object.position, worldSize);
                    queue.emplace_back(neighbor);
                }
            }
        }
    }
    SelectionShallowData result;
    std::unordered_set<uint64_t> creatures;
    auto bounds = [](float& minX, float& minY, float& maxX, float& maxY, RealVector2D const& position, bool first)
    {
        minX = first ? position.x : std::min(minX, position.x);
        minY = first ? position.y : std::min(minY, position.y);
        maxX = first ? position.x : std::max(maxX, position.x);
        maxY = first ? position.y : std::max(maxY, position.y);
    };
    auto collect = [&](RealVector2D const& position, RealVector2D const& velocity, bool direct, bool object)
    {
        if (direct)
        {
            bounds(result.minPosX, result.minPosY, result.maxPosX, result.maxPosY, position, result.numObjects + result.numEnergyParticles == 0);
            result.centerPosX += position.x;
            result.centerPosY += position.y;
            result.centerVelX += velocity.x;
            result.centerVelY += velocity.y;
        }
        bounds(
            result.clusterMinPosX,
            result.clusterMinPosY,
            result.clusterMaxPosX,
            result.clusterMaxPosY,
            position,
            result.numClusterCells + result.numEnergyParticles == 0);
        result.clusterCenterPosX += position.x;
        result.clusterCenterPosY += position.y;
        result.clusterCenterVelX += velocity.x;
        result.clusterCenterVelY += velocity.y;
        if (object)
        {
            result.numObjects += direct ? 1 : 0;
            ++result.numClusterCells;
        }
        else
        {
            ++result.numEnergyParticles;
        }
    };
    for (size_t i = 0; i < objects.size(); ++i)
    {
        auto const& object = objects.at(i);
        auto selected = getObjectSelection(object.id);
        if (selected)
        {
            collect(positions.at(i).value(), object.velocity, selected == 1, true);
            if (transform != nullptr)
            {
                transform->objects.push_back({object.id, positions.at(i).value()});
            }
            if (selected == 1 && object.type == ObjectType_Cell)
            {
                creatures.insert(object.creatureId);
            }
        }
    }
    for (auto const& energy : energies)
    {
        if (getEnergySelection(energy.id))
        {
            collect(flatten(energy.position, reference, worldSize), energy.velocity, true, false);
            if (transform != nullptr)
            {
                transform->energies.push_back({energy.id, flatten(energy.position, reference, worldSize)});
            }
        }
    }
    result.numCreatures = static_cast<int>(creatures.size());
    auto finalize = [&](int count, float& x, float& y, float& vx, float& vy, float& minX, float& minY, float& maxX, float& maxY)
    {
        if (count == 0)
        {
            return;
        }
        x /= count;
        y /= count;
        vx /= count;
        vy /= count;
        if (!borderlessRendering)
        {
            auto correctedX = modulo(x, float(worldSize.x));
            auto correctedY = modulo(y, float(worldSize.y));
            minX += correctedX - x;
            maxX += correctedX - x;
            minY += correctedY - y;
            maxY += correctedY - y;
            x = correctedX;
            y = correctedY;
        }
    };
    finalize(
        result.numObjects + result.numEnergyParticles,
        result.centerPosX,
        result.centerPosY,
        result.centerVelX,
        result.centerVelY,
        result.minPosX,
        result.minPosY,
        result.maxPosX,
        result.maxPosY);
    finalize(
        result.numClusterCells + result.numEnergyParticles,
        result.clusterCenterPosX,
        result.clusterCenterPosY,
        result.clusterCenterVelX,
        result.clusterCenterVelY,
        result.clusterMinPosX,
        result.clusterMinPosY,
        result.clusterMaxPosX,
        result.clusterMaxPosY);
    return result;
}
