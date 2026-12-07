#include "SimulationGeometryExtractor.h"
#include "GeometryStorage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include <Base/Math.h>

#include <Data/EngineConstants.h>
#include <Data/ObjectColoring.h>

namespace
{
    auto constexpr ACTIVITY_RESPONSE_TIMESTEPS = 30.0f;
    auto constexpr SOLID_OUTLINE_SMOOTHING = 0.5f;
    auto constexpr MIN_SOLID_OUTLINE_BEND = 0.17f;
    auto constexpr MAX_SOLID_OUTLINE_SHIFT = 0.5f;
    auto constexpr SOLID_OUTLINE_PASSES = 4;
    auto constexpr MAX_SHADOW_COPY_DISTANCE = 2;
    auto constexpr UNUSED_GEOMETRY_BYTES = size_t(4) * 1024 * 1024;
    auto constexpr UNUSED_GEOMETRY_REUSES = 60u;

    template <typename... Arrays>
    size_t geometryCapacityBytes(Arrays const&... arrays)
    {
        return ((arrays.capacity() * sizeof(typename Arrays::value_type)) + ...);
    }

    template <typename... Arrays>
    void trimUnusedGeometryStorage(unsigned int& unusedReuses, Arrays&... arrays)
    {
        auto used = ((arrays.size() * sizeof(typename Arrays::value_type)) + ...);
        auto reserved = geometryCapacityBytes(arrays...);
        if (reserved - used < UNUSED_GEOMETRY_BYTES || used > reserved / 4)
        {
            unusedReuses = 0;
            return;
        }
        if (++unusedReuses < UNUSED_GEOMETRY_REUSES)
        {
            return;
        }
        unusedReuses = 0;
        auto release = [](auto& values)
        {
            if (values.size() <= values.capacity() / 4)
            {
                std::decay_t<decltype(values)> compact(values.begin(), values.end());
                values.swap(compact);
            }
        };
        (release(arrays), ...);
    }

    float length(RealVector2D const& value)
    {
        return std::sqrt(value.x * value.x + value.y * value.y);
    }

    float modulo(float value, float period)
    {
        auto result = std::fmod(value, period);
        return result < 0 ? result + period : result;
    }

    GeometryObjectState stateFromDescription(ObjectDesc const& object)
    {
        GeometryObjectState result;
        if (object.getObjectType() == ObjectType_Cell)
        {
            auto const& cell = object.getCellRef();
            result.event = cell._event;
            result.eventCounter = static_cast<uint8_t>(cell._eventCounter);
            result.eventPosition = cell._eventPos;
            result.highlightIntensity = cell._highlightIntensity;
            result.signal = cell._neuralActivity._signals.at(0);
        }
        return result;
    }

    uint8_t activityTarget(GeometryObjectState const& state)
    {
        if (state.event == CellEvent_Attacked && state.eventCounter > 0)
        {
            return 255;
        }
        return static_cast<uint8_t>(std::clamp(state.signal / 2.0f, 0.0f, 1.0f) * 255.0f + 0.5f);
    }

    float objectEnergy(ObjectDesc const& object)
    {
        return std::visit(
            [](auto const& type)
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(type)>, CellDesc>)
                {
                    auto result = type._usableEnergy + type._rawEnergy;
                    if (type._constructor)
                    {
                        result += type._constructor->_reservedEnergy;
                    }
                    if (auto depot = std::get_if<DepotDesc>(&type._cellType))
                    {
                        result += depot->_storedUsableEnergy;
                    }
                    return result;
                }
                else
                {
                    return type._energy;
                }
            },
            object._type);
    }

    float connectionWeight(std::span<float const> weights, size_t index)
    {
        if (index >= weights.size())
        {
            throw std::out_of_range("Missing geometry connection weight");
        }
        return weights[index];
    }

    class ContentGeometrySource : public GeometrySceneSource
    {
    public:
        ContentGeometrySource(
            ContentDesc const& scene,
            std::unordered_map<uint64_t, GeometryObjectState> const& states,
            boost::unordered_flat_map<uint64_t, CreatureDesc const*>& creatures)
            : _scene(scene)
            , _states(states)
            , _creatures(creatures)
        {}

        size_t getNumObjects() const override { return _scene._objects.size(); }
        bool hasIndexedConnections() const override { return false; }

        GeometryObjectData getObject(size_t index) const override
        {
            auto const& object = _scene._objects.at(index);
            auto state = _states.find(object._id);
            GeometryObjectData result{
                .id = object._id,
                .position = object._pos,
                .velocity = object._vel,
                .energy = objectEnergy(object),
                .type = object.getObjectType(),
                .color = object._color,
                .connectionCount = object._connections.size(),
                .state = state == _states.end() ? stateFromDescription(object) : state->second};
            if (result.type == ObjectType_Cell)
            {
                if (!_creaturesInitialized)
                {
                    _creatures.reserve(_scene._creatures.size());
                    for (auto const& creature : _scene._creatures)
                    {
                        _creatures.emplace(creature._id, &creature);
                    }
                    _creaturesInitialized = true;
                }
                auto const& cell = object.getCellRef();
                result.creatureId = cell._creatureId;
                result.cellType = cell.getCellType();
                result.connectionWeights = cell._neuralNetwork._connectionWeights;
                if (auto creature = _creatures.find(cell._creatureId); creature != _creatures.end())
                {
                    result.hasCreature = true;
                    result.lineageId = static_cast<uint32_t>(creature->second->_lineageId);
                }
            }
            else if (result.type == ObjectType_Fluid)
            {
                result.glow = object.getFluidRef()._glow;
            }
            return result;
        }

        uint64_t getConnectionTarget(size_t objectIndex, size_t connectionIndex) const override
        {
            return _scene._objects.at(objectIndex)._connections.at(connectionIndex)._objectId;
        }

        size_t getNumEnergies() const override { return _scene._energies.size(); }

        GeometryEnergyData getEnergy(size_t index) const override
        {
            auto const& energy = _scene._energies.at(index);
            auto state = _states.find(energy._id);
            return {energy._id, energy._pos, energy._vel, energy._energy, state == _states.end() ? uint8_t(0) : state->second.selected};
        }

    private:
        ContentDesc const& _scene;
        std::unordered_map<uint64_t, GeometryObjectState> const& _states;
        boost::unordered_flat_map<uint64_t, CreatureDesc const*>& _creatures;
        mutable bool _creaturesInitialized = false;
    };

    struct GeometryData
    {
        GeometryStorageVector<ObjectVertexData> objects;
        GeometryStorageVector<FluidParticleVertexData> fluids;
        GeometryStorageVector<LocationVertexData> locations;
        GeometryStorageVector<SelectedObjectVertexData> selections;
        GeometryStorageVector<unsigned int> lines;
        GeometryStorageVector<unsigned int> triangles;
        GeometryStorageVector<ConnectionArrowVertexData> arrows;
        GeometryStorageVector<AttackEventVertexData> attacks;
        GeometryStorageVector<DetonationEventVertexData> detonations;
        GeometryStorageVector<ShadowGridNodeData> shadows;
        unsigned int unusedReuses = 0;

        void trimUnusedCapacity()
        {
            trimUnusedGeometryStorage(unusedReuses, objects, fluids, locations, selections, lines, triangles, arrows, attacks, detonations, shadows);
        }

        size_t capacityBytes() const
        {
            return geometryCapacityBytes(objects, fluids, locations, selections, lines, triangles, arrows, attacks, detonations, shadows);
        }

        void clear()
        {
            objects.clear();
            fluids.clear();
            locations.clear();
            selections.clear();
            lines.clear();
            triangles.clear();
            arrows.clear();
            attacks.clear();
            detonations.clear();
            shadows.clear();
        }

        void upload(GeometryBuffers const& buffers, ShadowGridLayout const& shadowLayout, std::shared_ptr<GeometryData const> const& owner) const
        {
            buffers->updateNumObjects(
                {.objects = objects.size(),
                 .fluidParticles = fluids.size(),
                 .locations = locations.size(),
                 .lineIndices = lines.size(),
                 .triangleIndices = triangles.size(),
                 .selectedObjects = selections.size(),
                 .connectionArrowVertices = arrows.size(),
                 .attackEventVertices = attacks.size(),
                 .detonationEventVertices = detonations.size(),
                 .shadowGridNodes = shadows.size()},
                shadowLayout);
            auto views = dynamic_cast<_HostGeometryViewBuffers*>(buffers.get());
            auto copy = [&](GeometryBufferType type, auto const& data)
            {
                if (!data.empty())
                {
                    if (views)
                    {
                        views->borrowData(type, std::as_bytes(std::span(data)), owner, geometryStorageAllocationSize(data.capacity() * sizeof(data.front())));
                    }
                    else
                    {
                        buffers->upload(type, data.data(), data.size() * sizeof(data.front()));
                    }
                }
            };
            copy(GeometryBufferType_Objects, objects);
            copy(GeometryBufferType_FluidParticles, fluids);
            copy(GeometryBufferType_Locations, locations);
            copy(GeometryBufferType_SelectedObjects, selections);
            copy(GeometryBufferType_LineIndices, lines);
            copy(GeometryBufferType_TriangleIndices, triangles);
            copy(GeometryBufferType_SelectedConnections, arrows);
            copy(GeometryBufferType_AttackEvents, attacks);
            copy(GeometryBufferType_DetonationEvents, detonations);
            copy(GeometryBufferType_ShadowGrid, shadows);
        }
    };

    struct RenderObject
    {
        uint64_t id;
        RealVector2D position;
        uint32_t connectionStart;
        uint32_t cachedConnectionStart;
        std::optional<unsigned int> vertex;
        float energy;
        uint32_t rgb;
        int colorIndex;
        ObjectType type;
        CellType cellType;
        uint32_t connectionCount;
        uint32_t smoothingIndex;
        uint8_t selected;
    };

    struct GeometryWorkspace
    {
        std::vector<std::shared_ptr<GeometryData>> spareData;
        std::vector<RenderObject> objects;
        std::vector<uint32_t> connectionIndices;
        boost::unordered_flat_map<uint64_t, size_t> indices;
        boost::unordered_flat_map<uint64_t, CreatureDesc const*> creatures;
        std::shared_ptr<GeometryData> data = std::make_shared<GeometryData>();
        std::vector<RealVector2D> positions;
        std::vector<RealVector2D> nextPositions;
        std::vector<uint32_t> smoothingObjects;
        GeometryStorageVector<FluidParticleVertexData> orderedFluids;
        unsigned int unusedScratchReuses = 0;

        GeometryData& writableData()
        {
            if (data.use_count() != 1)
            {
                auto available = std::ranges::find_if(spareData, [](auto const& candidate) { return candidate.use_count() == 1; });
                if (available != spareData.end())
                {
                    data.swap(*available);
                }
                else
                {
                    if (spareData.size() == 1)
                    {
                        spareData.erase(spareData.begin());
                    }
                    spareData.push_back(std::move(data));
                    data = std::make_shared<GeometryData>();
                }
            }
            return *data;
        }

        void trimUnusedCapacity()
        {
            if (data.use_count() == 1)
            {
                data->trimUnusedCapacity();
            }
            trimUnusedGeometryStorage(unusedScratchReuses, positions, nextPositions, smoothingObjects, connectionIndices, orderedFluids);
        }

        void clear()
        {
            objects.clear();
            connectionIndices.clear();
            indices.clear();
            creatures.clear();
            data->clear();
            positions.clear();
            nextPositions.clear();
            smoothingObjects.clear();
            orderedFluids.clear();
        }
    };

    class Extraction
    {
    public:
        template <typename Activity>
        Extraction(
            GeometrySceneSource const& scene,
            SettingsForSimulation const& settings,
            uint64_t timestep,
            GeometryRequest const& request,
            GeometryWorkspace& workspace,
            Activity&& updateActivity)
            : scene(scene)
            , parameters(settings.simulationParameters)
            , worldSize{float(settings.worldSizeX), float(settings.worldSizeY)}
            , timestep(timestep)
            , request(request)
            , objects(workspace.objects)
            , connectionIndices(workspace.connectionIndices)
            , indices(workspace.indices)
            , data(workspace.writableData())
            , positions(workspace.positions)
            , nextPositions(workspace.nextPositions)
            , smoothingObjects(workspace.smoothingObjects)
            , orderedFluids(workspace.orderedFluids)
        {
            if (worldSize.x <= 0 || worldSize.y <= 0 || request.visibleWorldRect.topLeft.x > request.visibleWorldRect.bottomRight.x
                || request.visibleWorldRect.topLeft.y > request.visibleWorldRect.bottomRight.y)
            {
                throw std::invalid_argument("Invalid world or visible rectangle for geometry extraction");
            }
            workspace.clear();
            auto start = [](float lower, float upper, float period) { return lower - std::max(0.0f, (period - (upper - lower)) / 2); };
            renderedTopLeft = {
                start(request.visibleWorldRect.topLeft.x, request.visibleWorldRect.bottomRight.x, worldSize.x),
                start(request.visibleWorldRect.topLeft.y, request.visibleWorldRect.bottomRight.y, worldSize.y)};
            for (int color = 0; color < MAX_COLORS; ++color)
            {
                margin = std::max(margin, parameters.maxBindingDistance.value[color]);
            }
            if (!scene.hasIndexedConnections())
            {
                indices.reserve(scene.getNumObjects());
            }
            objects.reserve(scene.getNumObjects());
            if (scene.getNumObjects() > std::numeric_limits<uint32_t>::max())
            {
                throw std::length_error("Geometry object storage exceeds the index limit");
            }
            directConnections = scene.getIndexedConnectionStorage();
            if (directConnections)
            {
                if (!scene.hasIndexedConnections() || directConnections->stride < sizeof(uint32_t)
                    || directConnections->data.size() % directConnections->stride != 0)
                {
                    throw std::invalid_argument("Invalid borrowed geometry connection storage");
                }
            }
            size_t connectionCount = 0;
            for (size_t i = 0; i < scene.getNumObjects(); ++i)
            {
                auto object = scene.getObject(i);
                if (!scene.hasIndexedConnections() && !indices.emplace(object.id, objects.size()).second)
                {
                    throw std::invalid_argument("Duplicate object ID during geometry extraction");
                }
                if (object.connectionCount > std::numeric_limits<uint32_t>::max() - connectionCount
                    || object.connectionCount > std::numeric_limits<uint32_t>::max())
                {
                    throw std::length_error("Geometry connection storage exceeds the index limit");
                }
                RenderObject cached{
                    .id = object.id,
                    .position = correctedPosition(object.position),
                    .energy = object.energy,
                    .rgb = 0,
                    .colorIndex = object.color,
                    .type = object.type,
                    .cellType = object.cellType,
                    .connectionCount = static_cast<uint32_t>(object.connectionCount),
                    .smoothingIndex = std::numeric_limits<uint32_t>::max(),
                    .selected = object.state.selected};
                auto isVisible = visible(cached.position);
                if (isVisible || request.shadowGrid.getNumNodes() != 0)
                {
                    cached.rgb = objectColor(object);
                }
                if (isVisible)
                {
                    if (data.objects.size() >= std::numeric_limits<unsigned int>::max())
                    {
                        throw std::overflow_error("Geometry vertex index capacity exceeded");
                    }
                    cached.vertex = static_cast<unsigned int>(data.objects.size());
                }
                auto start = directConnections ? object.connectionStart : connectionCount;
                if (start > std::numeric_limits<uint32_t>::max()
                    || (directConnections && (start > directConnections->data.size() / directConnections->stride
                        || object.connectionCount > directConnections->data.size() / directConnections->stride - start)))
                {
                    throw std::invalid_argument("Geometry connection range exceeds borrowed storage");
                }
                cached.connectionStart = uint32_t(start);
                cached.cachedConnectionStart = std::numeric_limits<uint32_t>::max();
                objects.push_back(cached);
                auto activity = cached.type == ObjectType_Cell ? updateActivity(cached.id, activityTarget(object.state), isVisible) : uint8_t(0);
                if (isVisible)
                {
                    addObject(objects.size() - 1, object, activity, settings);
                }
                connectionCount += object.connectionCount;
            }
            if (!directConnections)
            {
                connectionIndices.reserve(connectionCount);
            }
            for (size_t i = 0; i < objects.size(); ++i)
            {
                auto& object = objects.at(i);
                auto cacheConnections = !directConnections || (object.type == ObjectType_Solid && object.vertex);
                auto cachedStart = connectionIndices.size();
                for (size_t j = 0; j < object.connectionCount; ++j)
                {
                    auto target = directConnections ? connectionTarget(i, j) : scene.getConnectionTarget(i, j);
                    auto index = scene.hasIndexedConnections() ? size_t(target) : indices.at(target);
                    if (index >= objects.size())
                    {
                        throw std::invalid_argument("Geometry connection target exceeds live object storage");
                    }
                    if (cacheConnections)
                    {
                        connectionIndices.emplace_back(uint32_t(index));
                    }
                }
                if (cacheConnections && object.connectionCount != 0)
                {
                    object.cachedConnectionStart = static_cast<uint32_t>(cachedStart);
                }
            }
        }

        void addObject(size_t index, GeometryObjectData const& source, uint8_t renderedActivity, SettingsForSimulation const& settings)
        {
            auto& object = objects.at(index);
            auto type = object.type;
            if (movable(index))
            {
                object.smoothingIndex = static_cast<uint32_t>(positions.size());
                positions.push_back(object.position);
                smoothingObjects.push_back(static_cast<uint32_t>(index));
            }
            uint64_t hash = object.id * 2654435761u;
            hash = (hash ^ (hash >> 16)) * 0x85ebca6b;
            hash = (hash ^ (hash >> 13)) * 0xc2b2ae35;
            hash ^= hash >> 16;
            auto z = float(hash & 0xffffff) / float(0xffffff) * 0.05f;
            int cellType = 0;
            float activity = 0;
            if (type == ObjectType_Cell)
            {
                z += float(static_cast<uint16_t>(source.creatureId % 1000)) / 2000;
                cellType = object.cellType;
                activity = float(renderedActivity) / 255;
            }
            auto vertexRgb = vertexColor(index);
            data.objects.push_back(
                {{object.position.x, object.position.y, z},
                 {vertexRgb.at(0), vertexRgb.at(1), vertexRgb.at(2)},
                 cellType | (type << 8) | (object.connectionCount <= 1 ? (1 << 16) : 0),
                 type == ObjectType_Cell ? float(source.state.highlightIntensity) / 255 : 0,
                 activity});
            if (object.selected == 1)
            {
                data.selections.push_back({{object.position.x, object.position.y}});
            }
            if (type == ObjectType_Fluid)
            {
                auto intensity = (object.energy + 5) / 200;
                if (object.selected)
                {
                    intensity *= 2.5f;
                }
                auto rgb = color(index);
                data.fluids.push_back(
                    {{object.position.x, object.position.y, 1},
                     {intensity * float((rgb >> 16) & 255) / 255, intensity * float((rgb >> 8) & 255) / 255, intensity * float(rgb & 255) / 255},
                     source.glow,
                     {source.velocity.x, source.velocity.y}});
            }
            if ((type == ObjectType_Cell || type == ObjectType_FreeCell) && source.state.eventCounter > 0 && source.state.event == CellEvent_Attacked)
            {
                auto position = source.state.eventPosition
                    + source.velocity * (settings.simulationParameters.timestepSize.value * float(timestep % TIMESTEPS_PER_CELL_FUNCTION));
                if (visible(position) && length(position - object.position) < 10)
                {
                    data.attacks.push_back({{position.x, position.y}, {0.5f, 0, 0}});
                    data.attacks.push_back({{object.position.x, object.position.y}, {0.5f, 0, 0}});
                }
            }
            if (type == ObjectType_Cell && source.state.eventCounter > 0 && source.state.event == CellEvent_Detonation)
            {
                data.detonations.push_back(
                    {object.id, {object.position.x, object.position.y}, settings.simulationParameters.detonatorRadius.value[object.colorIndex]});
            }
        }

        RealVector2D correctedPosition(RealVector2D const& position) const
        {
            auto origin = parameters.borderlessRendering.value ? renderedTopLeft : RealVector2D{};
            return {modulo(position.x - origin.x, worldSize.x) + origin.x, modulo(position.y - origin.y, worldSize.y) + origin.y};
        }

        RealVector2D direction(RealVector2D value) const
        {
            value.x = std::fma(-worldSize.x, std::nearbyint(value.x * (1.0f / worldSize.x)), value.x);
            value.y = std::fma(-worldSize.y, std::nearbyint(value.y * (1.0f / worldSize.y)), value.y);
            return value;
        }

        bool visible(RealVector2D const& position) const
        {
            auto const& rect = request.visibleWorldRect;
            return position.x >= rect.topLeft.x - margin && position.x <= rect.bottomRight.x + margin && position.y >= rect.topLeft.y - margin
                && position.y <= rect.bottomRight.y + margin;
        }

        uint32_t color(size_t index) const
        {
            return objects.at(index).rgb;
        }

        uint32_t objectColor(GeometryObjectData const& object) const
        {
            auto colorIndex = (object.color % MAX_COLORS + MAX_COLORS) % MAX_COLORS;
            auto coloring = parameters.objectColoring.value[colorIndex];
            if (coloring == CellColoring_None)
            {
                return 0x7f7f7f;
            }
            auto const& custom = parameters.customizationColors.value[colorIndex];
            if (object.type == ObjectType_Cell)
            {
                if (!object.hasCreature)
                {
                    throw std::out_of_range("Missing creature during geometry extraction");
                }
                if (coloring == CellColoring_Lineage)
                {
                    return ObjectColoring::getColorFromId(static_cast<uint32_t>(object.lineageId));
                }
                if (coloring == CellColoring_Creature)
                {
                    return ObjectColoring::getColorFromId(static_cast<uint32_t>(object.creatureId));
                }
                if (coloring == CellColoring_LineageAndCustomization)
                {
                    float hue, saturation, brightness;
                    ObjectColoring::rgbToHsv(
                        std::clamp(custom.r, 0.0f, 1.0f), std::clamp(custom.g, 0.0f, 1.0f), std::clamp(custom.b, 0.0f, 1.0f), hue, saturation, brightness);
                    uint32_t hash = static_cast<uint32_t>(object.lineageId) * 2654435761u;
                    hue += float(hash & 0xffffu) / 65535.0f * 0.2f - 0.1f;
                    hue -= std::floor(hue);
                    return ObjectColoring::hsvToRgb(hue, saturation, brightness);
                }
            }
            auto byte = [](float value) { return static_cast<uint32_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f); };
            return (byte(custom.r) << 16) | (byte(custom.g) << 8) | byte(custom.b);
        }

        std::array<float, 3> vertexColor(size_t index) const
        {
            auto const& object = objects.at(index);
            auto rgb = color(index);
            auto luminance = object.energy / (object.type == ObjectType_Cell ? 350.0f : 300.0f);
            auto white = luminance / 10.0f;
            if (object.selected == 1)
            {
                luminance = (luminance + 0.05f) * 1.15f;
                white = 0.1f;
            }
            else if (object.selected == 2)
            {
                luminance *= 1.15f;
            }
            luminance = std::min(3.0f, luminance);
            white = std::min(2.0f, white);
            return {
                float((rgb >> 16) & 255) / 255 * luminance + white,
                float((rgb >> 8) & 255) / 255 * luminance + white,
                float(rgb & 255) / 255 * luminance + white};
        }

        struct Sector
        {
            bool triangle = false;
            std::optional<size_t> quad;
            bool covered() const { return triangle || quad.has_value(); }
        };

        size_t connectionTarget(size_t index, size_t connection) const
        {
            auto const& object = objects.at(index);
            if (object.cachedConnectionStart != std::numeric_limits<uint32_t>::max())
            {
                return connectionIndices.at(size_t(object.cachedConnectionStart) + connection);
            }
            auto offset = size_t(object.connectionStart) + connection;
            uint32_t target;
            std::memcpy(&target, directConnections->data.data() + offset * directConnections->stride, sizeof(target));
            return target;
        }

        size_t connected(size_t object, int offset) const
        {
            auto count = static_cast<int>(objects.at(object).connectionCount);
            return connectionTarget(object, size_t((offset % count + count) % count));
        }

        int backIndex(size_t object, size_t neighbor) const
        {
            auto const& value = objects.at(object);
            if (value.cachedConnectionStart != std::numeric_limits<uint32_t>::max())
            {
                auto first = connectionIndices.data() + value.cachedConnectionStart;
                auto last = first + value.connectionCount;
                auto found = std::find(first, last, static_cast<uint32_t>(neighbor));
                if (found != last)
                {
                    return static_cast<int>(found - first);
                }
            }
            else
            {
                for (size_t index = 0; index < value.connectionCount; ++index)
                {
                    if (connectionTarget(object, index) == neighbor)
                    {
                        return static_cast<int>(index);
                    }
                }
            }
            throw std::invalid_argument("Asymmetric connection during geometry extraction");
        }

        Sector sector(size_t object, int index) const
        {
            auto neighbor = connected(object, index);
            auto previous = connected(object, index - 1);
            auto candidate = connected(previous, backIndex(previous, object) - 1);
            if (candidate == neighbor)
            {
                return {true, {}};
            }
            auto quad = candidate == connected(neighbor, backIndex(neighbor, object) + 1) && candidate != object && neighbor != previous;
            return {false, quad ? std::optional<size_t>(candidate) : std::nullopt};
        }

        struct Outline
        {
            size_t previous;
            size_t next;
            int bend;
        };

        bool movable(size_t index) const
        {
            auto const& object = objects.at(index);
            return object.type == ObjectType_Solid && object.connectionCount >= 2
                && object.connectionCount < MAX_OBJECT_CONNECTIONS;
        }

        RealVector2D smoothedPosition(size_t index) const
        {
            auto const& object = objects.at(index);
            return object.smoothingIndex != std::numeric_limits<uint32_t>::max() ? positions.at(object.smoothingIndex) : object.position;
        }

        std::optional<Outline> outline(size_t index) const
        {
            if (!movable(index))
            {
                return {};
            }
            auto const& object = objects.at(index);
            int uncovered = -1;
            int numUncovered = 0;
            float coveredAngle = 0;
            for (int i = 0; i < static_cast<int>(object.connectionCount); ++i)
            {
                if (!sector(index, i).covered())
                {
                    uncovered = i;
                    ++numUncovered;
                    continue;
                }
                auto previous = direction(smoothedPosition(connected(index, i - 1)) - smoothedPosition(index));
                auto next = direction(smoothedPosition(connected(index, i)) - smoothedPosition(index));
                coveredAngle += std::atan2(std::abs(previous.x * next.y - previous.y * next.x), previous.x * next.x + previous.y * next.y);
            }
            if (numUncovered != 1)
            {
                return {};
            }
            auto openAngle = 2 * Const::Pi - coveredAngle;
            return Outline{
                connected(index, uncovered - 1),
                connected(index, uncovered),
                openAngle > Const::Pi + MIN_SOLID_OUTLINE_BEND       ? 1
                    : openAngle < Const::Pi - MIN_SOLID_OUTLINE_BEND ? -1
                                                                     : 0};
        }

        void smooth()
        {
            if (smoothingObjects.empty())
            {
                return;
            }
            nextPositions = positions;
            for (int pass = 0; pass < SOLID_OUTLINE_PASSES; ++pass)
            {
                for (auto i : smoothingObjects)
                {
                    auto const& object = objects.at(i);
                    auto slot = object.smoothingIndex;
                    nextPositions.at(slot) = positions.at(slot);
                    auto edge = outline(i);
                    if (!edge || edge->bend == 0 || objects.at(edge->previous).type != ObjectType_Solid
                        || objects.at(edge->next).type != ObjectType_Solid)
                    {
                        continue;
                    }
                    auto previous = outline(edge->previous);
                    auto following = outline(edge->next);
                    if ((previous ? previous->bend : 0) == edge->bend && (following ? following->bend : 0) == edge->bend)
                    {
                        continue;
                    }
                    auto toPrevious = direction(smoothedPosition(edge->previous) - smoothedPosition(i));
                    auto toNext = direction(smoothedPosition(edge->next) - smoothedPosition(i));
                    auto shift = direction(smoothedPosition(i) + (toPrevious + toNext) * (SOLID_OUTLINE_SMOOTHING / 2) - object.position);
                    auto shiftLength = length(shift);
                    if (shiftLength > MAX_SOLID_OUTLINE_SHIFT)
                    {
                        shift *= MAX_SOLID_OUTLINE_SHIFT / shiftLength;
                    }
                    nextPositions.at(slot) = object.position + shift;
                }
                positions.swap(nextPositions);
            }
            for (auto index : smoothingObjects)
            {
                auto const& object = objects.at(index);
                auto const& position = positions.at(object.smoothingIndex);
                auto& output = data.objects.at(*object.vertex);
                output.pos[0] = position.x;
                output.pos[1] = position.y;
            }
        }

        void connections()
        {
            auto near = [&](size_t first, size_t second)
            {
                auto const& object = objects.at(first);
                return length(objects.at(first).position - objects.at(second).position) <= parameters.maxBindingDistance.value[object.colorIndex];
            };
            auto triangle = [&](size_t a, size_t b, size_t c)
            {
                if (objects.at(b).vertex && objects.at(c).vertex && near(a, b) && near(a, c) && near(b, c))
                {
                    data.triangles.insert(data.triangles.end(), {*objects.at(a).vertex, *objects.at(b).vertex, *objects.at(c).vertex});
                }
            };
            for (size_t i = 0; i < objects.size(); ++i)
            {
                auto const& object = objects.at(i);
                if (!object.vertex)
                {
                    continue;
                }
                auto firstWeights = object.selected != 0 && object.type == ObjectType_Cell ? scene.getObject(i).connectionWeights : std::span<float const>{};
                for (size_t j = 0; j < object.connectionCount; ++j)
                {
                    auto neighborIndex = connectionTarget(i, j);
                    auto const& neighbor = objects.at(neighborIndex);
                    if (neighbor.vertex && object.id < neighbor.id && near(i, neighborIndex))
                    {
                        data.lines.insert(data.lines.end(), {*object.vertex, *neighbor.vertex});
                        if (object.selected != 0)
                        {
                            auto firstWeight = object.type == ObjectType_Cell
                                ? connectionWeight(firstWeights, j)
                                : 0.0f;
                            auto secondWeight = neighbor.type == ObjectType_Cell
                                ? connectionWeight(scene.getObject(neighborIndex).connectionWeights, backIndex(neighborIndex, i))
                                : 0.0f;
                            for (auto index : {i, neighborIndex})
                            {
                                auto const& pos = objects.at(index).position;
                                auto rgb = color(index);
                                data.arrows.push_back(
                                    {{pos.x, pos.y},
                                     {float((rgb >> 16) & 255) / 255, float((rgb >> 8) & 255) / 255, float(rgb & 255) / 255},
                                     firstWeight,
                                     secondWeight});
                            }
                        }
                    }
                    if (object.connectionCount <= 1)
                    {
                        continue;
                    }
                    auto previous = connected(i, static_cast<int>(j) - 1);
                    if (object.id > neighbor.id || object.id > objects.at(previous).id)
                    {
                        continue;
                    }
                    auto polygon = sector(i, static_cast<int>(j));
                    if (polygon.triangle)
                    {
                        triangle(i, previous, neighborIndex);
                    }
                    if (polygon.quad && object.id < objects.at(*polygon.quad).id)
                    {
                        triangle(i, neighborIndex, *polygon.quad);
                        triangle(i, *polygon.quad, previous);
                    }
                }
            }
        }

        void locations()
        {
            auto add = [&](RealVector2D const& position,
                           FloatColorRGB const& color,
                           int shape,
                           float first,
                           float second,
                           float fadeout,
                           float opacity,
                           int field,
                           float fieldFirst,
                           float fieldSecond,
                           bool colored)
            {
                data.locations.push_back(
                    {{position.x, position.y},
                     {color.r, color.g, color.b},
                     shape,
                     first,
                     second,
                     fadeout,
                     opacity,
                     field,
                     fieldFirst,
                     fieldSecond,
                     colored ? 1 : 0});
            };
            for (int i = 0; i < parameters.numLayers; ++i)
            {
                ForceField field = ForceField_None;
                auto fieldFirst = 0.0f;
                auto fieldSecond = 0.0f;
                auto enabledField = parameters.layerForceFieldType.layerValues[i];
                if (enabledField.enabled && parameters.layerShowForceField.layerValues[i])
                {
                    field = enabledField.value;
                    if (field == ForceField_Radial)
                    {
                        fieldFirst = parameters.layerRadialForceFieldOrientation.layerValues[i] == Orientation_Clockwise ? 1 : -1;
                    }
                    else if (field == ForceField_Linear)
                    {
                        fieldFirst = parameters.layerLinearForceFieldAngle.layerValues[i];
                    }
                    else if (field == ForceField_PerlinNoise)
                    {
                        fieldFirst = parameters.layerPerlinNoiseForceFieldSpatialSize.layerValues[i];
                        fieldSecond = float(timestep) / std::max(1.0f, parameters.layerPerlinNoiseForceFieldTemporalSize.layerValues[i]);
                    }
                }
                auto color = parameters.backgroundColor.layerValues[i];
                if (!color.enabled && field == ForceField_None)
                {
                    continue;
                }
                auto pos = correctedPosition(parameters.layerPosition.layerValues[i]);
                auto shape = parameters.layerShape.layerValues[i];
                auto radius = parameters.layerCoreRadius.layerValues[i];
                auto rect = parameters.layerCoreRect.layerValues[i];
                for (int y = -1; y <= 1; ++y)
                {
                    for (int x = -1; x <= 1; ++x)
                    {
                        add(pos + RealVector2D{x * worldSize.x, y * worldSize.y},
                            color.value,
                            shape,
                            shape == 0 ? radius : rect.x,
                            shape == 0 ? 0 : rect.y,
                            parameters.layerFadeoutRadius.layerValues[i],
                            parameters.layerOpacity.layerValues[i],
                            field,
                            fieldFirst,
                            fieldSecond,
                            color.enabled);
                    }
                }
            }
            for (int i = 0; i < parameters.numSources; ++i)
            {
                if (!parameters.sourceShowRadiationCenter.sourceValues[i])
                {
                    continue;
                }
                auto pos = correctedPosition(parameters.sourcePosition.sourceValues[i]);
                auto light = parameters.sourceLightColor.sourceValues[i];
                FloatColorRGB color{light.r * 0.45f, light.g * 0.45f, light.b * 0.45f};
                auto shape = parameters.sourceShapeType.sourceValues[i];
                auto radius = parameters.sourceCircularRadius.sourceValues[i];
                auto rect = parameters.sourceRectangularRect.sourceValues[i];
                for (auto offset :
                     {RealVector2D{}, RealVector2D{worldSize.x, 0}, RealVector2D{-worldSize.x, 0}, RealVector2D{0, worldSize.y}, RealVector2D{0, -worldSize.y}})
                {
                    add(pos + offset,
                        color,
                        shape,
                        shape == 0 ? radius : rect.x,
                        shape == 0 ? 0 : rect.y,
                        shape == 0 ? radius / 5 : radius / std::min(rect.x, rect.y) / 5,
                        1,
                        ForceField_None,
                        0,
                        0,
                        true);
                }
            }
        }

        void shadowGrid()
        {
            auto const& grid = request.shadowGrid;
            auto count = grid.getNumNodes();
            if (count == 0)
            {
                return;
            }
            if (!std::isfinite(grid.nodeDistance) || grid.nodeDistance <= 0)
            {
                throw std::invalid_argument("Invalid shadow grid spacing");
            }
            data.shadows.resize(count);
            for (size_t index = 0; index < objects.size(); ++index)
            {
                auto const& object = objects.at(index);
                auto range = [&](float coordinate, float origin, int size, float period)
                {
                    return std::pair{
                        std::max(int(std::ceil((origin - grid.nodeDistance - coordinate) / period)), -MAX_SHADOW_COPY_DISTANCE),
                        std::min(int(std::floor((origin + size * grid.nodeDistance - coordinate) / period)), MAX_SHADOW_COPY_DISTANCE)};
                };
                auto [firstX, lastX] = range(object.position.x, grid.origin.x, grid.size.x, worldSize.x);
                auto [firstY, lastY] = range(object.position.y, grid.origin.y, grid.size.y, worldSize.y);
                auto radius = object.type == ObjectType_Solid ? RayTracedObjectSizes::SolidRadius
                    : object.type == ObjectType_FreeCell      ? RayTracedObjectSizes::FreeCellRadius
                                                                                      : RayTracedObjectSizes::CellRadius;
                auto area = Const::Pi * radius * radius;
                auto rgb = vertexColor(index);
                auto brightness = std::max({rgb.at(0), rgb.at(1), rgb.at(2)});
                for (int y = firstY; y <= lastY; ++y)
                {
                    for (int x = firstX; x <= lastX; ++x)
                    {
                        if (object.vertex && x == 0 && y == 0)
                        {
                            continue;
                        }
                        auto node = (object.position + RealVector2D{x * worldSize.x, y * worldSize.y} - grid.origin) / grid.nodeDistance;
                        auto baseX = int(std::floor(node.x));
                        auto baseY = int(std::floor(node.y));
                        for (int corner = 0; corner < 4; ++corner)
                        {
                            auto nx = baseX + (corner & 1);
                            auto ny = baseY + (corner >> 1);
                            if (nx < 0 || ny < 0 || nx >= grid.size.x || ny >= grid.size.y)
                            {
                                continue;
                            }
                            auto weight = ((corner & 1) ? node.x - baseX : 1 - (node.x - baseX)) * ((corner >> 1) ? node.y - baseY : 1 - (node.y - baseY))
                                * ShadowGridNodeData::FixedPointScale;
                            auto& destination = data.shadows.at(ny * grid.size.x + nx);
                            auto add = [&](uint32_t& sum, float value) { sum += static_cast<uint32_t>(weight * value + 0.5f); };
                            if (object.type == ObjectType_Fluid)
                            {
                                add(destination.numFluids, 1);
                            }
                            else if (object.type == ObjectType_Solid)
                            {
                                add(destination.solidArea, area);
                            }
                            else
                            {
                                add(destination.tissueArea, area);
                                for (size_t channel = 0; channel < 3; ++channel)
                                {
                                    add(destination.tissueHueArea[channel], area * (brightness > 0.02f ? std::min(rgb.at(channel) / brightness, 1.0f) : 0.5f));
                                }
                            }
                        }
                    }
                }
            }
        }

        GeometrySceneSource const& scene;
        SimulationParameters const& parameters;
        RealVector2D worldSize;
        uint64_t timestep;
        GeometryRequest const& request;
        RealVector2D renderedTopLeft;
        float margin = 10;
        std::vector<RenderObject>& objects;
        std::vector<uint32_t>& connectionIndices;
        std::optional<GeometryIndexedConnectionStorage> directConnections;
        boost::unordered_flat_map<uint64_t, size_t>& indices;
        GeometryData& data;
        std::vector<RealVector2D>& positions;
        std::vector<RealVector2D>& nextPositions;
        std::vector<uint32_t>& smoothingObjects;
        GeometryStorageVector<FluidParticleVertexData>& orderedFluids;
    };
}

struct SimulationGeometryExtractor::Workspace
{
    GeometryWorkspace geometry;
};

SimulationGeometryExtractor::SimulationGeometryExtractor() = default;
SimulationGeometryExtractor::~SimulationGeometryExtractor() = default;
SimulationGeometryExtractor::SimulationGeometryExtractor(SimulationGeometryExtractor&& other) noexcept = default;
SimulationGeometryExtractor& SimulationGeometryExtractor::operator=(SimulationGeometryExtractor&& other) noexcept = default;

SimulationGeometryExtractor::SimulationGeometryExtractor(SimulationGeometryExtractor const& other)
    : _activities(other._activities)
{}

SimulationGeometryExtractor& SimulationGeometryExtractor::operator=(SimulationGeometryExtractor const& other)
{
    if (this != &other)
    {
        _activities = other._activities;
        _workspace.reset();
    }
    return *this;
}

void SimulationGeometryExtractor::reset(ContentDesc const& scene)
{
    _workspace.reset();
    _activities.clear();
    updateScene(scene);
}

void SimulationGeometryExtractor::updateScene(ContentDesc const& scene)
{
    clearLiveFlags();
    for (auto const& object : scene._objects)
    {
        if (object.getObjectType() == ObjectType_Cell)
        {
            _activities.try_emplace(object._id, RenderedActivity{activityTarget(stateFromDescription(object)), true, 0}).first->second.live = true;
        }
    }
    boost::unordered::erase_if(_activities, [](auto const& item) { return !item.second.live; });
}

void SimulationGeometryExtractor::clearLiveFlags()
{
    for (auto& item : _activities)
    {
        item.second.live = false;
    }
}

void SimulationGeometryExtractor::copy(
    GeometryBuffers const& buffers,
    ContentDesc const& scene,
    SettingsForSimulation const& settings,
    uint64_t timestep,
    GeometryRequest const& request,
    std::unordered_map<uint64_t, GeometryObjectState> const& states)
{
    if (!_workspace)
    {
        _workspace = std::make_unique<Workspace>();
    }
    ContentGeometrySource source(scene, states, _workspace->geometry.creatures);
    copySource(buffers, source, settings, timestep, request);
}

void SimulationGeometryExtractor::copySource(
    GeometryBuffers const& buffers,
    GeometrySceneSource const& scene,
    SettingsForSimulation const& settings,
    uint64_t timestep,
    GeometryRequest const& request)
{
    if (!buffers || buffers->isMemoryShareable())
    {
        throw std::invalid_argument("Host geometry extraction requires non-shared geometry buffers");
    }
    if (!_workspace)
    {
        _workspace = std::make_unique<Workspace>();
    }
    if (auto views = dynamic_cast<_HostGeometryViewBuffers*>(buffers.get()))
    {
        views->clearBorrowedData();
    }
    auto const profile = []
    {
        auto value = std::getenv("ALIEN_GEOMETRY_PROFILE");
        return value != nullptr && std::string_view(value) == "1";
    }();
    auto start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    clearLiveFlags();
    auto updateActivity = [&](uint64_t id, uint8_t targetActivity, bool visible)
    {
        auto& rendered = _activities.try_emplace(id, RenderedActivity{targetActivity, true, 0}).first->second;
        rendered.live = true;
        if (visible)
        {
            auto bits = static_cast<uint16_t>(timestep);
            auto elapsed = static_cast<uint16_t>(bits - rendered.timestep);
            if (elapsed != 0)
            {
                auto target = int(targetActivity);
                auto next = target + int(std::round(float(int(rendered.value) - target) * std::exp(-float(elapsed) / ACTIVITY_RESPONSE_TIMESTEPS)));
                if (next == rendered.value && next != target)
                {
                    next += next < target ? 1 : -1;
                }
                rendered = {static_cast<uint8_t>(next), true, bits};
            }
        }
        return rendered.value;
    };
    Extraction extraction(scene, settings, timestep, request, _workspace->geometry, updateActivity);
    auto gathered = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto& output = extraction.data;
    boost::unordered::erase_if(_activities, [](auto const& item) { return !item.second.live; });
    auto& energies = extraction.orderedFluids;
    for (size_t index = 0; index < scene.getNumEnergies(); ++index)
    {
        auto energy = scene.getEnergy(index);
        auto position = extraction.correctedPosition(energy.position);
        if (!extraction.visible(position))
        {
            continue;
        }
        auto selected = energy.selected;
        auto intensity = energy.energy / 350 + 0.10f;
        if (selected)
        {
            intensity *= 5;
        }
        energies.push_back({{position.x, position.y, 0}, {intensity * 0.25f, intensity * 0.25f, intensity}, 0, {energy.velocity.x, energy.velocity.y}});
        if (selected == 1)
        {
            output.selections.push_back({{position.x, position.y}});
        }
    }
    energies.insert(energies.end(), output.fluids.begin(), output.fluids.end());
    output.fluids.swap(energies);
    auto vertices = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    extraction.smooth();
    auto smoothed = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    extraction.connections();
    auto topology = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    extraction.locations();
    extraction.shadowGrid();
    auto shadows = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    _workspace->geometry.trimUnusedCapacity();
    output.upload(buffers, request.shadowGrid, _workspace->geometry.data);
    if (profile)
    {
        auto milliseconds = [](auto begin, auto end) { return std::chrono::duration<double, std::milli>(end - begin).count(); };
        auto const& workspace = _workspace->geometry;
        std::clog << "geometry_extraction_profile objects=" << scene.getNumObjects() << " visible=" << output.objects.size()
                  << " render_object_bytes=" << sizeof(RenderObject) << " object_capacity=" << workspace.objects.capacity()
                  << " connection_capacity=" << workspace.connectionIndices.capacity()
                  << " connection_index_bytes=" << sizeof(decltype(workspace.connectionIndices)::value_type)
                  << " borrowed_connections=" << bool(extraction.directConnections) << " visible_cache_bytes=0"
                  << " smoothing_objects=" << workspace.smoothingObjects.size() << " smoothing_capacity=" << workspace.positions.capacity()
                  << " snapshot_capacity_bytes=" << output.capacityBytes()
                  << " scratch_capacity_bytes=" << geometryCapacityBytes(
                         workspace.positions, workspace.nextPositions, workspace.smoothingObjects, workspace.connectionIndices, workspace.orderedFluids)
                  << " gather_ms=" << milliseconds(start, gathered) << " vertices_ms=" << milliseconds(gathered, vertices)
                  << " smoothing_ms=" << milliseconds(vertices, smoothed) << " topology_ms=" << milliseconds(smoothed, topology)
                  << " shadow_ms=" << milliseconds(topology, shadows) << " total_ms=" << milliseconds(start, std::chrono::steady_clock::now()) << '\n';
    }
}
