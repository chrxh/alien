#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>

#include <Base/MathTypes.h>
#include <Data/CellTypeConstants.h>

struct GeometryObjectState
{
    uint8_t selected = 0;
    CellEvent event = CellEvent_No;
    uint8_t eventCounter = 0;
    RealVector2D eventPosition;
    uint8_t highlightIntensity = 0;
    float signal = 0;
};

struct GeometryObjectData
{
    uint64_t id = 0;
    uint64_t creatureId = 0;
    RealVector2D position;
    RealVector2D velocity;
    float energy = 0;
    float glow = 0;
    ObjectType type = ObjectType_Solid;
    int color = 0;
    CellType cellType = CellType_Base;
    uint32_t lineageId = 0;
    bool hasCreature = false;
    size_t connectionCount = 0;
    size_t connectionStart = 0;
    std::span<float const> connectionWeights;
    GeometryObjectState state;
};

struct GeometryEnergyData
{
    uint64_t id = 0;
    RealVector2D position;
    RealVector2D velocity;
    float energy = 0;
    uint8_t selected = 0;
};

// Each record starts with a native uint32_t target index.
struct GeometryIndexedConnectionStorage
{
    std::span<std::byte const> data;
    size_t stride = sizeof(uint32_t);
};

// Source data, connection storage, and borrowed weights must remain stable throughout extraction.
class GeometrySceneSource
{
public:
    virtual ~GeometrySceneSource() = default;
    virtual size_t getNumObjects() const = 0;
    virtual GeometryObjectData getObject(size_t index) const = 0;
    // Connection targets are source indices when true, otherwise object IDs.
    virtual bool hasIndexedConnections() const = 0;
    virtual std::optional<GeometryIndexedConnectionStorage> getIndexedConnectionStorage() const
    {
        return std::nullopt;
    }
    virtual uint64_t getConnectionTarget(size_t objectIndex, size_t connectionIndex) const = 0;
    virtual size_t getNumEnergies() const = 0;
    virtual GeometryEnergyData getEnergy(size_t index) const = 0;
};
