#pragma once

#include <cstddef>
#include <cstdint>

#include <Base/MathTypes.h>
#include <Data/CellTypeConstants.h>

struct SelectionObjectData
{
    uint64_t id;
    RealVector2D position;
    RealVector2D velocity;
    ObjectType type;
    uint64_t creatureId;
    size_t connectionCount;
};

struct SelectionEnergyData
{
    uint64_t id;
    RealVector2D position;
    RealVector2D velocity;
};

// Borrowed fields and indexed connections must remain stable during each selection operation.
class SelectionSceneSource
{
public:
    virtual ~SelectionSceneSource() = default;
    virtual size_t getNumObjects() const = 0;
    virtual uint64_t getObjectId(size_t index) const = 0;
    virtual SelectionObjectData getObject(size_t index) const = 0;
    virtual size_t getConnectionTarget(size_t objectIndex, size_t connectionIndex) const = 0;
    virtual size_t getNumEnergies() const = 0;
    virtual uint64_t getEnergyId(size_t index) const = 0;
    virtual SelectionEnergyData getEnergy(size_t index) const = 0;
};
