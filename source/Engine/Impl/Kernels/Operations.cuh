#pragma once

#include "Base.cuh"

struct AddConnectionPairOperation
{
    bool addTokens;
    Object* object;
    Object* otherObject;
};

struct DelConnectionOperation
{
    Object* object1;
    Object* object2;
};

struct DelObjectOperation
{
    uint64_t objectIndex;
};

union StructureOperationData
{
    AddConnectionPairOperation addConnection;
    DelConnectionOperation delConnection;
    DelObjectOperation delObject;
};

struct StructuralOperation
{
    enum class Type : uint8_t
    {
        AddConnectionPair,
        DelConnection,
        DelObject,
    };
    Type type;
    StructureOperationData data;
};

struct CellTypeOperation
{
    Object* object;
#ifdef USE_WEBGPU
    int preparedData;  // Passed from the first to the second kernel of a cell type
#endif
};

#ifdef USE_WEBGPU
// Energy that flows from a cell to a connected cell in a timestep
struct EnergyFlow
{
    float usableEnergy;
    int withRawEnergy;  // Smaller types need atomic operations in a browser
};

// Linked list with the objects in the reach of an attacker
struct AttackerTarget
{
    Object* object;
    int nextTargetIndex;
};

// Genome that is mutated by several kernels before the creature adopts it
struct GenomeMutation
{
    Creature* creature;
    Genome* genome;
    float accumulatedMutations;
};

// Packed matches found by one thread of a sensor
struct SensorScanResult
{
    uint64_t lookupResult;
    uint64_t nearRangeResult;
};
#endif
