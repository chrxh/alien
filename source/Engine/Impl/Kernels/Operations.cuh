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
};

#ifdef USE_WEBGPU
// Packed matches found by one thread of a sensor
struct SensorScanResult
{
    uint64_t lookupResult;
    uint64_t nearRangeResult;
};
#endif
