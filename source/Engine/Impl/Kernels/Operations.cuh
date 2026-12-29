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

// Linked list with the objects that an attacker reaches
struct AttackerTarget
{
    Object* object;
    int nextTargetIndex;
    float energyFraction;
};

// Entry of a hash table with linked lists, see SensorDetectionHelper
struct SensorDetection
{
    Creature* creature;
    uint16_t detectingCreatureIdPart;  // Lower 16 bits of the id of the creature whose sensor detected the other creature
    uint16_t restrictToColors;
    int nextDetectionIndex;
};

// Energy that flows from a cell to a connected cell in a timestep
struct EnergyFlow
{
    float usableEnergy;
    int withRawEnergy;  // Writing smaller types needs atomic operations in browsers
};

// Genome that is mutated by several kernels before the creature adopts it
struct GenomeMutation
{
    Creature* creature;
    Genome* genome;
    float accumulatedMutations;
};
