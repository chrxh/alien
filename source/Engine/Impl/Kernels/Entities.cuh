#pragma once

#include <cuda_fp16.h>

#include <Data/CellTypeConstants.h>
#include <Data/EngineConstants.h>
#include <Data/NeuralNetWeight.h>

#include <Engine/Interface/KernelLaunchSettings.h>

#include "Array.cuh"
#include "Genome.cuh"
#include "Math.cuh"

struct Energy
{
    uint64_t id;
    float2 pos;
    float2 vel;
    uint8_t color;
    float energy;
    Object* lastAbsorbedObject;  // Could be invalid

    // Editing data
    uint8_t selected;  // 0 = no, 1 = selected

    // Auxiliary data
    int locked;  // 0 = unlocked, 1 = locked

    __device__ __inline__ bool tryLock()
    {
        auto result = 0 == atomicExch(&locked, 1);
        if (result) {
            __threadfence();
        }
        return result;
    }

    __device__ __inline__ void releaseLock()
    {
        __threadfence();
        atomicExch(&locked, 0);
    }
};

struct ObjectConnection
{
    Object* object;
    float distance;
    float angleFromPrevious;
};

struct __align__(16) NeuralNet
{
    NeuralNetWeight weights[NEURAL_NET_OUTPUTS * NEURAL_NET_INPUTS];
    float biases[NEURAL_NET_OUTPUTS];
    ActivationFunction activationFunctions[NEURAL_NET_OUTPUTS];
    float connectionWeights[MAX_OBJECT_CONNECTIONS];
};

struct Base
{};

struct VoidCell
{};

struct Depot
{
    float storageLimit;
    float storedUsableEnergy;
};

struct Constructor
{
    // Temp data
    Creature* offspring;  // Must be reset if separated construction is finished
    bool energyNeeded;
    bool readyToConstruct;

    // Genome data
    uint16_t geneIndex;

    // Properties
    uint32_t autoTriggerInterval;  // 0 = manual (triggered by signal), > 0 = auto trigger
    float constructionAngle;
    ProvideEnergy provideEnergy;
    bool separation;
    uint8_t numBranches;  // For separation = false
    float reservedEnergy;
    int numConcatenations;
    uint32_t spawningPointIndex;  // Index in Entities::spawningPoints for seeds placed by a spawning point

    // Process data
    uint16_t currentOffspring;       // Number of creatures already constructed by this constructor
    uint64_t lastConstructedCellId;  // May be invalid

    static auto constexpr SpawningPointIndex_None = 0xffffffffu;
    static auto constexpr SpawningPointIndex_Removed = 0xfffffffeu;

    __device__ __inline__ bool isSpawnedSeed() const { return spawningPointIndex != SpawningPointIndex_None; }
    __device__ __inline__ bool hasSpawningPoint() const { return spawningPointIndex < SpawningPointIndex_Removed; }
    __device__ __inline__ bool diesAfterOffspring() const { return isSpawnedSeed() && separation; }
    __device__ __inline__ bool isBoundToSpawningPoint() const { return isSpawnedSeed() && !separation; }
};

struct DetectEnergy
{
    float minDensity;
};

struct DetectSolid
{};

struct DetectFreeCell
{
    float minDensity;
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct DetectCreature
{
    uint16_t minNumCells;       // 0 = no restriction
    uint16_t maxNumCells;       // 0 = no restriction
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    uint8_t restrictToLineage;  // LineageRestriction
};

union SensorModeData
{
    DetectEnergy detectEnergy;
    DetectSolid detectSolid;
    DetectFreeCell detectFreeCell;
    DetectCreature detectCreature;
};

struct Sensor
{
    SensorMode mode;
    SensorModeData modeData;
    uint16_t minRange;
    uint16_t maxRange;
    float2 lastMatchPos;
    uint16_t lastMatchCreatureIdPart;
    bool lastMatchAvailable;
    bool autoTrigger;
    bool tagForAttackers;
};

struct SquareSignal
{
    int period;
};

struct SawtoothSignal
{
    int period;
};

union GeneratorModeData
{
    SquareSignal squareSignal;
    SawtoothSignal sawtoothSignal;
};

struct Generator
{
    bool additive;
    float minValue;
    float maxValue;
    int timeOffset;
    GeneratorMode mode;
    GeneratorModeData modeData;

    // Process data
    uint32_t numPulses;
};

struct AttackFreeCell
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct AttackCreature
{};

union AttackerModeData
{
    AttackFreeCell attackFreeCell;
    AttackCreature attackCreature;
};

struct Attacker
{
    AttackerMode mode;
    AttackerModeData modeData;
};

struct Injector
{
    uint16_t geneIndex;
};

struct AutoBending
{
    // Fixed data
    float maxAngleDeviation;     // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1

    // Process data
    float initialAngle;  // May be invalid
    bool forward;        // Current direction
};

struct ManualBending
{
    // Fixed data
    float maxAngleDeviation;     // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1

    // Process data
    float initialAngle;  // May be invalid
    float lastAngleDelta;
};

struct AngleBending
{
    // Fixed data
    float maxAngleDeviation;         // Between 0 and 1
    float attractionRepulsionRatio;  // Between 0 and 1

    // Process data
    float initialAngle;  // May be invalid
};

struct AutoCrawling
{
    // Fixed data
    float maxDistanceDeviation;  // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1

    // Process data
    float initialDistance;  // May be invalid
    float lastActualDistance;
    bool forward;  // Current direction
};

struct ManualCrawling
{
    // Fixed data
    float maxDistanceDeviation;  // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1

    // Process data
    float initialDistance;  // May be invalid
    float lastActualDistance;
    float lastDistanceDelta;
};

struct DirectMovement
{};

union MuscleModeData
{
    AutoBending autoBending;
    ManualBending manualBending;
    AngleBending angleBending;
    AutoCrawling autoCrawling;
    ManualCrawling manualCrawling;
    DirectMovement directMovement;
};

struct Muscle
{
    // Fixed data
    MuscleMode mode;
    MuscleModeData modeData;

    // Additional rendering data
    float lastMovementX;
    float lastMovementY;

    __inline__ __device__ bool isBendingMuscle() const
    {
        return mode == MuscleMode_AutoBending || mode == MuscleMode_ManualBending || mode == MuscleMode_AngleBending;
    }
};

struct Defender
{
    DefenderMode mode;
};

struct ReconnectSolid
{};

struct ReconnectFreeCell
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct ReconnectCreature
{
    uint32_t minNumCells;       // 0 = no restriction
    uint32_t maxNumCells;       // 0 = no restriction
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    LineageRestriction restrictToLineage;
};

union ReconnectorModeData
{
    ReconnectSolid reconnectSolid;
    ReconnectFreeCell reconnectFreeCell;
    ReconnectCreature reconnectCreature;
};

struct Reconnector
{
    ReconnectorMode mode;
    ReconnectorModeData modeData;
};

struct Detonator
{
    DetonatorState state;
    int32_t countdown;
};

struct Digestor
{
    float rawEnergyConductivity;  // Between 0 and 1
    float byproductEnergy;
    int byproductColor;
};

struct SignalDelay
{
    uint8_t delay;
    uint8_t numSignalEntriesInitialized;
    uint8_t ringBufferIndex;
};

struct SignalRecorder
{
    bool readOnly;
    SignalRecorderState state;
    uint8_t numWrittenSignalEntries;
    uint8_t numReadSignalEntries;
};

struct SignalStorage
{
    bool readOnly;
};

struct SignalIntegrator
{
    float newSignalWeight;  // Between 0 and 1
};

union MemoryModeData
{
    SignalDelay signalDelay;
    SignalRecorder signalRecorder;
    SignalStorage signalStorage;
    SignalIntegrator signalIntegrator;
};

struct __align__(16) SignalEntry
{
    float channels[STANDARD_NEURONS_PER_CELL];
};

struct Memory
{
    MemoryMode mode;
    MemoryModeData modeData;

    uint8_t numSignalEntries;
    uint16_t channelBitMask;
    SignalEntry* signalEntries;  // Pointer to SignalEntry[MAX_CELL_MEMORY_ENTRIES] in heap
};

struct Sender
{
    uint8_t range;
    bool oneway;
};

struct Receiver
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    LineageRestriction restrictToLineage;
};

union CommunicatorModeData
{
    Sender sender;
    Receiver receiver;
};

struct Communicator
{
    CommunicatorMode mode;
    CommunicatorModeData modeData;
};

union CellTypeData
{
    Base base;
    Depot depot;
    Sensor sensor;
    Generator generator;
    Attacker attacker;
    Injector injector;
    Muscle muscle;
    Defender defender;
    Reconnector reconnector;
    Detonator detonator;
    Digestor digestor;
    Memory memory;
    Communicator communicator;
    VoidCell voidCell;
};
static_assert(sizeof(CellTypeData) == 32, "CellTypeData must stay 32 bytes, a larger size enlarges every cell by 16 bytes");

struct __align__(16) NeuralActivity
{
    float signals[STANDARD_NEURONS_PER_CELL];
    float memory[MEMORY_NEURONS_PER_CELL];
};

struct uint32_float
{
    uint32_t uint32Part;
    float floatPart;
};
union TempValue
{
    uint64_t as_uint64;
    uint32_float as_uint32_float;
    float2 as_float2;
};

struct Creature
{
    uint64_t id;
    uint64_t ancestorId;  // May be invalid

    uint32_t generation;
    uint32_t numCells;

    Genome* genome;
    MutationState mutationState;

    uint32_t lineageId;
    float accumulatedMutations;             // Never reset, total over the whole ancestry
    float accumulatedMutationsInLineage;    // Reset when a new lineage is formed

    // Process data
    uint32_t headUpdateId;                // Will be updated regularly to trigger head updates
    uint32_t nextConstructionId;
    CreatureState creatureState;
    uint64_t externalEnergyInflowCellId;  // May be invalid, only used for externalEnergyInflowOnlyForFirstOffspring

    // Temporary data
    uint64_t creatureIndex;  // May be invalid
    uint32_t genomeColorBitset;  // Must be updated whenever the genome is replaced or changed

    __device__ __inline__ bool isSameLineage(Creature* other)
    {
        return lineageId == other->lineageId;
    }

    __device__ __inline__ void updateGenomeColorBitset()
    {
        auto colorBitset = 0u;
        for (int i = 0; i < genome->numGenes; ++i) {
            auto const& gene = genome->genes[i];
            for (int j = 0; j < gene.numNodes; ++j) {
                colorBitset |= 1u << gene.nodes[j].color;
            }
        }
        genomeColorBitset = colorBitset;
    }
};

struct ElasticSolid
{
    float energy;

    // Cluster data
    uint32_t clusterIndex;
    int32_t clusterBoundaries;  // 1 = cluster occupies left boundary, 2 = cluster occupies upper boundary
    AtomicFloat2<24> clusterPos;
    AtomicFloat2<32> clusterVel;
    AtomicFloat<24> clusterAngularMomentum;
    AtomicFloat<8> clusterAngularMass;
    uint32_t numCellsInCluster;
};

// Contact of an object with the surface of another rigid body or of static objects
struct RigidContact
{
    static auto constexpr NoBody = -1;

    bool exists;
    bool active;
    int otherBodyIndex;  // NoBody for static objects
    float2 normal;       // Points to the object
    float2 otherRelPos;  // Relative to the pivot of the other body
    float2 otherVel;     // For static objects
    float gap;           // Negative if the bodies penetrate each other
    float impulse;
    float frictionImpulse;
    float correctionImpulse;
};

// Contacts of an object that belongs to no rigid body with the surfaces of the two closest rigid bodies
struct SoftContact
{
    Object* object;
    float2 correctionVel;
    RigidContact contacts[2];  // The closest body comes last, so that its contact takes precedence
};

// Sums over the objects of a rigid body
struct RigidMotionSums
{
    AtomicSum<32> centerCosX;  // The coordinates of the center as angles, whose average also exists across the borders of the world
    AtomicSum<32> centerSinX;
    AtomicSum<32> centerCosY;
    AtomicSum<32> centerSinY;
    AtomicSum<24> posX;
    AtomicSum<24> posY;
    AtomicSum<24> framePosX;
    AtomicSum<24> framePosY;
    AtomicSum<32> velX;
    AtomicSum<32> velY;
    AtomicSum<16> inertia;
    AtomicSum<24> angularMomentum;
    AtomicSum<16> rotationCos;
    AtomicSum<16> rotationSin;
};

// Sums over the contacts of a rigid body
struct RigidImpulseSums
{
    AtomicSum<32> impulseX;
    AtomicSum<32> impulseY;
    AtomicSum<32> angularImpulse;
    AtomicSum<32> correctionImpulseX;
    AtomicSum<32> correctionImpulseY;
    AtomicSum<32> correctionAngularImpulse;
};

struct RigidBody
{
    int numObjects;
    int numStaticObjects;
    int numOutdatedObjects;  // Objects whose frame does not fit to the object that represents the body
    int contactWeight;  // Sum of all active contacts

    union
    {
        RigidMotionSums motionSums;    // Until the motion is calculated
        RigidImpulseSums impulseSums;  // Afterwards
    };

    float2 pivot;  // Static object or center of mass
    float2 framePivot;
    float2 rotation;  // Cosine and sine of the angle between the frame and the body
    float2 vel;
    float2 correctionVel;
    float angularVel;  // In radians per timestep
    float correctionAngularVel;
    float inverseMass;
    float inverseInertia;
};

struct RigidSolid
{
    float energy;

    // The frame contains the shape of the body and is kept as long as the body consists of the same objects. Rounding errors do not accumulate this way.
    int frameSize;  // Number of objects in the frame, 0 = invalid
    uint64_t frameId;
    float2 framePos;

    // Temporary data
    float2 relPos;  // Position relative to the pivot of the body, also distinguishes positions of bodies that are as large as the world
    int bodyIndex;  // Index in SimulationData::rigidSolids of the object that represents the body
    bool isFrameOutdated;
    RigidContact contact;
    RigidBody body;  // Only valid for the object that represents the body

    __device__ __inline__ void invalidateFrame() { frameSize = 0; }
};

struct Fluid
{
    float energy;
    float glow;
};

// Durations of the attack events in cell function passes. The attacked object remembers the position of its attacker for this long.
auto constexpr AttackedEventDuration = 10;
auto constexpr AttackingEventDuration = 6;

auto constexpr NoRenderedFoodColor = static_cast<uint8_t>(MAX_COLORS);

struct FreeCell
{
    float energy;
    uint32_t age;

    // Additional rendering data
    CellEvent event;
    uint8_t eventCounter;
    float2 eventPos;
};

struct Cell
{
    // Members are ordered for cache optimization
    float usableEnergy;
    float frontAngle;  // May be invalid
    uint32_t age;
    CellState cellState;
    uint32_t activationTime;
    uint32_t headUpdateId;
    uint32_t concatenationIndex;

    uint16_t nodeIndex;
    uint16_t geneIndex;
    uint16_t constructionId;  // Unique within the creature for each constructed branch
    uint8_t branchIndex;
    uint8_t lastUpdate;  // Timestep since last head update, cell will die if it exceeds threshold
    bool headCell;
    bool constructorAvailable;  // If true, constructor holds valid data
    uint8_t cellType;
    uint8_t renderedFoodColor;

    Creature* creature;
    NeuralNet* neuralNetwork;

    // Events
    CellEvent event;
    uint8_t eventCounter;
    uint8_t highlightIntensity;
    uint8_t renderedActivity;   // Rendering data
    uint16_t renderedTimestep;  // Lower bits of the timestep of the last update of the rendered values
    uint8_t renderedDigestion;
    uint8_t renderedStomach;

    NeuralActivity neuralActivity;
    NeuralActivity futureNeuralActivity;

    // Cell type data
    CellTypeData cellTypeData;
    float rawEnergies[MAX_COLORS];
    float2 eventPos;
    Constructor constructor;  // Optional constructor data

    __device__ __inline__ bool isSameCreature(Cell* otherCell) { return otherCell->creature->id == this->creature->id; }

    __device__ __inline__ float getRawEnergy() const
    {
        auto result = 0.0f;
        for (auto const& rawEnergy : rawEnergies) {
            result += rawEnergy;
        }
        return result;
    }

    __device__ __inline__ float getEnergy() const
    {
        auto result = usableEnergy + getRawEnergy();
        if (constructorAvailable) {
            result += constructor.reservedEnergy;
        }
        if (cellType == CellType_Depot) {
            result += cellTypeData.depot.storedUsableEnergy;
        }
        if (cellType == CellType_Digestor) {
            result += cellTypeData.digestor.byproductEnergy;
        }
        return result;
    }

    // The positive part of signal #0, whose range is [-2, 2], in 8 bit. A cell is fully active while it is attacked, which its telemetry
    // input reports, see NeuronProcessor::calcTelemetryInput.
    __device__ __inline__ uint8_t getRenderedActivityTarget() const
    {
        if (event == CellEvent_Attacked && eventCounter > 0) {
            return 255;
        }
        return static_cast<uint8_t>(min(max(neuralActivity.signals[0] / 2.0f, 0.0f), 1.0f) * 255.0f + 0.5f);
    }

    // A cell is being digested while an attacker draws energy from it, and less so while the event fades out
    __device__ __inline__ uint8_t getRenderedDigestionTarget() const
    {
        if (event != CellEvent_Attacked) {
            return 0;
        }
        return static_cast<uint8_t>(min(eventCounter * 255 / AttackedEventDuration, 255));
    }

    __device__ __inline__ void initRenderingData()
    {
        renderedActivity = getRenderedActivityTarget();
        renderedDigestion = getRenderedDigestionTarget();
        renderedStomach = 0;
        renderedTimestep = 0;
        renderedFoodColor = NoRenderedFoodColor;
    }
};

union ObjectTypeData
{
    ElasticSolid elasticSolid;
    Fluid fluid;
    FreeCell freeCell;
    Cell cell;
    RigidSolid rigidSolid;
};
static_assert(sizeof(ObjectTypeData) == sizeof(Cell), "The other object types must not enlarge the objects");

// Aligned to the 32-byte memory sectors so that the leading members of an object never straddle two sectors
struct alignas(32) Object
{
    // Members are ordered for cache optimization
    float2 pos;
    float2 vel;
    float density;
    ObjectType type;

    float stiffness;
    uint8_t numConnections;
    uint8_t color;
    uint8_t selected;  // 0 = no, 1 = selected, 2 = cluster selected
    uint8_t flags;     // bit0 = isStatic, bit1 = detached, bit2 = sticky

    // Internal algorithm data
    TempValue tempValue1;
    TempValue tempValue2;

    int locked;                    // 0 = unlocked, 1 = locked
    uint32_t connectionsToDelete;  // Bitset, always 0 outside of the structural operations

    // General
    uint64_t id;
    ObjectConnection connections[MAX_OBJECT_CONNECTIONS];

    __device__ __inline__ bool isStatic() const { return flags & 1; }
    __device__ __inline__ int detached() const { return (flags >> 1) & 1; }
    __device__ __inline__ bool isSticky() const { return flags & 4; }

    __device__ __inline__ void setStatic(bool value) { flags = value ? (flags | 1) : (flags & ~1); }
    __device__ __inline__ void setDetached(bool value) { flags = value ? (flags | 2) : (flags & ~2); }
    __device__ __inline__ void setSticky(bool value) { flags = value ? (flags | 4) : (flags & ~4); }

    __device__ __inline__ bool isSolid() const { return type == ObjectType_ElasticSolid || type == ObjectType_RigidSolid; }

    ObjectTypeData typeData;

    __device__ __inline__ int getConnectionIndex(Object* connectedObject)
    {
        for (int i = 0; i < numConnections; i++) {
            if (connections[i].object == connectedObject) {
                return i;
            }
        }
        //CUDA_CHECK(false);
        return 0;
    }

    __device__ __inline__ ObjectConnection& getConnection(int index) { return connections[(index + numConnections) % numConnections]; }
    __device__ __inline__ Object* getConnectedObject(int index) { return connections[(index + numConnections) % numConnections].object; }
    __device__ __inline__ void increaseAngle(int index, float increment)
    {
        auto& angle1 = getConnection(index).angleFromPrevious;
        auto& angle2 = getConnection(index + 1).angleFromPrevious;
        if (angle1 + increment < 0 || angle2 - increment < 0) {
            return;
        }
        angle1 += increment;
        angle2 -= increment;
    }

    __device__ __inline__ float getEnergy() const
    {
        if (type == ObjectType_Cell) {
            return typeData.cell.getEnergy();
        } else if (type == ObjectType_FreeCell) {
            return typeData.freeCell.energy;
        } else if (type == ObjectType_ElasticSolid) {
            return typeData.elasticSolid.energy;
        } else if (type == ObjectType_RigidSolid) {
            return typeData.rigidSolid.energy;
        } else if (type == ObjectType_Fluid) {
            return typeData.fluid.energy;
        } else {
            return 0;
        }
    }

    __device__ __inline__ float getAngelSpan(int connectionIndex1, int connectionIndex2)
    {
        if ((connectionIndex1 - connectionIndex2 + numConnections) % numConnections == 0) {
            return 0;
        }
        auto result = 0.0f;
        for (int i = connectionIndex1 + 1; i < connectionIndex1 + numConnections; i++) {
            auto index = i % numConnections;
            result += connections[index].angleFromPrevious;
            if (index == connectionIndex2) {
                break;
            }
        }
        return Math::getNormalizedAngle(result, 0.0f);
    }

    __device__ __inline__ float getAngelSpan(Object* connectedObject1, Object* connectedObject2)
    {
        auto connectionIndex1 = -1;
        auto connectionIndex2 = -1;
        for (int i = 0; i < numConnections; i++) {
            if (connections[i].object == connectedObject1) {
                connectionIndex1 = i;
            }
            if (connections[i].object == connectedObject2) {
                connectionIndex2 = i;
            }
        }
        if (connectionIndex1 == -1 || connectionIndex2 == -1) {
            return 0;
        }
        return getAngelSpan(connectionIndex1, connectionIndex2);
    }

    __device__ __inline__ void getLock()
    {
        while (1 == atomicExch(&locked, 1)) {
        }
    }

    __device__ __inline__ bool tryLock()
    {
        auto result = 0 == atomicExch(&locked, 1);
        if (result) {
            __threadfence();
        }
        return result;
    }

    __device__ __inline__ void releaseLock()
    {
        __threadfence();
        atomicExch(&locked, 0);
    }
};
static_assert(alignof(Object) <= GpuMemoryAlignmentBytes, "Heap allocations must preserve the alignment of objects");
static_assert(sizeof(Object) % GpuMemoryAlignmentBytes == 0, "Objects in an array must have the alignment of heap allocations");

struct SpawningPointGenome
{
    Genome* genome;
    uint32_t lineageId;
    uint32_t generation;
};

struct SpawningPoint
{
    uint64_t id;
    float2 pos;
    float2 vel;
    int color;
    SpawningPointMode mode;
    bool separation;
    uint32_t interval;  // For separation = true
    int numConcatenations;
    uint32_t autoTriggerInterval;
    uint16_t restrictToColors;
    uint32_t maxNumGenomes;
    uint32_t numGenomes;
    uint32_t genomesCapacity;
    SpawningPointGenome* genomes;
    float radius;

    // Process data
    uint32_t timestepsSinceSpawn;

    // Editing data
    uint8_t selected;

    // Temporary data
    uint64_t uptakeCandidate;  // Random key of a creature in the upper and object index of one of its cells in the lower 32 bits, 0 = none
    int hasSeed;  // Set by the seeds of this spawning point in each cell function step
    uint32_t newIndex;  // Set by the garbage collector to remap the spawning point indices of constructors
};

// Compact 40-byte mirror of Object for the neighbor scan: avoids touching the full ~500-byte Object per neighbor.
struct __align__(8) LightObject
{
    float2 pos;
    float2 vel;
    float density;
    ObjectType type;

    Object* self;         // Self before nextObjectIndex keeps the pointer 8-aligned (40 bytes)
    int nextObjectIndex;  // Next object in the same cell, -1 = end of chain
    uint8_t numConnections;
    uint8_t flags;  // bit0 = isStatic, bit1 = detached, bit2 = sticky

    __device__ __inline__ bool isStatic() const { return flags & 1; }
    __device__ __inline__ int detached() const { return (flags >> 1) & 1; }
    __device__ __inline__ bool isSticky() const { return flags & 4; }

    __device__ __inline__ bool isSolid() const { return type == ObjectType_ElasticSolid || type == ObjectType_RigidSolid; }

    __device__ __inline__ void initFrom(Object* object)
    {
        pos = object->pos;
        vel = object->vel;
        density = object->density;
        type = object->type;
        self = object;
        numConnections = object->numConnections;
        flags = object->flags;
    }
};

template<typename ObjectType>
__device__ __inline__ float getMassForSPH(ObjectType const& object)
{
    if (object->type == ObjectType_Fluid) {
        return 0.1f;
    } else if (object->isSolid()) {
        return 2.0f;
    } else {
        return 1.0f;
    }
}


// Keep the neighbor-scan mirror compact: growing it directly costs memory bandwidth in the hot SPH kernels.
static_assert(sizeof(LightObject) == 40, "LightObject must stay 40 bytes for the neighbor scan");

struct Entities
{
    Array<Object*> objects;
    Array<Energy*> energies;
    Array<SpawningPoint*> spawningPoints;

    Heap heap;

    void init();
    void free();

    __device__ void saveNumEntries();
};

template <>
struct HashFunctor<Object*>
{
    __device__ __inline__ int operator()(Object* const& object) { return abs(static_cast<int>(object->id)); }
};
