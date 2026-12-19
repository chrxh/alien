#pragma once

#include <cstdint>

#include <cuda_fp16.h>

#include <Data/CellTypeConstants.h>
#include <Data/EngineConstants.h>
#include <Data/NeuralNetWeight.h>
#include <Data/SimulationParametersTypes.h>

struct NeuralNetGenome
{
    NeuralNetWeight weights[NEURAL_NET_OUTPUTS * NEURAL_NET_INPUTS];
    float biases[NEURAL_NET_OUTPUTS];
    ActivationFunction activationFunctions[NEURAL_NET_OUTPUTS];
    float connectionWeights[MAX_OBJECT_CONNECTIONS];
};

struct BaseGenome
{};

struct VoidGenome
{};

struct DepotGenome
{
    float storageLimit;
};

struct DetectEnergyGenome
{
    float minDensity;
};

struct DetectSolidGenome
{};

struct DetectFreeCellGenome
{
    float minDensity;
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct DetectCreatureGenome
{
    uint32_t minNumCells;       // 0 = no restriction
    uint32_t maxNumCells;       // 0 = no restriction
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    LineageRestriction restrictToLineage;
};

union SensorModeGenome
{
    DetectEnergyGenome detectEnergy;
    DetectSolidGenome detectSolid;
    DetectFreeCellGenome detectFreeCell;
    DetectCreatureGenome detectCreature;
};

struct SensorGenome
{
    bool autoTrigger;
    bool tagForAttackers;
    SensorMode mode;
    SensorModeGenome modeData;
    uint16_t minRange;
    uint16_t maxRange;
};

struct ConstructorGenome
{
    uint32_t autoTriggerInterval;  // 0 = manual (triggered by signal), > 0 = auto trigger
    uint16_t geneIndex;
    float constructionAngle;
    ProvideEnergyGenome provideEnergy;
    bool separation;
    uint8_t numBranches;  // For separation = false
    int numConcatenations;
};

struct SquareSignalGenome
{
    int period;
};

struct SawtoothSignalGenome
{
    int period;
};

union GeneratorModeGenome
{
    SquareSignalGenome squareSignal;
    SawtoothSignalGenome sawtoothSignal;
};

struct GeneratorGenome
{
    bool additive;
    float minValue;
    float maxValue;
    int timeOffset;
    GeneratorMode mode;
    GeneratorModeGenome modeData;
};

struct AttackFreeCellGenome
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct AttackCreatureGenome
{};

union AttackerModeGenome
{
    AttackFreeCellGenome attackFreeCell;
    AttackCreatureGenome attackCreature;
};

struct AttackerGenome
{
    AttackerMode mode;
    AttackerModeGenome modeData;
};

struct InjectorGenome
{
    uint16_t geneIndex;
};

struct AutoBendingGenome
{
    float maxAngleDeviation;     // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1
};

struct ManualBendingGenome
{
    float maxAngleDeviation;     // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1
};

struct AngleBendingGenome
{
    float maxAngleDeviation;         // Between 0 and 1
    float attractionRepulsionRatio;  // Between 0 and 1
};

struct AutoCrawlingGenome
{
    float maxDistanceDeviation;  // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1
};

struct ManualCrawlingGenome
{
    float maxDistanceDeviation;  // Between 0 and 1
    float forwardBackwardRatio;  // Between 0 and 1
};

struct DirectMovementGenome
{};

union MuscleModeGenome
{
    AutoBendingGenome autoBending;
    ManualBendingGenome manualBending;
    AngleBendingGenome angleBending;
    AutoCrawlingGenome autoCrawling;
    ManualCrawlingGenome manualCrawling;
    DirectMovementGenome directMovement;
};

struct MuscleGenome
{
    MuscleMode mode;
    MuscleModeGenome modeData;
};

struct DefenderGenome
{
    DefenderMode mode;
};

struct ReconnectSolidGenome
{};

struct ReconnectFreeCellGenome
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
};

struct ReconnectCreatureGenome
{
    uint32_t minNumCells;       // 0 = no restriction
    uint32_t maxNumCells;       // 0 = no restriction
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    LineageRestriction restrictToLineage;
};

union ReconnectorModeGenome
{
    ReconnectSolidGenome reconnectSolid;
    ReconnectFreeCellGenome reconnectFreeCell;
    ReconnectCreatureGenome reconnectCreature;
};

struct ReconnectorGenome
{
    ReconnectorMode mode;
    ReconnectorModeGenome modeData;
};

struct DetonatorGenome
{
    int32_t countdown;
};

struct DigestorGenome
{
    float rawEnergyConductivity;  // Between 0 and 1
};

struct SignalDelayGenome
{
    uint8_t delay;
};

struct SignalRecorderGenome
{
    bool readOnly;
    uint8_t numWrittenSignalEntries;
};

struct SignalStorageGenome
{
    bool readOnly;
};

struct SignalIntegratorGenome
{
    float newSignalWeight;  // Between 0 and 1
};

union MemoryModeDataGenome
{
    SignalDelayGenome signalDelay;
    SignalRecorderGenome signalRecorder;
    SignalStorageGenome signalStorage;
    SignalIntegratorGenome signalIntegrator;
};

struct SignalEntryGenome
{
    float channels[STANDARD_NEURONS_PER_CELL];
};

struct MemoryGenome
{
    MemoryMode mode;
    MemoryModeDataGenome modeData;

    uint8_t numSignalEntries;
    uint16_t channelBitMask;
    SignalEntryGenome* signalEntries;  // Pointer to heap memory
};

struct SenderGenome
{
    uint8_t range;
    bool oneway;
};

struct ReceiverGenome
{
    uint16_t restrictToColors;  // Bitset: bit i set = color i allowed, 0x3ff = all colors
    LineageRestriction restrictToLineage;
};

union CommunicatorModeDataGenome
{
    SenderGenome sender;
    ReceiverGenome receiver;
};

struct CommunicatorGenome
{
    CommunicatorMode mode;
    CommunicatorModeDataGenome modeData;
};

union CellTypeDataGenome
{
    BaseGenome base;
    DepotGenome depot;
    SensorGenome sensor;
    GeneratorGenome generator;
    AttackerGenome attacker;
    InjectorGenome injector;
    MuscleGenome muscle;
    DefenderGenome defender;
    ReconnectorGenome reconnector;
    DetonatorGenome detonator;
    DigestorGenome digestor;
    MemoryGenome memory;
    CommunicatorGenome communicator;
    VoidGenome voidCell;
};

struct Node
{
    float referenceAngle;
    int color;
    bool restartConstruction;

    NeuralNetGenome neuralNetwork;
    CellType cellType;
    CellTypeDataGenome cellTypeData;
    bool constructorAvailable;      // If true, constructor holds valid data
    ConstructorGenome constructor;  // Optional constructor data
};

struct Gene
{
    Char64 name;
    ConstructorShape shape;
    float stiffness;
    float connectionDistance;
    bool homogeneousCellType;

    int numNodes;
    Node* nodes;

    // Temporary data
    uint32_t transitiveNumCells;
    uint32_t bodyNumCells;  // Cells of this gene and of all non-separated genes it constructs
};

struct NeuronMutation
{
    float nodeProbability;
    float weightChangeSigma;
    float biasChangeSigma;
    float actfnChangeProbability;
};

struct ConnectionMutation
{
    float nodeProbability;
    float valueChangeSigma;
};

struct CellTypePropertiesMutation
{
    float nodeProbability;
    float valueChangeSigma;
    float enumChangeProbability;
};

struct GeometryMutation
{
    float geneProbability;
    float valueChangeSigma;
    float enumChangeProbability;
};

struct CellTypeModeMutation
{
    float nodeProbability;
};

struct CellTypeMutation
{
    float nodeProbability;
};

struct CustomizationMutation
{
    float genomeProbability;
    float nodeProbability;
};

struct VoidMutation
{
    float nodeProbability;
};

struct ExtendGeneMutation
{
    float geneProbability;
};

struct AddNodeMutation
{
    float nodeProbability;
};

struct TrimGeneMutation
{
    float geneProbability;
};

struct DeleteNodeMutation
{
    float nodeProbability;
};

struct AddGeneMutation
{
    float geneProbability;
};

struct DuplicateGeneMutation
{
    float geneProbability;
};

struct DeleteGeneMutation
{
    float geneProbability;
};

struct SwapGeneMutation
{
    float geneProbability;
};

struct CopyNodeSectionMutation
{
    float geneProbability;
};

struct MoveNodeSectionMutation
{
    float geneProbability;
};

struct RollOutGeneMutation
{
    float geneProbability;
};

struct CompactGeneMutation
{
    float geneProbability;
};

struct ConstructorMutation
{
    float nodeProbability;
    float valueChangeSigma;
    float enumChangeProbability;
    float constructorToggleProbability;
};

struct MutationRates
{
    NeuronMutation neuronMutations[2];
    ConnectionMutation connectionMutations[2];
    CellTypePropertiesMutation cellTypePropertiesMutations[2];
    GeometryMutation geometryMutations[2];
    CellTypeModeMutation cellTypeModeMutation;
    CellTypeMutation cellTypeMutation;
    CustomizationMutation customizationMutation;
    VoidMutation voidMutation;
    ExtendGeneMutation extendGeneMutation;
    AddNodeMutation addNodeMutation;
    TrimGeneMutation trimGeneMutation;
    DeleteNodeMutation deleteNodeMutation;
    CopyNodeSectionMutation copyNodeSectionMutation;
    MoveNodeSectionMutation moveNodeSectionMutation;
    RollOutGeneMutation rollOutGeneMutation;
    CompactGeneMutation compactGeneMutation;
    AddGeneMutation addGeneMutation;
    DuplicateGeneMutation duplicateGeneMutation;
    DeleteGeneMutation deleteGeneMutation;
    SwapGeneMutation swapGeneMutation;
    ConstructorMutation constructorMutations[2];
};

struct Genome
{
    uint64_t id;
    Char64 name;
    int numGenes;
    Gene* genes;

    float frontAngle;
    bool resistanceToInjection;
    bool applyMetaMutations;
    MutationRates mutationRates;

    // Temporary data
    uint64_t genomeIndex;  // May be invalid
};
