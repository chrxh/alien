#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace AlienMetal
{
#ifdef __METAL_VERSION__
    using UInt = metal::uint;
    using UInt64 = metal::ulong;
    using Int8 = char;
    using Int = int;
    using Float2 = metal::float2;
#else
    using UInt = std::uint32_t;
    using UInt64 = std::uint64_t;
    using Int8 = std::int8_t;
    using Int = std::int32_t;

    struct alignas(8) Float2
    {
        float x = 0;
        float y = 0;
    };
#endif

    enum : UInt
    {
        INVALID_INDEX = 0xffffffffu,
        STATIC_PARTICLE = 1u,
        DETACHED_PARTICLE = 2u,
        STICKY_PARTICLE = 4u,
        SOLID_PARTICLE = 0u,
        FLUID_PARTICLE = 1u,
        FREE_CELL_PARTICLE = 2u,
        CELL_PARTICLE = 3u,
        COLOR_COUNT = 10u,
        SCAN_THREAD_LIMIT = 256u,
        CIRCULAR_LAYER = 0u,
        RECTANGULAR_LAYER = 1u,
        NO_FORCE_FIELD = 0u,
        RADIAL_FORCE_FIELD = 1u,
        CENTRAL_FORCE_FIELD = 2u,
        LINEAR_FORCE_FIELD = 3u,
        PERLIN_FORCE_FIELD = 4u,
        FORCE_FIELD_ENABLED = 1u,
        LAYER_FRICTION_ENABLED = 2u,
        LAYER_MAX_FORCE_ENABLED = 4u,
        LAYER_FUSION_VELOCITY_ENABLED = 8u,
        LAYER_RIGIDITY_ENABLED = 16u,
        LAYER_ABSORPTION_ENABLED = 32u,
        LAYER_RADIATION_ENABLED = 64u,
        LAYER_DISABLE_SOURCES = 128u,
        LAYER_COLOR_TRANSITION_ENABLED = 256u,
        LAYER_MIN_CELL_ENERGY_ENABLED = 512u,
        LAYER_ATTACKER_COST_ENABLED = 1024u,
        LAYER_FOOD_CHAIN_ENABLED = 2048u,
        LAYER_SIZE_PROTECTION_ENABLED = 4096u,
        LAYER_CELL_DEATH_PROBABILITY_ENABLED = 8192u,
        CIRCULAR_SOURCE = 0u,
        RECTANGULAR_SOURCE = 1u,
        SOURCE_LIMIT = 40u,
        ENERGY_DIGESTOR = 1u,
        ENERGY_UNDER_CONSTRUCTION = 2u,
        CONNECTION_LIMIT = 6u
    };

    enum : UInt
    {
        BIOLOGY_READY = 0u,
        BIOLOGY_UNDER_CONSTRUCTION = 1u,
        BIOLOGY_BEING_ACTIVATED = 2u,
        BIOLOGY_DYING = 3u,
        BIOLOGY_INSTANT_DYING = 4u,
        BIOLOGY_STATE_COUNT = 5u,
        BIOLOGY_NOT_MUTATED = 0u,
        BIOLOGY_MUTATION_IN_PROGRESS = 1u,
        BIOLOGY_MUTATED = 2u,
        BIOLOGY_MUTATION_STATE_COUNT = 3u,
        BIOLOGY_HEAD_CELL = 1u,
        BIOLOGY_CONSTRUCTOR = 2u,
        BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE = 4u,
        BIOLOGY_STRUCTURAL_DELETION = 8u,
        BIOLOGY_UPDATE_INTERVAL = 100u
    };

    enum : UInt
    {
        CELL_FUNCTION_INTERVAL = 6u,
        NEURAL_SIGNAL_COUNT = 8u,
        NEURAL_MEMORY_COUNT = 4u,
        NEURAL_INPUT_COUNT = 16u,
        NEURAL_OUTPUT_COUNT = 12u,
        NEURAL_TANH = 0u,
        NEURAL_BINARY_STEP = 1u,
        NEURAL_IDENTITY = 2u,
        NEURAL_ABS = 3u,
        NEURAL_GAUSSIAN = 4u,
        NEURAL_MOD = 5u,
        NEURAL_ACTIVATION_COUNT = 6u,
        CELL_EVENT_NONE = 0u,
        CELL_EVENT_ATTACKING = 1u,
        CELL_EVENT_ATTACKED = 2u,
        CELL_EVENT_DETONATION = 3u,
        CELL_EVENT_COUNT = 4u
    };

    enum : UInt
    {
        SIGNAL_DEPOT_CELL = 1u,
        SIGNAL_SENSOR_CELL = 2u,
        SIGNAL_ATTACKER_CELL = 4u,
        SIGNAL_INJECTOR_CELL = 5u,
        SIGNAL_MUSCLE_CELL = 6u,
        SIGNAL_VOID_CELL = 13u,
        SIGNAL_DETONATOR_CELL = 9u,
        SIGNAL_RECONNECTOR_CELL = 8u,
        RECONNECT_SOLID = 0u,
        RECONNECT_FREE_CELL = 1u,
        RECONNECT_CREATURE = 2u,
        RECONNECTOR_SUCCESS_CHANNEL = 2u,
        DETONATOR_READY = 0u,
        DETONATOR_ACTIVATED = 1u,
        DETONATOR_EXPLODED = 2u,
        DETONATOR_EVENT_DURATION = 30u,
        DETONATOR_SHOCK_DURATION = 8u,
        DETONATOR_THREAD_COUNT = 64u,
        SIGNAL_DEFENDER_CELL = 7u,
        SIGNAL_DIGESTOR_CELL = 10u,
        SIGNAL_GENERATOR_CELL = 3u,
        SIGNAL_MEMORY_CELL = 11u,
        SIGNAL_COMMUNICATOR_CELL = 12u,
        SIGNAL_CELL_TYPE_COUNT = 14u,
        GENERATOR_SQUARE = 0u,
        GENERATOR_SAWTOOTH = 1u,
        SIGNAL_ADDITIVE = 1u,
        SIGNAL_READ_ONLY = 2u,
        COMMUNICATOR_ONEWAY = 4u,
        COMMUNICATOR_SENDER = 0u,
        COMMUNICATOR_RECEIVER = 1u,
        MEMORY_DELAY = 0u,
        MEMORY_RECORDER = 1u,
        MEMORY_STORAGE = 2u,
        MEMORY_INTEGRATOR = 3u,
        MEMORY_ENTRY_LIMIT = 32u
    };

    enum : UInt
    {
        ATTACK_FREE_CELL = 0u,
        ATTACK_CREATURE = 1u,
        ATTACKER_SUCCESS_CHANNEL = 2u,
        INJECTOR_SUCCESS_CHANNEL = 1u,
        DEFEND_AGAINST_ATTACKER = 0u,
        DEFEND_AGAINST_INJECTOR = 1u
    };

    enum : UInt
    {
        MUSCLE_AUTO_BENDING = 0u,
        MUSCLE_MANUAL_BENDING = 1u,
        MUSCLE_ANGLE_BENDING = 2u,
        MUSCLE_AUTO_CRAWLING = 3u,
        MUSCLE_MANUAL_CRAWLING = 4u,
        MUSCLE_DIRECT_MOVEMENT = 5u,
        MUSCLE_MODE_COUNT = 6u
    };

    struct MuscleCellData
    {
        UInt mode;
        float maxDeviation;
        float ratio;
        float initialValue;
        float lastActualDistance;
        float lastDelta;
        UInt forward;
        UInt padding;
        Float2 lastMovement;
#ifndef __METAL_VERSION__
        MuscleCellData()
            : mode(MUSCLE_AUTO_BENDING), maxDeviation(0.2f), ratio(0.8f), initialValue(1.0e16f)
            , lastActualDistance(0), lastDelta(0), forward(1), padding(0), lastMovement{}
        {
        }
#endif
    };

    struct SignalEntryData
    {
        float channels[NEURAL_SIGNAL_COUNT];
#ifndef __METAL_VERSION__
        SignalEntryData() : channels{} {}
#endif
    };

    struct SignalCellData
    {
        UInt type;
        UInt mode;
        UInt flags;
        UInt channelMask;
        float minimum;
        float maximum;
        float newSignalWeight;
        Int period;
        Int timeOffset;
        UInt numPulses;
        UInt entryStart;
        UInt entryCount;
        UInt delay;
        UInt initialized;
        UInt ringIndex;
        UInt recorderState;
        UInt written;
        UInt read;
        float depotLimit;
        float depotStored;
        UInt senderRange;
        UInt receiverColors;
        UInt lineageRestriction;
        UInt gridCell;
        UInt attackColors;
        UInt injectorGeneIndex;
        UInt detonatorState;
        Int detonatorCountdown;
        UInt reconnectorColors;
        UInt reconnectorMinCells;
        UInt reconnectorMaxCells;
#ifndef __METAL_VERSION__
        SignalCellData()
            : type(0), mode(0), flags(0), channelMask(65535), minimum(-1), maximum(1), newSignalWeight(0.5f), period(100), timeOffset(0), numPulses(0)
            , entryStart(0), entryCount(0), delay(1), initialized(0), ringIndex(0), recorderState(0), written(0), read(0)
            , depotLimit(200), depotStored(0), senderRange(15), receiverColors(1023), lineageRestriction(0), gridCell(0), attackColors(1023), injectorGeneIndex(0)
            , detonatorState(DETONATOR_READY), detonatorCountdown(60)
            , reconnectorColors(1023), reconnectorMinCells(0), reconnectorMaxCells(0)
        {
        }
#endif
    };

    struct NeuralNetworkData
    {
        Int8 weights[NEURAL_OUTPUT_COUNT * NEURAL_INPUT_COUNT];
        float biases[NEURAL_OUTPUT_COUNT];
        float connectionWeights[CONNECTION_LIMIT];
        UInt activationFunctions[NEURAL_OUTPUT_COUNT];
#ifndef __METAL_VERSION__
        NeuralNetworkData()
            : weights{}, biases{}, connectionWeights{}, activationFunctions{}
        {
            for (UInt row = 0; row < NEURAL_OUTPUT_COUNT; ++row)
            {
                weights[row * NEURAL_INPUT_COUNT + row] = 32;
                activationFunctions[row] = NEURAL_IDENTITY;
            }
            connectionWeights[0] = 1;
        }
#endif
    };

    struct NeuralActivityData
    {
        float signals[NEURAL_SIGNAL_COUNT];
        float memory[NEURAL_MEMORY_COUNT];
#ifndef __METAL_VERSION__
        NeuralActivityData() : signals{}, memory{} {}
#endif
    };

    struct NeuralStateData
    {
        NeuralActivityData activity;
        Float2 eventPosition;
        UInt event;
        UInt eventCounter;
        UInt highlightIntensity;
        UInt padding;
#ifndef __METAL_VERSION__
        NeuralStateData() : activity{}, eventPosition{}, event(0), eventCounter(0), highlightIntensity(0), padding(0) {}
#endif
    };

#ifdef __METAL_VERSION__
    constant UInt64 BIOLOGY_NO_CONSTRUCTED_CELL = 0x7fffffffffffffffull;
    constant float BIOLOGY_UNSET_FRONT_ANGLE = 1.0e16f;
#else
    inline constexpr UInt64 BIOLOGY_NO_CONSTRUCTED_CELL = 0x7fffffffffffffffull;
    inline constexpr float BIOLOGY_UNSET_FRONT_ANGLE = 1.0e16f;
#endif

    struct CellStateData
    {
#ifdef __METAL_VERSION__
        UInt state;
        UInt activationTime;
        UInt lastUpdate;
        UInt headUpdateId;
        float frontAngle;
        UInt flags;
        UInt creatureIndex;
        float rawEnergyConductivity;
        UInt64 lastConstructedCellId;
#else
        UInt state = BIOLOGY_READY;
        UInt activationTime = 0;
        UInt lastUpdate = 0;
        UInt headUpdateId = 0;
        float frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
        UInt flags = 0;
        UInt creatureIndex = INVALID_INDEX;
        float rawEnergyConductivity = 0;
        UInt64 lastConstructedCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
#endif
#ifdef __METAL_VERSION__
        UInt constructorNodeCount;
        UInt constructorNumConcatenations;
        UInt constructorBranchLimit;
        UInt nodeIndex;
        UInt concatenationIndex;
        UInt branchIndex;
        float constructorReservedEnergy;
        UInt constructorCurrentOffspring;
        UInt constructorGeneIndex;
        UInt geneIndex;
        UInt constructorAutoTriggerInterval;
        float constructorAngle;
        UInt constructorProvideEnergy;
        UInt constructorSeparation;
        UInt constructorReady;
        UInt constructorEnergyNeeded;
        UInt constructorOffspringIndex;
        UInt constructorNumBranches;
#else
        UInt constructorNodeCount = 1;
        UInt constructorNumConcatenations = 1;
        UInt constructorBranchLimit = 1;
        UInt nodeIndex = 0;
        UInt concatenationIndex = 0;
        UInt branchIndex = 0;
        float constructorReservedEnergy = 0;
        UInt constructorCurrentOffspring = 0;
        UInt constructorGeneIndex = 0;
        UInt geneIndex = 0;
        UInt constructorAutoTriggerInterval = 0;
        float constructorAngle = 0;
        UInt constructorProvideEnergy = 0;
        UInt constructorSeparation = 0;
        UInt constructorReady = 0;
        UInt constructorEnergyNeeded = 0;
        UInt constructorOffspringIndex = INVALID_INDEX;
        UInt constructorNumBranches = 0;
#endif
    };

    struct CreatureStateData
    {
        UInt64 id;
        UInt headUpdateId;
#ifdef __METAL_VERSION__
        metal::atomic_uint hostConfirmed;
#else
        UInt hostConfirmed = 1;
#endif
        float frontAngle;
#ifdef __METAL_VERSION__
        metal::atomic_uint active;
#else
        UInt active = 0;
#endif
#ifdef __METAL_VERSION__
        UInt lineageId;
        UInt numCells;
        UInt64 ancestorId;
#else
        UInt lineageId = 0;
        UInt numCells = 0;
        UInt64 ancestorId = BIOLOGY_NO_CONSTRUCTED_CELL;
#endif
#ifdef __METAL_VERSION__
        UInt64 genomeId;
        UInt generation;
        UInt mutationState;
        float accumulatedMutations;
        float accumulatedMutationsInLineage;
        UInt nextConstructionId;
        UInt resistanceToInjection;
        UInt geneStart;
        UInt geneCount;
        UInt64 constructorInflowCellId;
        metal::atomic_uint constructorInflowLock;
        UInt constructorPadding;
#else
        UInt64 genomeId = 0;
        UInt generation = 0;
        UInt mutationState = BIOLOGY_MUTATED;
        float accumulatedMutations = 0;
        float accumulatedMutationsInLineage = 0;
        UInt nextConstructionId = 0;
        UInt resistanceToInjection = 0;
        UInt geneStart = 0;
        UInt geneCount = 0;
        UInt64 constructorInflowCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
        UInt constructorInflowLock = 0;
        UInt constructorPadding = 0;
#endif
    };

    struct FutureCellState
    {
        UInt state;
        UInt headUpdateId;
        float frontAngle;
        UInt padding;
    };

    struct ConstructorGeneData
    {
        UInt nodeStart;
        UInt nodeCount;
        UInt transitiveCells;
        UInt padding;
    };

    struct ConstructorNodeData
    {
        UInt available;
        UInt geneIndex;
        UInt numBranches;
        UInt numConcatenations;
        UInt provideEnergy;
        UInt separation;
    };

    struct Particle
    {
        Float2 position;
        Float2 velocity;
        float stiffness;
        UInt flags;
        UInt connectionStart;
        UInt connectionCount;
    };

    struct Connection
    {
        UInt particleIndex;
        float distance;
        float angleFromPrevious;
    };

    struct EnergyParticle
    {
        Float2 position;
        Float2 velocity;
        float energy;
        UInt color;
    };

    struct EnergyMetadata
    {
        UInt64 id;
        UInt lastAbsorbedObject;
        UInt alive;
    };

    struct ObjectEnergy
    {
        float energy;
        UInt flags;
#ifdef __METAL_VERSION__
        float usableEnergy;
        UInt age;
        UInt64 id;
#else
        float usableEnergy = 0;
        UInt age = 0;
        UInt64 id = 0;
#endif
    };

    struct IndexRange
    {
        UInt start;
        UInt count;
    };

    struct IncomingConnection
    {
        UInt current;
        UInt next;
    };

    struct AngularForces
    {
        Float2 current;
        Float2 previous;
    };

    struct FrictionPair
    {
        UInt first;
        UInt second;
    };

    struct FusionCandidate
    {
        UInt first;
        UInt second;
    };

    struct GridEntry
    {
        UInt particleIndex;
        UInt next;
    };

    struct ParticleProperties
    {
        UInt type;
        UInt creatureIdLow;
        UInt creatureIdHigh;
        UInt constructionId;
#ifdef __METAL_VERSION__
        UInt color;
#else
        UInt color = 0;
#endif
    };

    struct SphResult
    {
        Float2 force;
        Float2 positionDelta;
        float density;
        UInt closestStaticParticle;
    };

    struct Parameters
    {
        Float2 worldSize;
        Float2 externalAcceleration;
        float timestepSize;
        float neighborRadius;
        UInt particleCount;
        UInt gridWidth;
        UInt gridHeight;
        UInt gridCellCount;
        UInt angularForces;
        UInt connectionCount;
        float smoothingLength;
        float pressureStrength;
        float viscosityStrength;
        float minObjectDistance;
        float maxAcceleration;
        float maxVelocity;
        float friction;
        float innerFriction;
        UInt frictionPairStart;
        UInt frictionPairCount;
        float maxBindingDistance[COLOR_COUNT];
        UInt layerCount;
        float forceFieldTimestep;
        UInt fluidForces;
        UInt bondBreaking;
        float maxForce[COLOR_COUNT];
        float forceDecayProbability;
        UInt padding;
        float fusionVelocity;
        UInt fusionCandidateCapacity;
        float rigidity;
        UInt rigidityPadding;
        float radiationAbsorption[COLOR_COUNT];
    };

    struct ColorTransition
    {
#ifdef __METAL_VERSION__
        int duration;
        UInt targetColor;
#else
        int duration = 0x7fffffff;
        UInt targetColor = 0;
#endif
    };

    struct Layer
    {
        Float2 position;
        Float2 velocity;
        Float2 coreRect;
        float coreRadius;
        float fadeoutRadius;
        float opacity;
        UInt shape;
        UInt forceField;
        UInt flags;
        float forceStrength;
        float forceAngle;
        float noiseSpatialSize;
        float noiseTemporalSize;
        float friction;
        UInt clockwise;
        float maxForce[COLOR_COUNT];
        float fusionVelocity;
        float rigidity;
        float radiationAbsorption[COLOR_COUNT];
        float radiationStrength[COLOR_COUNT];
        ColorTransition colorTransitions[COLOR_COUNT];
        float minCellEnergy[COLOR_COUNT];
        float attackerEnergyCost[COLOR_COUNT];
        float foodChain[COLOR_COUNT * COLOR_COUNT];
        float attackerSizeProtection;
        UInt attackerPadding;
        float cellDeathProbability[COLOR_COUNT];
    };

    struct AttackerParameters
    {
        Parameters physics;
        float radius[COLOR_COUNT];
        float energyCost[COLOR_COUNT];
        float foodChain[COLOR_COUNT * COLOR_COUNT];
        float minEnergy[COLOR_COUNT];
        float lineageProtection[COLOR_COUNT];
        float defenderStrength[COLOR_COUNT];
        float sizeProtection;
        float strength;
        float radiationVelocityMultiplier;
        float radiationVelocityPerturbation;
        UInt sourceCount;
        UInt backflowEnabled;
    };

    struct AttackerResult
    {
        float transferredEnergy;
        float radiatedEnergy;
        UInt attempted;
        UInt padding;
    };

    struct AgingParameters
    {
        Parameters physics;
        ColorTransition colorTransitions[COLOR_COUNT];
        UInt colorTransitionsEnabled;
        UInt cellStatesEnabled;
    };

    struct BiologyParameters
    {
        Parameters physics;
        UInt64 timestep;
        UInt creatureCount;
        UInt padding;
    };

    struct ConstructorParameters
    {
        BiologyParameters biology;
        float normalEnergy[COLOR_COUNT];
        float inflowRates[COLOR_COUNT];
        float inflowThresholds[COLOR_COUNT];
        UInt onlyFirstOffspring[COLOR_COUNT];
        UInt preview;
        UInt constructionEnabled;
    };

    enum : UInt
    {
        CONSTRUCTOR_SUCCESS_CHANNEL = 4u,
        CONSTRUCTOR_READY_COUNT = COLOR_COUNT,
        CONSTRUCTOR_READY_MEMORY_COUNT = COLOR_COUNT + 1u,
        CONSTRUCTOR_UNSUPPORTED_COUNT = COLOR_COUNT + 2u,
        CONSTRUCTOR_REQUEST_COUNT = COLOR_COUNT + 3u,
        BIRTH_RADIATION = 1u,
        BIRTH_SENSORS = 2u,
        BIRTH_ATTACKERS = 4u,
        BIRTH_INJECTORS = 8u,
        BIRTH_MUSCLES = 16u,
        BIRTH_REMOVAL = 32u,
        BIRTH_VOIDS = 64u,
        BIRTH_RECONNECTORS = 128u
    };

    struct ConstructorBirthParameters
    {
        ConstructorParameters functions;
        UInt64 firstId;
        UInt64 randomSeed;
        float connectingDistance[COLOR_COUNT];
        UInt objectCapacity;
        UInt entryStart;
        UInt entryCapacity;
        UInt sensorCount;
        UInt featureFlags;
        UInt creatureCapacity;
    };

    struct EnergyFlowParameters
    {
        Parameters physics;
        UInt64 timestep;
        float minCellEnergy[COLOR_COUNT];
        float normalCellEnergy[COLOR_COUNT];
        float maxRawEnergyConductivity[COLOR_COUNT];
    };

    struct EnergyFlowProposal
    {
        UInt target;
        float usable;
        float raw;
        float minimum;
    };

    struct CellFunctionParameters
    {
        Parameters physics;
        float normalCellEnergy[COLOR_COUNT];
        float maxRawEnergyConversion[COLOR_COUNT];
        UInt communicationRange;
        UInt padding;
    };

    struct DetonatorParameters
    {
        Parameters physics;
        float radius[COLOR_COUNT];
        float chainProbability[COLOR_COUNT];
    };

    struct DetonatorAction
    {
        UInt action;
        UInt seed;
    };

    struct ReconnectorParameters
    {
        Parameters physics;
        float radius[COLOR_COUNT];
        float blockerRadius[COLOR_COUNT];
        UInt creatureCount;
        UInt padding;
    };

    struct EnergyParameters
    {
        Parameters physics;
        UInt count;
        UInt capacity;
    };

    struct EnergySplitParameters
    {
        EnergyParameters energy;
        UInt64 nextId;
        UInt64 randomSeed;
        float probability;
        float velocityPerturbation;
        float thresholds[COLOR_COUNT];
    };

    struct RadiationParameters
    {
        Parameters physics;
        UInt64 nextId;
        UInt64 randomSeed;
        float probability;
        float velocityMultiplier;
        float velocityPerturbation;
        UInt objectCount;
        float type1Strength[COLOR_COUNT];
        UInt type1MinimumAge[COLOR_COUNT];
        float type2Strength[COLOR_COUNT];
        float type2Threshold[COLOR_COUNT];
        UInt sourceCount;
        UInt backflowEnabled;
    };

    struct MuscleParameters
    {
        RadiationParameters radiation;
        float movementAcceleration[COLOR_COUNT];
        float crawlingAcceleration[COLOR_COUNT];
        float bendingAcceleration[COLOR_COUNT];
        float energyCost[COLOR_COUNT];
    };

    struct MuscleResult
    {
        float activity;
        float radiatedEnergy;
        float executedActivation;
        UInt processed;
    };

    struct ObjectCompactionParameters
    {
        UInt count;
        UInt originalCount;
        UInt strideWords;
        UInt sourceStart;
    };

    enum : UInt
    {
        GENERAL_CELL_DECAY = 1u,
        PREVIEW_CELL_DECAY = 2u
    };

    struct CellDecayParameters
    {
        RadiationParameters radiation;
        float minEnergy[COLOR_COUNT];
        float deathProbability[COLOR_COUNT];
        Int maxCellAge[COLOR_COUNT];
        Int maxFreeCellAge[COLOR_COUNT];
        UInt flags;
        UInt padding[3];
    };

    struct BudgetParameters
    {
        float backflowFactor[COLOR_COUNT];
        float backflowLimit;
        UInt objectCount;
    };

    struct BudgetState
    {
        UInt64 energy;
        UInt64 initialEnergy;
    };

    struct RadiationSource
    {
        Float2 position;
        Float2 velocity;
        Float2 rect;
        float radius;
        float relativeStrength;
        float angle;
        UInt shape;
        UInt angleEnabled;
        UInt padding;
    };

    struct SourceParameters
    {
        Parameters physics;
        UInt count;
        UInt padding;
    };

    struct InflowParameters
    {
        Parameters physics;
        UInt64 nextId;
        UInt64 randomSeed;
        float rates[COLOR_COUNT];
        UInt sourceCount;
        UInt taskCount;
    };

    struct InflowTask
    {
        UInt source;
        UInt color;
        UInt count;
        UInt offset;
        float energy;
        UInt padding;
    };

    struct TransformationParameters
    {
        EnergyParameters energy;
        UInt64 nextId;
        UInt64 randomSeed;
        float thresholds[COLOR_COUNT];
        UInt allocationFlags;
        UInt padding;
    };

    struct RigidCluster
    {
        Float2 center;
        Float2 velocity;
        float angularMass;
        float angularMomentum;
        UInt count;
        UInt boundaries;
    };

    struct ScanParameters
    {
        UInt count;
        UInt blockWidth;
    };

    struct SensorDensitySlot
    {
#ifdef __METAL_VERSION__
        metal::atomic_uint energyBits;
        metal::atomic_uint freeCellCounts[COLOR_COUNT];
        metal::atomic_uint totalFreeCells;
#else
        UInt energyBits;
        UInt freeCellCounts[COLOR_COUNT];
        UInt totalFreeCells;
#endif
    };

    struct SensorGridParameters
    {
        Parameters physics;
        UInt energyCount;
        UInt padding;
    };

    enum : UInt
    {
        SENSOR_ENERGY = 0u,
        SENSOR_SOLID = 1u,
        SENSOR_FREE_CELL = 2u,
        SENSOR_CREATURE = 3u,
        SENSOR_AUTO_TRIGGER = 1u,
        SENSOR_TAG_FOR_ATTACKERS = 2u,
        SENSOR_RAY_COUNT = 64u,
        SENSOR_TAG_LIMIT = 4u
    };

    struct SensorCellData
    {
        UInt mode;
        UInt flags;
        UInt minRange;
        UInt maxRange;
        Float2 lastMatchPosition;
        UInt lastMatchCreatureIdPart;
        UInt lastMatchAvailable;
        UInt restrictToColors;
        UInt restrictToLineage;
        float minDensity;
        UInt minNumCells;
        UInt maxNumCells;
        UInt padding;
#ifndef __METAL_VERSION__
        SensorCellData()
            : mode(SENSOR_CREATURE), flags(SENSOR_AUTO_TRIGGER | SENSOR_TAG_FOR_ATTACKERS), minRange(0), maxRange(255), lastMatchPosition{}
            , lastMatchCreatureIdPart(0), lastMatchAvailable(0), restrictToColors(1023), restrictToLineage(0), minDensity(0.05f)
            , minNumCells(0), maxNumCells(0), padding(0)
        {
        }
#endif
    };

    enum : UInt
    {
        GENOME_FIRST_NODE = 1u,
        GENOME_LAST_NODE = 2u,
        GENOME_RESTART_NODE = 4u,
        GENOME_HOMOGENEOUS_TYPE = 8u,
        GENOME_SHAPE_COUNT = 8u,
        GENOME_MAX_MUTATED_NODES = 2000u,
        GENOME_MAX_ADDED_GENES = 1000u,
        GENOME_MAX_MUTATED_CONCATENATIONS = 100u,
        GENOME_MAX_SEPARATION_TARGETS = 2u
    };

    struct GenomeGeneData
    {
        float stiffness;
        float connectionDistance;
        UInt shape;
        UInt homogeneous;
        UInt genomeStart;
        UInt genomeSize;
        UInt geneIndex;
        UInt ancestorGeneIndex;
        UInt newGeneOrdinal;
    };

    struct MutationRatesData
    {
        float neurons[2][4];
        float connections[2][2];
        float cellTypeProperties[2][3];
        float geometry[2][3];
        float cellTypeMode;
        float cellType;
        float customization;
        float voidCell;
        float structural[12];
        float constructors[2][4];
    };

    struct GenomeStateData
    {
        UInt64 id;
        UInt64 ancestorId;
        UInt geneStart;
        UInt geneCount;
        UInt nodeStart;
        UInt nodeCount;
        UInt entryStart;
        UInt entryCount;
        UInt applyMetaMutations;
        UInt resistanceToInjection;
        float frontAngle;
        UInt activeMutations;
        MutationRatesData rates;
    };

    enum : UInt
    {
        META_NEURONS = 0,
        META_CONNECTIONS,
        META_CELL_PROPERTIES,
        META_GEOMETRY,
        META_CELL_MODE,
        META_CELL_TYPE,
        META_CUSTOMIZATION,
        META_VOID,
        META_STRUCTURAL,
        META_CONSTRUCTORS = META_STRUCTURAL + 12,
        META_MUTATION_COUNT
    };

    struct GenomeMutationJob
    {
        UInt particleIndex;
        UInt genomeIndex;
        MutationRatesData rates;
        UInt64 randomState;
        UInt64 randomIncrement;
    };

    struct GenomeMetaMutationParameters
    {
        UInt count;
        float sigmas[META_MUTATION_COUNT];
    };

    struct GenomeAllocationParameters
    {
        UInt particleCount;
        UInt creatureCount;
        UInt genomeCount;
        UInt genomeCapacity;
        UInt geneCount;
        UInt geneCapacity;
        UInt nodeCount;
        UInt nodeCapacity;
        UInt entryCount;
        UInt entryCapacity;
        UInt64 firstId;
        float newLineageThreshold;
        UInt firstLineageId;
        UInt customizationTransitions[COLOR_COUNT];
        UInt sectionNodeCapacity;
    };

    struct GenomeNodeTemplate
    {
        NeuralNetworkData network;
        SignalCellData signal;
        SensorCellData sensor;
        MuscleCellData muscle;
        CellStateData cell;
        float referenceAngle;
        UInt color;
        UInt flags;
        UInt geneIndex;
        UInt nodeIndex;
        UInt shapeConnections;
        float shapeAngle;
        Int requiredNodeIds[3];
        float requiredAngles1[3];
        float requiredAngles2[3];
    };

    struct SensorDetectionData
    {
        UInt targetCreatureIndex;
        UInt detectorCreatureIdPart;
        UInt restrictToColors;
        UInt padding;
    };

    struct InjectorParameters
    {
        AttackerParameters functions;
        UInt64 nextId;
        UInt64 randomSeed;
        UInt creatureCount;
        UInt creatureCapacity;
    };

    struct InjectorResult
    {
        UInt target;
        UInt sourceCreature;
        UInt cloneIndex;
        UInt particleOffset;
        float radiatedEnergy;
        UInt succeeded;
        UInt padding[2];
    };

    struct SensorDetectionParameters
    {
        UInt tagCount;
        UInt creatureCount;
    };

    struct SensorParameters
    {
        SensorGridParameters grid;
        float radius[COLOR_COUNT];
        UInt sensorCount;
        UInt padding;
    };

#ifndef __METAL_VERSION__
    static_assert(std::is_standard_layout_v<Particle> && std::is_trivially_copyable_v<Particle>);
    static_assert(sizeof(Float2) == 8 && alignof(Float2) == 8);
    static_assert(sizeof(EnergyParticle) == 24 && alignof(EnergyParticle) == 8);
    static_assert(sizeof(EnergyMetadata) == 16 && alignof(EnergyMetadata) == 8);
    static_assert(sizeof(EnergyParameters) == 256 && offsetof(EnergyParameters, count) == 248);
    static_assert(sizeof(EnergySplitParameters) == 320 && offsetof(EnergySplitParameters, thresholds) == 280);
    static_assert(sizeof(ObjectEnergy) == 24 && alignof(ObjectEnergy) == 8);
    static_assert(sizeof(RadiationParameters) == 448 && offsetof(RadiationParameters, type1Strength) == 280);
    static_assert(sizeof(MuscleParameters) == 608 && offsetof(MuscleParameters, energyCost) == 568 && sizeof(MuscleResult) == 16);
    static_assert(sizeof(ObjectCompactionParameters) == 16);
    static_assert(sizeof(CellDecayParameters) == 624 && offsetof(CellDecayParameters, flags) == 608);
    static_assert(sizeof(BudgetParameters) == 48 && offsetof(BudgetParameters, objectCount) == 44);
    static_assert(sizeof(BudgetState) == 16 && alignof(BudgetState) == 8);
    static_assert(sizeof(RadiationSource) == 48 && alignof(RadiationSource) == 8);
    static_assert(sizeof(SourceParameters) == 256 && offsetof(SourceParameters, count) == 248);
    static_assert(sizeof(InflowParameters) == 312 && offsetof(InflowParameters, rates) == 264);
    static_assert(sizeof(InflowTask) == 24 && offsetof(InflowTask, energy) == 16);
    static_assert(sizeof(TransformationParameters) == 320 && offsetof(TransformationParameters, allocationFlags) == 312);
    static_assert(sizeof(Particle) == 32 && alignof(Particle) == 8);
    static_assert(offsetof(Particle, stiffness) == 16 && offsetof(Particle, connectionCount) == 28);
    static_assert(sizeof(Connection) == 12 && sizeof(GridEntry) == 8);
    static_assert(sizeof(IndexRange) == 8 && sizeof(IncomingConnection) == 8 && sizeof(AngularForces) == 16);
    static_assert(sizeof(ParticleProperties) == 20 && sizeof(SphResult) == 24);
    static_assert(sizeof(FrictionPair) == 8);
    static_assert(sizeof(ScanParameters) == 8);
    static_assert(sizeof(SensorDensitySlot) == 48 && alignof(SensorDensitySlot) == 4);
    static_assert(sizeof(SensorGridParameters) == 256 && offsetof(SensorGridParameters, energyCount) == 248);
    static_assert(sizeof(SensorCellData) == 56 && offsetof(SensorCellData, lastMatchPosition) == 16 && alignof(SensorCellData) == 8);
    static_assert(sizeof(SensorDetectionData) == 16 && sizeof(SensorParameters) == 304);
    static_assert(sizeof(SensorDetectionParameters) == 8);
    static_assert(sizeof(Parameters) == 248 && alignof(Parameters) == 8);
    static_assert(sizeof(ColorTransition) == 8 && alignof(ColorTransition) == 4);
    static_assert(sizeof(CellStateData) == 112 && alignof(CellStateData) == 8 && offsetof(CellStateData, lastConstructedCellId) == 32);
    static_assert(sizeof(CreatureStateData) == 96 && alignof(CreatureStateData) == 8 && offsetof(CreatureStateData, hostConfirmed) == 12);
    static_assert(sizeof(FutureCellState) == 16 && sizeof(BiologyParameters) == 264);
    static_assert(sizeof(ConstructorParameters) == 432 && sizeof(ConstructorGeneData) == 16 && sizeof(ConstructorNodeData) == 24);
    static_assert(sizeof(ConstructorBirthParameters) == 512 && offsetof(ConstructorBirthParameters, firstId) == 432);
    static_assert(sizeof(GenomeGeneData) == 36 && sizeof(GenomeNodeTemplate) == 712 && alignof(GenomeNodeTemplate) == 8);
    static_assert(sizeof(MutationRatesData) == 192 && sizeof(GenomeStateData) == 248 && sizeof(GenomeAllocationParameters) == 104);
    static_assert(sizeof(GenomeMutationJob) == 216 && sizeof(GenomeMetaMutationParameters) == 88);
    static_assert(offsetof(GenomeNodeTemplate, sensor) == 440 && offsetof(GenomeNodeTemplate, cell) == 536
        && offsetof(GenomeNodeTemplate, referenceAngle) == 648);
    static_assert(offsetof(CellStateData, constructorAutoTriggerInterval) == 80 && offsetof(CreatureStateData, constructorInflowCellId) == 80);
    static_assert(sizeof(Layer) == 808 && alignof(Layer) == 8 && offsetof(Layer, forceStrength) == 48);
    static_assert(sizeof(AttackerParameters) == 872 && sizeof(AttackerResult) == 16);
    static_assert(sizeof(InjectorParameters) == 896 && sizeof(InjectorResult) == 32);
    static_assert(sizeof(EnergyFlowParameters) == 376 && alignof(EnergyFlowParameters) == 8);
    static_assert(sizeof(NeuralNetworkData) == 312 && alignof(NeuralNetworkData) == 4);
    static_assert(sizeof(NeuralActivityData) == 48 && sizeof(NeuralStateData) == 72 && offsetof(NeuralStateData, eventPosition) == 48);
    static_assert(sizeof(CellFunctionParameters) == 336 && alignof(CellFunctionParameters) == 8);
    static_assert(sizeof(SignalCellData) == 124 && sizeof(SignalEntryData) == 32);
    static_assert(sizeof(ReconnectorParameters) == 336 && offsetof(SignalCellData, reconnectorColors) == 112);
    static_assert(sizeof(DetonatorParameters) == 328 && sizeof(DetonatorAction) == 8);
    static_assert(offsetof(SignalCellData, detonatorState) == 104 && offsetof(SignalCellData, detonatorCountdown) == 108);
    static_assert(sizeof(MuscleCellData) == 40 && alignof(MuscleCellData) == 8 && offsetof(MuscleCellData, lastMovement) == 32);
    static_assert(std::is_standard_layout_v<MuscleCellData> && std::is_trivially_copyable_v<MuscleCellData>);
    static_assert(offsetof(CellStateData, constructorGeneIndex) == 72 && offsetof(CreatureStateData, genomeId) == 40);
    static_assert(offsetof(SignalCellData, injectorGeneIndex) == 100);
    static_assert(std::is_trivially_copyable_v<CellStateData> && std::is_trivially_copyable_v<CreatureStateData>);
    static_assert(std::is_trivially_copyable_v<SignalCellData> && std::is_trivially_copyable_v<SignalEntryData>);
    static_assert(std::is_trivially_copyable_v<NeuralNetworkData> && std::is_trivially_copyable_v<NeuralStateData>);
    static_assert(sizeof(AgingParameters) == 336 && offsetof(AgingParameters, colorTransitionsEnabled) == 328);
    static_assert(sizeof(RigidCluster) == 32 && alignof(RigidCluster) == 8);
    static_assert(sizeof(FusionCandidate) == 8);
    static_assert(offsetof(Parameters, particleCount) == 24 && offsetof(Parameters, gridCellCount) == 36);
#endif
}
