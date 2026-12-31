#pragma once

#include <algorithm>
#include <chrono>
#include <optional>
#include <string>
#include <unordered_set>
#include <variant>

#include <Base/Macros.h>
#include <Base/MathTypes.h>

#include "NeuralNetWeight.h"

#include "Definitions.h"
#include "GenomeDesc.h"
#include "SimulationParameters.h"
#include "StatisticsHistory.h"

struct ConnectionDesc
{
    auto operator<=>(ConnectionDesc const&) const = default;

    MEMBER(ConnectionDesc, uint64_t, objectId, 0);
    MEMBER(ConnectionDesc, float, distance, 0.0f);
    MEMBER(ConnectionDesc, float, angleFromPrevious, 0.0f);
};

struct NeuralNetDesc
{
    NeuralNetDesc();
    auto operator<=>(NeuralNetDesc const&) const = default;

    MEMBER(NeuralNetDesc, std::vector<NeuralNetWeight>, weights, {});
    MEMBER(NeuralNetDesc, std::vector<float>, biases, {});
    MEMBER(NeuralNetDesc, std::vector<ActivationFunction>, activationFunctions, {});
    MEMBER(NeuralNetDesc, std::vector<float>, connectionWeights, {});

    NeuralNetDesc& weight(int row, int col, NeuralNetWeight value);
    NeuralNetDesc& bias(int row, float value);
    NeuralNetDesc& connectionWeight(int connectionIndex, float value);
};

struct BaseDesc
{
    auto operator<=>(BaseDesc const&) const = default;
};

struct DepotDesc
{
    auto operator<=>(DepotDesc const&) const = default;

    MEMBER(DepotDesc, float, storageLimit, Const::DepotStorageLimit_Default);
    MEMBER(DepotDesc, float, storedUsableEnergy, Const::DepotStoredUsableEnergy_Default);
};

struct ConstructorDesc
{
    auto operator<=>(ConstructorDesc const&) const = default;

    // Properties
    MEMBER(
        ConstructorDesc,
        std::optional<int>,
        autoTriggerInterval,
        Const::ConstructorAutoTriggerInterval_Default);  // std::nullopt = manual triggering, value must be >= 3
    MEMBER(ConstructorDesc, float, constructionAngle, 0.0f);
    MEMBER(ConstructorDesc, ProvideEnergy, provideEnergy, ProvideEnergy_CellOnly);
    MEMBER(ConstructorDesc, float, reservedEnergy, 0.0f);
    MEMBER(ConstructorDesc, bool, separation, false);
    MEMBER(ConstructorDesc, int, numBranches, 1);        // For separation = false
    MEMBER(ConstructorDesc, int, numConcatenations, 1);  // std::numeric_limits<int>::max() for infinite concatenations
    MEMBER(ConstructorDesc, std::optional<uint64_t>, spawningPointId, std::nullopt);

    // Genome data
    MEMBER(ConstructorDesc, int, geneIndex, 0);

    // Process data
    MEMBER(ConstructorDesc, std::optional<uint64_t>, lastConstructedCellId, std::nullopt);
    MEMBER(ConstructorDesc, int, currentOffspring, 0);

    static auto constexpr NumConcatenations_Infinite = std::numeric_limits<int>::max();
};

struct DetectEnergyDesc
{
    auto operator<=>(DetectEnergyDesc const&) const = default;

    MEMBER(DetectEnergyDesc, float, minDensity, Const::DetectEnergyMinDensity_Default);
};

struct DetectSolidDesc
{
    auto operator<=>(DetectSolidDesc const&) const = default;
};

struct DetectFreeCellDesc
{
    auto operator<=>(DetectFreeCellDesc const&) const = default;

    MEMBER(DetectFreeCellDesc, float, minDensity, Const::DetectFreeCellMinDensity_Default);
    MEMBER(DetectFreeCellDesc, int, restrictToColors, Const::RestrictToColors_Default);
};

struct DetectCreatureDesc
{
    auto operator<=>(DetectCreatureDesc const&) const = default;

    MEMBER(DetectCreatureDesc, std::optional<int>, minNumCells, std::nullopt);
    MEMBER(DetectCreatureDesc, std::optional<int>, maxNumCells, std::nullopt);
    MEMBER(DetectCreatureDesc, int, restrictToColors, Const::RestrictToColors_Default);
    MEMBER(DetectCreatureDesc, LineageRestriction, restrictToLineage, LineageRestriction_No);
};

using SensorModeDesc = std::variant<DetectEnergyDesc, DetectSolidDesc, DetectFreeCellDesc, DetectCreatureDesc>;

struct SensorLastMatchDesc
{
    auto operator<=>(SensorLastMatchDesc const&) const = default;

    MEMBER(SensorLastMatchDesc, uint16_t, creatureIdPart, 0);
    MEMBER(SensorLastMatchDesc, RealVector2D, pos, RealVector2D());
};

struct SensorDesc
{
    auto operator<=>(SensorDesc const&) const = default;

    MEMBER(SensorDesc, bool, autoTrigger, Const::SensorAutoTrigger_Default);
    MEMBER(SensorDesc, bool, tagForAttackers, Const::SensorTagForAttackers_Default);
    MEMBER(SensorDesc, SensorModeDesc, mode, DetectCreatureDesc());
    MEMBER(SensorDesc, int, minRange, Const::SensorMinRange_Default);
    MEMBER(SensorDesc, int, maxRange, Const::SensorMaxRange_Default);

    // Process data
    MEMBER(SensorDesc, std::optional<SensorLastMatchDesc>, lastMatch, std::nullopt);

    SensorMode getMode() const;
};

struct SquareSignalDesc
{
    auto operator<=>(SquareSignalDesc const&) const = default;
    MEMBER(SquareSignalDesc, int, period, Const::GeneratorPeriod_Default);
};

struct SawtoothSignalDesc
{
    auto operator<=>(SawtoothSignalDesc const&) const = default;
    MEMBER(SawtoothSignalDesc, int, period, Const::GeneratorPeriod_Default);
};

using GeneratorModeDesc = std::variant<SquareSignalDesc, SawtoothSignalDesc>;

struct GeneratorDesc
{
    auto operator<=>(GeneratorDesc const&) const = default;

    // Fixed data
    MEMBER(GeneratorDesc, bool, additive, Const::GeneratorAdditive_Default);
    MEMBER(GeneratorDesc, float, minValue, Const::GeneratorMinValue_Default);
    MEMBER(GeneratorDesc, float, maxValue, Const::GeneratorMaxValue_Default);
    MEMBER(GeneratorDesc, int, timeOffset, Const::GeneratorTimeOffset_Default);
    MEMBER(GeneratorDesc, GeneratorModeDesc, mode, SquareSignalDesc());

    // Process data
    MEMBER(GeneratorDesc, int, numPulses, 0);

    GeneratorMode getMode() const;
};

struct AttackFreeCellDesc
{
    auto operator<=>(AttackFreeCellDesc const&) const = default;

    MEMBER(AttackFreeCellDesc, int, restrictToColors, Const::RestrictToColors_Default);
};

struct AttackCreatureDesc
{
    auto operator<=>(AttackCreatureDesc const&) const = default;
};

using AttackerModeDesc = std::variant<AttackFreeCellDesc, AttackCreatureDesc>;

struct AttackerDesc
{
    auto operator<=>(AttackerDesc const&) const = default;

    MEMBER(AttackerDesc, AttackerModeDesc, mode, AttackCreatureDesc());

    AttackerMode getMode() const;
};

struct InjectorDesc
{
    InjectorDesc();
    auto operator<=>(InjectorDesc const&) const = default;

    MEMBER(InjectorDesc, int, geneIndex, Const::InjectorGeneIndex_Default);
};

struct AutoBendingDesc
{
    auto operator<=>(AutoBendingDesc const&) const = default;

    // Fixed data
    MEMBER(AutoBendingDesc, float, maxAngleDeviation, Const::MuscleMaxAngleDeviation_Default);        // Between 0 and 1
    MEMBER(AutoBendingDesc, float, forwardBackwardRatio, Const::MuscleForwardBackwardRatio_Default);  // Between 0 and 1

    // Process data
    MEMBER(AutoBendingDesc, std::optional<float>, initialAngle, std::nullopt);
    MEMBER(AutoBendingDesc, bool, forward, true);  // Current direction
};

struct ManualBendingDesc
{
    auto operator<=>(ManualBendingDesc const&) const = default;

    // Fixed data
    MEMBER(ManualBendingDesc, float, maxAngleDeviation, Const::MuscleMaxAngleDeviation_Default);        // Between 0 and 1
    MEMBER(ManualBendingDesc, float, forwardBackwardRatio, Const::MuscleForwardBackwardRatio_Default);  // Between 0 and 1

    // Process data
    MEMBER(ManualBendingDesc, std::optional<float>, initialAngle, std::nullopt);
    MEMBER(ManualBendingDesc, float, lastAngleDelta, 0.0f);
};

struct AngleBendingDesc
{
    auto operator<=>(AngleBendingDesc const&) const = default;

    // Fixed data
    MEMBER(AngleBendingDesc, float, maxAngleDeviation, Const::MuscleMaxAngleDeviation_Default);                // Between 0 and 1
    MEMBER(AngleBendingDesc, float, attractionRepulsionRatio, Const::MuscleAttractionRepulsionRatio_Default);  // Between 0 and 1

    // Process data
    MEMBER(AngleBendingDesc, std::optional<float>, initialAngle, std::nullopt);
};

struct AutoCrawlingDesc
{
    auto operator<=>(AutoCrawlingDesc const&) const = default;

    // Fixed data
    MEMBER(AutoCrawlingDesc, float, maxDistanceDeviation, Const::MuscleMaxDistanceDeviation_Default);  // Between 0 and 1
    MEMBER(AutoCrawlingDesc, float, forwardBackwardRatio, Const::MuscleForwardBackwardRatio_Default);  // Between 0 and 1

    // Process data
    MEMBER(AutoCrawlingDesc, std::optional<float>, initialDistance, std::nullopt);
    MEMBER(AutoCrawlingDesc, float, lastActualDistance, 0.0f);
    MEMBER(AutoCrawlingDesc, bool, forward, true);  // Current direction
};

struct ManualCrawlingDesc
{
    auto operator<=>(ManualCrawlingDesc const&) const = default;

    // Fixed data
    MEMBER(ManualCrawlingDesc, float, maxDistanceDeviation, Const::MuscleMaxDistanceDeviation_Default);  // Between 0 and 1
    MEMBER(ManualCrawlingDesc, float, forwardBackwardRatio, Const::MuscleForwardBackwardRatio_Default);  // Between 0 and 1

    // Process data
    MEMBER(ManualCrawlingDesc, std::optional<float>, initialDistance, std::nullopt);
    MEMBER(ManualCrawlingDesc, float, lastActualDistance, 0.0f);
    MEMBER(ManualCrawlingDesc, float, lastDistanceDelta, 0.0f);
};

struct DirectMovementDesc
{
    auto operator<=>(DirectMovementDesc const&) const = default;
};

using MuscleModeDesc = std::variant<AutoBendingDesc, ManualBendingDesc, AngleBendingDesc, AutoCrawlingDesc, ManualCrawlingDesc, DirectMovementDesc>;

struct MuscleDesc
{
    auto operator<=>(MuscleDesc const&) const = default;

    MEMBER(MuscleDesc, MuscleModeDesc, mode, AutoBendingDesc());

    // Additional rendering data
    MEMBER(MuscleDesc, float, lastMovementX, 0.0f);
    MEMBER(MuscleDesc, float, lastMovementY, 0.0f);

    MuscleMode getMode() const;
};

struct DefenderDesc
{
    auto operator<=>(DefenderDesc const&) const = default;

    MEMBER(DefenderDesc, DefenderMode, mode, DefenderMode_DefendAgainstAttacker);
};

struct ReconnectSolidDesc
{
    auto operator<=>(ReconnectSolidDesc const&) const = default;
};

struct ReconnectFreeCellDesc
{
    auto operator<=>(ReconnectFreeCellDesc const&) const = default;

    MEMBER(ReconnectFreeCellDesc, int, restrictToColors, Const::RestrictToColors_Default);
};

struct ReconnectCreatureDesc
{
    auto operator<=>(ReconnectCreatureDesc const&) const = default;

    MEMBER(ReconnectCreatureDesc, std::optional<int>, minNumCells, std::nullopt);
    MEMBER(ReconnectCreatureDesc, std::optional<int>, maxNumCells, std::nullopt);
    MEMBER(ReconnectCreatureDesc, int, restrictToColors, Const::RestrictToColors_Default);
    MEMBER(ReconnectCreatureDesc, LineageRestriction, restrictToLineage, LineageRestriction_No);
};

using ReconnectorModeDesc = std::variant<ReconnectSolidDesc, ReconnectFreeCellDesc, ReconnectCreatureDesc>;

struct ReconnectorDesc
{
    auto operator<=>(ReconnectorDesc const&) const = default;

    MEMBER(ReconnectorDesc, ReconnectorModeDesc, mode, ReconnectCreatureDesc());

    ReconnectorMode getMode() const;
};

struct DetonatorDesc
{
    auto operator<=>(DetonatorDesc const&) const = default;

    MEMBER(DetonatorDesc, DetonatorState, state, DetonatorState_Ready);
    MEMBER(DetonatorDesc, int, countdown, 60);
};

struct DigestorDesc
{
    auto operator<=>(DigestorDesc const&) const = default;

    MEMBER(DigestorDesc, float, rawEnergyConductivity, Const::DigestorRawEnergyConductivity_Default);  // Between 0 and 1
    MEMBER(DigestorDesc, float, byproductEnergy, 0.0f);
    MEMBER(DigestorDesc, int, byproductColor, 0);

    float getRawEnergyConversionRate() const { return 1 - _rawEnergyConductivity; }
    DigestorDesc& setRawEnergyConversionRate(float value)
    {
        _rawEnergyConductivity = 1 - value;
        return *this;
    }
};

struct SignalEntryDesc
{
    SignalEntryDesc();
    auto operator<=>(SignalEntryDesc const&) const = default;

    MEMBER(SignalEntryDesc, std::vector<float>, channels, {});
};

struct SignalDelayDesc
{
    auto operator<=>(SignalDelayDesc const&) const = default;

    MEMBER(SignalDelayDesc, int, delay, Const::SignalDelay_Default);
    MEMBER(SignalDelayDesc, int, numSignalEntriesInitialized, 0);
    MEMBER(SignalDelayDesc, int, ringBufferIndex, 0);
};

struct SignalRecorderDesc
{
    auto operator<=>(SignalRecorderDesc const&) const = default;

    MEMBER(SignalRecorderDesc, bool, readOnly, true);
    MEMBER(SignalRecorderDesc, SignalRecorderState, state, SignalRecorderState_Idle);
    MEMBER(SignalRecorderDesc, int, numWrittenSignalEntries, 0);
    MEMBER(SignalRecorderDesc, int, numReadSignalEntries, 0);
};

struct SignalStorageDesc
{
    auto operator<=>(SignalStorageDesc const&) const = default;

    MEMBER(SignalStorageDesc, bool, readOnly, true);
};

struct SignalIntegratorDesc
{
    auto operator<=>(SignalIntegratorDesc const&) const = default;

    MEMBER(SignalIntegratorDesc, float, newSignalWeight, Const::SignalIntegratorNewSignalWeight_Default);  // Between 0 and 1
};

using MemoryModeDesc = std::variant<SignalDelayDesc, SignalRecorderDesc, SignalStorageDesc, SignalIntegratorDesc>;

struct MemoryDesc
{
    auto operator<=>(MemoryDesc const&) const = default;

    MEMBER(MemoryDesc, MemoryModeDesc, mode, SignalDelayDesc());
    MEMBER(MemoryDesc, std::vector<SignalEntryDesc>, signalEntries, {});
    MEMBER(MemoryDesc, uint16_t, channelBitMask, 0b1111111111111111);

    MemoryMode getMode() const;
};

struct SenderDesc
{
    auto operator<=>(SenderDesc const&) const = default;

    MEMBER(SenderDesc, int, range, Const::CommunicatorRange_Default);
    MEMBER(SenderDesc, bool, oneway, Const::CommunicatorOneway_Default);
};

struct ReceiverDesc
{
    auto operator<=>(ReceiverDesc const&) const = default;

    MEMBER(ReceiverDesc, int, restrictToColors, Const::RestrictToColors_Default);
    MEMBER(ReceiverDesc, LineageRestriction, restrictToLineage, LineageRestriction_No);
};

using CommunicatorModeDesc = std::variant<SenderDesc, ReceiverDesc>;

struct CommunicatorDesc
{
    auto operator<=>(CommunicatorDesc const&) const = default;

    MEMBER(CommunicatorDesc, CommunicatorModeDesc, mode, SenderDesc());

    CommunicatorMode getMode() const;
};

struct VoidDesc
{
    auto operator<=>(VoidDesc const&) const = default;
};

using CellTypeDesc = std::variant<
    BaseDesc,
    DepotDesc,
    SensorDesc,
    GeneratorDesc,
    AttackerDesc,
    InjectorDesc,
    MuscleDesc,
    DefenderDesc,
    ReconnectorDesc,
    DetonatorDesc,
    DigestorDesc,
    MemoryDesc,
    CommunicatorDesc,
    VoidDesc>;

struct NeuralActivityDesc
{
    NeuralActivityDesc();
    auto operator<=>(NeuralActivityDesc const&) const = default;

    NeuralActivityDesc& signals(std::vector<float> const& value);
    std::vector<float> _signals;

    NeuralActivityDesc& memory(std::vector<float> const& value);
    std::vector<float> _memory;
};

struct ElasticSolidDesc
{
    auto operator<=>(ElasticSolidDesc const&) const = default;

    MEMBER(ElasticSolidDesc, float, energy, 100.0f);
};

struct RigidSolidDesc
{
    auto operator<=>(RigidSolidDesc const&) const = default;

    MEMBER(RigidSolidDesc, float, energy, 100.0f);
};

struct FluidDesc
{
    auto operator<=>(FluidDesc const&) const = default;

    MEMBER(FluidDesc, float, energy, 100.0f);
    MEMBER(FluidDesc, float, glow, 0);
};

struct FreeCellDesc
{
    auto operator<=>(FreeCellDesc const&) const = default;

    MEMBER(FreeCellDesc, float, energy, 100.0f);
    MEMBER(FreeCellDesc, int, age, 0);
};

struct CellDesc
{
    auto operator<=>(CellDesc const&) const = default;

    MEMBER(CellDesc, float, usableEnergy, 100.0f);
    MEMBER(CellDesc, std::vector<float>, rawEnergies, std::vector<float>(MAX_COLORS, 0.0f));
    CellDesc& rawEnergy(float value, int color = 0);
    float getRawEnergy() const;
    MEMBER(
        CellDesc,
        std::optional<float>,
        frontAngle,
        std::nullopt);  // Angle between [cell, cell->connection[0]] and front direction in reference configuration
    MEMBER(CellDesc, int, age, 0);
    MEMBER(CellDesc, CellState, cellState, CellState_Ready);

    // Creature/genome data
    MEMBER(CellDesc, uint64_t, creatureId, 0);
    MEMBER(CellDesc, int, nodeIndex, 0);
    MEMBER(CellDesc, int, geneIndex, 0);
    MEMBER(CellDesc, int, constructionId, 0);
    MEMBER(CellDesc, int, concatenationIndex, 0);
    MEMBER(CellDesc, int, branchIndex, 0);

    // Neural network data
    MEMBER(CellDesc, NeuralNetDesc, neuralNetwork, NeuralNetDesc());
    MEMBER(CellDesc, NeuralActivityDesc, neuralActivity, NeuralActivityDesc());
    CellDesc& neuralActivity(std::vector<float> const& value);

    // Cell type-specific data
    MEMBER(CellDesc, CellTypeDesc, cellType, BaseDesc());
    MEMBER(CellDesc, std::optional<ConstructorDesc>, constructor, std::nullopt);
    MEMBER(CellDesc, int, activationTime, 0);
    MEMBER(CellDesc, int, lastUpdate, 0);

    // Process data
    MEMBER(CellDesc, int, headUpdateId, 0);
    MEMBER(CellDesc, bool, headCell, false);

    // Events
    MEMBER(CellDesc, CellEvent, event, CellEvent_No);
    MEMBER(CellDesc, int, eventCounter, 0);
    MEMBER(CellDesc, RealVector2D, eventPos, RealVector2D());
    MEMBER(CellDesc, uint8_t, highlightIntensity, 0);

    CellType getCellType() const;
};

using ObjectTypeDesc = std::variant<ElasticSolidDesc, FluidDesc, FreeCellDesc, CellDesc, RigidSolidDesc>;

struct ObjectDesc
{
    ObjectDesc(bool createIds = true);
    auto operator<=>(ObjectDesc const&) const = default;

    uint64_t _id = 0;
    ObjectDesc id(uint64_t id);
    MEMBER(ObjectDesc, std::vector<ConnectionDesc>, connections, {});
    MEMBER(ObjectDesc, RealVector2D, pos, RealVector2D());
    MEMBER(ObjectDesc, RealVector2D, vel, RealVector2D());
    MEMBER(ObjectDesc, float, stiffness, 1.0f);
    MEMBER(ObjectDesc, int, color, 0);
    MEMBER(ObjectDesc, bool, isStatic, false);
    MEMBER(ObjectDesc, bool, sticky, false);
    MEMBER(ObjectDesc, ObjectTypeDesc, type, CellDesc());

    ObjectType getObjectType() const;

    ElasticSolidDesc& getElasticSolidRef();
    ElasticSolidDesc const& getElasticSolidRef() const;
    FluidDesc& getFluidRef();
    FluidDesc const& getFluidRef() const;
    FreeCellDesc& getFreeCellRef();
    FreeCellDesc const& getFreeCellRef() const;
    CellDesc& getCellRef();
    CellDesc const& getCellRef() const;
    RigidSolidDesc& getRigidSolidRef();
    RigidSolidDesc const& getRigidSolidRef() const;

    bool isConnectedTo(uint64_t id) const;
    float getAngleSpan(uint64_t connectedObjectId1, uint64_t connectedObjectId2) const;
};

struct EnergyDesc
{
    EnergyDesc();
    auto operator<=>(EnergyDesc const&) const = default;

    uint64_t _id = 0;
    EnergyDesc id(uint64_t id);
    MEMBER(EnergyDesc, RealVector2D, pos, RealVector2D());
    MEMBER(EnergyDesc, RealVector2D, vel, RealVector2D());
    MEMBER(EnergyDesc, float, energy, 0.0f);
    MEMBER(EnergyDesc, int, color, 0);
};

struct CreatureDesc
{
    CreatureDesc();
    auto operator<=>(CreatureDesc const&) const = default;

    uint64_t _id = 0;
    CreatureDesc id(uint64_t id);
    MEMBER(CreatureDesc, std::optional<uint64_t>, ancestorId, std::nullopt);
    MEMBER(CreatureDesc, int, generation, 0);
    MEMBER(CreatureDesc, int, numCells, 0);
    MEMBER(CreatureDesc, uint64_t, genomeId, 0);
    MEMBER(CreatureDesc, MutationState, mutationState, MutationState_Mutated);
    MEMBER(CreatureDesc, int, lineageId, 0);
    MEMBER(CreatureDesc, float, accumulatedMutations, 0.0f);
    MEMBER(CreatureDesc, float, accumulatedMutationsInLineage, 0.0f);

    // Process data
    MEMBER(CreatureDesc, int, headUpdateId, 0);
    MEMBER(CreatureDesc, uint32_t, nextConstructionId, 0);
};

struct SpawningPointGenomeDesc
{
    auto operator<=>(SpawningPointGenomeDesc const&) const = default;

    MEMBER(SpawningPointGenomeDesc, GenomeDesc, genome, GenomeDesc());
    MEMBER(SpawningPointGenomeDesc, int, lineageId, 0);
    MEMBER(SpawningPointGenomeDesc, int, generation, 0);
};

struct SpawningPointDesc
{
    SpawningPointDesc();
    auto operator<=>(SpawningPointDesc const&) const = default;

    uint64_t _id = 0;
    SpawningPointDesc id(uint64_t id);
    MEMBER(SpawningPointDesc, RealVector2D, pos, RealVector2D());
    MEMBER(SpawningPointDesc, RealVector2D, vel, RealVector2D());
    MEMBER(SpawningPointDesc, int, color, 0);
    MEMBER(SpawningPointDesc, SpawningPointMode, mode, SpawningPointMode_Fixed);
    MEMBER(SpawningPointDesc, bool, separation, true);
    MEMBER(SpawningPointDesc, int, interval, Const::SpawningPointInterval_Default);  // For separation = true
    MEMBER(SpawningPointDesc, int, numConcatenations, 1);                            // std::numeric_limits<int>::max() for infinite concatenations
    MEMBER(SpawningPointDesc, int, autoTriggerInterval, Const::SpawningPointAutoTriggerInterval_Default);
    MEMBER(SpawningPointDesc, int, restrictToColors, Const::RestrictToColors_Default);
    MEMBER(SpawningPointDesc, int, maxNumGenomes, Const::SpawningPointMaxNumGenomes_Default);
    MEMBER(SpawningPointDesc, std::vector<SpawningPointGenomeDesc>, genomes, {});
    MEMBER(SpawningPointDesc, float, radius, Const::SpawningPointRadius_Default);

    // Process data
    MEMBER(SpawningPointDesc, int, timestepsSinceSpawn, 0);
};

struct _ContentDescCache
{
    std::unordered_map<uint64_t, int> objectIdToIndex;
    std::unordered_map<uint64_t, uint64_t> creatureIdToIndex;
    std::unordered_map<uint64_t, uint64_t> genomeIdToIndex;
};
using ContentDescCache = std::shared_ptr<_ContentDescCache>;

struct ContentDesc
{
    auto operator<=>(ContentDesc const&) const = default;

    MEMBER(ContentDesc, std::vector<ObjectDesc>, objects, {});
    MEMBER(ContentDesc, std::vector<EnergyDesc>, energies, {});
    MEMBER(ContentDesc, std::vector<CreatureDesc>, creatures, {});
    MEMBER(ContentDesc, std::vector<GenomeDesc>, genomes, {});
    MEMBER(ContentDesc, std::vector<SpawningPointDesc>, spawningPoints, {});

    void clear();
    bool isEmpty() const;

    ContentDesc& add(ContentDesc&& other, bool assignNewIds = true);

    bool hasUniqueIds() const;
    void assignNewEntityIds();  // Preserves order of cell ids

    ContentDesc& addCreature(std::vector<ObjectDesc> const& objects, CreatureDesc const& creature = CreatureDesc(), GenomeDesc const& genome = GenomeDesc());
    ContentDesc& addObjects(std::vector<ObjectDesc> const& objects);

    size_t getNumObjects() const;
    size_t getNumObjectsWithoutCreature() const;
    std::vector<ObjectDesc> getObjectsForCreature(uint64_t creatureId) const;

    ContentDescCache createCache() const;
    ContentDesc& addConnection(uint64_t const& objectId1, uint64_t const& objectId2, ContentDescCache const& cache = nullptr);
    ContentDesc& addConnection(uint64_t const& objectId1, uint64_t const& objectId2, RealVector2D const& refPosCell2, ContentDescCache const& cache = nullptr);

    ObjectDesc const& getObjectRef(uint64_t const& objectId, ContentDescCache const& cache = nullptr) const;
    ObjectDesc& getObjectRef(uint64_t const& objectId, ContentDescCache const& cache = nullptr);

    ObjectDesc& getOtherObjectRef(uint64_t id);
    ObjectDesc& getOtherObjectRef(std::set<uint64_t> const& ids);
    std::vector<ObjectDesc> getOtherObjects(std::set<uint64_t> const& ids) const;

    CreatureDesc const& getCreatureRef(uint64_t id, ContentDescCache const& cache = nullptr) const;
    CreatureDesc& getCreatureRef(uint64_t id, ContentDescCache const& cache = nullptr);
    CreatureDesc& getOtherCreatureRef(uint64_t id);

    GenomeDesc const& getGenomeRef(uint64_t const& genomeId, ContentDescCache const& cache = nullptr) const;

    bool hasConnection(uint64_t id, uint64_t otherId) const;
    bool hasConnection(ObjectDesc const& object1, ObjectDesc const& object2) const;
    ConnectionDesc& getConnectionRef(uint64_t id, uint64_t otherId);
    ConnectionDesc const& getConnection(ObjectDesc const& object1, ObjectDesc const& object2) const;

private:
    uint64_t getObjectIndex(uint64_t const& objectId, ContentDescCache const& cache) const;
};

struct ExtendedObjectDesc
{
    ObjectDesc object;
    std::optional<CreatureDesc> creature;
    std::optional<GenomeDesc> genome;
};
using EntityDesc = std::variant<ExtendedObjectDesc, EnergyDesc, SpawningPointDesc>;

struct SimulationDesc
{
    MEMBER(SimulationDesc, uint64_t, timestep, 0);
    MEMBER(SimulationDesc, std::chrono::milliseconds, realTime, std::chrono::milliseconds(0));
    MEMBER(SimulationDesc, float, zoom, 4.0f);
    MEMBER(SimulationDesc, RealVector2D, center, RealVector2D(500.0f, 500.0f));
    MEMBER(SimulationDesc, IntVector2D, worldSize, IntVector2D(1000, 1000));
    MEMBER(SimulationDesc, SimulationParameters, simulationParameters, SimulationParameters());
    MEMBER(SimulationDesc, ContentDesc, mainData, ContentDesc());
    MEMBER(SimulationDesc, StatisticsHistoryData, statistics, StatisticsHistoryData());
};
