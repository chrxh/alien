#pragma once

#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <span>

#include "MetalSceneView.h"
#include "MetalRandom.h"
#include "MetalStatisticsData.h"
#include "MetalTypes.h"

namespace AlienMetal
{
    struct StatisticsReadback
    {
        std::array<UInt, 4> typeCounts{};
        std::array<UInt, STATISTICS_ENERGY_WORDS> energy{};
        std::vector<StatisticsCreatureData> creatures;
        std::vector<UInt> creatureGenomeIndices;
        std::vector<UInt> genomeColors;
        bool requiresCpuEnergy = false;
        bool hasZeroCellId = false;
    };

    struct LayerSettings
    {
        Float2 position;
        Float2 velocity;
        Float2 coreRect{100, 100};
        float coreRadius = 100;
        float fadeoutRadius = 100;
        float opacity = 1;
        UInt shape = CIRCULAR_LAYER;
        UInt forceField = NO_FORCE_FIELD;
        bool forceFieldEnabled = false;
        bool frictionEnabled = false;
        bool maxForceEnabled = false;
        float forceStrength = 0;
        float forceAngle = 0;
        float noiseSpatialSize = 100;
        float noiseTemporalSize = 10000;
        float friction = 0;
        bool clockwise = true;
        std::array<float, COLOR_COUNT> maxForce{0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
        bool fusionVelocityEnabled = false;
        float fusionVelocity = 0.1f;
        bool rigidityEnabled = false;
        float rigidity = 0;
        bool radiationAbsorptionEnabled = false;
        std::array<float, COLOR_COUNT> radiationAbsorption{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        bool radiationEnabled = false;
        std::array<float, COLOR_COUNT> radiationStrength{};
        bool disableRadiationSources = false;
        bool colorTransitionsEnabled = false;
        std::array<ColorTransition, COLOR_COUNT> colorTransitions{};
        bool minCellEnergyEnabled = false;
        bool cellDeathProbabilityEnabled = false;
        std::array<float, COLOR_COUNT> cellDeathProbability{};
        std::array<float, COLOR_COUNT> minCellEnergy{50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
        bool attackerEnergyCostEnabled = false;
        std::array<float, COLOR_COUNT> attackerEnergyCost{};
        bool foodChainEnabled = false;
        std::array<std::array<float, COLOR_COUNT>, COLOR_COUNT> foodChain{};
        bool attackerSizeProtectionEnabled = false;
        float attackerSizeProtection = 0;
    };

    struct SourceSettings
    {
        Float2 position;
        Float2 velocity;
        Float2 rect{30, 60};
        float radius = 1;
        float relativeStrength = 0;
        float angle = 0;
        UInt shape = CIRCULAR_SOURCE;
        bool angleEnabled = false;
    };

    struct PhysicsSettings
    {
        UInt worldWidth = 128;
        UInt worldHeight = 128;
        float timestepSize = 0.1f;
        float neighborRadius = 1.0f;
        Float2 externalAcceleration;
        bool enableAngularForces = true;
        std::uint64_t initialTimestep = 0;
        bool enableFluidForces = false;
        float smoothingLength = 0.8f;
        float pressureStrength = 0.1f;
        float viscosityStrength = 0.1f;
        float minObjectDistance = 0.3f;
        float maxAcceleration = 0.4f;
        float maxVelocity = 2.0f;
        float friction = 0.0f;
        float innerFriction = 0.0f;
        bool enableBondBreaking = false;
        std::array<float, COLOR_COUNT> maxBindingDistance{3.6f, 3.6f, 3.6f, 3.6f, 3.6f, 3.6f, 3.6f, 3.6f, 3.6f, 3.6f};
        std::vector<LayerSettings> layers;
        bool enableForceDecay = false;
        float forceDecayProbability = 0.2f;
        std::array<float, COLOR_COUNT> maxForce{0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
        std::uint64_t randomSeed = 42;
        bool enableFusion = false;
        float fusionVelocity = 0.1f;
        float rigidity = 0;
        bool enableEnergyMerging = false;
        bool enableEnergyAbsorption = false;
        std::array<float, COLOR_COUNT> radiationAbsorption{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        bool enableEnergySplitting = false;
        float energySplitProbability = 0.01f;
        float radiationVelocityPerturbation = 0.5f;
        std::array<float, COLOR_COUNT> particleSplitEnergy{50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
        bool enableRadiation = false;
        bool enableCellAging = false;
        bool enableCellStates = false;
        bool enableCellEnergyFlow = false;
        bool enableDigestorConversion = false;
        bool enableNeuralSignals = false;
        bool enableCellEvents = false;
        bool enableSignalCellFunctions = false;
        bool enableDepots = false;
        bool enableCommunication = false;
        bool enableSensors = false;
        bool enableAttackers = false;
        bool enableInjectors = false;
        bool enableMuscles = false;
        bool enableVoids = false;
        bool enableDetonators = false;
        bool enableReconnectors = false;
        bool enableConstructorPreparation = false;
        bool enableSameCreatureConstruction = false;
        bool enableOffspringConstruction = false;
        bool enableGenomeMutation = false;
        bool collectStatistics = false;
        std::array<float, META_MUTATION_COUNT> genomeMetaMutationSigmas{};
        float newLineageThreshold = 0.25f;
        std::array<UInt, COLOR_COUNT> customizationTransitions{1022, 1021, 1019, 1015, 1007, 991, 959, 895, 767, 511};
        std::array<float, COLOR_COUNT> constructorConnectingDistance{3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f};
        bool previewConstructorPreparation = false;
        bool previewSimulation = false;
        bool detailedPreviewSimulation = false;
        std::array<float, COLOR_COUNT> constructorInflowRates{};
        std::array<float, COLOR_COUNT> constructorInflowThresholds{};
        std::array<UInt, COLOR_COUNT> constructorInflowOnlyFirstOffspring{};
        std::array<float, COLOR_COUNT> reconnectorRadius{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        std::array<float, COLOR_COUNT> detonatorRadius{10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
        std::array<float, COLOR_COUNT> detonatorChainProbability{0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
        bool enableInstantCellRemoval = false;
        bool enableCellDecay = false;
        bool previewCellDecay = false;
        std::array<float, COLOR_COUNT> cellDeathProbability{};
        std::array<Int, COLOR_COUNT> maxCellAge{};
        std::array<Int, COLOR_COUNT> maxFreeCellAge{};
        std::array<float, COLOR_COUNT> muscleEnergyCost{};
        std::array<float, COLOR_COUNT> muscleMovementAcceleration{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        std::array<float, COLOR_COUNT> muscleCrawlingAcceleration{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        std::array<float, COLOR_COUNT> muscleBendingAcceleration{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        std::array<float, COLOR_COUNT> injectorRadius{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        std::array<float, COLOR_COUNT> injectorEnergyCost{};
        std::array<float, COLOR_COUNT> defenderInjectorStrength{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        std::array<float, COLOR_COUNT> attackerRadius{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        std::array<float, COLOR_COUNT> attackerEnergyCost{};
        std::array<std::array<float, COLOR_COUNT>, COLOR_COUNT> attackerFoodChain = []
        {
            std::array<std::array<float, COLOR_COUNT>, COLOR_COUNT> result;
            for (auto& row : result)
            {
                row.fill(1);
            }
            return result;
        }();
        std::array<float, COLOR_COUNT> attackerLineageProtection{};
        std::array<float, COLOR_COUNT> defenderStrength{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        float attackerStrength = 0.05f;
        float attackerSizeProtection = 0;
        std::array<float, COLOR_COUNT> sensorRadius{255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
        bool forceCellFunctionExecution = false;
        UInt genomeGrowthReserveBytes = 32u * 1024 * 1024;
        std::array<float, COLOR_COUNT> maxRawEnergyConversion{0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        std::array<float, COLOR_COUNT> minCellEnergy{50, 50, 50, 50, 50, 50, 50, 50, 50, 50};
        std::array<float, COLOR_COUNT> maxRawEnergyConductivity{3, 3, 3, 3, 3, 3, 3, 3, 3, 3};
        float radiationProbability = 0.03f;
        float radiationVelocityMultiplier = 1;
        std::array<float, COLOR_COUNT> radiationType1Strength{};
        std::array<UInt, COLOR_COUNT> radiationType1MinimumAge{};
        std::array<float, COLOR_COUNT> radiationType2Strength{};
        std::array<float, COLOR_COUNT> radiationType2Threshold{500, 500, 500, 500, 500, 500, 500, 500, 500, 500};
        std::vector<SourceSettings> sources;
        float externalEnergy = 0;
        std::array<float, COLOR_COUNT> externalEnergyBackflowFactor{};
        float externalEnergyBackflowLimit = std::numeric_limits<float>::max();
        std::array<float, COLOR_COUNT> externalEnergyInflowForSources{};
        bool enableEnergyTransformation = false;
        std::array<float, COLOR_COUNT> normalCellEnergy{100, 100, 100, 100, 100, 100, 100, 100, 100, 100};
        bool enableColorTransitions = false;
        std::array<ColorTransition, COLOR_COUNT> colorTransitions{};
    };

    struct GridAnalysis
    {
        UInt entryCount = 0;
        std::vector<UInt> neighborCounts;
    };

    struct LineageEventTotals
    {
        UInt lineageId = 0;
        std::uint64_t numCreatedCreatures = 0;
        double totalMutations = 0;
        double totalAttackedEnergy = 0;
        double totalMuscleActivity = 0;
    };

    struct ConnectionAnalysis
    {
        std::vector<IndexRange> incomingRanges;
        std::vector<IncomingConnection> incoming;
    };

    struct SensorDetectionAnalysis
    {
        std::vector<IndexRange> ranges;
        std::vector<UInt> indices;
    };

    struct GraphUpdateStats
    {
        UInt addedConnections = 0;
        UInt removedConnections = 0;
        UInt fusionCandidates = 0;
        UInt frictionDispatches = 0;
        bool candidateOverflow = false;
    };

    struct RigidityAnalysis
    {
        std::uint64_t timestep = 0;
        std::vector<UInt> labels;
        std::vector<RigidCluster> clusters;
        std::vector<UInt> activeClusters;
    };

    struct SceneBuffers;
    struct SelectionEditData;
    struct SelectionPosition;
    struct SelectionTransform;
    struct DragForce;
    struct TopologyEdit;

    class MetalPhysics
    {
    public:
        explicit MetalPhysics(PhysicsSettings const& settings);
        ~MetalPhysics();

        MetalPhysics(MetalPhysics const&) = delete;
        MetalPhysics& operator=(MetalPhysics const&) = delete;

        std::string getDeviceName() const;
        static std::string getDefaultDeviceName();
        std::uint64_t getTimestep() const;
        void setTimestep(std::uint64_t value);
        void updateSettings(PhysicsSettings const& settings);
        std::vector<LineageEventTotals> getLineageEventTotals() const;
        void setParticles(
            std::span<Particle const> particles,
            std::span<Connection const> connections = {},
            std::span<ParticleProperties const> properties = {},
            std::span<ObjectEnergy const> objectEnergies = {},
            std::span<CellStateData const> cellStates = {},
            std::span<CreatureStateData const> creatureStates = {},
            std::span<NeuralNetworkData const> neuralNetworks = {},
            std::span<NeuralStateData const> neuralStates = {},
            std::span<SignalCellData const> signalCells = {},
            std::span<SignalEntryData const> signalEntries = {},
            std::span<SensorCellData const> sensorCells = {},
            std::span<UInt const> geneNodeCounts = {},
            std::span<MuscleCellData const> muscleCells = {},
            std::span<ConstructorGeneData const> constructorGenes = {},
            std::span<ConstructorNodeData const> constructorNodes = {},
            std::span<GenomeGeneData const> genomeGenes = {},
            std::span<GenomeNodeTemplate const> genomeNodes = {},
            std::span<SignalEntryData const> genomeEntries = {},
            std::span<GenomeStateData const> genomeStates = {},
            std::span<std::uint64_t const> objectIds = {});
        void setScene(SceneBuffers buffers);
        void appendScene(SceneBuffers buffers);
        struct ImportSizes
        {
            UInt objects = 0, energies = 0, sensors = 0, attackers = 0, injectors = 0, muscles = 0;
            UInt networks = 0, sensorStates = 0, entries = 0;
        };
        void reserveSceneImport(ImportSizes sizes);
        void appendImportedScene(SceneBuffers buffers, std::span<UInt const> creatureIndices);
        void setImportedConnections(UInt first, std::span<UInt const> counts, std::span<Connection const> connections);
        void finishSceneImport();
        void patchObject(std::uint64_t id, SceneBuffers buffers, bool updateCreature = false);
        void injectGenome(SceneBuffers buffers, std::span<UInt const> creatures);
        void step(UInt numSteps = 1);
        void editSelectedEntities(std::span<UInt const> objects, std::span<UInt const> energies, SelectionEditData edit);
        void removeEntities(std::span<UInt const> objects, std::span<UInt const> energies);
        void transformEntities(std::span<SelectionPosition const> objects, std::span<SelectionPosition const> energies, SelectionTransform transform);
        void applyForce(DragForce force);
        void changeEnergy(std::uint64_t id, EnergyParticle particle);
        void editTopology(std::span<UInt const> selection, TopologyEdit const& edit);
        void preserveEditRuntime(MetalPhysics const& previous);
        std::uint64_t getNextEntityId() const;
        void setEnergyParticles(std::span<EnergyParticle const> particles, std::span<std::uint64_t const> ids = {}, std::optional<std::uint64_t> nextId = {});
        std::vector<EnergyParticle> getEnergyParticles() const;
        std::vector<std::uint64_t> getEnergyIds() const;
        std::vector<UInt> getInspectionObjectIndices(std::span<std::uint64_t const> requestedIds) const;
        std::vector<ObjectEnergy> getObjectEnergies() const;
        float getExternalEnergy() const;
        std::vector<Particle> getParticles() const;
        // Consume immediately under the same synchronization as stepping. Non-const calls invalidate the view.
        SceneView getSceneView() const;
        StatisticsReadback getStatisticsReadback() const;
        std::vector<ParticleProperties> getParticleProperties() const;
        std::vector<std::uint64_t> getObjectIds() const;
        std::vector<CellStateData> getCellStates() const;
        std::vector<CreatureStateData> getCreatureStates() const;
        std::vector<NeuralStateData> getNeuralStates() const;
        std::vector<NeuralNetworkData> getNeuralNetworks() const;
        std::vector<SignalCellData> getSignalCells() const;
        std::vector<SignalEntryData> getSignalEntries() const;
        std::vector<SensorCellData> getSensorCells() const;
        RandomState getSensorRandomState(UInt objectIndex) const;
        std::vector<MuscleCellData> getMuscleCells() const;
        std::vector<GenomeGeneData> getGenomeGenes() const;
        std::vector<GenomeNodeTemplate> getGenomeNodes() const;
        std::vector<SignalEntryData> getGenomeEntries() const;
        std::vector<GenomeStateData> getGenomeStates() const;
        std::vector<MuscleResult> getMuscleResults() const;
        std::vector<SensorDetectionData> getSensorDetections() const;
        SensorDetectionAnalysis analyzeSensorDetections() const;
        std::vector<AttackerResult> getAttackerResults() const;
        std::vector<InjectorResult> getInjectorResults() const;
        std::vector<Float2> getLayerPositions() const;
        std::vector<Float2> getSourcePositions() const;
        std::vector<UInt> getActiveSourceFlags() const;
        std::vector<UInt> getForceDecayFlags() const;
        GraphUpdateStats getGraphUpdateStats() const;
        RigidityAnalysis getRigidityAnalysis() const;
        std::vector<Connection> getConnectionStorage() const;
        ConnectionAnalysis analyzeConnections() const;
        std::vector<Float2> getVerletAccelerations();
        std::vector<float> getDensities() const;
        std::vector<SphResult> analyzeSph();
        GridAnalysis analyzeGrid();

    private:
        void appendSceneImpl(SceneBuffers buffers, bool reuseMetadata, std::span<UInt const> creatureIndices);
        struct Impl;
        std::unique_ptr<Impl> _impl;
    };
}
