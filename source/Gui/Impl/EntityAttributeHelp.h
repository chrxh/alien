#pragma once

#include <string>

// Identifies an attribute of an object, a cell, a genome, a gene or a genome node that is shown in one of the editors or in the inspection window
enum class EntityAttribute
{
    // Object
    ObjectId,
    ObjectSpawningPointId,
    Position,
    Velocity,
    Stiffness,
    Color,
    Static,
    Sticky,
    ObjectType,
    ConnectedId,
    ConnectionDistance,
    ConnectionRefAngle,

    // Energy particle
    ParticleId,
    ParticleEnergy,

    // Solid, fluid and free cell
    ElasticSolidEnergy,
    RigidSolidEnergy,
    FluidEnergy,
    FluidGlow,
    FreeCellEnergy,
    FreeCellAge,

    // Cell
    CellUsableEnergy,
    CellRawEnergy,
    CellRawEnergyOfColor,
    CellFrontAngle,
    CellAge,
    CellState,
    CellNodeIndex,
    CellGeneIndex,
    CellConcatenationIndex,
    CellBranchIndex,
    CellConstructionId,
    CellActivationTime,
    CellHeadCell,
    CellType,
    CellHasConstructor,

    // Genome
    GenomeName,
    GenomeFrontAngle,
    GenomeResistanceToInjection,
    GenomeApplyMetaMutations,
    GenomeMutationRatesSummary,

    // Gene
    GeneName,
    GeneShape,
    GeneConnectionDistance,
    GeneStiffness,
    GeneHomogeneousCellType,

    // Mutation rates
    MutationConnectionProbability,
    MutationConnectionValueChangeSigma,
    MutationNeuronProbability,
    MutationNeuronWeightChangeSigma,
    MutationNeuronBiasChangeSigma,
    MutationNeuronActfnChangeProbability,
    MutationCellTypePropertiesProbability,
    MutationCellTypePropertiesValueChangeSigma,
    MutationCellTypePropertiesEnumChangeProbability,
    MutationGeometryProbability,
    MutationGeometryValueChangeSigma,
    MutationGeometryEnumChangeProbability,
    MutationCellTypeModeProbability,
    MutationCellTypeProbability,
    MutationCustomizationProbability,
    MutationCustomizationNodeProbability,
    MutationVoidProbability,
    MutationExtendGeneProbability,
    MutationAddNodeProbability,
    MutationTrimGeneProbability,
    MutationDeleteNodeProbability,
    MutationAddGeneProbability,
    MutationDuplicateGeneProbability,
    MutationDeleteGeneProbability,
    MutationSwapGeneProbability,
    MutationCopyNodeSectionProbability,
    MutationMoveNodeSectionProbability,
    MutationRollOutGeneProbability,
    MutationCompactGeneProbability,
    MutationConstructorProbability,
    MutationConstructorValueChangeSigma,
    MutationConstructorEnumChangeProbability,
    MutationConstructorToggleProbability,

    // Genome node
    NodeAngle,
    NodeRestartConstruction,
    NodeCustomization,
    NodeConstructionGene,

    // Constructor
    ConstructorAutoTriggerInterval,
    ConstructorConstructionAngle,
    ConstructorProvideEnergy,
    ConstructorReservedEnergy,
    ConstructorSeparation,
    ConstructorNumBranches,
    ConstructorNumConcatenations,
    ConstructorGeneIndex,

    // Depot
    DepotStorageLimit,
    DepotStoredEnergy,

    // Sensor
    SensorAutoTrigger,
    SensorTagForAttackers,
    SensorMode,
    SensorEnergyMinDensity,
    SensorFreeCellMinDensity,
    SensorMinRange,
    SensorMaxRange,
    SensorRestrictToColors,
    SensorRestrictToLineage,
    SensorMinNumCells,
    SensorMaxNumCells,

    // Generator
    GeneratorAdditive,
    GeneratorMinValue,
    GeneratorMaxValue,
    GeneratorTimeOffset,
    GeneratorMode,
    GeneratorPeriod,

    // Attacker
    AttackerMode,
    AttackerRestrictToColors,

    // Injector
    InjectorGeneIndex,

    // Muscle
    MuscleMode,
    MuscleMaxAngleDeviation,
    MuscleForwardBackwardRatio,
    MuscleAttractionRepulsionRatio,
    MuscleMaxDistanceDeviation,

    // Defender
    DefenderMode,

    // Reconnector
    ReconnectorMode,
    ReconnectorRestrictToColors,
    ReconnectorRestrictToLineage,
    ReconnectorMinNumCells,
    ReconnectorMaxNumCells,

    // Detonator
    DetonatorState,
    DetonatorCountdown,

    // Digestor
    DigestorEnergyConductivity,
    DigestorEnergyConversion,
    DigestorByproductEnergy,
    DigestorByproductColor,

    // Memory
    MemoryMode,
    MemoryDelay,
    MemoryReadOnly,
    MemoryNewSignalWeight,
    MemoryChannelMask,
    MemorySignalBuffer,

    // Communicator
    CommunicatorMode,
    CommunicatorRange,
    CommunicatorOneway,
    CommunicatorRestrictToColors,
    CommunicatorRestrictToLineage,

    // Neural activity
    NeuralSignal,
    NeuralMemory,
    NeuralConnectionWeights,

    // Creature
    CreatureId,
    CreatureGeneration,
    CreatureNumCells,
    CreatureLineageId,
    CreatureMutationsInLineage,
    CreatureMutationsTotal,
    CreatureGenomeName,
    CreatureResistanceToInjection,
    CreatureApplyMetaMutations,
    CreatureEditGenome,

    // Spawning point
    SpawningPointId,
    SpawningPointPosition,
    SpawningPointVelocity,
    SpawningPointMode,
    SpawningPointSeparation,
    SpawningPointInterval,
    SpawningPointNumConcatenations,
    SpawningPointAutoTriggerInterval,
    SpawningPointMaxNumGenomes,
    SpawningPointRestrictToColors,
    SpawningPointColor,
    SpawningPointRadius,
    SpawningPointGenomes,

    Count
};

class EntityAttributeHelp
{
public:
    static std::string get(EntityAttribute attribute);
};
