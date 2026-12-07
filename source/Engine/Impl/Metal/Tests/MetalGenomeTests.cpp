#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

using namespace AlienMetal;

namespace
{
    ContentDesc scene(std::vector<GeneDesc> const& genes)
    {
        return ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc())}, CreatureDesc(), GenomeDesc().genes(genes));
    }

    void upload(MetalPhysics& physics, SceneBuffers const& buffers)
    {
        physics.setParticles(
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralNetworks,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells,
            buffers.geneNodeCounts,
            buffers.muscleCells,
            buffers.constructorGenes,
            buffers.constructorNodes,
            buffers.genomeGenes,
            buffers.genomeNodes,
            buffers.genomeEntries,
            {},
            buffers.objectIds);
        physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    }
}

TEST(MetalGenomeTests, allCellTypesRetainConfigurationAndNewbornDefaults)
{
    std::vector<CellTypeGenomeDesc> types{
        BaseGenomeDesc(),
        DepotGenomeDesc().storageLimit(321),
        SensorGenomeDesc().autoTrigger(false).tagForAttackers(false).mode(DetectEnergyGenomeDesc().minDensity(0.23f)),
        GeneratorGenomeDesc().additive(false).minValue(-0.5f).maxValue(0.75f).timeOffset(7).mode(SquareSignalGenomeDesc().period(21)),
        AttackerGenomeDesc().mode(AttackFreeCellGenomeDesc().restrictToColors(512)),
        InjectorGenomeDesc().geneIndex(65537),
        MuscleGenomeDesc(),
        DefenderGenomeDesc().mode(DefenderMode_DefendAgainstInjector),
        ReconnectorGenomeDesc().mode(ReconnectCreatureGenomeDesc().minNumCells(70000).maxNumCells(90000).restrictToColors(5)),
        DetonatorGenomeDesc().countdown(13),
        DigestorGenomeDesc().rawEnergyConductivity(0.75f),
        MemoryGenomeDesc()
            .mode(SignalRecorderGenomeDesc().readOnly(false).numWrittenSignalEntries(1))
            .channelBitMask(0x1234)
            .signalEntries({SignalEntryGenomeDesc().channels({1, 2, 3, 4, 5, 6, 7, 8}), SignalEntryGenomeDesc()}),
        CommunicatorGenomeDesc().mode(SenderGenomeDesc().range(27).oneway(false)),
        VoidGenomeDesc()};
    std::vector<NodeDesc> nodes;
    for (auto const& type : types)
    {
        nodes.push_back(NodeDesc().cellType(type));
    }
    auto buffers = MetalSceneConverter::toBuffers(scene({GeneDesc().nodes(nodes)}));
    ASSERT_EQ(CellType_Count, buffers.genomeNodes.size());
    for (UInt i = 0; i < buffers.genomeNodes.size(); ++i)
    {
        auto const& node = buffers.genomeNodes.at(i);
        EXPECT_EQ(i, node.signal.type);
        EXPECT_EQ(BIOLOGY_UNDER_CONSTRUCTION, node.cell.state);
        EXPECT_EQ(BIOLOGY_UNSET_FRONT_ANGLE, node.cell.frontAngle);
        EXPECT_EQ(INVALID_INDEX, node.cell.creatureIndex);
        EXPECT_EQ(BIOLOGY_NO_CONSTRUCTED_CELL, node.cell.lastConstructedCellId);
        EXPECT_EQ(0, node.cell.activationTime);
        EXPECT_EQ(0, node.cell.lastUpdate);
        EXPECT_EQ(0, node.cell.flags);
        EXPECT_EQ(0, node.cell.constructorReady);
    }
    EXPECT_FLOAT_EQ(321, buffers.genomeNodes.at(CellType_Depot).signal.depotLimit);
    EXPECT_FLOAT_EQ(0, buffers.genomeNodes.at(CellType_Depot).signal.depotStored);
    EXPECT_FLOAT_EQ(0.23f, buffers.genomeNodes.at(CellType_Sensor).sensor.minDensity);
    EXPECT_EQ(0, buffers.genomeNodes.at(CellType_Sensor).sensor.flags);
    EXPECT_EQ(0, buffers.genomeNodes.at(CellType_Sensor).sensor.lastMatchAvailable);
    auto const& generator = buffers.genomeNodes.at(CellType_Generator).signal;
    EXPECT_EQ(21, generator.period);
    EXPECT_EQ(7, generator.timeOffset);
    EXPECT_EQ(0, generator.numPulses);
    EXPECT_FLOAT_EQ(-0.5f, generator.minimum);
    EXPECT_EQ(512, buffers.genomeNodes.at(CellType_Attacker).signal.attackColors);
    EXPECT_EQ(1, buffers.genomeNodes.at(CellType_Injector).signal.injectorGeneIndex);
    EXPECT_EQ(DEFEND_AGAINST_INJECTOR, buffers.genomeNodes.at(CellType_Defender).signal.mode);
    EXPECT_EQ(70000, buffers.genomeNodes.at(CellType_Reconnector).signal.reconnectorMinCells);
    EXPECT_EQ(90000, buffers.genomeNodes.at(CellType_Reconnector).signal.reconnectorMaxCells);
    EXPECT_EQ(DETONATOR_READY, buffers.genomeNodes.at(CellType_Detonator).signal.detonatorState);
    EXPECT_EQ(13, buffers.genomeNodes.at(CellType_Detonator).signal.detonatorCountdown);
    EXPECT_FLOAT_EQ(0.75f, buffers.genomeNodes.at(CellType_Digestor).cell.rawEnergyConductivity);
    auto const& memory = buffers.genomeNodes.at(CellType_Memory).signal;
    EXPECT_EQ(MEMORY_RECORDER, memory.mode);
    EXPECT_EQ(0x1234, memory.channelMask);
    EXPECT_EQ(0, memory.recorderState);
    EXPECT_EQ(1, memory.written);
    EXPECT_EQ(0, memory.read);
    EXPECT_EQ(2, memory.entryCount);
    EXPECT_FLOAT_EQ(8, buffers.genomeEntries.at(memory.entryStart).channels[7]);
    EXPECT_EQ(27, buffers.genomeNodes.at(CellType_Communicator).signal.senderRange);
}

TEST(MetalGenomeTests, sensorGenomePreservesWideCreatureSizesWhileRangeAndColorWordsWrap)
{
    auto sensor = SensorGenomeDesc().minRange(65537).maxRange(65538).mode(
        DetectCreatureGenomeDesc().minNumCells(70000).maxNumCells(-1).restrictToColors(65537).restrictToLineage(LineageRestriction_RelatedLineage));
    auto buffers = MetalSceneConverter::toBuffers(scene({GeneDesc().nodes({NodeDesc().cellType(sensor)})}));
    auto const& data = buffers.genomeNodes.at(0).sensor;
    EXPECT_EQ(70000, data.minNumCells);
    EXPECT_EQ(std::numeric_limits<UInt>::max(), data.maxNumCells);
    EXPECT_EQ(1, data.minRange);
    EXPECT_EQ(2, data.maxRange);
    EXPECT_EQ(1, data.restrictToColors);
    EXPECT_EQ(LineageRestriction_RelatedLineage, data.restrictToLineage);
}

TEST(MetalGenomeTests, allMuscleModesStartWithUnsetReferencesAndZeroMotion)
{
    std::vector<MuscleModeGenomeDesc> modes{
        AutoBendingGenomeDesc(),
        ManualBendingGenomeDesc(),
        AngleBendingGenomeDesc(),
        AutoCrawlingGenomeDesc(),
        ManualCrawlingGenomeDesc(),
        DirectMovementGenomeDesc()};
    std::vector<NodeDesc> nodes;
    for (auto const& mode : modes)
    {
        nodes.push_back(NodeDesc().cellType(MuscleGenomeDesc().mode(mode)));
    }
    auto buffers = MetalSceneConverter::toBuffers(scene({GeneDesc().nodes(nodes)}));
    for (UInt i = 0; i < modes.size(); ++i)
    {
        auto const& muscle = buffers.genomeNodes.at(i).muscle;
        EXPECT_EQ(i, muscle.mode);
        EXPECT_FLOAT_EQ(BIOLOGY_UNSET_FRONT_ANGLE, muscle.initialValue);
        EXPECT_FLOAT_EQ(0, muscle.lastActualDistance);
        EXPECT_FLOAT_EQ(0, muscle.lastDelta);
        EXPECT_FLOAT_EQ(0, muscle.lastMovement.x);
        EXPECT_FLOAT_EQ(0, muscle.lastMovement.y);
        EXPECT_EQ(1, muscle.forward);
    }
}

TEST(MetalGenomeTests, homogeneousGenesRetainPerNodeNeuralColorAndConstructorData)
{
    auto first = NodeDesc().color(2).cellType(DepotGenomeDesc().storageLimit(321));
    first._neuralNetwork.bias(0, 0.25f).weight(0, 0, NeuralNetWeight(0.5f));
    auto second = NodeDesc()
                      .color(7)
                      .cellType(VoidGenomeDesc())
                      .constructor(ConstructorGenomeDesc()
                                       .geneIndex(1)
                                       .autoTriggerInterval(17)
                                       .constructionAngle(-37)
                                       .provideEnergy(ProvideEnergyGenome_TransitiveCells)
                                       .numBranches(257)
                                       .numConcatenations(3));
    second._neuralNetwork.bias(0, -0.5f).weight(0, 0, NeuralNetWeight(-0.75f));
    auto buffers =
        MetalSceneConverter::toBuffers(scene({GeneDesc().homogeneousCellType(true).nodes({first, second}), GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
    auto const& node = buffers.genomeNodes.at(1);
    EXPECT_EQ(SIGNAL_VOID_CELL, node.signal.type);
    EXPECT_NE(0, node.flags & GENOME_HOMOGENEOUS_TYPE);
    EXPECT_EQ(SIGNAL_DEPOT_CELL, buffers.genomeNodes.at(0).signal.type);
    EXPECT_FLOAT_EQ(321, buffers.genomeNodes.at(0).signal.depotLimit);
    EXPECT_EQ(7, node.color);
    EXPECT_FLOAT_EQ(-0.5f, node.network.biases[0]);
    EXPECT_EQ(NeuralNetWeight(-0.75f).rawValue, node.network.weights[0]);
    EXPECT_EQ(1, node.cell.constructorGeneIndex);
    EXPECT_EQ(2, node.cell.constructorNodeCount);
    EXPECT_EQ(17, node.cell.constructorAutoTriggerInterval);
    EXPECT_FLOAT_EQ(-37, node.cell.constructorAngle);
    EXPECT_EQ(1, node.cell.constructorProvideEnergy);
    EXPECT_EQ(1, node.cell.constructorBranchLimit);
    EXPECT_EQ(3, node.cell.constructorNumConcatenations);
    EXPECT_EQ(BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE, node.cell.flags);
    EXPECT_EQ(0, buffers.genomeNodes.at(0).cell.flags);
    EXPECT_EQ(1, buffers.genomeGenes.at(0).homogeneous);
}

TEST(MetalGenomeTests, triangleShapeAndRestartReferencesRetainAbsoluteNodeIds)
{
    std::vector<NodeDesc> nodes(7);
    nodes.at(3).restartConstruction(true).referenceAngle(135);
    auto buffers = MetalSceneConverter::toBuffers(scene({GeneDesc().shape(ConstructorShape_Triangle).stiffness(0.5f).connectionDistance(1.25f).nodes(nodes)}));
    EXPECT_FLOAT_EQ(0.5f, buffers.genomeGenes.at(0).stiffness);
    EXPECT_FLOAT_EQ(1.25f, buffers.genomeGenes.at(0).connectionDistance);
    EXPECT_EQ(ConstructorShape_Triangle, buffers.genomeGenes.at(0).shape);
    EXPECT_EQ(GENOME_FIRST_NODE, buffers.genomeNodes.at(0).flags);
    EXPECT_EQ(GENOME_LAST_NODE, buffers.genomeNodes.at(2).flags);
    EXPECT_EQ(GENOME_FIRST_NODE | GENOME_RESTART_NODE, buffers.genomeNodes.at(3).flags);
    EXPECT_EQ(GENOME_LAST_NODE, buffers.genomeNodes.at(6).flags);
    EXPECT_FLOAT_EQ(135, buffers.genomeNodes.at(3).referenceAngle);
    EXPECT_FLOAT_EQ(0, buffers.genomeNodes.at(3).shapeAngle);
    EXPECT_FLOAT_EQ(120, buffers.genomeNodes.at(4).shapeAngle);
    auto const& node = buffers.genomeNodes.at(5);
    EXPECT_FLOAT_EQ(-60, node.shapeAngle);
    EXPECT_EQ(1, node.shapeConnections);
    EXPECT_EQ(3, node.requiredNodeIds[0]);
    EXPECT_FLOAT_EQ(120, node.requiredAngles1[0]);
    EXPECT_FLOAT_EQ(60, node.requiredAngles2[0]);
}

TEST(MetalGenomeTests, allShapeKindsAndEmptyGenesRetainTemplateGroups)
{
    std::vector<GeneDesc> genes;
    for (int shape = 0; shape < ConstructorShape_Count; ++shape)
    {
        genes.push_back(GeneDesc().shape(shape).nodes(std::vector<NodeDesc>(48)));
    }
    genes.push_back(GeneDesc());
    auto input = scene(genes);
    input._genomes.push_back(GenomeDesc().id(9999).genes({GeneDesc().nodes({NodeDesc()})}));
    auto buffers = MetalSceneConverter::toBuffers(input);
    EXPECT_EQ(10, buffers.genomeGenes.size());
    EXPECT_EQ(385, buffers.genomeNodes.size());
    for (UInt i = 0; i < 9; ++i)
    {
        EXPECT_EQ(0, buffers.genomeGenes.at(i).genomeStart);
        EXPECT_EQ(9, buffers.genomeGenes.at(i).genomeSize);
        EXPECT_EQ(i, buffers.genomeGenes.at(i).geneIndex);
    }
    EXPECT_EQ(9, buffers.genomeGenes.at(9).genomeStart);
    EXPECT_EQ(1, buffers.genomeGenes.at(9).genomeSize);
    EXPECT_EQ(0, buffers.genomeNodes.back().geneIndex);
    EXPECT_EQ(GENOME_FIRST_NODE | GENOME_LAST_NODE, buffers.genomeNodes.back().flags);
}

TEST(MetalGenomeTests, liveAndTemplateMemoryPoolsUploadIndependently)
{
    auto input = scene({GeneDesc().nodes({NodeDesc().cellType(
        MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({-7, 0, 0, 0, 0, 0, 0, 0})}))})});
    input._objects.at(0).getCellRef()._cellType = MemoryDesc().mode(SignalStorageDesc()).signalEntries({SignalEntryDesc().channels({42, 0, 0, 0, 0, 0, 0, 0})});
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, buffers);
    EXPECT_FLOAT_EQ(42, physics.getSignalEntries().at(0).channels[0]);
    EXPECT_FLOAT_EQ(-7, physics.getGenomeEntries().at(0).channels[0]);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, physics.getGenomeEntries().size());
    EXPECT_EQ(1, physics.getGenomeNodes().at(0).signal.entryCount);
    EXPECT_EQ(SIGNAL_MEMORY_CELL, physics.getGenomeNodes().at(0).signal.type);
    EXPECT_EQ(1, physics.getGenomeGenes().size());
}

TEST(MetalGenomeTests, existingGenomesMayShareNumericIdsWithOtherEntityKinds)
{
    for (int kind = 0; kind < 3; ++kind)
    {
        auto input = scene({GeneDesc().nodes({NodeDesc()})});
        input._genomes.at(0)._id = 42;
        input._creatures.at(0)._genomeId = 42;
        if (kind == 0)
        {
            input._objects.at(0)._id = 42;
        }
        else if (kind == 1)
        {
            input._creatures.at(0)._id = 42;
            input._objects.at(0).getCellRef()._creatureId = 42;
        }
        else
        {
            input._energies.push_back(EnergyDesc().id(42).pos({30, 30}).energy(1));
        }
        auto buffers = MetalSceneConverter::toBuffers(input);
        EXPECT_GT(buffers.nextEntityId, 42);
        MetalPhysics physics(PhysicsSettings{});
        upload(physics, buffers);
        auto output = input;
        MetalSceneConverter::updateScene(
            output,
            physics.getParticles(),
            physics.getConnectionStorage(),
            physics.getParticleProperties(),
            physics.getObjectEnergies(),
            physics.getEnergyParticles(),
            physics.getEnergyIds(),
            physics.getCellStates(),
            physics.getCreatureStates(),
            physics.getNeuralStates(),
            physics.getSignalCells(),
            physics.getSignalEntries(),
            physics.getSensorCells(),
            physics.getMuscleCells(),
            true,
            physics.getGenomeStates(),
            physics.getGenomeNodes(),
            physics.getNeuralNetworks(),
            physics.getGenomeGenes(),
            physics.getGenomeEntries());
        ASSERT_EQ(1, output._genomes.size());
        EXPECT_EQ(42, output._genomes.at(0)._id);
        EXPECT_EQ(input._objects.at(0)._id, output._objects.at(0)._id);
        EXPECT_EQ(input._creatures.at(0)._id, output._creatures.at(0)._id);
        EXPECT_EQ(input._energies.size(), output._energies.size());
    }
}

TEST(MetalGenomeTests, invalidTemplateUploadPreservesTheActiveScene)
{
    auto buffers = MetalSceneConverter::toBuffers(
        scene({GeneDesc().nodes({NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc()}))})}));
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, buffers);
    for (int variant = 0; variant < 10; ++variant)
    {
        auto invalid = buffers;
        auto& node = invalid.genomeNodes.at(0);
        switch (variant)
        {
        case 0:
            invalid.genomeGenes.at(0).genomeStart = 1;
            break;
        case 1:
            invalid.genomeGenes.at(0).connectionDistance = std::numeric_limits<float>::quiet_NaN();
            break;
        case 2:
            node.color = COLOR_COUNT;
            break;
        case 3:
            node.cell.geneIndex = 65536;
            break;
        case 4:
            node.cell.constructorReady = 1;
            break;
        case 5:
            node.network.biases[0] = std::numeric_limits<float>::infinity();
            break;
        case 6:
            node.signal.entryStart = MEMORY_ENTRY_LIMIT;
            break;
        case 7:
            node.shapeConnections = 4;
            break;
        case 8:
            node.cell.flags |= BIOLOGY_CONSTRUCTOR;
            break;
        case 9:
            node.signal.type = SIGNAL_CELL_TYPE_COUNT;
            break;
        }
        EXPECT_THROW(upload(physics, invalid), std::invalid_argument) << variant;
        EXPECT_EQ(1, physics.getParticles().size());
        EXPECT_EQ(1, physics.getGenomeNodes().size());
        EXPECT_EQ(SIGNAL_MEMORY_CELL, physics.getGenomeNodes().at(0).signal.type);
    }
}

TEST(MetalGenomeTests, invalidNeuralAndGeneDescriptionsAreRejected)
{
    for (int variant = 0; variant < 4; ++variant)
    {
        auto input = scene({GeneDesc().nodes({NodeDesc()})});
        auto& gene = input._genomes.at(0)._genes.at(0);
        auto& node = gene._nodes.at(0);
        if (variant == 0)
        {
            node._neuralNetwork._biases.pop_back();
        }
        if (variant == 1)
        {
            node._neuralNetwork._activationFunctions.at(0) = ActivationFunction_Count;
        }
        if (variant == 2)
        {
            gene._shape = ConstructorShape_Count;
        }
        if (variant == 3)
        {
            node._color = MAX_COLORS;
        }
        EXPECT_THROW(MetalSceneConverter::toBuffers(input), std::invalid_argument);
    }
}

TEST(MetalGenomeTests, phenotypeGeneIndexSurvivesGpuUpdatesAndReadback)
{
    auto input = scene({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc()})});
    input._objects.at(0).getCellRef()._geneIndex = 2;
    input._objects.at(0).getCellRef()._constructor = ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt);
    auto buffers = MetalSceneConverter::toBuffers(input);
    EXPECT_EQ(2, buffers.cellStates.at(0).geneIndex);
    EXPECT_EQ(1, buffers.cellStates.at(0).constructorGeneIndex);
    PhysicsSettings config;
    config.enableCellStates = true;
    MetalPhysics physics(config);
    upload(physics, buffers);
    physics.step();
    EXPECT_EQ(2, physics.getCellStates().at(0).geneIndex);
    MetalSceneConverter::updateScene(
        input,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds(),
        physics.getCellStates(),
        physics.getCreatureStates());
    EXPECT_EQ(2, input._objects.at(0).getCellRef()._geneIndex);
    EXPECT_EQ(1, input._objects.at(0).getCellRef()._constructor->_geneIndex);
}

TEST(MetalGenomeTests, genomeGroupsCannotOverlapOrDisagreeWithLiveCreatures)
{
    auto input = scene({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc()})});
    input._genomes.push_back(GenomeDesc().id(9999).genes({GeneDesc().nodes({NodeDesc()})}));
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, buffers);
    auto overlapping = buffers;
    overlapping.genomeGenes.at(0).genomeSize = 3;
    overlapping.genomeGenes.at(1).genomeSize = 3;
    EXPECT_THROW(upload(physics, overlapping), std::invalid_argument);
    auto partial = buffers;
    partial.creatureStates.at(0).geneCount = 1;
    EXPECT_THROW(upload(physics, partial), std::invalid_argument);
    EXPECT_EQ(3, physics.getGenomeGenes().size());
    EXPECT_EQ(2, physics.getCreatureStates().at(0).geneCount);
}
