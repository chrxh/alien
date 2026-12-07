#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <Data/ShapeGenerator.h>

#include <Engine/Impl/Metal/MetalGenomeStateConverter.h>
#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalRandom.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

using namespace AlienMetal;

namespace
{
    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableSameCreatureConstruction = true;
        result.enableAngularForces = false;
        return result;
    }

    PhysicsSettings offspringSettings()
    {
        auto result = settings();
        result.enableSameCreatureConstruction = false;
        result.enableOffspringConstruction = true;
        return result;
    }

    PhysicsSettings allocationSettings()
    {
        auto result = offspringSettings();
        result.enableOffspringConstruction = false;
        result.enableGenomeMutation = true;
        return result;
    }

    ContentDesc scene(std::vector<NodeDesc> const& nodes, ConstructorDesc constructor = ConstructorDesc())
    {
        constructor._geneIndex = 1;
        constructor._autoTriggerInterval = std::nullopt;
        auto result = ContentDesc().addCreature(
            {ObjectDesc().id(1).pos({40, 40}).stiffness(0).type(
                 CellDesc().usableEnergy(1000).constructor(constructor).neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})),
             ObjectDesc().id(2).pos({39, 40}).stiffness(0).type(CellDesc())},
            CreatureDesc().nextConstructionId(17),
            GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes(nodes).stiffness(0.25f).connectionDistance(0.8f)}));
        result.addConnection(1, 2);
        return result;
    }

    ContentDesc rootScene(std::vector<NodeDesc> const& nodes, ConstructorDesc constructor = ConstructorDesc())
    {
        auto result = scene(nodes, constructor);
        result._objects.at(0).getCellRef()._constructor->_geneIndex = 0;
        result._genomes.at(0)._genes.at(0) = result._genomes.at(0)._genes.at(1);
        return result;
    }

    ContentDesc connectedGeneOrderScene(UInt count)
    {
        auto result = rootScene({NodeDesc()});
        auto& genome = result._genomes.at(0);
        genome._genes.clear();
        for (UInt i = 0; i < count; ++i)
        {
            auto gene = GeneDesc()
                            .name("Gene_" + std::to_string(i))
                            .shape(ConstructorShape(i % GENOME_SHAPE_COUNT))
                            .stiffness(0.25f + float(i) * 0.005f)
                            .connectionDistance(0.8f + float(i) * 0.002f);
            for (UInt j = 0; j < count; ++j)
            {
                gene._nodes.push_back(NodeDesc().color(i % 10).referenceAngle(10 + j).constructor(ConstructorGenomeDesc().geneIndex(j)));
            }
            for (UInt j = 0; j < count; ++j)
            {
                gene._nodes.push_back(NodeDesc().color(i % 10).referenceAngle(20 + j).cellType(InjectorGenomeDesc().geneIndex(j)));
            }
            auto memory =
                NodeDesc().color(i % 10).cellType(MemoryGenomeDesc()
                                                      .mode(SignalStorageGenomeDesc())
                                                      .signalEntries({SignalEntryGenomeDesc().channels({float(i) / count, -0.5f, 0, 0, 0, 0, 0, 0})}));
            memory._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.25f).connectionWeight(2, -0.5f);
            gene._nodes.push_back(memory);
            gene._nodes.insert(gene._nodes.end(), i % 3, NodeDesc().color(i % 10));
            genome._genes.push_back(gene);
        }
        result._creatures.at(0)._mutationState = MutationState_NotMutated;
        return result;
    }

    void upload(MetalPhysics& physics, SceneBuffers const& buffers, std::optional<UInt64> next = {})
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
            buffers.genomeStates,
            buffers.objectIds);
        physics.setEnergyParticles(buffers.energies, buffers.energyIds, next.value_or(buffers.nextEntityId));
    }

    ContentDesc readback(ContentDesc result, MetalPhysics const& physics)
    {
        MetalSceneConverter::updateScene(
            result,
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
            physics.getGenomeEntries(),
            physics.getSceneView().genomeConstructors);
        return result;
    }

    void checkGraph(MetalPhysics const& physics)
    {
        auto particles = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        for (UInt i = 0; i < particles.size(); ++i)
        {
            auto const& object = particles.at(i);
            float sum = 0;
            ASSERT_LE(object.connectionCount, CONNECTION_LIMIT);
            for (UInt j = 0; j < object.connectionCount; ++j)
            {
                auto const& bond = connections.at(object.connectionStart + j);
                ASSERT_LT(bond.particleIndex, particles.size());
                auto const& other = particles.at(bond.particleIndex);
                bool reciprocal = false;
                for (UInt k = 0; k < other.connectionCount; ++k)
                {
                    reciprocal |= connections.at(other.connectionStart + k).particleIndex == i;
                }
                EXPECT_TRUE(reciprocal);
                sum += bond.angleFromPrevious;
            }
            if (object.connectionCount != 0)
            {
                EXPECT_NEAR(360, sum, 1.0e-3f);
            }
        }
    }
}

TEST(MetalConstructorBirthTests, firstCellUsesNodeTemplateAndHostEnergy)
{
    auto input = scene({NodeDesc().color(3).cellType(DigestorGenomeDesc().rawEnergyConductivity(0.75f))});
    auto& node = input._genomes.at(0)._genes.at(1)._nodes.at(0);
    node._neuralNetwork.bias(0, 0.25f).weight(0, 0, NeuralNetWeight(0.5f));
    auto buffers = MetalSceneConverter::toBuffers(input);
    auto config = settings();
    config.normalCellEnergy.at(3) = 700;
    MetalPhysics physics(config);
    upload(physics, buffers);
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    auto cells = physics.getCellStates();
    auto energies = physics.getObjectEnergies();
    EXPECT_EQ(buffers.nextEntityId, energies.at(2).id);
    EXPECT_FLOAT_EQ(900, energies.at(0).usableEnergy);
    EXPECT_FLOAT_EQ(100, energies.at(2).usableEnergy);
    EXPECT_EQ(ENERGY_DIGESTOR, energies.at(2).flags);
    EXPECT_EQ(BIOLOGY_BEING_ACTIVATED, cells.at(2).state);
    EXPECT_EQ(1, cells.at(2).geneIndex);
    EXPECT_EQ(0, cells.at(2).nodeIndex);
    EXPECT_EQ(17, physics.getParticleProperties().at(2).constructionId);
    EXPECT_EQ(3, physics.getParticleProperties().at(2).color);
    EXPECT_EQ(18, physics.getCreatureStates().at(0).nextConstructionId);
    EXPECT_EQ(3, physics.getCreatureStates().at(0).numCells);
    EXPECT_EQ(2, physics.getGraphUpdateStats().addedConnections);
    EXPECT_FLOAT_EQ(1, physics.getNeuralStates().at(0).activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL]);
    EXPECT_FLOAT_EQ(0, physics.getNeuralStates().at(0).activity.signals[2]);
    auto output = readback(input, physics);
    auto const& child = output._objects.at(2).getCellRef();
    EXPECT_EQ(node._neuralNetwork._weights, child._neuralNetwork._weights);
    EXPECT_EQ(node._neuralNetwork._biases, child._neuralNetwork._biases);
    EXPECT_EQ(CellType_Digestor, child.getCellType());
    EXPECT_EQ(17, child._constructionId);
    EXPECT_FLOAT_EQ(0.75f, std::get<DigestorDesc>(child._cellType)._rawEnergyConductivity);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, sparseReadyConstructorsKeepSourceOrderAcrossScanLevelsAndClearStaleWork)
{
    constexpr UInt COUNT = 66000;
    std::array<UInt, 3> parents{0, 32767, COUNT - 1};
    std::array<UInt, 3> neighbors{1, 32768, COUNT - 2};
    for (auto mutation : {false, true})
    {
        SCOPED_TRACE(mutation);
        std::vector<ObjectDesc> objects;
        objects.reserve(COUNT);
        for (UInt i = 0; i < COUNT; ++i)
        {
            objects.push_back(ObjectDesc().id(1 + i).pos({100 + float(i % 256) * 2, 100 + float(i / 256) * 2}).type(CellDesc()));
        }
        for (UInt i = 0; i < parents.size(); ++i)
        {
            auto x = 40 + float(i) * 100;
            objects.at(parents.at(i))._pos = {x, 40};
            objects.at(parents.at(i)).getCellRef() =
                CellDesc().constructor(ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt).provideEnergy(ProvideEnergy_Free))
                    .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0});
            objects.at(neighbors.at(i))._pos = {x - 1, 40};
        }
        auto node = NodeDesc().color(3);
        node._neuralNetwork.bias(0, 0.25f).weight(0, 1, NeuralNetWeight(-0.5f));
        auto input = ContentDesc().addCreature(
            objects,
            CreatureDesc().nextConstructionId(17),
            GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({node})}));
        for (UInt i = 0; i < parents.size(); ++i)
        {
            input.addConnection(1 + parents.at(i), 1 + neighbors.at(i));
        }
        auto config = settings();
        config.worldWidth = 1024;
        config.worldHeight = 1024;
        config.enableGenomeMutation = mutation;
        MetalPhysics physics(config);
        auto buffers = MetalSceneConverter::toBuffers(input);
        auto firstId = buffers.nextEntityId;
        physics.setScene(std::move(buffers));
        physics.step();
        ASSERT_EQ(COUNT + parents.size(), physics.getParticles().size());
        auto energies = physics.getObjectEnergies();
        auto properties = physics.getParticleProperties();
        auto cells = physics.getCellStates();
        auto networks = physics.getNeuralNetworks();
        for (UInt i = 0; i < parents.size(); ++i)
        {
            EXPECT_EQ(firstId + i, energies.at(COUNT + i).id);
            EXPECT_EQ(firstId + i, cells.at(parents.at(i)).lastConstructedCellId);
            EXPECT_EQ(17 + i, properties.at(COUNT + i).constructionId);
            EXPECT_FLOAT_EQ(0.25f, networks.at(COUNT + i).biases[0]);
            EXPECT_EQ(-16, networks.at(COUNT + i).weights[1]);
        }
        checkGraph(physics);
        physics.step(CELL_FUNCTION_INTERVAL);
        EXPECT_EQ(COUNT + parents.size(), physics.getParticles().size());
    }
}

TEST(MetalConstructorBirthTests, continuationRewiresAndCompletesWithoutExtraBirths)
{
    auto input = scene({NodeDesc(), NodeDesc().referenceAngle(30), NodeDesc()});
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(settings());
    upload(physics, buffers);
    physics.step(13);
    ASSERT_EQ(5, physics.getParticles().size());
    auto cells = physics.getCellStates();
    EXPECT_EQ(0, cells.at(2).nodeIndex);
    EXPECT_EQ(1, cells.at(3).nodeIndex);
    EXPECT_EQ(2, cells.at(4).nodeIndex);
    EXPECT_EQ(BIOLOGY_UNDER_CONSTRUCTION, cells.at(2).state);
    EXPECT_EQ(BIOLOGY_UNDER_CONSTRUCTION, cells.at(3).state);
    EXPECT_EQ(BIOLOGY_BEING_ACTIVATED, cells.at(4).state);
    EXPECT_EQ(17, physics.getParticleProperties().at(4).constructionId);
    EXPECT_FLOAT_EQ(700, physics.getObjectEnergies().at(0).usableEnergy);
    EXPECT_EQ(buffers.nextEntityId + 2, cells.at(0).lastConstructedCellId);
    physics.step(6);
    EXPECT_EQ(5, physics.getParticles().size());
    EXPECT_EQ(5, readback(input, physics)._objects.size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, concatenationsAndBranchesPreserveIndices)
{
    auto input = scene({NodeDesc(), NodeDesc()}, ConstructorDesc().numConcatenations(2).numBranches(2).provideEnergy(ProvideEnergy_Free));
    MetalPhysics physics(settings());
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step(49);
    ASSERT_EQ(10, physics.getParticles().size());
    auto cells = physics.getCellStates();
    auto properties = physics.getParticleProperties();
    for (UInt i = 0; i < 8; ++i)
    {
        EXPECT_EQ(i % 2, cells.at(i + 2).nodeIndex);
        EXPECT_EQ((i / 2) % 2, cells.at(i + 2).concatenationIndex);
        EXPECT_EQ(i / 4, cells.at(i + 2).branchIndex);
        EXPECT_EQ(17 + i / 4, properties.at(i + 2).constructionId);
    }
    EXPECT_FLOAT_EQ(1000, physics.getObjectEnergies().at(0).usableEnergy);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, insufficientEnergyGrantsReserveForNextExecution)
{
    auto input = scene({NodeDesc()});
    input._objects.at(0).getCellRef()._usableEnergy = 100;
    auto config = settings();
    config.constructorInflowRates.at(0) = 100;
    config.externalEnergy = 100;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(2, physics.getParticles().size());
    EXPECT_FLOAT_EQ(100, physics.getCellStates().at(0).constructorReservedEnergy);
    physics.step(6);
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_FLOAT_EQ(100, physics.getObjectEnergies().at(0).usableEnergy);
    EXPECT_FLOAT_EQ(0, physics.getCellStates().at(0).constructorReservedEnergy);
    EXPECT_FLOAT_EQ(0, physics.getExternalEnergy());
}

TEST(MetalConstructorBirthTests, childConstructorReceivesTransitiveReserveAndFreeInheritance)
{
    for (bool free : {false, true})
    {
        auto node = NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2));
        auto input = scene({node}, ConstructorDesc().provideEnergy(free ? ProvideEnergy_Free : ProvideEnergy_TransitiveCells));
        input._genomes.at(0)._genes.push_back(GeneDesc().nodes({NodeDesc(), NodeDesc()}));
        MetalPhysics physics(settings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        ASSERT_EQ(3, physics.getParticles().size());
        auto cells = physics.getCellStates();
        EXPECT_FLOAT_EQ(free ? 0 : 200, cells.at(2).constructorReservedEnergy);
        EXPECT_EQ(free ? 2 : 0, cells.at(2).constructorProvideEnergy);
        EXPECT_FLOAT_EQ(free ? 1000 : 700, physics.getObjectEnergies().at(0).usableEnergy);
        auto output = readback(input, physics);
        ASSERT_TRUE(output._objects.at(2).getCellRef()._constructor);
        EXPECT_EQ(2, output._objects.at(2).getCellRef()._constructor->_geneIndex);
    }
}

TEST(MetalConstructorBirthTests, memoryBirthAllocatesSeparateLiveEntries)
{
    auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.5f, 0, 0, 0, 0, 0, 0, 0})});
    auto input = scene({NodeDesc().cellType(memory), NodeDesc().cellType(memory)});
    auto config = settings();
    config.enableSignalCellFunctions = true;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step(7);
    ASSERT_EQ(4, physics.getParticles().size());
    auto signals = physics.getSignalCells();
    EXPECT_EQ(0, signals.at(2).entryStart);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, signals.at(3).entryStart);
    auto entries = physics.getSignalEntries();
    ASSERT_EQ(2 * MEMORY_ENTRY_LIMIT, entries.size());
    EXPECT_FLOAT_EQ(0.5f, entries.at(0).channels[0]);
    EXPECT_FLOAT_EQ(0.5f, entries.at(MEMORY_ENTRY_LIMIT).channels[0]);
    EXPECT_EQ(buffers.genomeEntries.size(), physics.getGenomeEntries().size());
    auto output = readback(input, physics);
    EXPECT_FLOAT_EQ(0.5f, std::get<MemoryDesc>(output._objects.at(3).getCellRef()._cellType)._signalEntries.at(0)._channels.at(0));
}

TEST(MetalConstructorBirthTests, newbornFrictionRunsButCellFunctionsWait)
{
    auto input = scene({NodeDesc().cellType(GeneratorGenomeDesc().mode(SquareSignalGenomeDesc().period(12)))});
    input._objects.at(0)._vel = {1, 0};
    auto config = settings();
    config.friction = 0.25f;
    config.enableSignalCellFunctions = true;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_FLOAT_EQ(0.75f, physics.getParticles().at(2).velocity.x);
    EXPECT_FLOAT_EQ(0, physics.getNeuralStates().at(2).activity.signals[0]);
    EXPECT_EQ(0, physics.getSignalCells().at(2).numPulses);
}

TEST(MetalConstructorBirthTests, actorTemplatesAllocateAllAuxiliaryPlanes)
{
    std::vector<CellTypeGenomeDesc> types{
        SensorGenomeDesc(),
        AttackerGenomeDesc(),
        InjectorGenomeDesc(),
        MuscleGenomeDesc(),
        ReconnectorGenomeDesc(),
        DetonatorGenomeDesc(),
        CommunicatorGenomeDesc(),
        VoidGenomeDesc()};
    for (auto const& type : types)
    {
        auto input = scene({NodeDesc().cellType(type)});
        auto config = settings();
        config.enableSensors = true;
        config.enableAttackers = true;
        config.enableInjectors = true;
        config.enableMuscles = true;
        config.enableReconnectors = true;
        config.enableDetonators = true;
        config.enableVoids = true;
        config.enableCellStates = true;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        ASSERT_EQ(3, physics.getParticles().size());
        auto output = readback(input, physics);
        EXPECT_EQ(type.index(), UInt(output._objects.at(2).getCellRef().getCellType()));
        physics.step(6);
        checkGraph(physics);
    }
}

TEST(MetalConstructorBirthTests, exhaustedIdsDoNotDebitHost)
{
    auto input = scene({NodeDesc(), NodeDesc()});
    MetalPhysics physics(settings());
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers, std::numeric_limits<UInt64>::max());
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_EQ(std::numeric_limits<UInt64>::max(), physics.getObjectEnergies().at(2).id);
    EXPECT_THROW(physics.step(6), std::runtime_error);
    EXPECT_EQ(3, physics.getParticles().size());
    EXPECT_FLOAT_EQ(900, physics.getObjectEnergies().at(0).usableEnergy);
}

TEST(MetalConstructorBirthTests, unsupportedOffspringAndMissingTemplatesRejectUpload)
{
    auto input = scene({NodeDesc()});
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(settings());
    upload(physics, buffers);
    auto original = physics.getParticles();
    buffers.cellStates.at(0).constructorSeparation = 1;
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
    EXPECT_EQ(original.size(), physics.getParticles().size());
    buffers.cellStates.at(0).constructorSeparation = 0;
    buffers.cellStates.at(0).constructorGeneIndex = 0;
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
    buffers.cellStates.at(0).constructorGeneIndex = 1;
    buffers.genomeGenes.clear();
    buffers.genomeNodes.clear();
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
}

TEST(MetalConstructorBirthTests, rootConstructionClonesAncestryAndCompletesOffspring)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()}, ConstructorDesc().provideEnergy(ProvideEnergy_Free));
    input._creatures.at(0).generation(7).lineageId(11).accumulatedMutations(13.25f).accumulatedMutationsInLineage(2.5f);
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(offspringSettings());
    upload(physics, buffers);
    physics.step();
    auto creatures = physics.getCreatureStates();
    ASSERT_EQ(2, creatures.size());
    auto const& clone = creatures.at(1);
    EXPECT_EQ(buffers.nextEntityId, clone.id);
    EXPECT_EQ(creatures.at(0).id, clone.ancestorId);
    EXPECT_EQ(8, clone.generation);
    EXPECT_EQ(11, clone.lineageId);
    EXPECT_EQ(BIOLOGY_NOT_MUTATED, clone.mutationState);
    EXPECT_EQ(1, clone.numCells);
    EXPECT_EQ(2, creatures.at(0).numCells);
    EXPECT_EQ(creatures.at(0).genomeId, clone.genomeId);
    EXPECT_FLOAT_EQ(13.25f, clone.accumulatedMutations);
    EXPECT_FLOAT_EQ(2.5f, clone.accumulatedMutationsInLineage);
    EXPECT_EQ(BIOLOGY_NO_CONSTRUCTED_CELL, clone.constructorInflowCellId);
    EXPECT_EQ(buffers.nextEntityId + 1, physics.getObjectEnergies().at(2).id);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorOffspringIndex);
    EXPECT_NE(0, physics.getCellStates().at(2).flags & BIOLOGY_HEAD_CELL);
    physics.step(12);
    creatures = physics.getCreatureStates();
    ASSERT_EQ(2, creatures.size());
    EXPECT_EQ(3, creatures.at(1).numCells);
    EXPECT_EQ(18, creatures.at(1).nextConstructionId);
    EXPECT_EQ(17, creatures.at(0).nextConstructionId);
    auto parent = physics.getCellStates().at(0);
    EXPECT_EQ(1, parent.constructorCurrentOffspring);
    EXPECT_EQ(0, parent.constructorProvideEnergy);
    EXPECT_EQ(INVALID_INDEX, parent.constructorOffspringIndex);
    EXPECT_EQ(2, readback(input, physics)._creatures.size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, separatingConstructionDetachesAndStartsAnotherCreature)
{
    auto input = scene({NodeDesc(), NodeDesc()}, ConstructorDesc().separation(true));
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(offspringSettings());
    upload(physics, buffers);
    physics.step(7);
    ASSERT_EQ(4, physics.getParticles().size());
    auto particles = physics.getParticles();
    auto connections = physics.getConnectionStorage();
    EXPECT_EQ(1, particles.at(0).connectionCount);
    EXPECT_EQ(1, connections.at(particles.at(0).connectionStart).particleIndex);
    EXPECT_EQ(1, particles.at(2).connectionCount);
    EXPECT_EQ(1, particles.at(3).connectionCount);
    EXPECT_EQ(2, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorCurrentOffspring);
    EXPECT_EQ(INVALID_INDEX, physics.getCellStates().at(0).constructorOffspringIndex);
    checkGraph(physics);
    physics.step(6);
    ASSERT_EQ(3, physics.getCreatureStates().size());
    EXPECT_EQ(1, physics.getCreatureStates().at(2).numCells);
    EXPECT_EQ(buffers.nextEntityId + 3, physics.getCreatureStates().at(2).id);
    EXPECT_EQ(2, physics.getCellStates().at(4).creatureIndex);
    EXPECT_EQ(3, readback(input, physics)._creatures.size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, connectedRootBranchesReuseTheirOffspringCreature)
{
    auto input = rootScene({NodeDesc(), NodeDesc()}, ConstructorDesc().numBranches(2));
    MetalPhysics physics(offspringSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step(19);
    ASSERT_EQ(6, physics.getParticles().size());
    ASSERT_EQ(2, physics.getCreatureStates().size());
    EXPECT_EQ(4, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(2, physics.getCellStates().at(0).constructorCurrentOffspring);
    for (UInt i = 2; i < 6; ++i)
    {
        EXPECT_EQ(1, physics.getCellStates().at(i).creatureIndex);
    }
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, blockedPlacementReusesAnEmptyOffspring)
{
    std::vector<ObjectDesc> objects;
    objects.push_back(ObjectDesc().id(1).pos({40, 40}).stiffness(0).type(
        CellDesc().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt)).neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})));
    for (UInt i = 0; i < CONNECTION_LIMIT; ++i)
    {
        auto angle = float(i) * 3.14159265358979323846f / 3.0f;
        objects.push_back(ObjectDesc().id(i + 2).pos({40 + std::cos(angle), 40 + std::sin(angle)}).stiffness(0).type(CellDesc()));
    }
    auto input = ContentDesc().addCreature(objects, CreatureDesc(), GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
    for (UInt i = 0; i < CONNECTION_LIMIT; ++i)
    {
        input.addConnection(1, i + 2);
    }
    MetalPhysics physics(offspringSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step(13);
    EXPECT_EQ(7, physics.getParticles().size());
    ASSERT_EQ(2, physics.getCreatureStates().size());
    EXPECT_EQ(0, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorOffspringIndex);
    EXPECT_FLOAT_EQ(1000, physics.getObjectEnergies().at(0).usableEnergy);
    EXPECT_FLOAT_EQ(0, physics.getNeuralStates().at(0).activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL]);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, mutationRequiredByRootRejectsBeforeCloningOrDebiting)
{
    auto input = rootScene({NodeDesc()});
    auto buffers = MetalSceneConverter::toBuffers(input);
    buffers.creatureStates.at(0).mutationState = BIOLOGY_NOT_MUTATED;
    MetalPhysics physics(offspringSettings());
    upload(physics, buffers);
    EXPECT_THROW(physics.step(), std::runtime_error);
    EXPECT_EQ(2, physics.getParticles().size());
    EXPECT_EQ(1, physics.getCreatureStates().size());
    EXPECT_FLOAT_EQ(1000, physics.getObjectEnergies().at(0).usableEnergy);
    EXPECT_EQ(INVALID_INDEX, physics.getCellStates().at(0).constructorOffspringIndex);
}

TEST(MetalConstructorBirthTests, manyRootConstructorsGrowCreatureStorageAndKeepDistinctIds)
{
    auto config = offspringSettings();
    config.worldWidth = 512;
    config.worldHeight = 512;
    std::vector<ObjectDesc> objects;
    for (UInt i = 0; i < 130; ++i)
    {
        auto x = 8 + float(i % 16) * 12;
        auto y = 8 + float(i / 16) * 12;
        objects.push_back(
            ObjectDesc().id(2 * i + 1).pos({x, y}).stiffness(0).type(CellDesc()
                                                                         .usableEnergy(200)
                                                                         .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                         .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})));
        objects.push_back(ObjectDesc().id(2 * i + 2).pos({x - 1, y}).stiffness(0).type(CellDesc()));
    }
    auto input = ContentDesc().addCreature(objects, CreatureDesc(), GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
    for (UInt i = 0; i < 130; ++i)
    {
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(config);
    upload(physics, buffers);
    physics.step();
    ASSERT_EQ(131, physics.getCreatureStates().size());
    ASSERT_EQ(390, physics.getParticles().size());
    for (UInt i = 0; i < 130; ++i)
    {
        EXPECT_EQ(buffers.nextEntityId + 2 * i, physics.getCreatureStates().at(i + 1).id);
        EXPECT_EQ(buffers.nextEntityId + 2 * i + 1, physics.getObjectEnergies().at(260 + i).id);
        EXPECT_EQ(i + 1, physics.getCellStates().at(260 + i).creatureIndex);
        EXPECT_EQ(1, physics.getCreatureStates().at(i + 1).numCells);
    }
    EXPECT_EQ(260, physics.getCreatureStates().at(0).numCells);
    EXPECT_EQ(131, readback(input, physics)._creatures.size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, offspringIdExhaustionKeepsTheEmptyCloneWithoutEnergyDebit)
{
    auto input = rootScene({NodeDesc()});
    MetalPhysics physics(offspringSettings());
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers, std::numeric_limits<UInt64>::max());
    EXPECT_THROW(physics.step(), std::runtime_error);
    ASSERT_EQ(2, physics.getCreatureStates().size());
    EXPECT_EQ(std::numeric_limits<UInt64>::max(), physics.getCreatureStates().at(1).id);
    EXPECT_EQ(0, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorOffspringIndex);
    EXPECT_EQ(2, physics.getParticles().size());
    EXPECT_FLOAT_EQ(1000, physics.getObjectEnergies().at(0).usableEnergy);
}

TEST(MetalConstructorBirthTests, constructorOffspringCachesValidateTheirRangeAndAncestry)
{
    auto buffers = MetalSceneConverter::toBuffers(rootScene({NodeDesc()}));
    MetalPhysics physics(offspringSettings());
    buffers.cellStates.at(0).constructorOffspringIndex = 1;
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
    auto clone = buffers.creatureStates.at(0);
    clone.id = buffers.nextEntityId;
    clone.numCells = 0;
    buffers.creatureStates.push_back(clone);
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
    buffers.creatureStates.at(1).ancestorId = buffers.creatureStates.at(0).id;
    EXPECT_NO_THROW(upload(physics, buffers, buffers.nextEntityId + 1));
    buffers.cellStates.at(1).constructorOffspringIndex = 0;
    EXPECT_THROW(upload(physics, buffers), std::invalid_argument);
}

TEST(MetalConstructorBirthTests, previewCompletionMovesSeedAfterDetachingSingleCell)
{
    auto input = rootScene({NodeDesc()}, ConstructorDesc().separation(true));
    auto config = offspringSettings();
    config.previewConstructorPreparation = true;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_FLOAT_EQ(106, physics.getParticles().at(0).position.y);
    EXPECT_EQ(0, physics.getParticles().at(2).connectionCount);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorCurrentOffspring);
}

TEST(MetalConstructorBirthTests, offspringCacheSurvivesSourceIndexCompaction)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    auto doomed = input._objects.at(1);
    doomed._id = 99;
    doomed._pos = {10, 10};
    doomed._connections.clear();
    doomed.getCellRef()._cellState = CellState_InstantDying;
    input._objects.insert(input._objects.begin(), doomed);
    ++input._creatures.at(0)._numCells;
    MetalPhysics physics(offspringSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_EQ(1, physics.getObjectEnergies().at(0).id);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorOffspringIndex);
    physics.step(12);
    ASSERT_EQ(2, physics.getCreatureStates().size());
    EXPECT_EQ(3, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorCurrentOffspring);
    EXPECT_EQ(INVALID_INDEX, physics.getCellStates().at(0).constructorOffspringIndex);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, newbornNetworksReuseRemovedSlotsWithoutChangingSurvivors)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    auto& nodes = input._genomes.at(0)._genes.at(0)._nodes;
    for (UInt i = 0; i < nodes.size(); ++i)
    {
        nodes.at(i)._neuralNetwork.bias(0, float(i + 1) * 0.125f);
    }
    auto doomed = input._objects.at(1);
    doomed._id = 99;
    doomed._pos = {10, 10};
    doomed._connections.clear();
    doomed.getCellRef()._cellState = CellState_InstantDying;
    doomed.getCellRef()._neuralNetwork.bias(0, 0.875f);
    input._objects.insert(input._objects.begin(), doomed);
    ++input._creatures.at(0)._numCells;
    MetalPhysics physics(offspringSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    auto before = physics.getSceneView();
    auto removedSlot = before.neuralNetworkIndices[0];
    auto parentNetwork = before.getNeuralNetwork(1);
    auto neighborNetwork = before.getNeuralNetwork(2);
    ASSERT_NE(0, removedSlot);
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    auto firstSlot = physics.getSceneView().neuralNetworkIndices[2];
    ASSERT_NE(removedSlot, firstSlot);
    physics.step(CELL_FUNCTION_INTERVAL);
    auto after = physics.getSceneView();
    ASSERT_EQ(4, after.particles.size());
    EXPECT_EQ(removedSlot, after.neuralNetworkIndices[3]);
    EXPECT_FLOAT_EQ(0.25f, after.getNeuralNetwork(3).biases[0]);
    EXPECT_FLOAT_EQ(0.125f, after.getNeuralNetwork(2).biases[0]);
    EXPECT_EQ(firstSlot, after.neuralNetworkIndices[2]);
    EXPECT_EQ(0, std::memcmp(&parentNetwork, &after.getNeuralNetwork(0), sizeof(NeuralNetworkData)));
    EXPECT_EQ(0, std::memcmp(&neighborNetwork, &after.getNeuralNetwork(1), sizeof(NeuralNetworkData)));
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, firstReproductionDeepCopiesGenomeBeforeCloningOffspring)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._name = "Original genome";
    input._genomes.at(0)._genes.at(0)._name = "Root gene";
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(allocationSettings());
    upload(physics, buffers);
    physics.step();
    auto genomes = physics.getGenomeStates();
    ASSERT_EQ(2, genomes.size());
    EXPECT_EQ(buffers.nextEntityId, genomes.at(1).id);
    EXPECT_EQ(genomes.at(0).id, genomes.at(1).ancestorId);
    EXPECT_EQ(genomes.at(0).geneCount, genomes.at(1).geneStart);
    EXPECT_EQ(genomes.at(0).nodeCount, genomes.at(1).nodeStart);
    EXPECT_EQ(1, genomes.at(1).geneCount);
    EXPECT_EQ(buffers.genomeGenes.size() + 1, physics.getGenomeGenes().size());
    EXPECT_EQ(buffers.genomeNodes.size() + 3, physics.getGenomeNodes().size());
    auto creatures = physics.getCreatureStates();
    ASSERT_EQ(2, creatures.size());
    EXPECT_EQ(genomes.at(1).id, creatures.at(0).genomeId);
    EXPECT_EQ(genomes.at(1).id, creatures.at(1).genomeId);
    EXPECT_EQ(genomes.at(1).geneStart, creatures.at(0).geneStart);
    EXPECT_EQ(BIOLOGY_MUTATED, creatures.at(0).mutationState);
    EXPECT_EQ(BIOLOGY_NOT_MUTATED, creatures.at(1).mutationState);
    EXPECT_EQ(buffers.nextEntityId + 1, creatures.at(1).id);
    EXPECT_EQ(buffers.nextEntityId + 2, physics.getObjectEnergies().at(2).id);
    physics.step(12);
    EXPECT_EQ(2, physics.getGenomeStates().size());
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.size());
    auto expected = input._genomes.at(0);
    expected._genes.resize(1);
    EXPECT_TRUE(output._genomes.at(1).equalWithoutId(expected));
    EXPECT_EQ(genomes.at(1).id, output._creatures.at(0)._genomeId);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, simultaneousConstructorsAllocateOneGenomePerParentCreature)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& anchor = input._objects.at(1).getCellRef();
    anchor._constructor = ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt);
    anchor._usableEnergy = 1000;
    anchor._neuralActivity._signals.at(0) = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(2, physics.getGenomeStates().size());
    ASSERT_EQ(3, physics.getCreatureStates().size());
    EXPECT_EQ(4, physics.getParticles().size());
    for (auto const& creature : physics.getCreatureStates())
    {
        EXPECT_EQ(physics.getGenomeStates().at(1).id, creature.genomeId);
    }
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, memoryGenomeCopiesHaveSeparateTemplateAndLiveStorage)
{
    auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
    auto input = rootScene({NodeDesc().cellType(memory)});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(allocationSettings());
    upload(physics, buffers);
    physics.step();
    auto genomes = physics.getGenomeStates();
    ASSERT_EQ(2, genomes.size());
    EXPECT_EQ(genomes.at(0).entryCount, genomes.at(1).entryStart);
    EXPECT_EQ(buffers.genomeEntries.size() + MEMORY_ENTRY_LIMIT, physics.getGenomeEntries().size());
    auto node = physics.getGenomeNodes().at(genomes.at(1).nodeStart);
    EXPECT_EQ(genomes.at(1).entryStart, node.signal.entryStart);
    EXPECT_FLOAT_EQ(0.75f, physics.getGenomeEntries().at(node.signal.entryStart).channels[0]);
    EXPECT_FLOAT_EQ(0.75f, physics.getSignalEntries().at(0).channels[0]);
    EXPECT_EQ(2, readback(input, physics)._genomes.size());
}

TEST(MetalConstructorBirthTests, mutationRatesPreserveEveryEncodedField)
{
    std::array<float, 48> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        values.at(i) = 0.1f + float(i) * 0.001f;
    }
    auto data = std::bit_cast<MutationRatesData>(values);
    auto descriptor = fromMutationRatesData(data);
    EXPECT_EQ(values, (std::bit_cast<std::array<float, 48>>(toMutationRatesData(descriptor))));
}

TEST(MetalConstructorBirthTests, metaMutationsChangeOnlyTheRequestedProbabilityFields)
{
    std::array<std::array<int, 2>, META_MUTATION_COUNT> fields{{{0, 4},   {8, 10},  {12, 15}, {18, 21}, {24, -1}, {25, -1}, {26, -1},
                                                                {27, -1}, {28, -1}, {29, -1}, {30, -1}, {31, -1}, {32, -1}, {33, -1},
                                                                {34, -1}, {35, -1}, {36, -1}, {37, -1}, {38, -1}, {39, -1}, {40, 44}}};
    bool lowerClamp = false;
    bool upperClamp = false;
    for (UInt family = 0; family < META_MUTATION_COUNT; ++family)
    {
        SCOPED_TRACE(family);
        auto input = rootScene({NodeDesc(), NodeDesc()});
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto initial = std::bit_cast<std::array<float, 48>>(toMutationRatesData(input._genomes.at(0)._mutationRates));
        for (auto field : fields.at(family))
        {
            if (field >= 0)
            {
                initial.at(field) = 0.5f;
            }
        }
        input._genomes.at(0)._mutationRates = fromMutationRatesData(std::bit_cast<MutationRatesData>(initial));
        auto config = allocationSettings();
        config.randomSeed = family;
        config.genomeMetaMutationSigmas.at(family) = 1;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        ASSERT_EQ(2, output._genomes.size());
        EXPECT_EQ(input._genomes.at(0), output._genomes.at(0));
        auto actual = std::bit_cast<std::array<float, 48>>(toMutationRatesData(output._genomes.at(1)._mutationRates));
        for (int field = 0; field < 48; ++field)
        {
            if (std::ranges::find(fields.at(family), field) != fields.at(family).end())
            {
                EXPECT_NE(initial.at(field), actual.at(field));
                EXPECT_GE(actual.at(field), 0);
                EXPECT_LE(actual.at(field), 1);
                lowerClamp |= actual.at(field) == 0;
                upperClamp |= actual.at(field) == 1;
            }
            else
            {
                EXPECT_FLOAT_EQ(initial.at(field), actual.at(field));
            }
        }
        auto state = physics.getGenomeStates().at(1);
        EXPECT_EQ(activeMutationRates(state.rates), state.activeMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
    EXPECT_TRUE(lowerClamp);
    EXPECT_TRUE(upperClamp);
}

TEST(MetalConstructorBirthTests, metaMutationControlsPreserveRatesAndRandomChoices)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._neuronMutations.at(0)._nodeProbability = 0.5f;
    std::vector<GeneDesc> controlGenes;
    float controlCost = 0;
    for (int variant = 0; variant < 3; ++variant)
    {
        auto config = allocationSettings();
        input._genomes.at(0)._applyMetaMutations = variant != 0;
        if (variant == 0)
        {
            config.genomeMetaMutationSigmas.fill(1);
        }
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        ASSERT_EQ(2, output._genomes.size());
        EXPECT_EQ(input._genomes.at(0)._mutationRates, output._genomes.at(1)._mutationRates);
        if (variant == 0)
        {
            controlGenes = output._genomes.at(1)._genes;
            controlCost = physics.getCreatureStates().at(0).accumulatedMutations;
        }
        else
        {
            EXPECT_EQ(controlGenes, output._genomes.at(1)._genes);
            EXPECT_FLOAT_EQ(controlCost, physics.getCreatureStates().at(0).accumulatedMutations);
        }
    }
}

TEST(MetalConstructorBirthTests, metaMutationProbabilitiesFollowTheGaussianSequenceWithoutChangingCoefficients)
{
    auto input = rootScene({NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto initial = std::bit_cast<std::array<float, 48>>(toMutationRatesData(input._genomes.at(0)._mutationRates));
    std::array<int, 26> order{0, 4, 8, 10, 12, 15, 18, 21, 24, 25, 26, 27, 28, 29, 30, 31, 36, 37, 38, 39, 32, 33, 34, 35, 40, 44};
    for (auto field : order)
    {
        initial.at(field) = 0.5f;
    }
    input._genomes.at(0)._mutationRates = fromMutationRatesData(std::bit_cast<MutationRatesData>(initial));
    auto config = allocationSettings();
    config.genomeMetaMutationSigmas.fill(0.1f);
    auto expected = initial;
    auto random = makeRandom(config.randomSeed, 0);
    for (auto field : order)
    {
        auto first = std::max(1.0e-7f, float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f);
        auto second = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
        auto gaussian = std::sqrt(-2.0f * std::log(first)) * std::cos(6.2831853071795864769f * second);
        expected.at(field) = std::clamp(initial.at(field) + gaussian * 0.1f, 0.0f, 1.0f);
    }
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto actual = std::bit_cast<std::array<float, 48>>(physics.getGenomeStates().at(1).rates);
    for (int field = 0; field < 48; ++field)
    {
        EXPECT_NEAR(expected.at(field), actual.at(field), 1e-6f) << field;
    }
    EXPECT_NO_THROW(readback(input, physics));
}

TEST(MetalConstructorBirthTests, metaMutationsCanActivateGeneGrowthInTheSamePass)
{
    bool grew = false;
    for (UInt seed = 0; seed < 8; ++seed)
    {
        auto input = rootScene({NodeDesc()});
        input._genomes.at(0)._genes.resize(1);
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto config = allocationSettings();
        config.randomSeed = seed;
        config.genomeMetaMutationSigmas.at(META_STRUCTURAL + 8) = 2;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto state = physics.getGenomeStates().at(1);
        EXPECT_EQ(state.rates.structural[8] > 0, state.activeMutations != 0);
        if (state.geneCount > 1)
        {
            grew = true;
            EXPECT_GT(state.rates.structural[8], 0);
            EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0);
            ASSERT_EQ(2, output._genomes.at(1)._genes.size());
            EXPECT_EQ("Mutation_1", output._genomes.at(1)._genes.at(1)._name);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
    EXPECT_TRUE(grew);
}

TEST(MetalConstructorBirthTests, metaMutationsDoNotAddMutationCost)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._creatures.at(0)._lineageId = 42;
    input._genomes.at(0)._mutationRates = fromMutationRatesData(MutationRatesData{});
    auto config = allocationSettings();
    config.randomSeed = 1;
    config.genomeMetaMutationSigmas.at(META_NEURONS) = 1;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto rates = physics.getGenomeStates().at(1).rates;
    EXPECT_TRUE(rates.neurons[0][0] > 0 || rates.neurons[1][0] > 0);
    auto creature = physics.getCreatureStates().at(0);
    EXPECT_FLOAT_EQ(0, creature.accumulatedMutations);
    EXPECT_FLOAT_EQ(0, creature.accumulatedMutationsInLineage);
    EXPECT_EQ(42, creature.lineageId);
    EXPECT_NO_THROW(readback(input, physics));
}

TEST(MetalConstructorBirthTests, metaMutationSigmaUpdatesAreValidatedAndAppliedAtomically)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.randomSeed = 1;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    config.genomeMetaMutationSigmas.at(META_NEURONS) = 1;
    physics.updateSettings(config);
    for (UInt field = 0; field < META_MUTATION_COUNT; ++field)
    {
        for (float invalid : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            auto bad = config;
            bad.genomeMetaMutationSigmas.at(field) = invalid;
            EXPECT_THROW(physics.updateSettings(bad), std::invalid_argument);
            EXPECT_THROW(MetalPhysics{bad}, std::invalid_argument);
        }
    }
    physics.step();
    auto rates = physics.getGenomeStates().at(1).rates;
    EXPECT_TRUE(rates.neurons[0][0] > 0 || rates.neurons[1][0] > 0);
    EXPECT_NO_THROW(readback(input, physics));
}

TEST(MetalConstructorBirthTests, metaMutationsUseOneRandomSequencePerParentWithMultipleReadyConstructors)
{
    ContentDesc input;
    for (int i = 0; i < 8; ++i)
    {
        auto genome = GenomeDesc().id(1000 + i).genes({GeneDesc().name("Root").nodes({NodeDesc()})});
        genome._mutationRates._neuronMutations.at(0)._nodeProbability = 0.5f;
        auto position = RealVector2D{16 + float(i % 4) * 25, 16 + float(i / 4) * 40};
        auto cell = CellDesc()
                        .usableEnergy(1000)
                        .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                        .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0});
        input.addCreature(
            {ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).type(cell),
             ObjectDesc().id(2 * i + 2).pos({position.x - 1, position.y}).stiffness(0).type(cell)},
            CreatureDesc().id(2000 + i).mutationState(MutationState_NotMutated),
            genome);
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    auto config = allocationSettings();
    config.genomeMetaMutationSigmas.at(META_NEURONS) = 0.1f;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(16, output._genomes.size());
    auto states = physics.getGenomeStates();
    for (int i = 0; i < 8; ++i)
    {
        auto creature = std::ranges::find(output._creatures, uint64_t(2000 + i), &CreatureDesc::_id);
        ASSERT_NE(output._creatures.end(), creature);
        auto genome = std::ranges::find(states, creature->_genomeId, &GenomeStateData::id);
        ASSERT_NE(states.end(), genome);
        auto random = makeRandom(config.randomSeed, 2 * i);
        for (int rate = 0; rate < 2; ++rate)
        {
            auto first = std::max(1.0e-7f, float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f);
            auto second = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
            auto gaussian = std::sqrt(-2.0f * std::log(first)) * std::cos(6.2831853071795864769f * second);
            auto initial = rate == 0 ? 0.5f : 0.0f;
            EXPECT_NEAR(std::clamp(initial + gaussian * 0.1f, 0.0f, 1.0f), genome->rates.neurons[rate][0], 1e-6f);
        }
        EXPECT_EQ(input._genomes.at(i), output._genomes.at(i));
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, constructorToggleMutationsUseDefaultsAndPreserveTheSharedParent)
{
    auto input = rootScene({NodeDesc(), NodeDesc().constructor(ConstructorGenomeDesc().numBranches(5).constructionAngle(42))});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).constructorToggleProbability(1);
    auto original = input._genomes.at(0);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.size());
    EXPECT_EQ(original, output._genomes.at(0));
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    EXPECT_EQ(std::optional<ConstructorGenomeDesc>(ConstructorGenomeDesc()), nodes.at(0)._constructor);
    EXPECT_FALSE(nodes.at(1)._constructor);
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, newbornCellsInheritTheMutatedConstructorConfiguration)
{
    auto input = rootScene({NodeDesc(), NodeDesc().constructor(ConstructorGenomeDesc().numBranches(5))});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).constructorToggleProbability(1);
    auto config = offspringSettings();
    config.enableGenomeMutation = true;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(3, output._objects.size());
    auto const& child = output._objects.at(2).getCellRef();
    ASSERT_TRUE(child._constructor);
    EXPECT_EQ(Const::ConstructorAutoTriggerInterval_Default, child._constructor->_autoTriggerInterval);
    EXPECT_EQ(0, child._constructor->_geneIndex);
    EXPECT_EQ(1, child._constructor->_numBranches);
    EXPECT_EQ(1, child._constructor->_numConcatenations);
    EXPECT_FALSE(child._constructor->_separation);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, twoConstructorEnumPassesRestoreFieldsIncludingSeparatedBranchCounts)
{
    auto constructor = ConstructorGenomeDesc()
                           .geneIndex(0)
                           .autoTriggerInterval(std::nullopt)
                           .provideEnergy(ProvideEnergyGenome_CellOnly)
                           .numBranches(5)
                           .numConcatenations(Infinity<int>::value)
                           .constructionAngle(47)
                           .separation(true);
    auto input = rootScene({NodeDesc().constructor(constructor), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    for (auto& rate : input._genomes.at(0)._mutationRates._constructorMutations)
    {
        rate = ConstructorMutationDesc().nodeProbability(1).enumChangeProbability(1);
    }
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes.at(0)._nodes.at(0)._constructor;
    ASSERT_TRUE(actual);
    EXPECT_EQ(constructor, *actual);
    EXPECT_FLOAT_EQ(4, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, constructorNumericMutationsClampFieldsAndRetainInfiniteConcatenations)
{
    auto constructor = ConstructorGenomeDesc().autoTriggerInterval(1000).numBranches(255).numConcatenations(10000).constructionAngle(10000);
    auto nodes = std::vector<NodeDesc>(32, NodeDesc().constructor(constructor));
    nodes.at(0)._constructor->_numConcatenations = Infinity<int>::value;
    auto input = rootScene(nodes);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).valueChangeSigma(10);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(nodes.size(), actual.size());
    for (size_t i = 0; i < actual.size(); ++i)
    {
        ASSERT_TRUE(actual.at(i)._constructor);
        auto const& value = *actual.at(i)._constructor;
        ASSERT_TRUE(value._autoTriggerInterval);
        EXPECT_GE(*value._autoTriggerInterval, Const::ConstructorAutoTriggerInterval_Min);
        EXPECT_LE(*value._autoTriggerInterval, Const::ConstructorAutoTriggerInterval_Min + 100);
        EXPECT_GE(value._constructionAngle, Const::ConstructorConstructionAngle_Min);
        EXPECT_LE(value._constructionAngle, Const::ConstructorConstructionAngle_Max);
        EXPECT_GE(value._numBranches, 1);
        EXPECT_LE(value._numBranches, 6);
        if (i == 0)
        {
            EXPECT_EQ(Infinity<int>::value, value._numConcatenations);
        }
        else
        {
            EXPECT_GE(value._numConcatenations, 1);
            EXPECT_LE(value._numConcatenations, 100);
        }
    }
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, constructorTogglesUseTheEffectiveHomogeneousCellType)
{
    for (bool voidType : {false, true})
    {
        auto nodes = voidType ? std::vector<NodeDesc>{NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()}
                              : std::vector<NodeDesc>{NodeDesc(), NodeDesc().cellType(VoidGenomeDesc())};
        auto input = rootScene(nodes);
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        for (auto& gene : input._genomes.at(0)._genes)
        {
            gene._homogeneousCellType = true;
        }
        input._genomes.at(0)._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).constructorToggleProbability(1);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        for (auto const& node : output._genomes.at(1)._genes.at(0)._nodes)
        {
            EXPECT_EQ(!voidType, node._constructor.has_value());
        }
        EXPECT_FLOAT_EQ(voidType ? 0 : 1, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, constructorRatesWithoutEffectiveChangesPreserveConfigurationsAndCostNothing)
{
    for (bool disabled : {false, true})
    {
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().numBranches(4).numConcatenations(3)), NodeDesc()});
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        input._genomes.at(0)._mutationRates._constructorMutations.at(0) = disabled
            ? ConstructorMutationDesc().valueChangeSigma(1).enumChangeProbability(1).constructorToggleProbability(1)
            : ConstructorMutationDesc().nodeProbability(1);
        auto original = input._genomes.at(0);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(0));
        EXPECT_EQ(original._genes.at(0), output._genomes.at(1)._genes.at(0));
        EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, constructorMutationReadbackRejectsMissingOrInconsistentRecords)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).constructorToggleProbability(1);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto view = physics.getSceneView();
    auto records = std::vector<ConstructorNodeData>(view.genomeConstructors.begin(), view.genomeConstructors.end());
    auto original = input;
    view.genomeConstructors = {};
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, physics.getEnergyIds(), true), std::invalid_argument);
    EXPECT_EQ(original, input);
    auto start = physics.getGenomeStates().at(1).nodeStart;
    records.at(start).numBranches = 256;
    view.genomeConstructors = records;
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, physics.getEnergyIds(), true), std::invalid_argument);
    EXPECT_EQ(original, input);
}

TEST(MetalConstructorBirthTests, nodeRemovalMutationsPreserveRetainedNodeDataAndUseTheResultingNodeCount)
{
    auto first = NodeDesc().referenceAngle(10).cellType(
        MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.25f, -0.5f, 0, 0, 0, 0, 0, 0})}));
    auto second = NodeDesc().referenceAngle(20).cellType(SensorGenomeDesc().autoTrigger(false).minRange(3).maxRange(37));
    auto third = NodeDesc().referenceAngle(30).cellType(MuscleGenomeDesc().mode(ManualCrawlingGenomeDesc()));
    first._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.375f).connectionWeight(1, -0.5f);
    second._neuralNetwork.weight(1, 2, NeuralNetWeight(1.5f)).bias(1, -1);
    third._neuralNetwork.weight(2, 3, NeuralNetWeight(0.5f)).connectionWeight(2, 0.25f);
    std::vector<NodeDesc> nodes{first, second, third};
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto input = rootScene(nodes);
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto& rates = input._genomes.at(0)._mutationRates;
        rates._trimGeneMutation._geneProbability = variant != 1 ? 1 : 0;
        rates._deleteNodeMutation._nodeProbability = variant != 0 ? 1 : 0;
        auto original = input._genomes.at(0);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(0));
        auto const& actual = output._genomes.at(1)._genes.at(0)._nodes;
        if (variant == 0)
        {
            EXPECT_TRUE((actual == std::vector<NodeDesc>{first, second}) || (actual == std::vector<NodeDesc>{second, third}));
            EXPECT_FLOAT_EQ(0.5f, physics.getCreatureStates().at(0).accumulatedMutations);
        }
        else
        {
            ASSERT_EQ(1, actual.size());
            EXPECT_TRUE(actual.at(0) == first || (variant == 2 && actual.at(0) == second));
            EXPECT_FLOAT_EQ(2, physics.getCreatureStates().at(0).accumulatedMutations);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, nodeRemovalsUpdateConstructorCachesAndPreserveExistingBodyIndices)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numBranches(2)), NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._deleteNodeMutation._nodeProbability = 1;
    for (auto& object : input._objects)
    {
        object.getCellRef()._nodeIndex = 2;
    }
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genome = output._genomes.at(1);
    ASSERT_EQ(2, genome._genes.size());
    ASSERT_EQ(1, genome._genes.at(0)._nodes.size());
    ASSERT_EQ(1, genome._genes.at(1)._nodes.size());
    ASSERT_TRUE(genome._genes.at(0)._nodes.at(0)._constructor);
    EXPECT_EQ(1, genome._genes.at(0)._nodes.at(0)._constructor->_geneIndex);
    auto start = physics.getGenomeStates().at(1).nodeStart;
    EXPECT_EQ(1, physics.getGenomeNodes().at(start).cell.constructorNodeCount);
    for (auto const& object : input._objects)
    {
        auto actual = std::ranges::find(output._objects, object._id, &ObjectDesc::_id);
        ASSERT_NE(output._objects.end(), actual);
        EXPECT_EQ(2, actual->getCellRef()._nodeIndex);
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, trimmingVoidBoundariesAllocatesDefaultMemoryStorage)
{
    auto input = rootScene({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._trimGeneMutation._geneProbability = 1;
    auto config = allocationSettings();
    config.randomSeed = 15;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(2, nodes.size());
    EXPECT_NE(CellType_Void, nodes.front().getCellType());
    EXPECT_NE(CellType_Void, nodes.back().getCellType());
    EXPECT_EQ(1, std::ranges::count(nodes, CellType_Memory, &NodeDesc::getCellType));
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, nodeRemovalsKeepTheFinalNodeWithoutMutationCost)
{
    auto input = rootScene({NodeDesc().referenceAngle(37)});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._trimGeneMutation._geneProbability = 1;
    input._genomes.at(0)._mutationRates._deleteNodeMutation._nodeProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0)._genes.at(0), output._genomes.at(1)._genes.at(0));
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, nodeRemovalReadbackRejectsInconsistentNodeIndices)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._deleteNodeMutation._nodeProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto view = physics.getSceneView();
    auto nodes = std::vector<GenomeNodeTemplate>(view.genomeNodes.begin(), view.genomeNodes.end());
    auto start = physics.getGenomeStates().at(1).nodeStart;
    nodes.at(start).nodeIndex = 99;
    view.genomeNodes = nodes;
    auto original = input;
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, physics.getEnergyIds(), true), std::invalid_argument);
    EXPECT_EQ(original, input);
}

TEST(MetalConstructorBirthTests, nodeGrowthUsesOriginalInsertionSlotsAndPreservesExistingPayloads)
{
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto originalNode = NodeDesc().color(3).referenceAngle(45);
        originalNode._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.375f);
        auto input = rootScene(std::vector<NodeDesc>(3, originalNode));
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto& rates = input._genomes.at(0)._mutationRates;
        rates._extendGeneMutation._geneProbability = variant != 1 ? 1 : 0;
        rates._addNodeMutation._nodeProbability = variant != 0 ? 1 : 0;
        auto original = input._genomes.at(0);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(0));
        auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
        auto expected = variant == 0 ? 4u : variant == 1 ? 7u : 9u;
        ASSERT_EQ(expected, nodes.size());
        EXPECT_EQ(3, std::ranges::count(nodes, 45.0f, &NodeDesc::_referenceAngle));
        for (auto const& node : nodes)
        {
            EXPECT_EQ(3, node._color);
            EXPECT_NE(CellType_Void, node.getCellType());
            if (node._referenceAngle == 45)
            {
                auto retained = node;
                retained._neuralNetwork._connectionWeights.at(1) = originalNode._neuralNetwork._connectionWeights.at(1);
                EXPECT_EQ(originalNode, retained);
            }
            else
            {
                EXPECT_FLOAT_EQ(0, node._referenceAngle);
                EXPECT_FALSE(node._constructor);
            }
        }
        EXPECT_NEAR(float(expected - 3) / expected, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, newNodesUseSparseNetworksDefaultPropertiesAndEveryNonVoidType)
{
    auto input = rootScene(std::vector<NodeDesc>(512, NodeDesc().color(4).referenceAngle(45)));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._addNodeMutation._nodeProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    std::array<size_t, CellType_Count> types{};
    size_t created = 0;
    size_t defaultNetworks = 0;
    size_t randomWeights = 0;
    size_t nonemptyMemory = 0;
    for (auto const& node : nodes)
    {
        if (node._referenceAngle == 45)
        {
            continue;
        }
        ++created;
        ++types.at(node.getCellType());
        EXPECT_EQ(4, node._color);
        EXPECT_FALSE(node._constructor);
        auto const& network = node._neuralNetwork;
        auto defaultNetwork = network == NeuralNetGenomeDesc();
        defaultNetworks += defaultNetwork;
        for (auto const& weight : network._weights)
        {
            EXPECT_GE(weight.getValue(), -2);
            EXPECT_LE(weight.getValue(), 2);
            randomWeights += !defaultNetwork && weight.rawValue != 0;
        }
        for (auto bias : network._biases)
        {
            EXPECT_GE(bias, -2);
            EXPECT_LE(bias, 2);
        }
        for (auto weight : network._connectionWeights)
        {
            EXPECT_GE(weight, Const::ConnectionWeight_Min);
            EXPECT_LE(weight, Const::ConnectionWeight_Max);
        }
        if (auto memory = std::get_if<MemoryGenomeDesc>(&node._cellType))
        {
            nonemptyMemory += !memory->_signalEntries.empty();
        }
        if (defaultNetwork)
        {
            std::visit(
                [&](auto const& cell)
                {
                    auto defaults = std::decay_t<decltype(cell)>();
                    if constexpr (requires { cell._mode; })
                    {
                        if constexpr (requires { cell._mode.index(); })
                        {
                            defaults._mode = std::visit([](auto const& mode) -> decltype(cell._mode) { return std::decay_t<decltype(mode)>(); }, cell._mode);
                        }
                        else
                        {
                            defaults._mode = cell._mode;
                        }
                    }
                    EXPECT_EQ(CellTypeGenomeDesc(defaults), node._cellType);
                },
                node._cellType);
        }
    }
    EXPECT_GE(created, 503);
    EXPECT_LE(created, 513);
    EXPECT_GT(defaultNetworks, created * 0.35);
    EXPECT_LT(defaultNetworks, created * 0.65);
    EXPECT_GT(randomWeights, (created - defaultNetworks) * 6);
    EXPECT_LT(randomWeights, (created - defaultNetworks) * 20);
    EXPECT_GT(nonemptyMemory, 0);
    EXPECT_EQ(0, types.at(CellType_Void));
    for (size_t type = 0; type < types.size(); ++type)
    {
        if (type != CellType_Void)
        {
            EXPECT_GT(types.at(type), 0);
        }
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, extendedGenesSendFeedbackToBuildersAndConcatenatedCopies)
{
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto input = rootScene({NodeDesc()});
        auto& genome = input._genomes.at(0);
        genome._genes = {GeneDesc()};
        for (int i = 1; i <= 512; ++i)
        {
            genome._genes.front()._nodes.push_back(NodeDesc().referenceAngle(45).constructor(
                ConstructorGenomeDesc().geneIndex(i).separation(variant != 0).numConcatenations(variant == 2 ? 2 : 1)));
            genome._genes.push_back(GeneDesc().nodes({NodeDesc().referenceAngle(45)}));
        }
        genome._mutationRates._extendGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& genes = output._genomes.at(1)._genes;
        ASSERT_EQ(513, genes.size());
        size_t appended = 0;
        size_t builderFeedback = 0;
        size_t concatenationFeedback = 0;
        for (auto const& builder : genes.front()._nodes)
        {
            if (!builder._constructor)
            {
                continue;
            }
            auto const& gene = genes.at(builder._constructor->_geneIndex);
            ASSERT_EQ(2, gene._nodes.size());
            auto newLast = gene._nodes.front()._referenceAngle == 45;
            auto branchWeight = builder._neuralNetwork._connectionWeights.at(2);
            if (!newLast || variant != 0)
            {
                EXPECT_FLOAT_EQ(0, branchWeight);
            }
            if (newLast)
            {
                ++appended;
                builderFeedback += branchWeight != 0;
                auto nextCopyWeight = gene._nodes.front()._neuralNetwork._connectionWeights.at(1);
                concatenationFeedback += nextCopyWeight != 0;
                if (variant != 2)
                {
                    EXPECT_FLOAT_EQ(0, nextCopyWeight);
                }
            }
        }
        EXPECT_GT(appended, 180);
        if (variant == 0)
        {
            EXPECT_GT(builderFeedback, appended * 0.3);
            EXPECT_LT(builderFeedback, appended * 0.7);
        }
        if (variant == 2)
        {
            EXPECT_GT(concatenationFeedback, appended * 0.3);
            EXPECT_LT(concatenationFeedback, appended * 0.7);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, growthRespectsTheNodeCapWithoutTruncatingOversizedInputGenes)
{
    for (UInt count : {GENOME_MAX_MUTATED_NODES - 1u, GENOME_MAX_MUTATED_NODES + 1u})
    {
        auto input = rootScene(std::vector<NodeDesc>(count, NodeDesc().referenceAngle(45)));
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        input._genomes.at(0)._mutationRates._extendGeneMutation._geneProbability = 1;
        input._genomes.at(0)._mutationRates._addNodeMutation._nodeProbability = 1;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(std::max(count, UInt(GENOME_MAX_MUTATED_NODES)), output._genomes.at(1)._genes.at(0)._nodes.size());
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, growthAndRemovalsRunInCudaOrderAndCountAllChanges)
{
    auto input = rootScene(std::vector<NodeDesc>(3));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._extendGeneMutation._geneProbability = 1;
    rates._addNodeMutation._nodeProbability = 1;
    rates._trimGeneMutation._geneProbability = 1;
    rates._deleteNodeMutation._nodeProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(1, output._genomes.at(1)._genes.at(0)._nodes.size());
    EXPECT_FLOAT_EQ(14, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, extendingAnEmptyReferencedGeneUsesTheGenomesExistingColor)
{
    auto input = rootScene({NodeDesc().color(7).constructor(ConstructorGenomeDesc().geneIndex(1))});
    input._genomes.at(0)._genes.at(1)._nodes.clear();
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._extendGeneMutation._geneProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.at(1)._genes.size());
    auto const& nodes = output._genomes.at(1)._genes.at(1)._nodes;
    ASSERT_EQ(1, nodes.size());
    EXPECT_EQ(7, nodes.at(0)._color);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, sectionMutationsPreserveMemoryAndNeuralPayloadsAcrossGenes)
{
    std::vector<NodeDesc> originals;
    for (int i = 0; i < 5; ++i)
    {
        auto node = NodeDesc().referenceAngle(10 + i).color(i).cellType(
            MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({float(i) / 8, -0.5f, 0, 0, 0, 0, 0, 0})}));
        node._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, float(i) / 4).connectionWeight(2, -0.375f);
        originals.push_back(node);
    }
    for (bool move : {false, true})
    {
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
        input._genomes.at(0)._genes.at(1)._nodes = originals;
        auto& rates = input._genomes.at(0)._mutationRates;
        rates._copyNodeSectionMutation._geneProbability = move ? 0 : 1;
        rates._moveNodeSectionMutation._geneProbability = move ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto original = input._genomes.at(0);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(0));
        auto const& genome = output._genomes.at(1);
        ASSERT_EQ(2, genome._genes.size());
        size_t count = 0;
        std::array<size_t, 5> seen{};
        for (auto const& gene : genome._genes)
        {
            EXPECT_FALSE(gene._nodes.empty());
            count += gene._nodes.size();
            for (auto const& node : gene._nodes)
            {
                if (node._referenceAngle >= 10)
                {
                    auto index = size_t(node._referenceAngle - 10);
                    ASSERT_LT(index, originals.size());
                    EXPECT_EQ(originals.at(index), node);
                    ++seen.at(index);
                }
            }
        }
        for (auto occurrences : seen)
        {
            if (move)
            {
                EXPECT_EQ(1, occurrences);
            }
            else
            {
                EXPECT_GE(occurrences, 1);
            }
        }
        if (move)
        {
            EXPECT_EQ(6, count);
            EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0);
            EXPECT_LT(physics.getCreatureStates().at(0).accumulatedMutations, 1);
        }
        else
        {
            EXPECT_GT(count, 6);
            EXPECT_LE(count, 12);
            EXPECT_NEAR(float(count - 6) / count, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        }
        auto entries = physics.getGenomeEntries();
        auto state = physics.getGenomeStates().at(1);
        auto templates = physics.getGenomeNodes();
        std::vector<UInt> starts;
        for (UInt i = 0; i < state.nodeCount; ++i)
        {
            auto const& node = templates.at(state.nodeStart + i);
            if (node.signal.type == SIGNAL_MEMORY_CELL)
            {
                EXPECT_LE(std::uint64_t(node.signal.entryStart) + MEMORY_ENTRY_LIMIT, entries.size());
                starts.push_back(node.signal.entryStart);
            }
        }
        std::ranges::sort(starts);
        EXPECT_EQ(starts.end(), std::unique(starts.begin(), starts.end()));
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, sectionMutationsPreserveOrderOrConserveNodesInASingleGene)
{
    std::vector<NodeDesc> originals;
    for (int i = 0; i < 5; ++i)
    {
        originals.push_back(NodeDesc().referenceAngle(10 + i).color(i));
    }
    for (bool move : {false, true})
    {
        auto input = rootScene(originals);
        input._genomes.at(0)._genes.resize(1);
        auto& rates = input._genomes.at(0)._mutationRates;
        rates._copyNodeSectionMutation._geneProbability = move ? 0 : 1;
        rates._moveNodeSectionMutation._geneProbability = move ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1)._genes.at(0)._nodes;
        for (auto const& node : actual)
        {
            EXPECT_NE(originals.end(), std::ranges::find(originals, node));
        }
        if (move)
        {
            EXPECT_EQ(5, actual.size());
            for (auto const& node : originals)
            {
                EXPECT_EQ(1, std::ranges::count(actual, node));
            }
        }
        else
        {
            ASSERT_GT(actual.size(), 5);
            EXPECT_LE(actual.size(), 10);
            auto next = actual.begin();
            for (auto const& node : originals)
            {
                next = std::find(next, actual.end(), node);
                ASSERT_NE(actual.end(), next);
                ++next;
            }
            EXPECT_NEAR(float(actual.size() - 5) / actual.size(), physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, sectionMutationsRejectIncomingSectionsAtTheCapWithoutLosingSourceNodes)
{
    for (UInt count : {UInt(GENOME_MAX_MUTATED_NODES), GENOME_MAX_MUTATED_NODES + 1u})
    {
        auto input = rootScene(std::vector<NodeDesc>(count, NodeDesc().referenceAngle(45)));
        input._genomes.at(0)._genes.resize(1);
        auto original = input._genomes.at(0)._genes.at(0);
        input._genomes.at(0)._mutationRates._copyNodeSectionMutation._geneProbability = 1;
        input._genomes.at(0)._mutationRates._moveNodeSectionMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(1)._genes.at(0));
        EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
    }
}

TEST(MetalConstructorBirthTests, sectionMutationsRestoreExposedVoidsToDefaultNonVoidTypes)
{
    size_t repaired = 0;
    for (UInt seed = 0; seed < 24; ++seed)
    {
        auto input = rootScene(
            {NodeDesc().referenceAngle(10),
             NodeDesc().referenceAngle(20).cellType(VoidGenomeDesc()),
             NodeDesc().referenceAngle(30).cellType(VoidGenomeDesc()),
             NodeDesc().referenceAngle(40)});
        input._genomes.at(0)._genes.resize(1);
        input._genomes.at(0)._mutationRates._copyNodeSectionMutation._geneProbability = 1;
        input._genomes.at(0)._mutationRates._moveNodeSectionMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto config = allocationSettings();
        config.randomSeed = seed;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
        ASSERT_FALSE(nodes.empty());
        // Graph cleanup may void a disconnected prefix of the retained root.
        EXPECT_NE(CellType_Void, nodes.back().getCellType());
        for (auto const& node : nodes)
        {
            if ((node._referenceAngle == 20 || node._referenceAngle == 30) && node.getCellType() != CellType_Void)
            {
                ++repaired;
                EXPECT_EQ(defaultGenomeCellType(UInt(node.getCellType())), node._cellType);
            }
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
    EXPECT_GT(repaired, 0);
}

TEST(MetalConstructorBirthTests, sectionMutationsAllocateForPriorGrowthAndUseTheFinalStructuralCount)
{
    auto input = rootScene(std::vector<NodeDesc>(3, NodeDesc().referenceAngle(45)));
    input._genomes.at(0)._genes.resize(1);
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._extendGeneMutation._geneProbability = 1;
    rates._addNodeMutation._nodeProbability = 1;
    rates._copyNodeSectionMutation._geneProbability = 1;
    rates._moveNodeSectionMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    EXPECT_GT(nodes.size(), 9);
    EXPECT_LE(nodes.size(), 18);
    EXPECT_GE(std::ranges::count(nodes, 45.0f, &NodeDesc::_referenceAngle), 3);
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, float(nodes.size() - 3) / nodes.size());
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, sectionScratchIsReusedSafelyAcrossSimultaneousParents)
{
    ContentDesc input;
    for (int i = 0; i < 8; ++i)
    {
        auto node = NodeDesc().color(i).referenceAngle(10 + i).cellType(
            MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({float(i) / 8, -0.5f, 0, 0, 0, 0, 0, 0})}));
        auto genome = GenomeDesc().id(1000 + i).genes({GeneDesc().nodes(std::vector<NodeDesc>(3 + i, node))});
        auto& rates = genome._mutationRates;
        rates._extendGeneMutation._geneProbability = 1;
        rates._addNodeMutation._nodeProbability = 1;
        rates._copyNodeSectionMutation._geneProbability = 1;
        rates._moveNodeSectionMutation._geneProbability = 1;
        auto position = RealVector2D{16 + float(i % 4) * 25, 16 + float(i / 4) * 40};
        auto host =
            ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).type(CellDesc()
                                                                           .usableEnergy(1000)
                                                                           .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                           .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0}));
        auto anchor = ObjectDesc().id(2 * i + 2).pos({position.x - 1, position.y}).stiffness(0).type(CellDesc());
        input.addCreature({host, anchor}, CreatureDesc().id(2000 + i).mutationState(MutationState_NotMutated), genome);
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(16, output._genomes.size());
    for (int i = 0; i < 8; ++i)
    {
        auto creature = std::ranges::find(output._creatures, uint64_t(2000 + i), &CreatureDesc::_id);
        ASSERT_NE(output._creatures.end(), creature);
        auto genome = std::ranges::find(output._genomes, creature->_genomeId, &GenomeDesc::_id);
        ASSERT_NE(output._genomes.end(), genome);
        ASSERT_EQ(1, genome->_genes.size());
        auto const& nodes = genome->_genes.at(0)._nodes;
        EXPECT_GT(nodes.size(), 2 * (3 + i) + 3);
        EXPECT_LE(nodes.size(), 4 * (3 + i) + 6);
        EXPECT_GE(std::ranges::count(nodes, float(10 + i), &NodeDesc::_referenceAngle), 3 + i);
        for (auto const& node : nodes)
        {
            EXPECT_EQ(i, node._color);
            if (node._referenceAngle == 10 + i)
            {
                ASSERT_EQ(CellType_Memory, node.getCellType());
                auto const& memory = std::get<MemoryGenomeDesc>(node._cellType);
                ASSERT_EQ(1, memory._signalEntries.size());
                EXPECT_FLOAT_EQ(float(i) / 8, memory._signalEntries.at(0)._channels.at(0));
            }
        }
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, sectionMutationsCaptureAllSourcesBeforeRebuildingTargets)
{
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto input = rootScene({NodeDesc()});
        auto& genome = input._genomes.at(0);
        genome._genes.clear();
        std::vector<NodeDesc> originals;
        for (int i = 0; i < 64; ++i)
        {
            auto node = NodeDesc().referenceAngle(10 + i).color(i % 10).cellType(
                MemoryGenomeDesc()
                    .mode(SignalStorageGenomeDesc())
                    .signalEntries({SignalEntryGenomeDesc().channels({float(i) / 128, -0.5f, 0, 0, 0, 0, 0, 0})}));
            originals.push_back(node);
            if (i < 63)
            {
                node._constructor = ConstructorGenomeDesc().geneIndex(i + 1);
            }
            genome._genes.push_back(GeneDesc().nodes(std::vector<NodeDesc>(3, node)));
        }
        genome._mutationRates._copyNodeSectionMutation._geneProbability = variant != 1 ? 1 : 0;
        genome._mutationRates._moveNodeSectionMutation._geneProbability = variant != 0 ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1);
        ASSERT_EQ(64, actual._genes.size());
        std::array<size_t, 64> counts{};
        size_t total = 0;
        for (auto const& gene : actual._genes)
        {
            EXPECT_FALSE(gene._nodes.empty());
            total += gene._nodes.size();
            for (auto node : gene._nodes)
            {
                auto index = size_t(node._referenceAngle - 10);
                ASSERT_LT(index, originals.size());
                ++counts.at(index);
                node._constructor.reset();
                EXPECT_EQ(originals.at(index), node);
            }
        }
        for (auto count : counts)
        {
            EXPECT_GE(count, 3);
            EXPECT_LE(count, variant == 1 ? 3 : 6);
        }
        if (variant == 1)
        {
            EXPECT_EQ(192, total);
        }
        else
        {
            EXPECT_GE(total, 256);
            EXPECT_LE(total, 384);
        }
        if (variant == 0)
        {
            EXPECT_NEAR(float(total - 192) / total, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, rolloutUsesCommonFiniteConcatenationsAndPreservesMemoryAndInfiniteBuilders)
{
    auto first = NodeDesc().color(2).referenceAngle(10).cellType(
        MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})}));
    first._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.25f).connectionWeight(2, -0.5f);
    std::vector<NodeDesc> built{first, NodeDesc().color(3).referenceAngle(20), NodeDesc().color(4).referenceAngle(30)};
    auto input = rootScene(
        {NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(4)),
         NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(6)),
         NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(std::numeric_limits<int>::max()))});
    input._genomes.at(0)._genes.at(1)._nodes = built;
    input._genomes.at(0)._mutationRates._rollOutGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto original = input._genomes.at(0);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(original, output._genomes.at(0));
    auto expected = original._genes;
    expected.at(0)._nodes.at(0)._constructor->_numConcatenations = 2;
    expected.at(0)._nodes.at(1)._constructor->_numConcatenations = 3;
    expected.at(1)._nodes = built;
    expected.at(1)._nodes.insert(expected.at(1)._nodes.end(), built.begin(), built.end());
    expected.at(1)._nodes.at(0)._restartConstruction = true;
    expected.at(1)._nodes.at(3)._restartConstruction = true;
    EXPECT_EQ(expected, output._genomes.at(1)._genes);
    EXPECT_NEAR(1.0f / 3, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
    auto state = physics.getGenomeStates().at(1);
    auto nodes = physics.getGenomeNodes();
    EXPECT_NE(nodes.at(state.nodeStart + 3).signal.entryStart, nodes.at(state.nodeStart + 6).signal.entryStart);
    EXPECT_EQ(2 * MEMORY_ENTRY_LIMIT, state.entryCount);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, rolloutUpdatesSelfBuildingConstructorsBeforeCopyingTheirNodes)
{
    auto input = rootScene({NodeDesc().color(2), NodeDesc().color(3).constructor(ConstructorGenomeDesc().geneIndex(0).separation(true).numConcatenations(3))});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._rollOutGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(6, nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
    {
        EXPECT_EQ(i % 2 == 0, nodes.at(i)._restartConstruction);
        if (i % 2 != 0)
        {
            ASSERT_TRUE(nodes.at(i)._constructor);
            EXPECT_EQ(1, nodes.at(i)._constructor->_numConcatenations);
            EXPECT_EQ(0, nodes.at(i)._constructor->_geneIndex);
        }
    }
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    for (UInt i = 1; i < 6; i += 2)
    {
        EXPECT_EQ(1, templates.at(state.nodeStart + i).cell.constructorNumConcatenations);
        EXPECT_EQ(6, templates.at(state.nodeStart + i).cell.constructorNodeCount);
    }
    EXPECT_NEAR(2.0f / 3, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, compactionKeepsTheFirstPrefixWithoutRequiringIdenticalCopies)
{
    auto input = rootScene(
        {NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(2)),
         NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(std::numeric_limits<int>::max()))});
    auto& genome = input._genomes.at(0);
    genome._genes.at(1)._nodes.clear();
    for (int i = 0; i < 6; ++i)
    {
        genome._genes.at(1)._nodes.push_back(NodeDesc().color(i).referenceAngle(float(i) * 10).restartConstruction(i == 2));
    }
    genome._mutationRates._compactGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto expected = genome._genes;
    expected.at(0)._nodes.at(0)._constructor->_numConcatenations = 6;
    expected.at(1)._nodes.resize(2);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(expected, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, rolloutAndCompactionRestoreGenesAndCountBothOperations)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(3))});
    auto& genome = input._genomes.at(0);
    genome._genes.at(1)._nodes = {NodeDesc().color(2).restartConstruction(true), NodeDesc().color(3), NodeDesc().color(4)};
    genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
    genome._mutationRates._compactGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto expected = genome._genes;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(expected, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(3, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, repetitionGuardsPreserveInjectedOversizedInfiniteAndNondivisibleGenes)
{
    for (UInt variant = 0; variant < 8; ++variant)
    {
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(3))});
        auto& genome = input._genomes.at(0);
        genome._genes.at(1)._nodes = {NodeDesc(), NodeDesc().restartConstruction(true)};
        auto& rates = genome._mutationRates;
        rates._rollOutGeneMutation._geneProbability = variant < 2 || variant == 5 || variant == 7 ? 1 : 0;
        rates._compactGeneMutation._geneProbability = variant == 0 || (variant >= 2 && variant <= 4) ? 1 : 0;
        if (variant == 0)
        {
            genome._genes.at(0)._nodes.push_back(NodeDesc().cellType(InjectorGenomeDesc().geneIndex(1)));
        }
        else if (variant == 1 || variant == 7)
        {
            genome._genes.at(0)._nodes.at(0)._constructor->_numConcatenations = 2;
            genome._genes.at(1)._nodes = std::vector<NodeDesc>(variant == 1 ? 1001 : 2001, NodeDesc());
        }
        else if (variant == 2)
        {
            genome._genes.at(0)._nodes.at(0)._constructor->_numConcatenations = 51;
        }
        else if (variant == 3)
        {
            genome._genes.at(1)._nodes = std::vector<NodeDesc>(5, NodeDesc());
            genome._genes.at(1)._nodes.at(2)._restartConstruction = true;
        }
        else if (variant == 4)
        {
            genome._genes.at(1)._nodes = {NodeDesc().restartConstruction(true), NodeDesc(), NodeDesc()};
        }
        else if (variant == 5)
        {
            genome._genes.at(0)._nodes.at(0)._constructor->_numConcatenations = std::numeric_limits<int>::max();
        }
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(expected, output._genomes.at(1)._genes);
        EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, compactionUsesReferencesRemainingAfterEarlierGenesAreShortened)
{
    for (bool injector : {false, true})
    {
        auto discarded = injector ? NodeDesc().cellType(InjectorGenomeDesc().geneIndex(2))
                                  : NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2).numConcatenations(100));
        discarded._restartConstruction = true;
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1)), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2))});
        auto& genome = input._genomes.at(0);
        genome._genes.at(1)._nodes = {NodeDesc().color(3), discarded};
        genome._genes.push_back(GeneDesc().nodes({NodeDesc().color(4), NodeDesc().restartConstruction(true)}));
        genome._mutationRates._compactGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes;
        expected.at(0)._nodes.at(0)._constructor->_numConcatenations = 2;
        expected.at(0)._nodes.at(1)._constructor->_numConcatenations = 2;
        expected.at(1)._nodes.resize(1);
        expected.at(2)._nodes.resize(1);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(expected, output._genomes.at(1)._genes);
        EXPECT_FLOAT_EQ(0.5f, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, compactionRestoresANewVoidBoundaryAndAllocatesItsDefaultStorage)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
    auto& genome = input._genomes.at(0);
    genome._genes.at(1)._nodes = {NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc().restartConstruction(true), NodeDesc()};
    genome._mutationRates._compactGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1);
    ASSERT_EQ(2, actual._genes.size());
    ASSERT_EQ(2, actual._genes.at(1)._nodes.size());
    auto const& restored = actual._genes.at(1)._nodes.back();
    EXPECT_NE(CellType_Void, restored.getCellType());
    EXPECT_EQ(defaultGenomeCellType(UInt(restored.getCellType())), restored._cellType);
    EXPECT_EQ(2, actual._genes.at(0)._nodes.at(0)._constructor->_numConcatenations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, rolloutCapacityIncludesEarlierConstructorValueChangesAndNewConstructors)
{
    for (bool newlyCreated : {false, true})
    {
        auto node = NodeDesc().color(3).referenceAngle(45).cellType(
            MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})}));
        if (!newlyCreated)
        {
            node._constructor = ConstructorGenomeDesc().geneIndex(0).numConcatenations(2);
        }
        auto input = rootScene({node});
        auto& genome = input._genomes.at(0);
        genome._genes.resize(1);
        auto& rates = genome._mutationRates;
        if (newlyCreated)
        {
            rates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).constructorToggleProbability(1);
        }
        rates._constructorMutations.at(1) = ConstructorMutationDesc().nodeProbability(1).valueChangeSigma(1);
        rates._rollOutGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1)._genes.at(0)._nodes;
        ASSERT_GE(actual.size(), 1);
        EXPECT_LE(actual.size(), 100);
        for (auto const& value : actual)
        {
            EXPECT_EQ(node._cellType, value._cellType);
            ASSERT_TRUE(value._constructor);
            EXPECT_EQ(1, value._constructor->_numConcatenations);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, rolloutCapacityIncludesRetargetedConstructors)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0).numConcatenations(4))});
    auto& genome = input._genomes.at(0);
    genome._genes.at(1)._nodes = {NodeDesc().color(4)};
    genome._mutationRates._constructorMutations.at(0) = ConstructorMutationDesc().nodeProbability(1).enumChangeProbability(1);
    genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genes = output._genomes.at(1)._genes;
    ASSERT_EQ(2, genes.size());
    ASSERT_EQ(4, genes.at(1)._nodes.size());
    ASSERT_TRUE(genes.at(0)._nodes.at(0)._constructor);
    EXPECT_EQ(1, genes.at(0)._nodes.at(0)._constructor->_geneIndex);
    EXPECT_EQ(1, genes.at(0)._nodes.at(0)._constructor->_numConcatenations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, rolloutReservesMemoryCopiesEvenWhenEarlierNodeCapacityAlreadyCoversTheGrowth)
{
    auto input = rootScene(std::vector<NodeDesc>(1999, NodeDesc()));
    auto& genome = input._genomes.at(0);
    genome._genes.at(0)._nodes.at(0)._constructor = ConstructorGenomeDesc().geneIndex(1).numConcatenations(1000);
    genome._genes.at(1)._nodes = {NodeDesc().cellType(
        MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})}))};
    genome._mutationRates._copyNodeSectionMutation._geneProbability = 1e-12f;
    genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(2, actual.size());
    EXPECT_EQ(1999, actual.at(0)._nodes.size());
    ASSERT_EQ(1000, actual.at(1)._nodes.size());
    auto expected = genome._genes.at(1)._nodes.front();
    expected._restartConstruction = true;
    for (auto const& node : actual.at(1)._nodes)
    {
        EXPECT_EQ(expected, node);
    }
    EXPECT_EQ(1000 * MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, sectionCopyRolloutAndCompactionUseTheFinalMutationDenominator)
{
    auto node =
        NodeDesc()
            .color(3)
            .referenceAngle(45)
            .constructor(ConstructorGenomeDesc().geneIndex(0).numConcatenations(2).separation(true))
            .cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, 0, 0, 0, 0, 0, 0, 0})}));
    auto input = rootScene({node});
    auto& genome = input._genomes.at(0);
    genome._genes.resize(1);
    genome._mutationRates._copyNodeSectionMutation._geneProbability = 1;
    genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
    genome._mutationRates._compactGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(2, actual.size());
    auto first = node;
    first._restartConstruction = true;
    EXPECT_EQ(first, actual.at(0));
    EXPECT_EQ(node, actual.at(1));
    EXPECT_FLOAT_EQ(2.5f, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_EQ(2 * MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, rolloutHandlesAThousandSmallGenesWithBoundedGrowth)
{
    auto input = rootScene({NodeDesc()});
    auto& genome = input._genomes.at(0);
    genome._genes.clear();
    for (int i = 0; i < 1000; ++i)
    {
        auto node = NodeDesc().color(i % 10);
        if (i < 999)
        {
            node._constructor = ConstructorGenomeDesc().geneIndex(i + 1).numConcatenations(2);
        }
        genome._genes.push_back(GeneDesc().nodes({node}));
    }
    genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(1000, actual.size());
    for (size_t i = 0; i < actual.size(); ++i)
    {
        ASSERT_EQ(i == 0 ? 1 : 2, actual.at(i)._nodes.size());
        for (auto const& node : actual.at(i)._nodes)
        {
            EXPECT_EQ(i % 10, node._color);
            EXPECT_EQ(i != 0, node._restartConstruction);
            if (i < 999)
            {
                ASSERT_TRUE(node._constructor);
                EXPECT_EQ(i + 1, node._constructor->_geneIndex);
                EXPECT_EQ(1, node._constructor->_numConcatenations);
            }
        }
    }
    EXPECT_EQ(1999, physics.getGenomeStates().at(1).nodeCount);
    EXPECT_NEAR(999.0f / 1999, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, deletingAllGenesKeepsTheRootRemapsReferencesAndPreservesExistingBodyIndices)
{
    for (bool swap : {false, true})
    {
        auto memory =
            NodeDesc()
                .referenceAngle(45)
                .constructor(ConstructorGenomeDesc().geneIndex(1))
                .cellType(
                    MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})}));
        auto input = rootScene({memory, NodeDesc().cellType(InjectorGenomeDesc().geneIndex(2)), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0))});
        auto& genome = input._genomes.at(0);
        genome._genes.at(0)._name = "Root";
        genome._genes.push_back(GeneDesc().name("Removed").nodes({NodeDesc()}));
        genome._mutationRates._deleteGeneMutation._geneProbability = 1;
        genome._mutationRates._swapGeneMutation._geneProbability = swap ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes.at(0);
        expected._nodes.at(0)._constructor.reset();
        std::get<InjectorGenomeDesc>(expected._nodes.at(1)._cellType)._geneIndex = 0;
        for (auto& object : input._objects)
        {
            object.getCellRef()._geneIndex = 2;
            object.getCellRef()._nodeIndex = 7;
        }
        auto original = genome;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(original, output._genomes.at(0));
        ASSERT_EQ(2, output._genomes.size());
        ASSERT_EQ(1, output._genomes.at(1)._genes.size());
        EXPECT_EQ(expected, output._genomes.at(1)._genes.at(0));
        EXPECT_NEAR(4.0f / 3, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        EXPECT_EQ(MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
        for (auto const& object : input._objects)
        {
            auto actual = std::ranges::find(output._objects, object._id, &ObjectDesc::_id);
            ASSERT_NE(output._objects.end(), actual);
            EXPECT_EQ(2, actual->getCellRef()._geneIndex);
            EXPECT_EQ(7, actual->getCellRef()._nodeIndex);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, swappingGenesMovesTheirNamesAndPayloadsWithoutRetargetingReferences)
{
    auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})});
    auto input = rootScene(
        {NodeDesc().color(2).constructor(ConstructorGenomeDesc().geneIndex(1)),
         NodeDesc().cellType(InjectorGenomeDesc().geneIndex(0)),
         NodeDesc().cellType(memory)});
    auto& genome = input._genomes.at(0);
    genome._genes.at(0)._name = "Alpha";
    genome._genes.at(0)._shape = ConstructorShape_Triangle;
    genome._genes.at(1)._name = "Beta";
    genome._genes.at(1)._shape = ConstructorShape_Rectangle;
    genome._genes.at(1)._nodes.at(0)._color = 3;
    genome._genes.at(1)._nodes.push_back(NodeDesc().color(4).referenceAngle(35));
    genome._genes.at(1)._nodes.back()._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.25f);
    genome._mutationRates._swapGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto original = genome;
    auto expected = std::vector<GeneDesc>{genome._genes.at(1), genome._genes.at(0)};
    expected.at(1)._nodes.at(0)._constructor.reset();
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(original, output._genomes.at(0));
    EXPECT_EQ(expected, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
    auto state = physics.getGenomeStates().at(1);
    auto nodes = physics.getGenomeNodes();
    EXPECT_NE(nodes.at(state.nodeStart + 2).signal.entryStart, nodes.at(state.nodeStart + 6).signal.entryStart);
    EXPECT_EQ(2 * MEMORY_ENTRY_LIMIT, state.entryCount);
    MetalPhysics reloaded(allocationSettings());
    upload(reloaded, MetalSceneConverter::toBuffers(output));
    EXPECT_EQ(output._genomes, readback(output, reloaded)._genomes);
}

TEST(MetalConstructorBirthTests, partialGeneDeletionAndSwappingUseDistinctReferenceMappings)
{
    bool deletedRoot = false;
    bool sawSwap = false;
    for (bool swap : {false, true})
    {
        for (UInt seed = 0; seed < 8; ++seed)
        {
            auto input = connectedGeneOrderScene(8);
            auto& genome = input._genomes.at(0);
            genome._mutationRates._deleteGeneMutation._geneProbability = 0.5f;
            genome._mutationRates._swapGeneMutation._geneProbability = swap ? 1 : 0;
            auto originals = genome._genes;
            auto config = allocationSettings();
            config.randomSeed = seed;
            MetalPhysics physics(config);
            upload(physics, MetalSceneConverter::toBuffers(input));
            physics.step();
            auto output = readback(input, physics);
            auto const& actual = output._genomes.at(1)._genes;
            ASSERT_FALSE(actual.empty());
            std::vector<UInt> origins;
            for (auto const& gene : actual)
            {
                origins.push_back(UInt(std::stoi(gene._name.substr(5))));
            }
            auto survivors = origins;
            std::ranges::sort(survivors);
            ASSERT_EQ(survivors.end(), std::unique(survivors.begin(), survivors.end()));
            deletedRoot |= survivors.front() != 0;
            sawSwap |= origins != survivors;
            std::vector<int> mapping(originals.size(), -1);
            for (size_t i = 0; i < survivors.size(); ++i)
            {
                ASSERT_LT(survivors.at(i), originals.size());
                mapping.at(survivors.at(i)) = int(i);
            }
            float cost = 0;
            for (size_t i = 0; i < originals.size(); ++i)
            {
                if (mapping.at(i) < 0)
                {
                    cost += float(originals.at(i)._nodes.size());
                }
            }
            size_t nodes = 0;
            for (size_t i = 0; i < actual.size(); ++i)
            {
                auto partner = size_t(mapping.at(origins.at(i)));
                EXPECT_EQ(survivors.at(i), origins.at(partner));
                if (origins.at(i) != survivors.at(i))
                {
                    cost += float(originals.at(survivors.at(i))._nodes.size());
                }
                auto expected = originals.at(origins.at(i));
                auto retained = actual.at(i);
                ASSERT_EQ(expected._nodes.size(), retained._nodes.size());
                nodes += retained._nodes.size();
                for (size_t j = 0; j < retained._nodes.size(); ++j)
                {
                    expected._nodes.at(j)._constructor.reset();
                    retained._nodes.at(j)._constructor.reset();
                    if (auto injector = std::get_if<InjectorGenomeDesc>(&expected._nodes.at(j)._cellType))
                    {
                        auto mapped = mapping.at(injector->_geneIndex);
                        injector->_geneIndex = mapped < 0 ? 0 : mapped;
                    }
                }
                EXPECT_EQ(expected, retained);
            }
            for (size_t i = 0; i < originals.size(); ++i)
            {
                auto const& constructor = actual.front()._nodes.at(i)._constructor;
                if (mapping.at(i) < 0)
                {
                    EXPECT_FALSE(constructor);
                }
                else
                {
                    ASSERT_TRUE(constructor);
                    EXPECT_EQ(mapping.at(i), constructor->_geneIndex);
                }
            }
            EXPECT_NEAR(cost / nodes, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
            EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
        }
    }
    EXPECT_TRUE(deletedRoot);
    EXPECT_TRUE(sawSwap);
}

TEST(MetalConstructorBirthTests, geneSwappingProducesDisjointExchangesWithoutLosingGenesOrMemory)
{
    auto input = connectedGeneOrderScene(64);
    input._genomes.at(0)._mutationRates._swapGeneMutation._geneProbability = 1;
    auto originals = input._genomes.at(0)._genes;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(64, actual.size());
    std::vector<size_t> origins;
    for (auto const& gene : actual)
    {
        origins.push_back(size_t(std::stoi(gene._name.substr(5))));
    }
    size_t cost = 0;
    size_t count = 0;
    for (size_t i = 0; i < actual.size(); ++i)
    {
        ASSERT_LT(origins.at(i), origins.size());
        EXPECT_EQ(i, origins.at(origins.at(i)));
        if (origins.at(i) != i)
        {
            cost += originals.at(i)._nodes.size();
        }
        auto expected = originals.at(origins.at(i));
        auto retained = actual.at(i);
        ASSERT_EQ(expected._nodes.size(), retained._nodes.size());
        count += retained._nodes.size();
        for (size_t j = 0; j < retained._nodes.size(); ++j)
        {
            expected._nodes.at(j)._constructor.reset();
            retained._nodes.at(j)._constructor.reset();
        }
        EXPECT_EQ(expected, retained);
    }
    EXPECT_GT(cost, 0);
    EXPECT_EQ(64 * MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
    EXPECT_NEAR(float(cost) / count, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, geneDeletionAndSwappingPreserveSingleGenesAndDisabledOperators)
{
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
        auto& genome = input._genomes.at(0);
        genome._genes.at(1)._nodes = {NodeDesc()};
        if (variant != 0)
        {
            genome._genes.resize(1);
            genome._genes.at(0)._nodes.at(0)._constructor->_geneIndex = 0;
            genome._mutationRates._swapGeneMutation._geneProbability = 1;
            genome._mutationRates._deleteGeneMutation._geneProbability = variant == 2 ? 1 : 0;
        }
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(expected, output._genomes.at(1)._genes);
        EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
    }
}

TEST(MetalConstructorBirthTests, geneOrderReadbackRejectsDuplicateAndUnauthorizedAncestryAtomically)
{
    auto input = connectedGeneOrderScene(3);
    input._genomes.at(0)._mutationRates._swapGeneMutation._geneProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto view = physics.getSceneView();
    auto original = input;
    auto states = physics.getGenomeStates();
    auto genes = physics.getGenomeGenes();
    auto start = states.at(1).geneStart;
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto changedGenes = genes;
        auto changedStates = states;
        if (variant == 0)
        {
            changedGenes.at(start + 1).ancestorGeneIndex = changedGenes.at(start).ancestorGeneIndex;
        }
        else if (variant == 1)
        {
            changedGenes.at(start).ancestorGeneIndex = 3;
        }
        else
        {
            changedStates.at(1).rates.structural[11] = 0;
            changedStates.at(1).activeMutations = activeMutationRates(changedStates.at(1).rates);
        }
        view.genomeGenes = changedGenes;
        view.genomeStates = changedStates;
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, physics.getEnergyIds(), true), std::invalid_argument);
        EXPECT_EQ(original, input);
    }
}

TEST(MetalConstructorBirthTests, geneOrderMutationsRunAfterRolloutAndReuseItsBoundedNodeStorage)
{
    for (bool remove : {false, true})
    {
        auto input = rootScene({NodeDesc()});
        auto& genome = input._genomes.at(0);
        genome._genes.clear();
        for (int i = 0; i < 2; ++i)
        {
            genome._genes.push_back(
                GeneDesc()
                    .name(i == 0 ? "Alpha" : "Beta")
                    .nodes(
                        {NodeDesc().color(2 + i).constructor(ConstructorGenomeDesc().geneIndex(0).numConcatenations(2)),
                         NodeDesc().color(2 + i).constructor(ConstructorGenomeDesc().geneIndex(1).numConcatenations(2)),
                         NodeDesc().color(2 + i).cellType(MemoryGenomeDesc()
                                                              .mode(SignalStorageGenomeDesc())
                                                              .signalEntries({SignalEntryGenomeDesc().channels({float(i) / 2, -0.5f, 0, 0, 0, 0, 0, 0})}))}));
        }
        genome._mutationRates._rollOutGeneMutation._geneProbability = 1;
        genome._mutationRates._deleteGeneMutation._geneProbability = remove ? 1 : 0;
        genome._mutationRates._swapGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes;
        for (auto& gene : expected)
        {
            for (auto& node : gene._nodes)
            {
                if (node._constructor)
                {
                    node._constructor->_numConcatenations = 1;
                }
            }
            auto copy = gene._nodes;
            gene._nodes.insert(gene._nodes.end(), copy.begin(), copy.end());
            gene._nodes.at(0)._restartConstruction = true;
            gene._nodes.at(3)._restartConstruction = true;
        }
        if (remove)
        {
            expected.resize(1);
            expected.at(0)._nodes.at(1)._constructor.reset();
            expected.at(0)._nodes.at(4)._constructor.reset();
        }
        else
        {
            std::swap(expected.at(0), expected.at(1));
            expected.at(1)._nodes.at(1)._constructor.reset();
            expected.at(1)._nodes.at(4)._constructor.reset();
        }
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        EXPECT_EQ(expected, output._genomes.at(1)._genes);
        EXPECT_FLOAT_EQ(remove ? 2 : 1.5f, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_EQ((remove ? 2 : 4) * MEMORY_ENTRY_LIMIT, physics.getGenomeStates().at(1).entryCount);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, geneOrderMutationsPreserveVoidNodesWithoutAddingBoundaryCorrections)
{
    for (bool swap : {false, true})
    {
        auto input = rootScene({NodeDesc().color(3).cellType(VoidGenomeDesc())});
        auto& genome = input._genomes.at(0);
        genome._genes.at(1)._nodes.at(0)._color = 4;
        genome._mutationRates._deleteGeneMutation._geneProbability = swap ? 0 : 1;
        genome._mutationRates._swapGeneMutation._geneProbability = swap ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto expected = genome._genes.at(swap ? 1 : 0);
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        ASSERT_EQ(1, output._genomes.at(1)._genes.size());
        EXPECT_EQ(expected, output._genomes.at(1)._genes.at(0));
        EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, addingAGeneUsesDefaultBuildersInheritedColorAndTheNextUnusedName)
{
    auto originalNode = NodeDesc().color(3).referenceAngle(45);
    originalNode._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.25f);
    auto input = rootScene({originalNode});
    auto& genome = input._genomes.at(0);
    genome._name = "Original genome";
    genome._genes.resize(1);
    genome._genes.at(0)._name = "Mutation_1";
    genome._mutationRates._addGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto original = genome;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(original, output._genomes.at(0));
    ASSERT_EQ(2, output._genomes.size());
    auto const& actual = output._genomes.at(1);
    EXPECT_EQ(original._name, actual._name);
    ASSERT_EQ(2, actual._genes.size());
    auto const& donor = actual._genes.at(0)._nodes.at(0);
    ASSERT_TRUE(donor._constructor);
    EXPECT_EQ(ConstructorGenomeDesc().geneIndex(1), donor._constructor);
    auto retained = donor;
    retained._constructor.reset();
    retained._neuralNetwork._connectionWeights.at(1) = originalNode._neuralNetwork._connectionWeights.at(1);
    retained._neuralNetwork._connectionWeights.at(2) = originalNode._neuralNetwork._connectionWeights.at(2);
    EXPECT_EQ(originalNode, retained);
    auto const& added = actual._genes.at(1);
    EXPECT_EQ("Mutation_2", added._name);
    EXPECT_EQ(ConstructorShape_Segment, added._shape);
    EXPECT_FLOAT_EQ(1, added._stiffness);
    EXPECT_FLOAT_EQ(1, added._connectionDistance);
    EXPECT_FALSE(added._homogeneousCellType);
    ASSERT_EQ(1, added._nodes.size());
    EXPECT_EQ(3, added._nodes.at(0)._color);
    EXPECT_FLOAT_EQ(0, added._nodes.at(0)._referenceAngle);
    EXPECT_FALSE(added._nodes.at(0)._restartConstruction);
    EXPECT_FALSE(added._nodes.at(0)._constructor);
    EXPECT_NE(CellType_Void, added._nodes.at(0).getCellType());
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, duplicatingAGeneCopiesItsNameAndMemoryWithoutSharingEntryStorage)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1)), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
    auto& genome = input._genomes.at(0);
    genome._genes.at(0)._name = "Root";
    auto memory = NodeDesc().color(4).referenceAngle(35).cellType(
        MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.375f, -0.5f, 0, 0, 0, 0, 0, 0})}));
    memory._neuralNetwork.weight(0, 1, NeuralNetWeight(-0.75f)).bias(0, 0.25f).connectionWeight(2, -0.5f);
    genome._genes.at(1) = GeneDesc().name("Leaf").shape(ConstructorShape_Triangle).stiffness(0.375f).connectionDistance(0.875f).nodes({memory});
    genome._mutationRates._duplicateGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto expected = genome._genes.at(1);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(3, actual.size());
    EXPECT_EQ(expected, actual.at(1));
    EXPECT_EQ(expected, actual.at(2));
    size_t originalReferences = 0;
    size_t duplicateReferences = 0;
    for (auto const& node : actual.at(0)._nodes)
    {
        ASSERT_TRUE(node._constructor);
        originalReferences += node._constructor->_geneIndex == 1;
        duplicateReferences += node._constructor->_geneIndex == 2;
    }
    EXPECT_EQ(1, originalReferences);
    EXPECT_EQ(1, duplicateReferences);
    auto state = physics.getGenomeStates().at(1);
    auto nodes = physics.getGenomeNodes();
    EXPECT_NE(nodes.at(state.nodeStart + 2).signal.entryStart, nodes.at(state.nodeStart + 3).signal.entryStart);
    EXPECT_EQ(2 * MEMORY_ENTRY_LIMIT, state.entryCount);
    EXPECT_FLOAT_EQ(0.25f, physics.getCreatureStates().at(0).accumulatedMutations);
    MetalPhysics reloaded(allocationSettings());
    upload(reloaded, MetalSceneConverter::toBuffers(output));
    EXPECT_EQ(output._genomes, readback(output, reloaded)._genomes);
}

TEST(MetalConstructorBirthTests, duplicatingAGeneTakesAllCopiesBeforeRedirectingReferences)
{
    auto input = rootScene(
        {NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0)),
         NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0)),
         NodeDesc().color(4).referenceAngle(35)});
    auto& genome = input._genomes.at(0);
    genome._genes.resize(1);
    genome._genes.at(0)._name = "Self";
    genome._mutationRates._duplicateGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto expected = genome._genes.at(0);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(2, actual.size());
    EXPECT_EQ(expected, actual.at(1));
    size_t redirected = 0;
    for (auto const& node : actual.at(0)._nodes)
    {
        redirected += node._constructor && node._constructor->_geneIndex == 1;
    }
    EXPECT_EQ(1, redirected);
    EXPECT_FLOAT_EQ(0.5f, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, addingGenesUsesEveryEligibleOriginalGeneAndSkipsExistingNumericNames)
{
    auto input = connectedGeneOrderScene(4);
    auto& genome = input._genomes.at(0);
    std::array<std::string, 4> names{"Mutation_1", "Mutation_3", "Mutation_0002", "Other"};
    size_t originalCount = 0;
    for (size_t i = 0; i < genome._genes.size(); ++i)
    {
        auto& gene = genome._genes.at(i);
        gene._name = names.at(i);
        auto constructors = std::vector<NodeDesc>(gene._nodes.begin(), gene._nodes.begin() + 4);
        gene._nodes.insert(gene._nodes.begin() + 4, constructors.begin(), constructors.end());
        originalCount += gene._nodes.size();
    }
    genome._mutationRates._addGeneMutation._geneProbability = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(8, actual.size());
    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(names.at(i), actual.at(i)._name);
        EXPECT_EQ("Mutation_" + std::to_string(i + 4), actual.at(i + 4)._name);
        ASSERT_EQ(1, actual.at(i + 4)._nodes.size());
        EXPECT_EQ(i, actual.at(i + 4)._nodes.at(0)._color);
        EXPECT_EQ(
            1, std::ranges::count_if(actual.at(i)._nodes, [&](auto const& node) { return node._constructor && node._constructor->_geneIndex == int(i + 4); }));
    }
    EXPECT_NEAR(8.0f / (originalCount + 4), physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, addingGenesRespectsEmptyVoidAndHomogeneousDonorRules)
{
    bool selectedRawVoid = false;
    for (UInt variant = 0; variant < 11; ++variant)
    {
        auto input = rootScene({NodeDesc().color(3).cellType(VoidGenomeDesc())});
        auto& genome = input._genomes.at(0);
        genome._genes.resize(1);
        if (variant == 1)
        {
            genome._genes.at(0)._nodes = {NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))};
            genome._genes.push_back(GeneDesc().name("Mutation_1"));
        }
        else if (variant >= 2)
        {
            genome._genes.at(0)._homogeneousCellType = true;
            genome._genes.at(0)._nodes = std::vector<NodeDesc>(8, NodeDesc().color(3).cellType(VoidGenomeDesc()));
            if (variant == 2)
            {
                genome._genes.at(0)._nodes.back()._cellType = BaseGenomeDesc();
            }
            else
            {
                genome._genes.at(0)._nodes.front()._cellType = BaseGenomeDesc();
            }
        }
        genome._mutationRates._addGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto config = allocationSettings();
        config.randomSeed = variant >= 3 ? variant - 3 : 0;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1)._genes;
        if (variant == 0 || variant == 2)
        {
            EXPECT_EQ(1, actual.size());
            EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
        }
        else
        {
            ASSERT_EQ(2, actual.size());
            EXPECT_EQ(variant == 1 ? "Mutation_2" : "Mutation_1", actual.at(1)._name);
            ASSERT_EQ(1, actual.at(1)._nodes.size());
            for (auto const& node : actual.front()._nodes)
            {
                selectedRawVoid |= node.getCellType() == CellType_Void && node._constructor.has_value();
            }
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
    EXPECT_TRUE(selectedRawVoid);
}

TEST(MetalConstructorBirthTests, geneGrowthHonorsTheAdditionCapWithoutCappingDuplication)
{
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto input = rootScene({NodeDesc()});
        auto& genome = input._genomes.at(0);
        genome._genes.clear();
        auto count = variant == 0 ? 1000 : 1001;
        for (int i = 0; i < count; ++i)
        {
            auto node = NodeDesc().color(i % 10);
            if (i + 1 < count)
            {
                node._constructor = ConstructorGenomeDesc().geneIndex(i + 1);
            }
            genome._genes.push_back(GeneDesc().name("Gene_" + std::to_string(i)).nodes({node, node}));
        }
        genome._mutationRates._addGeneMutation._geneProbability = variant < 2 ? 1 : 0;
        genome._mutationRates._duplicateGeneMutation._geneProbability = variant == 2 ? 1 : 0;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1)._genes;
        ASSERT_EQ(variant == 2 ? 2001 : count, actual.size());
        for (int i = 0; i < count; ++i)
        {
            EXPECT_EQ("Gene_" + std::to_string(i), actual.at(i)._name);
        }
        if (variant == 2)
        {
            for (size_t i = 1001; i < actual.size(); ++i)
            {
                EXPECT_EQ("Gene_" + std::to_string(i - 1000), actual.at(i)._name);
            }
            EXPECT_NEAR(2000.0f / 4002, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
        }
        else
        {
            EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, duplicatingGenesCountsInjectorReferencesAndSkipsSingleReferences)
{
    for (bool injector : {false, true})
    {
        auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
        auto& genome = input._genomes.at(0);
        genome._genes.at(1)._nodes = {NodeDesc().color(4)};
        if (injector)
        {
            genome._genes.at(0)._nodes.push_back(NodeDesc().cellType(InjectorGenomeDesc().geneIndex(1)));
        }
        genome._mutationRates._duplicateGeneMutation._geneProbability = 1;
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        MetalPhysics physics(allocationSettings());
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto const& actual = output._genomes.at(1)._genes;
        ASSERT_EQ(2, actual.size());
        EXPECT_FLOAT_EQ(injector ? 0.25f : 0, physics.getCreatureStates().at(0).accumulatedMutations);
        if (injector)
        {
            EXPECT_EQ(0, std::get<InjectorGenomeDesc>(actual.front()._nodes.at(1)._cellType)._geneIndex);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
}

TEST(MetalConstructorBirthTests, generatedGeneNamesKeepTheirCreationOrdinalAfterEarlierAdditionsArePruned)
{
    bool retainedSecondAddition = false;
    for (UInt seed = 0; seed < 12; ++seed)
    {
        auto input = connectedGeneOrderScene(2);
        auto& genome = input._genomes.at(0);
        genome._genes.at(0)._name = "Mutation_1";
        genome._genes.at(1)._name = "Mutation_3";
        for (auto& gene : genome._genes)
        {
            auto copy = std::vector<NodeDesc>(gene._nodes.begin(), gene._nodes.begin() + 2);
            gene._nodes.insert(gene._nodes.begin() + 2, copy.begin(), copy.end());
        }
        genome._mutationRates._addGeneMutation._geneProbability = 1;
        genome._mutationRates._swapGeneMutation._geneProbability = 1;
        auto config = allocationSettings();
        config.randomSeed = seed;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        auto state = physics.getGenomeStates().at(1);
        auto genes = physics.getGenomeGenes();
        for (UInt i = 0; i < state.geneCount; ++i)
        {
            auto ordinal = genes.at(state.geneStart + i).newGeneOrdinal;
            if (ordinal != 0)
            {
                EXPECT_EQ(ordinal == 1 ? "Mutation_2" : "Mutation_4", output._genomes.at(1)._genes.at(i)._name);
            }
        }
        if (state.geneCount == 1 && genes.at(state.geneStart).newGeneOrdinal == 2)
        {
            retainedSecondAddition = true;
            EXPECT_EQ("Mutation_4", output._genomes.at(1)._genes.front()._name);
        }
        EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    }
    EXPECT_TRUE(retainedSecondAddition);
}

TEST(MetalConstructorBirthTests, duplicatingANewlyAddedGenePreservesItsGeneratedName)
{
    auto input = rootScene({NodeDesc().color(3).cellType(InjectorGenomeDesc().geneIndex(1))});
    auto& genome = input._genomes.at(0);
    genome._genes.resize(1);
    genome._genes.at(0)._name = "Mutation_1";
    genome._mutationRates._addGeneMutation._geneProbability = 1;
    genome._mutationRates._duplicateGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& actual = output._genomes.at(1)._genes;
    ASSERT_EQ(2, actual.size());
    EXPECT_EQ("Mutation_2", actual.at(1)._name);
    EXPECT_EQ(0, std::get<InjectorGenomeDesc>(actual.at(0)._nodes.at(0)._cellType)._geneIndex);
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, generatedGeneReadbackRejectsInvalidOrdinalsAndRepeatedOriginsAtomically)
{
    auto input = rootScene({NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._addGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto view = physics.getSceneView();
    auto states = physics.getGenomeStates();
    auto genes = physics.getGenomeGenes();
    auto start = states.at(1).geneStart;
    auto original = input;
    for (UInt variant = 0; variant < 4; ++variant)
    {
        auto changed = genes;
        if (variant == 0)
        {
            changed.at(start + 1).newGeneOrdinal = 2;
        }
        else if (variant == 1)
        {
            changed.at(start + 1).ancestorGeneIndex = 0;
        }
        else if (variant == 2)
        {
            changed.at(start + 1).newGeneOrdinal = 0;
        }
        else
        {
            changed.at(start + 1).ancestorGeneIndex = 0;
            changed.at(start + 1).newGeneOrdinal = 0;
        }
        view.genomeGenes = changed;
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, physics.getEnergyIds(), true), std::invalid_argument);
        EXPECT_EQ(original, input);
    }
}

TEST(MetalConstructorBirthTests, geneGrowthAllocationsRemainIndependentAcrossSimultaneousParents)
{
    ContentDesc input;
    for (int i = 0; i < 8; ++i)
    {
        auto node = NodeDesc()
                        .color(i)
                        .referenceAngle(45)
                        .constructor(ConstructorGenomeDesc().geneIndex(0))
                        .cellType(MemoryGenomeDesc()
                                      .mode(SignalStorageGenomeDesc())
                                      .signalEntries({SignalEntryGenomeDesc().channels({float(i) / 16, -0.5f, 0, 0, 0, 0, 0, 0})}));
        auto genome = GenomeDesc().id(1000 + i).genes({GeneDesc().name("Root").nodes({node, node, node})});
        genome._mutationRates._addGeneMutation._geneProbability = 1;
        genome._mutationRates._duplicateGeneMutation._geneProbability = 1;
        auto position = RealVector2D{16 + float(i % 4) * 25, 16 + float(i / 4) * 40};
        auto host =
            ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).type(CellDesc()
                                                                           .usableEnergy(1000)
                                                                           .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                           .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0}));
        auto anchor = ObjectDesc().id(2 * i + 2).pos({position.x - 1, position.y}).stiffness(0).type(CellDesc());
        input.addCreature({host, anchor}, CreatureDesc().id(2000 + i).mutationState(MutationState_NotMutated), genome);
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(16, output._genomes.size());
    for (int i = 0; i < 8; ++i)
    {
        auto creature = std::ranges::find(output._creatures, uint64_t(2000 + i), &CreatureDesc::_id);
        ASSERT_NE(output._creatures.end(), creature);
        auto genome = std::ranges::find(output._genomes, creature->_genomeId, &GenomeDesc::_id);
        ASSERT_NE(output._genomes.end(), genome);
        EXPECT_GE(genome->_genes.size(), 2);
        EXPECT_LE(genome->_genes.size(), 3);
        EXPECT_NEAR(5.0f / 7, creature->_accumulatedMutations, 1e-6);
        for (auto const& gene : genome->_genes)
        {
            EXPECT_TRUE(gene._name == "Root" || gene._name == "Mutation_1");
            for (auto const& node : gene._nodes)
            {
                EXPECT_EQ(i, node._color);
                if (node._referenceAngle == 45)
                {
                    ASSERT_EQ(CellType_Memory, node.getCellType());
                    auto const& memory = std::get<MemoryGenomeDesc>(node._cellType);
                    ASSERT_EQ(1, memory._signalEntries.size());
                    EXPECT_FLOAT_EQ(float(i) / 16, memory._signalEntries.at(0)._channels.at(0));
                }
            }
        }
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, allStructuralMutationFamiliesRunTogetherWithoutDisablingRates)
{
    auto input = rootScene(
        {NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0).numConcatenations(2)),
         NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0).numConcatenations(2)),
         NodeDesc().referenceAngle(35)});
    input._genomes.at(0)._genes.resize(1);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto buffers = MetalSceneConverter::toBuffers(input);
    std::ranges::fill(buffers.genomeStates.at(0).rates.structural, 1);
    buffers.genomeStates.at(0).activeMutations = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, buffers);
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.size());
    auto rates = toMutationRatesData(output._genomes.at(1)._mutationRates);
    for (auto rate : rates.structural)
    {
        EXPECT_FLOAT_EQ(1, rate);
    }
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, addingAGeneRefreshesExistingConstructorsWhoseTargetsBecomeAvailable)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1)), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
    auto& genome = input._genomes.at(0);
    genome._genes.resize(1);
    genome._mutationRates._addGeneMutation._geneProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.at(1)._genes.size());
    for (auto const& node : output._genomes.at(1)._genes.at(0)._nodes)
    {
        ASSERT_TRUE(node._constructor);
        EXPECT_EQ(1, node._constructor->_geneIndex);
    }
    auto state = physics.getGenomeStates().at(1);
    auto nodes = physics.getGenomeNodes();
    for (UInt i = 0; i < 2; ++i)
    {
        EXPECT_NE(0, nodes.at(state.nodeStart + i).cell.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE);
        EXPECT_EQ(1, nodes.at(state.nodeStart + i).cell.constructorNodeCount);
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, invalidGenomeMetadataRejectsUploadWithoutChangingTheScene)
{
    auto buffers = MetalSceneConverter::toBuffers(rootScene({NodeDesc()}));
    MetalPhysics physics(allocationSettings());
    upload(physics, buffers);
    auto invalid = buffers;
    invalid.genomeStates.clear();
    EXPECT_THROW(upload(physics, invalid), std::invalid_argument);
    invalid = buffers;
    ++invalid.genomeStates.at(0).nodeStart;
    EXPECT_THROW(upload(physics, invalid), std::invalid_argument);
    invalid = buffers;
    invalid.genomeStates.at(0).rates.neurons[0][3] = 2;
    EXPECT_THROW(upload(physics, invalid), std::invalid_argument);
    invalid = buffers;
    invalid.creatureStates.at(0).genomeId = std::numeric_limits<UInt64>::max();
    EXPECT_THROW(upload(physics, invalid), std::invalid_argument);
    EXPECT_EQ(2, physics.getParticles().size());
}

TEST(MetalConstructorBirthTests, importedZeroGenomeIdCanAllocateAnOffspringGenome)
{
    auto input = rootScene({NodeDesc()});
    input._genomes.at(0)._id = 0;
    input._creatures.at(0)._genomeId = 0;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto genomes = physics.getGenomeStates();
    ASSERT_EQ(2, genomes.size());
    EXPECT_EQ(0, genomes.at(0).id);
    EXPECT_NE(0, genomes.at(1).id);
    EXPECT_EQ(0, genomes.at(1).ancestorId);
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.size());
    EXPECT_EQ(0, output._genomes.at(0)._id);
    EXPECT_EQ(genomes.at(1).id, output._creatures.at(0)._genomeId);
    EXPECT_EQ(3, output._objects.size());
}

TEST(MetalConstructorBirthTests, intermediateMutationStateFinishesWithoutAnotherGenomeCopy)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_MutationInProgress;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(1, physics.getGenomeStates().size());
    EXPECT_EQ(BIOLOGY_MUTATED, physics.getCreatureStates().at(0).mutationState);
    EXPECT_EQ(3, physics.getParticles().size());
}

TEST(MetalConstructorBirthTests, untriggeredConstructorsDoNotAllocateGenomes)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._objects.at(0).getCellRef()._neuralActivity._signals.at(0) = 0;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step(7);
    EXPECT_EQ(1, physics.getGenomeStates().size());
    EXPECT_EQ(BIOLOGY_NOT_MUTATED, physics.getCreatureStates().at(0).mutationState);
    EXPECT_EQ(2, physics.getParticles().size());
}

TEST(MetalConstructorBirthTests, activationMutationUsesBothRatesAndUpdatesLineage)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0).mutationState(MutationState_NotMutated).lineageId(11).accumulatedMutations(3);
    for (auto& rate : input._genomes.at(0)._mutationRates._neuronMutations)
    {
        rate.nodeProbability(1).weightChangeSigma(0).biasChangeSigma(0).actfnChangeProbability(1);
    }
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto creatures = physics.getCreatureStates();
    EXPECT_NEAR(5, creatures.at(0).accumulatedMutations, 1e-5f);
    EXPECT_EQ(12, creatures.at(0).lineageId);
    EXPECT_FLOAT_EQ(0, creatures.at(0).accumulatedMutationsInLineage);
    EXPECT_EQ(12, creatures.at(1).lineageId);
    auto nodes = physics.getGenomeNodes();
    auto genomes = physics.getGenomeStates();
    for (UInt i = 0; i < genomes.at(1).nodeCount; ++i)
    {
        for (auto activation : nodes.at(genomes.at(1).nodeStart + i).network.activationFunctions)
        {
            EXPECT_LT(activation, NEURAL_ACTIVATION_COUNT);
        }
    }
    auto output = readback(input, physics);
    auto const& genome = output._genomes.at(1);
    EXPECT_EQ(genome._genes.at(0)._nodes.at(0)._neuralNetwork._activationFunctions, output._objects.at(2).getCellRef()._neuralNetwork._activationFunctions);
}

TEST(MetalConstructorBirthTests, zeroMutationStillUpdatesAnOverdueLineage)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0).mutationState(MutationState_NotMutated).lineageId(17).accumulatedMutationsInLineage(1);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(18, physics.getCreatureStates().at(0).lineageId);
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutationsInLineage);
    EXPECT_EQ(18, physics.getCreatureStates().at(1).lineageId);
}

TEST(MetalConstructorBirthTests, gaussianMutationsStayBoundedAndPreserveQuantization)
{
    auto input = rootScene(std::vector<NodeDesc>(256));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._neuronMutations.at(0).nodeProbability(1).weightChangeSigma(0.1f).biasChangeSigma(0.1f).actfnChangeProbability(0);
    rates._connectionMutations.at(0).nodeProbability(1).valueChangeSigma(0.1f);
    auto config = allocationSettings();
    config.newLineageThreshold = 100;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto nodes = physics.getGenomeNodes();
    auto genome = physics.getGenomeStates().at(1);
    double sum = 0;
    double squared = 0;
    UInt samples = 0;
    for (UInt i = 0; i < genome.nodeCount; ++i)
    {
        auto const& network = nodes.at(genome.nodeStart + i).network;
        for (auto weight : network.weights)
        {
            EXPECT_GE(float(weight) / 32, -2);
            EXPECT_LE(float(weight) / 32, 2);
        }
        for (auto bias : network.biases)
        {
            EXPECT_GE(bias, -2);
            EXPECT_LE(bias, 2);
            sum += bias;
            squared += double(bias) * bias;
            ++samples;
        }
        for (auto weight : network.connectionWeights)
        {
            EXPECT_GE(weight, -1);
            EXPECT_LE(weight, 1);
        }
    }
    EXPECT_NEAR(0, sum / samples, 0.005);
    EXPECT_NEAR(0.01, squared / samples, 0.001);
    EXPECT_NEAR(0.24, physics.getCreatureStates().at(0).accumulatedMutations, 0.015);
    auto output = readback(input, physics);
    EXPECT_NE(output._genomes.at(0)._genes.at(0)._nodes.at(0)._neuralNetwork, output._genomes.at(1)._genes.at(0)._nodes.at(0)._neuralNetwork);
}

TEST(MetalConstructorBirthTests, mutationRandomStreamsAreReproducibleAcrossStepBatches)
{
    auto input = rootScene({NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._neuronMutations.at(0).nodeProbability(1).biasChangeSigma(0.1f);
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics first(allocationSettings());
    MetalPhysics second(allocationSettings());
    upload(first, buffers);
    upload(second, buffers);
    first.step(7);
    second.step();
    second.step(6);
    auto a = first.getGenomeNodes();
    auto b = second.getGenomeNodes();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        for (UInt neuron = 0; neuron < NEURAL_OUTPUT_COUNT; ++neuron)
        {
            EXPECT_FLOAT_EQ(a.at(i).network.biases[neuron], b.at(i).network.biases[neuron]);
        }
    }
    EXPECT_EQ(readback(input, first), readback(input, second));
}

TEST(MetalConstructorBirthTests, mutationLineageIdsPreserveUnsignedCounterWrap)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0).mutationState(MutationState_NotMutated).lineageId(-1).accumulatedMutationsInLineage(1);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(0, physics.getCreatureStates().at(0).lineageId);
    EXPECT_EQ(0, physics.getCreatureStates().at(1).lineageId);
}

TEST(MetalConstructorBirthTests, invalidMutatedGenomeReadbackIsTransactional)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    for (UInt variant = 0; variant < 3; ++variant)
    {
        auto output = input;
        auto genomes = physics.getGenomeStates();
        auto nodes = physics.getGenomeNodes();
        if (variant == 0)
        {
            genomes.at(1).id = 1;
        }
        else if (variant == 1)
        {
            genomes.at(1).ancestorId = 9999;
        }
        else
        {
            nodes.at(genomes.at(1).nodeStart).network.biases[0] = std::numeric_limits<float>::quiet_NaN();
        }
        EXPECT_THROW(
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
                genomes,
                nodes,
                physics.getNeuralNetworks(),
                physics.getGenomeGenes()),
            std::invalid_argument);
        EXPECT_EQ(input, output);
    }
}

TEST(MetalConstructorBirthTests, largeMutationNoiseClampsOutputsButCountsProposedChanges)
{
    auto input = rootScene(std::vector<NodeDesc>(128));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._neuronMutations.at(0).nodeProbability(1).weightChangeSigma(10).biasChangeSigma(10).actfnChangeProbability(0);
    rates._connectionMutations.at(0).nodeProbability(1).valueChangeSigma(10);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto nodes = physics.getGenomeNodes();
    auto genome = physics.getGenomeStates().at(1);
    UInt clipped = 0;
    for (UInt i = 0; i < genome.nodeCount; ++i)
    {
        auto const& network = nodes.at(genome.nodeStart + i).network;
        for (auto weight : network.weights)
        {
            EXPECT_GE(weight, -64);
            EXPECT_LE(weight, 64);
            clipped += std::abs(int(weight)) == 64;
        }
        for (auto bias : network.biases)
        {
            EXPECT_GE(bias, -2);
            EXPECT_LE(bias, 2);
        }
        for (auto weight : network.connectionWeights)
        {
            EXPECT_GE(weight, -1);
            EXPECT_LE(weight, 1);
        }
    }
    EXPECT_GT(clipped, genome.nodeCount * NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT * 7 / 10);
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 20);
    EXPECT_LT(physics.getCreatureStates().at(0).accumulatedMutations, 30);
}

TEST(MetalConstructorBirthTests, neuronMutationSelectionKeepsUnselectedRowsTogether)
{
    auto input = rootScene(std::vector<NodeDesc>(128));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._neuronMutations.at(0).nodeProbability(0.5f).weightChangeSigma(0.1f).biasChangeSigma(0.1f).actfnChangeProbability(0);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto nodes = physics.getGenomeNodes();
    auto genome = physics.getGenomeStates().at(1);
    UInt selected = 0;
    for (UInt i = 0; i < genome.nodeCount; ++i)
    {
        auto const& network = nodes.at(genome.nodeStart + i).network;
        for (UInt row = 0; row < NEURAL_OUTPUT_COUNT; ++row)
        {
            if (network.biases[row] != 0)
            {
                ++selected;
                continue;
            }
            for (UInt column = 0; column < NEURAL_INPUT_COUNT; ++column)
            {
                EXPECT_EQ(row == column ? 32 : 0, network.weights[row * NEURAL_INPUT_COUNT + column]);
            }
        }
    }
    auto fraction = float(selected) / float(genome.nodeCount * NEURAL_OUTPUT_COUNT);
    EXPECT_GT(fraction, 0.44f);
    EXPECT_LT(fraction, 0.56f);
}

TEST(MetalConstructorBirthTests, secondConnectionRateRunsWhenFirstRateHasNoEffect)
{
    auto input = rootScene(std::vector<NodeDesc>(128));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._connectionMutations.at(0).nodeProbability(1).valueChangeSigma(0);
    rates._connectionMutations.at(1).nodeProbability(1).valueChangeSigma(0.2f);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0.1f);
    EXPECT_LT(physics.getCreatureStates().at(0).accumulatedMutations, 0.22f);
    EXPECT_NE(
        physics.getGenomeNodes().at(0).network.connectionWeights[1],
        physics.getGenomeNodes().at(physics.getGenomeStates().at(1).nodeStart).network.connectionWeights[1]);
}

TEST(MetalConstructorBirthTests, divergentOffspringUsesItsOwnNodesAndCompletionBoundary)
{
    auto input = rootScene({NodeDesc(), NodeDesc()});
    auto descendantGenome = input._genomes.at(0);
    descendantGenome._id = 70;
    descendantGenome._genes.at(0)._nodes = {NodeDesc(), NodeDesc(), NodeDesc()};
    descendantGenome._genes.at(0)._nodes.at(1)._neuralNetwork.bias(0, 0.75f);
    descendantGenome._genes.at(0)._nodes.at(2)._neuralNetwork.bias(0, 0.5f);
    input._genomes.push_back(descendantGenome);
    auto descendant = input._creatures.at(0);
    descendant = descendant.id(60).genomeId(70).numCells(1).ancestorId(input._creatures.at(0)._id);
    input._creatures.push_back(descendant);
    auto last = input._objects.at(1);
    last = last.id(50).pos({40.5f, 40});
    last._connections.clear();
    last.getCellRef().creatureId(60).cellState(CellState_UnderConstruction).nodeIndex(0).geneIndex(0).constructionId(17);
    input._objects.push_back(last);
    input._objects.at(0).getCellRef()._constructor->_lastConstructedCellId = 50;
    input.addConnection(1, 50);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(4, physics.getParticles().size());
    EXPECT_FLOAT_EQ(0.75f, physics.getNeuralNetworks().at(3).biases[0]);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorOffspringIndex);
    physics.step(6);
    ASSERT_EQ(5, physics.getParticles().size());
    EXPECT_FLOAT_EQ(0.5f, physics.getNeuralNetworks().at(4).biases[0]);
    EXPECT_EQ(1, physics.getCellStates().at(0).constructorCurrentOffspring);
    EXPECT_EQ(3, physics.getCreatureStates().at(1).numCells);
    EXPECT_EQ(2, physics.getCreatureStates().size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, staleOffspringCacheReservesMemoryForTheReplacementCreature)
{
    auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
    auto input = rootScene({NodeDesc().cellType(memory)});
    input._genomes.push_back(GenomeDesc().id(70).genes({GeneDesc().nodes({NodeDesc()})}));
    input._creatures.push_back(CreatureDesc().id(60).genomeId(70).numCells(1).ancestorId(input._creatures.at(0)._id));
    auto previous = ObjectDesc().id(50).pos({80, 80}).type(CellDesc().creatureId(60));
    input._objects.push_back(previous);
    input._objects.at(0).getCellRef()._constructor->_lastConstructedCellId = 50;
    auto buffers = MetalSceneConverter::toBuffers(input);
    buffers.cellStates.at(0).constructorOffspringIndex = 1;
    MetalPhysics physics(allocationSettings());
    upload(physics, buffers);
    physics.step();
    ASSERT_EQ(4, physics.getParticles().size());
    ASSERT_EQ(3, physics.getCreatureStates().size());
    EXPECT_EQ(2, physics.getCellStates().at(3).creatureIndex);
    EXPECT_EQ(SIGNAL_MEMORY_CELL, physics.getSignalCells().at(3).type);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, physics.getSignalEntries().size());
    EXPECT_FLOAT_EQ(0.75f, physics.getSignalEntries().at(0).channels[0]);
    EXPECT_EQ(buffers.creatureStates.at(0).genomeId, physics.getCreatureStates().at(2).genomeId);
    EXPECT_EQ(1, physics.getCreatureStates().at(1).numCells);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, geometryMutationsRebuildAllSharedShapeInstructions)
{
    auto input = rootScene(std::vector<NodeDesc>(96));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& genome = input._genomes.at(0);
    genome._genes.clear();
    for (int shape = 0; shape < ConstructorShape_Count; ++shape)
    {
        auto gene = GeneDesc().nodes(std::vector<NodeDesc>(96)).shape(shape).stiffness(0.4f).connectionDistance(0.8f);
        gene._nodes.at(7)._restartConstruction = true;
        gene._nodes.at(31)._restartConstruction = true;
        gene._nodes.at(9)._referenceAngle = 40;
        gene._nodes.at(95)._constructor = ConstructorGenomeDesc().geneIndex((shape + 1) % ConstructorShape_Count).autoTriggerInterval(std::nullopt);
        genome._genes.push_back(gene);
    }
    genome._mutationRates._geometryMutations.at(0).geneProbability(1).valueChangeSigma(0).enumChangeProbability(1);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto nodes = physics.getGenomeNodes();
    auto state = physics.getGenomeStates().at(1);
    auto output = readback(input, physics);
    auto const& result = output._genomes.at(1);
    ASSERT_EQ(ConstructorShape_Count, result._genes.size());
    UInt offset = state.nodeStart;
    for (std::size_t i = 0; i < result._genes.size(); ++i)
    {
        auto const& gene = result._genes.at(i);
        EXPECT_NE(input._genomes.at(0)._genes.at(i)._shape, gene._shape);
        EXPECT_FLOAT_EQ(0.4f, gene._stiffness);
        EXPECT_FLOAT_EQ(0.8f, gene._connectionDistance);
        EXPECT_FLOAT_EQ(40, gene._nodes.at(9)._referenceAngle);
        EXPECT_FALSE(gene._nodes.at(0)._restartConstruction);
        UInt changed = 0;
        ShapeGenerator generator;
        for (UInt j = 0; j < gene._nodes.size(); ++j)
        {
            changed += gene._nodes.at(j)._restartConstruction != input._genomes.at(0)._genes.at(i)._nodes.at(j)._restartConstruction;
            auto expected = generator.generateNextConstructionData(gene._shape, gene._nodes.at(j)._restartConstruction);
            auto const& actual = nodes.at(offset + j);
            EXPECT_FLOAT_EQ(expected.angle, actual.shapeAngle);
            EXPECT_EQ(expected.numAdditionalConnections, actual.shapeConnections);
            for (UInt k = 0; k < 3; ++k)
            {
                EXPECT_EQ(expected.requiredNodeId[k], actual.requiredNodeIds[k]);
                EXPECT_FLOAT_EQ(expected.requiredNodeAngle1[k], actual.requiredAngles1[k]);
                EXPECT_FLOAT_EQ(expected.requiredNodeAngle2[k], actual.requiredAngles2[k]);
            }
            EXPECT_EQ(j == 0 || gene._nodes.at(j)._restartConstruction, (actual.flags & GENOME_FIRST_NODE) != 0);
            EXPECT_EQ(j + 1 == gene._nodes.size() || gene._nodes.at(j + 1)._restartConstruction, (actual.flags & GENOME_LAST_NODE) != 0);
        }
        EXPECT_EQ(1, changed);
        offset += UInt(gene._nodes.size());
    }
    EXPECT_NEAR(1.0f + 1.0f / 96, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, secondGeometryRateClampsStiffnessWithoutChangingDistance)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& rates = input._genomes.at(0)._mutationRates._geometryMutations;
    rates.at(0).geneProbability(1).valueChangeSigma(0).enumChangeProbability(0);
    rates.at(1).geneProbability(1).valueChangeSigma(10).enumChangeProbability(1);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto state = physics.getGenomeStates().at(1);
    auto genes = physics.getGenomeGenes();
    for (UInt i = 0; i < state.geneCount; ++i)
    {
        auto const& gene = genes.at(state.geneStart + i);
        EXPECT_GE(gene.stiffness, 0.05f);
        EXPECT_LE(gene.stiffness, 1);
        EXPECT_FLOAT_EQ(0.8f, gene.connectionDistance);
        EXPECT_NE(ConstructorShape_Segment, gene.shape);
    }
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 1);
    EXPECT_FALSE(readback(input, physics)._genomes.at(1)._genes.at(0)._nodes.at(0)._restartConstruction);
}

TEST(MetalConstructorBirthTests, customizationReplacesOneUsedColorAcrossTheWholeGenome)
{
    auto input = rootScene({NodeDesc(), NodeDesc(), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._customizationMutation._genomeProbability = 1;
    auto config = allocationSettings();
    config.customizationTransitions.fill(0);
    config.customizationTransitions.at(0) = (1u << 7) | 1u;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    for (auto const& gene : output._genomes.at(1)._genes)
    {
        for (auto const& node : gene._nodes)
        {
            EXPECT_EQ(7, node._color);
        }
    }
    EXPECT_EQ(0, physics.getParticleProperties().at(0).color);
    EXPECT_EQ(7, physics.getParticleProperties().at(2).color);
    EXPECT_NEAR(1.0f / 6, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, blockedCustomizationTransitionsPreserveColorsAndCounters)
{
    auto input = rootScene({NodeDesc().color(9)});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._customizationMutation._genomeProbability = 1;
    auto config = allocationSettings();
    config.customizationTransitions.fill(0);
    config.customizationTransitions.at(9) = 1u << 9;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(9, physics.getParticleProperties().at(2).color);
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, customizationChangesOnlyOneOfSeveralUsedColors)
{
    auto input = rootScene({NodeDesc().color(0), NodeDesc().color(2), NodeDesc().color(0), NodeDesc().color(2)});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._mutationRates._customizationMutation._genomeProbability = 1;
    auto config = allocationSettings();
    config.customizationTransitions.fill(0);
    config.customizationTransitions.at(0) = 1u << 7;
    config.customizationTransitions.at(2) = 1u << 9;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto first = output._genomes.at(1)._genes.at(0)._nodes.at(0)._color;
    auto second = output._genomes.at(1)._genes.at(0)._nodes.at(1)._color;
    EXPECT_TRUE((first == 7 && second == 2) || (first == 0 && second == 9));
    for (auto const& gene : output._genomes.at(1)._genes)
    {
        for (UInt i = 0; i < gene._nodes.size(); ++i)
        {
            EXPECT_EQ(i % 2 == 0 ? first : second, gene._nodes.at(i)._color);
        }
    }
    EXPECT_NEAR(1.0f / 8, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, pruningKeepsConstructorReachabilityAndRemapsInjectorPayloads)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes = {
        GeneDesc().name("Root").nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2).autoTriggerInterval(std::nullopt))}),
        GeneDesc().name("Unreachable").nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))}),
        GeneDesc()
            .name("Retained")
            .nodes(
                {NodeDesc().cellType(InjectorGenomeDesc().geneIndex(1)),
                 NodeDesc().cellType(InjectorGenomeDesc().geneIndex(2)).constructor(ConstructorGenomeDesc().geneIndex(0))})};
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genome = output._genomes.at(1);
    ASSERT_EQ(2, genome._genes.size());
    EXPECT_EQ("Root", genome._genes.at(0)._name);
    EXPECT_EQ("Retained", genome._genes.at(1)._name);
    EXPECT_EQ(1, genome._genes.at(0)._nodes.at(0)._constructor->_geneIndex);
    EXPECT_EQ(0, std::get<InjectorGenomeDesc>(genome._genes.at(1)._nodes.at(0)._cellType)._geneIndex);
    EXPECT_EQ(1, std::get<InjectorGenomeDesc>(genome._genes.at(1)._nodes.at(1)._cellType)._geneIndex);
    EXPECT_EQ(1, physics.getCellStates().at(2).constructorGeneIndex);
    auto states = physics.getGenomeStates();
    auto nodes = physics.getGenomeNodes();
    EXPECT_EQ(0, nodes.at(states.at(1).nodeStart + 1).signal.injectorGeneIndex);
    EXPECT_EQ(1, nodes.at(states.at(1).nodeStart + 2).signal.injectorGeneIndex);
    EXPECT_EQ(1, nodes.at(states.at(1).nodeStart + 2).geneIndex);
    EXPECT_EQ(2, physics.getGenomeGenes().at(states.at(1).geneStart + 1).ancestorGeneIndex);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, pruningFollowsConstructorsOnVoidNodes)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes = {
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2))}),
        GeneDesc().name("Unreachable").nodes({NodeDesc()}),
        GeneDesc().name("Void reference").nodes({NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(3))}),
        GeneDesc().name("Through void").nodes({NodeDesc()})};
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genes = output._genomes.at(1)._genes;
    ASSERT_EQ(3, genes.size());
    EXPECT_EQ("Through void", genes.at(2)._name);
    EXPECT_EQ(2, genes.at(1)._nodes.at(0)._constructor->_geneIndex);
    EXPECT_TRUE(std::holds_alternative<VoidGenomeDesc>(genes.at(1)._nodes.at(0)._cellType));
}

TEST(MetalConstructorBirthTests, pruningCompactsMemoryTemplatesAndSubsequentAllocations)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto memory = [](float signal)
    {
        return NodeDesc().cellType(
            MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({signal, 0, 0, 0, 0, 0, 0, 0})}));
    };
    input._genomes.at(0)._genes = {
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2))}), GeneDesc().nodes({memory(0.25f)}), GeneDesc().nodes({memory(0.75f)})};
    auto passive = input._creatures.at(0);
    passive._id = 10;
    input._creatures.push_back(passive);
    for (int i = 0; i < 2; ++i)
    {
        auto object = input._objects.at(i);
        object._id = 11 + i;
        object._pos = {80 + float(i), 80};
        object._connections.clear();
        object.getCellRef()._creatureId = 10;
        input._objects.push_back(object);
    }
    input.addConnection(11, 12);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto states = physics.getGenomeStates();
    ASSERT_EQ(3, states.size());
    EXPECT_EQ(2, states.at(1).geneCount);
    EXPECT_EQ(2, states.at(2).geneCount);
    EXPECT_EQ(states.at(1).geneStart + 2, states.at(2).geneStart);
    EXPECT_EQ(states.at(1).nodeStart + 2, states.at(2).nodeStart);
    EXPECT_EQ(states.at(1).entryStart + MEMORY_ENTRY_LIMIT, states.at(2).entryStart);
    EXPECT_EQ(4 * MEMORY_ENTRY_LIMIT, physics.getGenomeEntries().size());
    auto nodes = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    for (UInt i = 1; i < 3; ++i)
    {
        auto const& memoryNode = nodes.at(states.at(i).nodeStart + 1);
        EXPECT_EQ(states.at(i).entryStart, memoryNode.signal.entryStart);
        EXPECT_FLOAT_EQ(0.75f, entries.at(memoryNode.signal.entryStart).channels[0]);
    }
    auto output = readback(input, physics);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, pruningUsesMutationAccountingFromAllOriginalNodes)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes.at(1)._nodes.resize(5);
    input._genomes.at(0)._mutationRates._geometryMutations.at(0).geneProbability(1).valueChangeSigma(0).enumChangeProbability(1);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_EQ(1, physics.getGenomeStates().at(1).geneCount);
    EXPECT_EQ(1, physics.getGenomeStates().at(1).nodeCount);
    EXPECT_NEAR(7.0f / 6, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
    EXPECT_NEAR(7.0f / 6, physics.getCreatureStates().at(1).accumulatedMutations, 1e-6f);
    EXPECT_EQ(1, readback(input, physics)._genomes.at(1)._genes.size());
}

TEST(MetalConstructorBirthTests, prunedGeneReadbackRejectsInvalidAncestryTransactionally)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto genes = physics.getGenomeGenes();
    genes.at(physics.getGenomeStates().at(1).geneStart).ancestorGeneIndex = 2;
    auto output = input;
    EXPECT_THROW(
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
            genes),
        std::invalid_argument);
    EXPECT_EQ(input, output);
}

TEST(MetalConstructorBirthTests, graphCleanupVoidsDisconnectedNodesAndReclaimsTheirMemory)
{
    auto nodes = std::vector<NodeDesc>(15);
    for (int index : {3, 8, 12})
    {
        nodes.at(index)._cellType = VoidGenomeDesc();
    }
    nodes.at(5)._constructor = ConstructorGenomeDesc().geneIndex(0);
    nodes.at(9)._constructor = ConstructorGenomeDesc().geneIndex(0);
    nodes.at(9)._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
    auto input = rootScene(nodes);
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._shape = ConstructorShape_Triangle;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& result = output._genomes.at(1)._genes.at(0)._nodes;
    for (int i = 0; i < 15; ++i)
    {
        EXPECT_EQ(i == 3 || i == 8 || (i >= 9 && i <= 12), result.at(i).getCellType() == CellType_Void);
    }
    EXPECT_TRUE(result.at(5)._constructor.has_value());
    EXPECT_FALSE(result.at(9)._constructor.has_value());
    EXPECT_EQ(0, physics.getGenomeStates().at(1).entryCount);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, physics.getGenomeEntries().size());
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, graphCleanupCanReplaceTheRootWithAMemoryGene)
{
    auto input = rootScene({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes.at(1) =
        GeneDesc()
            .name("Replacement root")
            .nodes({NodeDesc().cellType(
                MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})}))});
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto state = physics.getGenomeStates().at(1);
    EXPECT_EQ(1, state.geneCount);
    EXPECT_EQ(1, physics.getGenomeGenes().at(state.geneStart).ancestorGeneIndex);
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_EQ(SIGNAL_MEMORY_CELL, physics.getSignalCells().at(2).type);
    EXPECT_FLOAT_EQ(0.75f, physics.getSignalEntries().at(0).channels[0]);
    auto output = readback(input, physics);
    EXPECT_EQ("Replacement root", output._genomes.at(1)._genes.at(0)._name);
    EXPECT_TRUE(std::holds_alternative<MemoryDesc>(output._objects.at(2).getCellRef()._cellType));
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, graphCleanupKeepsOneGeneWhenEveryRootDisconnects)
{
    auto input = rootScene({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto state = physics.getGenomeStates().at(1);
    EXPECT_EQ(1, state.geneCount);
    auto nodes = physics.getGenomeNodes();
    EXPECT_EQ(SIGNAL_VOID_CELL, nodes.at(state.nodeStart).signal.type);
    EXPECT_EQ(SIGNAL_VOID_CELL, nodes.at(state.nodeStart + 1).signal.type);
    EXPECT_EQ(UInt(CellType_Base), nodes.at(state.nodeStart + 2).signal.type);
    EXPECT_EQ(0, physics.getGenomeGenes().at(state.geneStart).ancestorGeneIndex);
}

TEST(MetalConstructorBirthTests, graphCleanupPreservesHomogeneousRawVoidNodes)
{
    auto input = rootScene({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._genomes.at(0)._genes.resize(1);
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_TRUE(output._genomes.at(1).equalWithoutId(input._genomes.at(0)));
    auto nodes = physics.getGenomeNodes();
    auto state = physics.getGenomeStates().at(1);
    for (UInt i = 0; i < state.nodeCount; ++i)
    {
        EXPECT_EQ(i == 1 ? UInt(CellType_Void) : UInt(CellType_Base), nodes.at(state.nodeStart + i).signal.type);
    }
}

TEST(MetalConstructorBirthTests, graphCleanupRemovesOnlyNonrootCycleBackEdges)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes = {
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))}),
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(2))}),
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1)), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0))})};
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genes = output._genomes.at(1)._genes;
    ASSERT_EQ(3, genes.size());
    EXPECT_EQ(1, genes.at(0)._nodes.at(0)._constructor->_geneIndex);
    EXPECT_EQ(2, genes.at(1)._nodes.at(0)._constructor->_geneIndex);
    EXPECT_FALSE(genes.at(2)._nodes.at(0)._constructor.has_value());
    EXPECT_EQ(0, genes.at(2)._nodes.at(1)._constructor->_geneIndex);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, graphCleanupLimitsSeparationInDepthFirstOrder)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto constructor = [](int gene) { return NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(gene).separation(true).numBranches(7)); };
    input._genomes.at(0)._genes = {
        GeneDesc().nodes({constructor(1), constructor(3), constructor(1)}),
        GeneDesc().nodes({constructor(2)}),
        GeneDesc().nodes({NodeDesc()}),
        GeneDesc().nodes({NodeDesc()})};
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genes = output._genomes.at(1)._genes;
    EXPECT_TRUE(genes.at(0)._nodes.at(0)._constructor->_separation);
    EXPECT_FALSE(genes.at(0)._nodes.at(1)._constructor->_separation);
    EXPECT_TRUE(genes.at(0)._nodes.at(2)._constructor->_separation);
    EXPECT_TRUE(genes.at(1)._nodes.at(0)._constructor->_separation);
    auto state = physics.getGenomeStates().at(1);
    auto node = physics.getGenomeNodes().at(state.nodeStart + 1);
    EXPECT_EQ(0, node.cell.constructorSeparation);
    EXPECT_EQ(7, node.cell.constructorBranchLimit);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, graphCleanupRecomputesTransitiveEnergyAfterBreakingCycles)
{
    auto input = rootScene({NodeDesc()}, ConstructorDesc().provideEnergy(ProvideEnergy_TransitiveCells));
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    input._genomes.at(0)._genes = {
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1).provideEnergy(ProvideEnergyGenome_TransitiveCells))}),
        GeneDesc().nodes({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1)), NodeDesc()})};
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_FLOAT_EQ(200, physics.getCellStates().at(2).constructorReservedEnergy);
    EXPECT_FLOAT_EQ(700, physics.getObjectEnergies().at(0).usableEnergy);
    auto output = readback(input, physics);
    EXPECT_FALSE(output._genomes.at(1)._genes.at(1)._nodes.at(0)._constructor.has_value());
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, homogeneousMemoryBirthsUseFirstTypeAndDistinctLiveStorage)
{
    auto input = rootScene(
        {NodeDesc().cellType(
             MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})})),
         NodeDesc().cellType(DepotGenomeDesc().storageLimit(321)),
         NodeDesc().cellType(VoidGenomeDesc())});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    auto buffers = MetalSceneConverter::toBuffers(input);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, buffers.genomeEntries.size());
    upload(physics, buffers);
    physics.step(7);
    ASSERT_EQ(4, physics.getParticles().size());
    auto signals = physics.getSignalCells();
    EXPECT_EQ(SIGNAL_MEMORY_CELL, signals.at(2).type);
    EXPECT_EQ(SIGNAL_MEMORY_CELL, signals.at(3).type);
    EXPECT_NE(signals.at(2).entryStart, signals.at(3).entryStart);
    auto entries = physics.getSignalEntries();
    EXPECT_FLOAT_EQ(0.75f, entries.at(signals.at(2).entryStart).channels[0]);
    EXPECT_FLOAT_EQ(0.75f, entries.at(signals.at(3).entryStart).channels[0]);
    auto output = readback(input, physics);
    EXPECT_TRUE(std::holds_alternative<DepotGenomeDesc>(output._genomes.at(1)._genes.at(0)._nodes.at(1)._cellType));
    EXPECT_TRUE(std::holds_alternative<MemoryDesc>(output._objects.at(3).getCellRef()._cellType));
}

TEST(MetalConstructorBirthTests, homogeneousBaseBirthsRetainUnexpressedRawMemory)
{
    auto input = rootScene(
        {NodeDesc(),
         NodeDesc().cellType(
             MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})})),
         NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step(7);
    ASSERT_EQ(4, physics.getParticles().size());
    EXPECT_EQ(UInt(CellType_Base), physics.getSignalCells().at(3).type);
    EXPECT_TRUE(physics.getSignalEntries().empty());
    auto state = physics.getGenomeStates().at(1);
    EXPECT_EQ(MEMORY_ENTRY_LIMIT, state.entryCount);
    auto node = physics.getGenomeNodes().at(state.nodeStart + 1);
    EXPECT_EQ(SIGNAL_MEMORY_CELL, node.signal.type);
    EXPECT_FLOAT_EQ(0.75f, physics.getGenomeEntries().at(node.signal.entryStart).channels[0]);
}

TEST(MetalConstructorBirthTests, homogeneousVoidMutationsKeepConstructorsAndDiscardRawMemory)
{
    auto input = rootScene(
        {NodeDesc(),
         NodeDesc().cellType(MemoryGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(0)),
         NodeDesc().cellType(DepotGenomeDesc().storageLimit(999)).constructor(ConstructorGenomeDesc().geneIndex(0)),
         NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step(7);
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    EXPECT_EQ(CellType_Base, nodes.at(0).getCellType());
    EXPECT_EQ(CellType_Base, nodes.at(3).getCellType());
    for (int index : {1, 2})
    {
        EXPECT_EQ(CellType_Void, nodes.at(index).getCellType());
        EXPECT_TRUE(nodes.at(index)._constructor.has_value());
    }
    EXPECT_EQ(0, physics.getGenomeStates().at(1).entryCount);
    EXPECT_FLOAT_EQ(0.5f, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_EQ(UInt(CellType_Base), physics.getSignalCells().at(3).type);
    EXPECT_NE(0, physics.getCellStates().at(3).flags & BIOLOGY_CONSTRUCTOR);
}

TEST(MetalConstructorBirthTests, voidMutationsPreserveBoundaryNodesAndClearActualVoidConstructors)
{
    auto input =
        rootScene({NodeDesc(), NodeDesc().cellType(DepotGenomeDesc().storageLimit(999)).constructor(ConstructorGenomeDesc().geneIndex(0)), NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._shape = ConstructorShape_Triangle;
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    EXPECT_EQ(CellType_Base, nodes.at(0).getCellType());
    EXPECT_EQ(CellType_Void, nodes.at(1).getCellType());
    EXPECT_EQ(CellType_Base, nodes.at(2).getCellType());
    EXPECT_FALSE(nodes.at(1)._constructor.has_value());
    EXPECT_NEAR(1.0f / 3, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, restoredVoidTypesUseSharedDefaultsAndPreserveExistingMemory)
{
    auto values = std::vector<NodeDesc>(1026, NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(0)));
    values.at(0) = NodeDesc();
    values.back() =
        NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})}));
    auto input = rootScene(values);
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    std::array<UInt, CellType_Count> counts{};
    UInt memoryCount = 1;
    for (UInt i = 1; i < 1025; ++i)
    {
        auto const& node = templates.at(state.nodeStart + i);
        ASSERT_LT(node.signal.type, CellType_Count);
        ASSERT_NE(SIGNAL_VOID_CELL, node.signal.type);
        ++counts.at(node.signal.type);
        auto const& descriptor = output._genomes.at(1)._genes.at(0)._nodes.at(i);
        EXPECT_EQ(defaultGenomeCellType(node.signal.type), descriptor._cellType);
        EXPECT_TRUE(descriptor._constructor.has_value());
        if (node.signal.type == SIGNAL_MEMORY_CELL)
        {
            ++memoryCount;
            EXPECT_EQ(MEMORY_DELAY, node.signal.mode);
            EXPECT_EQ(Const::SignalDelay_Default, node.signal.delay);
            EXPECT_EQ(0, node.signal.entryCount);
            for (UInt j = 0; j < MEMORY_ENTRY_LIMIT; ++j)
            {
                EXPECT_FLOAT_EQ(0, entries.at(node.signal.entryStart + j).channels[0]);
            }
        }
        if (node.signal.type == SIGNAL_DEPOT_CELL)
        {
            EXPECT_FLOAT_EQ(Const::DepotStorageLimit_Default, node.signal.depotLimit);
        }
        if (node.signal.type == SIGNAL_SENSOR_CELL)
        {
            EXPECT_EQ(SENSOR_CREATURE, node.sensor.mode);
            EXPECT_EQ(SENSOR_AUTO_TRIGGER | SENSOR_TAG_FOR_ATTACKERS, node.sensor.flags);
            EXPECT_EQ(Const::SensorMinRange_Default, node.sensor.minRange);
            EXPECT_EQ(Const::SensorMaxRange_Default, node.sensor.maxRange);
        }
        if (node.signal.type == SIGNAL_GENERATOR_CELL)
        {
            EXPECT_EQ(GENERATOR_SQUARE, node.signal.mode);
            EXPECT_EQ(0, node.signal.flags);
            EXPECT_EQ(Const::GeneratorPeriod_Default, node.signal.period);
            EXPECT_FLOAT_EQ(Const::GeneratorMinValue_Default, node.signal.minimum);
            EXPECT_FLOAT_EQ(Const::GeneratorMaxValue_Default, node.signal.maximum);
        }
        if (node.signal.type == SIGNAL_ATTACKER_CELL)
        {
            EXPECT_EQ(ATTACK_CREATURE, node.signal.mode);
        }
        if (node.signal.type == SIGNAL_INJECTOR_CELL)
        {
            EXPECT_EQ(Const::InjectorGeneIndex_Default, node.signal.injectorGeneIndex);
        }
        if (node.signal.type == SIGNAL_MUSCLE_CELL)
        {
            EXPECT_EQ(MUSCLE_AUTO_BENDING, node.muscle.mode);
            EXPECT_FLOAT_EQ(Const::MuscleMaxAngleDeviation_Default, node.muscle.maxDeviation);
            EXPECT_FLOAT_EQ(Const::MuscleForwardBackwardRatio_Default, node.muscle.ratio);
        }
        if (node.signal.type == SIGNAL_DEFENDER_CELL)
        {
            EXPECT_EQ(DEFEND_AGAINST_ATTACKER, node.signal.mode);
        }
        if (node.signal.type == SIGNAL_RECONNECTOR_CELL)
        {
            EXPECT_EQ(RECONNECT_CREATURE, node.signal.mode);
            EXPECT_EQ(Const::RestrictToColors_Default, node.signal.reconnectorColors);
        }
        if (node.signal.type == SIGNAL_DETONATOR_CELL)
        {
            EXPECT_EQ(Const::DetonatorCountdown_Default, node.signal.detonatorCountdown);
        }
        if (node.signal.type == SIGNAL_DIGESTOR_CELL)
        {
            EXPECT_FLOAT_EQ(Const::DigestorRawEnergyConductivity_Default, node.cell.rawEnergyConductivity);
        }
        if (node.signal.type == SIGNAL_COMMUNICATOR_CELL)
        {
            EXPECT_EQ(COMMUNICATOR_SENDER, node.signal.mode);
            EXPECT_EQ(COMMUNICATOR_ONEWAY, node.signal.flags);
            EXPECT_EQ(Const::CommunicatorRange_Default, node.signal.senderRange);
        }
    }
    for (int type = 0; type < CellType_Void; ++type)
    {
        EXPECT_NEAR(1.0 / 13, double(counts.at(type)) / 1024, 0.05);
    }
    auto last = templates.at(state.nodeStart + 1025);
    EXPECT_EQ(SIGNAL_MEMORY_CELL, last.signal.type);
    EXPECT_FLOAT_EQ(0.75f, entries.at(last.signal.entryStart).channels[0]);
    EXPECT_EQ(memoryCount * MEMORY_ENTRY_LIMIT, state.entryCount);
    EXPECT_NEAR(1024.0f / 1026, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, partialVoidMutationPreservesUnselectedAttributesAndCountsSelectedNodes)
{
    auto values = std::vector<NodeDesc>(1026, NodeDesc().cellType(VoidGenomeDesc()));
    values.at(0) = NodeDesc();
    values.back() = NodeDesc();
    for (int i = 2; i < 1025; i += 2)
    {
        values.at(i)._cellType = DepotGenomeDesc().storageLimit(999);
    }
    auto input = rootScene(values);
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._genes.at(0)._homogeneousCellType = true;
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 0.5f;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto state = physics.getGenomeStates().at(1);
    auto nodes = physics.getGenomeNodes();
    UInt changed = 0;
    for (UInt i = 1; i < 1025; ++i)
    {
        auto const& node = nodes.at(state.nodeStart + i);
        auto original = i % 2 == 0 ? UInt(CellType_Depot) : UInt(CellType_Void);
        changed += node.signal.type != original;
        if (node.signal.type == SIGNAL_DEPOT_CELL)
        {
            EXPECT_FLOAT_EQ(i % 2 == 0 ? 999.0f : Const::DepotStorageLimit_Default, node.signal.depotLimit);
        }
    }
    EXPECT_NEAR(0.5, double(changed) / 1024, 0.08);
    EXPECT_NEAR(float(changed) / 1026, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, voidMutationDoesNotChangeOneOrTwoNodeGenes)
{
    auto input = rootScene({NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(1))});
    input._genomes.at(0)._genes.at(1)._nodes = {NodeDesc(), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0))};
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_TRUE(readback(input, physics)._genomes.at(1).equalWithoutId(input._genomes.at(0)));
}

TEST(MetalConstructorBirthTests, cellTypeMutationExcludesCurrentAndVoidTypesAcrossAllGenes)
{
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& genome = input._genomes.at(0);
    genome._genes.clear();
    for (int type = 0; type < CellType_Void; ++type)
    {
        auto values = std::vector<NodeDesc>(128, NodeDesc().cellType(defaultGenomeCellType(type)));
        values.back()._constructor = ConstructorGenomeDesc().geneIndex((type + 1) % CellType_Void).autoTriggerInterval(std::nullopt);
        genome._genes.push_back(GeneDesc().nodes(values));
    }
    genome._mutationRates._cellTypeMutation._nodeProbability = 1;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& genes = output._genomes.at(1)._genes;
    ASSERT_EQ(CellType_Void, genes.size());
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    UInt index = state.nodeStart;
    for (int type = 0; type < CellType_Void; ++type)
    {
        auto const& gene = genes.at(type);
        EXPECT_TRUE(gene._homogeneousCellType);
        for (auto const& node : gene._nodes)
        {
            EXPECT_NE(type, node.getCellType());
            ASSERT_NE(CellType_Void, node.getCellType());
            EXPECT_EQ(defaultGenomeCellType(node.getCellType()), node._cellType);
            EXPECT_NE(0, templates.at(index++).flags & GENOME_HOMOGENEOUS_TYPE);
        }
        EXPECT_EQ((type + 1) % CellType_Void, gene._nodes.back()._constructor->_geneIndex);
    }
    EXPECT_FLOAT_EQ(2, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, cellTypeMutationPreservesVoidNodesAndCountsHomogeneousToggles)
{
    auto input = rootScene({NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(1))});
    input._genomes.at(0)._genes.at(1)._nodes = {NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(0))};
    input._genomes.at(0)._mutationRates._cellTypeMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    ASSERT_EQ(2, output._genomes.at(1)._genes.size());
    for (auto const& gene : output._genomes.at(1)._genes)
    {
        EXPECT_TRUE(gene._homogeneousCellType);
        EXPECT_EQ(CellType_Void, gene._nodes.at(0).getCellType());
        EXPECT_TRUE(gene._nodes.at(0)._constructor.has_value());
    }
    EXPECT_FLOAT_EQ(1, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, partialCellTypeMutationRetainsUnselectedParametersAndMemory)
{
    std::vector<NodeDesc> values;
    for (int i = 0; i < 1024; ++i)
    {
        auto type = i % CellType_Void;
        auto node = NodeDesc().cellType(defaultGenomeCellType(type));
        if (type == CellType_Depot)
        {
            node._cellType = DepotGenomeDesc().storageLimit(999);
        }
        if (type == CellType_Memory)
        {
            node._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
        }
        values.push_back(node);
    }
    auto input = rootScene(values);
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._cellTypeMutation._nodeProbability = 0.5f;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    auto genes = physics.getGenomeGenes();
    auto entries = physics.getGenomeEntries();
    UInt changed = 0;
    for (UInt i = 0; i < 1024; ++i)
    {
        auto const& node = templates.at(state.nodeStart + i);
        auto original = i % CellType_Void;
        changed += node.signal.type != original;
        if (node.signal.type == SIGNAL_DEPOT_CELL)
        {
            EXPECT_FLOAT_EQ(original == CellType_Depot ? 999.0f : Const::DepotStorageLimit_Default, node.signal.depotLimit);
        }
        if (node.signal.type == SIGNAL_MEMORY_CELL)
        {
            EXPECT_EQ(original == CellType_Memory ? UInt(MEMORY_STORAGE) : UInt(MEMORY_DELAY), node.signal.mode);
            EXPECT_FLOAT_EQ(original == CellType_Memory ? 0.75f : 0, entries.at(node.signal.entryStart).channels[0]);
        }
    }
    EXPECT_NEAR(0.5, double(changed) / 1024, 0.08);
    auto delta = float(changed) / 1024 + float(genes.at(state.geneStart).homogeneous);
    EXPECT_NEAR(delta, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
    EXPECT_NO_THROW(readback(input, physics));
}

TEST(MetalConstructorBirthTests, mutatedFirstTypesCreateMatchingCellsAndMemoryStorage)
{
    ContentDesc input;
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})});
    genome._mutationRates._cellTypeMutation._nodeProbability = 1;
    for (int i = 0; i < 128; ++i)
    {
        auto position = RealVector2D{8 + float(i % 16) * 7, 8 + float(i / 16) * 14};
        auto host =
            ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).type(CellDesc()
                                                                           .usableEnergy(1000)
                                                                           .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                           .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0}));
        auto anchor = ObjectDesc().id(2 * i + 2).pos({position.x - 1, position.y}).stiffness(0).type(CellDesc());
        input.addCreature({host, anchor}, CreatureDesc().mutationState(MutationState_NotMutated), genome);
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(384, physics.getParticles().size());
    auto creatures = physics.getCreatureStates();
    auto cells = physics.getCellStates();
    auto signals = physics.getSignalCells();
    auto states = physics.getGenomeStates();
    auto templates = physics.getGenomeNodes();
    std::array<UInt, CellType_Count> counts{};
    UInt memories = 0;
    for (UInt i = 256; i < 384; ++i)
    {
        auto found = std::ranges::find(states, creatures.at(cells.at(i).creatureIndex).genomeId, &GenomeStateData::id);
        ASSERT_NE(states.end(), found);
        auto const& node = templates.at(found->nodeStart);
        EXPECT_EQ(node.signal.type, signals.at(i).type);
        ASSERT_LT(node.signal.type, CellType_Void);
        ASSERT_NE(0, node.signal.type);
        ++counts.at(node.signal.type);
        if (node.signal.type == SIGNAL_MEMORY_CELL)
        {
            ++memories;
            EXPECT_EQ(MEMORY_DELAY, signals.at(i).mode);
            EXPECT_EQ(Const::SignalDelay_Default, signals.at(i).delay);
            EXPECT_FLOAT_EQ(0, physics.getSignalEntries().at(signals.at(i).entryStart).channels[0]);
        }
    }
    for (int type = 1; type < CellType_Void; ++type)
    {
        EXPECT_GT(counts.at(type), 0);
    }
    EXPECT_EQ(memories * MEMORY_ENTRY_LIMIT, physics.getSignalEntries().size());
    EXPECT_NO_THROW(readback(input, physics));
}

TEST(MetalConstructorBirthTests, cellTypeMutationsRunBeforeVoidMutations)
{
    auto input = rootScene({NodeDesc(), NodeDesc().constructor(ConstructorGenomeDesc().geneIndex(0)), NodeDesc()});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._cellTypeMutation._nodeProbability = 1;
    input._genomes.at(0)._mutationRates._voidMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    auto const& gene = output._genomes.at(1)._genes.at(0);
    EXPECT_TRUE(gene._homogeneousCellType);
    EXPECT_EQ(CellType_Void, gene._nodes.at(1).getCellType());
    EXPECT_TRUE(gene._nodes.at(1)._constructor.has_value());
    EXPECT_NEAR(7.0f / 3, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, sourceEmissionAndConstructionUseDisjointIds)
{
    auto input = scene({NodeDesc()});
    auto buffers = MetalSceneConverter::toBuffers(input);
    auto config = settings();
    config.externalEnergy = 50;
    config.externalEnergyInflowForSources.at(0) = 25;
    SourceSettings source;
    source.position = {100, 100};
    source.relativeStrength = 1;
    config.sources = {source};
    MetalPhysics physics(config);
    upload(physics, buffers);
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    EXPECT_EQ(buffers.nextEntityId + 2, physics.getObjectEnergies().at(2).id);
    EXPECT_EQ((std::vector<UInt64>{buffers.nextEntityId, buffers.nextEntityId + 1}), physics.getEnergyIds());
    physics.step();
    EXPECT_EQ(
        (std::vector<UInt64>{buffers.nextEntityId, buffers.nextEntityId + 1, buffers.nextEntityId + 3, buffers.nextEntityId + 4}), physics.getEnergyIds());
    EXPECT_EQ(3, readback(input, physics)._objects.size());
}

TEST(MetalConstructorBirthTests, manyConstructorsGrowAllObjectPlanes)
{
    auto config = settings();
    config.worldWidth = 512;
    config.worldHeight = 512;
    std::vector<ObjectDesc> objects;
    for (UInt i = 0; i < 130; ++i)
    {
        auto x = 8 + float(i % 16) * 12;
        auto y = 8 + float(i / 16) * 12;
        objects.push_back(ObjectDesc().id(2 * i + 1).pos({x, y}).stiffness(0).type(
            CellDesc()
                .constructor(ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt).provideEnergy(ProvideEnergy_Free))
                .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})));
        objects.push_back(ObjectDesc().id(2 * i + 2).pos({x - 1, y}).stiffness(0).type(CellDesc()));
    }
    auto input = ContentDesc().addCreature(
        objects,
        CreatureDesc().nextConstructionId(17),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc().cellType(SensorGenomeDesc())})}));
    for (UInt i = 0; i < 130; ++i)
    {
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    auto buffers = MetalSceneConverter::toBuffers(input);
    MetalPhysics physics(config);
    upload(physics, buffers);
    physics.step();
    ASSERT_EQ(390, physics.getParticles().size());
    EXPECT_EQ(390, physics.getCreatureStates().at(0).numCells);
    EXPECT_EQ(147, physics.getCreatureStates().at(0).nextConstructionId);
    auto energies = physics.getObjectEnergies();
    for (UInt i = 0; i < 130; ++i)
    {
        EXPECT_EQ(buffers.nextEntityId + i, energies.at(260 + i).id);
    }
    EXPECT_EQ(130 * SENSOR_TAG_LIMIT, physics.getSensorDetections().size());
    EXPECT_EQ(390, readback(input, physics)._objects.size());
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, sensorStorageGrowsAcrossBirthsInsideExistingObjectCapacity)
{
    for (bool enableSensors : {false, true})
    {
        SCOPED_TRACE(enableSensors);
        auto input = scene(std::vector<NodeDesc>(8, NodeDesc().cellType(SensorGenomeDesc())));
        for (UInt index = 0; index < 64; ++index)
        {
            input._objects.push_back(ObjectDesc().id(100 + index).pos({80 + float(index % 8) * 3, 80 + float(index / 8) * 3}).type(SolidDesc()));
        }
        auto config = settings();
        config.enableSensors = enableSensors;
        auto buffers = MetalSceneConverter::toBuffers(input);
        MetalPhysics physics(config);
        upload(physics, buffers);
        ASSERT_TRUE(physics.getSensorDetections().empty());
        for (UInt wave = 0; wave < 8; ++wave)
        {
            for (UInt step = 0; step < 64 && physics.getParticles().size() < 67 + wave; ++step)
            {
                physics.step();
            }
            ASSERT_EQ(67 + wave, physics.getParticles().size());
            EXPECT_EQ((wave + 1) * SENSOR_TAG_LIMIT, physics.getSensorDetections().size());
            auto view = physics.getSceneView();
            EXPECT_EQ(wave + 3, view.sensorCells.size());
            std::set<UInt> slots;
            for (UInt sensor = 0; sensor <= wave; ++sensor)
            {
                auto slot = view.sensorCellIndices[66 + sensor];
                EXPECT_NE(0, slot);
                EXPECT_TRUE(slots.insert(slot).second);
            }
            SensorCellData defaults;
            EXPECT_EQ(0, std::memcmp(&defaults, view.sensorCells.data(), sizeof(defaults)));
            auto output = readback(input, physics);
            for (UInt sensor = 0; sensor <= wave; ++sensor)
            {
                auto const& object = output._objects.at(66 + sensor);
                EXPECT_EQ(buffers.nextEntityId + sensor, object._id);
                EXPECT_EQ(CellType_Sensor, object.getCellRef().getCellType());
            }
            checkGraph(physics);
        }
    }
}

TEST(MetalConstructorBirthTests, actorOutputStorageGrowsWithoutGrowingTheObjectPlanes)
{
    for (auto const& type : std::vector<CellTypeGenomeDesc>{AttackerGenomeDesc(), MuscleGenomeDesc(), InjectorGenomeDesc()})
    {
        SCOPED_TRACE(type.index());
        auto node = NodeDesc().cellType(type);
        node._neuralNetwork._biases.at(0) = 1;
        auto input = scene(std::vector<NodeDesc>(24, node), ConstructorDesc().provideEnergy(ProvideEnergy_Free));
        input._objects.at(0).getCellRef()._neuralNetwork._biases.at(0) = 1;
        for (UInt index = 0; index < 128; ++index)
        {
            input._objects.push_back(ObjectDesc().id(100 + index).pos({80 + float(index % 16) * 2, 80 + float(index / 16) * 2}).type(SolidDesc()));
        }
        auto config = settings();
        config.enableNeuralSignals = true;
        config.enableCellStates = true;
        config.enableAttackers = true;
        config.enableMuscles = true;
        config.enableInjectors = true;
        config.attackerEnergyCost.fill(0.1f);
        config.muscleEnergyCost.fill(0.1f);
        config.injectorEnergyCost.fill(0.1f);
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        for (UInt step = 0; step < 256 && physics.getParticles().size() < 154; ++step)
        {
            physics.step();
        }
        ASSERT_EQ(154, physics.getParticles().size());
        physics.step(16);
        auto output = readback(input, physics);
        std::set<uint64_t> ids;
        for (auto const& object : output._objects)
        {
            EXPECT_TRUE(ids.insert(object._id).second);
        }
        for (auto const& energy : output._energies)
        {
            EXPECT_TRUE(ids.insert(energy._id).second);
        }
        for (UInt index = 130; index < 154; ++index)
        {
            EXPECT_EQ(type.index(), UInt(output._objects.at(index).getCellRef().getCellType()));
        }
        if (std::holds_alternative<AttackerGenomeDesc>(type))
        {
            EXPECT_FALSE(output._energies.empty());
        }
        checkGraph(physics);
    }
}

TEST(MetalConstructorBirthTests, newBranchPreservesNonpivotMuscleReference)
{
    auto input = scene({NodeDesc()});
    auto creatureId = input._creatures.at(0)._id;
    auto& neighbor = input._objects.at(1);
    neighbor.getCellRef()._cellType = MuscleDesc().mode(ManualBendingDesc().initialAngle(45));
    neighbor.getCellRef()._frontAngle = 17;
    neighbor._connections = {ConnectionDesc().objectId(3).distance(1).angleFromPrevious(180), ConnectionDesc().objectId(1).distance(1).angleFromPrevious(180)};
    input._objects.push_back(ObjectDesc()
                                 .id(3)
                                 .pos({39, 39})
                                 .stiffness(0)
                                 .type(CellDesc().creatureId(creatureId))
                                 .connections({ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)}));
    ++input._creatures.at(0)._numCells;
    MetalPhysics physics(settings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    ASSERT_EQ(4, physics.getParticles().size());
    EXPECT_FLOAT_EQ(45, physics.getMuscleCells().at(1).initialValue);
    EXPECT_FLOAT_EQ(BIOLOGY_UNSET_FRONT_ANGLE, physics.getCellStates().at(1).frontAngle);
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, generatedShapesBuildAdditionalReciprocalBonds)
{
    for (int shape = 0; shape < ConstructorShape_Count; ++shape)
    {
        SCOPED_TRACE(shape);
        auto input = scene(std::vector<NodeDesc>(24), ConstructorDesc().provideEnergy(ProvideEnergy_Free));
        auto& gene = input._genomes.at(0)._genes.at(1);
        gene._shape = shape;
        gene._stiffness = 1;
        gene._connectionDistance = 1;
        auto config = settings();
        config.enableAngularForces = true;
        MetalPhysics physics(config);
        auto buffers = MetalSceneConverter::toBuffers(input);
        upload(physics, buffers);
        physics.step(241);
        EXPECT_EQ(26, physics.getParticles().size());
        auto output = readback(input, physics);
        checkGraph(physics);
        std::size_t additional = 0;
        for (auto const& object : output._objects)
        {
            if (object._id <= 2)
            {
                continue;
            }
            auto const& cell = object.getCellRef();
            for (auto const& connection : object._connections)
            {
                auto other = std::ranges::find(output._objects, connection._objectId, &ObjectDesc::_id);
                ASSERT_NE(other, output._objects.end());
                if (other->_id > 2 && other->getCellRef()._nodeIndex < cell._nodeIndex - 1)
                {
                    ++additional;
                }
            }
        }
        EXPECT_EQ(shape != ConstructorShape_Segment, additional > 0);
    }
}

TEST(MetalConstructorBirthTests, failedInitialPairDeletesNewbornAndEmitsItsEnergy)
{
    for (bool free : {false, true})
    {
        for (bool backflow : {false, true})
        {
            SCOPED_TRACE(free);
            SCOPED_TRACE(backflow);
            auto input = scene({NodeDesc()}, ConstructorDesc().constructionAngle(-150).provideEnergy(free ? ProvideEnergy_Free : ProvideEnergy_CellOnly));
            input._objects.at(0).getCellRef()._usableEnergy = 400;
            input._objects.at(1)._pos = {40, 39};
            auto creatureId = input._creatures.at(0)._id;
            input._objects.push_back(ObjectDesc().id(3).pos({41, 40}).stiffness(0).type(CellDesc().creatureId(creatureId)));
            ++input._creatures.at(0)._numCells;
            input.addConnection(1, 3);
            input._objects.at(0)._connections.at(0)._angleFromPrevious = 360;
            input._objects.at(0)._connections.at(1)._angleFromPrevious = 0;
            auto buffers = MetalSceneConverter::toBuffers(input);
            auto config = settings();
            config.externalEnergy = 7;
            config.externalEnergyBackflowFactor.fill(backflow ? 1 : 0);
            MetalPhysics physics(config);
            upload(physics, buffers);
            physics.step(13);
            ASSERT_EQ(3, physics.getParticles().size());
            EXPECT_EQ(3, physics.getCreatureStates().at(0).numCells);
            EXPECT_EQ(20, physics.getCreatureStates().at(0).nextConstructionId);
            EXPECT_EQ(buffers.nextEntityId + (backflow ? 2 : 4), physics.getCellStates().at(0).lastConstructedCellId);
            EXPECT_FLOAT_EQ(free ? 400 : 100, physics.getObjectEnergies().at(0).usableEnergy);
            EXPECT_FLOAT_EQ(backflow ? 307 : 7, physics.getExternalEnergy());
            EXPECT_EQ(backflow ? 0 : 3, physics.getEnergyParticles().size());
            if (!backflow)
            {
                EXPECT_EQ((std::vector<UInt64>{buffers.nextEntityId + 1, buffers.nextEntityId + 3, buffers.nextEntityId + 5}), physics.getEnergyIds());
                for (auto const& energy : physics.getEnergyParticles())
                {
                    EXPECT_FLOAT_EQ(100, energy.energy);
                }
            }
            EXPECT_EQ(3, readback(input, physics)._objects.size());
            checkGraph(physics);
        }
    }
}

namespace
{
    std::vector<CellTypeGenomeDesc> cellModeProfiles()
    {
        std::vector<CellTypeGenomeDesc> result{
            BaseGenomeDesc(),
            DepotGenomeDesc().storageLimit(987),
            InjectorGenomeDesc().geneIndex(0),
            DetonatorGenomeDesc().countdown(77),
            DigestorGenomeDesc().rawEnergyConductivity(0.23f)};
        for (SensorModeGenomeDesc const& mode :
             {SensorModeGenomeDesc(DetectEnergyGenomeDesc().minDensity(0.73f)),
              SensorModeGenomeDesc(DetectSolidGenomeDesc()),
              SensorModeGenomeDesc(DetectFreeCellGenomeDesc().minDensity(0.67f).restrictToColors(5)),
              SensorModeGenomeDesc(
                  DetectCreatureGenomeDesc().minNumCells(3).maxNumCells(19).restrictToColors(9).restrictToLineage(LineageRestriction_RelatedLineage))})
        {
            result.push_back(SensorGenomeDesc().autoTrigger(false).tagForAttackers(false).minRange(7).maxRange(91).mode(mode));
        }
        result.push_back(GeneratorGenomeDesc().additive(true).minValue(-0.37f).maxValue(0.91f).timeOffset(17).mode(SquareSignalGenomeDesc().period(31)));
        result.push_back(GeneratorGenomeDesc().additive(true).minValue(-0.37f).maxValue(0.91f).timeOffset(17).mode(SawtoothSignalGenomeDesc().period(53)));
        result.push_back(AttackerGenomeDesc().mode(AttackFreeCellGenomeDesc().restrictToColors(7)));
        result.push_back(AttackerGenomeDesc().mode(AttackCreatureGenomeDesc()));
        for (MuscleModeGenomeDesc const& mode :
             {MuscleModeGenomeDesc(AutoBendingGenomeDesc().maxAngleDeviation(0.63f).forwardBackwardRatio(0.31f)),
              MuscleModeGenomeDesc(ManualBendingGenomeDesc().maxAngleDeviation(0.63f).forwardBackwardRatio(0.31f)),
              MuscleModeGenomeDesc(AngleBendingGenomeDesc().maxAngleDeviation(0.63f).attractionRepulsionRatio(0.31f)),
              MuscleModeGenomeDesc(AutoCrawlingGenomeDesc().maxDistanceDeviation(0.63f).forwardBackwardRatio(0.31f)),
              MuscleModeGenomeDesc(ManualCrawlingGenomeDesc().maxDistanceDeviation(0.63f).forwardBackwardRatio(0.31f)),
              MuscleModeGenomeDesc(DirectMovementGenomeDesc())})
        {
            result.push_back(MuscleGenomeDesc().mode(mode));
        }
        result.push_back(DefenderGenomeDesc().mode(DefenderMode_DefendAgainstAttacker));
        result.push_back(DefenderGenomeDesc().mode(DefenderMode_DefendAgainstInjector));
        result.push_back(ReconnectorGenomeDesc().mode(ReconnectSolidGenomeDesc()));
        result.push_back(ReconnectorGenomeDesc().mode(ReconnectFreeCellGenomeDesc().restrictToColors(11)));
        result.push_back(ReconnectorGenomeDesc().mode(
            ReconnectCreatureGenomeDesc().minNumCells(4).maxNumCells(23).restrictToColors(17).restrictToLineage(LineageRestriction_UnrelatedLineage)));
        for (MemoryModeGenomeDesc const& mode :
             {MemoryModeGenomeDesc(SignalDelayGenomeDesc().delay(3)),
              MemoryModeGenomeDesc(SignalRecorderGenomeDesc().readOnly(false).numWrittenSignalEntries(1)),
              MemoryModeGenomeDesc(SignalStorageGenomeDesc().readOnly(false)),
              MemoryModeGenomeDesc(SignalIntegratorGenomeDesc().newSignalWeight(0.81f))})
        {
            result.push_back(MemoryGenomeDesc().mode(mode).channelBitMask(0x1357).signalEntries(
                {SignalEntryGenomeDesc().channels({0.25f, -0.5f, 0.75f, 1, -1, 0.125f, 0.5f, -0.25f})}));
        }
        result.push_back(CommunicatorGenomeDesc().mode(SenderGenomeDesc().range(7).oneway(false)));
        result.push_back(CommunicatorGenomeDesc().mode(ReceiverGenomeDesc().restrictToColors(13).restrictToLineage(LineageRestriction_RelatedLineage)));
        return result;
    }

    int genomeMode(CellTypeGenomeDesc const& cell)
    {
        return std::visit(
            [](auto const& descriptor) -> int
            {
                if constexpr (requires { descriptor.getMode(); })
                {
                    return descriptor.getMode();
                }
                else if constexpr (std::is_same_v<std::decay_t<decltype(descriptor)>, DefenderGenomeDesc>)
                {
                    return descriptor._mode;
                }
                return -1;
            },
            cell);
    }

    CellTypeGenomeDesc expectedModeMutation(CellTypeGenomeDesc original, CellTypeGenomeDesc const& changed)
    {
        std::visit(
            [&](auto& descriptor)
            {
                using Type = std::decay_t<decltype(descriptor)>;
                auto const& updated = std::get<Type>(changed);
                if constexpr (requires { descriptor.getMode(); })
                {
                    std::visit([&](auto const& mode) { descriptor._mode = std::decay_t<decltype(mode)>(); }, updated._mode);
                }
                else if constexpr (std::is_same_v<Type, DefenderGenomeDesc>)
                {
                    descriptor._mode = updated._mode;
                }
            },
            original);
        return original;
    }

    void checkModeTemplate(GenomeNodeTemplate const& actual, GenomeNodeTemplate const& expected)
    {
        EXPECT_EQ(expected.signal.type, actual.signal.type);
        if (actual.signal.type == SIGNAL_SENSOR_CELL)
        {
            EXPECT_EQ(expected.sensor.mode, actual.sensor.mode);
            EXPECT_EQ(expected.sensor.flags, actual.sensor.flags);
            EXPECT_EQ(expected.sensor.minRange, actual.sensor.minRange);
            EXPECT_EQ(expected.sensor.maxRange, actual.sensor.maxRange);
            if (actual.sensor.mode == SENSOR_ENERGY || actual.sensor.mode == SENSOR_FREE_CELL)
            {
                EXPECT_FLOAT_EQ(expected.sensor.minDensity, actual.sensor.minDensity);
            }
            if (actual.sensor.mode == SENSOR_FREE_CELL || actual.sensor.mode == SENSOR_CREATURE)
            {
                EXPECT_EQ(expected.sensor.restrictToColors, actual.sensor.restrictToColors);
            }
            if (actual.sensor.mode == SENSOR_CREATURE)
            {
                EXPECT_EQ(expected.sensor.minNumCells, actual.sensor.minNumCells);
                EXPECT_EQ(expected.sensor.maxNumCells, actual.sensor.maxNumCells);
                EXPECT_EQ(expected.sensor.restrictToLineage, actual.sensor.restrictToLineage);
            }
        }
        else if (actual.signal.type == SIGNAL_MUSCLE_CELL)
        {
            EXPECT_EQ(expected.muscle.mode, actual.muscle.mode);
            if (actual.muscle.mode != MUSCLE_DIRECT_MOVEMENT)
            {
                EXPECT_FLOAT_EQ(expected.muscle.maxDeviation, actual.muscle.maxDeviation);
                EXPECT_FLOAT_EQ(expected.muscle.ratio, actual.muscle.ratio);
            }
        }
        else
        {
            EXPECT_EQ(expected.signal.mode, actual.signal.mode);
            if (actual.signal.type == SIGNAL_GENERATOR_CELL)
            {
                EXPECT_EQ(expected.signal.flags, actual.signal.flags);
                EXPECT_FLOAT_EQ(expected.signal.minimum, actual.signal.minimum);
                EXPECT_FLOAT_EQ(expected.signal.maximum, actual.signal.maximum);
                EXPECT_EQ(expected.signal.timeOffset, actual.signal.timeOffset);
                EXPECT_EQ(expected.signal.period, actual.signal.period);
            }
            else if (actual.signal.type == SIGNAL_ATTACKER_CELL && actual.signal.mode == ATTACK_FREE_CELL)
            {
                EXPECT_EQ(expected.signal.attackColors, actual.signal.attackColors);
            }
            else if (actual.signal.type == SIGNAL_RECONNECTOR_CELL)
            {
                if (actual.signal.mode != RECONNECT_SOLID)
                {
                    EXPECT_EQ(expected.signal.reconnectorColors, actual.signal.reconnectorColors);
                }
                if (actual.signal.mode == RECONNECT_CREATURE)
                {
                    EXPECT_EQ(expected.signal.reconnectorMinCells, actual.signal.reconnectorMinCells);
                    EXPECT_EQ(expected.signal.reconnectorMaxCells, actual.signal.reconnectorMaxCells);
                    EXPECT_EQ(expected.signal.lineageRestriction, actual.signal.lineageRestriction);
                }
            }
            else if (actual.signal.type == SIGNAL_MEMORY_CELL)
            {
                EXPECT_EQ(expected.signal.channelMask, actual.signal.channelMask);
                EXPECT_EQ(expected.signal.entryCount, actual.signal.entryCount);
                if (actual.signal.mode == MEMORY_DELAY)
                {
                    EXPECT_EQ(expected.signal.delay, actual.signal.delay);
                }
                else if (actual.signal.mode == MEMORY_RECORDER || actual.signal.mode == MEMORY_STORAGE)
                {
                    EXPECT_EQ(expected.signal.flags, actual.signal.flags);
                    if (actual.signal.mode == MEMORY_RECORDER)
                    {
                        EXPECT_EQ(expected.signal.written, actual.signal.written);
                    }
                }
                else
                {
                    EXPECT_FLOAT_EQ(expected.signal.newSignalWeight, actual.signal.newSignalWeight);
                }
            }
            else if (actual.signal.type == SIGNAL_COMMUNICATOR_CELL)
            {
                if (actual.signal.mode == COMMUNICATOR_SENDER)
                {
                    EXPECT_EQ(expected.signal.senderRange, actual.signal.senderRange);
                    EXPECT_EQ(expected.signal.flags, actual.signal.flags);
                }
                else
                {
                    EXPECT_EQ(expected.signal.receiverColors, actual.signal.receiverColors);
                    EXPECT_EQ(expected.signal.lineageRestriction, actual.signal.lineageRestriction);
                }
            }
        }
    }

    void checkCellModeMutation(float probability)
    {
        auto profiles = cellModeProfiles();
        auto input = rootScene({NodeDesc()});
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        auto& genome = input._genomes.at(0);
        genome._genes.clear();
        std::vector<NodeDesc> values;
        for (UInt i = 0; i < profiles.size(); ++i)
        {
            auto node = NodeDesc().cellType(profiles.at(i)).color(3).referenceAngle(17);
            node._neuralNetwork.bias(0, 0.375f);
            values.insert(values.end(), 256, node);
        }
        values.back()._constructor = ConstructorGenomeDesc().geneIndex(0).autoTriggerInterval(std::nullopt);
        genome._genes.push_back(GeneDesc().nodes(values));
        genome._mutationRates._cellTypeModeMutation._nodeProbability = probability;
        auto config = allocationSettings();
        config.newLineageThreshold = 1000;
        MetalPhysics physics(config);
        upload(physics, MetalSceneConverter::toBuffers(input));
        physics.step();
        auto output = readback(input, physics);
        ASSERT_EQ(2, output._genomes.size());
        auto const& changed = output._genomes.at(1);
        ASSERT_EQ(1, changed._genes.size());
        ASSERT_EQ(profiles.size() * 256, changed._genes.at(0)._nodes.size());
        auto recoded = MetalSceneConverter::toBuffers(output);
        auto state = physics.getGenomeStates().at(1);
        auto templates = physics.getGenomeNodes();
        auto entries = physics.getGenomeEntries();
        UInt index = state.nodeStart;
        UInt mutations = 0;
        UInt eligible = 0;
        for (UInt i = 0; i < profiles.size(); ++i)
        {
            auto const& original = profiles.at(i);
            auto originalMode = genomeMode(original);
            std::array<UInt, 6> counts{};
            UInt selected = 0;
            for (UInt j = 0; j < 256; ++j)
            {
                auto const& node = changed._genes.at(0)._nodes.at(i * 256 + j);
                auto mode = genomeMode(node._cellType);
                if (originalMode >= 0)
                {
                    ++eligible;
                    ASSERT_GE(mode, 0);
                    ++counts.at(mode);
                    if (mode != originalMode)
                    {
                        ++mutations;
                        ++selected;
                        EXPECT_EQ(expectedModeMutation(original, node._cellType), node._cellType);
                    }
                    else
                    {
                        EXPECT_NE(1, probability);
                        EXPECT_EQ(original, node._cellType);
                    }
                }
                else
                {
                    EXPECT_EQ(original, node._cellType);
                }
                EXPECT_EQ(3, node._color);
                EXPECT_FLOAT_EQ(0.375f, node._neuralNetwork._biases.at(0));
                checkModeTemplate(templates.at(index), recoded.genomeNodes.at(index));
                if (node.getCellType() == CellType_Memory)
                {
                    auto start = templates.at(index).signal.entryStart;
                    EXPECT_FLOAT_EQ(0.25f, entries.at(start).channels[0]);
                    EXPECT_FLOAT_EQ(-0.25f, entries.at(start).channels[7]);
                }
                ++index;
            }
            if (originalMode >= 0)
            {
                EXPECT_NEAR(256 * probability, selected, 45);
                auto modeCount = std::visit(
                    [](auto const& descriptor) -> UInt
                    {
                        if constexpr (requires { descriptor.getMode(); })
                        {
                            return std::variant_size_v<std::decay_t<decltype(descriptor._mode)>>;
                        }
                        return 2;
                    },
                    original);
                for (UInt mode = 0; mode < modeCount; ++mode)
                {
                    if (mode != UInt(originalMode))
                    {
                        EXPECT_GE(counts.at(mode), 10);
                    }
                }
            }
        }
        EXPECT_EQ(0, changed._genes.at(0)._nodes.back()._constructor->_geneIndex);
        EXPECT_FLOAT_EQ(float(mutations) / state.nodeCount, physics.getCreatureStates().at(0).accumulatedMutations);
        EXPECT_GT(eligible, 0);
    }
}

TEST(MetalConstructorBirthTests, cellModeMutationsResetModeDataAndPreserveSharedAttributes)
{
    checkCellModeMutation(1);
}

TEST(MetalConstructorBirthTests, partialCellModeMutationsPreserveUnselectedData)
{
    checkCellModeMutation(0.5f);
}

TEST(MetalConstructorBirthTests, cellModeMutationsRunBeforeCellTypeResets)
{
    auto input = rootScene({NodeDesc().cellType(GeneratorGenomeDesc().mode(SawtoothSignalGenomeDesc().period(73)))});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& genome = input._genomes.at(0);
    genome._mutationRates._cellTypeModeMutation._nodeProbability = 1;
    genome._mutationRates._cellTypeMutation._nodeProbability = 1;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    for (auto const& gene : output._genomes.at(1)._genes)
    {
        EXPECT_NE(CellType_Generator, gene._nodes.at(0).getCellType());
        EXPECT_EQ(defaultGenomeCellType(gene._nodes.at(0).getCellType()), gene._nodes.at(0)._cellType);
    }
    EXPECT_FLOAT_EQ(3, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, cellModeReadbackRejectsInvalidOrDisabledChanges)
{
    CellTypeGenomeDesc sensor = SensorGenomeDesc();
    GenomeNodeTemplate node;
    node.sensor.mode = SENSOR_ENERGY;
    EXPECT_THROW(applyGenomeCellMode(sensor, node, false), std::invalid_argument);
    node.sensor.mode = 4;
    EXPECT_THROW(applyGenomeCellMode(sensor, node, true), std::invalid_argument);
    CellTypeGenomeDesc defender = DefenderGenomeDesc();
    node.signal.mode = 2;
    EXPECT_THROW(applyGenomeCellMode(defender, node, true), std::invalid_argument);
}

TEST(MetalConstructorBirthTests, cellModeMutationPreservesVoidGenomeWithoutMutationCost)
{
    auto input = rootScene({NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(1))});
    input._genomes.at(0)._genes.at(1)._nodes = {NodeDesc().cellType(VoidGenomeDesc()).constructor(ConstructorGenomeDesc().geneIndex(0))};
    input._genomes.at(0)._mutationRates._cellTypeModeMutation._nodeProbability = 1;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0)._genes, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, mutatedModesCreateMatchingNewbornsAndPreserveMemory)
{
    auto profiles = cellModeProfiles();
    ContentDesc input;
    for (UInt i = 0; i < profiles.size() * 4; ++i)
    {
        auto position = RealVector2D{8 + float(i % 16) * 7, 8 + float(i / 16) * 14};
        auto host =
            ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).type(CellDesc()
                                                                           .usableEnergy(1000)
                                                                           .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                           .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0}));
        auto anchor = ObjectDesc().id(2 * i + 2).pos({position.x - 1, position.y}).stiffness(0).type(CellDesc());
        auto genome = GenomeDesc().id(1000 + i % profiles.size()).genes({GeneDesc().nodes({NodeDesc().cellType(profiles.at(i % profiles.size()))})});
        genome._mutationRates._cellTypeModeMutation._nodeProbability = 1;
        input.addCreature({host, anchor}, CreatureDesc().id(2000 + i).mutationState(MutationState_NotMutated), genome);
        input.addConnection(2 * i + 1, 2 * i + 2);
    }
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step();
    auto sourceCount = profiles.size() * 4;
    ASSERT_EQ(sourceCount * 3, physics.getParticles().size());
    auto creatures = physics.getCreatureStates();
    auto cells = physics.getCellStates();
    auto signals = physics.getSignalCells();
    auto sensors = physics.getSensorCells();
    auto muscles = physics.getMuscleCells();
    auto entries = physics.getSignalEntries();
    auto states = physics.getGenomeStates();
    auto templates = physics.getGenomeNodes();
    UInt memories = 0;
    for (UInt i = UInt(sourceCount * 2); i < sourceCount * 3; ++i)
    {
        auto const& child = creatures.at(cells.at(i).creatureIndex);
        auto parent = std::ranges::find(creatures, child.ancestorId, &CreatureStateData::id);
        ASSERT_NE(creatures.end(), parent);
        auto source = std::size_t(parent - creatures.begin());
        ASSERT_LT(source, sourceCount);
        auto const& original = profiles.at(source % profiles.size());
        auto found = std::ranges::find(states, child.genomeId, &GenomeStateData::id);
        ASSERT_NE(states.end(), found);
        auto const& node = templates.at(found->nodeStart);
        GenomeNodeTemplate actual;
        actual.signal = signals.at(i);
        actual.sensor = sensors.at(i);
        actual.muscle = muscles.at(i);
        checkModeTemplate(actual, node);
        auto previousMode = genomeMode(original);
        auto currentMode = signals.at(i).type == SIGNAL_SENSOR_CELL ? sensors.at(i).mode
            : signals.at(i).type == SIGNAL_MUSCLE_CELL              ? muscles.at(i).mode
                                                                    : signals.at(i).mode;
        if (previousMode >= 0)
        {
            EXPECT_NE(UInt(previousMode), currentMode);
            EXPECT_FLOAT_EQ(1, parent->accumulatedMutations);
        }
        else
        {
            EXPECT_FLOAT_EQ(0, parent->accumulatedMutations);
        }
        if (node.signal.type == SIGNAL_MEMORY_CELL)
        {
            ++memories;
            EXPECT_EQ(0x1357, signals.at(i).channelMask);
            EXPECT_EQ(1, signals.at(i).entryCount);
            EXPECT_FLOAT_EQ(0.25f, entries.at(signals.at(i).entryStart).channels[0]);
            EXPECT_FLOAT_EQ(-0.25f, entries.at(signals.at(i).entryStart).channels[7]);
        }
    }
    EXPECT_EQ(memories * MEMORY_ENTRY_LIMIT, entries.size());
    EXPECT_EQ(16, memories);
    EXPECT_NO_THROW(readback(input, physics));
}

namespace
{
    CellTypeGenomeDesc expectedPropertyEnumChanges(CellTypeGenomeDesc original, CellTypeGenomeDesc const& changed)
    {
        std::visit(
            [&](auto& descriptor)
            {
                using Type = std::decay_t<decltype(descriptor)>;
                auto const& next = std::get<Type>(changed);
                if constexpr (std::is_same_v<Type, SensorGenomeDesc>)
                {
                    descriptor._autoTrigger = !descriptor._autoTrigger;
                    descriptor._tagForAttackers = !descriptor._tagForAttackers;
                }
                else if constexpr (std::is_same_v<Type, GeneratorGenomeDesc>)
                {
                    descriptor._additive = !descriptor._additive;
                }
                else if constexpr (std::is_same_v<Type, MemoryGenomeDesc>)
                {
                    descriptor._channelBitMask ^= 65535;
                }
                if constexpr (requires { descriptor.getMode(); })
                {
                    std::visit(
                        [&](auto& mode)
                        {
                            using Mode = std::decay_t<decltype(mode)>;
                            auto const& nextMode = std::get<Mode>(next._mode);
                            if constexpr (requires { mode._restrictToColors; })
                            {
                                mode._restrictToColors ^= 1023;
                            }
                            if constexpr (requires { mode._restrictToLineage; })
                            {
                                EXPECT_NE(mode._restrictToLineage, nextMode._restrictToLineage);
                                EXPECT_GE(nextMode._restrictToLineage, 0);
                                EXPECT_LT(nextMode._restrictToLineage, LineageRestriction_Count);
                                mode._restrictToLineage = nextMode._restrictToLineage;
                            }
                            if constexpr (requires { mode._readOnly; })
                            {
                                mode._readOnly = !mode._readOnly;
                            }
                            if constexpr (requires { mode._oneway; })
                            {
                                mode._oneway = !mode._oneway;
                            }
                        },
                        descriptor._mode);
                }
            },
            original);
        return original;
    }
}

TEST(MetalConstructorBirthTests, propertyEnumMutationsRetainNumbersAndCountEachFieldOnce)
{
    auto profiles = cellModeProfiles();
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& genome = input._genomes.at(0);
    std::vector<NodeDesc> nodes;
    for (auto const& profile : profiles)
    {
        nodes.insert(nodes.end(), 64, NodeDesc().cellType(profile));
    }
    nodes.back()._constructor = ConstructorGenomeDesc().geneIndex(0).autoTriggerInterval(std::nullopt);
    genome._genes = {GeneDesc().nodes(nodes)};
    genome._mutationRates._cellTypePropertiesMutations.at(0) = CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(0).enumChangeProbability(1);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step();
    auto output = readback(input, physics);
    auto const& changed = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(nodes.size(), changed.size());
    auto recoded = MetalSceneConverter::toBuffers(output);
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    for (UInt i = 0; i < changed.size(); ++i)
    {
        auto const& original = profiles.at(i / 64);
        EXPECT_EQ(genomeMode(original), genomeMode(changed.at(i)._cellType));
        EXPECT_EQ(expectedPropertyEnumChanges(original, changed.at(i)._cellType), changed.at(i)._cellType);
        checkModeTemplate(templates.at(state.nodeStart + i), recoded.genomeNodes.at(state.nodeStart + i));
    }
    for (UInt i = 0; i < buffers.genomeEntries.size(); ++i)
    {
        for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
        {
            EXPECT_FLOAT_EQ(buffers.genomeEntries.at(i).channels[channel], entries.at(i).channels[channel]);
        }
    }
    EXPECT_NEAR(26.0f / 30, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6f);
}

TEST(MetalConstructorBirthTests, numericPropertyMutationsReadBackAllModesAndPreserveSharedParents)
{
    auto profiles = cellModeProfiles();
    profiles.at(1) = DepotGenomeDesc().storageLimit(500);
    auto input = rootScene({NodeDesc()});
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto& genome = input._genomes.at(0);
    std::vector<NodeDesc> nodes;
    for (auto const& profile : profiles)
    {
        nodes.insert(nodes.end(), 128, NodeDesc().cellType(profile));
    }
    nodes.back()._constructor = ConstructorGenomeDesc().geneIndex(0).autoTriggerInterval(std::nullopt);
    genome._genes = {GeneDesc().nodes(nodes)};
    genome._mutationRates._cellTypePropertiesMutations.at(0) =
        CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(0.15f).enumChangeProbability(0);
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0), output._genomes.at(0));
    auto const& changed = output._genomes.at(1)._genes.at(0)._nodes;
    ASSERT_EQ(nodes.size(), changed.size());
    auto recoded = MetalSceneConverter::toBuffers(output);
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    UInt changedDepots = 0;
    UInt changedMemories = 0;
    for (UInt i = 0; i < changed.size(); ++i)
    {
        auto const& original = profiles.at(i / 128);
        auto const& node = templates.at(state.nodeStart + i);
        EXPECT_EQ(genomeMode(original), genomeMode(changed.at(i)._cellType));
        checkModeTemplate(node, recoded.genomeNodes.at(state.nodeStart + i));
        if (changed.at(i).getCellType() == CellType_Depot)
        {
            auto value = std::get<DepotGenomeDesc>(changed.at(i)._cellType)._storageLimit;
            EXPECT_GE(value, 0);
            EXPECT_LE(value, 1000);
            EXPECT_FLOAT_EQ(value, node.signal.depotLimit);
            changedDepots += value != 500;
        }
        if (changed.at(i).getCellType() == CellType_Generator)
        {
            EXPECT_GE(node.signal.minimum, -2);
            EXPECT_LE(node.signal.maximum, 2);
            EXPECT_LE(node.signal.minimum, node.signal.maximum);
            EXPECT_GE(node.signal.period, 1);
            EXPECT_LE(node.signal.period, 100);
            EXPECT_GE(node.signal.timeOffset, 0);
            EXPECT_LE(node.signal.timeOffset, 100);
        }
        if (changed.at(i).getCellType() == CellType_Memory)
        {
            auto const& memory = std::get<MemoryGenomeDesc>(changed.at(i)._cellType);
            ASSERT_EQ(node.signal.entryCount, memory._signalEntries.size());
            for (UInt j = 0; j < node.signal.entryCount; ++j)
            {
                for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
                {
                    auto value = entries.at(node.signal.entryStart + j).channels[channel];
                    EXPECT_FLOAT_EQ(value, memory._signalEntries.at(j)._channels.at(channel));
                    EXPECT_GE(value, -2);
                    EXPECT_LE(value, 2);
                }
            }
            changedMemories += original != changed.at(i)._cellType;
        }
    }
    for (UInt i = 0; i < buffers.genomeEntries.size(); ++i)
    {
        for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
        {
            EXPECT_FLOAT_EQ(buffers.genomeEntries.at(i).channels[channel], entries.at(i).channels[channel]);
        }
    }
    EXPECT_GT(changedDepots, 120);
    EXPECT_GT(changedMemories, 500);
    EXPECT_GT(physics.getCreatureStates().at(0).accumulatedMutations, 0);
}

TEST(MetalConstructorBirthTests, memoryPropertyMutationsResizePrivateStorageWithinCapacity)
{
    auto memory = MemoryGenomeDesc()
                      .mode(SignalRecorderGenomeDesc().readOnly(false).numWrittenSignalEntries(1))
                      .signalEntries({SignalEntryGenomeDesc().channels({1.9f, -1.9f, 0.5f, -0.5f, 0.25f, -0.25f, 0.75f, -0.75f})});
    auto input = rootScene(std::vector<NodeDesc>(512, NodeDesc().cellType(memory)));
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._cellTypePropertiesMutations.at(0) =
        CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(64).enumChangeProbability(0);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 100000;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0), output._genomes.at(0));
    auto const& nodes = output._genomes.at(1)._genes.at(0)._nodes;
    auto states = physics.getGenomeStates();
    EXPECT_EQ(512 * MEMORY_ENTRY_LIMIT, states.at(1).entryCount);
    auto templates = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    UInt empty = 0;
    UInt full = 0;
    UInt clipped = 0;
    for (UInt i = 0; i < nodes.size(); ++i)
    {
        auto const& node = templates.at(states.at(1).nodeStart + i);
        auto const& changed = std::get<MemoryGenomeDesc>(nodes.at(i)._cellType);
        auto const& mode = std::get<SignalRecorderGenomeDesc>(changed._mode);
        ASSERT_EQ(node.signal.entryCount, changed._signalEntries.size());
        EXPECT_GE(mode._numWrittenSignalEntries, 0);
        EXPECT_LE(mode._numWrittenSignalEntries, int(changed._signalEntries.size()));
        empty += changed._signalEntries.empty();
        full += changed._signalEntries.size() == MEMORY_ENTRY_LIMIT;
        for (UInt j = 0; j < changed._signalEntries.size(); ++j)
        {
            for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
            {
                auto value = entries.at(node.signal.entryStart + j).channels[channel];
                EXPECT_FLOAT_EQ(value, changed._signalEntries.at(j)._channels.at(channel));
                EXPECT_GE(value, -2);
                EXPECT_LE(value, 2);
                clipped += value == -2 || value == 2;
            }
        }
    }
    EXPECT_GT(empty, 100);
    EXPECT_GT(full, 100);
    EXPECT_GT(clipped, 1000);
    for (UInt i = 0; i < buffers.genomeEntries.size(); ++i)
    {
        for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
        {
            EXPECT_FLOAT_EQ(buffers.genomeEntries.at(i).channels[channel], entries.at(i).channels[channel]);
        }
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, propertyAndTypeMutationsPackNewAndRetainedMemoryWithoutAliasing)
{
    auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.75f, -0.5f, 0, 0, 0, 0, 0, 0})});
    std::vector<NodeDesc> nodes;
    for (UInt i = 0; i < 1024; ++i)
    {
        nodes.push_back(i % 2 == 0 ? NodeDesc() : NodeDesc().cellType(memory));
    }
    auto input = rootScene(nodes);
    input._genomes.at(0)._genes.resize(1);
    auto& rates = input._genomes.at(0)._mutationRates;
    rates._cellTypePropertiesMutations.at(0) = CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(2).enumChangeProbability(0);
    rates._cellTypeMutation._nodeProbability = 0.5f;
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    auto buffers = MetalSceneConverter::toBuffers(input);
    upload(physics, buffers);
    physics.step();
    auto output = readback(input, physics);
    auto state = physics.getGenomeStates().at(1);
    auto templates = physics.getGenomeNodes();
    auto entries = physics.getGenomeEntries();
    UInt created = 0;
    UInt retained = 0;
    UInt memories = 0;
    for (UInt i = 0; i < nodes.size(); ++i)
    {
        auto const& node = templates.at(state.nodeStart + i);
        if (node.signal.type != SIGNAL_MEMORY_CELL)
        {
            continue;
        }
        ++memories;
        if (i % 2 == 0)
        {
            ++created;
            EXPECT_EQ(0, node.signal.entryCount);
            for (UInt j = 0; j < MEMORY_ENTRY_LIMIT; ++j)
            {
                for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
                {
                    EXPECT_FLOAT_EQ(0, entries.at(node.signal.entryStart + j).channels[channel]);
                }
            }
        }
        else
        {
            ++retained;
            EXPECT_EQ(MEMORY_STORAGE, node.signal.mode);
            EXPECT_EQ(node.signal.entryCount, std::get<MemoryGenomeDesc>(output._genomes.at(1)._genes.at(0)._nodes.at(i)._cellType)._signalEntries.size());
        }
    }
    EXPECT_GT(created, 5);
    EXPECT_GT(retained, 150);
    EXPECT_EQ(memories * MEMORY_ENTRY_LIMIT, state.entryCount);
    for (UInt i = 0; i < buffers.genomeEntries.size(); ++i)
    {
        EXPECT_FLOAT_EQ(buffers.genomeEntries.at(i).channels[0], entries.at(i).channels[0]);
    }
    EXPECT_NO_THROW(MetalSceneConverter::toBuffers(output));
}

TEST(MetalConstructorBirthTests, twoPropertyEnumPassesRestoreFlagsAndAccumulateBothCosts)
{
    auto input =
        rootScene(std::vector<NodeDesc>(128, NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc().readOnly(false)).channelBitMask(0x1357))));
    input._genomes.at(0)._genes.resize(1);
    for (auto& rate : input._genomes.at(0)._mutationRates._cellTypePropertiesMutations)
    {
        rate = CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(0).enumChangeProbability(1);
    }
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0)._genes, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(4, physics.getCreatureStates().at(0).accumulatedMutations);
}

TEST(MetalConstructorBirthTests, propertyRatesWithNoChangesCloneWithoutMutationCost)
{
    auto input = rootScene({NodeDesc().cellType(SensorGenomeDesc().mode(DetectCreatureGenomeDesc().minNumCells(70000).maxNumCells(90000)))});
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._cellTypePropertiesMutations.at(0) =
        CellTypePropertiesMutationDesc().nodeProbability(1).valueChangeSigma(0).enumChangeProbability(0);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    MetalPhysics physics(allocationSettings());
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    EXPECT_EQ(input._genomes.at(0)._genes, output._genomes.at(1)._genes);
    EXPECT_FLOAT_EQ(0, physics.getCreatureStates().at(0).accumulatedMutations);
    EXPECT_EQ(65535, physics.getSensorCells().back().minNumCells);
    EXPECT_EQ(65535, physics.getSensorCells().back().maxNumCells);
}

TEST(MetalConstructorBirthTests, propertyReadbackRequiresCompleteFiniteMemoryStorage)
{
    auto cell = CellTypeGenomeDesc(MemoryGenomeDesc());
    GenomeNodeTemplate node;
    node.signal.type = SIGNAL_MEMORY_CELL;
    node.signal.entryStart = 0;
    node.signal.entryCount = 1;
    EXPECT_THROW(applyGenomeCellProperties(cell, node, {}), std::invalid_argument);
    std::vector<SignalEntryData> entries(MEMORY_ENTRY_LIMIT);
    entries.at(0).channels[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(applyGenomeCellProperties(cell, node, entries), std::invalid_argument);
}

TEST(MetalConstructorBirthTests, partialPropertySelectionCountsOnlySelectedNumericChanges)
{
    auto input = rootScene(std::vector<NodeDesc>(768, NodeDesc().cellType(DepotGenomeDesc().storageLimit(500))));
    input._genomes.at(0)._genes.resize(1);
    input._genomes.at(0)._mutationRates._cellTypePropertiesMutations.at(0) =
        CellTypePropertiesMutationDesc().nodeProbability(0.5f).valueChangeSigma(0.05f).enumChangeProbability(0);
    input._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto config = allocationSettings();
    config.newLineageThreshold = 1000;
    MetalPhysics physics(config);
    upload(physics, MetalSceneConverter::toBuffers(input));
    physics.step();
    auto output = readback(input, physics);
    UInt selected = 0;
    double delta = 0;
    for (auto const& node : output._genomes.at(1)._genes.at(0)._nodes)
    {
        auto value = std::get<DepotGenomeDesc>(node._cellType)._storageLimit;
        EXPECT_GT(value, 0);
        EXPECT_LT(value, 1000);
        selected += value != 500;
        delta += std::abs(value - 500) * 0.004;
    }
    EXPECT_GT(selected, 300);
    EXPECT_LT(selected, 460);
    EXPECT_NEAR(delta / 768, physics.getCreatureStates().at(0).accumulatedMutations, 1e-6);
}

TEST(MetalConstructorBirthTests, removedSensorSlotsAreRecycledWithNewIdentityRandomStreams)
{
    auto input = scene(std::vector<NodeDesc>(8, NodeDesc().cellType(SensorGenomeDesc().autoTrigger(false))));
    input.addCreature({ObjectDesc().id(99).pos({90, 90}).type(CellDesc().cellType(SensorDesc().autoTrigger(false)))});
    auto config = settings();
    config.enableSensors = true;
    config.enableInstantCellRemoval = true;
    auto buffers = MetalSceneConverter::toBuffers(input);
    buffers.cellStates.at(2).state = BIOLOGY_INSTANT_DYING;
    MetalPhysics physics(config);
    upload(physics, buffers);
    auto oldSlot = physics.getSceneView().sensorCellIndices[2];
    auto oldStream = physics.getSensorRandomState(2);
    physics.step();
    ASSERT_EQ(3, physics.getParticles().size());
    auto firstView = physics.getSceneView();
    EXPECT_NE(oldSlot, firstView.sensorCellIndices[2]);
    EXPECT_EQ(4, firstView.sensorCells.size());
    for (UInt step = 0; step < 64 && physics.getParticles().size() < 4; ++step)
    {
        physics.step();
    }
    auto view = physics.getSceneView();
    ASSERT_EQ(4, view.particles.size());
    EXPECT_EQ(oldSlot, view.sensorCellIndices[3]);
    EXPECT_EQ(4, view.sensorCells.size());
    auto id = view.objectEnergies[3].id;
    auto expected = makeRandom(config.randomSeed ^ id ^ 0xd1b54a32d192ed03ull, id);
    auto actual = physics.getSensorRandomState(3);
    EXPECT_EQ(0, std::memcmp(&expected, &actual, sizeof(actual)));
    EXPECT_NE(0, std::memcmp(&oldStream, &actual, sizeof(actual)));
    checkGraph(physics);
}

TEST(MetalConstructorBirthTests, genomeHeadroomKeepsMutationResultsIdenticalToExactCapacity)
{
    for (auto count : {2, 17, 65})
    {
        SCOPED_TRACE(count);
        std::vector<NodeDesc> nodes(count, NodeDesc().referenceAngle(17));
        nodes.back()._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
            .signalEntries({SignalEntryGenomeDesc().channels({0.75f, -0.5f, 0, 0, 0, 0, 0, 0})});
        auto input = rootScene(nodes);
        input._creatures.at(0)._mutationState = MutationState_NotMutated;
        input._genomes.at(0)._mutationRates._neuronMutations.at(0)._nodeProbability = 0.5f;
        auto config = allocationSettings();
        config.randomSeed = 17;
        MetalPhysics reserved(config);
        config.genomeGrowthReserveBytes = 0;
        MetalPhysics exact(config);
        auto buffers = MetalSceneConverter::toBuffers(input);
        upload(reserved, buffers);
        upload(exact, buffers);
        auto initial = reserved.getSceneView().genomeNodes.data();
        for (int step = 0; step < 8; ++step)
        {
            reserved.step();
            exact.step();
            EXPECT_EQ(readback(input, exact), readback(input, reserved));
        }
        EXPECT_GT(reserved.getGenomeStates().size(), input._genomes.size());
        if (count == 2)
        {
            EXPECT_EQ(initial, reserved.getSceneView().genomeNodes.data());
        }
    }
}
