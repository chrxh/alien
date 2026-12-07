#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numbers>

#include <gtest/gtest.h>

#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalPhysicsSettingsConverter.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

#include <Persister/Interface/SerializerService.h>

using namespace AlienMetal;

TEST(MetalSceneTests, metaMutationSettingsPreserveEverySigmaAndItsOperator)
{
    SimulationParameters parameters;
    std::array fields{
        &parameters.neuronsMetaMutationsSigma.value,
        &parameters.connectionsMetaMutationsSigma.value,
        &parameters.cellTypePropertiesMetaMutationsSigma.value,
        &parameters.geometryMetaMutationsSigma.value,
        &parameters.cellTypeModeMetaMutationsSigma.value,
        &parameters.cellTypeMetaMutationsSigma.value,
        &parameters.customizationMetaMutationsSigma.value,
        &parameters.voidMetaMutationsSigma.value,
        &parameters.extendGeneMetaMutationsSigma.value,
        &parameters.addNodeMetaMutationsSigma.value,
        &parameters.trimGeneMetaMutationsSigma.value,
        &parameters.deleteNodeMetaMutationsSigma.value,
        &parameters.copyNodeSectionMetaMutationsSigma.value,
        &parameters.moveNodeSectionMetaMutationsSigma.value,
        &parameters.rollOutGeneMetaMutationsSigma.value,
        &parameters.compactGeneMetaMutationsSigma.value,
        &parameters.addGeneMetaMutationsSigma.value,
        &parameters.duplicateGeneMetaMutationsSigma.value,
        &parameters.deleteGeneMetaMutationsSigma.value,
        &parameters.swapGeneMetaMutationsSigma.value,
        &parameters.constructorMetaMutationsSigma.value};
    ASSERT_EQ(META_MUTATION_COUNT, fields.size());
    for (UInt i = 0; i < fields.size(); ++i)
    {
        *fields.at(i) = float(i + 1) * 0.01f;
    }
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    for (UInt i = 0; i < fields.size(); ++i)
    {
        EXPECT_FLOAT_EQ(*fields.at(i), settings.genomeMetaMutationSigmas.at(i));
    }
}

namespace
{
    ContentDesc createScene()
    {
        return ContentDesc().objects(
            {ObjectDesc()
                 .id(900000000001ull)
                 .pos({15.5f, 8})
                 .vel({1, 0})
                 .stiffness(0.5f)
                 .color(3)
                 .type(SolidDesc().energy(42))
                 .connections({ConnectionDesc().objectId(900000000002ull).distance(1).angleFromPrevious(360)}),
             ObjectDesc()
                 .id(900000000002ull)
                 .pos({1.5f, 8})
                 .vel({-1, 0})
                 .isStatic(true)
                 .color(4)
                 .type(FreeCellDesc().age(123))
                 .connections({ConnectionDesc().objectId(900000000001ull).distance(1).angleFromPrevious(360)})});
    }
}

TEST(MetalSceneTests, ownedUploadPreservesCompleteSceneAndGpuTrajectory)
{
    auto scene = createScene();
    CellDesc cell;
    cell._rawEnergy = 37;
    cell._usableEnergy = 123;
    cell._age = 19;
    cell._neuralNetwork._weights.at(7) = NeuralNetWeight::fromRawValue(-17);
    cell._neuralNetwork._biases.at(2) = 0.25f;
    cell._neuralActivity._signals.at(3) = -0.5f;
    cell._neuralActivity._memory.at(1) = 0.75f;
    cell._constructor = ConstructorDesc().geneIndex(1).autoTriggerInterval(1).provideEnergy(ProvideEnergy_Free);
    scene.addCreature(
        {ObjectDesc().pos({7, 3}).color(5).type(cell)},
        CreatureDesc(),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc().color(2)})}));
    scene._energies.push_back(EnergyDesc().pos({8, 12}).vel({0.1f, 0.2f}).energy(1000).color(6));
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.worldWidth = 16;
    settings.worldHeight = 16;
    settings.enableFusion = true;
    settings.fusionVelocity = 0;
    settings.enableSameCreatureConstruction = true;
    settings.enableGenomeMutation = true;
    settings.enableNeuralSignals = true;
    settings.enableEnergySplitting = true;
    settings.energySplitProbability = 1;
    settings.particleSplitEnergy.fill(400);
    MetalPhysics borrowed(settings);
    borrowed.setParticles(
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
    borrowed.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    MetalPhysics owned(settings);
    owned.setScene(std::move(buffers));
    auto expected = scene;
    auto actual = scene;
    for (int step = 0; step < 4; ++step)
    {
        expected = MetalSceneConverter::updateOwnedScene(std::move(expected), borrowed.getSceneView(), borrowed.getEnergyIds(), true);
        actual = MetalSceneConverter::updateOwnedScene(std::move(actual), owned.getSceneView(), owned.getEnergyIds(), true);
        EXPECT_EQ(expected, actual) << "GPU step " << step;
        borrowed.step();
        owned.step();
    }
    EXPECT_EQ(4u, actual._energies.size());
}

TEST(MetalSceneTests, ownedUploadRetainsDefaultsForAbsentOptionalPlanes)
{
    SceneBuffers buffers;
    buffers.particles = {{{10, 20}, {0.2f, 0.1f}, 1, 0, 0, 0}};
    buffers.nextEntityId = 2;
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(std::move(buffers));
    EXPECT_EQ(SOLID_PARTICLE, physics.getParticleProperties().at(0).type);
    EXPECT_EQ(1u, physics.getObjectEnergies().at(0).id);
    auto network = physics.getNeuralNetworks().at(0);
    for (UInt row = 0; row < NEURAL_OUTPUT_COUNT; ++row)
    {
        EXPECT_FLOAT_EQ(0, network.biases[row]);
        EXPECT_EQ(NEURAL_IDENTITY, network.activationFunctions[row]);
        for (UInt col = 0; col < NEURAL_INPUT_COUNT; ++col)
        {
            EXPECT_EQ(row == col ? 32 : 0, network.weights[row * NEURAL_INPUT_COUNT + col]);
        }
    }
    physics.step();
    EXPECT_NEAR(10.02f, physics.getParticles().at(0).position.x, 0.0001f);
    EXPECT_NEAR(20.01f, physics.getParticles().at(0).position.y, 0.0001f);
}

TEST(MetalSceneTests, packedNetworksShareOnlyBitIdenticalDefaultsAndPreserveEveryObjectType)
{
    constexpr UInt COUNT = 1024;
    SceneBuffers buffers;
    buffers.particles.resize(COUNT);
    buffers.properties.resize(COUNT);
    buffers.objectEnergies.resize(COUNT);
    buffers.neuralNetworks.resize(COUNT);
    for (UInt i = 0; i < COUNT; ++i)
    {
        buffers.particles.at(i).position = {float(i % 32) * 3 + 2, float(i / 32) * 3 + 2};
        auto type = i % 4;
        buffers.properties.at(i) = {type, type == CELL_PARTICLE ? 42u : 0u, 0, 0};
        buffers.objectEnergies.at(i).id = 1000 + i;
        buffers.objectEnergies.at(i).usableEnergy = 100;
    }
    buffers.neuralNetworks.at(0).biases[0] = -0.0f;
    buffers.neuralNetworks.at(1).weights[17] = -13;
    buffers.neuralNetworks.at(3).weights[1] = 5;
    std::vector<NeuralNetworkData> expected(buffers.neuralNetworks.begin(), buffers.neuralNetworks.end());
    buffers.nextEntityId = 1000 + COUNT;
    PhysicsSettings config;
    config.enableNeuralSignals = true;
    MetalPhysics physics(config);
    physics.setScene(std::move(buffers));
    for (int frame = 0; frame < 2; ++frame)
    {
        auto view = physics.getSceneView();
        ASSERT_EQ(COUNT, view.neuralNetworkIndices.size());
        ASSERT_EQ(4, view.neuralNetworks.size());
        ASSERT_TRUE(view.hasCompleteNeuralNetworks());
        auto dense = physics.getNeuralNetworks();
        ASSERT_EQ(COUNT, dense.size());
        for (UInt i = 0; i < COUNT; ++i)
        {
            EXPECT_EQ(0, std::memcmp(&expected.at(i), &dense.at(i), sizeof(NeuralNetworkData))) << i;
            EXPECT_EQ(0, std::memcmp(&expected.at(i), &view.getNeuralNetwork(i), sizeof(NeuralNetworkData))) << i;
        }
        auto invalid = view;
        std::vector<UInt> badIndices(view.neuralNetworkIndices.begin(), view.neuralNetworkIndices.end());
        badIndices.at(0) = UInt(view.neuralNetworks.size());
        invalid.neuralNetworkIndices = badIndices;
        EXPECT_THROW(invalid.getNeuralNetwork(0), std::invalid_argument);
        invalid.neuralNetworkIndices = view.neuralNetworkIndices.first(COUNT - 1);
        EXPECT_FALSE(invalid.hasCompleteNeuralNetworks());
        physics.step();
    }
}

TEST(MetalSceneTests, largeOwnedPlanesPreserveEveryObjectAndNeuralPayloadAfterGpuUpload)
{
    constexpr UInt COUNT = 66000;
    SceneBuffers buffers;
    buffers.particles.resize(COUNT);
    buffers.properties.resize(COUNT);
    buffers.objectEnergies.resize(COUNT);
    buffers.neuralNetworks.resize(COUNT);
    for (UInt i = 0; i < COUNT; ++i)
    {
        buffers.particles.at(i) = {{1 + float(i % 512) * 2, 1 + float(i / 512) * 2}, {0.1f, 0.2f}, 1, 0, 0, 0};
        buffers.properties.at(i) = {SOLID_PARTICLE, 0, 0, 0, i % COLOR_COUNT};
        buffers.objectEnergies.at(i).id = 1000 + i;
        buffers.objectEnergies.at(i).energy = float(10 + i % 7);
        buffers.neuralNetworks.at(i).weights[1] = Int8(int(i % 64) - 32);
        buffers.neuralNetworks.at(i).biases[0] = float(i % 16) / 32;
    }
    buffers.nextEntityId = 1000 + COUNT;
    PhysicsSettings settings;
    settings.worldWidth = 2048;
    settings.worldHeight = 512;
    settings.enableFusion = true;
    settings.fusionVelocity = 0;
    MetalPhysics physics(settings);
    physics.setScene(std::move(buffers));
    physics.step();
    auto particles = physics.getParticles();
    auto properties = physics.getParticleProperties();
    auto energies = physics.getObjectEnergies();
    auto networks = physics.getNeuralNetworks();
    ASSERT_EQ(COUNT, particles.size());
    ASSERT_EQ(COUNT, networks.size());
    for (UInt i = 0; i < COUNT; ++i)
    {
        EXPECT_NEAR(1 + float(i % 512) * 2 + 0.01f, particles.at(i).position.x, 0.0001f);
        EXPECT_NEAR(1 + float(i / 512) * 2 + 0.02f, particles.at(i).position.y, 0.0001f);
        EXPECT_EQ(i % COLOR_COUNT, properties.at(i).color);
        EXPECT_EQ(1000 + i, energies.at(i).id);
        EXPECT_FLOAT_EQ(float(10 + i % 7), energies.at(i).energy);
        EXPECT_EQ(int(i % 64) - 32, int(networks.at(i).weights[1]));
        EXPECT_FLOAT_EQ(float(i % 16) / 32, networks.at(i).biases[0]);
    }
}

TEST(MetalSceneTests, nonCellReadbackStillValidatesOptionalCellPlanesAndEnergy)
{
    auto input = createScene();
    auto buffers = MetalSceneConverter::toBuffers(input);
    SceneView view{
        .particles = buffers.particles,
        .connections = buffers.connections,
        .properties = buffers.properties,
        .objectEnergies = buffers.objectEnergies,
        .cellStates = buffers.cellStates,
        .neuralStates = buffers.neuralStates};
    EXPECT_EQ(input, MetalSceneConverter::updateOwnedScene(input, view, {}));
    buffers.cellStates.at(1).flags = ~UInt(0);
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, {}), std::invalid_argument);
    buffers.cellStates.at(1) = CellStateData{};
    view.cellStates = {};
    buffers.neuralStates.at(0).activity.signals[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, {}), std::invalid_argument);
    buffers.neuralStates.at(0) = NeuralStateData{};
    buffers.objectEnergies.at(1).usableEnergy = -1;
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(input, view, {}), std::invalid_argument);
}

TEST(MetalSceneTests, ownedReadbackReusesConnectionStorageAndUpdatesGraphValues)
{
    auto scene = createScene();
    auto buffers = MetalSceneConverter::toBuffers(scene);
    auto firstStorage = scene._objects.at(0)._connections.data();
    auto secondStorage = scene._objects.at(1)._connections.data();
    buffers.particles.at(0).position = {3, 4};
    buffers.connections.at(0).distance = 2;
    SceneView view{
        .particles = buffers.particles, .connections = buffers.connections, .properties = buffers.properties, .objectEnergies = buffers.objectEnergies};
    scene = MetalSceneConverter::updateOwnedScene(std::move(scene), view, {});
    EXPECT_EQ(firstStorage, scene._objects.at(0)._connections.data());
    EXPECT_EQ(secondStorage, scene._objects.at(1)._connections.data());
    EXPECT_EQ(RealVector2D(3, 4), scene._objects.at(0)._pos);
    EXPECT_FLOAT_EQ(2, scene._objects.at(0)._connections.at(0)._distance);
    EXPECT_EQ(900000000002ull, scene._objects.at(0)._connections.at(0)._objectId);
    EXPECT_EQ(900000000001ull, scene._objects.at(1)._connections.at(0)._objectId);
}

TEST(MetalSceneTests, ownedReadbackRemapsBirthsAndRemovalsForEveryGpuOrdering)
{
    auto object = [](uint64_t id) { return ObjectDesc().id(id).pos({float(id), 10}).stiffness(0.5f).color(3).type(FreeCellDesc().energy(100)); };
    auto original = ContentDesc().objects({object(10), object(20), object(30), object(40)}).energies({EnergyDesc().id(701).energy(100)});
    auto expected = ContentDesc().objects({object(10), object(30), object(50)}).energies({EnergyDesc().id(702).pos({20, 20}).energy(150)});
    for (size_t i = 0; i < expected._objects.size(); ++i)
    {
        expected._objects.at(i)._connections = {
            ConnectionDesc().objectId(expected._objects.at((i + 1) % expected._objects.size())._id).distance(2).angleFromPrevious(360)};
    }
    std::array<size_t, 3> order{0, 1, 2};
    do
    {
        auto gpuScene = expected;
        for (size_t i = 0; i < order.size(); ++i)
        {
            gpuScene._objects.at(i) = expected._objects.at(order.at(i));
        }
        auto buffers = MetalSceneConverter::toBuffers(gpuScene);
        SceneView view{
            .particles = buffers.particles,
            .connections = buffers.connections,
            .properties = buffers.properties,
            .objectEnergies = buffers.objectEnergies,
            .energies = buffers.energies};
        EXPECT_EQ(expected, MetalSceneConverter::updateOwnedScene(original, view, buffers.energyIds, true));
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(original, view, buffers.energyIds), std::invalid_argument);
        auto staticRemoval = original;
        staticRemoval._objects.at(1)._isStatic = true;
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(staticRemoval, view, buffers.energyIds, true), std::invalid_argument);
        auto id = buffers.energyIds.at(0);
        buffers.energyIds.at(0) = 20;
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(original, view, buffers.energyIds, true), std::invalid_argument);
        buffers.energyIds.at(0) = id;
        auto position = buffers.particles.at(0).position;
        buffers.particles.at(0).position.x = std::numeric_limits<float>::quiet_NaN();
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(original, view, buffers.energyIds, true), std::invalid_argument);
        buffers.particles.at(0).position = position;
        buffers.objectEnergies.at(1).id = buffers.objectEnergies.at(0).id;
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(original, view, buffers.energyIds, true), std::invalid_argument);
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST(MetalSceneTests, energyFlowSettingsAndDigestorMetadataRoundTrip)
{
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue[3] = 17;
    parameters.normalCellEnergy.value[3] = 123;
    parameters.maxRawEnergyConductivity.value[3] = 2.5f;
    parameters.numLayers = 1;
    parameters.minCellEnergy.layerValues[0].enabled = true;
    parameters.minCellEnergy.layerValues[0].value[3] = 27;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableCellEnergyFlow);
    EXPECT_FLOAT_EQ(17, config.minCellEnergy.at(3));
    EXPECT_FLOAT_EQ(123, config.normalCellEnergy.at(3));
    EXPECT_FLOAT_EQ(2.5f, config.maxRawEnergyConductivity.at(3));
    ASSERT_EQ(1, config.layers.size());
    EXPECT_TRUE(config.layers.at(0).minCellEnergyEnabled);
    EXPECT_FLOAT_EQ(27, config.layers.at(0).minCellEnergy.at(3));
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).color(3).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(0.75f)))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_FLOAT_EQ(0.75f, buffers.cellStates.at(0).rawEnergyConductivity);
    buffers.cellStates.at(0).rawEnergyConductivity = 0.25f;
    MetalSceneConverter::updateScene(
        scene,
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        buffers.energies,
        buffers.energyIds,
        buffers.cellStates,
        buffers.creatureStates);
    EXPECT_FLOAT_EQ(0.25f, std::get<DigestorDesc>(scene._objects.at(0).getCellRef()._cellType)._rawEnergyConductivity);
    auto original = scene;
    buffers.cellStates.at(0).rawEnergyConductivity = 1.5f;
    EXPECT_THROW(
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates),
        std::invalid_argument);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, energyFlowRecognizesFinishedConstructorsAndConnectedOffspring)
{
    for (int variant = 0; variant < 8; ++variant)
    {
        auto constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).lastConstructedCellId(2);
        auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})});
        auto offspring = CellDesc().nodeIndex(0).concatenationIndex(0).branchIndex(0);
        if (variant == 1)
        {
            genome._genes.clear();
        }
        if (variant == 2)
        {
            genome._genes.at(0)._nodes.clear();
        }
        if (variant == 3)
        {
            constructor._geneIndex = 1;
        }
        if (variant == 4)
        {
            constructor._separation = true;
        }
        if (variant == 5)
        {
            constructor._numBranches = 2;
        }
        if (variant == 6)
        {
            constructor._numConcatenations = 2;
        }
        auto scene = ContentDesc().addCreature(
            {ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().constructor(constructor).usableEnergy(400)),
             ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(offspring.usableEnergy(200)),
             ObjectDesc().id(3).pos({20, 41}).stiffness(0).type(CellDesc().usableEnergy(200))},
            CreatureDesc(),
            genome);
        if (variant != 7)
        {
            scene.addConnection(1, 2);
        }
        else
        {
            scene.addConnection(1, 3);
        }
        auto buffers = MetalSceneConverter::toBuffers(scene);
        PhysicsSettings config;
        config.enableCellEnergyFlow = true;
        MetalPhysics physics(config);
        physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies, buffers.cellStates, buffers.creatureStates);
        physics.step();
        EXPECT_FLOAT_EQ(variant >= 4 ? 402 : 398, physics.getObjectEnergies().at(0).usableEnergy) << variant;
    }
}

TEST(MetalSceneTests, connectionsUseBufferIndicesAndPreserveLargeIds)
{
    auto scene = createScene();
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ((std::vector<std::uint64_t>{900000000001ull, 900000000002ull}), buffers.objectIds);
    ASSERT_EQ(2, buffers.particles.size());
    EXPECT_EQ(0, buffers.particles.at(0).connectionStart);
    EXPECT_EQ(1, buffers.particles.at(1).connectionStart);
    EXPECT_EQ(1, buffers.particles.at(0).connectionCount);
    EXPECT_EQ(1, buffers.connections.at(0).particleIndex);
    EXPECT_EQ(0, buffers.connections.at(1).particleIndex);
    EXPECT_EQ(360, buffers.connections.at(0).angleFromPrevious);
    EXPECT_EQ(STATIC_PARTICLE, buffers.particles.at(1).flags);
}

TEST(MetalSceneTests, depotStorageRoundTripsThroughGpuAndSerialization)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).color(3).type(CellDesc()
                                                            .headCell(true)
                                                            .usableEnergy(150)
                                                            .cellType(DepotDesc().storageLimit(3).storedUsableEnergy(1.5f))
                                                            .neuralNetwork(NeuralNetDesc().bias(0, 1)))},
        CreatureDesc().lineageId(12345));
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_FLOAT_EQ(1.5f, buffers.signalCells.at(0).depotStored);
    EXPECT_EQ(12345, buffers.creatureStates.at(0).lineageId);
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableDepots && config.enableCommunication);
    MetalPhysics physics(config);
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
        buffers.signalEntries);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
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
        physics.getSignalEntries());
    EXPECT_FLOAT_EQ(148.5f, scene._objects.at(0).getCellRef()._usableEnergy);
    EXPECT_FLOAT_EQ(3, std::get<DepotDesc>(scene._objects.at(0).getCellRef()._cellType)._storedUsableEnergy);
    EXPECT_EQ(12345, scene._creatures.at(0)._lineageId);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, communicationMapsSignedLineageIdsAndReceiverFilters)
{
    NeuralNetDesc senderNetwork;
    std::fill(senderNetwork._weights.begin(), senderNetwork._weights.end(), NeuralNetWeight(0));
    senderNetwork.bias(0, 1).bias(1, 0.5f).bias(2, 0.75f).bias(3, 0.5f);
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).color(2).type(
            CellDesc().frontAngle(0).cellType(CommunicatorDesc().mode(SenderDesc().range(10).oneway(false))).neuralNetwork(senderNetwork))},
        CreatureDesc().lineageId(-42));
    scene.addCreature(
        {ObjectDesc().id(2).pos({22, 40}).type(CellDesc().frontAngle(0).activationTime(100).cellType(
            CommunicatorDesc().mode(ReceiverDesc().restrictToColors(1 << 2).restrictToLineage(LineageRestriction_RelatedLineage))))},
        CreatureDesc().lineageId(-42));
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    for (int iteration = 0; iteration < 2; ++iteration)
    {
        auto buffers = MetalSceneConverter::toBuffers(scene);
        EXPECT_EQ(std::uint32_t(-42), buffers.creatureStates.at(0).lineageId);
        MetalPhysics physics(config);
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
            buffers.signalEntries);
        physics.step();
        MetalSceneConverter::updateScene(
            scene,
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
            physics.getSignalEntries());
        EXPECT_FLOAT_EQ(iteration == 0 ? 0.75f : 0.0f, scene._objects.at(1).getCellRef()._neuralActivity._signals.at(2));
        EXPECT_EQ(-42, scene._creatures.at(0)._lineageId);
        scene._creatures.at(1)._lineageId = 17;
    }
    auto json = SerializerService::get().serializeToJson(scene._objects.at(1), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(1), restored);
}

TEST(MetalSceneTests, invalidCommunicatorReadbackDoesNotPartiallyChangeLineage)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellType(CommunicatorDesc().mode(ReceiverDesc())))}, CreatureDesc().lineageId(7));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.creatureStates.at(0).lineageId = 99;
    buffers.signalCells.at(0).mode = COMMUNICATOR_SENDER;
    EXPECT_THROW(
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries),
        std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers.signalCells.at(0).mode = COMMUNICATOR_RECEIVER;
    buffers.signalCells.at(0).lineageRestriction = 3;
    EXPECT_THROW(
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries),
        std::invalid_argument);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, generatorPulseStateAndConfigurationRoundTripWithSerialization)
{
    auto generator = GeneratorDesc().mode(SawtoothSignalDesc().period(9)).minValue(-0.5f).maxValue(1.5f).timeOffset(3).numPulses(-3).additive(true);
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).type(CellDesc().headCell(true).cellType(generator).neuralNetwork(NeuralNetDesc().bias(0, 0.25f)))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(std::uint32_t(-3), buffers.signalCells.at(0).numPulses);
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableSignalCellFunctions);
    MetalPhysics physics(config);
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
        buffers.signalEntries);
    physics.step(7);
    MetalSceneConverter::updateScene(
        scene,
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
        physics.getSignalEntries());
    auto const& cell = scene._objects.at(0).getCellRef();
    generator._numPulses = 0;
    EXPECT_EQ(generator, std::get<GeneratorDesc>(cell._cellType));
    EXPECT_NEAR(1.0833333f, cell._neuralActivity._signals.at(0), 1.0e-4f);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, allMemoryModesRoundTripStorageAndProcessState)
{
    std::vector<SignalEntryDesc> entries{
        SignalEntryDesc().channels({0.25f, 0.75f, 0, 0, 0, 0, 0, 0}), SignalEntryDesc().channels({0.5f, 0.5f, 0, 0, 0, 0, 0, 0})};
    std::vector<MemoryModeDesc> modes{
        SignalDelayDesc().delay(2).numSignalEntriesInitialized(2).ringBufferIndex(1),
        SignalRecorderDesc().readOnly(true).numWrittenSignalEntries(2),
        SignalStorageDesc().readOnly(true),
        SignalIntegratorDesc().newSignalWeight(0.25f)};
    std::vector<ObjectDesc> objects;
    for (int i = 0; i < 4; ++i)
    {
        objects.push_back(ObjectDesc()
                              .id(i + 1)
                              .pos({20.0f + 3 * float(i), 40})
                              .type(CellDesc()
                                        .headCell(true)
                                        .cellType(MemoryDesc().mode(modes.at(i)).signalEntries(entries).channelBitMask(2))
                                        .neuralNetwork(NeuralNetDesc().bias(0, 0.5f).bias(1, 0.25f))));
    }
    auto scene = ContentDesc().addCreature(objects);
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(4 * MEMORY_ENTRY_LIMIT, buffers.signalEntries.size());
    PhysicsSettings config;
    config.enableNeuralSignals = true;
    config.enableSignalCellFunctions = true;
    MetalPhysics physics(config);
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
        buffers.signalEntries);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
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
        physics.getSignalEntries());
    auto expected = std::vector<float>{0.5f, 0.75f, 0.5f, 0.25f};
    for (int i = 0; i < 4; ++i)
    {
        auto const& cell = scene._objects.at(i).getCellRef();
        auto const& memory = std::get<MemoryDesc>(cell._cellType);
        EXPECT_EQ(i == 3 ? 1 : 2, memory._signalEntries.size());
        EXPECT_FLOAT_EQ(expected.at(i), cell._neuralActivity._signals.at(1));
        auto json = SerializerService::get().serializeToJson(scene._objects.at(i), false);
        ObjectDesc restored;
        SerializerService::get().deserializeFromJson(restored, json);
        EXPECT_EQ(scene._objects.at(i), restored);
    }
    EXPECT_EQ(0, std::get<SignalDelayDesc>(std::get<MemoryDesc>(scene._objects.at(0).getCellRef()._cellType)._mode)._ringBufferIndex);
    EXPECT_EQ(1, std::get<SignalRecorderDesc>(std::get<MemoryDesc>(scene._objects.at(1).getCellRef()._cellType)._mode)._numReadSignalEntries);
}

TEST(MetalSceneTests, invalidMemoryReadbackAndStoredChannelDimensionsAreAtomic)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(
        CellDesc().cellType(MemoryDesc().mode(SignalDelayDesc().delay(2)).signalEntries({SignalEntryDesc(), SignalEntryDesc()})))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    auto original = scene;
    for (int variant = 0; variant < 4; ++variant)
    {
        auto cells = buffers.signalCells;
        auto entries = buffers.signalEntries;
        if (variant == 0)
        {
            cells.at(0).mode = MEMORY_STORAGE;
        }
        if (variant == 1)
        {
            cells.at(0).entryCount = 33;
        }
        if (variant == 2)
        {
            cells.at(0).entryStart = 1;
        }
        if (variant == 3)
        {
            entries.at(0).channels[0] = std::numeric_limits<float>::quiet_NaN();
        }
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                scene,
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.energies,
                buffers.energyIds,
                buffers.cellStates,
                buffers.creatureStates,
                buffers.neuralStates,
                cells,
                entries),
            std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
    std::get<MemoryDesc>(scene._objects.at(0).getCellRef()._cellType)._signalEntries.at(0)._channels.clear();
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, unwrittenDelaySlotsNormalizeUndefinedFloatsAndPreserveInitializedHistory)
{
    std::vector<SignalEntryDesc> entries(3);
    entries.at(0)._channels.at(0) = 0.75f;
    entries.at(1)._channels.at(0) = std::numeric_limits<float>::quiet_NaN();
    entries.at(1)._channels.at(1) = 0.5f;
    entries.at(2)._channels.at(0) = std::numeric_limits<float>::infinity();
    auto memory = MemoryDesc().mode(SignalDelayDesc().delay(3).numSignalEntriesInitialized(1).ringBufferIndex(1)).signalEntries(entries);
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellType(memory))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_FLOAT_EQ(0.75f, buffers.signalEntries.at(0).channels[0]);
    EXPECT_FLOAT_EQ(0, buffers.signalEntries.at(1).channels[0]);
    EXPECT_FLOAT_EQ(0.5f, buffers.signalEntries.at(1).channels[1]);
    EXPECT_FLOAT_EQ(0, buffers.signalEntries.at(2).channels[0]);
    std::get<MemoryDesc>(scene._objects.at(0).getCellRef()._cellType)._signalEntries.at(0)._channels.at(0) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, neuralNetworksActivityAndEventsRoundTripThroughGpuAndSerialization)
{
    NeuralNetDesc network;
    network.weight(0, 0, -3.2f).bias(0, 0.25f).connectionWeight(1, -0.5f);
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).type(CellDesc()
                                                   .neuralNetwork(network)
                                                   .neuralActivity(NeuralActivityDesc().signals({0.5f, 0, 0, 0, 0, 0, 0, 0}).memory({0.2f, -0.3f, 0.4f, -0.5f}))
                                                   .event(CellEvent_Attacked)
                                                   .eventCounter(2)
                                                   .eventPos({30, 40}))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(1, buffers.neuralNetworks.size());
    EXPECT_EQ(network._weights.at(0).rawValue, buffers.neuralNetworks.at(0).weights[0]);
    EXPECT_FLOAT_EQ(-0.5f, buffers.neuralNetworks.at(0).connectionWeights[1]);
    PhysicsSettings config;
    config.enableNeuralSignals = true;
    config.enableCellEvents = true;
    MetalPhysics physics(config);
    physics.setParticles(
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        buffers.cellStates,
        buffers.creatureStates,
        buffers.neuralNetworks,
        buffers.neuralStates);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds(),
        physics.getCellStates(),
        physics.getCreatureStates(),
        physics.getNeuralStates());
    auto const& cell = scene._objects.at(0).getCellRef();
    EXPECT_EQ(network, cell._neuralNetwork);
    EXPECT_FLOAT_EQ(0.25f, cell._neuralActivity._signals.at(0));
    EXPECT_EQ((std::vector<float>{0.2f, -0.3f, 0.4f, -0.5f}), cell._neuralActivity._memory);
    EXPECT_EQ(159, cell._highlightIntensity);
    EXPECT_EQ(1, cell._eventCounter);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, invalidNeuralReadbackAndDescriptionDimensionsAreAtomic)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(CellDesc())});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    auto original = scene;
    for (int variant = 0; variant < 4; ++variant)
    {
        auto bad = buffers.neuralStates;
        if (variant == 0)
        {
            bad.at(0).activity.memory[0] = std::numeric_limits<float>::quiet_NaN();
        }
        if (variant == 1)
        {
            bad.at(0).eventCounter = 256;
        }
        if (variant == 2)
        {
            bad.push_back(bad.at(0));
        }
        if (variant == 3)
        {
            bad.at(0).event = CELL_EVENT_COUNT;
        }
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                scene,
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.energies,
                buffers.energyIds,
                buffers.cellStates,
                buffers.creatureStates,
                bad),
            std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
    scene._objects.at(0).getCellRef()._neuralNetwork._weights.pop_back();
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
    scene = original;
    scene._objects.at(0).getCellRef()._neuralActivity._memory.clear();
    auto malformed = scene;
    EXPECT_THROW(
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates),
        std::invalid_argument);
    EXPECT_EQ(malformed, scene);
}

TEST(MetalSceneTests, convertedDigestorSettingsPreserveTelemetryBeforeConversion)
{
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
    parameters.maxRawEnergyConversion.value[3] = 0.2f;
    NeuralNetDesc network;
    std::fill(network._weights.begin(), network._weights.end(), NeuralNetWeight(0));
    network.weight(0, NEURAL_NET_OUTPUTS + TelemetryInputs::Energy, 1);
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).color(3).type(
        CellDesc().headCell(true).rawEnergy(10).neuralNetwork(network).cellType(DigestorDesc().rawEnergyConductivity(0)))});
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableNeuralSignals && config.enableCellEvents && config.enableDigestorConversion);
    EXPECT_FLOAT_EQ(0.2f, config.maxRawEnergyConversion.at(3));
    auto buffers = MetalSceneConverter::toBuffers(scene);
    MetalPhysics physics(config);
    physics.setParticles(
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        buffers.cellStates,
        buffers.creatureStates,
        buffers.neuralNetworks,
        buffers.neuralStates);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds(),
        physics.getCellStates(),
        physics.getCreatureStates(),
        physics.getNeuralStates());
    auto const& cell = scene._objects.at(0).getCellRef();
    EXPECT_FLOAT_EQ(1, cell._neuralActivity._signals.at(0));
    EXPECT_FLOAT_EQ(101.2f, cell._usableEnergy);
    EXPECT_FLOAT_EQ(8.8f, cell._rawEnergy);
    EXPECT_EQ(1, cell._age);
}

TEST(MetalSceneTests, roundTripPreservesSceneMetadata)
{
    auto scene = createScene();
    scene._energies.push_back(EnergyDesc().pos({4, 5}).energy(30));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.objectIds);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, updatesFollowIdsAfterObjectsAreReordered)
{
    auto scene = createScene();
    auto buffers = MetalSceneConverter::toBuffers(scene);
    std::ranges::reverse(scene._objects);
    buffers.particles.at(0).position = {4, 5};
    buffers.particles.at(0).velocity = {6, 7};
    MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.objectIds);
    EXPECT_EQ((RealVector2D{4, 5}), scene._objects.at(1)._pos);
    EXPECT_EQ((RealVector2D{6, 7}), scene._objects.at(1)._vel);
    EXPECT_EQ(900000000001ull, scene._objects.at(1)._id);
    EXPECT_EQ(3, scene._objects.at(1)._color);
}

TEST(MetalSceneTests, rejectsDuplicateAndMissingReferences)
{
    auto scene = createScene();
    scene._objects.at(1)._id = scene._objects.at(0)._id;
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
    scene = createScene();
    scene._objects.at(0)._connections.at(0)._objectId = 123;
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, rejectsInvalidReadbackWithoutPartiallyUpdatingScene)
{
    auto scene = createScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.particles.at(0).position = {4, 5};
    buffers.particles.at(1).velocity.x = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers = MetalSceneConverter::toBuffers(scene);
    buffers.objectIds.at(1) = buffers.objectIds.at(0);
    EXPECT_THROW(MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, metalReadbackCanBeSerializedAsAlienContent)
{
    auto scene = createScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.worldWidth = 16;
    settings.worldHeight = 16;
    settings.timestepSize = 0.125f;
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties);
    physics.step(4);
    MetalSceneConverter::updateDescription(scene, physics.getParticles(), buffers.objectIds);
    EXPECT_NE(original._objects.at(0)._pos, scene._objects.at(0)._pos);
    EXPECT_EQ(original._objects.at(0)._connections, scene._objects.at(0)._connections);
    EXPECT_EQ(original._objects.at(0)._type, scene._objects.at(0)._type);

    auto& serializer = SerializerService::get();
    for (auto const& object : scene._objects)
    {
        auto json = serializer.serializeToJson(object, false);
        ObjectDesc restored;
        serializer.deserializeFromJson(restored, json);
        EXPECT_EQ(object, restored);
    }
}

TEST(MetalSceneTests, propertiesPreserveObjectTypesAndCreatureIdentity)
{
    auto scene = createScene();
    scene._objects.at(0)._type = CellDesc().creatureId(0xfedcba9876543210ull).constructionId(17);
    scene._objects.at(0)._sticky = true;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(2, buffers.properties.size());
    EXPECT_EQ(CELL_PARTICLE, buffers.properties.at(0).type);
    EXPECT_EQ(0x76543210u, buffers.properties.at(0).creatureIdLow);
    EXPECT_EQ(0xfedcba98u, buffers.properties.at(0).creatureIdHigh);
    EXPECT_EQ(17, buffers.properties.at(0).constructionId);
    EXPECT_EQ(3, buffers.properties.at(0).color);
    EXPECT_EQ(STICKY_PARTICLE, buffers.particles.at(0).flags);
    EXPECT_EQ(FREE_CELL_PARTICLE, buffers.properties.at(1).type);
}

TEST(MetalSceneTests, fluidSceneConversionUsesTypedSphProperties)
{
    auto scene = ContentDesc().objects(
        {ObjectDesc().id(10).pos({8, 8}).type(FluidDesc().energy(123).glow(0.5f)), ObjectDesc().id(20).pos({9, 8}).type(SolidDesc().energy(456))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.enableFluidForces = true;
    settings.smoothingLength = 1;
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties);
    physics.step();
    MetalSceneConverter::updateDescription(scene, physics.getParticles(), buffers.objectIds);
    EXPECT_LT(scene._objects.at(0)._vel.x, 0);
    EXPECT_GT(scene._objects.at(1)._vel.x, 0);
    EXPECT_FLOAT_EQ(0.1f / (4 * std::numbers::pi_v<float>), physics.getDensities().at(0));
    EXPECT_FLOAT_EQ(2 / std::numbers::pi_v<float>, physics.getDensities().at(1));
    EXPECT_EQ(123, scene._objects.at(0).getFluidRef()._energy);
    EXPECT_EQ(0.5f, scene._objects.at(0).getFluidRef()._glow);
    EXPECT_EQ(456, scene._objects.at(1).getSolidRef()._energy);
}

TEST(MetalSceneTests, graphReadbackPreservesLargeIdsAfterObjectReordering)
{
    auto scene = createScene();
    auto buffers = MetalSceneConverter::toBuffers(scene);
    std::ranges::reverse(scene._objects);
    auto expected = scene;
    buffers.particles.at(0).position = {4, 5};
    expected._objects.at(1)._pos = {4, 5};
    MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.connections, buffers.objectIds);
    EXPECT_EQ(expected, scene);
    EXPECT_EQ(900000000002ull, scene._objects.at(1)._connections.at(0)._objectId);
}

TEST(MetalSceneTests, tornBondsAreRemovedFromSerializedAlienObjects)
{
    auto scene = createScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.worldWidth = 16;
    settings.worldHeight = 16;
    settings.enableBondBreaking = true;
    settings.maxBindingDistance.fill(1.5f);
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties);
    physics.step();
    MetalSceneConverter::updateDescription(scene, physics.getParticles(), physics.getConnectionStorage(), buffers.objectIds);
    for (std::size_t i = 0; i < scene._objects.size(); ++i)
    {
        auto const& object = scene._objects.at(i);
        EXPECT_TRUE(object._connections.empty());
        EXPECT_EQ(original._objects.at(i)._id, object._id);
        EXPECT_EQ(original._objects.at(i)._type, object._type);
        auto json = SerializerService::get().serializeToJson(object, false);
        ObjectDesc restored;
        SerializerService::get().deserializeFromJson(restored, json);
        EXPECT_EQ(object, restored);
    }
}

TEST(MetalSceneTests, invalidGraphReadbackLeavesTheWholeSceneUntouched)
{
    auto scene = createScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.particles.at(0).position = {4, 5};
    buffers.connections.at(1).particleIndex = UInt(buffers.particles.size());
    EXPECT_THROW(MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.connections, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers = MetalSceneConverter::toBuffers(scene);
    buffers.particles.at(0).position = {4, 5};
    buffers.particles.at(1).connectionStart = 0;
    EXPECT_THROW(MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.connections, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers = MetalSceneConverter::toBuffers(scene);
    buffers.particles.at(0).position = {4, 5};
    buffers.connections.at(1).angleFromPrevious = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.connections, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, graphReadbackIgnoresUnusedBufferCapacity)
{
    auto scene = createScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.connections.push_back({INVALID_INDEX, -1, -1});
    MetalSceneConverter::updateDescription(scene, buffers.particles, buffers.connections, buffers.objectIds);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, energyReadbackFollowsStableIdsAndSurvivesSerialization)
{
    auto scene = createScene();
    scene._energies = {
        EnergyDesc().id(900000000003ull).pos({127, 1}).vel({3, -2}).energy(10).color(7), EnergyDesc().id(900000000004ull).pos({5, 6}).energy(8).color(2)};
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ((std::vector<std::uint64_t>{900000000003ull, 900000000004ull}), buffers.energyIds);
    MetalPhysics physics(PhysicsSettings{});
    physics.setEnergyParticles(buffers.energies);
    physics.step();
    std::ranges::reverse(scene._energies);
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), buffers.energyIds);
    EXPECT_FLOAT_EQ(127.3f, scene._energies.at(1)._pos.x);
    EXPECT_FLOAT_EQ(0.8f, scene._energies.at(1)._pos.y);
    EXPECT_EQ(7, scene._energies.at(1)._color);
    EXPECT_FLOAT_EQ(10, scene._energies.at(1)._energy);
    for (auto const& energy : scene._energies)
    {
        auto json = SerializerService::get().serializeToJson(energy, false);
        EnergyDesc restored;
        SerializerService::get().deserializeFromJson(restored, json);
        EXPECT_EQ(energy, restored);
    }
}

TEST(MetalSceneTests, invalidEnergyReadbackDoesNotPartiallyModifyTheScene)
{
    ContentDesc scene;
    scene._energies = {EnergyDesc().id(1).pos({1, 2}).energy(5), EnergyDesc().id(2).pos({3, 4}).energy(6)};
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.energies.at(0).position = {10, 11};
    buffers.energies.at(1).energy = -1;
    EXPECT_THROW(MetalSceneConverter::updateEnergies(scene, buffers.energies, buffers.energyIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers = MetalSceneConverter::toBuffers(scene);
    buffers.energyIds.at(1) = 1;
    EXPECT_THROW(MetalSceneConverter::updateEnergies(scene, buffers.energies, buffers.energyIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    scene._energies.at(1)._id = 1;
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, mergedEnergyReadbackRemovesOnlyDeletedIds)
{
    ContentDesc scene;
    scene._energies = {
        EnergyDesc().id(900000000001ull).pos({10.1f, 10}).energy(2).color(3),
        EnergyDesc().id(900000000002ull).pos({10.4f, 10}).energy(6).color(4),
        EnergyDesc().id(900000000003ull).pos({20, 20}).energy(7).color(5)};
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.enableEnergyMerging = true;
    MetalPhysics physics(settings);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds);
    physics.step();
    std::ranges::reverse(scene._energies);
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), physics.getEnergyIds());
    ASSERT_EQ(2, scene._energies.size());
    EXPECT_EQ(900000000003ull, scene._energies.at(0)._id);
    EXPECT_EQ(900000000002ull, scene._energies.at(1)._id);
    EXPECT_FLOAT_EQ(8, scene._energies.at(1)._energy);
    EXPECT_EQ(4, scene._energies.at(1)._color);
    auto json = SerializerService::get().serializeToJson(scene._energies.at(1), false);
    EnergyDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._energies.at(1), restored);
}

TEST(MetalSceneTests, energySubsetReadbackValidatesBeforeRemovingAnyId)
{
    ContentDesc scene;
    scene._energies = {EnergyDesc().id(1).energy(2), EnergyDesc().id(2).energy(6)};
    auto original = scene;
    std::vector energies{EnergyParticle{{10, 10}, {0, 0}, 8, 0}};
    EXPECT_THROW(MetalSceneConverter::updateEnergies(scene, energies, std::array<std::uint64_t, 1>{3}), std::invalid_argument);
    EXPECT_EQ(original, scene);
    MetalSceneConverter::updateEnergies(scene, {}, {});
    EXPECT_TRUE(scene._energies.empty());
}

TEST(MetalSceneTests, absorptionRoundTripUpdatesRawEnergyAndPreservesCellMetadata)
{
    auto scene = ContentDesc().addCreature({ObjectDesc()
                                                .id(1)
                                                .pos({10.4f, 10.4f})
                                                .isStatic(true)
                                                .type(CellDesc().usableEnergy(1000).rawEnergy(4).cellType(DigestorDesc().rawEnergyConductivity(1)))});
    scene._energies = {EnergyDesc().id(2).pos({10.4f, 10.4f}).energy(10)};
    auto expected = scene;
    expected._objects.at(0).getCellRef()._rawEnergy = 14;
    expected._energies.clear();
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(1, buffers.objectEnergies.size());
    EXPECT_EQ(ENERGY_DIGESTOR, buffers.objectEnergies.at(0).flags);
    PhysicsSettings settings;
    settings.enableEnergyAbsorption = true;
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds);
    physics.step();
    MetalSceneConverter::updateObjectEnergies(scene, physics.getObjectEnergies(), buffers.objectIds);
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), physics.getEnergyIds());
    EXPECT_EQ(expected, scene);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, objectEnergyReadbackValidatesBeforeMutationAndFollowsIds)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).type(CellDesc().usableEnergy(1000).rawEnergy(4).cellState(CellState_UnderConstruction))});
    scene._objects.push_back(ObjectDesc().id(2).type(FreeCellDesc().energy(100).age(42)));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(ENERGY_UNDER_CONSTRUCTION, buffers.objectEnergies.at(0).flags);
    buffers.objectEnergies.at(0).energy = 7;
    buffers.objectEnergies.at(1).energy = -1;
    EXPECT_THROW(MetalSceneConverter::updateObjectEnergies(scene, buffers.objectEnergies, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers.objectEnergies.at(1).energy = 110;
    std::ranges::reverse(scene._objects);
    MetalSceneConverter::updateObjectEnergies(scene, buffers.objectEnergies, buffers.objectIds);
    EXPECT_EQ(2, scene._objects.at(0)._id);
    EXPECT_FLOAT_EQ(110, scene._objects.at(0).getFreeCellRef()._energy);
    EXPECT_EQ(42, scene._objects.at(0).getFreeCellRef()._age);
    EXPECT_FLOAT_EQ(7, scene._objects.at(1).getCellRef()._rawEnergy);
    EXPECT_FLOAT_EQ(1000, scene._objects.at(1).getCellRef()._usableEnergy);
    EXPECT_EQ(CellState_UnderConstruction, scene._objects.at(1).getCellRef()._cellState);
}

TEST(MetalSceneTests, splitChildrenUseIdsBeyondObjectsAndSerializeAsEnergies)
{
    ContentDesc scene;
    scene._objects = {ObjectDesc().id(900000000001ull).pos({30, 30}).type(SolidDesc())};
    scene._energies = {EnergyDesc().id(1).pos({10, 10}).energy(80).color(7)};
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(900000000002ull, buffers.nextEntityId);
    PhysicsSettings settings;
    settings.enableEnergySplitting = true;
    settings.energySplitProbability = 1;
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    physics.step();
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), physics.getEnergyIds(), true);
    ASSERT_EQ(2, scene._energies.size());
    EXPECT_EQ(1, scene._energies.at(0)._id);
    EXPECT_EQ(900000000002ull, scene._energies.at(1)._id);
    for (auto const& energy : scene._energies)
    {
        EXPECT_FLOAT_EQ(40, energy._energy);
        EXPECT_EQ(7, energy._color);
        auto json = SerializerService::get().serializeToJson(energy, false);
        EnergyDesc restored;
        SerializerService::get().deserializeFromJson(restored, json);
        EXPECT_EQ(energy, restored);
    }
}

TEST(MetalSceneTests, newEnergyReadbackRejectsDuplicateAndObjectIdsBeforeMutation)
{
    auto scene = createScene();
    scene._energies = {EnergyDesc().id(1).energy(80)};
    auto original = scene;
    std::vector energies{EnergyParticle{{10, 10}, {0, 0}, 40, 0}, EnergyParticle{{10, 10}, {0, 0}, 40, 0}};
    EXPECT_THROW(MetalSceneConverter::updateEnergies(scene, energies, std::array<std::uint64_t, 2>{1, 900000000001ull}, true), std::invalid_argument);
    EXPECT_EQ(original, scene);
    EXPECT_THROW(MetalSceneConverter::updateEnergies(scene, energies, std::array<std::uint64_t, 2>{1, 1}, true), std::invalid_argument);
    EXPECT_EQ(original, scene);
    scene._energies.at(0)._id = scene._objects.at(0)._id;
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, radiationReadbackPreservesCellMetadataAndSerializesBothPools)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({40, 40}).type(CellDesc().usableEnergy(1000).rawEnergy(50).age(5))});
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings settings;
    settings.enableRadiation = true;
    settings.enableCellAging = true;
    settings.radiationProbability = 1;
    settings.radiationType1Strength.fill(0.1f);
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    physics.step();
    MetalSceneConverter::updateObjectEnergies(scene, physics.getObjectEnergies(), buffers.objectIds);
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), physics.getEnergyIds(), true);
    ASSERT_EQ(1, scene._energies.size());
    auto const& cell = scene._objects.at(0).getCellRef();
    EXPECT_LT(cell._usableEnergy, 1000);
    EXPECT_LT(cell._rawEnergy, 50);
    EXPECT_EQ(6, cell._age);
    EXPECT_NEAR(1050, cell._usableEnergy + cell._rawEnergy + scene._energies.at(0)._energy, 1.0e-3f);
    original._objects.at(0).getCellRef()._usableEnergy = cell._usableEnergy;
    original._objects.at(0).getCellRef()._rawEnergy = cell._rawEnergy;
    original._objects.at(0).getCellRef()._age = 6;
    EXPECT_EQ(original._objects, scene._objects);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, usableEnergyValidationAndUnsignedAgeReadbackArePreserved)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).type(CellDesc().usableEnergy(1000).age(5))});
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.objectEnergies.at(0).usableEnergy = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::updateObjectEnergies(scene, buffers.objectEnergies, buffers.objectIds), std::invalid_argument);
    EXPECT_EQ(original, scene);
    buffers = MetalSceneConverter::toBuffers(scene);
    buffers.objectEnergies.at(0).age = std::numeric_limits<UInt>::max();
    MetalSceneConverter::updateObjectEnergies(scene, buffers.objectEnergies, buffers.objectIds);
    EXPECT_EQ(-1, scene._objects.at(0).getCellRef()._age);
    EXPECT_EQ(std::numeric_limits<UInt>::max(), MetalSceneConverter::toBuffers(scene).objectEnergies.at(0).age);
}

TEST(MetalSceneTests, externalEnergyPoolAndBackflowParametersAreConverted)
{
    SimulationParameters parameters;
    parameters.externalEnergy.value = 123;
    parameters.externalEnergyBackflowLimit.value = 456;
    parameters.externalEnergyBackflowFactor.value[3] = 0.75f;
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_FLOAT_EQ(123, settings.externalEnergy);
    EXPECT_FLOAT_EQ(456, settings.externalEnergyBackflowLimit);
    EXPECT_FLOAT_EQ(0.75f, settings.externalEnergyBackflowFactor.at(3));
    EXPECT_FLOAT_EQ(0, settings.externalEnergyBackflowFactor.at(2));
}

TEST(MetalSceneTests, simulationParametersMapSourceGeometryAnglesAndMotion)
{
    SimulationParameters parameters;
    parameters.numSources = 2;
    parameters.timestepSize.value = 1;
    parameters.sourcePosition.sourceValues[0] = {127.9f, 30};
    parameters.sourceVelocity.sourceValues[0] = {1, 0};
    parameters.sourceCircularRadius.sourceValues[0] = 0;
    parameters.sourceRelativeStrength.sourceValues[0].value = 0.2f;
    parameters.sourcePosition.sourceValues[1] = {90, 90};
    parameters.sourceShapeType.sourceValues[1] = SourceShapeType_Rectangular;
    parameters.sourceRectangularRect.sourceValues[1] = {8, 16};
    parameters.sourceRadiationAngle.sourceValues[1] = {.value = 33, .enabled = true};
    parameters.sourceRelativeStrength.sourceValues[1].value = 0.3f;
    parameters.numLayers = 1;
    parameters.layerPosition.layerValues[0] = {90, 90};
    parameters.layerCoreRadius.layerValues[0] = 1;
    parameters.disableRadiationSources.layerValues[0] = true;
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    ASSERT_EQ(2, settings.sources.size());
    EXPECT_FLOAT_EQ(0, settings.sources.at(0).radius);
    EXPECT_FLOAT_EQ(0.2f, settings.sources.at(0).relativeStrength);
    EXPECT_EQ(RECTANGULAR_SOURCE, settings.sources.at(1).shape);
    EXPECT_FLOAT_EQ(8, settings.sources.at(1).rect.x);
    EXPECT_FLOAT_EQ(16, settings.sources.at(1).rect.y);
    EXPECT_TRUE(settings.sources.at(1).angleEnabled);
    EXPECT_FLOAT_EQ(33, settings.sources.at(1).angle);
    MetalPhysics physics(settings);
    physics.step();
    EXPECT_NEAR(0.9f, physics.getSourcePositions().at(0).x, 1.0e-4f);
    EXPECT_EQ((std::vector<UInt>{1, 0}), physics.getActiveSourceFlags());
}

TEST(MetalSceneTests, sourceInflowRatesAndNewParticlesRoundTripIntoTheDescription)
{
    SimulationParameters parameters;
    parameters.numSources = 1;
    parameters.sourcePosition.sourceValues[0] = {40, 40};
    parameters.sourceRelativeStrength.sourceValues[0].value = 1;
    parameters.externalEnergy.value = 100;
    parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
    parameters.externalEnergyInflowForSources.value[3] = 25;
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_FLOAT_EQ(25, settings.externalEnergyInflowForSources.at(3));
    EXPECT_FLOAT_EQ(0, settings.externalEnergyInflowForSources.at(0));
    MetalPhysics physics(settings);
    physics.step();
    ContentDesc scene;
    MetalSceneConverter::updateEnergies(scene, physics.getEnergyParticles(), physics.getEnergyIds(), true);
    ASSERT_EQ(2, scene._energies.size());
    EXPECT_EQ(3, scene._energies.at(0)._color);
    EXPECT_FLOAT_EQ(12.5f, scene._energies.at(0)._energy);
    EXPECT_NE(scene._energies.at(0)._id, scene._energies.at(1)._id);
    EXPECT_FLOAT_EQ(75, physics.getExternalEnergy());
}

TEST(MetalSceneTests, invalidSourceSettingsFailBeforeSimulationConstruction)
{
    SimulationParameters parameters;
    parameters.numSources = MAX_SOURCES + 1;
    EXPECT_THROW(MetalPhysicsSettingsConverter::convert({128, 128}, parameters), std::invalid_argument);
    PhysicsSettings settings;
    settings.sources.resize(SOURCE_LIMIT + 1);
    EXPECT_THROW(MetalPhysics{settings}, std::invalid_argument);
    settings.sources.resize(1);
    settings.sources.at(0).rect.x = -1;
    EXPECT_THROW(MetalPhysics{settings}, std::invalid_argument);
}

TEST(MetalSceneTests, transformedFreeCellsJoinTheDescriptionAndPreserveExistingMetadata)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(7).pos({20, 20}).isStatic(true).color(2).type(CellDesc().usableEnergy(77).rawEnergy(33).age(5))});
    scene._energies = {EnergyDesc().id(100).pos({80, 80}).vel({0.2f, 0.1f}).energy(175).color(3)};
    auto original = scene;
    SimulationParameters parameters;
    parameters.particleTransformationAllowed.value = true;
    parameters.normalCellEnergy.value[3] = 175;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableEnergyTransformation);
    EXPECT_FLOAT_EQ(175, config.normalCellEnergy.at(3));
    config.enableEnergySplitting = false;
    config.enableRadiation = false;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    MetalPhysics physics(config);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds());
    ASSERT_EQ(2, scene._objects.size());
    EXPECT_EQ(original._objects.at(0), scene._objects.at(0));
    EXPECT_TRUE(scene._energies.empty());
    auto const& born = scene._objects.at(1);
    EXPECT_EQ(buffers.nextEntityId, born._id);
    EXPECT_EQ(3, born._color);
    EXPECT_EQ(ObjectType_FreeCell, born.getObjectType());
    EXPECT_FLOAT_EQ(175, born.getFreeCellRef()._energy);
    EXPECT_EQ(0, born.getFreeCellRef()._age);
    EXPECT_FLOAT_EQ(physics.getParticles().at(1).stiffness, born._stiffness);
    auto json = SerializerService::get().serializeToJson(born, false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(born, restored);
}

TEST(MetalSceneTests, growingSceneReadbackRejectsInvalidObjectsWithoutPartialUpdates)
{
    ContentDesc scene;
    scene._objects = {ObjectDesc().id(7).pos({20, 20}).type(FreeCellDesc().energy(100))};
    scene._energies = {EnergyDesc().id(100).pos({80, 80}).energy(100)};
    auto original = scene;
    std::vector particles{Particle{{20, 20}, {}, 1, 0, 0, 0}, Particle{{80, 80}, {}, 0.5f, 0, 0, 0}};
    std::vector properties{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}};
    std::vector energies{ObjectEnergy{100, 0, 0, 0, 7}, ObjectEnergy{100, 0, 0, 0, 101}};
    for (int invalid = 0; invalid < 5; ++invalid)
    {
        auto badParticles = particles;
        auto badProperties = properties;
        auto badEnergies = energies;
        if (invalid == 0)
        {
            badEnergies.at(1).id = 7;
        }
        else if (invalid == 1)
        {
            badEnergies.at(1).id = 100;
        }
        else if (invalid == 2)
        {
            badProperties.at(1).type = CELL_PARTICLE;
        }
        else if (invalid == 3)
        {
            badParticles.at(1).position.x = std::numeric_limits<float>::quiet_NaN();
        }
        else
        {
            badEnergies.at(1).energy = -1;
        }
        EXPECT_THROW(MetalSceneConverter::updateScene(scene, badParticles, {}, badProperties, badEnergies, {}, {}), std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
}

TEST(MetalSceneTests, delayedReadbackCanAddFreeCellsThatHaveAlreadyFormedConnections)
{
    ContentDesc scene;
    std::array particles{Particle{{20, 20}, {}, 0.4f, 0, 0, 1}, Particle{{21, 20}, {}, 0.6f, 0, 1, 1}};
    std::array connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
    std::array properties{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}};
    std::array energies{ObjectEnergy{100, 0, 0, 3, 10}, ObjectEnergy{100, 0, 0, 2, 11}};
    MetalSceneConverter::updateScene(scene, particles, connections, properties, energies, {}, {});
    ASSERT_EQ(2, scene._objects.size());
    EXPECT_EQ(11, scene._objects.at(0)._connections.at(0)._objectId);
    EXPECT_EQ(10, scene._objects.at(1)._connections.at(0)._objectId);
    EXPECT_EQ(3, scene._objects.at(0).getFreeCellRef()._age);
}

TEST(MetalSceneTests, colorTransitionSettingsAndResetAgesRoundTripWithoutLosingCellMetadata)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(77).pos({40, 40}).color(0).type(CellDesc().usableEnergy(1000).age(1))});
    auto original = scene;
    SimulationParameters parameters;
    parameters.colorTransitionRulesToggle.value = true;
    parameters.colorTransitionRules.baseValue[0] = {2, 3};
    parameters.numLayers = 1;
    parameters.layerPosition.layerValues[0] = {40, 40};
    parameters.layerCoreRadius.layerValues[0] = 2;
    parameters.layerOpacity.layerValues[0] = 1;
    parameters.colorTransitionRules.layerValues[0].enabled = true;
    parameters.colorTransitionRules.layerValues[0].value[0] = {1, 5};
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableColorTransitions);
    EXPECT_EQ(2, config.colorTransitions.at(0).duration);
    EXPECT_EQ(3, config.colorTransitions.at(0).targetColor);
    EXPECT_TRUE(config.layers.at(0).colorTransitionsEnabled);
    EXPECT_EQ(5, config.layers.at(0).colorTransitions.at(0).targetColor);
    config.enableRadiation = false;
    config.enableEnergySplitting = false;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    MetalPhysics physics(config);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds());
    original._objects.at(0)._color = 5;
    original._objects.at(0).getCellRef()._age = 0;
    EXPECT_EQ(original, scene);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(0), restored);
}

TEST(MetalSceneTests, invalidColorTransitionTargetsAreRejectedBeforeGpuSubmission)
{
    SimulationParameters parameters;
    parameters.colorTransitionRules.baseValue[0].targetColor = MAX_COLORS;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_THROW(MetalPhysics{config}, std::invalid_argument);
    parameters.colorTransitionRules.baseValue[0].targetColor = 0;
    parameters.numLayers = 1;
    parameters.colorTransitionRules.layerValues[0].value[0].targetColor = -1;
    config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_THROW(MetalPhysics{config}, std::invalid_argument);
}

TEST(MetalSceneTests, activationHeadStateAndCreatureClockRoundTripWithExistingMetadata)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({40, 40}).type(CellDesc().headCell(true).frontAngle(27).activationTime(3).lastUpdate(9).usableEnergy(1000)),
         ObjectDesc().id(2).pos({41, 40}).type(CellDesc().cellState(CellState_UnderConstruction).activationTime(5).lastUpdate(7).age(1).usableEnergy(1000))},
        CreatureDesc().id(50),
        GenomeDesc().id(60).frontAngle(90));
    scene.addConnection(1, 2);
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(2, buffers.cellStates.size());
    ASSERT_EQ(1, buffers.creatureStates.size());
    EXPECT_EQ(UInt(BIOLOGY_HEAD_CELL), buffers.cellStates.at(0).flags);
    EXPECT_FLOAT_EQ(90, buffers.creatureStates.at(0).frontAngle);
    SimulationParameters parameters;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableCellStates);
    config.enableRadiation = false;
    config.enableEnergySplitting = false;
    MetalPhysics physics(config);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies, buffers.cellStates, buffers.creatureStates);
    physics.setEnergyParticles({}, {}, buffers.nextEntityId);
    physics.step(3);
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds(),
        physics.getCellStates(),
        physics.getCreatureStates());
    original._creatures.at(0)._headUpdateId = 1;
    auto& head = original._objects.at(0).getCellRef();
    head._activationTime = 0;
    head._headUpdateId = 1;
    head._frontAngle = 90;
    head._age = 3;
    auto& body = original._objects.at(1).getCellRef();
    body._lastUpdate = 0;
    body._headUpdateId = 1;
    body._frontAngle = -90;
    body._age = 4;
    EXPECT_EQ(original, scene);
    auto json = SerializerService::get().serializeToJson(scene._objects.at(1), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(1), restored);
}

TEST(MetalSceneTests, invalidBiologyReadbackDoesNotPartiallyUpdateTheScene)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({40, 40}).type(CellDesc().headCell(true))}, CreatureDesc().id(50), GenomeDesc().id(60));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    for (int variant = 0; variant < 5; ++variant)
    {
        auto cells = buffers.cellStates;
        auto creatures = buffers.creatureStates;
        if (variant == 0)
        {
            cells.at(0).state = BIOLOGY_STATE_COUNT;
        }
        else if (variant == 1)
        {
            cells.at(0).creatureIndex = 100;
        }
        else if (variant == 2)
        {
            creatures.at(0).id = 51;
        }
        else if (variant == 3)
        {
            cells.at(0).flags |= BIOLOGY_CONSTRUCTOR;
        }
        else
        {
            creatures.push_back(creatures.at(0));
        }
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                scene, buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies, {}, {}, cells, creatures),
            std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
}

TEST(MetalSceneTests, allocatorIncludesCreatureAndGenomeIdsWhenCreatingNewObjects)
{
    ContentDesc scene;
    scene._creatures = {CreatureDesc().id(500).genomeId(900)};
    scene._genomes = {GenomeDesc().id(900)};
    scene._energies = {EnergyDesc().id(7).pos({40, 40}).energy(100)};
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(901, buffers.nextEntityId);
    PhysicsSettings settings;
    settings.enableEnergyTransformation = true;
    settings.enableCellStates = true;
    MetalPhysics physics(settings);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies, buffers.cellStates, buffers.creatureStates);
    physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    physics.step();
    EXPECT_EQ((std::vector<std::uint64_t>{901}), physics.getObjectIds());
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds(),
        physics.getCellStates(),
        physics.getCreatureStates());
    EXPECT_EQ(901, scene._objects.at(0)._id);
    EXPECT_EQ(0, scene._creatures.at(0)._headUpdateId);
    scene._genomes.at(0)._id = std::numeric_limits<std::uint64_t>::max();
    EXPECT_EQ(0, MetalSceneConverter::toBuffers(scene).nextEntityId);
}

TEST(MetalSceneTests, sensorModesAndCachedMatchesRoundtripThroughSceneAndSerialization)
{
    for (int mode = 0; mode < 4; ++mode)
    {
        SensorDesc sensor;
        sensor._mode = mode == 0 ? SensorModeDesc(DetectEnergyDesc().minDensity(0.75f))
            : mode == 1          ? SensorModeDesc(DetectSolidDesc())
            : mode == 2
            ? SensorModeDesc(DetectFreeCellDesc().minDensity(0.25f).restrictToColors(42))
            : SensorModeDesc(DetectCreatureDesc().minNumCells(10).maxNumCells(120).restrictToColors(71).restrictToLineage(LineageRestriction_RelatedLineage));
        sensor._autoTrigger = false;
        sensor._tagForAttackers = true;
        sensor._minRange = 13;
        sensor._maxRange = 520;
        sensor._lastMatch = SensorLastMatchDesc().creatureIdPart(65535).pos({17.5f, 25.25f});
        auto scene = ContentDesc().addCreature(
            {ObjectDesc().id(1).pos({30, 30}).type(CellDesc().cellType(sensor).frontAngle(0))}, CreatureDesc().id(50).lineageId(-7), GenomeDesc().id(60));
        auto original = scene;
        auto buffers = MetalSceneConverter::toBuffers(scene);
        ASSERT_EQ(1, buffers.sensorCells.size());
        EXPECT_EQ(UInt(mode), buffers.sensorCells.at(0).mode);
        EXPECT_EQ(520, buffers.sensorCells.at(0).maxRange);
        EXPECT_EQ(65535, buffers.sensorCells.at(0).lastMatchCreatureIdPart);
        EXPECT_EQ(1, buffers.creatureStates.at(0).numCells);
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            {},
            {},
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells);
        EXPECT_EQ(original, scene);
        auto json = SerializerService::get().serializeToJson(scene._objects.at(0), false);
        ObjectDesc restored;
        SerializerService::get().deserializeFromJson(restored, json);
        EXPECT_EQ(scene._objects.at(0), restored);
    }
}

TEST(MetalSceneTests, sensorDetectionAndCreatureCountsSurviveGpuReadback)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({30, 30}).stiffness(0).type(CellDesc().cellType(SensorDesc()).frontAngle(0))}, CreatureDesc().id(50), GenomeDesc().id(60));
    scene.addCreature({ObjectDesc().id(2).pos({34, 30}).stiffness(0).type(CellDesc().frontAngle(0))}, CreatureDesc().id(51), GenomeDesc().id(61));
    scene._creatures.at(1)._numCells = 120;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableSensors = true;
    config.forceCellFunctionExecution = true;
    MetalPhysics physics(config);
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
        buffers.sensorCells);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        {},
        {},
        physics.getCellStates(),
        physics.getCreatureStates(),
        physics.getNeuralStates(),
        physics.getSignalCells(),
        physics.getSignalEntries(),
        physics.getSensorCells());
    auto const& sensor = std::get<SensorDesc>(scene._objects.at(0).getCellRef()._cellType);
    ASSERT_TRUE(sensor._lastMatch.has_value());
    EXPECT_EQ(51, sensor._lastMatch->_creatureIdPart);
    EXPECT_FLOAT_EQ(1, scene._objects.at(0).getCellRef()._neuralActivity._signals.at(0));
    EXPECT_FLOAT_EQ(1, scene._objects.at(0).getCellRef()._neuralActivity._signals.at(2));
    EXPECT_EQ(120, scene._creatures.at(1)._numCells);
    SimulationParameters parameters;
    parameters.sensorRadius.value[3] = 321;
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(settings.enableSensors);
    EXPECT_FLOAT_EQ(321, settings.sensorRadius.at(3));
}

TEST(MetalSceneTests, invalidSensorReadbackLeavesTheSceneUnchanged)
{
    auto scene =
        ContentDesc().addCreature({ObjectDesc().id(1).pos({30, 30}).type(CellDesc().cellType(SensorDesc()))}, CreatureDesc().id(50), GenomeDesc().id(60));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.particles.at(0).position.x = 35;
    for (int variant = 0; variant < 4; ++variant)
    {
        auto sensors = buffers.sensorCells;
        if (variant == 0)
        {
            sensors.at(0).mode = SENSOR_SOLID;
        }
        if (variant == 1)
        {
            sensors.at(0).lastMatchAvailable = 2;
        }
        if (variant == 2)
        {
            sensors.at(0).lastMatchPosition.x = std::numeric_limits<float>::quiet_NaN();
        }
        if (variant == 3)
        {
            sensors.push_back(sensors.at(0));
        }
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                scene,
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                {},
                {},
                buffers.cellStates,
                buffers.creatureStates,
                buffers.neuralStates,
                buffers.signalCells,
                buffers.signalEntries,
                sensors),
            std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
}

TEST(MetalSceneTests, attackerDefenderAncestryAndReservedEnergyRoundtrip)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 20}).type(CellDesc().cellType(AttackerDesc().mode(AttackFreeCellDesc().restrictToColors(42))))},
        CreatureDesc().id(50),
        GenomeDesc().id(60));
    scene.addCreature(
        {ObjectDesc().id(2).pos({24, 20}).type(
            CellDesc().cellType(DefenderDesc().mode(DefenderMode_DefendAgainstInjector)).constructor(ConstructorDesc().reservedEnergy(25)))},
        CreatureDesc().id(51).ancestorId(50),
        GenomeDesc().id(61));
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(ATTACK_FREE_CELL, buffers.signalCells.at(0).mode);
    EXPECT_EQ(42, buffers.signalCells.at(0).attackColors);
    EXPECT_EQ(DEFEND_AGAINST_INJECTOR, buffers.signalCells.at(1).mode);
    EXPECT_EQ(50, buffers.creatureStates.at(1).ancestorId);
    EXPECT_FLOAT_EQ(25, buffers.cellStates.at(1).constructorReservedEnergy);
    MetalSceneConverter::updateScene(
        scene,
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        {},
        {},
        buffers.cellStates,
        buffers.creatureStates,
        buffers.neuralStates,
        buffers.signalCells,
        buffers.signalEntries,
        buffers.sensorCells);
    EXPECT_EQ(original, scene);
    buffers.cellStates.at(1).constructorReservedEnergy = 12.5f;
    buffers.creatureStates.at(1).ancestorId = BIOLOGY_NO_CONSTRUCTED_CELL;
    MetalSceneConverter::updateScene(
        scene,
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        {},
        {},
        buffers.cellStates,
        buffers.creatureStates,
        buffers.neuralStates,
        buffers.signalCells,
        buffers.signalEntries,
        buffers.sensorCells);
    EXPECT_FLOAT_EQ(12.5f, scene._objects.at(1).getCellRef()._constructor->_reservedEnergy);
    EXPECT_FALSE(scene._creatures.at(1)._ancestorId.has_value());
    auto json = SerializerService::get().serializeToJson(scene._objects.at(1), false);
    ObjectDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._objects.at(1), restored);
}

TEST(MetalSceneTests, attackerTransfersUpdateAllVictimEnergyPoolsAndEvents)
{
    auto attacker = CellDesc().cellType(AttackerDesc()).frontAngle(0);
    attacker._neuralActivity._signals.at(0) = 1;
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 20}).stiffness(0).type(attacker),
         ObjectDesc().id(2).pos({19, 20}).stiffness(0).type(CellDesc().cellType(SensorDesc()).frontAngle(0))},
        CreatureDesc().id(50),
        GenomeDesc().id(60));
    scene.addCreature(
        {ObjectDesc()
             .id(3)
             .pos({21.5f, 20})
             .stiffness(0)
             .type(CellDesc()
                       .cellType(DepotDesc().storedUsableEnergy(15))
                       .constructor(ConstructorDesc().reservedEnergy(5))
                       .usableEnergy(80)
                       .rawEnergy(7)
                       .frontAngle(0))},
        CreatureDesc().id(51),
        GenomeDesc().id(61));
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableSensors = true;
    config.enableAttackers = true;
    config.forceCellFunctionExecution = true;
    MetalPhysics physics(config);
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
        buffers.sensorCells);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        {},
        {},
        physics.getCellStates(),
        physics.getCreatureStates(),
        physics.getNeuralStates(),
        physics.getSignalCells(),
        physics.getSignalEntries(),
        physics.getSensorCells());
    auto const& victim = scene._objects.at(2).getCellRef();
    EXPECT_FLOAT_EQ(30, scene._objects.at(0).getCellRef()._rawEnergy);
    EXPECT_FLOAT_EQ(70, victim._usableEnergy);
    EXPECT_FLOAT_EQ(7, victim._rawEnergy);
    EXPECT_FLOAT_EQ(0, victim._constructor->_reservedEnergy);
    EXPECT_FLOAT_EQ(0, std::get<DepotDesc>(victim._cellType)._storedUsableEnergy);
    EXPECT_EQ(CellEvent_Attacked, victim._event);
    EXPECT_EQ(10, victim._eventCounter);
}

TEST(MetalSceneTests, attackerSettingsPreserveColorMatrixOrientationAndLayerFlags)
{
    SimulationParameters parameters;
    parameters.numLayers = 1;
    parameters.attackerStrength.value = 0.12f;
    parameters.attackerSizeProtection.baseValue = 0.3f;
    parameters.attackerSizeProtection.layerValues[0].enabled = true;
    parameters.attackerSizeProtection.layerValues[0].value = 0.4f;
    parameters.attackerEnergyCost.layerValues[0].enabled = true;
    parameters.attackerFoodChainColorMatrix.layerValues[0].enabled = true;
    for (int color = 0; color < MAX_COLORS; ++color)
    {
        parameters.attackerRadius.value[color] = float(color + 1);
        parameters.attackerEnergyCost.baseValue[color] = float(color) * 0.2f;
        parameters.attackerEnergyCost.layerValues[0].value[color] = 1.5f + float(color) * 0.1f;
        parameters.attackerRelatedLineageProtection.value[color] = float(color) * 0.05f;
        parameters.defenderAntiAttackerStrength.value[color] = float(color) * 0.25f;
        for (int target = 0; target < MAX_COLORS; ++target)
        {
            parameters.attackerFoodChainColorMatrix.baseValue[color][target] = float(color * 10 + target) / 100;
            parameters.attackerFoodChainColorMatrix.layerValues[0].value[color][target] = float(target * 10 + color) / 100;
        }
    }
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableAttackers);
    EXPECT_FLOAT_EQ(0.12f, config.attackerStrength);
    EXPECT_FLOAT_EQ(0.3f, config.attackerSizeProtection);
    ASSERT_EQ(1, config.layers.size());
    auto const& layer = config.layers.at(0);
    EXPECT_TRUE(layer.attackerEnergyCostEnabled && layer.foodChainEnabled && layer.attackerSizeProtectionEnabled);
    EXPECT_FLOAT_EQ(0.4f, layer.attackerSizeProtection);
    for (int color = 0; color < MAX_COLORS; ++color)
    {
        EXPECT_FLOAT_EQ(parameters.attackerRadius.value[color], config.attackerRadius.at(color));
        EXPECT_FLOAT_EQ(parameters.attackerEnergyCost.baseValue[color], config.attackerEnergyCost.at(color));
        EXPECT_FLOAT_EQ(parameters.attackerRelatedLineageProtection.value[color], config.attackerLineageProtection.at(color));
        EXPECT_FLOAT_EQ(parameters.defenderAntiAttackerStrength.value[color], config.defenderStrength.at(color));
        EXPECT_FLOAT_EQ(parameters.attackerEnergyCost.layerValues[0].value[color], layer.attackerEnergyCost.at(color));
        for (int target = 0; target < MAX_COLORS; ++target)
        {
            EXPECT_FLOAT_EQ(parameters.attackerFoodChainColorMatrix.baseValue[color][target], config.attackerFoodChain.at(color).at(target));
            EXPECT_FLOAT_EQ(parameters.attackerFoodChainColorMatrix.layerValues[0].value[color][target], layer.foodChain.at(color).at(target));
        }
    }
}

namespace
{
    ContentDesc createInjectorMetadataScene()
    {
        auto scene = ContentDesc().addCreature(
            {ObjectDesc().id(1).pos({20, 20}).stiffness(0).type(CellDesc().cellType(InjectorDesc().geneIndex(2)))},
            CreatureDesc()
                .id(50)
                .generation(7)
                .mutationState(MutationState_MutationInProgress)
                .lineageId(-7)
                .accumulatedMutations(13.25f)
                .accumulatedMutationsInLineage(2.5f)
                .headUpdateId(19)
                .nextConstructionId(0x80000002u),
            GenomeDesc().id(60).frontAngle(35).resistanceToInjection(true).genes({GeneDesc(), GeneDesc(), GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
        scene.addCreature(
            {ObjectDesc().id(2).pos({22, 20}).stiffness(0).type(CellDesc().constructor(ConstructorDesc()
                                                                                           .geneIndex(1)
                                                                                           .currentOffspring(9)
                                                                                           .lastConstructedCellId(123)
                                                                                           .reservedEnergy(17)
                                                                                           .numBranches(3)
                                                                                           .numConcatenations(7)
                                                                                           .separation(true)
                                                                                           .autoTriggerInterval(12)
                                                                                           .constructionAngle(23)))},
            CreatureDesc().id(51),
            GenomeDesc().id(61));
        return scene;
    }

    SceneBuffers prepareInjectorCloneReadback(ContentDesc const& scene)
    {
        auto buffers = MetalSceneConverter::toBuffers(scene);
        auto clone = buffers.creatureStates.at(0);
        clone.id = 1000;
        clone.ancestorId = 50;
        ++clone.generation;
        clone.numCells = 1;
        clone.mutationState = BIOLOGY_NOT_MUTATED;
        buffers.creatureStates.push_back(clone);
        auto& target = buffers.cellStates.at(1);
        target.creatureIndex = 2;
        target.constructorGeneIndex = 2;
        target.constructorCurrentOffspring = 1;
        target.lastConstructedCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
        target.constructorNodeCount = 2;
        target.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
        buffers.properties.at(1).creatureIdLow = 1000;
        buffers.properties.at(1).creatureIdHigh = 0;
        return buffers;
    }

    void applyCloneReadback(ContentDesc& scene, SceneBuffers const& buffers)
    {
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells);
    }
}

TEST(MetalSceneTests, completeCreatureAndConstructorMetadataSurviveGpuRoundtrip)
{
    auto scene = createInjectorMetadataScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    auto const& creature = buffers.creatureStates.at(0);
    EXPECT_EQ(60, creature.genomeId);
    EXPECT_EQ(7, creature.generation);
    EXPECT_EQ(BIOLOGY_MUTATION_IN_PROGRESS, creature.mutationState);
    EXPECT_EQ(0x80000002u, creature.nextConstructionId);
    EXPECT_EQ(1, creature.resistanceToInjection);
    EXPECT_FLOAT_EQ(13.25f, creature.accumulatedMutations);
    EXPECT_FLOAT_EQ(2.5f, creature.accumulatedMutationsInLineage);
    EXPECT_EQ(2, buffers.signalCells.at(0).injectorGeneIndex);
    EXPECT_EQ(1, buffers.cellStates.at(1).constructorGeneIndex);
    EXPECT_EQ(9, buffers.cellStates.at(1).constructorCurrentOffspring);
    MetalPhysics physics(PhysicsSettings{});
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
        buffers.sensorCells);
    physics.step(2);
    MetalSceneConverter::updateScene(
        scene,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        {},
        {},
        physics.getCellStates(),
        physics.getCreatureStates(),
        physics.getNeuralStates(),
        physics.getSignalCells(),
        physics.getSignalEntries(),
        physics.getSensorCells());
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, clonedCreatureReadbackRetainsTheSharedGenomeAndResetsOnlyConstructorProgress)
{
    auto scene = createInjectorMetadataScene();
    auto original = scene;
    auto buffers = prepareInjectorCloneReadback(scene);
    applyCloneReadback(scene, buffers);
    ASSERT_EQ(3, scene._creatures.size());
    EXPECT_EQ(original._genomes, scene._genomes);
    EXPECT_EQ(original._creatures.at(0), scene._creatures.at(0));
    EXPECT_EQ(original._creatures.at(1), scene._creatures.at(1));
    auto expectedClone = original._creatures.at(0);
    expectedClone._id = 1000;
    expectedClone._ancestorId = 50;
    expectedClone._generation = 8;
    expectedClone._mutationState = MutationState_NotMutated;
    expectedClone._numCells = 1;
    EXPECT_EQ(expectedClone, scene._creatures.at(2));
    auto expectedTarget = original._objects.at(1);
    expectedTarget.getCellRef()._creatureId = 1000;
    auto& constructor = *expectedTarget.getCellRef()._constructor;
    constructor._geneIndex = 2;
    constructor._currentOffspring = 1;
    constructor._lastConstructedCellId.reset();
    EXPECT_EQ(expectedTarget, scene._objects.at(1));
    auto firstReadback = scene;
    applyCloneReadback(scene, buffers);
    EXPECT_EQ(firstReadback, scene);
    auto roundtrip = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(3, roundtrip.creatureStates.size());
    EXPECT_EQ(2, roundtrip.cellStates.at(1).constructorGeneIndex);
    EXPECT_EQ(2, roundtrip.cellStates.at(1).constructorNodeCount);
    auto json = SerializerService::get().serializeToJson(scene._creatures.at(2), false);
    CreatureDesc restored;
    SerializerService::get().deserializeFromJson(restored, json);
    EXPECT_EQ(scene._creatures.at(2), restored);
}

TEST(MetalSceneTests, cloneReadbackSupportsAncestryChainsWithoutDuplicatingGenomes)
{
    auto scene = createInjectorMetadataScene();
    auto original = scene;
    auto buffers = prepareInjectorCloneReadback(scene);
    auto descendant = buffers.creatureStates.at(2);
    descendant.id = 1001;
    descendant.ancestorId = 1000;
    ++descendant.generation;
    buffers.creatureStates.push_back(descendant);
    buffers.cellStates.at(1).creatureIndex = 3;
    buffers.properties.at(1).creatureIdLow = 1001;
    applyCloneReadback(scene, buffers);
    ASSERT_EQ(4, scene._creatures.size());
    EXPECT_EQ(2, scene._genomes.size());
    EXPECT_EQ(1000, scene._creatures.at(3)._ancestorId);
    EXPECT_EQ(9, scene._creatures.at(3)._generation);
    EXPECT_EQ(60, scene._creatures.at(3)._genomeId);
    EXPECT_EQ(1001, scene._objects.at(1).getCellRef()._creatureId);
    SceneView view{
        .particles = buffers.particles,
        .connections = buffers.connections,
        .properties = buffers.properties,
        .objectEnergies = buffers.objectEnergies,
        .energies = buffers.energies,
        .cellStates = buffers.cellStates,
        .creatureStates = buffers.creatureStates,
        .neuralStates = buffers.neuralStates,
        .signalCells = buffers.signalCells,
        .signalEntries = buffers.signalEntries,
        .sensorCells = buffers.sensorCells,
        .muscleCells = buffers.muscleCells,
        .genomeStates = buffers.genomeStates,
        .genomeNodes = buffers.genomeNodes,
        .neuralNetworks = buffers.neuralNetworks,
        .genomeGenes = buffers.genomeGenes,
        .genomeEntries = buffers.genomeEntries,
        .genomeConstructors = buffers.constructorNodes};
    auto objectMetadata = MetalSceneConverter::captureObjectMetadata(original);
    std::vector<uint64_t> requested{2};
    std::vector<UInt> indices{1};
    auto inspected = MetalSceneConverter::getInspectedScene(original, objectMetadata, view, buffers.energyIds, requested, std::span<UInt const>(indices));
    ASSERT_EQ(1, inspected._objects.size());
    ASSERT_EQ(1, inspected._creatures.size());
    ASSERT_EQ(1, inspected._genomes.size());
    EXPECT_EQ(scene._objects.at(1), inspected._objects.at(0));
    EXPECT_EQ(scene._creatures.at(3), inspected._creatures.at(0));
    EXPECT_EQ(scene._genomes.at(0), inspected._genomes.at(0));
    buffers.creatureStates.at(2).ancestorId = 1001;
    EXPECT_THROW(MetalSceneConverter::getInspectedScene(original, objectMetadata, view, buffers.energyIds, requested, std::span<UInt const>(indices)),
        std::invalid_argument);
}

TEST(MetalSceneTests, invalidCloneReadbackRejectsMetadataAndIdentityChangesAtomically)
{
    auto original = createInjectorMetadataScene();
    for (int variant = 0; variant < 17; ++variant)
    {
        auto scene = original;
        auto buffers = prepareInjectorCloneReadback(scene);
        auto& clone = buffers.creatureStates.at(2);
        buffers.particles.at(0).position.x += 1;
        buffers.objectEnergies.at(0).usableEnergy += 1;
        switch (variant)
        {
        case 0:
            clone.id = 1;
            break;
        case 1:
            clone.id = 60;
            break;
        case 2:
            clone.genomeId = 999;
            break;
        case 3:
            clone.ancestorId = 999;
            break;
        case 4:
            clone.ancestorId = 1000;
            break;
        case 5:
            clone.genomeId = 61;
            clone.resistanceToInjection = 0;
            break;
        case 6:
            clone.mutationState = BIOLOGY_MUTATION_STATE_COUNT;
            break;
        case 7:
            clone.accumulatedMutations = std::numeric_limits<float>::quiet_NaN();
            break;
        case 8:
            clone.resistanceToInjection = 0;
            break;
        case 9:
            buffers.creatureStates.push_back(clone);
            break;
        case 10:
            buffers.properties.at(1).creatureIdLow = 999;
            break;
        case 11:
            buffers.cellStates.at(1).constructorGeneIndex = 65536;
            break;
        case 12:
            buffers.cellStates.at(1).constructorCurrentOffspring = 65536;
            break;
        case 13:
            buffers.cellStates.at(0).creatureIndex = 2;
            buffers.properties.at(0).creatureIdLow = 1000;
            break;
        case 14:
            buffers.cellStates.at(1).creatureIndex = 0;
            buffers.properties.at(1).creatureIdLow = 50;
            break;
        case 15:
            buffers.creatureStates.at(0).genomeId = 61;
            break;
        case 16: {
            auto cyclic = clone;
            clone.ancestorId = 1001;
            cyclic.id = 1001;
            cyclic.ancestorId = 1000;
            buffers.creatureStates.push_back(cyclic);
            break;
        }
        }
        SCOPED_TRACE(variant);
        EXPECT_THROW(applyCloneReadback(scene, buffers), std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
}

TEST(MetalSceneTests, extendedMetadataUploadRejectsInvalidStatesWithoutReplacingLiveBuffers)
{
    auto scene = createInjectorMetadataScene();
    auto good = MetalSceneConverter::toBuffers(scene);
    MetalPhysics physics(PhysicsSettings{});
    auto upload = [&](SceneBuffers const& buffers)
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
            buffers.sensorCells);
    };
    upload(good);
    for (int variant = 0; variant < 6; ++variant)
    {
        auto bad = good;
        switch (variant)
        {
        case 0:
            bad.creatureStates.at(0).accumulatedMutationsInLineage = -1;
            break;
        case 1:
            bad.creatureStates.at(0).resistanceToInjection = 2;
            break;
        case 2:
            bad.creatureStates.at(0).mutationState = BIOLOGY_MUTATION_STATE_COUNT;
            break;
        case 3:
            bad.cellStates.at(1).constructorGeneIndex = 65536;
            break;
        case 4:
            bad.cellStates.at(1).constructorCurrentOffspring = 65536;
            break;
        case 5:
            bad.signalCells.at(0).injectorGeneIndex = 65536;
            break;
        }
        SCOPED_TRACE(variant);
        EXPECT_THROW(upload(bad), std::invalid_argument);
        EXPECT_EQ(60, physics.getCreatureStates().at(0).genomeId);
        EXPECT_EQ(1, physics.getCellStates().at(1).constructorGeneIndex);
        EXPECT_EQ(2, physics.getSignalCells().at(0).injectorGeneIndex);
    }
}

TEST(MetalSceneTests, clonedCreatureIdentityRetainsAllSixtyFourBits)
{
    auto scene = createInjectorMetadataScene();
    auto buffers = prepareInjectorCloneReadback(scene);
    auto id = UInt64(0x1000003e8ull);
    buffers.creatureStates.at(2).id = id;
    buffers.properties.at(1).creatureIdLow = UInt(id);
    buffers.properties.at(1).creatureIdHigh = UInt(id >> 32);
    applyCloneReadback(scene, buffers);
    EXPECT_EQ(id, scene._objects.at(1).getCellRef()._creatureId);
    EXPECT_EQ(id, scene._creatures.at(2)._id);
    auto uploaded = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(1, uploaded.properties.at(1).creatureIdHigh);
    EXPECT_EQ(id + 1, uploaded.nextEntityId);
}

TEST(MetalSceneTests, gpuAllocatorReservesSharedGenomeIdsWithoutAnExplicitNextId)
{
    auto scene = ContentDesc()
                     .objects({ObjectDesc().id(1).pos({20, 20}).type(FreeCellDesc().energy(100).age(1))})
                     .creatures({CreatureDesc().id(500).genomeId(900)})
                     .genomes({GenomeDesc().id(900)});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableRadiation = true;
    config.radiationProbability = 1;
    config.radiationType1Strength.fill(1);
    MetalPhysics physics(config);
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies, buffers.cellStates, buffers.creatureStates);
    physics.setEnergyParticles({});
    physics.step();
    ASSERT_EQ(1, physics.getEnergyIds().size());
    EXPECT_EQ(901, physics.getEnergyIds().at(0));
}


TEST(MetalSceneTests, gpuInjectionReadbackAppliesClonedCreatureAndConstructorProgress)
{
    auto scene = createInjectorMetadataScene();
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableInjectors = true;
    config.injectorRadius.fill(3.5f);
    config.injectorEnergyCost.fill(5);
    config.minCellEnergy.fill(0);
    buffers.neuralStates.at(0).activity.signals[0] = 1;
    MetalPhysics physics(config);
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
        buffers.geneNodeCounts);
    physics.setEnergyParticles({}, {}, buffers.nextEntityId);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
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
        physics.getSensorCells());
    ASSERT_EQ(3, scene._creatures.size());
    ASSERT_EQ(1, scene._energies.size());
    EXPECT_EQ(original._genomes, scene._genomes);
    auto const& clone = scene._creatures.at(2);
    EXPECT_EQ(buffers.nextEntityId, clone._id);
    EXPECT_EQ(50, clone._ancestorId);
    EXPECT_EQ(60, clone._genomeId);
    EXPECT_EQ(8, clone._generation);
    EXPECT_EQ(MutationState_NotMutated, clone._mutationState);
    EXPECT_EQ(clone._id, scene._objects.at(1).getCellRef()._creatureId);
    auto const& constructor = *scene._objects.at(1).getCellRef()._constructor;
    EXPECT_EQ(2, constructor._geneIndex);
    EXPECT_EQ(1, constructor._currentOffspring);
    EXPECT_FALSE(constructor._lastConstructedCellId.has_value());
    EXPECT_FLOAT_EQ(17, constructor._reservedEnergy);
    EXPECT_FLOAT_EQ(95, scene._objects.at(0).getCellRef()._usableEnergy);
    EXPECT_EQ(clone._id + 1, scene._energies.at(0)._id);
    EXPECT_FLOAT_EQ(5, scene._energies.at(0)._energy);
    physics.step(6);
    EXPECT_EQ(3, physics.getCreatureStates().size());
}

TEST(MetalSceneTests, injectorSettingsConvertPerColorCostsRadiusAndDefenses)
{
    SimulationParameters parameters;
    for (UInt color = 0; color < COLOR_COUNT; ++color)
    {
        parameters.injectorRadius.value[color] = float(color) + 1;
        parameters.injectorEnergyCost.value[color] = float(color) * 2;
        parameters.defenderAntiInjectorStrength.value[color] = float(color) * 0.25f;
    }
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableInjectors);
    for (UInt color = 0; color < COLOR_COUNT; ++color)
    {
        EXPECT_FLOAT_EQ(parameters.injectorRadius.value[color], config.injectorRadius.at(color));
        EXPECT_FLOAT_EQ(parameters.injectorEnergyCost.value[color], config.injectorEnergyCost.at(color));
        EXPECT_FLOAT_EQ(parameters.defenderAntiInjectorStrength.value[color], config.defenderInjectorStrength.at(color));
    }
}


TEST(MetalSceneTests, liveSceneExportDropsUnreferencedRecordsAndSharesGenomes)
{
    auto scene = createInjectorMetadataScene();
    auto buffers = prepareInjectorCloneReadback(scene);
    applyCloneReadback(scene, buffers);
    auto original = scene;
    auto live = MetalSceneConverter::getLiveScene(scene);
    EXPECT_EQ(original, scene);
    EXPECT_EQ(original._objects, live._objects);
    EXPECT_EQ(original._energies, live._energies);
    ASSERT_EQ(2, live._creatures.size());
    ASSERT_EQ(1, live._genomes.size());
    EXPECT_EQ(50, live._creatures.at(0)._id);
    EXPECT_EQ(1000, live._creatures.at(1)._id);
    EXPECT_EQ(60, live._genomes.at(0)._id);
    EXPECT_EQ(live, MetalSceneConverter::getLiveScene(live));
    auto storage = scene._objects.data();
    auto transferred = MetalSceneConverter::getLiveScene(std::move(scene));
    EXPECT_EQ(live, transferred);
    EXPECT_EQ(storage, transferred._objects.data());
}

TEST(MetalSceneTests, liveSceneExportRetainsStaticAndUnreadyCellsWithoutRetainingDeadAncestors)
{
    auto scene = createInjectorMetadataScene();
    scene._objects.at(0)._isStatic = true;
    scene._objects.at(0).getCellRef()._cellState = CellState_UnderConstruction;
    scene._objects.at(1).getCellRef()._cellState = CellState_Dying;
    scene._creatures.at(0)._ancestorId = 1000;
    scene._creatures.push_back(CreatureDesc().id(1000).genomeId(1001));
    scene._genomes.push_back(GenomeDesc().id(1001));
    auto live = MetalSceneConverter::getLiveScene(scene);
    ASSERT_EQ(2, live._creatures.size());
    EXPECT_EQ(2, live._genomes.size());
    EXPECT_EQ(scene._objects, live._objects);
    EXPECT_EQ(1000, live._creatures.at(0)._ancestorId);
    auto freeOnly = ContentDesc().objects({ObjectDesc().id(1).type(FreeCellDesc())}).creatures(scene._creatures).genomes(scene._genomes);
    auto noCells = MetalSceneConverter::getLiveScene(freeOnly);
    EXPECT_TRUE(noCells._creatures.empty());
    EXPECT_TRUE(noCells._genomes.empty());
    EXPECT_EQ(freeOnly._objects, noCells._objects);
}

TEST(MetalSceneTests, liveSceneExportRejectsAmbiguousOrMissingReachableMetadata)
{
    auto original = createInjectorMetadataScene();
    for (int variant = 0; variant < 5; ++variant)
    {
        auto scene = original;
        if (variant == 0)
        {
            scene._objects.at(0).getCellRef()._creatureId = 999;
        }
        else if (variant == 1)
        {
            scene._creatures.at(0)._genomeId = 999;
        }
        else if (variant == 2)
        {
            scene._creatures.push_back(scene._creatures.at(0));
        }
        else if (variant == 3)
        {
            scene._genomes.push_back(scene._genomes.at(0));
        }
        else
        {
            scene._objects.push_back(scene._objects.at(0));
        }
        auto unchanged = scene;
        SCOPED_TRACE(variant);
        EXPECT_THROW(MetalSceneConverter::getLiveScene(scene), std::invalid_argument);
        EXPECT_EQ(unchanged, scene);
    }
}

TEST(MetalSceneTests, repeatedGpuInjectionsExportOnlyTheCurrentOwnerWithoutLosingHeapHistory)
{
    auto scene = createInjectorMetadataScene();
    scene._genomes.at(0)._resistanceToInjection = false;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    buffers.neuralStates.at(0).activity.signals[0] = 1;
    PhysicsSettings config;
    config.enableInjectors = true;
    config.injectorRadius.fill(3.5f);
    config.minCellEnergy.fill(0);
    MetalPhysics physics(config);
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
        buffers.geneNodeCounts);
    physics.setEnergyParticles({}, {}, buffers.nextEntityId);
    for (int injection = 0; injection < 3; ++injection)
    {
        physics.step(injection == 0 ? 1 : 6);
        MetalSceneConverter::updateScene(
            scene,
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
            physics.getSensorCells());
        auto live = MetalSceneConverter::getLiveScene(scene);
        ASSERT_EQ(2, live._creatures.size());
        ASSERT_EQ(1, live._genomes.size());
        EXPECT_EQ(buffers.nextEntityId + injection, live._creatures.at(1)._id);
        EXPECT_EQ(live._creatures.at(1)._id, live._objects.at(1).getCellRef()._creatureId);
        EXPECT_EQ(50, live._creatures.at(1)._ancestorId);
        EXPECT_EQ(3 + injection, scene._creatures.size());
    }
    EXPECT_EQ(5, physics.getCreatureStates().size());
}

TEST(MetalSceneTests, allMuscleModesPreserveConfigurationAndProcessState)
{
    std::vector<MuscleModeDesc> modes{
        AutoBendingDesc().maxAngleDeviation(0.3f).forwardBackwardRatio(0.4f).initialAngle(135).forward(false),
        ManualBendingDesc().maxAngleDeviation(0.4f).forwardBackwardRatio(0.6f).initialAngle(155).lastAngleDelta(-0.3f),
        AngleBendingDesc().maxAngleDeviation(0.5f).attractionRepulsionRatio(0.7f).initialAngle(175),
        AutoCrawlingDesc().maxDistanceDeviation(0.6f).forwardBackwardRatio(0.2f).initialDistance(1.25f).lastActualDistance(1.3f).forward(false),
        ManualCrawlingDesc().maxDistanceDeviation(0.7f).forwardBackwardRatio(0.3f).initialDistance(1.75f).lastActualDistance(1.8f).lastDistanceDelta(-0.02f),
        DirectMovementDesc()};
    ContentDesc scene;
    for (std::size_t i = 0; i < modes.size(); ++i)
    {
        scene.addCreature({ObjectDesc()
                               .id(i + 1)
                               .pos({20.0f + 3.0f * float(i), 40})
                               .type(CellDesc().cellType(MuscleDesc().mode(modes.at(i)).lastMovementX(0.1f * float(i)).lastMovementY(-0.2f * float(i))))});
    }
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(modes.size(), buffers.muscleCells.size());
    for (std::size_t i = 0; i < modes.size(); ++i)
    {
        EXPECT_EQ(SIGNAL_MUSCLE_CELL, buffers.signalCells.at(i).type);
        EXPECT_EQ(i, buffers.muscleCells.at(i).mode);
    }
    auto readback = [&](std::span<MuscleCellData const> muscles)
    {
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells,
            muscles);
    };
    readback(buffers.muscleCells);
    EXPECT_EQ(original, scene);
    auto changed = buffers.muscleCells;
    changed.at(0).forward = 1;
    changed.at(0).initialValue = 125;
    changed.at(1).lastDelta = 0.7f;
    changed.at(2).initialValue = BIOLOGY_UNSET_FRONT_ANGLE;
    changed.at(3).lastActualDistance = 1.4f;
    changed.at(3).forward = 1;
    changed.at(4).lastDelta = 0.03f;
    changed.at(5).lastMovement = {0.25f, -0.5f};
    readback(changed);
    auto muscle = [&](std::size_t i) -> MuscleDesc const& { return std::get<MuscleDesc>(scene._objects.at(i).getCellRef()._cellType); };
    EXPECT_TRUE(std::get<AutoBendingDesc>(muscle(0)._mode)._forward);
    EXPECT_EQ(125, std::get<AutoBendingDesc>(muscle(0)._mode)._initialAngle);
    EXPECT_FLOAT_EQ(0.7f, std::get<ManualBendingDesc>(muscle(1)._mode)._lastAngleDelta);
    EXPECT_FALSE(std::get<AngleBendingDesc>(muscle(2)._mode)._initialAngle);
    EXPECT_FLOAT_EQ(1.4f, std::get<AutoCrawlingDesc>(muscle(3)._mode)._lastActualDistance);
    EXPECT_TRUE(std::get<AutoCrawlingDesc>(muscle(3)._mode)._forward);
    EXPECT_FLOAT_EQ(0.03f, std::get<ManualCrawlingDesc>(muscle(4)._mode)._lastDistanceDelta);
    EXPECT_FLOAT_EQ(0.25f, muscle(5)._lastMovementX);
    EXPECT_FLOAT_EQ(-0.5f, muscle(5)._lastMovementY);
}

TEST(MetalSceneTests, invalidMuscleReadbackPreservesTheEntireScene)
{
    auto scene =
        ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellType(MuscleDesc().mode(ManualBendingDesc().initialAngle(125))))});
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    for (int variant = 0; variant < 6; ++variant)
    {
        auto muscles = buffers.muscleCells;
        switch (variant)
        {
        case 0:
            muscles.push_back(MuscleCellData{});
            break;
        case 1:
            muscles.at(0).mode = MUSCLE_ANGLE_BENDING;
            break;
        case 2:
            muscles.at(0).maxDeviation += 0.1f;
            break;
        case 3:
            muscles.at(0).ratio += 0.1f;
            break;
        case 4:
            muscles.at(0).lastMovement.x = std::numeric_limits<float>::quiet_NaN();
            break;
        case 5:
            muscles.at(0).initialValue = std::numeric_limits<float>::infinity();
            break;
        }
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                scene,
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.energies,
                buffers.energyIds,
                buffers.cellStates,
                buffers.creatureStates,
                buffers.neuralStates,
                buffers.signalCells,
                buffers.signalEntries,
                buffers.sensorCells,
                muscles),
            std::invalid_argument);
        EXPECT_EQ(original, scene);
    }
    std::get<ManualBendingDesc>(std::get<MuscleDesc>(scene._objects.at(0).getCellRef()._cellType)._mode)._initialAngle =
        std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(MetalSceneConverter::toBuffers(scene), std::invalid_argument);
}

TEST(MetalSceneTests, muscleSettingsEnableAllModesAndPreservePerColorParameters)
{
    SimulationParameters parameters;
    parameters.muscleEnergyCost.value[3] = 2.5f;
    parameters.muscleMovementAcceleration.value[4] = 3.5f;
    parameters.muscleCrawlingAcceleration.value[5] = 4.5f;
    parameters.muscleBendingAcceleration.value[6] = 5.5f;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableMuscles);
    EXPECT_FLOAT_EQ(2.5f, config.muscleEnergyCost.at(3));
    EXPECT_FLOAT_EQ(3.5f, config.muscleMovementAcceleration.at(4));
    EXPECT_FLOAT_EQ(4.5f, config.muscleCrawlingAcceleration.at(5));
    EXPECT_FLOAT_EQ(5.5f, config.muscleBendingAcceleration.at(6));
}

TEST(MetalSceneTests, decaySettingsPreserveIndependentLayerOverridesAndAgeLimits)
{
    SimulationParameters parameters;
    parameters.minCellEnergy.baseValue[3] = 57;
    parameters.cellDeathProbability.baseValue[3] = 0.25f;
    parameters.maxCellAge.value[3] = 123;
    parameters.freeCellMaxAge.value[3] = -1;
    parameters.numLayers = 2;
    parameters.minCellEnergy.layerValues[0].enabled = true;
    parameters.minCellEnergy.layerValues[0].value[3] = 76;
    parameters.cellDeathProbability.layerValues[0].enabled = false;
    parameters.cellDeathProbability.layerValues[0].value[3] = 0.75f;
    parameters.cellDeathProbability.layerValues[1].enabled = true;
    parameters.cellDeathProbability.layerValues[1].value[3] = 0.5f;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableCellDecay);
    EXPECT_FALSE(config.previewCellDecay);
    EXPECT_FLOAT_EQ(57, config.minCellEnergy.at(3));
    EXPECT_FLOAT_EQ(0.25f, config.cellDeathProbability.at(3));
    EXPECT_EQ(123, config.maxCellAge.at(3));
    EXPECT_EQ(-1, config.maxFreeCellAge.at(3));
    ASSERT_EQ(2, config.layers.size());
    EXPECT_TRUE(config.layers.at(0).minCellEnergyEnabled);
    EXPECT_FLOAT_EQ(76, config.layers.at(0).minCellEnergy.at(3));
    EXPECT_FALSE(config.layers.at(0).cellDeathProbabilityEnabled);
    EXPECT_FLOAT_EQ(0.75f, config.layers.at(0).cellDeathProbability.at(3));
    EXPECT_FALSE(config.layers.at(1).minCellEnergyEnabled);
    EXPECT_TRUE(config.layers.at(1).cellDeathProbabilityEnabled);
    EXPECT_FLOAT_EQ(0.5f, config.layers.at(1).cellDeathProbability.at(3));
}

TEST(MetalSceneTests, reconnectorModesAndRestrictionsRoundtripWithoutMutation)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellType(ReconnectorDesc().mode(ReconnectSolidDesc()))),
         ObjectDesc().id(2).pos({22, 40}).type(CellDesc().cellType(ReconnectorDesc().mode(ReconnectFreeCellDesc().restrictToColors(0x24)))),
         ObjectDesc().id(3).pos({24, 40}).type(CellDesc().cellType(ReconnectorDesc().mode(
             ReconnectCreatureDesc().restrictToColors(0x12).minNumCells(3).maxNumCells(11).restrictToLineage(LineageRestriction_RelatedLineage))))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(RECONNECT_SOLID, buffers.signalCells.at(0).mode);
    EXPECT_EQ(0x24, buffers.signalCells.at(1).reconnectorColors);
    EXPECT_EQ(3, buffers.signalCells.at(2).reconnectorMinCells);
    EXPECT_EQ(11, buffers.signalCells.at(2).reconnectorMaxCells);
    EXPECT_EQ(1, buffers.signalCells.at(2).lineageRestriction);
    auto original = scene;
    auto readback = [&]
    {
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells,
            buffers.muscleCells);
    };
    readback();
    EXPECT_EQ(original, scene);
    for (int variant = 0; variant < 4; ++variant)
    {
        auto saved = buffers.signalCells.at(2);
        auto& state = buffers.signalCells.at(2);
        switch (variant)
        {
        case 0:
            state.reconnectorColors ^= 1;
            break;
        case 1:
            ++state.reconnectorMinCells;
            break;
        case 2:
            ++state.reconnectorMaxCells;
            break;
        case 3:
            state.lineageRestriction = 2;
            break;
        }
        EXPECT_THROW(readback(), std::invalid_argument);
        EXPECT_EQ(original, scene);
        state = saved;
    }
}

TEST(MetalSceneTests, reconnectorSettingsKeepPerColorSearchAndBlockingRadii)
{
    SimulationParameters parameters;
    parameters.reconnectorRadius.value[3] = 7.5f;
    parameters.attackerRadius.value[4] = 3.5f;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableReconnectors);
    EXPECT_FLOAT_EQ(7.5f, config.reconnectorRadius.at(3));
    EXPECT_FLOAT_EQ(3.5f, config.attackerRadius.at(4));
}

TEST(MetalSceneTests, detonatorStateRoundtripsAndInvalidReadbackIsTransactional)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellType(DetonatorDesc().countdown(-2)))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(DETONATOR_READY, buffers.signalCells.at(0).detonatorState);
    EXPECT_EQ(-2, buffers.signalCells.at(0).detonatorCountdown);
    buffers.signalCells.at(0).detonatorState = DETONATOR_ACTIVATED;
    buffers.signalCells.at(0).detonatorCountdown = 7;
    auto readback = [&]
    {
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralStates,
            buffers.signalCells,
            buffers.signalEntries,
            buffers.sensorCells,
            buffers.muscleCells);
    };
    readback();
    auto const& actual = std::get<DetonatorDesc>(scene._objects.at(0).getCellRef()._cellType);
    EXPECT_EQ(DetonatorState_Activated, actual._state);
    EXPECT_EQ(7, actual._countdown);
    auto original = scene;
    buffers.signalCells.at(0).detonatorState = 3;
    EXPECT_THROW(readback(), std::invalid_argument);
    EXPECT_EQ(original, scene);
}

TEST(MetalSceneTests, detonatorSettingsPreservePerColorRadiusAndChainProbability)
{
    SimulationParameters parameters;
    parameters.detonatorRadius.value[3] = 12;
    parameters.detonatorChainExplosionProbability.value[4] = 0.75f;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_TRUE(config.enableDetonators);
    EXPECT_FLOAT_EQ(12, config.detonatorRadius.at(3));
    EXPECT_FLOAT_EQ(0.75f, config.detonatorChainProbability.at(4));
}

TEST(MetalSceneTests, voidReadbackRequiresExplicitRemovalAndPreservesLiveMetadata)
{
    auto scene = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().usableEnergy(100)),
         ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(
             CellDesc().usableEnergy(100).rawEnergy(3).cellType(VoidDesc()).constructor(ConstructorDesc().reservedEnergy(17))),
         ObjectDesc().id(3).pos({21, 41}).stiffness(0).type(CellDesc().usableEnergy(100))});
    scene.addConnection(1, 2).addConnection(2, 3).addConnection(1, 3);
    auto original = scene;
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableVoids = true;
    MetalPhysics physics(config);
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
        buffers.muscleCells);
    physics.step();
    auto readback = [&](bool allowRemoval)
    {
        MetalSceneConverter::updateScene(
            scene,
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
            allowRemoval);
    };
    EXPECT_THROW(readback(false), std::invalid_argument);
    EXPECT_EQ(original, scene);
    readback(true);
    ASSERT_EQ(2, scene._objects.size());
    EXPECT_EQ(1, scene._objects.at(0)._id);
    EXPECT_EQ(3, scene._objects.at(1)._id);
    EXPECT_FLOAT_EQ(160, scene._objects.at(0).getCellRef()._usableEnergy);
    EXPECT_FLOAT_EQ(160, scene._objects.at(1).getCellRef()._usableEnergy);
    EXPECT_EQ(2, scene._creatures.at(0)._numCells);
    EXPECT_EQ(1, MetalSceneConverter::getLiveScene(scene)._creatures.size());
}

TEST(MetalSceneTests, removingTheLastCellKeepsCacheHistoryAndExportsOnlyItsEnergy)
{
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().usableEnergy(100).cellType(VoidDesc()))});
    auto buffers = MetalSceneConverter::toBuffers(scene);
    PhysicsSettings config;
    config.enableVoids = true;
    MetalPhysics physics(config);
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
        buffers.muscleCells);
    physics.setEnergyParticles({}, {}, buffers.nextEntityId);
    physics.step();
    MetalSceneConverter::updateScene(
        scene,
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
        true);
    EXPECT_TRUE(scene._objects.empty());
    ASSERT_EQ(1, scene._creatures.size());
    EXPECT_EQ(0, scene._creatures.at(0)._numCells);
    auto live = MetalSceneConverter::getLiveScene(scene);
    EXPECT_TRUE(live._objects.empty());
    EXPECT_TRUE(live._creatures.empty());
    EXPECT_TRUE(live._genomes.empty());
    ASSERT_EQ(1, live._energies.size());
    EXPECT_FLOAT_EQ(100, live._energies.at(0)._energy);
}

TEST(MetalSceneTests, constructorConfigurationAndGenomeBudgetTables)
{
    auto child = ConstructorGenomeDesc().geneIndex(1).provideEnergy(ProvideEnergyGenome_TransitiveCells).numBranches(2).numConcatenations(3);
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc().constructor(child), NodeDesc()}), GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    auto constructor = ConstructorDesc()
                           .autoTriggerInterval(17)
                           .constructionAngle(-27)
                           .provideEnergy(ProvideEnergy_TransitiveCells)
                           .reservedEnergy(23)
                           .separation(true)
                           .numConcatenations(4);
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).type(CellDesc().constructor(constructor))}, CreatureDesc(), genome);
    auto buffers = MetalSceneConverter::toBuffers(scene);
    ASSERT_EQ(2, buffers.constructorGenes.size());
    ASSERT_EQ(4, buffers.constructorNodes.size());
    EXPECT_EQ(14, buffers.constructorGenes.at(0).transitiveCells);
    EXPECT_EQ(2, buffers.constructorGenes.at(1).transitiveCells);
    EXPECT_EQ(2, buffers.constructorNodes.at(0).numBranches);
    EXPECT_EQ(3, buffers.constructorNodes.at(0).numConcatenations);
    auto const& state = buffers.cellStates.at(0);
    EXPECT_EQ(17, state.constructorAutoTriggerInterval);
    EXPECT_FLOAT_EQ(-27, state.constructorAngle);
    EXPECT_EQ(1, state.constructorProvideEnergy);
    EXPECT_EQ(1, state.constructorSeparation);
    auto unchanged = scene;
    MetalSceneConverter::updateScene(
        scene,
        buffers.particles,
        buffers.connections,
        buffers.properties,
        buffers.objectEnergies,
        buffers.energies,
        buffers.energyIds,
        buffers.cellStates,
        buffers.creatureStates);
    EXPECT_EQ(unchanged, scene);
    buffers.cellStates.at(0).constructorAngle += 1;
    EXPECT_THROW(
        MetalSceneConverter::updateScene(
            scene,
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.energies,
            buffers.energyIds,
            buffers.cellStates,
            buffers.creatureStates),
        std::invalid_argument);
    EXPECT_EQ(unchanged, scene);
}

TEST(MetalSceneTests, constructorTransitiveCountsFollowRootTraversalAndCycleFrontier)
{
    auto constructor = [](int gene) { return ConstructorGenomeDesc().geneIndex(gene).provideEnergy(ProvideEnergyGenome_TransitiveCells); };
    auto genome = GenomeDesc().genes(
        {GeneDesc().nodes({NodeDesc().constructor(constructor(1))}),
         GeneDesc().nodes({NodeDesc().constructor(constructor(2))}),
         GeneDesc().nodes({NodeDesc().constructor(constructor(1))}),
         GeneDesc().nodes({NodeDesc(), NodeDesc(), NodeDesc()})});
    auto scene = ContentDesc().addCreature({ObjectDesc().id(1).type(CellDesc())}, CreatureDesc(), genome);
    auto buffers = MetalSceneConverter::toBuffers(scene);
    EXPECT_EQ(3, buffers.constructorGenes.at(0).transitiveCells);
    EXPECT_EQ(2, buffers.constructorGenes.at(1).transitiveCells);
    EXPECT_EQ(1, buffers.constructorGenes.at(2).transitiveCells);
    EXPECT_EQ(0, buffers.constructorGenes.at(3).transitiveCells);
}

TEST(MetalSceneTests, constructorSupplyClampsAndInfiniteConcatenationEncoding)
{
    for (int concatenations : {std::numeric_limits<int>::max(), std::numeric_limits<int>::max() - 1, -1})
    {
        auto child = ConstructorGenomeDesc().geneIndex(1).numBranches(255).numConcatenations(concatenations);
        auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc().constructor(child)}), GeneDesc().nodes({NodeDesc(), NodeDesc()})});
        auto scene = ContentDesc().addCreature({ObjectDesc().id(1).type(CellDesc())}, CreatureDesc(), genome);
        auto buffers = MetalSceneConverter::toBuffers(scene);
        EXPECT_EQ(concatenations == std::numeric_limits<int>::max() - 1 ? 1000000 : 511, buffers.constructorGenes.at(0).transitiveCells);
    }
}

TEST(MetalSceneTests, constructorInflowSettingsAreConvertedWithoutEnablingCellCreation)
{
    SimulationParameters parameters;
    parameters.externalEnergyInflowForConstructor.value[3] = 12;
    parameters.externalEnergyInflowThresholdFactor.value[3] = 0.375f;
    parameters.externalEnergyInflowOnlyForFirstOffspring.value[3] = true;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, parameters);
    EXPECT_FALSE(config.enableConstructorPreparation);
    EXPECT_FLOAT_EQ(12, config.constructorInflowRates.at(3));
    EXPECT_FLOAT_EQ(0.375f, config.constructorInflowThresholds.at(3));
    EXPECT_EQ(1, config.constructorInflowOnlyFirstOffspring.at(3));
}

TEST(MetalSceneTests, unusedEventPositionsSurviveGpuReadbackAndBinarySerialization)
{
    for (auto const [event, counter] : std::vector<std::pair<CellEvent, int>>{
             {CellEvent_No, 0}, {CellEvent_No, 5}, {CellEvent_Attacking, 5}, {CellEvent_Attacked, 0}, {CellEvent_Detonation, 0}, {CellEvent_Detonation, 5}})
    {
        SCOPED_TRACE(int(event));
        SCOPED_TRACE(counter);
        auto content = ContentDesc().addCreature({ObjectDesc().id(0).pos({20, 40}).type(
            CellDesc().event(event).eventCounter(counter).eventPos({std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}))});
        auto buffers = MetalSceneConverter::toBuffers(content);
        PhysicsSettings config;
        config.enableCellEvents = true;
        MetalPhysics physics(config);
        physics.setParticles(
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralNetworks,
            buffers.neuralStates);
        physics.step();
        MetalSceneConverter::updateScene(
            content,
            physics.getParticles(),
            physics.getConnectionStorage(),
            physics.getParticleProperties(),
            physics.getObjectEnergies(),
            physics.getEnergyParticles(),
            physics.getEnergyIds(),
            physics.getCellStates(),
            physics.getCreatureStates(),
            physics.getNeuralStates());
        auto const& cell = content._objects.at(0).getCellRef();
        EXPECT_EQ(event, cell._event);
        EXPECT_EQ(std::max(0, counter - 1), cell._eventCounter);
        EXPECT_TRUE(std::isnan(cell._eventPos.x));
        EXPECT_TRUE(std::isinf(cell._eventPos.y));
        SimulationDesc simulation;
        simulation._worldSize = {128, 128};
        simulation._mainData = content;
        std::string serialized;
        ASSERT_TRUE(SerializerService::get().serializeSimulationToString(serialized, simulation));
        SimulationDesc restored;
        ASSERT_TRUE(SerializerService::get().deserializeSimulationFromString(restored, serialized));
        auto const& restoredCell = restored._mainData._objects.at(0).getCellRef();
        EXPECT_EQ(event, restoredCell._event);
        EXPECT_EQ(cell._eventCounter, restoredCell._eventCounter);
        EXPECT_TRUE(std::isnan(restoredCell._eventPos.x));
        EXPECT_TRUE(std::isinf(restoredCell._eventPos.y));
    }
}

TEST(MetalSceneTests, activeAttackPositionsMustBeFiniteOnUploadAndReadback)
{
    auto content = ContentDesc().addCreature({ObjectDesc().id(0).pos({20, 40}).type(CellDesc().event(CellEvent_Attacked).eventCounter(5).eventPos({10, 10}))});
    auto buffers = MetalSceneConverter::toBuffers(content);
    MetalPhysics physics(PhysicsSettings{});
    auto upload = [&](auto const& states)
    {
        physics.setParticles(
            buffers.particles,
            buffers.connections,
            buffers.properties,
            buffers.objectEnergies,
            buffers.cellStates,
            buffers.creatureStates,
            buffers.neuralNetworks,
            states);
    };
    upload(buffers.neuralStates);
    for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        auto states = buffers.neuralStates;
        states.at(0).eventPosition.x = value;
        EXPECT_THROW(upload(states), std::invalid_argument);
        EXPECT_FLOAT_EQ(10, physics.getNeuralStates().at(0).eventPosition.x);
        auto before = content;
        EXPECT_THROW(
            MetalSceneConverter::updateScene(
                content,
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.energies,
                buffers.energyIds,
                buffers.cellStates,
                buffers.creatureStates,
                states),
            std::invalid_argument);
        EXPECT_EQ(before, content);
    }
}

TEST(MetalSceneTests, connectionSectorDriftAboveOneTurnIsPreserved)
{
    auto content = createScene();
    content._objects.at(0)._connections.at(0)._angleFromPrevious = 360.03125f;
    auto buffers = MetalSceneConverter::toBuffers(content);
    MetalPhysics physics(PhysicsSettings{});
    physics.setParticles(buffers.particles, buffers.connections, buffers.properties, buffers.objectEnergies);
    physics.step();
    MetalSceneConverter::updateScene(
        content,
        physics.getParticles(),
        physics.getConnectionStorage(),
        physics.getParticleProperties(),
        physics.getObjectEnergies(),
        physics.getEnergyParticles(),
        physics.getEnergyIds());
    EXPECT_FLOAT_EQ(360.03125f, content._objects.at(0)._connections.at(0)._angleFromPrevious);
}
