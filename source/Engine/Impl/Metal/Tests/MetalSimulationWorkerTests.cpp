#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>
#include <future>

#include <gtest/gtest.h>

#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/InspectedEntityIds.h>
#include <Engine/Interface/SimulationSelection.h>
#include <Engine/Interface/StatisticsHistoryService.h>
#include <Engine/Impl/SimulationFacadeImpl.h>
#include <Engine/Impl/Metal/MetalPhysicsSettingsConverter.h>
#include <Engine/Impl/Metal/MetalEditData.h>
#include <Engine/Impl/Metal/MetalRandom.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>
#include <Engine/Impl/Metal/MetalStatisticsCollector.h>
#include <Engine/Impl/Metal/MetalStatisticsEnergy.h>

namespace
{
    SimulationParameters parameters()
    {
        SimulationParameters result;
        result.friction.baseValue = 0;
        result.innerFriction.value = 0;
        result.pressureStrength.value = 0;
        result.viscosityStrength.value = 0;
        result.particleTransformationAllowed.value = false;
        result.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        return result;
    }

    ContentDesc scene()
    {
        ContentDesc result;
        result._objects = {
            ObjectDesc().id(1).pos({10, 10}).vel({0.5f, 0.25f}).type(SolidDesc().energy(10)),
            ObjectDesc().id(2).pos({30, 30}).type(FluidDesc().energy(20)),
            ObjectDesc().id(3).pos({50, 50}).type(FreeCellDesc().energy(30))};
        result.addCreature(
            {ObjectDesc().id(4).pos({70, 70}).type(CellDesc().usableEnergy(100))},
            CreatureDesc().lineageId(7).generation(5),
            GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc().color(3)})}));
        return result;
    }

    void upload(AlienMetal::MetalPhysics& physics, ContentDesc const& content)
    {
        auto buffers = AlienMetal::MetalSceneConverter::toBuffers(content);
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
        physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
    }

    void expectStatisticsEqual(StatisticsEntry const& expected, StatisticsEntry const& actual)
    {
        auto const& a = expected.objectStatistics;
        auto const& b = actual.objectStatistics;
        EXPECT_EQ(a.numSolidObjects, b.numSolidObjects);
        EXPECT_EQ(a.numFluidObjects, b.numFluidObjects);
        EXPECT_EQ(a.numFreeCellObjects, b.numFreeCellObjects);
        EXPECT_EQ(a.numCellObjects, b.numCellObjects);
        EXPECT_EQ(a.numEnergyParticles, b.numEnergyParticles);
        EXPECT_DOUBLE_EQ(a.totalInternalEnergy, b.totalInternalEnergy);
        ASSERT_EQ(expected.lineageEntries.size(), actual.lineageEntries.size());
        for (std::size_t i = 0; i < expected.lineageEntries.size(); ++i)
        {
            auto const& x = expected.lineageEntries.at(i);
            auto const& y = actual.lineageEntries.at(i);
            EXPECT_EQ(x.lineageId, y.lineageId);
            EXPECT_EQ(x.colorBitset, y.colorBitset);
            EXPECT_EQ(x.numCreatures, y.numCreatures);
            EXPECT_EQ(x.numGenomes, y.numGenomes);
            EXPECT_EQ(x.sumCreatureCells, y.sumCreatureCells);
            EXPECT_EQ(x.sumCreatureGenerations, y.sumCreatureGenerations);
            EXPECT_EQ(x.sumGenomeNodes, y.sumGenomeNodes);
            EXPECT_DOUBLE_EQ(x.sumMutationRates, y.sumMutationRates);
            EXPECT_DOUBLE_EQ(x.sumCreatureEnergy, y.sumCreatureEnergy);
            EXPECT_EQ(x.representativeCellId, y.representativeCellId);
            EXPECT_EQ(x.numCreatedCreatures, y.numCreatedCreatures);
            EXPECT_DOUBLE_EQ(x.totalMutations, y.totalMutations);
            EXPECT_DOUBLE_EQ(x.totalAttackedEnergy, y.totalAttackedEnergy);
            EXPECT_DOUBLE_EQ(x.totalMuscleActivity, y.totalMuscleActivity);
        }
    }
}

TEST(MetalSimulationWorkerTests, ownedSceneUpdatesReuseStorageAndKeepLvalueInputsAtomic)
{
    using namespace AlienMetal;
    MetalPhysics physics(MetalPhysicsSettingsConverter::convert({128, 128}, parameters()));
    auto content = scene();
    upload(physics, content);
    physics.step();
    auto view = physics.getSceneView();
    auto energyIds = physics.getEnergyIds();
    auto before = content;
    auto expected = MetalSceneConverter::updateOwnedScene(content, view, energyIds);
    EXPECT_EQ(before, content);
    auto objectStorage = content._objects.data();
    auto creatureStorage = content._creatures.data();
    auto genomeStorage = content._genomes.data();
    auto updated = MetalSceneConverter::updateOwnedScene(std::move(content), view, energyIds);
    EXPECT_EQ(expected, updated);
    EXPECT_EQ(objectStorage, updated._objects.data());
    EXPECT_EQ(creatureStorage, updated._creatures.data());
    EXPECT_EQ(genomeStorage, updated._genomes.data());
    auto energies = physics.getObjectEnergies();
    energies.back().usableEnergy = -1;
    view.objectEnergies = energies;
    before = updated;
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(updated, view, energyIds), std::invalid_argument);
    EXPECT_EQ(before, updated);
}

TEST(MetalSimulationWorkerTests, reconstructedObjectCacheMatchesCompleteGpuReadbackForEveryCellFunction)
{
    using namespace AlienMetal;
    std::vector<CellTypeDesc> types{BaseDesc(), DepotDesc().storedUsableEnergy(37),
        SensorDesc().mode(DetectCreatureDesc().minNumCells(3).maxNumCells(30).restrictToColors(5)).minRange(2).maxRange(70),
        GeneratorDesc(), AttackerDesc(), InjectorDesc(), MuscleDesc(), DefenderDesc(), ReconnectorDesc(),
        DetonatorDesc().countdown(27), DigestorDesc().rawEnergyConductivity(0.73f),
        MemoryDesc().mode(SignalStorageDesc().readOnly(true)).signalEntries({SignalEntryDesc(), SignalEntryDesc()}),
        CommunicatorDesc(), VoidDesc(), SensorDesc(),
        SensorDesc().mode(DetectCreatureDesc().minNumCells(0).maxNumCells(0)),
        ReconnectorDesc().mode(ReconnectCreatureDesc()),
        MemoryDesc().mode(SignalDelayDesc().numSignalEntriesInitialized(2).ringBufferIndex(1))
            .signalEntries({SignalEntryDesc(), SignalEntryDesc()})};
    auto content = scene();
    for (size_t i = 0; i < types.size(); ++i)
    {
        auto cell = CellDesc().cellType(types.at(i)).frontAngle(17).rawEnergy(31).usableEnergy(170)
            .constructor(ConstructorDesc().reservedEnergy(13).geneIndex(0).autoTriggerInterval(i % 2 == 0 ? std::optional<int>(0) : std::nullopt))
            .neuralNetwork(NeuralNetDesc().weight(0, 2, NeuralNetWeight::fromRawValue(-27)).bias(3, 0.25f).connectionWeight(2, -0.5f));
        cell._neuralActivity._signals.at(2) = -0.7f;
        cell._neuralActivity._memory.at(3) = 0.4f;
        content.addCreature({ObjectDesc().id(1000 + i).pos({10 + float(i % 7) * 12, 80 + float(i / 7) * 12}).color(int(i % 10)).type(cell)});
    }
    content._objects.at(0)._sticky = true;
    content._objects.at(0)._isStatic = true;
    content._energies = {EnergyDesc().id(5000).pos({30, 100}).energy(71), EnergyDesc().id(4999).pos({20, 100}).energy(73)};
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    for (int frame = 0; frame < 3; ++frame)
    {
        auto view = physics.getSceneView();
        auto ids = physics.getEnergyIds();
        auto expected = MetalSceneConverter::updateOwnedScene(content, view, ids, true);
        auto objectMetadata = MetalSceneConverter::captureObjectMetadata(content);
        auto metadata = content;
        metadata._objects.clear();
        auto reconstructed = MetalSceneConverter::updateOwnedScene(
            metadata, view, ids, true, &objectMetadata);
        EXPECT_EQ(expected, reconstructed) << "GPU frame " << frame;
        expectStatisticsEqual(MetalStatisticsCollector::collect(expected, {}), MetalStatisticsCollector::collect(physics, {}));
        for (auto const& object : expected._objects)
        {
            std::vector<uint64_t> requested{object._id};
            auto inspected = MetalSceneConverter::getInspectedScene(metadata, objectMetadata, view, ids, requested);
            EXPECT_EQ(SimulationSelection::getInspectedData(expected, requested), inspected) << "inspected object " << object._id;
            auto indices = physics.getInspectionObjectIndices(requested);
            EXPECT_EQ(inspected, MetalSceneConverter::getInspectedScene(metadata, objectMetadata, view, ids, requested, std::span<UInt const>(indices)));
        }
        auto partial = view;
        partial.neuralNetworks = {};
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(metadata, partial, ids, true, &objectMetadata),
            std::invalid_argument);
        EXPECT_THROW(MetalSceneConverter::updateOwnedScene(content, view, ids, true, &objectMetadata),
            std::invalid_argument);
        EXPECT_EQ(expected, MetalSceneConverter::updateOwnedScene(content, physics.getSceneView(), ids, true));
        content = std::move(expected);
        physics.step();
    }
}

TEST(MetalSimulationWorkerTests, objectReconstructionRejectsIncompleteCreatureMetadata)
{
    using namespace AlienMetal;
    auto content = ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(CellDesc().usableEnergy(83))});
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    content = MetalSceneConverter::updateOwnedScene(std::move(content), physics.getSceneView(), physics.getEnergyIds(), true);
    physics.step();
    EXPECT_NO_THROW(MetalSceneConverter::updateOwnedScene(content, physics.getSceneView(), physics.getEnergyIds(), true));
    auto objectMetadata = MetalSceneConverter::captureObjectMetadata(content);
    content._objects.clear();
    EXPECT_THROW(MetalSceneConverter::updateOwnedScene(
        content, physics.getSceneView(), physics.getEnergyIds(), true, &objectMetadata), std::invalid_argument);
    EXPECT_THROW(MetalSceneConverter::getInspectedScene(content, objectMetadata, physics.getSceneView(), physics.getEnergyIds(), std::vector<uint64_t>{1}),
        std::invalid_argument);
}

TEST(MetalSimulationWorkerTests, GpuInspectionGrowsForIncomingNeighborsAndRejectsMalformedGraphs)
{
    using namespace AlienMetal;
    ContentDesc content;
    constexpr UInt COUNT = 193;
    constexpr uint64_t ROOT_ID = (uint64_t(1) << 63) + 1000;
    for (UInt i = 0; i < COUNT; ++i)
    {
        auto object = ObjectDesc().id(ROOT_ID + i).pos({10 + float(i % 10), 10 + float(i / 10)}).type(SolidDesc());
        if (i != 0)
        {
            object._connections.push_back(ConnectionDesc().objectId(ROOT_ID).distance(1).angleFromPrevious(360));
        }
        content._objects.push_back(object);
    }
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(MetalSceneConverter::toBuffers(content));
    std::vector<uint64_t> requested{ROOT_ID};
    auto indices = physics.getInspectionObjectIndices(requested);
    ASSERT_EQ(COUNT, indices.size());
    for (UInt i = 0; i < COUNT; ++i)
    {
        EXPECT_EQ(i, indices.at(i));
    }
    auto metadata = content;
    metadata._objects.clear();
    auto objectMetadata = MetalSceneConverter::captureObjectMetadata(content);
    auto view = physics.getSceneView();
    EXPECT_EQ(SimulationSelection::getInspectedData(content, requested),
        MetalSceneConverter::getInspectedScene(metadata, objectMetadata, view, {}, requested, std::span<UInt const>(indices)));
    EXPECT_TRUE(physics.getInspectionObjectIndices({}).empty());
    EXPECT_TRUE(physics.getInspectionObjectIndices(std::vector<uint64_t>{999999}).empty());
    auto* connections = const_cast<Connection*>(view.connections.data());
    auto target = connections[0].particleIndex;
    connections[0].particleIndex = INVALID_INDEX;
    EXPECT_THROW(physics.getInspectionObjectIndices(requested), std::invalid_argument);
    connections[0].particleIndex = target;
    auto* particles = const_cast<Particle*>(view.particles.data());
    auto count = particles[0].connectionCount;
    particles[0].connectionCount = INVALID_INDEX;
    EXPECT_THROW(physics.getInspectionObjectIndices(requested), std::invalid_argument);
    particles[0].connectionCount = count;
    EXPECT_EQ(indices, physics.getInspectionObjectIndices(requested));
}

TEST(MetalSimulationWorkerTests, InspectionReadsOnlyRequestedMemorySlotsAndPreservesStorageValidation)
{
    using namespace AlienMetal;
    auto cell = CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc().channels({0.25f, 0, 0, 0, 0, 0, 0, 0})}));
    auto input = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20}).type(cell)});
    input.addCreature({ObjectDesc().id(2).pos({40, 40}).type(cell)});
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(MetalSceneConverter::toBuffers(input));
    auto view = physics.getSceneView();
    auto complete = MetalSceneConverter::updateOwnedScene(input, view, {}, true);
    auto objectMetadata = MetalSceneConverter::captureObjectMetadata(input);
    std::vector<uint64_t> requested{1};
    auto indices = physics.getInspectionObjectIndices(requested);
    auto* entries = const_cast<SignalEntryData*>(view.signalEntries.data());
    auto otherStart = view.signalCells[1].entryStart;
    auto value = entries[otherStart].channels[0];
    entries[otherStart].channels[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(SimulationSelection::getInspectedData(complete, requested),
        MetalSceneConverter::getInspectedScene(input, objectMetadata, view, {}, requested, std::span<UInt const>(indices)));
    entries[otherStart].channels[0] = value;
    requested = {1, 2};
    indices = physics.getInspectionObjectIndices(requested);
    EXPECT_EQ(SimulationSelection::getInspectedData(complete, requested),
        MetalSceneConverter::getInspectedScene(input, objectMetadata, view, {}, requested, std::span<UInt const>(indices)));
    auto signals = physics.getSignalCells();
    signals.at(1).entryStart = signals.at(0).entryStart;
    view.signalCells = signals;
    EXPECT_THROW(MetalSceneConverter::getInspectedScene(input, objectMetadata, view, {}, requested, std::span<UInt const>(indices)),
        std::invalid_argument);
}

TEST(MetalSimulationWorkerTests, objectEvictionPreservesFluidGlowAndRepeatedSaveInspectionAndSelection)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    auto input = scene();
    input._objects.at(1).getFluidRef()._glow = -0.0f;
    input._objects.push_back(ObjectDesc().id(18).pos({40, 40}).type(FluidDesc().glow(0.7f)));
    facade.setSimulationData(input);
    for (int cycle = 0; cycle < 3; ++cycle)
    {
        facade.calcTimesteps(2);
        auto saved = facade.getSimulationData();
        ASSERT_EQ(5, saved._objects.size());
        EXPECT_EQ(std::bit_cast<uint32_t>(-0.0f), std::bit_cast<uint32_t>(saved._objects.at(1).getFluidRef()._glow));
        EXPECT_FLOAT_EQ(0.7f, saved._objects.back().getFluidRef()._glow);
        facade.readSimulationData([&](ContentDesc const& borrowed) { EXPECT_EQ(saved, borrowed); });
        auto inspected = facade.getInspectedSimulationData({4});
        ASSERT_EQ(1, inspected._objects.size());
        EXPECT_EQ(saved._objects.at(3), inspected._objects.at(0));
    }
    facade.switchSelection({70, 70}, 2);
    facade.calcTimesteps(2);
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    EXPECT_EQ(1, facade.getSelectedSimulationData(false)._objects.size());
}

TEST(MetalSimulationWorkerTests, InspectsEvictedObjectsNeighborsAndEnergiesBeforeFullReadback)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    auto input = scene();
    input._objects.push_back(ObjectDesc().id(18).pos({40, 40}).type(FluidDesc().glow(-0.0f)));
    input._objects.at(2)._pos = {11, 10};
    input._objects.at(3)._pos = {12, 10};
    input._energies = {EnergyDesc().id(80).pos({35, 45}).energy(17), EnergyDesc().id(70).pos({60, 70}).energy(19)};
    input.addConnection(1, 3).addConnection(3, 4);
    facade.setSimulationData(input);
    for (int cycle = 0; cycle < 3; ++cycle)
    {
        facade.calcTimesteps(2);
        auto timestep = facade.getCurrentTimestep();
        std::vector<std::vector<uint64_t>> requests{{4}, {1}, {18}, {80, 70}, {4, 80, 4}, {}, {99999},
            {4, Const::MaxInspectedObjects_Break, 1}, std::vector<uint64_t>(Const::MaxInspectedObjects, 4),
            std::vector<uint64_t>(Const::MaxInspectedObjects + 1, 4)};
        std::vector<ContentDesc> results;
        for (auto const& ids : requests)
        {
            results.push_back(facade.getInspectedSimulationData(ids));
        }
        auto complete = facade.getSimulationData();
        EXPECT_EQ(2, results.at(0)._objects.size());
        for (size_t i = 0; i < requests.size(); ++i)
        {
            EXPECT_EQ(SimulationSelection::getInspectedData(complete, requests.at(i)), results.at(i));
        }
        auto glow = results.at(2)._objects.at(0).getFluidRef()._glow;
        EXPECT_EQ(std::bit_cast<uint32_t>(-0.0f), std::bit_cast<uint32_t>(glow));
        EXPECT_EQ(timestep, facade.getCurrentTimestep());
        EXPECT_EQ(0, facade.getSelectionShallowData().numObjects);
        EXPECT_FALSE(facade.isSimulationRunning());
    }
}

TEST(MetalSimulationWorkerTests, QueuedInspectionGetsAccessWhenPhysicsExceedsItsTpsInterval)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(SolidDesc())}));
    facade.setTpsRestriction(1000000);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade.getCurrentTimestep() < 2 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    auto result = std::async(std::launch::async, [&] { return facade.getInspectedSimulationData({1}); });
    auto status = result.wait_for(std::chrono::seconds(2));
    facade.pauseSimulation();
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(1, result.get()._objects.size());
}

TEST(MetalSimulationWorkerTests, InspectsGpuUpdatedEnergyOnlyWorldsWithoutObjectMetadata)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    ContentDesc input;
    input._energies = {EnergyDesc().id(800).pos({20, 20}).vel({0.1f, -0.1f}).energy(11),
        EnergyDesc().id(700).pos({40, 40}).vel({-0.1f, 0.1f}).energy(13)};
    facade.setSimulationDataOwned(std::move(input));
    facade.calcTimesteps(2);
    auto inspected = facade.getInspectedSimulationData({800, 700});
    EXPECT_TRUE(inspected._objects.empty());
    ASSERT_EQ(2, inspected._energies.size());
    EXPECT_EQ(SimulationSelection::getInspectedData(facade.getSimulationData(), {800, 700}), inspected);
    EXPECT_EQ(2, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, sharedReadbackMatchesOwnedPlanesBeforeAndAfterStepping)
{
    using namespace AlienMetal;
    MetalPhysics physics(MetalPhysicsSettingsConverter::convert({128, 128}, parameters()));
    auto content = scene();
    content._energies = {EnergyDesc().id(8).pos({40, 20}).energy(10)};
    upload(physics, content);
    auto compare = []<typename T, typename Allocator>(std::span<T const> view, std::vector<T, Allocator> const& owned)
    {
        ASSERT_EQ(owned.size(), view.size());
        if (!owned.empty())
        {
            EXPECT_NE(owned.data(), view.data());
            EXPECT_EQ(0, std::memcmp(owned.data(), view.data(), view.size_bytes()));
        }
    };
    for (int i = 0; i < 2; ++i)
    {
        auto view = physics.getSceneView();
        EXPECT_EQ(view.particles.data(), physics.getSceneView().particles.data());
        compare(view.particles, physics.getParticles());
        compare(view.connections, physics.getConnectionStorage());
        compare(view.properties, physics.getParticleProperties());
        compare(view.objectEnergies, physics.getObjectEnergies());
        compare(view.energies, physics.getEnergyParticles());
        compare(view.cellStates, physics.getCellStates());
        compare(view.creatureStates, physics.getCreatureStates());
        compare(view.neuralStates, physics.getNeuralStates());
        compare(view.signalCells, physics.getSignalCells());
        compare(view.signalEntries, physics.getSignalEntries());
        auto sensors = physics.getSensorCells();
        ASSERT_EQ(view.particles.size(), sensors.size());
        for (std::size_t i = 0; i < sensors.size(); ++i)
        {
            EXPECT_EQ(0, std::memcmp(&view.getSensorCell(i), &sensors.at(i), sizeof(SensorCellData)));
        }
        compare(view.muscleCells, physics.getMuscleCells());
        compare(view.genomeStates, physics.getGenomeStates());
        compare(view.genomeNodes, physics.getGenomeNodes());
        auto networks = physics.getNeuralNetworks();
        ASSERT_EQ(view.particles.size(), networks.size());
        for (std::size_t index = 0; index < networks.size(); ++index)
        {
            EXPECT_EQ(0, std::memcmp(&view.getNeuralNetwork(index), &networks.at(index), sizeof(NeuralNetworkData)));
        }
        compare(view.genomeGenes, physics.getGenomeGenes());
        compare(view.genomeEntries, physics.getGenomeEntries());
        physics.step();
    }
}

TEST(MetalSimulationWorkerTests, sharedReadbackHandlesEmptyAndEnergyOnlyWorlds)
{
    using namespace AlienMetal;
    MetalPhysics physics(PhysicsSettings{});
    auto empty = physics.getSceneView();
    EXPECT_TRUE(empty.particles.empty());
    EXPECT_TRUE(empty.connections.empty());
    EXPECT_TRUE(empty.energies.empty());
    EXPECT_TRUE(empty.creatureStates.empty());
    EXPECT_TRUE(empty.genomeNodes.empty());
    upload(physics, ContentDesc().energies({EnergyDesc().id(1).pos({20, 20}).energy(10)}));
    physics.step();
    auto view = physics.getSceneView();
    EXPECT_TRUE(view.particles.empty());
    ASSERT_EQ(1, view.energies.size());
    EXPECT_EQ(0, std::memcmp(view.energies.data(), physics.getEnergyParticles().data(), view.energies.size_bytes()));
    upload(physics, scene());
    auto replaced = physics.getSceneView();
    EXPECT_EQ(4, replaced.particles.size());
    EXPECT_TRUE(replaced.energies.empty());
}

TEST(MetalSimulationWorkerTests, firstObservationUsesLiveCellStateAfterGenomeReplacement)
{
    using namespace AlienMetal;
    auto content = scene();
    auto creatureId = content._creatures.at(0)._id;
    std::vector<CellTypeDesc> types{
        SensorDesc().mode(DetectCreatureDesc().minNumCells(3).maxNumCells(30).restrictToColors(5)).minRange(2).maxRange(70),
        MuscleDesc().mode(ManualBendingDesc().maxAngleDeviation(12).forwardBackwardRatio(0.7f)),
        AttackerDesc().mode(AttackFreeCellDesc().restrictToColors(7)),
        InjectorDesc().geneIndex(3),
        ReconnectorDesc().mode(ReconnectCreatureDesc().minNumCells(2).maxNumCells(40).restrictToColors(9)),
        MemoryDesc().mode(SignalStorageDesc().readOnly(true)).signalEntries({SignalEntryDesc()}),
        GeneratorDesc().mode(SquareSignalDesc()),
        CommunicatorDesc().mode(SenderDesc().range(17).oneway(true)),
        DepotDesc().storageLimit(70).storedUsableEnergy(31)};
    for (std::size_t i = 0; i < types.size(); ++i)
    {
        content._objects.push_back(
            ObjectDesc().id(100 + i).pos({float(10 + i * 5), 100}).type(
                CellDesc().creatureId(creatureId).nodeIndex(80).geneIndex(9).cellType(types.at(i)).usableEnergy(25)
                    .constructor(ConstructorDesc().geneIndex(0).numBranches(7).numConcatenations(3).separation(true).constructionAngle(12))));
    }
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    auto expected = MetalSceneConverter::updateOwnedScene(content, physics.getSceneView(), physics.getEnergyIds(), true);
    content._objects.resize(4);
    auto actual = MetalSceneConverter::updateOwnedScene(std::move(content), physics.getSceneView(), physics.getEnergyIds(), true);
    EXPECT_EQ(expected, actual);
}

TEST(MetalSimulationWorkerTests, selectionEditsRespectClustersAndEnergyParticlesAfterGpuSteps)
{
    _SimulationFacadeImpl facade;
    auto config = parameters();
    config.maxBindingDistance.value = ColorVector<float>::uniform(100);
    facade.newSimulation(0, {128, 128}, config);
    auto input = scene();
    input._objects.at(2)._type = SolidDesc().energy(30);
    input.addConnection(1, 3);
    input._energies.push_back(EnergyDesc().id(50).pos({10.5f, 10.5f}).energy(5));
    facade.setSimulationData(input);
    facade.calcTimesteps(1);
    facade.setSelection({5, 5}, {25, 25});
    ASSERT_EQ(1, facade.getSelectionShallowData().numObjects);
    ASSERT_EQ(2, facade.getSelectionShallowData().numClusterCells);
    ASSERT_EQ(1, facade.getSelectionShallowData().numEnergyParticles);

    facade.colorSelectedObjects(6, false);
    auto result = facade.getSimulationData();
    EXPECT_EQ(6, result._objects.at(0)._color);
    EXPECT_EQ(0, result._objects.at(2)._color);
    EXPECT_EQ(6, result._energies.at(0)._color);
    facade.makeSticky(true);
    facade.setStatic(true, false);
    result = facade.getSimulationData();
    EXPECT_TRUE(result._objects.at(0)._sticky);
    EXPECT_TRUE(result._objects.at(2)._sticky);
    EXPECT_FALSE(result._objects.at(1)._sticky);
    EXPECT_TRUE(result._objects.at(0)._isStatic);
    EXPECT_FALSE(result._objects.at(2)._isStatic);

    auto selection = facade.getSelectionShallowData();
    facade.uniformVelocitiesForSelectedObjects(false);
    result = facade.getSimulationData();
    EXPECT_FLOAT_EQ(selection.centerVelX, result._objects.at(0)._vel.x);
    EXPECT_FLOAT_EQ(selection.centerVelY, result._energies.at(0)._vel.y);
    facade.colorSelectedObjects(8, true);
    facade.removeStickiness(true);
    facade.setStatic(false, true);
    result = facade.getSimulationData();
    EXPECT_EQ(8, result._objects.at(2)._color);
    EXPECT_FALSE(result._objects.at(0)._sticky);
    EXPECT_FALSE(result._objects.at(2)._sticky);
    EXPECT_FALSE(result._objects.at(0)._isStatic);
    EXPECT_THROW(facade.colorSelectedObjects(MAX_COLORS, true), std::invalid_argument);
    EXPECT_EQ(result, facade.getSimulationData());
    EXPECT_EQ(1, facade.getCurrentTimestep());
    EXPECT_NO_THROW(facade.calcTimesteps(1));
}

TEST(MetalSimulationWorkerTests, directGpuEditsPreserveFlagsAndRejectInvalidIndicesBeforeWriting)
{
    using namespace AlienMetal;
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, scene());
    std::array<UInt, 2> selected{0, 2};
    physics.editSelectedEntities(selected, {}, {.operation = SELECTION_EDIT_DETACHED, .value = 1});
    physics.editSelectedEntities(selected, {}, {.operation = SELECTION_EDIT_STATIC, .value = 1});
    auto particles = physics.getParticles();
    EXPECT_EQ(UInt(DETACHED_PARTICLE | STATIC_PARTICLE), particles.at(0).flags);
    EXPECT_EQ(0, particles.at(1).flags);
    physics.editSelectedEntities(selected, {}, {.operation = SELECTION_EDIT_STATIC, .value = 0});
    EXPECT_EQ(UInt(DETACHED_PARTICLE), physics.getParticles().at(0).flags);
    EXPECT_FLOAT_EQ(1, physics.getDensities().at(0));
    auto before = physics.getParticles();
    EXPECT_THROW(physics.editSelectedEntities(std::array<UInt, 2>{2, 0}, {}, {.operation = SELECTION_EDIT_STICKY, .value = 1}), std::invalid_argument);
    EXPECT_THROW(physics.editSelectedEntities(std::array<UInt, 1>{99}, {}, {.operation = SELECTION_EDIT_STICKY, .value = 1}), std::invalid_argument);
    EXPECT_THROW(physics.editSelectedEntities(selected, {}, {.operation = SELECTION_EDIT_VELOCITY,
        .velocity = {std::numeric_limits<float>::quiet_NaN(), 0}}), std::invalid_argument);
    particles = physics.getParticles();
    ASSERT_EQ(before.size(), particles.size());
    EXPECT_EQ(0, std::memcmp(before.data(), particles.data(), before.size() * sizeof(Particle)));
}

TEST(MetalSimulationWorkerTests, manualDeletionSupportsStaticObjectsAndClusterSelectionWithoutAdvancingTime)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    auto input = scene();
    for (std::size_t i = 0; i < 3; ++i)
    {
        input._objects.at(i)._type = SolidDesc().energy(20);
        input._objects.at(i)._pos = {10 + 2 * float(i), 12};
    }
    input._objects.at(1)._isStatic = true;
    input.addConnection(1, 2).addConnection(2, 3);
    input._energies.push_back(EnergyDesc().id(50).pos({12.05f, 12.05f}).energy(7));
    facade.setSimulationData(input);
    facade.switchSelection({12, 12}, 0.25f);
    ASSERT_EQ(1, facade.getSelectionShallowData().numObjects);
    ASSERT_EQ(3, facade.getSelectionShallowData().numClusterCells);
    facade.removeSelectedObjects(false);
    auto result = facade.getSimulationData();
    ASSERT_EQ(3, result._objects.size());
    EXPECT_EQ(1, result._objects.at(0)._id);
    EXPECT_EQ(3, result._objects.at(1)._id);
    EXPECT_EQ(4, result._objects.at(2)._id);
    EXPECT_TRUE(result._objects.at(0)._connections.empty());
    EXPECT_TRUE(result._objects.at(1)._connections.empty());
    EXPECT_TRUE(result._energies.empty());
    EXPECT_EQ(0, facade.getCurrentTimestep());
    EXPECT_EQ(0, facade.getSelectionShallowData().numObjects);
    EXPECT_NO_THROW(facade.calcTimesteps(1));

    facade.setSimulationData(input);
    facade.switchSelection({12, 12}, 0.25f);
    facade.removeSelectedObjects(true);
    result = facade.getSimulationData();
    ASSERT_EQ(1, result._objects.size());
    EXPECT_EQ(4, result._objects.at(0)._id);
    EXPECT_TRUE(result._energies.empty());
    EXPECT_NO_THROW(facade.calcTimesteps(1));
}

TEST(MetalSimulationWorkerTests, manualDeletionCanEmptyAndReloadTheWorld)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    auto input = scene();
    input._energies.push_back(EnergyDesc().id(50).pos({90, 90}).energy(7));
    facade.setSimulationData(input);
    facade.calcTimesteps(1);
    facade.setSelection({0, 0}, {128, 128});
    facade.removeSelectedObjects(false);
    auto result = facade.getSimulationData();
    EXPECT_TRUE(result._objects.empty());
    EXPECT_TRUE(result._energies.empty());
    EXPECT_TRUE(result._creatures.empty());
    EXPECT_TRUE(result._genomes.empty());
    EXPECT_EQ(1, facade.getCurrentTimestep());
    facade.calcTimesteps(2);
    facade.removeSelectedObjects(true);
    EXPECT_EQ(3, facade.getCurrentTimestep());
    facade.setSimulationData(input);
    facade.calcTimesteps(1);
    EXPECT_EQ(4, facade.getSimulationData()._objects.size());
}

TEST(MetalSimulationWorkerTests, manualDeletionValidatesBothPlanesBeforeChangingGpuState)
{
    using namespace AlienMetal;
    MetalPhysics physics(PhysicsSettings{});
    auto input = scene();
    for (int i = 0; i < 3; ++i)
    {
        input._energies.push_back(EnergyDesc().pos({float(90 + i), 90}).energy(float(10 + i)));
    }
    upload(physics, input);
    auto before = physics.getParticles();
    auto ids = physics.getEnergyIds();
    EXPECT_THROW(physics.removeEntities(std::array<UInt, 2>{0, 0}, {}), std::invalid_argument);
    EXPECT_THROW(physics.removeEntities(std::array<UInt, 1>{0}, std::array<UInt, 1>{3}), std::invalid_argument);
    auto unchanged = physics.getParticles();
    EXPECT_EQ(0, std::memcmp(before.data(), unchanged.data(), before.size() * sizeof(Particle)));
    EXPECT_EQ(ids, physics.getEnergyIds());
    physics.removeEntities(std::array<UInt, 1>{1}, std::array<UInt, 1>{1});
    auto survivingIds = physics.getObjectIds();
    EXPECT_EQ((std::vector<uint64_t>{1, 3, 4}), survivingIds);
    EXPECT_EQ((std::vector<uint64_t>{ids.at(0), ids.at(2)}), physics.getEnergyIds());
    auto energies = physics.getEnergyParticles();
    ASSERT_EQ(2, energies.size());
    EXPECT_FLOAT_EQ(10, energies.at(0).energy);
    EXPECT_FLOAT_EQ(12, energies.at(1).energy);
    EXPECT_NO_THROW(physics.step());
}

TEST(MetalSimulationWorkerTests, manualDeletionPreservesReceiverIdentityAcrossObjectCompaction)
{
    using namespace AlienMetal;
    for (bool receiverFirst : {false, true})
    {
        PhysicsSettings config;
        config.timestepSize = 1;
        config.enableAngularForces = false;
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0.25f);
        config.maxVelocity = 100;
        MetalPhysics physics(config);
        auto first = receiverFirst ? 10.4f : 20.4f;
        auto second = receiverFirst ? 20.4f : 10.4f;
        physics.setParticles(std::array{Particle{{first, 10.4f}, {0, 0}, 0, 0, 0, 0}, Particle{{second, 10.4f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}},
            std::array{ObjectEnergy{100, 0}, ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{10.4f, 10.4f}, {0, 0}, 8, 0}}, std::array<uint64_t, 1>{77});
        physics.step();
        ASSERT_EQ(1, physics.getEnergyParticles().size());
        EXPECT_FLOAT_EQ(6, physics.getEnergyParticles().at(0).energy);
        physics.removeEntities(std::array<UInt, 1>{0}, {});
        if (receiverFirst)
        {
            physics.editSelectedEntities(std::array<UInt, 1>{0}, {}, {.operation = SELECTION_EDIT_VELOCITY, .velocity = {-10, 0}});
            physics.step();
            physics.editSelectedEntities(std::array<UInt, 1>{0}, {}, {.operation = SELECTION_EDIT_VELOCITY});
        }
        physics.step();
        auto body = physics.getParticles().at(0);
        auto beam = physics.getEnergyParticles().at(0);
        SCOPED_TRACE(::testing::Message() << "receiverFirst=" << receiverFirst << " object=" << body.position.x << "," << body.position.y
            << " energy=" << beam.position.x << "," << beam.position.y);
        EXPECT_FLOAT_EQ(receiverFirst ? 4.5f : 6.0f, physics.getEnergyParticles().at(0).energy);
    }
}

TEST(MetalSimulationWorkerTests, normalDeletionPreservesReceiverIdentityAcrossObjectCompaction)
{
    using namespace AlienMetal;
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableEnergyAbsorption = true;
    config.radiationAbsorption.fill(0.25f);
    config.enableCellDecay = true;
    config.enableInstantCellRemoval = true;
    config.cellDeathProbability.at(0) = 1;
    MetalPhysics physics(config);
    physics.setParticles(std::array{Particle{{20.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}, Particle{{10.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}}, {},
        std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0, 1}},
        std::array{ObjectEnergy{1, 0}, ObjectEnergy{100, 0}});
    physics.setEnergyParticles(std::array{EnergyParticle{{10.4f, 10.4f}, {0, 0}, 8, 0}}, std::array<uint64_t, 1>{77});
    physics.step();
    ASSERT_EQ(1, physics.getParticles().size());
    auto ids = physics.getEnergyIds();
    auto found = std::find(ids.begin(), ids.end(), 77);
    ASSERT_NE(ids.end(), found);
    EXPECT_FLOAT_EQ(6, physics.getEnergyParticles().at(found - ids.begin()).energy);
    physics.step();
    ids = physics.getEnergyIds();
    found = std::find(ids.begin(), ids.end(), 77);
    ASSERT_NE(ids.end(), found);
    EXPECT_FLOAT_EQ(6, physics.getEnergyParticles().at(found - ids.begin()).energy);
}

TEST(MetalSimulationWorkerTests, synchronousReadersPreserveTheSceneAndReleaseTheLockAfterExceptions)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(100, {128, 128}, parameters());
    auto input = scene();
    input._creatures.insert(input._creatures.begin(), CreatureDesc().id(10000).genomeId(10001));
    input._genomes.insert(input._genomes.begin(), GenomeDesc().id(10001).genes({GeneDesc().nodes({NodeDesc().color(6)})}));
    input._energies.push_back(EnergyDesc().id(10002).pos({100, 100}).energy(3));
    facade.setSimulationData(input);
    facade.calcTimesteps(2);
    auto expected = facade.getSimulationData();
    ASSERT_EQ(1, expected._creatures.size());
    ASSERT_EQ(1, expected._genomes.size());
    int calls = 0;
    facade.readSimulationData(
        [&](ContentDesc const& content)
        {
            ++calls;
            EXPECT_EQ(expected, content);
        });
    EXPECT_EQ(1, calls);
    EXPECT_EQ(102, facade.getCurrentTimestep());
    EXPECT_THROW(facade.readSimulationData([](ContentDesc const&) { throw std::runtime_error("reader failure"); }), std::runtime_error);
    EXPECT_EQ(expected, facade.getSimulationData());
    facade.calcTimesteps(1);
    EXPECT_EQ(103, facade.getCurrentTimestep());
    facade.readSimulationData([](ContentDesc const& content) { EXPECT_EQ(4, content._objects.size()); });
}

TEST(MetalSimulationWorkerTests, loadsStepsAndExportsThroughProductionFacade)
{
    _SimulationFacadeImpl facade;
    EXPECT_FALSE(facade.getGpuName().empty());
    auto config = parameters();
    config.numLayers = 1;
    config.layerPosition.layerValues[0] = {20, 20};
    config.layerVelocity.layerValues[0] = {0.5f, 0.25f};
    config.numSources = 1;
    config.sourcePosition.sourceValues[0] = {40, 40};
    config.sourceVelocity.sourceValues[0] = {0.25f, 0.5f};
    facade.newSimulation(100, {128, 128}, config);
    auto input = scene();
    facade.setSimulationData(input);
    facade.calcTimesteps(12);
    EXPECT_EQ(112, facade.getCurrentTimestep());
    auto actual = facade.getSimulationData();
    ASSERT_EQ(4, actual._objects.size());
    EXPECT_NEAR(10 + 12 * config.timestepSize.value * 0.5f, actual._objects.at(0)._pos.x, 1e-4);
    EXPECT_NEAR(10 + 12 * config.timestepSize.value * 0.25f, actual._objects.at(0)._pos.y, 1e-4);
    EXPECT_EQ(input._genomes, actual._genomes);
    auto statistics = facade.getStatisticsEntry();
    EXPECT_EQ(1, statistics.objectStatistics.numSolidObjects);
    EXPECT_EQ(1, statistics.objectStatistics.numFluidObjects);
    EXPECT_EQ(1, statistics.objectStatistics.numFreeCellObjects);
    EXPECT_EQ(1, statistics.objectStatistics.numCellObjects);
    EXPECT_NEAR(160, statistics.objectStatistics.totalInternalEnergy, 1e-4);
    ASSERT_EQ(1, statistics.lineageEntries.size());
    EXPECT_EQ(7, statistics.lineageEntries.at(0).lineageId);
    EXPECT_EQ(8, statistics.lineageEntries.at(0).colorBitset);
    EXPECT_EQ(1, statistics.lineageEntries.at(0).numCreatures);
    EXPECT_EQ(5, statistics.lineageEntries.at(0).sumCreatureGenerations);
    auto updated = facade.getSimulationParameters();
    EXPECT_NEAR(20 + 12 * config.timestepSize.value * 0.5f, updated.layerPosition.layerValues[0].x, 1e-4);
    EXPECT_NEAR(40 + 12 * config.timestepSize.value * 0.5f, updated.sourcePosition.sourceValues[0].y, 1e-4);
    EXPECT_FALSE(facade.getStatisticsHistory().getCopiedData().colors.empty());
    facade.closeSimulation();
    facade.newSimulation(0, {128, 128}, parameters());
    EXPECT_EQ(0, facade.getCurrentTimestep());
    EXPECT_TRUE(facade.getSimulationData().isEmpty());
}

TEST(MetalSimulationWorkerTests, batchedRefreshPreservesBirthsDeathsAndHistoryBoundaries)
{
    using namespace AlienMetal;
    auto config = parameters();
    config.freeCellMaxAge.value = ColorVector<int>::uniform(3);
    auto input = scene();
    auto& constructor = input._objects.at(3).getCellRef();
    constructor._usableEnergy = 1000;
    constructor._constructor = ConstructorDesc().geneIndex(0).autoTriggerInterval(6);
    input._objects.push_back(ObjectDesc().id(20).pos({69, 70}).type(CellDesc().creatureId(input._creatures.at(0)._id)));
    input._creatures.at(0)._numCells = 2;
    input.addConnection(4, 20);
    auto settings = MetalPhysicsSettingsConverter::convert({128, 128}, config, 7);
    settings.enableGenomeMutation = true;
    settings.collectStatistics = true;
    MetalPhysics physics(settings);
    upload(physics, input);
    auto expected = MetalSceneConverter::updateOwnedScene(input, physics.getSceneView(), physics.getEnergyIds(), true);
    StatisticsHistory history;
    StatisticsHistoryService historyService;
    historyService.setStatisticsHistory(history, {}, 7);
    for (int i = 0; i < 35; ++i)
    {
        physics.step();
        expected = MetalSceneConverter::updateOwnedScene(std::move(expected), physics.getSceneView(), physics.getEnergyIds(), true);
        expectStatisticsEqual(
            MetalStatisticsCollector::collect(expected, physics.getLineageEventTotals()),
            MetalStatisticsCollector::collect(physics.getSceneView(), physics.getLineageEventTotals()));
        if (physics.getTimestep() % 10 == 0)
        {
            historyService.addDataPoint(history, MetalStatisticsCollector::collect(expected, physics.getLineageEventTotals()), physics.getTimestep());
        }
    }
    historyService.addDataPoint(history, MetalStatisticsCollector::collect(expected, physics.getLineageEventTotals()), physics.getTimestep());
    ASSERT_EQ(0, std::ranges::count(expected._objects, uint64_t(3), &ObjectDesc::_id));
    ASSERT_GT(expected._creatures.size(), input._creatures.size());
    _SimulationFacadeImpl facade;
    facade.newSimulation(7, {128, 128}, config);
    facade.setSimulationData(input);
    facade.setSelection({0, 0}, {128, 128});
    SimulationSelection selection;
    selection.setSelection(input, {128, 128}, {0, 0}, {128, 128});
    facade.calcTimesteps(35);
    selection.retainLiveEntities(expected);
    EXPECT_EQ(selection.getShallowData(expected, {128, 128}, false), facade.getSelectionShallowData());
    selection.update(expected);
    auto expectedSelected = selection.getSelectedData(expected, true);
    auto actualSelected = facade.getSelectedSimulationData(true);
    std::vector<uint64_t> expectedIds;
    std::vector<uint64_t> actualIds;
    for (auto const& object : expectedSelected._objects)
    {
        expectedIds.push_back(object._id);
    }
    for (auto const& object : actualSelected._objects)
    {
        actualIds.push_back(object._id);
    }
    EXPECT_EQ(expectedIds, actualIds);
    EXPECT_EQ(expectedSelected, actualSelected);
    EXPECT_EQ(42, facade.getCurrentTimestep());
    EXPECT_EQ(expected, facade.getSimulationData());
    auto expectedHistory = history.getCopiedData();
    auto actualHistory = facade.getStatisticsHistory().getCopiedData();
    auto values = [](auto const& data)
    {
        return std::array<double, 11>{
            data.numCreatures,
            data.numGenomes,
            data.sumCreatureCells,
            data.sumCreatureGenerations,
            data.sumGenomeNodes,
            data.sumMutationRates,
            data.sumCreatureEnergy,
            data.numCreatedCreatures,
            data.totalMutations,
            data.totalAttackedEnergy,
            data.totalMuscleActivity};
    };
    auto compareSamples = [&](auto const& expectedSamples, auto const& actualSamples)
    {
        ASSERT_EQ(expectedSamples.size(), actualSamples.size());
        for (size_t i = 0; i < expectedSamples.size(); ++i)
        {
            auto const& expectedSample = expectedSamples.at(i);
            auto const& actualSample = actualSamples.at(i);
            EXPECT_DOUBLE_EQ(expectedSample.timestep, actualSample.timestep);
            if constexpr (requires { expectedSample.data.numCreatures; })
            {
                EXPECT_EQ(values(expectedSample.data), values(actualSample.data));
                EXPECT_EQ(expectedSample.data.colorBitset, actualSample.data.colorBitset);
                EXPECT_EQ(expectedSample.data.representativeCellId, actualSample.data.representativeCellId);
            }
            else
            {
                ASSERT_EQ(expectedSample.data.size(), actualSample.data.size());
                for (auto const& [color, data] : expectedSample.data)
                {
                    ASSERT_TRUE(actualSample.data.contains(color));
                    EXPECT_EQ(values(data), values(actualSample.data.at(color)));
                }
            }
        }
    };
    compareSamples(expectedHistory.colors, actualHistory.colors);
    ASSERT_EQ(expectedHistory.lineages.size(), actualHistory.lineages.size());
    for (auto const& [lineage, samples] : expectedHistory.lineages)
    {
        ASSERT_TRUE(actualHistory.lineages.contains(lineage));
        compareSamples(samples, actualHistory.lineages.at(lineage));
    }
}

TEST(MetalSimulationWorkerTests, batchedRefreshStopsAtTheTimestepLimit)
{
    _SimulationFacadeImpl facade;
    auto last = std::numeric_limits<uint64_t>::max();
    facade.newSimulation(last - 2, {64, 64}, parameters());
    facade.calcTimesteps(2);
    EXPECT_EQ(last, facade.getCurrentTimestep());
    EXPECT_THROW(facade.calcTimesteps(1), std::overflow_error);
    EXPECT_EQ(last, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, synchronizedBatchesRespectTheRequestedFrameRatio)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(7, {64, 64}, parameters());
    facade.setSimulationData(scene());
    facade.setSyncSimulationWithRendering(true);
    facade.setSyncSimulationWithRenderingRatio(13);
    facade.runSimulation();
    facade.tryCopyBuffersFromCudaToRenderer(_HostGeometryBuffers::create(), GeometryRequest{.visibleWorldRect = {{0, 0}, {64, 64}}});
    facade.pauseSimulation();
    EXPECT_EQ(20, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, repeatedPausesReleaseTheWorkerAndAllowExactManualStepsAndRestart)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    facade.setSimulationData(scene());
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        facade.setTpsRestriction(attempt % 2 == 0 ? 0 : 5);
        auto before = facade.getCurrentTimestep();
        facade.runSimulation();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (facade.getCurrentTimestep() == before && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_GT(facade.getCurrentTimestep(), before);
        auto pause = std::async(std::launch::async, [&] { facade.pauseSimulation(); });
        EXPECT_EQ(std::future_status::ready, pause.wait_for(std::chrono::seconds(2)));
        pause.get();
        EXPECT_FALSE(facade.isSimulationRunning());
        auto stoppedAt = facade.getCurrentTimestep();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        EXPECT_EQ(stoppedAt, facade.getCurrentTimestep());
        facade.calcTimesteps(17);
        EXPECT_EQ(stoppedAt + 17, facade.getCurrentTimestep());
        EXPECT_FALSE(facade.isSimulationRunning());
    }
    facade.closeSimulation();
    facade.newSimulation(0, {128, 128}, parameters());
    facade.setSimulationData(scene());
    facade.setTpsRestriction(0);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade.getCurrentTimestep() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    facade.pauseSimulation();
    EXPECT_GT(facade.getCurrentTimestep(), 0);
    EXPECT_FALSE(facade.isSimulationRunning());
}

TEST(MetalSimulationWorkerTests, pauseInterruptsASynchronizedFrameBeforeItsRequestedRatioCompletes)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    facade.setSimulationData(scene());
    facade.setSyncSimulationWithRendering(true);
    facade.setSyncSimulationWithRenderingRatio(10000);
    facade.runSimulation();
    auto frame = std::async(
        std::launch::async,
        [&] { facade.tryCopyBuffersFromCudaToRenderer(_HostGeometryBuffers::create(), GeometryRequest{.visibleWorldRect = {{0, 0}, {128, 128}}}); });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade.getCurrentTimestep() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_GT(facade.getCurrentTimestep(), 0);
    auto pause = std::async(std::launch::async, [&] { facade.pauseSimulation(); });
    EXPECT_EQ(std::future_status::ready, pause.wait_for(std::chrono::seconds(2)));
    pause.get();
    EXPECT_EQ(std::future_status::ready, frame.wait_for(std::chrono::seconds(2)));
    frame.get();
    EXPECT_LT(facade.getCurrentTimestep(), 10000);
    EXPECT_FALSE(facade.isSimulationRunning());
    auto stoppedAt = facade.getCurrentTimestep();
    facade.calcTimesteps(13);
    EXPECT_EQ(stoppedAt + 13, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, invalidReplacementPreservesCurrentSimulation)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(10, {128, 128}, parameters());
    auto input = scene();
    facade.setSimulationData(input);
    auto before = facade.getSimulationData();
    auto invalid = input;
    invalid._objects.at(1)._id = invalid._objects.at(0)._id;
    EXPECT_THROW(facade.setSimulationData(invalid), std::invalid_argument);
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_THROW(facade.setSimulationDataOwned(std::move(invalid)), std::invalid_argument);
    EXPECT_EQ(before, facade.getSimulationData());
    facade.calcTimesteps(1);
    EXPECT_EQ(11, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, ownedInputRetainsNeuralStorageAndMatchesCopiedInputAfterGpuSteps)
{
    auto input = scene();
    input._objects.back().getCellRef()._neuralNetwork._biases.at(1) = 0.25f;
    input._objects.back().getCellRef()._neuralNetwork._weights.at(9) = NeuralNetWeight::fromRawValue(-23);
    auto weights = input._objects.back().getCellRef()._neuralNetwork._weights.data();
    _SimulationFacadeImpl copied;
    copied.newSimulation(10, {128, 128}, parameters());
    copied.setSimulationData(input);
    _SimulationFacadeImpl owned;
    owned.newSimulation(10, {128, 128}, parameters());
    owned.setSimulationDataOwned(std::move(input));
    owned.readSimulationData([&](ContentDesc const& content)
    {
        EXPECT_EQ(weights, content._objects.back().getCellRef()._neuralNetwork._weights.data());
    });
    EXPECT_EQ(copied.getSimulationData(), owned.getSimulationData());
    copied.calcTimesteps(3);
    owned.calcTimesteps(3);
    EXPECT_EQ(copied.getSimulationData(), owned.getSimulationData());
    EXPECT_EQ(copied.getCurrentTimestep(), owned.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, startsPausesAndJoinsBackgroundWorker)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    facade.setSimulationData(scene());
    facade.setTpsRestriction(30);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (facade.getCurrentTimestep() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    facade.pauseSimulation();
    auto stoppedAt = facade.getCurrentTimestep();
    EXPECT_GT(stoppedAt, 0);
    EXPECT_FALSE(facade.isSimulationRunning());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(stoppedAt, facade.getCurrentTimestep());
    facade.closeSimulation();
}

TEST(MetalSimulationWorkerTests, rejectsUnsupportedOperationsAndTimestepOverflow)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, parameters());
    auto changed = facade.getSimulationParameters();
    changed.friction.baseValue = 0.1f;
    EXPECT_NO_THROW(facade.setSimulationParameters(changed));
    EXPECT_FLOAT_EQ(0.1f, facade.getSimulationParameters().friction.baseValue);
    EXPECT_TRUE(facade.getPreviewData().isEmpty());
    EXPECT_THROW(facade.setDebugMode(true), std::runtime_error);
    EXPECT_THROW(facade.setTpsRestriction(-1), std::invalid_argument);
    facade.setCurrentTimestep(std::numeric_limits<uint64_t>::max());
    EXPECT_THROW(facade.calcTimesteps(1), std::overflow_error);
    EXPECT_EQ(std::numeric_limits<uint64_t>::max(), facade.getCurrentTimestep());
    facade.setCurrentTimestep(7);
    facade.calcTimesteps(2);
    EXPECT_EQ(9, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, countsStoredAndReservedEnergyAndSharedGenomesOnce)
{
    auto content = scene();
    auto& cell = content._objects.at(3).getCellRef();
    cell._rawEnergy = 11;
    cell._constructor = ConstructorDesc().reservedEnergy(13);
    cell._cellType = DepotDesc().storedUsableEnergy(17);
    auto creature = content._creatures.at(0);
    creature._id += 1000;
    creature._generation = 9;
    content._creatures.push_back(creature);
    content._objects.push_back(ObjectDesc().id(5).type(CellDesc().creatureId(creature._id).usableEnergy(19)));
    content._genomes.at(0)._mutationRates._neuronMutations.at(0)._nodeProbability = 0.26f;
    AlienMetal::LineageEventTotals events{7, 2, 3.5, 4.5, 5.5};
    auto statistics = AlienMetal::MetalStatisticsCollector::collect(content, std::span(&events, 1));
    auto buffers = AlienMetal::MetalSceneConverter::toBuffers(content);
    AlienMetal::MetalPhysics physics(AlienMetal::PhysicsSettings{});
    physics.setScene(std::move(buffers));
    expectStatisticsEqual(statistics, AlienMetal::MetalStatisticsCollector::collect(physics.getSceneView(), std::span(&events, 1)));
    EXPECT_DOUBLE_EQ(220, statistics.objectStatistics.totalInternalEnergy);
    ASSERT_EQ(1, statistics.lineageEntries.size());
    auto const& lineage = statistics.lineageEntries.at(0);
    EXPECT_EQ(2, lineage.numCreatures);
    EXPECT_EQ(1, lineage.numGenomes);
    EXPECT_EQ(14, lineage.sumCreatureGenerations);
    EXPECT_EQ(5, lineage.representativeCellId);
    EXPECT_NEAR(0.01, lineage.sumMutationRates, 1e-8);
    EXPECT_EQ(2, lineage.numCreatedCreatures);
    EXPECT_DOUBLE_EQ(3.5, lineage.totalMutations);
    EXPECT_DOUBLE_EQ(4.5, lineage.totalAttackedEnergy);
    EXPECT_DOUBLE_EQ(5.5, lineage.totalMuscleActivity);
}

TEST(MetalSimulationWorkerTests, sharedStatisticsPreserveSignedCreatureMetadata)
{
    using namespace AlienMetal;
    auto content = scene();
    content._creatures.at(0)._generation = -1;
    content._creatures.at(0)._numCells = -1;
    auto creature = content._creatures.at(0);
    creature._id += 1000;
    creature._generation = 0;
    creature._numCells = 1;
    content._creatures.push_back(creature);
    content._objects.push_back(ObjectDesc().id(5).type(CellDesc().creatureId(creature._id).usableEnergy(19)));
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(physics.getSceneView(), {}));
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(physics, {}));
}

TEST(MetalSimulationWorkerTests, cachedStatisticsPreserveRepeatedCreaturesSharedGenomesAndZeroIds)
{
    using namespace AlienMetal;
    auto content = scene();
    content._objects.resize(3);
    auto original = content._creatures.at(0);
    content._creatures.clear();
    for (int creatureIndex = 0; creatureIndex < 3; ++creatureIndex)
    {
        auto creature = original;
        creature._id += 1000 * creatureIndex;
        creature._numCells = 3;
        creature._lineageId = creatureIndex == 1 ? 9 : 7;
        creature._generation = creatureIndex == 0 ? -1 : 8;
        content._creatures.push_back(creature);
        for (int cellIndex = 0; cellIndex < 3; ++cellIndex)
        {
            auto index = creatureIndex * 3 + cellIndex;
            content._objects.push_back(ObjectDesc().id(100 + index).pos({float(10 + index * 5), 80})
                .type(CellDesc().creatureId(creature._id).usableEnergy(10 + index).cellType(DepotDesc().storedUsableEnergy(3))));
        }
    }
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    auto view = physics.getSceneView();
    auto energies = physics.getObjectEnergies();
    energies.at(3).id = 0;
    content._objects.at(3)._id = 0;
    view.objectEnergies = energies;
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(view, {}));
}

TEST(MetalSimulationWorkerTests, countsMutationsForTheNewLineageAndOnlyConstructorBirths)
{
    using namespace AlienMetal;
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({40, 40}).stiffness(0).type(CellDesc()
                                                                .usableEnergy(1000)
                                                                .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt))
                                                                .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})),
         ObjectDesc().id(2).pos({39, 40}).stiffness(0).type(CellDesc())},
        CreatureDesc().mutationState(MutationState_NotMutated).lineageId(11).accumulatedMutations(3),
        GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc()}).stiffness(0.25f).connectionDistance(0.8f)}));
    content.addConnection(1, 2);
    for (auto& rate : content._genomes.at(0)._mutationRates._neuronMutations)
    {
        rate.nodeProbability(1).weightChangeSigma(0).biasChangeSigma(0).actfnChangeProbability(1);
    }
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableGenomeMutation = true;
    config.collectStatistics = true;
    MetalPhysics physics(config);
    upload(physics, content);
    physics.step();
    auto totals = physics.getLineageEventTotals();
    ASSERT_EQ(1, totals.size());
    EXPECT_EQ(12, totals.at(0).lineageId);
    EXPECT_EQ(1, totals.at(0).numCreatedCreatures);
    EXPECT_NEAR(2, totals.at(0).totalMutations, 1e-5);
    physics.updateSettings(config);
    EXPECT_EQ(1, physics.getTimestep());
    physics.step();
    totals = physics.getLineageEventTotals();
    EXPECT_EQ(1, totals.at(0).numCreatedCreatures);
    EXPECT_NEAR(2, totals.at(0).totalMutations, 1e-5);
    auto objectMetadata = MetalSceneConverter::captureObjectMetadata(content);
    auto metadata = content;
    metadata._objects.clear();
    auto view = physics.getSceneView();
    auto ids = physics.getEnergyIds();
    auto complete = MetalSceneConverter::updateOwnedScene(content, view, ids, true);
    auto canonical = [](ContentDesc result)
    {
        std::ranges::sort(result._creatures, {}, &CreatureDesc::_id);
        std::ranges::sort(result._genomes, {}, &GenomeDesc::_id);
        return result;
    };
    for (auto const& object : complete._objects)
    {
        std::vector<uint64_t> requested{object._id};
        auto inspected = MetalSceneConverter::getInspectedScene(metadata, objectMetadata, view, ids, requested);
        EXPECT_EQ(canonical(SimulationSelection::getInspectedData(complete, requested)), canonical(inspected));
    }
}

TEST(MetalSimulationWorkerTests, retainsAttackEventsAfterTheAttackerDiesAndIsCompacted)
{
    using namespace AlienMetal;
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 20}).type(
            CellDesc().usableEnergy(100).cellType(AttackerDesc().mode(AttackFreeCellDesc())).neuralActivity({1, 0, 0, 0, 0, 0, 0, 0}))},
        CreatureDesc().lineageId(7),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
    content._objects.push_back(ObjectDesc().id(2).pos({21, 20}).type(FreeCellDesc().energy(100)));
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableAttackers = true;
    config.enableSensors = true;
    config.enableCellDecay = true;
    config.enableCellAging = true;
    config.enableInstantCellRemoval = true;
    config.forceCellFunctionExecution = true;
    config.collectStatistics = true;
    config.maxCellAge.fill(2);
    config.cellDeathProbability.fill(1);
    MetalPhysics physics(config);
    upload(physics, content);
    physics.step();
    auto totals = physics.getLineageEventTotals();
    ASSERT_EQ(1, totals.size());
    EXPECT_EQ(7, totals.at(0).lineageId);
    EXPECT_GT(totals.at(0).totalAttackedEnergy, 0);
    auto ids = physics.getObjectIds();
    for (int i = 0; i < 4 && std::find(ids.begin(), ids.end(), 1) != ids.end(); ++i)
    {
        physics.step();
        ids = physics.getObjectIds();
    }
    EXPECT_EQ(ids.end(), std::find(ids.begin(), ids.end(), 1));
    auto energy = physics.getLineageEventTotals().at(0).totalAttackedEnergy;
    physics.step();
    EXPECT_DOUBLE_EQ(energy, physics.getLineageEventTotals().at(0).totalAttackedEnergy);
}

TEST(MetalSimulationWorkerTests, rectangularExportPreservesConnectionAnglesAndUsesPeriodicPositions)
{
    auto worker = createSimulationWorker();
    SettingsForSimulation config{};
    config.worldSizeX = 128;
    config.worldSizeY = 128;
    config.simulationParameters = parameters();
    worker->newSimulation(0, config);
    ContentDesc content;
    content._objects = {
        ObjectDesc().id(1).pos({20, 20}).type(SolidDesc()),
        ObjectDesc().id(2).pos({21, 20}).type(SolidDesc()),
        ObjectDesc().id(3).pos({20, 24}).type(SolidDesc()),
        ObjectDesc().id(4).pos({19, 20}).type(SolidDesc()),
        ObjectDesc().id(5).pos({158, 10}).type(SolidDesc())};
    content._objects.at(0)._connections = {
        ConnectionDesc().objectId(2).distance(1).angleFromPrevious(90),
        ConnectionDesc().objectId(3).distance(4).angleFromPrevious(120),
        ConnectionDesc().objectId(4).distance(1).angleFromPrevious(150)};
    for (size_t i = 1; i < 4; ++i)
    {
        content._objects.at(i)._connections = {ConnectionDesc().objectId(1).distance(i == 2 ? 4 : 1).angleFromPrevious(360)};
    }
    worker->setSimulationData(content);
    auto before = worker->getSimulationData({-10, -10}, {138, 138});
    auto region = worker->getSimulationData({18, 18}, {22, 22});
    ASSERT_EQ(3, region._objects.size());
    auto const& connections = region._objects.at(0)._connections;
    ASSERT_EQ(2, connections.size());
    EXPECT_EQ(2, connections.at(0)._objectId);
    EXPECT_FLOAT_EQ(90, connections.at(0)._angleFromPrevious);
    EXPECT_EQ(4, connections.at(1)._objectId);
    EXPECT_FLOAT_EQ(270, connections.at(1)._angleFromPrevious);
    auto wrapped = worker->getSimulationData({29, 9}, {31, 11});
    ASSERT_EQ(1, wrapped._objects.size());
    EXPECT_EQ(5, wrapped._objects.at(0)._id);
    auto complete = worker->getSimulationData({-10, -10}, {138, 138});
    EXPECT_EQ(before, complete);
}

TEST(MetalSimulationWorkerTests, accumulatesMuscleActivityAcrossFramesAndRetainsItAfterDeath)
{
    using namespace AlienMetal;
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({20, 20}).type(
            CellDesc().usableEnergy(100).frontAngle(0).cellType(MuscleDesc().mode(DirectMovementDesc())).neuralActivity({0.5f, 0, 0, 0, 0, 0, 0, 0}))},
        CreatureDesc().lineageId(7),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableMuscles = true;
    config.enableCellAging = true;
    config.enableCellDecay = true;
    config.maxCellAge.fill(2);
    config.cellDeathProbability.fill(1);
    config.forceCellFunctionExecution = true;
    config.collectStatistics = true;
    MetalPhysics physics(config);
    upload(physics, content);
    physics.step(2);
    auto totals = physics.getLineageEventTotals();
    ASSERT_EQ(1, totals.size());
    EXPECT_EQ(7, totals.at(0).lineageId);
    EXPECT_NEAR(0.0006, totals.at(0).totalMuscleActivity, 1e-9);
    ASSERT_EQ(1, physics.getParticles().size());
    EXPECT_NEAR(-0.0006, physics.getParticles().at(0).velocity.y, 1e-9);
    physics.step(2);
    EXPECT_TRUE(physics.getParticles().empty());
    EXPECT_NEAR(0.0012, physics.getLineageEventTotals().at(0).totalMuscleActivity, 1e-9);
    physics.step();
    EXPECT_NEAR(0.0012, physics.getLineageEventTotals().at(0).totalMuscleActivity, 1e-9);
}

TEST(MetalSimulationWorkerTests, updatesParametersWithoutReplacingSceneOrLosingMovingSourcePositions)
{
    auto config = parameters();
    config.numSources = 2;
    config.sourcePosition.sourceValues[0] = {30, 40};
    config.sourcePosition.sourceValues[1] = {50, 60};
    config.sourceVelocity.sourceValues[0] = {0.5f, 0};
    config.sourceVelocity.sourceValues[1] = {0, 0.5f};
    _SimulationFacadeImpl facade;
    facade.newSimulation(100, {128, 128}, config);
    facade.setSimulationData(scene());
    facade.calcTimesteps(3);
    auto before = facade.getSimulationData();
    auto current = facade.getSimulationParameters();
    auto changed = current;
    changed.timestepSize.value = 0.2f;
    changed.friction.baseValue = 0.25f;
    changed.externalEnergy.value = 100;
    changed.sourcePosition.sourceValues[0] = {80, 90};
    changed.sourcePosition.sourceValues[1] = {90, 80};
    facade.setSimulationParameters(changed, SimulationParametersUpdateConfig::AllExceptChangingPositions);
    auto actual = facade.getSimulationParameters();
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_EQ(103, facade.getCurrentTimestep());
    EXPECT_FLOAT_EQ(current.sourcePosition.sourceValues[0].x, actual.sourcePosition.sourceValues[0].x);
    EXPECT_FLOAT_EQ(90, actual.sourcePosition.sourceValues[0].y);
    EXPECT_FLOAT_EQ(90, actual.sourcePosition.sourceValues[1].x);
    EXPECT_FLOAT_EQ(current.sourcePosition.sourceValues[1].y, actual.sourcePosition.sourceValues[1].y);
    EXPECT_FLOAT_EQ(100, actual.externalEnergy.value);
    facade.calcTimesteps(1);
    auto after = facade.getSimulationData();
    EXPECT_EQ(104, facade.getCurrentTimestep());
    EXPECT_NEAR(before._objects.at(0)._pos.x + 0.1f, after._objects.at(0)._pos.x, 1e-5);
    EXPECT_NEAR(0.375f, after._objects.at(0)._vel.x, 1e-5);
    EXPECT_EQ(before._genomes, after._genomes);
    auto parametersBeforeFailure = facade.getSimulationParameters();
    changed = parametersBeforeFailure;
    changed.friction.baseValue = 1.1f;
    EXPECT_THROW(facade.setSimulationParameters(changed), std::invalid_argument);
    EXPECT_EQ(parametersBeforeFailure, facade.getSimulationParameters());
    EXPECT_EQ(after, facade.getSimulationData());
    changed = parametersBeforeFailure;
    changed.numSources = 3;
    changed.sourcePosition.sourceValues[2] = {100, 100};
    changed.sourceVelocity.sourceValues[2] = {0.5f, 0.5f};
    changed.sourcePosition.sourceValues[0] = {80, 80};
    facade.setSimulationParameters(changed, SimulationParametersUpdateConfig::All);
    EXPECT_EQ(3, facade.getSimulationParameters().numSources);
    EXPECT_EQ(RealVector2D(80, 80), facade.getSimulationParameters().sourcePosition.sourceValues[0]);
    facade.calcTimesteps(1);
    EXPECT_NEAR(100.1f, facade.getSimulationParameters().sourcePosition.sourceValues[2].x, 1e-5);
}

TEST(MetalSimulationWorkerTests, ImportedZeroObjectIdKeepsItsRemovalStream)
{
    using namespace AlienMetal;
    std::array<float, 2> draws;
    for (UInt64 id = 0; id < 2; ++id)
    {
        auto random = makeRandom(42 ^ id ^ 0x9fb21c651e98df25ull, id);
        draws.at(id) = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
    }
    ASSERT_NE(draws.at(0), draws.at(1));
    auto probability = (draws.at(0) + draws.at(1)) / 2;
    auto config = parameters();
    config.cellDeathProbability.baseValue = ColorVector<float>::uniform(probability);
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(0).pos({20, 20}).type(CellDesc().usableEnergy(100).cellState(CellState_Dying)),
         ObjectDesc().id(1).pos({60, 20}).type(CellDesc().usableEnergy(100).cellState(CellState_Dying))});
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, config);
    facade.setSimulationData(content);
    facade.calcTimesteps(1);
    auto result = facade.getSimulationData();
    ASSERT_EQ(1, result._objects.size());
    EXPECT_EQ(draws.at(0) > probability ? 0 : 1, result._objects.at(0)._id);
    EXPECT_EQ(1, result._energies.size());
}

TEST(MetalSimulationWorkerTests, emptyWorldsWithLayersSourcesOrEnergyCanAdvance)
{
    for (int variant = 0; variant < 3; ++variant)
    {
        SCOPED_TRACE(variant);
        auto config = parameters();
        config.numLayers = variant == 0 ? 1 : 0;
        config.layerPosition.layerValues[0] = {20, 20};
        config.layerVelocity.layerValues[0] = {0.25f, 0.5f};
        config.numSources = variant == 1 ? 1 : 0;
        config.sourcePosition.sourceValues[0] = {20, 20};
        config.sourceVelocity.sourceValues[0] = {0.5f, 0.25f};
        _SimulationFacadeImpl facade;
        facade.newSimulation(0, {64, 64}, config);
        if (variant == 2)
        {
            facade.setSimulationData(ContentDesc().energies({EnergyDesc().id(1).pos({20, 20}).energy(10)}));
        }
        facade.calcTimesteps(2);
        EXPECT_EQ(2, facade.getCurrentTimestep());
        auto content = facade.getSimulationData();
        EXPECT_TRUE(content._objects.empty());
        EXPECT_EQ(variant == 2 ? 1 : 0, content._energies.size());
        auto current = facade.getSimulationParameters();
        auto delta = 2 * config.timestepSize.value;
        if (variant == 0)
        {
            EXPECT_FLOAT_EQ(20 + 0.25f * delta, current.layerPosition.layerValues[0].x);
            EXPECT_FLOAT_EQ(20 + 0.5f * delta, current.layerPosition.layerValues[0].y);
        }
        if (variant == 1)
        {
            EXPECT_FLOAT_EQ(20 + 0.5f * delta, current.sourcePosition.sourceValues[0].x);
            EXPECT_FLOAT_EQ(20 + 0.25f * delta, current.sourcePosition.sourceValues[0].y);
        }
    }
}

TEST(MetalSimulationWorkerTests, emptyWorldCanRunAndPauseInTheBackground)
{
    auto config = parameters();
    config.numLayers = 1;
    config.layerPosition.layerValues[0] = {20, 20};
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, config);
    facade.setTpsRestriction(30);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (facade.getCurrentTimestep() == 0 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    facade.pauseSimulation();
    auto stoppedAt = facade.getCurrentTimestep();
    EXPECT_GT(stoppedAt, 0);
    EXPECT_FALSE(facade.isSimulationRunning());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(stoppedAt, facade.getCurrentTimestep());
    EXPECT_TRUE(facade.getSimulationData()._objects.empty());
}

TEST(MetalSimulationWorkerTests, statusReadsObserveCompletedStepsWithoutWaitingForTheBatch)
{
    auto config = parameters();
    config.numLayers = 1;
    config.layerPosition.layerValues[0] = {20, 20};
    config.layerVelocity.layerValues[0] = {0.25f, 0.5f};
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, config);
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).vel({0.5f, 0}).type(SolidDesc())}));
    facade.switchSelection({20, 20}, 1);
    auto batch = std::async(std::launch::async, [&] { facade.calcTimesteps(32); });
    bool observedIntermediateStep = false;
    while (batch.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
    {
        auto timestep = facade.getCurrentTimestep();
        observedIntermediateStep |= timestep > 0 && timestep < 32;
        EXPECT_NO_THROW(facade.checkAndThrowException());
        EXPECT_EQ(1, facade.getSimulationParameters().numLayers);
        EXPECT_EQ(0, facade.getStatisticsEntry().objectStatistics.numCellObjects);
        EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    batch.get();
    EXPECT_TRUE(observedIntermediateStep);
    EXPECT_EQ(32, facade.getCurrentTimestep());
    EXPECT_NEAR(20 + 32 * config.timestepSize.value * 0.5f, facade.getSelectionShallowData().centerPosX, 1e-4);
    EXPECT_NEAR(20 + 32 * config.timestepSize.value * 0.25f, facade.getSimulationParameters().layerPosition.layerValues[0].x, 1e-4);
}

TEST(MetalSimulationWorkerTests, backgroundTpsIncludesTheConfiguredSpeedLimit)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    for (int limit : {20, 10})
    {
        facade.setTpsRestriction(limit);
        facade.runSimulation();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (facade.getTps() == 0 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        auto rate = facade.getTps();
        facade.pauseSimulation();
        EXPECT_GT(rate, 0);
        EXPECT_LE(rate, limit * 1.25f);
        EXPECT_FLOAT_EQ(0, facade.getTps());
        facade.calcTimesteps(1);
        EXPECT_FLOAT_EQ(0, facade.getTps());
    }
}

TEST(MetalSimulationWorkerTests, synchronizedTpsIncludesTheTimeBetweenFrames)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    facade.setSyncSimulationWithRendering(true);
    facade.setSyncSimulationWithRenderingRatio(1);
    auto buffers = _HostGeometryBuffers::create();
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {64, 64}}};
    facade.runSimulation();
    for (int i = 0; i < 8; ++i)
    {
        facade.tryCopyBuffersFromCudaToRenderer(buffers, request);
        std::this_thread::sleep_for(std::chrono::milliseconds(35));
    }
    auto rate = facade.getTps();
    facade.pauseSimulation();
    EXPECT_GT(rate, 0);
    EXPECT_LT(rate, 40);
    EXPECT_EQ(8, facade.getCurrentTimestep());
}

TEST(MetalSimulationWorkerTests, CompactSelectionMatchesFullSceneAcrossGpuUpdatesAndExports)
{
    auto content = scene();
    content._objects.at(0)._pos = {127.5f, 20};
    content._objects.at(1)._pos = {0.5f, 20};
    content._objects.at(2)._pos = {1.5f, 20};
    content.addConnection(1, 2).addConnection(2, 3);
    content._energies = {EnergyDesc().id(900).pos({127, 20}).vel({0.2f, 0.1f}).energy(31),
        EnergyDesc().id(800).pos({1, 20}).vel({-0.2f, 0.1f}).energy(17)};
    for (bool borderless : {false, true})
    {
        auto config = parameters();
        config.borderlessRendering.value = borderless;
        _SimulationFacadeImpl facade;
        facade.newSimulation(0, {128, 128}, config);
        facade.setSimulationData(content);
        auto complete = facade.getSimulationData();
        SimulationSelection reference;
        auto compare = [&]
        {
            auto actualShallow = facade.getSelectionShallowData();
            auto direct = facade.getSelectedSimulationData(false);
            auto clusters = facade.getSelectedSimulationData(true);
            complete = facade.getSimulationData();
            reference.retainLiveEntities(complete);
            EXPECT_EQ(reference.getShallowData(complete, {128, 128}, borderless), actualShallow);
            EXPECT_EQ(reference.getSelectedData(complete, false), direct);
            EXPECT_EQ(reference.getSelectedData(complete, true), clusters);
        };
        facade.switchSelection({0, 20}, 2);
        reference.switchSelection(complete, {128, 128}, {0, 20}, 2);
        for (int frame = 0; frame < 6; ++frame)
        {
            facade.calcTimesteps(2);
            compare();
        }
        for (auto const& rectangle : {RealRect{{125, 15}, {4, 25}}, RealRect{{0, 0}, {128, 128}}, RealRect{{1, 20}, {1, 20}}})
        {
            facade.calcTimesteps(1);
            // Selection commands must also work after the host object cache is discarded.
            facade.setSelection(rectangle.topLeft, rectangle.bottomRight);
            complete = facade.getSimulationData();
            reference.setSelection(complete, {128, 128}, rectangle.topLeft, rectangle.bottomRight);
            compare();
            facade.calcTimesteps(1);
            facade.swapSelection({70, 70}, 3);
            complete = facade.getSimulationData();
            reference.swapSelection(complete, {128, 128}, {70, 70}, 3);
            compare();
            facade.calcTimesteps(1);
            facade.updateSelection();
            complete = facade.getSimulationData();
            reference.update(complete);
            compare();
        }
    }
}

TEST(MetalSimulationWorkerTests, CompactSelectionExportsMoreThanTheInspectionLimitAndPreservesMemoryCells)
{
    ContentDesc content;
    for (int i = 0; i < 96; ++i)
    {
        auto type = i % 2 == 0 ? CellTypeDesc(MemoryDesc().signalEntries({SignalEntryDesc()})) : CellTypeDesc(BaseDesc());
        content.addCreature({ObjectDesc().id(100 + i).pos({10 + float(i % 8) * 12, 10 + float(i / 8) * 12})
            .type(CellDesc().cellType(type).usableEnergy(100).rawEnergy(11))});
    }
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {256, 256}, parameters());
    facade.setSimulationDataOwned(std::move(content));
    facade.setSelection({0, 0}, {256, 256});
    facade.calcTimesteps(3);
    auto selected = facade.getSelectedSimulationData(false);
    ASSERT_EQ(96, selected._objects.size());
    auto complete = facade.getSimulationData();
    auto canonical = [](ContentDesc value)
    {
        std::ranges::sort(value._creatures, {}, &CreatureDesc::_id);
        std::ranges::sort(value._genomes, {}, &GenomeDesc::_id);
        return value;
    };
    EXPECT_EQ(canonical(complete), canonical(selected));
    EXPECT_EQ(96, facade.getSelectionShallowData().numObjects);
}

TEST(MetalSimulationWorkerTests, CompactSelectionRetainsEnergyOnlyWorldsAndDropsDeadObjects)
{
    for (bool energyOnly : {false, true})
    {
        auto config = parameters();
        config.cellDeathProbability.baseValue = ColorVector<float>::uniform(1);
        _SimulationFacadeImpl facade;
        facade.newSimulation(0, {128, 128}, config);
        auto content = energyOnly ? ContentDesc{} : scene();
        content._energies = {EnergyDesc().id(900).pos({20, 20}).energy(31)};
        facade.setSimulationDataOwned(std::move(content));
        auto complete = facade.getSimulationData();
        SimulationSelection reference;
        reference.setSelection(complete, {128, 128}, {0, 0}, {128, 128});
        facade.setSelection({0, 0}, {128, 128});
        for (int i = 0; i < 4; ++i)
        {
            facade.calcTimesteps(1);
            auto shallow = facade.getSelectionShallowData();
            auto selected = facade.getSelectedSimulationData(true);
            complete = facade.getSimulationData();
            reference.retainLiveEntities(complete);
            EXPECT_EQ(reference.getShallowData(complete, {128, 128}, false), shallow);
            EXPECT_EQ(reference.getSelectedData(complete, true), selected);
        }
    }
}

TEST(MetalSimulationWorkerTests, SelectionCommandsGetAccessWhenPhysicsExceedsItsTpsInterval)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(SolidDesc())}));
    facade.setTpsRestriction(1000000);
    facade.runSimulation();
    auto result = std::async(std::launch::async, [&]
    {
        facade.switchSelection({20, 20}, 1);
        facade.swapSelection({20, 20}, 1);
        facade.setSelection({0, 0}, {64, 64});
        facade.updateSelection();
        auto selected = facade.getSelectedSimulationData(true);
        facade.removeSelection();
        return selected;
    });
    auto status = result.wait_for(std::chrono::seconds(3));
    facade.pauseSimulation();
    EXPECT_EQ(std::future_status::ready, status);
    EXPECT_EQ(1, result.get()._objects.size());
    EXPECT_EQ(SelectionShallowData{}, facade.getSelectionShallowData());
}

TEST(MetalSimulationWorkerTests, SelectedExportPreservesInactiveEventNaNPayloads)
{
    auto coordinate = std::bit_cast<float>(uint32_t(0x7fc01234));
    auto content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20})
        .type(CellDesc().event(CellEvent_No).eventPos({coordinate, -0.0f}).usableEnergy(100))});
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters());
    facade.setSimulationDataOwned(std::move(content));
    facade.switchSelection({20, 20}, 1);
    facade.calcTimesteps(1);
    auto selected = facade.getSelectedSimulationData(false);
    auto complete = facade.getSimulationData();
    ASSERT_EQ(1, selected._objects.size());
    EXPECT_EQ(uint32_t(0x7fc01234), std::bit_cast<uint32_t>(selected._objects.at(0).getCellRef()._eventPos.x));
    EXPECT_EQ(std::bit_cast<uint32_t>(complete._objects.at(0).getCellRef()._eventPos.y),
        std::bit_cast<uint32_t>(selected._objects.at(0).getCellRef()._eventPos.y));
    selected._objects.at(0).getCellRef()._eventPos.x = 0;
    complete._objects.at(0).getCellRef()._eventPos.x = 0;
    EXPECT_EQ(complete, selected);
}

TEST(MetalSimulationWorkerTests, GpuStatisticsRoundExactEnergySumsAcrossBlocksAndExponents)
{
    using namespace AlienMetal;
    std::vector<std::vector<uint32_t>> cases{
        {0x5a000000, 0x3f800000, 0x35800000},
        {0x5a000000, 0x40400000},
        {0x5a000000, 0x3f800000},
        std::vector<uint32_t>(8193, 0x7f7fffff), {}, {}};
    for (uint32_t i = 0; i < 8193; ++i)
    {
        cases.at(4).push_back(i % 17 == 0 ? (i * 2654435761u) & 0x7fffffu
            : (((i % 254) + 1) << 23) | ((i * 2246822519u) & 0x7fffffu));
        cases.at(5).push_back((i * 2654435761u) & 0x7fffffu);
    }
    // Verified independently with exact rational sums by tools/check_metal_statistics_energy_reference.py.
    std::array<uint64_t, 6> expected{
        0x4340000000000001ULL,
        0x4340000000000002ULL,
        0x4340000000000000ULL,
        0x48c0007fefff8000ULL,
        0x4846be7f0c7b1d8fULL,
        0x38cffa6c40000000ULL,
    };
    for (size_t index = 0; index < cases.size(); ++index)
    {
        SCOPED_TRACE(index);
        ContentDesc content;
        for (size_t i = 0; i < cases.at(index).size(); ++i)
        {
            content._objects.push_back(ObjectDesc().id(i + 1).pos({10, 10})
                .type(FluidDesc().energy(std::bit_cast<float>(cases.at(index).at(i)))));
        }
        MetalPhysics physics(PhysicsSettings{});
        upload(physics, content);
        auto before = physics.getObjectEnergies();
        auto reduced = physics.getStatisticsReadback();
        EXPECT_FALSE(reduced.requiresCpuEnergy);
        EXPECT_EQ(cases.at(index).size(), reduced.typeCounts.at(FLUID_PARTICLE));
        EXPECT_EQ(expected.at(index), std::bit_cast<uint64_t>(statisticsEnergyToDouble(reduced.energy)));
        auto statistics = MetalStatisticsCollector::collect(physics, {});
        EXPECT_EQ(expected.at(index), std::bit_cast<uint64_t>(statistics.objectStatistics.totalInternalEnergy));
        EXPECT_EQ(0, physics.getTimestep());
        auto after = physics.getObjectEnergies();
        ASSERT_EQ(before.size(), after.size());
        EXPECT_EQ(0, std::memcmp(before.data(), after.data(), before.size() * sizeof(ObjectEnergy)));
    }
}

TEST(MetalSimulationWorkerTests, GpuStatisticsAggregateOneLargeCreatureAndMixedCreatureGroups)
{
    using namespace AlienMetal;
    for (bool mixed : {false, true})
    {
        ContentDesc content;
        content.addCreature({ObjectDesc().id(1).type(CellDesc().usableEnergy(0))}, CreatureDesc().lineageId(7));
        auto first = content._creatures.at(0);
        auto second = first;
        second._id += 1000000;
        second._generation = 3;
        second._lineageId = 9;
        content._creatures.push_back(second);
        content._objects.clear();
        for (uint32_t i = 0; i < 8193; ++i)
        {
            auto bits = (((i % 254) + 1) << 23) | ((i * 2246822519u) & 0x7fffffu);
            auto creatureId = mixed && i % 2 ? second._id : first._id;
            content._objects.push_back(ObjectDesc().id(100 + i).pos({10, 10})
                .type(CellDesc().creatureId(creatureId).usableEnergy(0).rawEnergy(std::bit_cast<float>(bits))));
        }
        MetalPhysics physics(PhysicsSettings{});
        upload(physics, content);
        auto reduced = physics.getStatisticsReadback();
        EXPECT_FALSE(reduced.requiresCpuEnergy);
        EXPECT_EQ(8193, reduced.typeCounts.at(CELL_PARTICLE));
        StatisticsEnergy combined{};
        for (auto const& creature : reduced.creatures)
        {
            addStatisticsEnergy(combined, creature.energy);
        }
        EXPECT_EQ(combined, reduced.energy);
        EXPECT_EQ(0, reduced.creatures.at(0).firstObjectIndex);
        EXPECT_EQ(mixed ? 1u : UInt(INVALID_INDEX), reduced.creatures.at(1).firstObjectIndex);
        auto expected = MetalStatisticsCollector::collect(physics.getSceneView(), {});
        auto actual = MetalStatisticsCollector::collect(physics, {});
        EXPECT_NEAR(expected.objectStatistics.totalInternalEnergy, actual.objectStatistics.totalInternalEnergy,
            actual.objectStatistics.totalInternalEnergy * 1e-12);
        ASSERT_EQ(expected.lineageEntries.size(), actual.lineageEntries.size());
        for (size_t i = 0; i < expected.lineageEntries.size(); ++i)
        {
            EXPECT_EQ(expected.lineageEntries.at(i).representativeCellId, actual.lineageEntries.at(i).representativeCellId);
            EXPECT_EQ(expected.lineageEntries.at(i).numGenomes, actual.lineageEntries.at(i).numGenomes);
            EXPECT_EQ(expected.lineageEntries.at(i).numCreatures, actual.lineageEntries.at(i).numCreatures);
        }
    }
}

TEST(MetalSimulationWorkerTests, GpuStatisticsPreserveZeroRepresentativeAndSignedMetadataContracts)
{
    using namespace AlienMetal;
    auto content = scene();
    auto first = content._creatures.at(0);
    first._generation = -2;
    first._numCells = -1;
    content._creatures.at(0) = first;
    auto second = first;
    second._id += 1000;
    second._generation = -5;
    content._creatures.push_back(second);
    content._objects = {ObjectDesc().id(1).type(CellDesc().creatureId(first._id)),
        ObjectDesc().id(0).type(CellDesc().creatureId(first._id)),
        ObjectDesc().id(3).type(CellDesc().creatureId(second._id)),
        ObjectDesc().id(4).type(CellDesc().creatureId(first._id))};
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(physics, {}));
    content._objects.erase(content._objects.begin());
    upload(physics, content);
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(physics, {}));
}

TEST(MetalSimulationWorkerTests, GpuStatisticsRetainRareCpuEnergyCasesAndIgnoreInactiveGenomes)
{
    using namespace AlienMetal;
    auto content = scene();
    content._objects.at(3).getCellRef()._usableEnergy = std::numeric_limits<float>::denorm_min();
    MetalPhysics physics(PhysicsSettings{});
    upload(physics, content);
    EXPECT_TRUE(physics.getStatisticsReadback().requiresCpuEnergy);
    expectStatisticsEqual(MetalStatisticsCollector::collect(content, {}), MetalStatisticsCollector::collect(physics, {}));
    auto view = physics.getSceneView();
    auto* properties = const_cast<ParticleProperties*>(view.properties.data());
    auto originalType = properties[0].type;
    properties[0].type = ObjectType_Count;
    EXPECT_THROW(physics.getStatisticsReadback(), std::invalid_argument);
    properties[0].type = originalType;
    auto* cells = const_cast<CellStateData*>(view.cellStates.data());
    auto originalCreature = cells[3].creatureIndex;
    cells[3].creatureIndex = UInt(view.creatureStates.size());
    EXPECT_THROW(physics.getStatisticsReadback(), std::invalid_argument);
    cells[3].creatureIndex = originalCreature;
    auto* genomes = const_cast<GenomeStateData*>(view.genomeStates.data());
    auto originalStart = genomes[0].nodeStart;
    genomes[0].nodeStart = UInt(view.genomeNodes.size()) + 1;
    EXPECT_THROW(physics.getStatisticsReadback(), std::invalid_argument);
    properties[3].type = FREE_CELL_PARTICLE;
    EXPECT_NO_THROW(physics.getStatisticsReadback());
    genomes[0].nodeStart = originalStart;
    properties[3].type = CELL_PARTICLE;
    EXPECT_TRUE(physics.getStatisticsReadback().requiresCpuEnergy);
}

TEST(MetalSimulationWorkerTests, PackedSensorsShareOnlyImmutableDefaultsAndPreserveCustomInactiveBits)
{
    using namespace AlienMetal;
    auto content = scene();
    content._objects.at(3).getCellRef()._cellType = SensorDesc().autoTrigger(false);
    auto buffers = MetalSceneConverter::toBuffers(content);
    buffers.sensorCells.at(1).lastMatchPosition = {-0.0f, 17.25f};
    buffers.sensorCells.at(1).padding = 0x12345678;
    buffers.sensorCells.at(3) = SensorCellData{};
    auto expected = buffers.sensorCells;
    auto config = PhysicsSettings{};
    config.enableSensors = true;
    MetalPhysics physics(config);
    physics.setScene(std::move(buffers));
    auto view = physics.getSceneView();
    ASSERT_TRUE(view.hasCompleteSensorCells());
    ASSERT_EQ(4, view.sensorCells.size());
    ASSERT_EQ(4, view.sensorCellIndices.size());
    EXPECT_EQ(0, view.sensorCellIndices[0]);
    EXPECT_EQ(0, view.sensorCellIndices[2]);
    EXPECT_NE(0, view.sensorCellIndices[1]);
    EXPECT_NE(0, view.sensorCellIndices[3]);
    EXPECT_NE(view.sensorCellIndices[1], view.sensorCellIndices[3]);
    auto actual = physics.getSensorCells();
    ASSERT_EQ(expected.size(), actual.size());
    EXPECT_EQ(0, std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(SensorCellData)));
    EXPECT_THROW(physics.getSensorRandomState(0), std::invalid_argument);
    physics.step(2);
    auto after = physics.getSensorCells();
    EXPECT_EQ(0, std::memcmp(&expected.at(1), &after.at(1), sizeof(SensorCellData)));
    SensorCellData defaults;
    EXPECT_EQ(0, std::memcmp(&defaults, physics.getSceneView().sensorCells.data(), sizeof(defaults)));
    auto invalid = physics.getSceneView();
    std::vector<UInt> indices(invalid.sensorCellIndices.begin(), invalid.sensorCellIndices.end());
    indices.at(1) = UInt(invalid.sensorCells.size());
    invalid.sensorCellIndices = indices;
    EXPECT_THROW(invalid.getSensorCell(1), std::invalid_argument);
    EXPECT_THROW(invalid.getSensorCell(4), std::invalid_argument);
    invalid.sensorCellIndices = std::span<UInt const>(indices).first(3);
    EXPECT_FALSE(invalid.hasCompleteSensorCells());
    physics.setParticles({}, {});
    EXPECT_TRUE(physics.getSceneView().sensorCells.empty());
    EXPECT_TRUE(physics.getSceneView().sensorCellIndices.empty());
    EXPECT_TRUE(physics.getSceneView().hasCompleteSensorCells());
}

TEST(MetalSimulationWorkerTests, PackedSensorSlotsAndStreamsSurviveCompactionOfEarlierObjects)
{
    using namespace AlienMetal;
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(10).pos({20, 20}).type(CellDesc().cellType(SensorDesc().autoTrigger(false))),
            ObjectDesc().id(20).pos({40, 40}).type(CellDesc().cellType(SensorDesc().autoTrigger(false)))});
    content._objects.insert(content._objects.begin() + 1, ObjectDesc().id(11).pos({30, 30}).type(SolidDesc()));
    content._objects.insert(content._objects.begin() + 2, ObjectDesc().id(12).pos({35, 35}).type(FluidDesc()));
    auto buffers = MetalSceneConverter::toBuffers(content);
    buffers.cellStates.at(0).state = BIOLOGY_INSTANT_DYING;
    buffers.sensorCells.at(2).lastMatchPosition = {-0.0f, 19.5f};
    buffers.sensorCells.at(2).padding = 0x13579bdf;
    auto custom = buffers.sensorCells.at(2);
    auto config = PhysicsSettings{};
    config.enableSensors = true;
    config.enableInstantCellRemoval = true;
    MetalPhysics physics(config);
    physics.setScene(std::move(buffers));
    auto initial = physics.getSceneView();
    auto sensorSlot = initial.sensorCellIndices[3];
    auto customSlot = initial.sensorCellIndices[2];
    auto stream = physics.getSensorRandomState(3);
    physics.step();
    auto view = physics.getSceneView();
    ASSERT_EQ(3, view.particles.size());
    EXPECT_EQ(sensorSlot, view.sensorCellIndices[2]);
    EXPECT_EQ(customSlot, view.sensorCellIndices[1]);
    EXPECT_EQ(0, std::memcmp(&custom, &view.getSensorCell(1), sizeof(custom)));
    auto retained = physics.getSensorRandomState(2);
    EXPECT_EQ(0, std::memcmp(&stream, &retained, sizeof(stream)));
    EXPECT_EQ(5, view.sensorCells.size());
    EXPECT_TRUE(view.hasCompleteSensorCells());
}

TEST(MetalSimulationWorkerTests, PackedSensorsPreserveZeroAuxiliaryStateOfEnergyBornFreeCells)
{
    using namespace AlienMetal;
    auto config = PhysicsSettings{};
    config.enableEnergyTransformation = true;
    MetalPhysics physics(config);
    physics.setEnergyParticles(std::array{EnergyParticle{{20, 20}, {}, 100, 0}}, std::array<uint64_t, 1>{77});
    physics.step();
    auto view = physics.getSceneView();
    ASSERT_EQ(1, view.particles.size());
    ASSERT_EQ(FREE_CELL_PARTICLE, view.properties[0].type);
    EXPECT_EQ(1, view.sensorCellIndices[0]);
    std::array<std::byte, sizeof(SensorCellData)> zero{};
    auto sensors = physics.getSensorCells();
    EXPECT_EQ(0, std::memcmp(zero.data(), &sensors.at(0), zero.size()));
    EXPECT_EQ(2, view.sensorCells.size());
    SensorCellData defaults;
    EXPECT_EQ(0, std::memcmp(&defaults, view.sensorCells.data(), sizeof(defaults)));
    EXPECT_EQ(0, std::memcmp(zero.data(), &view.sensorCells[1], zero.size()));
    physics.step();
    sensors = physics.getSensorCells();
    EXPECT_EQ(0, std::memcmp(zero.data(), &sensors.at(0), zero.size()));
}
