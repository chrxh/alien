#include <gtest/gtest.h>
#include <Data/ContentSource.h>
#include <Persister/Interface/ContentSnapshot.h>

#include <array>
#include <chrono>
#include <cstring>
#include <cmath>
#include <thread>
#include <limits>

#include <Engine/Impl/SimulationFacadeImpl.h>
#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalEditData.h>
#include <Engine/Impl/Metal/MetalPhysicsSettingsConverter.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>
#include <Engine/Interface/ShallowUpdateSelectionData.h>

namespace
{
    SimulationParameters editingParameters()
    {
        SimulationParameters result;
        result.friction.baseValue = 0;
        result.innerFriction.value = 0;
        result.pressureStrength.value = 0;
        result.viscosityStrength.value = 0;
        result.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        result.particleTransformationAllowed.value = false;
        return result;
    }

    ContentDesc editingScene()
    {
        ContentDesc scene;
        scene.addObjects({ObjectDesc().id(1).pos({10, 10}).type(SolidDesc().energy(10)),
            ObjectDesc().id(2).pos({11, 10}).type(SolidDesc().energy(20)),
            ObjectDesc().id(3).pos({20, 10}).type(SolidDesc().energy(30))});
        scene.addConnection(1, 2);
        scene._energies.push_back(EnergyDesc().id(4).pos({10, 10}).vel({0.2f, 0.3f}).energy(7));
        return scene;
    }
}

TEST(MetalEditingTests, dragUsesCudaSegmentRulesAndPreservesStaticObjects)
{
    using namespace AlienMetal;
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, editingParameters());
    MetalPhysics physics(config);
    auto input = editingScene();
    input._objects.at(1)._isStatic = true;
    input._objects.push_back(ObjectDesc().id(5).pos({9.5f, 10}).type(SolidDesc()));
    input._objects.push_back(ObjectDesc().id(6).pos({127.5f, 10}).type(SolidDesc()));
    physics.setScene(MetalSceneConverter::toBuffers(input));
    physics.applyForce({{10, 9}, {10, 11}, {1, 2}, {}, 1.1f, 0, 0});
    auto view = physics.getSceneView();
    EXPECT_FLOAT_EQ(1, view.particles[0].velocity.x);
    EXPECT_FLOAT_EQ(0, view.particles[1].velocity.x);
    EXPECT_FLOAT_EQ(0, view.particles[2].velocity.x);
    EXPECT_FLOAT_EQ(1, view.particles[3].velocity.x);
    EXPECT_FLOAT_EQ(1.2f, view.energies[0].velocity.x);
    physics.applyForce({{0, 9}, {0, 11}, {3, 0}, {}, 1, 0, 0});
    EXPECT_FLOAT_EQ(3, physics.getSceneView().particles[4].velocity.x);
    auto before = physics.getParticles();
    physics.applyForce({{10, 10}, {10, 10}, {9, 9}, {}, 2, 0, 0});
    EXPECT_FLOAT_EQ(before.at(0).velocity.x, physics.getSceneView().particles[0].velocity.x);
    EXPECT_THROW(physics.applyForce({{}, {}, {}, {}, -1, 0, 0}), std::invalid_argument);
}

TEST(MetalEditingTests, creationSelectsOnlyNewEntitiesAndKeepsExistingTopologyAndTime)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(27, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    facade.setSelection({0, 0}, {30, 30});
    auto added = editingScene();
    facade.addAndSelectSimulationData(std::move(added));
    auto all = facade.getSimulationData();
    ASSERT_EQ(6, all._objects.size());
    ASSERT_EQ(2, all._energies.size());
    EXPECT_TRUE(all.hasConnection(1, 2));
    EXPECT_TRUE(all.hasUniqueIds());
    auto selected = facade.getSelectedSimulationData(false);
    ASSERT_EQ(3, selected._objects.size());
    ASSERT_EQ(1, selected._energies.size());
    EXPECT_TRUE(selected.hasConnection(selected._objects.at(0)._id, selected._objects.at(1)._id));
    EXPECT_EQ(27, facade.getCurrentTimestep());
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, inspectorChangesKeepConnectionsAndParticleVelocity)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    auto changed = editingScene()._objects.at(0);
    changed._pos = {12, 10};
    changed._color = 6;
    changed._type = FreeCellDesc().energy(17).age(123);
    changed._isStatic = true;
    changed._connections.clear();
    facade.changeCell({changed, {}, {}});
    auto particle = editingScene()._energies.at(0);
    particle._energy = 19;
    particle._color = 7;
    particle._vel = {99, 99};
    facade.changeParticle(particle);
    auto all = facade.getSimulationData();
    EXPECT_TRUE(all.hasConnection(1, 2));
    EXPECT_EQ(6, all.getObjectRef(1)._color);
    EXPECT_TRUE(all.getObjectRef(1)._isStatic);
    EXPECT_EQ(123, all.getObjectRef(1).getFreeCellRef()._age);
    EXPECT_FLOAT_EQ(19, all._energies.at(0)._energy);
    EXPECT_FLOAT_EQ(0.2f, all._energies.at(0)._vel.x);
    EXPECT_FLOAT_EQ(0.3f, all._energies.at(0)._vel.y);
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, invalidStructuralEditsLeaveTheOriginalWorldUsable)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    auto original = editingScene();
    facade.setSimulationData(original);
    facade.switchSelection({10, 10}, 0.1f);
    auto changed = original._objects.at(0);
    changed._color = 10;
    EXPECT_THROW(facade.changeCell({changed, {}, {}}), std::invalid_argument);
    auto all = facade.getSimulationData();
    EXPECT_EQ(original, all);
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    ShallowUpdateSelectionData update;
    update.angleDelta = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(facade.shallowUpdateSelectedObjects(update), std::invalid_argument);
    EXPECT_EQ(all, facade.getSimulationData());
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, reconnectTearsExternalBondsAndGluesNewContacts)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    auto input = editingScene();
    input._objects.at(1)._pos.x = 19;
    facade.setSimulationData(input);
    facade.switchSelection({19, 10}, 0.1f);
    facade.reconnectSelectedObjects();
    auto all = facade.getSimulationData();
    EXPECT_FALSE(all.hasConnection(1, 2));
    EXPECT_TRUE(all.hasConnection(2, 3));
    EXPECT_TRUE(all.hasConnection(3, 2));
    facade.setSelection({0, 0}, {30, 30});
    facade.relaxSelectedObjects(true);
    all = facade.getSimulationData();
    EXPECT_FLOAT_EQ(1, all.getConnectionRef(2, 3)._distance);
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, upstreamCataclysmIsCurrentlyANoOp)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    auto before = facade.getSimulationData();
    facade.applyCataclysm(3);
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_EQ(0, facade.getCurrentTimestep());
}

TEST(MetalEditingTests, inspectorRebuildPreservesUntouchedStochasticTrajectories)
{
    auto parameters = editingParameters();
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0.02f);
    ContentDesc input;
    input.addObjects({ObjectDesc().id(1).pos({10, 10}).type(FreeCellDesc().energy(100)),
        ObjectDesc().id(2).pos({30, 10}).type(FreeCellDesc().energy(100)),
        ObjectDesc().id(3).pos({70, 10}).type(SolidDesc().energy(1))});
    _SimulationFacadeImpl baseline;
    _SimulationFacadeImpl edited;
    baseline.newSimulation(0, {128, 128}, parameters);
    edited.newSimulation(0, {128, 128}, parameters);
    baseline.setSimulationData(input);
    edited.setSimulationData(input);
    baseline.calcTimesteps(3);
    edited.calcTimesteps(3);
    auto before = edited.getSimulationData();
    EXPECT_EQ(baseline.getSimulationData(), before);
    edited.changeCell({before.getObjectRef(3), {}, {}});
    EXPECT_EQ(before, edited.getSimulationData());
    baseline.calcTimesteps(5);
    edited.calcTimesteps(5);
    EXPECT_EQ(baseline.getSimulationData(), edited.getSimulationData());
}

TEST(MetalEditingTests, emptyWorldTopologyControlsAreSafe)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    facade.glueSelectedObjects(true);
    facade.reconnectSelectedObjects();
    facade.relaxSelectedObjects(false);
    facade.cutConnections({0, 0}, {10, 10}, false, false);
    facade.shallowUpdateSelectedObjects({.angleDelta = 90});
    EXPECT_TRUE(facade.getSimulationData().isEmpty());
}

TEST(MetalEditingTests, pausedDraggingIsAsynchronousAndDoesNotAdvanceTime)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(27, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    facade.setSyncSimulationWithRendering(true);
    facade.applyForce_async({10, 9}, {10, 11}, {1, 2}, 0.1f);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool applied = false;
    do
    {
        auto world = facade.getSimulationData();
        if (world.getObjectRef(1)._vel.x == 1)
        {
            applied = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_TRUE(applied);
    EXPECT_EQ(27, facade.getCurrentTimestep());
    EXPECT_FALSE(facade.isSimulationRunning());
}

TEST(MetalEditingTests, topologyEditsPreserveCyclicAnglesAndContinueSimulation)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    ContentDesc input;
    input.addObjects({ObjectDesc().id(1).pos({10, 10}).type(SolidDesc()),
        ObjectDesc().id(2).pos({11, 10}).type(SolidDesc()),
        ObjectDesc().id(3).pos({10, 11}).type(SolidDesc()),
        ObjectDesc().id(4).pos({9, 10}).type(SolidDesc()),
        ObjectDesc().id(5).pos({10, 9}).type(SolidDesc())});
    facade.setSimulationData(input);
    facade.setSelection({8, 8}, {12, 12});
    facade.glueSelectedObjects(true);
    auto validate = [](ContentDesc const& world)
    {
        for (auto const& object : world._objects)
        {
            float sectors = 0;
            EXPECT_LE(object._connections.size(), 6);
            for (auto const& connection : object._connections)
            {
                EXPECT_TRUE(world.hasConnection(connection._objectId, object._id));
                EXPECT_GE(connection._angleFromPrevious, 0);
                sectors += connection._angleFromPrevious;
            }
            if (!object._connections.empty())
            {
                EXPECT_NEAR(360, sectors, 0.001f);
            }
        }
    };
    auto world = facade.getSimulationData();
    EXPECT_EQ(4, world.getObjectRef(1)._connections.size());
    validate(world);
    facade.cutConnections({10.5f, 9.5f}, {10.5f, 10.5f}, false, true);
    world = facade.getSimulationData();
    EXPECT_FALSE(world.hasConnection(1, 2));
    validate(world);
    facade.relaxSelectedObjects(true);
    validate(facade.getSimulationData());
    facade.calcTimesteps(2);
    validate(facade.getSimulationData());
}

TEST(MetalEditingTests, cellInspectorKeepsItsCreatureGenomeAndUpdatesMetadata)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    ContentDesc input;
    input.addCreature({ObjectDesc().id(1).pos({20, 20}).type(CellDesc().usableEnergy(100))},
        CreatureDesc().generation(4), GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc()})}));
    facade.setSimulationData(input);
    auto before = facade.getSimulationData();
    auto object = before.getObjectRef(1);
    object._color = 5;
    object.getCellRef()._usableEnergy = 125;
    auto creature = before._creatures.at(0);
    creature._generation = 9;
    creature._genomeId = 999;
    facade.changeCell({object, creature, {}});
    auto result = facade.getSimulationData();
    EXPECT_EQ(5, result.getObjectRef(1)._color);
    EXPECT_FLOAT_EQ(125, result.getObjectRef(1).getCellRef()._usableEnergy);
    EXPECT_EQ(9, result._creatures.at(0)._generation);
    EXPECT_EQ(before._creatures.at(0)._genomeId, result._creatures.at(0)._genomeId);
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, invalidCreationAndGenomeInjectionKeepTheCurrentWorld)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, editingParameters());
    ContentDesc input;
    input.addCreature({ObjectDesc().id(1).pos({20, 20}).type(CellDesc().usableEnergy(100))},
        CreatureDesc(), GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc()})}));
    facade.setSimulationData(input);
    facade.switchSelection({20, 20}, 0.1f);
    auto before = facade.getSimulationData();
    auto badGenome = GenomeDesc().frontAngle(std::numeric_limits<float>::quiet_NaN());
    EXPECT_THROW(facade.injectGenomeToSelectedCreatures(badGenome), std::invalid_argument);
    EXPECT_EQ(before, facade.getSimulationData());
    auto added = editingScene();
    added._objects.at(0)._color = 10;
    EXPECT_THROW(facade.addAndSelectSimulationData(std::move(added)), std::invalid_argument);
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, structuralRebuildKeepsSplitParticleOrderAndFutureRandomState)
{
    using namespace AlienMetal;
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableEnergySplitting = true;
    config.energySplitProbability = 1;
    config.particleSplitEnergy.fill(50);
    ContentDesc input;
    input.addObjects({ObjectDesc().id(1).pos({100, 100}).type(SolidDesc())});
    input._energies = {EnergyDesc().id(2).pos({10, 10}).energy(120), EnergyDesc().id(3).pos({30, 30}).energy(140)};
    MetalPhysics original(config);
    original.setScene(MetalSceneConverter::toBuffers(input));
    original.step();
    auto ids = original.getEnergyIds();
    ASSERT_EQ(4, ids.size());
    auto readback = MetalSceneConverter::updateOwnedScene(input, original.getSceneView(), ids, true);
    EXPECT_NE(ids.at(1), readback._energies.at(1)._id);
    config.initialTimestep = original.getTimestep();
    MetalPhysics rebuilt(config);
    rebuilt.setScene(MetalSceneConverter::toBuffers(readback));
    ASSERT_NO_THROW(rebuilt.preserveEditRuntime(original));
    EXPECT_EQ(ids, rebuilt.getEnergyIds());
    original.step();
    rebuilt.step();
    EXPECT_EQ(original.getEnergyIds(), rebuilt.getEnergyIds());
    auto a = original.getEnergyParticles();
    auto b = rebuilt.getEnergyParticles();
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        EXPECT_FLOAT_EQ(a.at(i).position.x, b.at(i).position.x);
        EXPECT_FLOAT_EQ(a.at(i).position.y, b.at(i).position.y);
        EXPECT_FLOAT_EQ(a.at(i).velocity.x, b.at(i).velocity.x);
        EXPECT_FLOAT_EQ(a.at(i).velocity.y, b.at(i).velocity.y);
        EXPECT_FLOAT_EQ(a.at(i).energy, b.at(i).energy);
    }
}

TEST(MetalEditingTests, incrementalCreationRelocatesCellMetadataAndKeepsLargeWorldPositions)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {512, 512}, editingParameters());
    auto memory = CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc().channels({0.25f, 0, 0, 0, 0, 0, 0, 0})}));
    auto sensor = CellDesc().cellType(SensorDesc().autoTrigger(false));
    auto genome = GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc().cellType(MemoryGenomeDesc()), NodeDesc()})});
    ContentDesc original;
    original.addCreature({ObjectDesc().id(1).pos({200, 200}).type(memory), ObjectDesc().id(2).pos({201, 200}).type(sensor)}, CreatureDesc(), genome);
    original.addConnection(1, 2);
    facade.setSimulationData(original);
    auto before = facade.getSimulationData();
    ContentDesc added;
    added.addCreature({ObjectDesc().id(3).pos({450, 450}).type(memory), ObjectDesc().id(4).pos({451, 450}).type(sensor)}, CreatureDesc(), genome);
    added.addConnection(3, 4);
    facade.addAndSelectSimulationData(std::move(added));
    auto selected = facade.getSelectedSimulationData(false);
    ASSERT_EQ(2, selected._objects.size());
    ASSERT_EQ(1, selected._creatures.size());
    ASSERT_EQ(1, selected._genomes.size());
    EXPECT_FLOAT_EQ(450, selected._objects.at(0)._pos.x);
    EXPECT_FLOAT_EQ(450, selected._objects.at(0)._pos.y);
    EXPECT_NE(before._creatures.at(0)._id, selected._creatures.at(0)._id);
    EXPECT_NE(before._genomes.at(0)._id, selected._genomes.at(0)._id);
    EXPECT_EQ(2, selected._genomes.at(0)._genes.at(0)._nodes.size());
    EXPECT_FLOAT_EQ(0.25f, std::get<MemoryDesc>(selected._objects.at(0).getCellRef()._cellType)._signalEntries.at(0)._channels.at(0));
    auto after = facade.getSimulationData();
    EXPECT_EQ(before.getObjectRef(1), after.getObjectRef(1));
    EXPECT_EQ(before.getObjectRef(2), after.getObjectRef(2));
    EXPECT_NO_THROW(facade.calcTimesteps(7));
    EXPECT_NO_THROW(facade.getSimulationData());
}

TEST(MetalEditingTests, incrementalInspectorReusesMemoryAndKeepsOtherSensorStreams)
{
    using namespace AlienMetal;
    auto input = ContentDesc().addCreature({ObjectDesc().id(1).pos({200, 200}).type(CellDesc().cellType(SensorDesc().autoTrigger(false))),
        ObjectDesc().id(2).pos({220, 220}).type(CellDesc().cellType(SensorDesc().autoTrigger(false)))});
    auto config = MetalPhysicsSettingsConverter::convert({512, 512}, editingParameters());
    MetalPhysics physics(config);
    physics.setScene(MetalSceneConverter::toBuffers(input));
    auto random = physics.getSensorRandomState(1);
    auto patch = ContentDesc().addCreature({input._objects.at(0)}, input._creatures.at(0), input._genomes.at(0));
    patch._objects.at(0).getCellRef()._cellType = MemoryDesc().signalEntries({SignalEntryDesc()});
    physics.patchObject(1, MetalSceneConverter::toBuffers(patch));
    auto entries = physics.getSceneView().signalEntries.size();
    auto start = physics.getSceneView().signalCells[0].entryStart;
    for (int iteration = 0; iteration < 4; ++iteration)
    {
        physics.patchObject(1, MetalSceneConverter::toBuffers(patch));
        EXPECT_EQ(entries, physics.getSceneView().signalEntries.size());
        EXPECT_EQ(start, physics.getSceneView().signalCells[0].entryStart);
    }
    auto after = physics.getSensorRandomState(1);
    EXPECT_EQ(random.state, after.state);
    EXPECT_EQ(random.increment, after.increment);
    EXPECT_NO_THROW(physics.step());
}

TEST(MetalEditingTests, incrementalInjectionKeepsCellStateAndEnergyOrdering)
{
    using namespace AlienMetal;
    auto input = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20})});
    input._energies = {EnergyDesc().id(100).pos({30, 30}).energy(10), EnergyDesc().id(101).pos({40, 40}).energy(20)};
    MetalPhysics physics(MetalPhysicsSettingsConverter::convert({128, 128}, editingParameters()));
    physics.setScene(MetalSceneConverter::toBuffers(input));
    auto before = physics.getCellStates();
    auto ids = physics.getEnergyIds();
    ContentDesc injected;
    injected._genomes.push_back(GenomeDesc().id(9000).genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
    physics.injectGenome(MetalSceneConverter::toBuffers(injected), std::array<UInt, 1>{0});
    auto after = physics.getCellStates();
    ASSERT_EQ(before.size(), after.size());
    EXPECT_EQ(0, std::memcmp(before.data(), after.data(), before.size() * sizeof(CellStateData)));
    EXPECT_EQ(ids, physics.getEnergyIds());
    EXPECT_EQ(9000, physics.getCreatureStates().at(0).genomeId);
    EXPECT_NO_THROW(physics.step());
}

TEST(MetalEditingTests, streamedRestoreKeepsCrossBatchTopologyAndLiveCellMetadata)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(123, {512, 512}, editingParameters());
    ContentDesc scene;
    auto genome = GenomeDesc().id(9001).genes({GeneDesc().nodes({NodeDesc()})});
    scene._genomes.push_back(genome);
    scene._creatures.push_back(CreatureDesc().id(9000).genomeId(9001).numCells(2));
    for (uint64_t i = 0; i < 2053; ++i)
    {
        scene._objects.push_back(ObjectDesc().id(i + 1).pos({float(i % 100) * 2 + 200, float(i / 100) * 2 + 200}).type(SolidDesc().energy(10)));
    }
    scene._objects.at(1023)._type = CellDesc().creatureId(9000).cellType(MemoryDesc());
    scene._objects.at(1024)._type = CellDesc().creatureId(9000).cellType(SensorDesc());
    scene.addConnection(1, 2053);
    scene.addConnection(1024, 1025);
    scene._energies = {EnergyDesc().id(8000).pos({450, 450}).energy(19), EnergyDesc().id(7000).pos({400, 400}).energy(17)};
    facade.setSimulationDataOwned(std::move(scene));
    auto expected = facade.getSimulationData();
    std::shared_ptr<ContentSnapshot> snapshot;
    facade.readContentSource([&](ContentSource const& source)
    {
        EXPECT_EQ(expected, source.readAll());
        snapshot = ContentSnapshot::create(source);
    });
    auto source = snapshot->readSource();
    ASSERT_EQ(2053, source->getNumObjects());
    facade.calcTimesteps(2);
    facade.setContentSource(*source);
    EXPECT_EQ(125, facade.getCurrentTimestep());
    EXPECT_EQ(expected, facade.getSimulationData());
    EXPECT_NO_THROW(facade.calcTimesteps(3));
    EXPECT_EQ(2053, facade.getSimulationData()._objects.size());
}

TEST(MetalEditingTests, streamedRestoreRejectsBadTopologyBeforeReplacingTheWorld)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(27, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    auto expected = facade.getSimulationData();
    auto invalid = expected;
    invalid._objects.at(0)._connections.at(0)._objectId = 999999;
    DescContentSource source(invalid);
    EXPECT_THROW(facade.setContentSource(source), std::invalid_argument);
    EXPECT_EQ(expected, facade.getSimulationData());
    EXPECT_EQ(27, facade.getCurrentTimestep());
    EXPECT_THROW(facade.readContentSource([](ContentSource const&) { throw std::runtime_error("Consumer failed"); }), std::runtime_error);
    EXPECT_EQ(expected, facade.getSimulationData());
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, streamedZeroIdGenomeCanBeSavedRestoredAndInspected)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {256, 256}, editingParameters());
    ContentDesc input;
    input._genomes.push_back(GenomeDesc().id(0).genes({GeneDesc().nodes({NodeDesc()})}));
    input._creatures.push_back(CreatureDesc().id(8).genomeId(0).numCells(1));
    input._objects.push_back(ObjectDesc().id(7).pos({200, 200}).type(CellDesc().creatureId(8)));
    facade.setSimulationData(input);
    std::shared_ptr<ContentSnapshot> snapshot;
    facade.readContentSource([&](ContentSource const& source) { snapshot = ContentSnapshot::create(source); });
    auto source = snapshot->readSource();
    facade.setContentSource(*source);
    auto data = facade.getSimulationData();
    ASSERT_EQ(1, data._objects.size());
    auto changed = data._objects.at(0);
    changed._color = 3;
    EXPECT_NO_THROW(facade.changeCell({changed, {}, {}}));
    EXPECT_EQ(3, facade.getSimulationData()._objects.at(0)._color);
}

TEST(MetalEditingTests, streamedRestoreRecoversThePreviousWorldAfterAnUploadFailure)
{
    class FailingSource final : public ContentSource
    {
    public:
        explicit FailingSource(ContentDesc const& value) : source(value) {}
        std::size_t getNumObjects() const override { return source.getNumObjects(); }
        std::size_t getNumEnergies() const override { return source.getNumEnergies(); }
        std::size_t getNumCreatures() const override { return source.getNumCreatures(); }
        std::size_t getNumGenomes() const override { return source.getNumGenomes(); }
        void forEachObject(std::function<void(ObjectDesc const&)> const& visitor) const override { source.forEachObject(visitor); }
        void forEachCreature(std::function<void(CreatureDesc const&)> const& visitor) const override { source.forEachCreature(visitor); }
        void forEachGenome(std::function<void(GenomeDesc const&)> const& visitor) const override { source.forEachGenome(visitor); }
        void forEachEnergy(std::function<void(EnergyDesc const&)> const& visitor) const override
        {
            if (++energyReads == 3)
            {
                throw std::runtime_error("Injected read failure during upload");
            }
            source.forEachEnergy(visitor);
        }
        DescContentSource source;
        mutable int energyReads = 0;
    };
    _SimulationFacadeImpl facade;
    facade.newSimulation(123, {128, 128}, editingParameters());
    facade.setSimulationData(editingScene());
    auto previous = facade.getSimulationData();
    auto changed = previous;
    changed._objects.at(0)._color = 4;
    FailingSource source(changed);
    EXPECT_THROW(facade.setContentSource(source), std::runtime_error);
    EXPECT_EQ(previous, facade.getSimulationData());
    EXPECT_EQ(123, facade.getCurrentTimestep());
    EXPECT_NO_THROW(facade.calcTimesteps(2));
}

TEST(MetalEditingTests, incrementalEditsPreserveOtherSensorsCachedDetectionTags)
{
    using namespace AlienMetal;
    ContentDesc input;
    input.addCreature({ObjectDesc().id(1).pos({30, 30}), ObjectDesc().id(2).pos({31, 30})});
    input.addCreature({ObjectDesc().id(3).pos({34, 30})});
    for (auto& creature : input._creatures)
    {
        creature._numCells = 30;
    }
    for (int i = 0; i < 2; ++i)
    {
        input._objects.at(i).getCellRef()._frontAngle = 0;
        input._objects.at(i).getCellRef()._cellType = SensorDesc().autoTrigger(true).tagForAttackers(true).maxRange(40);
    }
    auto config = MetalPhysicsSettingsConverter::convert({128, 128}, editingParameters());
    config.forceCellFunctionExecution = true;
    MetalPhysics physics(config);
    physics.setScene(MetalSceneConverter::toBuffers(input));
    physics.step();
    auto before = physics.getSensorDetections();
    ASSERT_EQ(2 * SENSOR_TAG_LIMIT, before.size());
    ASSERT_TRUE(std::ranges::any_of(before, [](auto const& tag) { return tag.targetCreatureIndex != INVALID_INDEX; }));
    ContentDesc delta;
    delta.addCreature({ObjectDesc().id(100).pos({80, 80})});
    delta._objects.at(0).getCellRef()._cellType = SensorDesc().autoTrigger(true).tagForAttackers(true);
    physics.appendScene(MetalSceneConverter::toBuffers(delta));
    auto appended = physics.getSensorDetections();
    ASSERT_EQ(3 * SENSOR_TAG_LIMIT, appended.size());
    EXPECT_EQ(0, std::memcmp(before.data(), appended.data(), before.size() * sizeof(SensorDetectionData)));
    ContentDesc replacement;
    replacement._objects.push_back(ObjectDesc().id(1).pos({30, 30}).type(SolidDesc().energy(10)));
    physics.patchObject(1, MetalSceneConverter::toBuffers(replacement));
    auto after = physics.getSensorDetections();
    ASSERT_EQ(2 * SENSOR_TAG_LIMIT, after.size());
    EXPECT_EQ(0, std::memcmp(before.data() + SENSOR_TAG_LIMIT, after.data(), SENSOR_TAG_LIMIT * sizeof(SensorDetectionData)));
    EXPECT_NO_THROW(physics.step());
}

TEST(MetalEditingTests, incrementalCreationRejectsIdsAlreadyUsedByTheOtherEntityKind)
{
    using namespace AlienMetal;
    MetalPhysics physics(MetalPhysicsSettingsConverter::convert({128, 128}, editingParameters()));
    auto input = editingScene();
    physics.setScene(MetalSceneConverter::toBuffers(input));
    ContentDesc object;
    object._objects.push_back(ObjectDesc().id(4).pos({50, 50}).type(SolidDesc()));
    EXPECT_THROW(physics.appendScene(MetalSceneConverter::toBuffers(object)), std::invalid_argument);
    ContentDesc energy;
    energy._energies.push_back(EnergyDesc().id(1).pos({60, 60}).energy(10));
    EXPECT_THROW(physics.appendScene(MetalSceneConverter::toBuffers(energy)), std::invalid_argument);
    EXPECT_EQ(3, physics.getSceneView().particles.size());
    EXPECT_EQ(1, physics.getSceneView().energies.size());
    EXPECT_NO_THROW(physics.step());
}
