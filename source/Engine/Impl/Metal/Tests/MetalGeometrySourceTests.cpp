#include <array>
#include <cstddef>
#include <cstring>

#include <gtest/gtest.h>

#include <Engine/Interface/SimulationGeometryExtractor.h>
#include <Engine/Impl/Metal/MetalGeometrySource.h>
#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

using namespace AlienMetal;

namespace
{
    void expectGeometryEqual(GeometryBuffers const& expected, GeometryBuffers const& actual)
    {
        for (int type = 0; type < GeometryBufferType_Count; ++type)
        {
            SCOPED_TRACE(type);
            auto count = GeometryBufferLayout::getNumElements(expected->getNumObjects(), type);
            ASSERT_EQ(count, GeometryBufferLayout::getNumElements(actual->getNumObjects(), type));
            auto stride = GeometryBufferLayout::ElementSizes.at(type);
            std::vector<uint8_t> reference(count * stride);
            std::vector<uint8_t> result(count * stride);
            if (count == 0)
            {
                continue;
            }
            expected->download(type, reference.data(), reference.size());
            actual->download(type, result.data(), result.size());
            auto bytes = type == GeometryBufferType_DetonationEvents ? offsetof(DetonationEventVertexData, radius) + sizeof(float) : stride;
            for (size_t i = 0; i < count; ++i)
            {
                EXPECT_EQ(0, std::memcmp(reference.data() + i * stride, result.data() + i * stride, bytes)) << "element " << i;
            }
        }
    }

    ContentDesc richScene()
    {
        auto result = ContentDesc().addCreature(
            {ObjectDesc().id(1).pos({20, 20}).color(2).type(CellDesc()
                                                                .rawEnergy(13)
                                                                .usableEnergy(210)
                                                                .cellType(DepotDesc().storedUsableEnergy(29))
                                                                .constructor(ConstructorDesc().reservedEnergy(17))
                                                                .event(CellEvent_Attacked)
                                                                .eventCounter(8)
                                                                .eventPos({21, 20})
                                                                .highlightIntensity(134)
                                                                .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})
                                                                .neuralNetwork(NeuralNetDesc().connectionWeight(0, -0.75f))),
             ObjectDesc().id(2).pos({21, 20}).color(4).type(CellDesc()
                                                                .usableEnergy(117)
                                                                .cellType(DetonatorDesc())
                                                                .event(CellEvent_Detonation)
                                                                .eventCounter(3)
                                                                .neuralNetwork(NeuralNetDesc().connectionWeight(0, 0.25f)))},
            CreatureDesc().id(400).lineageId(-51),
            GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
        result.addConnection(1, 2);
        result._objects.push_back(ObjectDesc().id(1001).pos({30, 30}).vel({0.1f, -0.2f}).color(3).type(FluidDesc().energy(47).glow(0.7f)));
        result._objects.push_back(ObjectDesc().id(1002).pos({32, 30}).color(6).type(FluidDesc().energy(71).glow(-0.0f)));
        result._objects.push_back(ObjectDesc().id(1003).pos({10, 10}).color(8).type(FreeCellDesc().energy(93)));
        for (int i = 0; i < 4; ++i)
        {
            result._objects.push_back(ObjectDesc().id(1010 + i).pos({40.0f + float(i == 1 || i == 2), 40.0f + float(i >= 2)}).type(SolidDesc().energy(60)));
        }
        for (int i = 0; i < 4; ++i)
        {
            result.addConnection(1010 + i, 1010 + (i + 1) % 4);
        }
        result._energies = {EnergyDesc().id(2001).pos({35, 30}).vel({-0.1f, 0.2f}).energy(37)};
        return result;
    }

    void compareLiveScene(
        MetalPhysics const& physics,
        ContentDesc& content,
        SimulationGeometryExtractor& reference,
        SimulationGeometryExtractor& actual,
        SettingsForSimulation const& settings,
        GeometryRequest const& request,
        bool selected)
    {
        std::vector<uint64_t> energyOrder;
        for (auto const& energy : content._energies)
        {
            energyOrder.push_back(energy._id);
        }
        auto view = physics.getSceneView();
        auto energyIds = physics.getEnergyIds();
        content = MetalSceneConverter::updateOwnedScene(std::move(content), view, energyIds, true);
        SimulationSelection selection;
        if (selected)
        {
            selection.setSelection(content, {128, 128}, {0, 0}, {128, 128});
        }
        std::unordered_map<uint64_t, float> glow;
        std::unordered_map<uint64_t, GeometryObjectState> states;
        for (size_t i = 0; i < content._objects.size(); ++i)
        {
            auto const& object = content._objects.at(i);
            if (object.getObjectType() == ObjectType_Fluid)
            {
                glow.emplace(object._id, object.getFluidRef()._glow);
            }
            auto const& neural = view.neuralStates[i];
            states.emplace(
                object._id,
                GeometryObjectState{
                    selection.getObjectSelection(object._id),
                    CellEvent(neural.event),
                    uint8_t(neural.eventCounter),
                    {neural.eventPosition.x, neural.eventPosition.y},
                    uint8_t(neural.highlightIntensity),
                    neural.activity.signals[0]});
        }
        for (auto id : energyIds)
        {
            states.emplace(id, GeometryObjectState{.selected = selection.getEnergySelection(id)});
        }
        MetalGeometrySource source(view, energyIds, selection, glow, energyOrder);
        auto expected = _HostGeometryBuffers::create();
        auto result = _HostGeometryViewBuffers::create();
        reference.updateScene(content);
        reference.copy(expected, content, settings, physics.getTimestep(), request, states);
        actual.copySource(result, source, settings, physics.getTimestep(), request);
        expectGeometryEqual(expected, result);
    }
}

TEST(MetalGeometrySourceTests, BorrowedSnapshotsSurviveLaterExtractionResetAndExtractorDestruction)
{
    auto content = richScene();
    SettingsForSimulation settings{128, 128, {}, {}};
    settings.simulationParameters.numLayers = 1;
    settings.simulationParameters.backgroundColor.layerValues[0].enabled = true;
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}, .shadowGrid = {{0, 0}, 2, {64, 64}}};
    auto retained = _HostGeometryViewBuffers::create();
    auto expected = _HostGeometryBuffers::create();
    auto next = _HostGeometryViewBuffers::create();
    std::unordered_map<uint64_t, GeometryObjectState> states{
        {1, {.selected = 1, .event = CellEvent_Attacked, .eventCounter = 1, .eventPosition = {21, 20}}},
        {2, {.selected = 1, .event = CellEvent_Detonation, .eventCounter = 1}}};
    {
        SimulationGeometryExtractor extractor;
        extractor.copy(expected, content, settings, 0, request, states);
        extractor.copy(retained, content, settings, 0, request, states);
        expectGeometryEqual(expected, retained);
        for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
        {
            EXPECT_GT(GeometryBufferLayout::getNumElements(retained->getNumObjects(), type), 0) << type;
        }
        content._objects.at(0)._pos = {60, 60};
        extractor.copy(next, content, settings, 1, request, states);
        expectGeometryEqual(expected, retained);
        extractor.copy(next, {}, settings, 2, request);
        EXPECT_TRUE(next->getCellData().empty());
        EXPECT_TRUE(next->getAttackEventData().empty());
        expectGeometryEqual(expected, retained);
        extractor.reset();
        expectGeometryEqual(expected, retained);
    }
    expectGeometryEqual(expected, retained);
}

TEST(MetalGeometrySourceTests, LivePlanesPreserveAllGeometryAcrossColorsSelectionCameraAndSteps)
{
    auto content = richScene();
    PhysicsSettings physicsSettings;
    physicsSettings.worldWidth = 128;
    physicsSettings.worldHeight = 128;
    MetalPhysics physics(physicsSettings);
    physics.setScene(MetalSceneConverter::toBuffers(content));
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{15, 15}, {38, 38}}, .shadowGrid = {{0, 0}, 2, {64, 64}}};
    SimulationGeometryExtractor reference, actual;
    reference.reset(content);
    actual.reset(content);
    for (auto coloring : {CellColoring_None, CellColoring_Lineage, CellColoring_Creature, CellColoring_LineageAndCustomization, CellColoring_Customization})
    {
        settings.simulationParameters.objectColoring.value = ColorVector<CellColoring>::uniform(coloring);
        for (bool selected : {false, true})
        {
            compareLiveScene(physics, content, reference, actual, settings, request, selected);
        }
    }
    for (int i = 0; i < 20; ++i)
    {
        physics.step();
        settings.simulationParameters.borderlessRendering.value = (i % 2) != 0;
        request.visibleWorldRect = {{float(i - 5), float(i)}, {float(i + 45), float(i + 50)}};
        compareLiveScene(physics, content, reference, actual, settings, request, false);
    }
}

TEST(MetalGeometrySourceTests, NewCellsKeepTheSameGeometryAsReadback)
{
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({40, 40}).stiffness(0).type(
             CellDesc()
                 .usableEnergy(1000)
                 .constructor(ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt).provideEnergy(ProvideEnergy_Free))
                 .neuralActivity({1, 0, 0, 0, 0, 0, 0, 0})),
         ObjectDesc().id(2).pos({39, 40}).stiffness(0).type(CellDesc())},
        CreatureDesc().nextConstructionId(17),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc(), NodeDesc()}).connectionDistance(0.8f)}));
    content.addConnection(1, 2);
    PhysicsSettings physicsSettings;
    physicsSettings.worldWidth = 128;
    physicsSettings.worldHeight = 128;
    physicsSettings.enableAngularForces = false;
    physicsSettings.enableSameCreatureConstruction = true;
    MetalPhysics physics(physicsSettings);
    physics.setScene(MetalSceneConverter::toBuffers(content));
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    SimulationGeometryExtractor reference, actual;
    reference.reset(content);
    actual.reset(content);
    for (int i = 0; i < 24; ++i)
    {
        physics.step();
        compareLiveScene(physics, content, reference, actual, settings, request, i % 2 == 0);
    }
    EXPECT_GT(content._objects.size(), 2);
}

TEST(MetalGeometrySourceTests, RejectsMismatchedPlanesAndInvalidConnections)
{
    auto content = richScene();
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(MetalSceneConverter::toBuffers(content));
    auto view = physics.getSceneView();
    auto ids = physics.getEnergyIds();
    SimulationSelection selection;
    std::unordered_map<uint64_t, float> glow;
    std::vector<uint64_t> energyOrder = ids;
    auto invalid = view;
    invalid.properties = invalid.properties.first(1);
    EXPECT_THROW((MetalGeometrySource{invalid, ids, selection, glow, energyOrder}), std::logic_error);
    EXPECT_THROW((MetalGeometrySource{view, {}, selection, glow, energyOrder}), std::logic_error);
    auto particles = physics.getParticles();
    particles.at(0).connectionStart = INVALID_INDEX;
    invalid = view;
    invalid.particles = particles;
    MetalGeometrySource source(invalid, ids, selection, glow, energyOrder);
    EXPECT_THROW(source.getObject(0), std::logic_error);
    EXPECT_THROW(source.getConnectionTarget(0, 0), std::out_of_range);
    particles.at(0).connectionStart = 0;
    std::vector<Connection> connections(view.connections.begin(), view.connections.end());
    connections.at(0).particleIndex = UInt(particles.size());
    invalid.connections = connections;
    MetalGeometrySource invalidTarget(invalid, ids, selection, glow, energyOrder);
    SimulationGeometryExtractor extractor;
    auto buffers = _HostGeometryBuffers::create();
    EXPECT_THROW(
        extractor.copySource(buffers, invalidTarget, (SettingsForSimulation{128, 128, {}, {}}), 0, (GeometryRequest{.visibleWorldRect = {{0, 0}, {128, 128}}})),
        std::invalid_argument);
}

TEST(MetalGeometrySourceTests, EnergyCompactionPreservesSurvivorOrderAndAppendsBirths)
{
    std::array<EnergyParticle, 3> energies{};
    std::vector<uint64_t> ids{1, 2, 3};
    std::vector<uint64_t> order{3, 1};
    SimulationSelection selection;
    std::unordered_map<uint64_t, float> glow;
    SceneView view{.energies = energies};
    MetalGeometrySource first(view, ids, selection, glow, order);
    EXPECT_EQ((std::vector<uint64_t>{3, 1, 2}), order);
    EXPECT_EQ(3, first.getEnergy(0).id);
    EXPECT_EQ(1, first.getEnergy(1).id);
    EXPECT_EQ(2, first.getEnergy(2).id);
    ids = {4, 2, 1};
    MetalGeometrySource second(view, ids, selection, glow, order);
    EXPECT_EQ((std::vector<uint64_t>{1, 2, 4}), order);
    EXPECT_EQ(1, second.getEnergy(0).id);
    EXPECT_EQ(2, second.getEnergy(1).id);
    EXPECT_EQ(4, second.getEnergy(2).id);
}

namespace
{
    class CheckedConnectionSource : public MetalGeometrySource
    {
    public:
        using MetalGeometrySource::MetalGeometrySource;
        std::optional<GeometryIndexedConnectionStorage> getIndexedConnectionStorage() const override
        {
            if (!borrow)
            {
                return std::nullopt;
            }
            auto storage = MetalGeometrySource::getIndexedConnectionStorage();
            if (stride)
            {
                storage->stride = *stride;
            }
            if (truncate && !storage->data.empty())
            {
                storage->data = storage->data.first(storage->data.size() - 1);
            }
            return storage;
        }
        uint64_t getConnectionTarget(size_t object, size_t connection) const override
        {
            ++targetCalls;
            return MetalGeometrySource::getConnectionTarget(object, connection);
        }
        bool borrow = true;
        bool truncate = false;
        std::optional<size_t> stride;
        mutable size_t targetCalls = 0;
    };
}

TEST(MetalGeometrySourceTests, BorrowedConnectionRowsMatchFallbackAndDoNotEscapeSnapshots)
{
    auto content = richScene();
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(MetalSceneConverter::toBuffers(content));
    auto view = physics.getSceneView();
    auto particles = physics.getParticles();
    view.particles = particles;
    auto ids = physics.getEnergyIds();
    SimulationSelection selection;
    std::unordered_map<uint64_t, float> glow;
    std::vector<uint64_t> order;
    CheckedConnectionSource source(view, ids, selection, glow, order);
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}, .shadowGrid = {{0, 0}, 2, {64, 64}}};
    SimulationGeometryExtractor actual, fallback;
    auto retained = _HostGeometryViewBuffers::create();
    auto reference = _HostGeometryBuffers::create();
    actual.copySource(retained, source, settings, 0, request);
    EXPECT_EQ(0, source.targetCalls);
    source.borrow = false;
    fallback.copySource(reference, source, settings, 0, request);
    EXPECT_GT(source.targetCalls, 0);
    expectGeometryEqual(reference, retained);
    particles.at(0).connectionCount = 0;
    particles.at(1).connectionCount = 0;
    source.borrow = true;
    auto changed = _HostGeometryViewBuffers::create();
    actual.copySource(changed, source, settings, 1, request);
    EXPECT_LT(changed->getLineIndices().size(), retained->getLineIndices().size());
    expectGeometryEqual(reference, retained);
}

TEST(MetalGeometrySourceTests, RejectsMalformedBorrowedConnectionRecords)
{
    auto content = richScene();
    MetalPhysics physics(PhysicsSettings{});
    physics.setScene(MetalSceneConverter::toBuffers(content));
    auto ids = physics.getEnergyIds();
    SimulationSelection selection;
    std::unordered_map<uint64_t, float> glow;
    std::vector<uint64_t> order;
    CheckedConnectionSource source(physics.getSceneView(), ids, selection, glow, order);
    SimulationGeometryExtractor extractor;
    auto output = _HostGeometryBuffers::create();
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    for (auto stride : {size_t(0), size_t(3)})
    {
        source.stride = stride;
        EXPECT_THROW(extractor.copySource(output, source, settings, 0, request), std::invalid_argument);
    }
    source.stride.reset();
    source.truncate = true;
    EXPECT_THROW(extractor.copySource(output, source, settings, 0, request), std::invalid_argument);
    source.truncate = false;
    EXPECT_NO_THROW(extractor.copySource(output, source, settings, 0, request));
    EXPECT_EQ(0, source.targetCalls);
}

namespace
{
    class LargeGeometrySource : public GeometrySceneSource
    {
    public:
        explicit LargeGeometrySource(ObjectType type)
            : _type(type)
        {}
        size_t getNumObjects() const override { return 200000; }
        bool hasIndexedConnections() const override { return true; }
        GeometryObjectData getObject(size_t index) const override
        {
            return {.id = index + 1, .position = {float(index % 512) + 0.25f, float(index / 512) + 0.25f}, .energy = 50, .glow = 0.3f, .type = _type};
        }
        uint64_t getConnectionTarget(size_t, size_t) const override { throw std::out_of_range("No connections in the geometry fixture"); }
        size_t getNumEnergies() const override { return 0; }
        GeometryEnergyData getEnergy(size_t) const override { throw std::out_of_range("No energies in the geometry fixture"); }

    private:
        ObjectType _type;
    };

    uint64_t objectAllocation(GeometryBuffers const& buffers)
    {
        return dynamic_cast<_HostGeometryViewBuffers const&>(*buffers).getBorrowedMemory(GeometryBufferType_Objects).allocationSize;
    }
}

TEST(MetalGeometrySourceTests, TrimsUnusedCapacityWithoutChangingRetainedSnapshots)
{
    LargeGeometrySource source(ObjectType_Fluid);
    SettingsForSimulation settings{512, 512, {}, {}};
    GeometryRequest wide{.visibleWorldRect = {{0, 0}, {512, 512}}};
    GeometryRequest close{.visibleWorldRect = {{4, 4}, {8, 8}}};
    SimulationGeometryExtractor extractor, reference;
    auto expectedWide = _HostGeometryBuffers::create();
    auto expectedClose = _HostGeometryBuffers::create();
    auto current = _HostGeometryViewBuffers::create();
    auto retained = _HostGeometryViewBuffers::create();
    reference.copySource(expectedWide, source, settings, 0, wide);
    reference.copySource(expectedClose, source, settings, 0, close);
    extractor.copySource(current, source, settings, 0, wide);
    auto largeAllocation = objectAllocation(current);
    ASSERT_GT(largeAllocation, 4 * 1024 * 1024);
    extractor.copySource(retained, source, settings, 0, wide);
    for (int i = 0; i < 70; ++i)
    {
        extractor.copySource(current, source, settings, 0, close);
    }
    EXPECT_LT(objectAllocation(current), largeAllocation / 4);
    expectGeometryEqual(expectedClose, current);
    expectGeometryEqual(expectedWide, retained);
    extractor.copySource(current, source, settings, 0, wide);
    expectGeometryEqual(expectedWide, current);
    expectGeometryEqual(expectedWide, retained);
}

TEST(MetalGeometrySourceTests, KeepsCapacityWhenWideViewsReturnBeforeTheRetentionWindow)
{
    LargeGeometrySource source(ObjectType_Solid);
    SettingsForSimulation settings{512, 512, {}, {}};
    GeometryRequest wide{.visibleWorldRect = {{0, 0}, {512, 512}}};
    GeometryRequest close{.visibleWorldRect = {{4, 4}, {8, 8}}};
    SimulationGeometryExtractor extractor;
    auto output = _HostGeometryViewBuffers::create();
    extractor.copySource(output, source, settings, 0, wide);
    auto allocation = objectAllocation(output);
    ASSERT_GT(allocation, 4 * 1024 * 1024);
    for (int cycle = 0; cycle < 8; ++cycle)
    {
        extractor.copySource(output, source, settings, 0, wide);
        for (int i = 0; i < 10; ++i)
        {
            extractor.copySource(output, source, settings, 0, close);
            EXPECT_EQ(allocation, objectAllocation(output));
        }
    }
}
