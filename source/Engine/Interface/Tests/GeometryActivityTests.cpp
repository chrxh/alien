#include <gtest/gtest.h>

#include <Engine/Interface/SettingsForSimulation.h>
#include <Engine/Interface/SimulationGeometryExtractor.h>

class GeometryActivityTests : public ::testing::Test
{
protected:
    ContentDesc scene =
        ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20}).type(CellDesc().neuralActivity(NeuralActivityDesc().signals({2, 0, 0, 0, 0, 0, 0, 0})))});
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    SimulationGeometryExtractor extractor;
    GeometryBuffers buffers = _HostGeometryBuffers::create();

    float activity(uint64_t timestep)
    {
        extractor.copy(buffers, scene, settings, timestep, request);
        return buffers->getCellData().at(0).activity;
    }
};

TEST_F(GeometryActivityTests, SceneUpdatesPreserveHistoryAndForgetRemovedOrReplacedCells)
{
    extractor.reset(scene);
    EXPECT_FLOAT_EQ(1, activity(0));
    scene._objects.at(0).getCellRef()._neuralActivity._signals.at(0) = 0;
    extractor.updateScene(scene);
    EXPECT_GT(activity(1), 0);
    EXPECT_LT(activity(1), 1);

    extractor.updateScene({});
    extractor.updateScene(scene);
    EXPECT_FLOAT_EQ(0, activity(1));

    auto cell = scene._objects.at(0);
    scene._objects.at(0)._type = SolidDesc();
    extractor.updateScene(scene);
    cell.getCellRef()._neuralActivity._signals.at(0) = 2;
    scene._objects.at(0) = cell;
    extractor.updateScene(scene);
    EXPECT_FLOAT_EQ(1, activity(1));
}

TEST_F(GeometryActivityTests, GeometryCopiesRetainOffscreenHistoryAndForgetMissingCells)
{
    EXPECT_FLOAT_EQ(1, activity(0));
    scene._objects.at(0).getCellRef()._neuralActivity._signals.at(0) = 0;
    auto visible = request;
    request.visibleWorldRect = {{80, 80}, {100, 100}};
    extractor.copy(buffers, scene, settings, 1, request);
    EXPECT_TRUE(buffers->getCellData().empty());
    request = visible;
    EXPECT_GT(activity(2), 0);
    EXPECT_LT(activity(2), 1);

    extractor.copy(buffers, {}, settings, 2, request);
    EXPECT_TRUE(buffers->getCellData().empty());
    EXPECT_FLOAT_EQ(0, activity(2));
}

TEST_F(GeometryActivityTests, ReusedWorkspaceClearsAllGeometryAndRecoversAfterInvalidInput)
{
    scene._objects.push_back(ObjectDesc().id(2).pos({30, 30}).type(FluidDesc().energy(100)));
    scene._energies.push_back(EnergyDesc().id(3).pos({40, 40}).energy(100));
    request.shadowGrid = {{0, 0}, 32, {4, 4}};
    settings.simulationParameters.numLayers = 1;
    settings.simulationParameters.backgroundColor.layerValues[0].enabled = true;
    std::unordered_map<uint64_t, GeometryObjectState> states{
        {1, {.selected = 1, .event = CellEvent_Attacked, .eventCounter = 1, .eventPosition = {21, 21}}}, {2, {.selected = 1}}, {3, {.selected = 1}}};
    extractor.copy(buffers, scene, settings, 0, request, states);
    ASSERT_EQ(2, buffers->getFluidParticleData().size());
    EXPECT_EQ(0, buffers->getFluidParticleData().at(0).pos[2]);
    EXPECT_EQ(1, buffers->getFluidParticleData().at(1).pos[2]);
    EXPECT_EQ(3, buffers->getSelectedObjectData().size());
    EXPECT_EQ(2, buffers->getAttackEventData().size());
    EXPECT_FALSE(buffers->getLocationData().empty());
    EXPECT_EQ(16, buffers->getShadowGridData().size());

    auto invalid = scene;
    invalid._objects.push_back(invalid._objects.front());
    EXPECT_THROW(extractor.copy(buffers, invalid, settings, 0, request, states), std::invalid_argument);

    settings.simulationParameters.numLayers = 0;
    request.shadowGrid = {};
    extractor.copy(buffers, {}, settings, 1, request);
    auto counts = buffers->getNumObjects();
    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type) {
        EXPECT_EQ(0, GeometryBufferLayout::getNumElements(counts, type));
    }
    extractor.copy(buffers, scene, settings, 2, request);
    EXPECT_EQ(2, buffers->getCellData().size());
    EXPECT_EQ(2, buffers->getFluidParticleData().size());
    EXPECT_TRUE(buffers->getSelectedObjectData().empty());
    EXPECT_TRUE(buffers->getAttackEventData().empty());
    EXPECT_TRUE(buffers->getLocationData().empty());
    EXPECT_TRUE(buffers->getShadowGridData().empty());
}

TEST_F(GeometryActivityTests, CopiesAndMovesKeepIndependentActivityHistory)
{
    EXPECT_FLOAT_EQ(1, activity(0));
    scene._objects.at(0).getCellRef()._neuralActivity._signals.at(0) = 0;
    auto decayed = activity(1);
    auto copied = extractor;
    extractor.reset(scene);
    EXPECT_FLOAT_EQ(0, activity(1));
    copied.copy(buffers, scene, settings, 1, request);
    EXPECT_FLOAT_EQ(decayed, buffers->getCellData().at(0).activity);

    extractor = copied;
    copied.reset(scene);
    EXPECT_FLOAT_EQ(decayed, activity(1));
    auto moved = std::move(extractor);
    moved.copy(buffers, scene, settings, 1, request);
    EXPECT_FLOAT_EQ(decayed, buffers->getCellData().at(0).activity);
    extractor = std::move(moved);
    EXPECT_FLOAT_EQ(decayed, activity(1));
    extractor.reset(scene);
    EXPECT_FLOAT_EQ(0, activity(1));
}

TEST_F(GeometryActivityTests, VisiblePositionsRemainCorrectAcrossSourceIndexGapsAndEmptyViews)
{
    scene = {};
    for (int i = 0; i < 4; ++i)
    {
        scene._objects.push_back(ObjectDesc().id(i + 1).pos({20.0f + 25.0f * i, 50}).type(SolidDesc()));
    }
    for (auto const& [rect, expected] : std::vector<std::pair<RealRect, std::vector<float>>>{
             {{{0, 0}, {128, 128}}, {20, 45, 70, 95}},
             {{{40, 40}, {50, 60}}, {45}},
             {{{0, 40}, {50, 60}}, {20, 45}},
             {{{0, 0}, {5, 5}}, {}},
             {{{60, 40}, {100, 60}}, {70, 95}},
             {{{0, 0}, {128, 128}}, {20, 45, 70, 95}}})
    {
        request.visibleWorldRect = rect;
        extractor.copy(buffers, scene, settings, 0, request);
        auto vertices = buffers->getCellData();
        ASSERT_EQ(expected.size(), vertices.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            EXPECT_FLOAT_EQ(expected.at(i), vertices.at(i).pos[0]);
            EXPECT_FLOAT_EQ(50, vertices.at(i).pos[1]);
        }
    }
}
