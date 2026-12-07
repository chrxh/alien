#include <algorithm>
#include <array>
#include <chrono>
#include <thread>
#include <tuple>

#include <gtest/gtest.h>

#include <Data/Descs.h>
#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/SimulationGeometryExtractor.h>
#include <Engine/Impl/SimulationFacadeImpl.h>

namespace
{
    SettingsForSimulation settings()
    {
        SettingsForSimulation result{};
        result.worldSizeX = 128;
        result.worldSizeY = 128;
        result.simulationParameters.friction.baseValue = 0;
        result.simulationParameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        return result;
    }

    ContentDesc scene()
    {
        auto result = ContentDesc().addCreature({
            ObjectDesc().id(101).pos({20, 20}).color(1).type(
                CellDesc().usableEnergy(160).rawEnergy(20).neuralActivity(NeuralActivityDesc().signals({1, 0, 0, 0, 0, 0, 0, 0}))),
            ObjectDesc().id(102).pos({21, 20}).color(2).type(CellDesc().usableEnergy(220)),
            ObjectDesc().id(103).pos({20.5f, 21}).color(3).type(CellDesc().usableEnergy(60)),
        });
        result._creatures.at(0)._lineageId = 772;
        result.addConnection(101, 102).addConnection(102, 103).addConnection(103, 101);
        result._objects.push_back(ObjectDesc().id(104).pos({50.5f, 25.25f}).vel({0.3f, -0.2f}).color(4).type(FluidDesc().energy(80).glow(0.7f)));
        result._objects.push_back(ObjectDesc().id(105).pos({70, 70}).color(5).type(FreeCellDesc().energy(170)));
        result._objects.push_back(ObjectDesc().id(106).pos({90, 90}).color(6).type(SolidDesc().energy(140)));
        result._energies.push_back(EnergyDesc().id(201).pos({30, 30}).vel({-0.2f, 0.1f}).energy(350));
        return result;
    }

    template <typename T, typename Convert>
    auto rows(std::vector<T> const& source, Convert convert)
    {
        std::vector<decltype(convert(source.front()))> result;
        for (auto const& value : source)
        {
            result.emplace_back(convert(value));
        }
        std::ranges::sort(result);
        return result;
    }

    template <typename T, typename Convert>
    void compare(std::vector<T> const& expected, std::vector<T> const& actual, Convert convert)
    {
        auto first = rows(expected, convert);
        auto second = rows(actual, convert);
        ASSERT_EQ(first.size(), second.size());
        for (size_t i = 0; i < first.size(); ++i)
        {
            for (size_t channel = 0; channel < first.at(i).size(); ++channel)
            {
                auto value = first.at(i).at(channel);
                EXPECT_NEAR(value, second.at(i).at(channel), 0.00002f + std::abs(value) * 0.000001f) << "row " << i << ", channel " << channel;
            }
        }
    }

    void compareGeometry(GeometryBuffers const& expected, GeometryBuffers const& actual)
    {
        compare(
            expected->getCellData(),
            actual->getCellData(),
            [](auto const& v)
            { return std::array{v.pos[0], v.pos[1], v.pos[2], v.color[0], v.color[1], v.color[2], float(v.state), v.highlightIntensity, v.activity}; });
        compare(
            expected->getFluidParticleData(),
            actual->getFluidParticleData(),
            [](auto const& v) { return std::array{v.pos[0], v.pos[1], v.pos[2], v.color[0], v.color[1], v.color[2], v.glow, v.vel[0], v.vel[1]}; });
        compare(
            expected->getLocationData(),
            actual->getLocationData(),
            [](auto const& v)
            {
                return std::array{
                    v.pos[0],
                    v.pos[1],
                    v.color[0],
                    v.color[1],
                    v.color[2],
                    float(v.shapeType),
                    v.dimension1,
                    v.dimension2,
                    v.fadeoutRadius,
                    v.opacity,
                    float(v.fieldType),
                    v.fieldParam1,
                    v.fieldParam2,
                    float(v.colored)};
            });
        compare(expected->getSelectedObjectData(), actual->getSelectedObjectData(), [](auto const& v) { return std::array{v.pos[0], v.pos[1]}; });
        compare(
            expected->getSelectedConnectionData(),
            actual->getSelectedConnectionData(),
            [](auto const& v)
            { return std::array{v.pos[0], v.pos[1], v.color[0], v.color[1], v.color[2], v.connectionWeightToObject1, v.connectionWeightToObject2}; });
        compare(
            expected->getAttackEventData(),
            actual->getAttackEventData(),
            [](auto const& v) { return std::array{v.pos[0], v.pos[1], v.color[0], v.color[1], v.color[2]}; });
        compare(
            expected->getDetonationEventData(),
            actual->getDetonationEventData(),
            [](auto const& v) { return std::array{float(v.objectId), v.pos[0], v.pos[1], v.radius}; });
        auto firstShadows = expected->getShadowGridData();
        auto secondShadows = actual->getShadowGridData();
        ASSERT_EQ(firstShadows.size(), secondShadows.size());
        for (size_t i = 0; i < firstShadows.size(); ++i)
        {
            auto const& a = firstShadows.at(i);
            auto const& b = secondShadows.at(i);
            EXPECT_NEAR(a.numFluids, b.numFluids, 1);
            EXPECT_NEAR(a.tissueArea, b.tissueArea, 1);
            EXPECT_NEAR(a.solidArea, b.solidArea, 1);
            for (size_t channel = 0; channel < 3; ++channel)
            {
                EXPECT_NEAR(a.tissueHueArea[channel], b.tissueHueArea[channel], 1);
            }
        }
        auto primitives = [](GeometryBuffers const& buffers, bool triangles)
        {
            auto vertices = buffers->getCellData();
            auto indices = triangles ? buffers->getTriangleIndices() : buffers->getLineIndices();
            std::vector<std::vector<std::array<float, 3>>> result;
            size_t count = triangles ? 3 : 2;
            for (size_t offset = 0; offset < indices.size(); offset += count)
            {
                std::vector<std::array<float, 3>> primitive;
                for (size_t j = 0; j < count; ++j)
                {
                    auto const& v = vertices.at(indices.at(offset + j));
                    primitive.push_back({v.pos[0], v.pos[1], v.pos[2]});
                }
                std::rotate(primitive.begin(), std::ranges::min_element(primitive), primitive.end());
                result.emplace_back(std::move(primitive));
            }
            std::ranges::sort(result);
            return result;
        };
        for (bool triangles : {false, true})
        {
            auto a = primitives(expected, triangles);
            auto b = primitives(actual, triangles);
            ASSERT_EQ(a.size(), b.size());
            for (size_t i = 0; i < a.size(); ++i)
            {
                for (size_t j = 0; j < a.at(i).size(); ++j)
                {
                    for (size_t c = 0; c < 3; ++c)
                    {
                        EXPECT_NEAR(a.at(i).at(j).at(c), b.at(i).at(j).at(c), 0.00002f);
                    }
                }
            }
        }
    }

    void compareWithBackend(ContentDesc const& content, SettingsForSimulation const& config, GeometryRequest const& request, uint64_t timestep = 0)
    {
        _SimulationFacadeImpl facade;
        facade.newSimulation(timestep, {config.worldSizeX, config.worldSizeY}, config.simulationParameters);
        facade.setSimulationData(content);
        auto actual = _HostGeometryBuffers::create();
        auto expected = _HostGeometryBuffers::create();
        SimulationGeometryExtractor extractor;
        extractor.reset(content);
        extractor.copy(expected, content, config, timestep, request);
        auto before = facade.getSimulationData();
        facade.tryCopyBuffersFromCudaToRenderer(actual, request);
        compareGeometry(expected, actual);
        EXPECT_EQ(before, facade.getSimulationData());
        EXPECT_EQ(timestep, facade.getCurrentTimestep());
    }
}

TEST(GeometryTransferTests, MatchesBackendColorsEnergyGeometryAndShadows)
{
    for (auto mode : {CellColoring_Customization, CellColoring_None, CellColoring_Lineage, CellColoring_Creature, CellColoring_LineageAndCustomization})
    {
        auto config = settings();
        config.simulationParameters.objectColoring.value = ColorVector<CellColoring>::uniform(mode);
        compareWithBackend(scene(), config, {.visibleWorldRect = {{10, 10}, {40, 40}}, .shadowGrid = {{0, 0}, 2, {64, 64}}});
        compareWithBackend(scene(), config, {.visibleWorldRect = {{0, 0}, {128, 128}}});
    }
}

TEST(GeometryTransferTests, MatchesBackendPeriodicCoordinates)
{
    auto config = settings();
    config.simulationParameters.borderlessRendering.value = true;
    compareWithBackend(scene(), config, {.visibleWorldRect = {{135, 135}, {175, 175}}, .shadowGrid = {{100, 100}, 2, {70, 70}}});
}

TEST(GeometryTransferTests, MatchesBackendSmoothedSolidOutlines)
{
    ContentDesc content;
    for (int i = 0; i < 5; ++i)
    {
        content._objects.push_back(ObjectDesc().id(i + 1).pos({100.0f + i, 100}).type(SolidDesc()));
    }
    for (int i = 0; i < 4; ++i)
    {
        content._objects.push_back(ObjectDesc().id(i + 6).pos({100.5f + i, 100.0f - 0.866f}).type(SolidDesc()));
    }
    content._objects.push_back(ObjectDesc().id(10).pos({102, 100.0f - 2 * 0.866f}).type(SolidDesc()));
    for (auto const& [a, b] : std::vector<std::pair<uint64_t, uint64_t>>{
             {1, 2}, {2, 3}, {3, 4}, {4, 5}, {6, 7}, {7, 8}, {8, 9}, {6, 1}, {6, 2}, {7, 2}, {7, 3}, {8, 3}, {8, 4}, {9, 4}, {9, 5}, {10, 7}, {10, 8}})
    {
        content.addConnection(a, b);
    }
    compareWithBackend(content, settings(), {.visibleWorldRect = {{90, 90}, {110, 110}}});
}

TEST(GeometryTransferTests, MatchesBackendLayersSourcesAndEvents)
{
    auto config = settings();
    auto& p = config.simulationParameters;
    p.numLayers = 2;
    p.backgroundColor.layerValues[0] = {{0.1f, 0.2f, 0.3f}, true};
    p.layerPosition.layerValues[0] = {30, 40};
    p.layerCoreRadius.layerValues[0] = 5;
    p.layerOpacity.layerValues[0] = 0.7f;
    p.layerPosition.layerValues[1] = {70, 80};
    p.layerShape.layerValues[1] = 1;
    p.layerCoreRect.layerValues[1] = {12, 7};
    p.layerForceFieldType.layerValues[1] = {ForceField_PerlinNoise, true};
    p.layerPerlinNoiseForceFieldSpatialSize.layerValues[1] = 20;
    p.layerPerlinNoiseForceFieldTemporalSize.layerValues[1] = 13;
    p.numSources = 2;
    for (int i = 0; i < 2; ++i)
    {
        p.sourceShowRadiationCenter.sourceValues[i] = true;
        p.sourcePosition.sourceValues[i] = {float(20 + i * 20), 50};
        p.sourceCircularRadius.sourceValues[i] = 4;
        p.sourceShapeType.sourceValues[i] = i;
        p.sourceRectangularRect.sourceValues[i] = {5, 3};
    }
    auto content = scene();
    content._objects.at(0).getCellRef().event(CellEvent_Attacked).eventCounter(7).eventPos({18, 19}).highlightIntensity(180);
    content._objects.at(1).getCellRef().event(CellEvent_Detonation).eventCounter(9);
    compareWithBackend(content, config, {.visibleWorldRect = {{0, 0}, {128, 128}}}, 17);
}

TEST(GeometryTransferTests, SelectionAndFreeCellEventsUseRuntimeState)
{
    auto content = scene();
    std::unordered_map<uint64_t, GeometryObjectState> states;
    states.emplace(101, GeometryObjectState{.selected = 1});
    states.emplace(102, GeometryObjectState{.selected = 2});
    states.emplace(105, GeometryObjectState{.event = CellEvent_Attacked, .eventCounter = 3, .eventPosition = {69, 70}});
    states.emplace(201, GeometryObjectState{.selected = 1});
    auto buffers = _HostGeometryBuffers::create();
    SimulationGeometryExtractor extractor;
    extractor.reset(content);
    extractor.copy(buffers, content, settings(), 0, {.visibleWorldRect = {{0, 0}, {128, 128}}}, states);
    EXPECT_EQ(2, buffers->getSelectedObjectData().size());
    EXPECT_EQ(6, buffers->getSelectedConnectionData().size());
    ASSERT_EQ(2, buffers->getAttackEventData().size());
    EXPECT_FLOAT_EQ(69, buffers->getAttackEventData().at(0).pos[0]);
    auto fluids = buffers->getFluidParticleData();
    auto energy = std::ranges::find_if(fluids, [](auto const& v) { return v.pos[2] == 0; });
    ASSERT_NE(energy, fluids.end());
    EXPECT_FLOAT_EQ(5.5f, energy->color[2]);
}

TEST(GeometryTransferTests, RenderSynchronizationAdvancesOnlyAfterTransfers)
{
    _SimulationFacadeImpl facade;
    auto config = settings();
    facade.newSimulation(0, {128, 128}, config.simulationParameters);
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).vel({0.1f, 0}).type(SolidDesc())}));
    facade.setSyncSimulationWithRendering(true);
    facade.setSyncSimulationWithRenderingRatio(0);
    facade.runSimulation();
    auto buffers = _HostGeometryBuffers::create();
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    facade.tryCopyBuffersFromCudaToRenderer(buffers, request);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(0, facade.getCurrentTimestep());
    facade.setSyncSimulationWithRenderingRatio(3);
    facade.tryCopyBuffersFromCudaToRenderer(buffers, request);
    EXPECT_EQ(3, facade.getCurrentTimestep());
    EXPECT_FLOAT_EQ(20, buffers->getCellData().at(0).pos[0]);
    facade.tryCopyBuffersFromCudaToRenderer(buffers, request);
    EXPECT_EQ(6, facade.getCurrentTimestep());
    EXPECT_NEAR(20.3f, buffers->getCellData().at(0).pos[0], 0.0001f);
    facade.pauseSimulation();
    facade.tryCopyBuffersFromCudaToRenderer(buffers, request);
    EXPECT_EQ(6, facade.getCurrentTimestep());
    facade.setSyncSimulationWithRendering(false);
    facade.setTpsRestriction(60);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (facade.getCurrentTimestep() == 6 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    facade.pauseSimulation();
    EXPECT_GT(facade.getCurrentTimestep(), 6);
}

TEST(GeometryTransferTests, NewCellsStartActivityBeforeTheirFirstVisibleFrame)
{
    auto content = scene();
    SimulationGeometryExtractor extractor;
    extractor.reset();
    extractor.updateScene(content);
    auto buffers = _HostGeometryBuffers::create();
    content._objects.at(0).getCellRef().neuralActivity(NeuralActivityDesc().signals({2, 0, 0, 0, 0, 0, 0, 0}));
    extractor.updateScene(content);
    extractor.copy(buffers, content, settings(), 1, {.visibleWorldRect = {{0, 0}, {128, 128}}});
    auto values = buffers->getCellData();
    auto first = std::ranges::find_if(values, [](auto const& v) { return v.pos[0] == 20 && v.pos[1] == 20; });
    ASSERT_NE(first, values.end());
    EXPECT_GT(first->activity, 0.5f);
    EXPECT_LT(first->activity, 0.55f);
    extractor.updateScene({});
    extractor.updateScene(content);
    extractor.copy(buffers, content, settings(), 1, {.visibleWorldRect = {{0, 0}, {128, 128}}});
    values = buffers->getCellData();
    first = std::ranges::find_if(values, [](auto const& v) { return v.pos[0] == 20 && v.pos[1] == 20; });
    ASSERT_NE(first, values.end());
    EXPECT_FLOAT_EQ(1, first->activity);
}
