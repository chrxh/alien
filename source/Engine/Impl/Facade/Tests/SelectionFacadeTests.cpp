#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <thread>

#include <gtest/gtest.h>

#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/InspectedEntityIds.h>
#include <Engine/Interface/SimulationSelection.h>
#include <Engine/Impl/SimulationFacadeImpl.h>

namespace
{
    void open(_SimulationFacadeImpl& facade, bool borderless = false)
    {
        SimulationParameters parameters;
        parameters.friction.baseValue = 0;
        parameters.borderlessRendering.value = borderless;
        parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        facade.newSimulation(0, {100, 100}, parameters);
    }

    ContentDesc scene()
    {
        auto result =
            ContentDesc().addCreature({ObjectDesc().id(10).pos({2, 20}), ObjectDesc().id(11).pos({3, 20})}).addCreature({ObjectDesc().id(20).pos({4, 20})});
        result._objects.push_back(ObjectDesc().id(30).pos({1, 20}).type(SolidDesc()));
        result._objects.push_back(ObjectDesc().id(40).pos({60, 60}).type(FluidDesc()));
        result._objects.push_back(ObjectDesc().id(50).pos({70, 70}).type(FreeCellDesc()));
        result._energies = {EnergyDesc().id(101).pos({2, 20}).energy(5), EnergyDesc().id(102).pos({90, 90}).energy(7)};
        result.addConnection(10, 11).addConnection(11, 20).addConnection(10, 30);
        return result;
    }

    ContentDesc sorted(ContentDesc value)
    {
        std::ranges::sort(value._objects, {}, &ObjectDesc::_id);
        std::ranges::sort(value._energies, {}, &EnergyDesc::_id);
        std::ranges::sort(value._creatures, {}, &CreatureDesc::_id);
        std::ranges::sort(value._genomes, {}, &GenomeDesc::_id);
        return value;
    }

    void compare(SelectionShallowData const& expected, SelectionShallowData const& actual)
    {
        EXPECT_EQ(expected.numObjects, actual.numObjects);
        EXPECT_EQ(expected.numCreatures, actual.numCreatures);
        EXPECT_EQ(expected.numClusterCells, actual.numClusterCells);
        EXPECT_EQ(expected.numEnergyParticles, actual.numEnergyParticles);
        auto values = [](auto const& v)
        {
            return std::array{
                v.centerPosX,
                v.centerPosY,
                v.centerVelX,
                v.centerVelY,
                v.clusterCenterPosX,
                v.clusterCenterPosY,
                v.clusterCenterVelX,
                v.clusterCenterVelY,
                v.minPosX,
                v.minPosY,
                v.maxPosX,
                v.maxPosY,
                v.clusterMinPosX,
                v.clusterMinPosY,
                v.clusterMaxPosX,
                v.clusterMaxPosY};
        };
        auto a = values(expected);
        auto b = values(actual);
        for (size_t i = 0; i < a.size(); ++i)
        {
            EXPECT_NEAR(a.at(i), b.at(i), 0.001f) << "selection field " << i;
        }
    }

    void compare(_SimulationFacadeImpl& facade, SimulationSelection const& selection, ContentDesc const& content, bool borderless = false)
    {
        compare(selection.getShallowData(content, {100, 100}, borderless), facade.getSelectionShallowData());
        for (bool clusters : {false, true})
        {
            EXPECT_EQ(sorted(selection.getSelectedData(content, clusters)), sorted(facade.getSelectedSimulationData(clusters)));
        }
        auto buffers = _HostGeometryBuffers::create();
        facade.tryCopyBuffersFromCudaToRenderer(buffers, {.visibleWorldRect = {{0, 0}, {100, 100}}});
        auto direct = selection.getSelectedData(content, false);
        EXPECT_EQ(direct._objects.size() + direct._energies.size(), buffers->getSelectedObjectData().size());
    }
}

TEST(SelectionFacadeTests, PointSwitchAndToggleMatchBackendIncludingWrappedHits)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = scene();
    facade.setSimulationData(content);
    SimulationSelection selection;
    auto change = [&](RealVector2D position, float radius, bool toggle)
    {
        if (toggle)
        {
            selection.swapSelection(content, {100, 100}, position, radius);
            facade.swapSelection(position, radius);
        }
        else
        {
            selection.switchSelection(content, {100, 100}, position, radius);
            facade.switchSelection(position, radius);
        }
        compare(facade, selection, content);
    };
    change({2, 20}, 0.25f, false);
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    EXPECT_EQ(1, facade.getSelectionShallowData().numCreatures);
    EXPECT_EQ(4, facade.getSelectionShallowData().numClusterCells);
    EXPECT_EQ(1, facade.getSelectionShallowData().numEnergyParticles);
    change({2, 20}, 0.25f, false);
    change({3, 20}, 0.25f, true);
    EXPECT_EQ(2, facade.getSelectionShallowData().numObjects);
    change({2, 20}, 0.25f, true);
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    EXPECT_EQ(0, facade.getSelectionShallowData().numEnergyParticles);
    change({99.5f, 20}, 1.6f, false);
    EXPECT_EQ(1, facade.getSelectionShallowData().numObjects);
    change({3.5f, 20}, 0.5f, false);
    EXPECT_EQ(0, facade.getSelectionShallowData().numObjects);
    change({60, 60}, 0.25f, true);
    change({90, 90}, 0.25f, true);
    selection.clear();
    facade.removeSelection();
    compare(facade, selection, content);
}

TEST(SelectionFacadeTests, AreaSelectionMatchesWrappedReversedAndDegenerateRectangles)
{
    for (bool borderless : {false, true})
    {
        _SimulationFacadeImpl facade;
        open(facade, borderless);
        auto content = scene();
        facade.setSimulationData(content);
        SimulationSelection selection;
        for (auto const& rectangle :
             {RealRect{{95, 19}, {5, 21}},
              RealRect{{0, 0}, {100, 100}},
              RealRect{{70, 70}, {1, 20}},
              RealRect{{2, 20}, {2, 20}},
              RealRect{{-5, 19}, {5, 21}},
              RealRect{{-100, -100}, {200, 200}}})
        {
            selection.setSelection(content, {100, 100}, rectangle.topLeft, rectangle.bottomRight);
            facade.setSelection(rectangle.topLeft, rectangle.bottomRight);
            compare(facade, selection, content, borderless);
        }
    }
}

TEST(SelectionFacadeTests, LongPeriodicNetworksRetainConnectedBounds)
{
    _SimulationFacadeImpl facade;
    open(facade);
    ContentDesc content;
    for (int i = 0; i < 120; ++i)
    {
        content._objects.push_back(ObjectDesc().id(1001 + i).pos({std::fmod(float(i), 100.0f), 20 + i * 0.5f}).type(SolidDesc()));
        if (i > 0)
        {
            content.addConnection(1000 + i, 1001 + i);
        }
    }
    facade.setSimulationData(content);
    SimulationSelection selection;
    selection.setSelection(content, {100, 100}, {0, 10}, {99.9f, 90});
    facade.setSelection({0, 10}, {99.9f, 90});
    compare(facade, selection, content);
    auto data = facade.getSelectionShallowData();
    EXPECT_NEAR(119, data.maxPosX - data.minPosX, 0.001f);
    EXPECT_NEAR(59.5f, data.maxPosY - data.minPosY, 0.001f);
}

TEST(SelectionFacadeTests, InspectionIncludesOnlyRequestedObjectsAndImmediateNeighbors)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = scene();
    facade.setSimulationData(content);
    for (auto const& ids :
         {std::vector<uint64_t>{10},
          std::vector<uint64_t>{11},
          std::vector<uint64_t>{101},
          std::vector<uint64_t>{10, 40, 101},
          std::vector<uint64_t>{10, 10},
          std::vector<uint64_t>{},
          std::vector<uint64_t>{9999},
          std::vector<uint64_t>{10, Const::MaxInspectedObjects_Break, 40},
          std::vector<uint64_t>(Const::MaxInspectedObjects, 10),
          std::vector<uint64_t>(Const::MaxInspectedObjects + 1, 10)})
    {
        EXPECT_EQ(sorted(SimulationSelection::getInspectedData(content, ids)), sorted(facade.getInspectedSimulationData(ids)));
    }
    auto inspected = facade.getInspectedSimulationData({10});
    EXPECT_EQ(3, inspected._objects.size());
    EXPECT_EQ(1, inspected._creatures.size());
    EXPECT_FALSE(inspected.hasConnection(11, 20));
    auto selected = facade.getInspectedSimulationData({11});
    EXPECT_EQ(2, selected._creatures.size());
    EXPECT_TRUE(selected.hasConnection(11, 20));
    EXPECT_EQ(ContentDesc{}, facade.getInspectedSimulationData({}));
}

TEST(SelectionFacadeTests, SelectionAndInspectionLeaveTheLiveSceneClockAndPreviewAlone)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = scene();
    facade.setSimulationData(content);
    auto before = facade.getSimulationData();
    auto settings = facade.getSimulationParameters();
    facade.setPreviewData(ContentDesc().objects({ObjectDesc().id(501).pos({5, 5}).type(SolidDesc())}));
    facade.calcTimestepsForPreview(3, false);
    auto preview = facade.getPreviewData();
    facade.setSelection({1.5f, 19}, {3.5f, 21});
    auto selection = facade.getSelectionShallowData();
    for (int i = 0; i < 4; ++i)
    {
        facade.getSelectedSimulationData(i % 2 == 0);
        facade.getInspectedSimulationData({10, 101});
        facade.updateSelection();
    }
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_EQ(settings, facade.getSimulationParameters());
    EXPECT_EQ(0, facade.getCurrentTimestep());
    EXPECT_EQ(3, facade.getCurrentTimestepForPreview());
    EXPECT_EQ(preview, facade.getPreviewData());
    compare(selection, facade.getSelectionShallowData());
    facade.setSimulationData(content);
    EXPECT_EQ(0, facade.getSelectionShallowData().numObjects);
    facade.setSelection({0, 0}, {100, 100});
    facade.clear();
    EXPECT_EQ(SelectionShallowData{}, facade.getSelectionShallowData());
    EXPECT_EQ(preview, facade.getPreviewData());
}

TEST(SelectionFacadeTests, ZeroObjectCreatureAndGenomeIdsRemainSelectableAndInspectable)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(0).pos({20, 20}), ObjectDesc().id(1).pos({21, 20})},
        CreatureDesc().id(0),
        GenomeDesc().id(0).genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
    content.addConnection(0, 1);
    facade.setSimulationData(content);
    facade.switchSelection({20, 20}, 0.25f);
    auto selected = facade.getSelectedSimulationData(true);
    ASSERT_EQ(2, selected._objects.size());
    ASSERT_EQ(1, selected._creatures.size());
    ASSERT_EQ(1, selected._genomes.size());
    EXPECT_EQ(0, selected._creatures.at(0)._id);
    EXPECT_EQ(0, selected._genomes.at(0)._id);
    EXPECT_EQ(1, facade.getSelectionShallowData().numCreatures);
    EXPECT_EQ(sorted(selected), sorted(facade.getInspectedSimulationData({0})));
    facade.calcTimesteps(1);
    EXPECT_EQ(2, facade.getSelectedSimulationData(true)._objects.size());
    EXPECT_EQ(0, facade.getInspectedSimulationData({0}).getObjectRef(0)._id);
}

TEST(SelectionFacadeTests, QueriesRemainUsableDuringBackgroundSimulation)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = ContentDesc().objects(
        {ObjectDesc().id(1).pos({20, 20}).vel({0.1f, 0}).type(SolidDesc()), ObjectDesc().id(2).pos({21, 20}).vel({0.1f, 0}).type(SolidDesc())});
    content.addConnection(1, 2);
    facade.setSimulationData(content);
    facade.setSelection({0, 0}, {100, 100});
    facade.setSyncSimulationWithRendering(false);
    facade.setTpsRestriction(60);
    facade.runSimulation();
    for (int i = 0; i < 20; ++i)
    {
        EXPECT_EQ(2, facade.getSelectionShallowData().numObjects);
        EXPECT_EQ(2, facade.getSelectedSimulationData(true)._objects.size());
        EXPECT_EQ(2, facade.getInspectedSimulationData({1})._objects.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    facade.pauseSimulation();
    EXPECT_GT(facade.getCurrentTimestep(), 0);
    EXPECT_EQ(2, facade.getSelectionShallowData().numClusterCells);
}
