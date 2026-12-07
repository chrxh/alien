#include <chrono>
#include <limits>
#include <thread>

#include <gtest/gtest.h>

#include <Data/GenomeDescEditService.h>
#include <Engine/Interface/PreviewSimulationSettings.h>
#include <Engine/Impl/SimulationFacadeImpl.h>

namespace
{
    void open(_SimulationFacadeImpl& facade)
    {
        SimulationParameters settings;
        settings.friction.baseValue = 0;
        settings.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        facade.newSimulation(100, {128, 128}, settings);
    }

    GenomeDescEditService::SeedCollectionResult seed(bool detail = false)
    {
        auto genome = GenomeDesc().applyMetaMutations(false).genes({GeneDesc().nodes({NodeDesc(), NodeDesc(), NodeDesc()})});
        auto& service = GenomeDescEditService::get();
        auto subGenomes = service.createSubGenomesForPreview(genome, {{0}}, detail);
        return service.createSeedCollectionForPreview(subGenomes);
    }
}

TEST(PreviewSimulationTests, sharedSettingsUseTheProductionPreviewDefaults)
{
    auto settings = createPreviewSimulationSettings();
    EXPECT_EQ(PREVIEW_WIDTH, settings.worldSizeX);
    EXPECT_EQ(PREVIEW_HEIGHT, settings.worldSizeY);
    EXPECT_EQ(16, settings.kernelLaunchSettings.numBlocks);
    EXPECT_FLOAT_EQ(0.01f, settings.simulationParameters.friction.baseValue);
    EXPECT_FLOAT_EQ(0.02f, settings.simulationParameters.maxVelocity.value);
    for (int color = 0; color < MAX_COLORS; ++color)
    {
        EXPECT_FLOAT_EQ(0, settings.simulationParameters.radiationType1_strength.baseValue[color]);
        EXPECT_FLOAT_EQ(0, settings.simulationParameters.radiationType2_strength.value[color]);
    }
}

TEST(PreviewSimulationTests, constructsTheGuiSeedWithoutChangingTheMainSimulation)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto main = ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).vel({0.1f, 0}).type(SolidDesc())});
    facade.setSimulationData(main);
    auto before = facade.getSimulationData();
    auto parameters = facade.getSimulationParameters();
    auto historySizeBefore = facade.getStatisticsHistory().getCopiedData().colors.size();
    auto preview = seed();
    facade.setPreviewData(preview.description);
    facade.calcTimestepsForPreview(205, false);
    auto result = facade.getPreviewData();
    EXPECT_EQ(205, facade.getCurrentTimestepForPreview());
    EXPECT_EQ(100, facade.getCurrentTimestep());
    EXPECT_EQ(before, facade.getSimulationData());
    EXPECT_EQ(parameters, facade.getSimulationParameters());
    EXPECT_EQ(historySizeBefore, facade.getStatisticsHistory().getCopiedData().colors.size());
    ASSERT_EQ(4, result._objects.size());
    ASSERT_EQ(2, result._creatures.size());
    auto phenotypes = GenomeDescEditService::get().extractPhenotypesFromPreview(std::move(result), preview.seedCreatureIds);
    ASSERT_EQ(1, phenotypes.size());
    GenomeDescEditService::get().removeSeedFromPhenotype(phenotypes.at(0));
    EXPECT_EQ(3, phenotypes.at(0)._objects.size());
    facade.calcTimesteps(1);
    EXPECT_EQ(101, facade.getCurrentTimestep());
    EXPECT_EQ(205, facade.getCurrentTimestepForPreview());
}

TEST(PreviewSimulationTests, switchesDetailedExecutionWithoutReplacingThePreview)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto cell = CellDesc().frontAngle(0).cellType(MuscleDesc().mode(DirectMovementDesc())).neuralActivity({0.5f, 0, 0, 0, 0, 0, 0, 0});
    cell._neuralNetwork._biases.at(0) = 1;
    auto content = ContentDesc().addCreature(
        {ObjectDesc().id(1).pos({100, 100}).type(cell)}, CreatureDesc().lineageId(7), GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
    facade.setPreviewData(content);
    facade.testOnly_calcTimestepWithCellFunctionsForPreview(false);
    auto basic = facade.getPreviewData();
    ASSERT_EQ(1, basic._objects.size());
    EXPECT_FLOAT_EQ(0.5f, basic._objects.at(0).getCellRef()._neuralActivity._signals.at(0));
    EXPECT_FLOAT_EQ(0, basic._objects.at(0)._vel.y);
    facade.testOnly_calcTimestepWithCellFunctionsForPreview(true);
    auto detailed = facade.getPreviewData();
    ASSERT_EQ(1, detailed._objects.size());
    EXPECT_EQ(basic._objects.at(0)._id, detailed._objects.at(0)._id);
    EXPECT_GT(detailed._objects.at(0).getCellRef()._neuralActivity._signals.at(0), 0.7f);
    EXPECT_LT(detailed._objects.at(0)._vel.y, -0.0004f);
    facade.testOnly_calcTimestepWithCellFunctionsForPreview(false);
    auto resumedBasic = facade.getPreviewData();
    EXPECT_EQ(3, facade.getCurrentTimestepForPreview());
    EXPECT_NEAR(detailed._objects.at(0)._vel.y * 0.99f, resumedBasic._objects.at(0)._vel.y, 1e-8);
}

TEST(PreviewSimulationTests, leavesTheRunningMainSimulationActiveWithItsOwnParameters)
{
    _SimulationFacadeImpl facade;
    open(facade);
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).vel({0.1f, 0}).type(SolidDesc())}));
    facade.setTpsRestriction(60);
    facade.setSyncSimulationWithRendering(false);
    facade.runSimulation();
    facade.setPreviewData({});
    facade.calcTimestepsForPreview(3, false);
    EXPECT_TRUE(facade.isSimulationRunning());
    auto resumeTimestep = facade.getCurrentTimestep();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (facade.getCurrentTimestep() <= resumeTimestep && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    facade.pauseSimulation();
    EXPECT_GT(facade.getCurrentTimestep(), resumeTimestep);
    EXPECT_EQ(3, facade.getCurrentTimestepForPreview());
    auto main = facade.getSimulationData();
    ASSERT_EQ(1, main._objects.size());
    EXPECT_NEAR(0.1f, main._objects.at(0)._vel.x, 1e-6);
    EXPECT_NO_THROW(facade.checkAndThrowException());
}

TEST(PreviewSimulationTests, preservesPreviewClockAcrossReplacementAndRejectsInvalidData)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = seed().description;
    content._objects.at(0).getCellRef()._lastUpdate = 123;
    facade.setCurrentTimestepForPreview(17);
    facade.setPreviewData(content);
    EXPECT_EQ(17, facade.getCurrentTimestepForPreview());
    EXPECT_EQ(0, facade.getPreviewData()._objects.at(0).getCellRef()._lastUpdate);
    auto before = facade.getPreviewData();
    auto invalid = content;
    invalid._objects.push_back(content._objects.at(0));
    EXPECT_THROW(facade.setPreviewData(invalid), std::exception);
    EXPECT_EQ(before, facade.getPreviewData());
    EXPECT_EQ(17, facade.getCurrentTimestepForPreview());
    facade.clear();
    EXPECT_EQ(before, facade.getPreviewData());
    facade.closeSimulation();
    open(facade);
    EXPECT_EQ(0, facade.getCurrentTimestepForPreview());
    EXPECT_TRUE(facade.getPreviewData().isEmpty());
}

TEST(PreviewSimulationTests, handlesEmptyTimedRunsAndClockLimits)
{
    _SimulationFacadeImpl facade;
    open(facade);
    facade.setPreviewData({});
    facade.calcTimestepsForPreview(0, false);
    EXPECT_EQ(0, facade.getCurrentTimestepForPreview());
    facade.calcTimestepsForPreview(std::chrono::milliseconds(0), false);
    EXPECT_EQ(1, facade.getCurrentTimestepForPreview());
    facade.calcTimestepsForPreview(std::chrono::milliseconds(-1), true);
    EXPECT_EQ(2, facade.getCurrentTimestepForPreview());
    facade.calcTimestepsForPreview(-1, true);
    EXPECT_EQ(2, facade.getCurrentTimestepForPreview());
#ifdef ALIEN_METAL_BACKEND
    facade.setCurrentTimestepForPreview(std::numeric_limits<uint64_t>::max());
    EXPECT_THROW(facade.calcTimestepsForPreview(1, true), std::overflow_error);
    facade.setCurrentTimestepForPreview(7);
    facade.calcTimestepsForPreview(1, false);
    EXPECT_EQ(8, facade.getCurrentTimestepForPreview());
#endif
    EXPECT_EQ(100, facade.getCurrentTimestep());
}

#ifdef ALIEN_METAL_BACKEND
TEST(PreviewSimulationTests, isolatesPreviewFailuresAndRecoversAfterReplacement)
{
    _SimulationFacadeImpl facade;
    open(facade);
    auto content = seed().description;
    content._creatures.at(0)._mutationState = MutationState_NotMutated;
    auto exhaustedId = ObjectDesc().pos({10, 10}).type(FreeCellDesc());
    exhaustedId._id = std::numeric_limits<uint64_t>::max();
    content._objects.push_back(exhaustedId);
    facade.setPreviewData(content);
    EXPECT_THROW(facade.calcTimestepsForPreview(1, false), std::runtime_error);
    EXPECT_THROW(facade.getPreviewData(), std::runtime_error);
    EXPECT_NO_THROW(facade.checkAndThrowException());
    EXPECT_NO_THROW(facade.calcTimesteps(1));
    EXPECT_EQ(101, facade.getCurrentTimestep());
    facade.setPreviewData(seed().description);
    EXPECT_NO_THROW(facade.calcTimestepsForPreview(1, false));
    EXPECT_FALSE(facade.getPreviewData().isEmpty());
}
#endif
