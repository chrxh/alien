#include <chrono>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <Base/ExitScopeGuard.h>

#include <Engine/Interface/TemporalControlService.h>
#include <Engine/Impl/SimulationFacadeImpl.h>

TEST(TemporalSnapshotTests, KeepsTwentyUndoStepsAndReusableFlashback)
{
    auto previous = _SimulationFacade::get();
    auto facade = std::make_shared<_SimulationFacadeImpl>();
    _SimulationFacadeImpl::set(facade);
    auto& temporal = TemporalControlService::get();
    temporal.clearSnapshots();
    ExitScopeGuard cleanup([&] {
        temporal.clearSnapshots();
        _SimulationFacadeImpl::set(previous);
    });

    SimulationParameters parameters;
    parameters.friction.baseValue = 0;
    parameters.numLayers = 1;
    parameters.layerPosition.layerValues[0] = {30, 40};
    parameters.layerVelocity.layerValues[0] = {0.1f, 0.2f};
    parameters.numSources = 1;
    parameters.sourcePosition.sourceValues[0] = {50, 60};
    parameters.sourceVelocity.sourceValues[0] = {0.2f, 0.1f};
    parameters.externalEnergy.value = 500;
    facade->newSimulation(100, {128, 128}, parameters);
    facade->setRealTime(std::chrono::milliseconds(321));
    facade->setSimulationDataOwned(ContentDesc().objects({ObjectDesc().id(7).pos({10, 10}).vel({0.1f, 0}).type(SolidDesc().energy(10))}));
    auto flashback = facade->getSimulationData();
    auto flashbackParameters = facade->getSimulationParameters();
    temporal.createFlashback();

    std::vector<ContentDesc> states;
    std::vector<std::chrono::milliseconds> times;
    std::vector<SimulationParameters> savedParameters;
    for (int step = 0; step < 21; ++step) {
        states.emplace_back(facade->getSimulationData());
        times.emplace_back(facade->getRealTime());
        savedParameters.emplace_back(facade->getSimulationParameters());
        temporal.calcSingleTimestep();
    }
    ASSERT_EQ(20, temporal.getNumPreviousTimesteps());
    parameters = facade->getSimulationParameters();
    parameters.timestepSize.value = 0.25f;
    parameters.externalEnergy.value = 123;
    parameters.layerPosition.layerValues[0] = {80, 80};
    parameters.sourcePosition.sourceValues[0] = {90, 90};
    facade->setSimulationParameters(parameters);
    for (int step = 20; step >= 1; --step) {
        temporal.restorePreviousTimestep();
        EXPECT_EQ(100 + step, facade->getCurrentTimestep());
        EXPECT_EQ(states.at(step), facade->getSimulationData());
        EXPECT_EQ(times.at(step), facade->getRealTime());
        auto restoredParameters = facade->getSimulationParameters();
        EXPECT_EQ(0.25f, restoredParameters.timestepSize.value);
        EXPECT_EQ(savedParameters.at(step).externalEnergy.value, restoredParameters.externalEnergy.value);
        EXPECT_EQ(savedParameters.at(step).layerPosition.layerValues[0], restoredParameters.layerPosition.layerValues[0]);
        EXPECT_EQ(savedParameters.at(step).sourcePosition.sourceValues[0], restoredParameters.sourcePosition.sourceValues[0]);
    }
    EXPECT_FALSE(temporal.hasPreviousTimestep());
    for (int repetition = 0; repetition < 2; ++repetition) {
        facade->calcTimesteps(1);
        temporal.restoreFlashback();
        EXPECT_TRUE(temporal.hasFlashback());
        EXPECT_EQ(100, facade->getCurrentTimestep());
        EXPECT_EQ(std::chrono::milliseconds(321), facade->getRealTime());
        EXPECT_EQ(flashback, facade->getSimulationData());
        EXPECT_EQ(flashbackParameters.externalEnergy.value, facade->getSimulationParameters().externalEnergy.value);
        EXPECT_EQ(0.25f, facade->getSimulationParameters().timestepSize.value);
    }
}

TEST(TemporalSnapshotTests, CapturesRunningWorldWithMatchingTimestepAndRestoresIt)
{
    auto previous = _SimulationFacade::get();
    auto facade = std::make_shared<_SimulationFacadeImpl>();
    _SimulationFacadeImpl::set(facade);
    auto& temporal = TemporalControlService::get();
    temporal.clearSnapshots();
    ExitScopeGuard cleanup([&]
    {
        temporal.clearSnapshots();
        _SimulationFacadeImpl::set(previous);
    });
    SimulationParameters parameters;
    parameters.friction.baseValue = 0;
    facade->newSimulation(100, {128, 128}, parameters);
    facade->setSimulationDataOwned(ContentDesc().objects({ObjectDesc().id(7).pos({10, 10}).vel({0.1f, 0}).type(SolidDesc().energy(10))}));
    facade->setTpsRestriction(100);
    facade->runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade->getCurrentTimestep() == 100 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(facade->getCurrentTimestep(), 100);
    temporal.createFlashback();
    EXPECT_TRUE(facade->isSimulationRunning());
    facade->pauseSimulation();
    facade->calcTimesteps(3);
    temporal.restoreFlashback();
    EXPECT_FALSE(facade->isSimulationRunning());
    auto timestep = facade->getCurrentTimestep();
    auto content = facade->getSimulationData();
    ASSERT_EQ(1, content._objects.size());
    EXPECT_NEAR(10 + (timestep - 100) * parameters.timestepSize.value * 0.1f, content._objects.at(0)._pos.x, 1e-4f);
    EXPECT_FLOAT_EQ(10, content._objects.at(0)._pos.y);
}
