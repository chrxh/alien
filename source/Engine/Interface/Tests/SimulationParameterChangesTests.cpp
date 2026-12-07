#include <gtest/gtest.h>

#include <Engine/Interface/SimulationParameterChanges.h>

TEST(SimulationParameterChangesTests, preservesMovingSourceAxesWhenThereAreNoLayers)
{
    SimulationParameters current;
    current.numSources = 2;
    current.sourcePosition.sourceValues[0] = {10, 20};
    current.sourcePosition.sourceValues[1] = {30, 40};
    current.sourceVelocity.sourceValues[0] = {1, 0};
    current.sourceVelocity.sourceValues[1] = {0, -1};
    auto changed = current;
    changed.sourcePosition.sourceValues[0] = {50, 60};
    changed.sourcePosition.sourceValues[1] = {70, 80};
    auto result = SimulationParameterChanges::integrate(current, changed, SimulationParametersUpdateConfig::AllExceptChangingPositions);
    EXPECT_EQ(RealVector2D(10, 60), result.sourcePosition.sourceValues[0]);
    EXPECT_EQ(RealVector2D(70, 40), result.sourcePosition.sourceValues[1]);
    EXPECT_EQ(changed, SimulationParameterChanges::integrate(current, changed, SimulationParametersUpdateConfig::All));
}

TEST(SimulationParameterChangesTests, preservesOnlyExistingMovingLayerAxes)
{
    SimulationParameters current;
    current.numLayers = 1;
    current.layerPosition.layerValues[0] = {10, 20};
    current.layerVelocity.layerValues[0] = {-1, 0};
    auto changed = current;
    changed.numLayers = 2;
    changed.layerPosition.layerValues[0] = {30, 40};
    changed.layerPosition.layerValues[1] = {50, 60};
    changed.layerVelocity.layerValues[1] = {1, 1};
    auto result = SimulationParameterChanges::integrate(current, changed, SimulationParametersUpdateConfig::AllExceptChangingPositions);
    EXPECT_EQ(RealVector2D(10, 40), result.layerPosition.layerValues[0]);
    EXPECT_EQ(RealVector2D(50, 60), result.layerPosition.layerValues[1]);
}

TEST(SimulationParameterChangesTests, ignoresRemovedLocationsAndRejectsInvalidCounts)
{
    SimulationParameters current;
    current.numSources = 2;
    current.sourceVelocity.sourceValues[1] = {1, 1};
    current.sourcePosition.sourceValues[1] = {10, 20};
    auto changed = current;
    changed.numSources = 1;
    changed.sourcePosition.sourceValues[1] = {30, 40};
    auto result = SimulationParameterChanges::integrate(current, changed, SimulationParametersUpdateConfig::AllExceptChangingPositions);
    EXPECT_EQ(RealVector2D(30, 40), result.sourcePosition.sourceValues[1]);
    changed.numSources = MAX_SOURCES + 1;
    EXPECT_THROW(SimulationParameterChanges::integrate(current, changed, SimulationParametersUpdateConfig::All), std::invalid_argument);
    current.numLayers = -1;
    SimulationParameters defaults;
    EXPECT_THROW(SimulationParameterChanges::integrate(current, defaults, SimulationParametersUpdateConfig::All), std::invalid_argument);
}
