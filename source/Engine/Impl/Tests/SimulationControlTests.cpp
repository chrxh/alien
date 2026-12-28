#include <gtest/gtest.h>

#include <Base/AlienExceptions.h>

#include <Data/SimulationParameters.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class SimulationControlTests : public IntegrationTestFramework
{
public:
    SimulationControlTests()
        : IntegrationTestFramework({100, 100})
    {}

    ~SimulationControlTests() = default;
};

TEST_F(SimulationControlTests, newSimulation_preservesNonZeroTimestep)
{
    uint64_t expectedTimestep = 12345;
    IntVector2D worldSize{100, 100};

    _simulationFacade->closeSimulation();
    _simulationFacade->newSimulation(expectedTimestep, worldSize, _parameters);

    auto actualTimestep = _simulationFacade->getCurrentTimestep();
    EXPECT_EQ(expectedTimestep, actualTimestep);
}

TEST_F(SimulationControlTests, newSimulation_preservesLargeTimestep)
{
    uint64_t expectedTimestep = 9876543210ULL;
    IntVector2D worldSize{100, 100};

    _simulationFacade->closeSimulation();
    _simulationFacade->newSimulation(expectedTimestep, worldSize, _parameters);

    auto actualTimestep = _simulationFacade->getCurrentTimestep();
    EXPECT_EQ(expectedTimestep, actualTimestep);
}

TEST_F(SimulationControlTests, newSimulation_zeroTimestep)
{
    uint64_t expectedTimestep = 0;
    IntVector2D worldSize{100, 100};

    _simulationFacade->closeSimulation();
    _simulationFacade->newSimulation(expectedTimestep, worldSize, _parameters);

    auto actualTimestep = _simulationFacade->getCurrentTimestep();
    EXPECT_EQ(expectedTimestep, actualTimestep);
}

TEST_F(SimulationControlTests, newSimulation_afterFailedAllocation)
{
    ArraySizesForGpuEntities largeSize{.heap = 100000000};
    ArraySizesForGpuEntities tooLargeSize{.objectArray = 1ull << 40};

    // The memory of a browser is exhausted if the failed simulations do not release it
    for (int i = 0; i < 5; ++i) {
        _simulationFacade->testOnly_resizeArrays(largeSize);
        EXPECT_THROW(_simulationFacade->testOnly_resizeArrays(tooLargeSize), MemoryAllocationException);

        _simulationFacade->closeSimulation();
        _simulationFacade->newSimulation(0, {100, 100}, _parameters);
    }

    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
}

TEST_F(SimulationControlTests, newSimulation_tooLargeWorld)
{
    _simulationFacade->closeSimulation();
    EXPECT_THROW(_simulationFacade->newSimulation(0, {100000, 100000}, _parameters), MemoryAllocationException);

    _simulationFacade->closeSimulation();
    _simulationFacade->newSimulation(0, {100, 100}, _parameters);
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
}
