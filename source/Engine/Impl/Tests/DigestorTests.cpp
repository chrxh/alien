#include <gtest/gtest.h>

#include <Base/Math.h>

#include <Data/DescEditService.h>
#include <Data/Descs.h>
#include <Data/GenomeDesc.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class DigestorTests : public IntegrationTestFramework
{
public:
    DigestorTests()
        : IntegrationTestFramework()
    {
        _parameters.innerFriction.value = 0;
        _parameters.friction.baseValue = 0;
        for (int i = 0; i < MAX_COLORS; ++i) {
            _parameters.radiationType1_strength.baseValue[i] = 0;
        }
        _simulationFacade->setSimulationParameters(_parameters);
    }

    ~DigestorTests() = default;
};

TEST_F(DigestorTests, conversion_noEnergyConversion)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(0.0f)).rawEnergy(100.0f)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto origDigestor = data.getObjectRef(0);
    auto actualDigestor = actualData.getObjectRef(0);

    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(actualDigestor.getCellRef().getRawEnergy(), origDigestor.getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(actualDigestor.getCellRef()._usableEnergy, origDigestor.getCellRef()._usableEnergy));
}

TEST_F(DigestorTests, conversion_allColorsWithoutRules)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc()
            .id(0)
            .pos({100.0f, 100.0f})
            .type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(1.0f)).rawEnergy(30.0f, 1).rawEnergy(10.0f, 2)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto actualDigestor = actualData.getObjectRef(0).getCellRef();
    auto convertedEnergy = _parameters.maxRawEnergyConversion.value[0] * TIMESTEPS_PER_CELL_FUNCTION;
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(approxCompare(30.0f - convertedEnergy * 0.75f, actualDigestor._rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(10.0f - convertedEnergy * 0.25f, actualDigestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(100.0f + convertedEnergy, actualDigestor._usableEnergy));
}

TEST_F(DigestorTests, conversion_highEnergyConversionRate)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().setRawEnergyConversionRate(1.0f)).rawEnergy(100.0f)),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(TIMESTEPS_PER_CELL_FUNCTION);

    auto actualData = _simulationFacade->getSimulationData();

    auto origDigestor = data.getObjectRef(0);
    auto actualDigestor = actualData.getObjectRef(0);

    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
    EXPECT_TRUE(actualDigestor.getCellRef().getRawEnergy() < origDigestor.getCellRef().getRawEnergy() - NEAR_ZERO);
    EXPECT_TRUE(actualDigestor.getCellRef()._usableEnergy > origDigestor.getCellRef()._usableEnergy + NEAR_ZERO);
}
