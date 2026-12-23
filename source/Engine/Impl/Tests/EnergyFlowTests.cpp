#include <gtest/gtest.h>

#include <Data/DescEditService.h>
#include <Data/Descs.h>
#include <Data/GenomeDesc.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class EnergyFlowTests : public IntegrationTestFramework
{
public:
    EnergyFlowTests()
        : IntegrationTestFramework()
    {
        _parameters.innerFriction.value = 0;
        _parameters.friction.baseValue = 0;
        for (int i = 0; i < MAX_COLORS; ++i) {
            _parameters.radiationType1_strength.baseValue[i] = 0;
            _parameters.maxRawEnergyConversion.value[i] = 0;
        }
        _simulationFacade->setSimulationParameters(_parameters);
    }

    ~EnergyFlowTests() = default;

protected:
    void setDigestionRules(std::vector<DigestionRule> const& rules)
    {
        auto& digestionRules = _parameters.digestionRules.value;
        digestionRules = DigestionRules();
        for (auto const& rule : rules) {
            digestionRules.rules[digestionRules.numRules] = rule;
            ++digestionRules.numRules;
        }
        _simulationFacade->setSimulationParameters(_parameters);
    }

    float getMaxRawEnergyFlowPerTimestep(float rawEnergyConductivity) const
    {
        return rawEnergyConductivity * _parameters.maxRawEnergyConductivity.value[0] * 3.0f;
    }
};

TEST_F(EnergyFlowTests, usableEnergyFlowsLeadsEqualDistribution)
{
    std::vector<ObjectDesc> objects;
    for (int i = 0; i < 20; ++i) {
        auto object = ObjectDesc().id(i + 1).pos({100.0f + toFloat(i), 100.0f}).type(CellDesc().headCell(true));
        objects.emplace_back(object);
    }
    objects.at(0).getCellRef()._usableEnergy = 1000.0f;

    ContentDesc data;
    data.addCreature(objects);
    for (int i = 1; i < 20; ++i) {
        data.addConnection(i, i + 1);
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(2000);

    auto actualData = _simulationFacade->getSimulationData();

    for (int i = 0; i < 20; ++i) {
        EXPECT_TRUE(actualData.getObjectRef(i + 1).getCellRef()._usableEnergy < 150.0f);
    }
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, usableEnergyFlowsToActiveConstructor)
{
    auto genome = GenomeDesc().genes({
        GeneDesc().nodes({NodeDesc()}),
    });

    std::vector<ObjectDesc> cells;
    for (int i = 0; i < 20; ++i) {
        auto object = ObjectDesc().id(i + 1).pos({100.0f + toFloat(i), 100.0f}).type(CellDesc().headCell(true));
        if (i == 19) {
            object.getCellRef()._constructor = ConstructorDesc().geneIndex(0).autoTriggerInterval(0).separation(false).numBranches(1);
        }
        cells.push_back(object);
    }
    cells.at(0).getCellRef()._usableEnergy = 1000.0f;

    ContentDesc data;
    data.addCreature(cells, CreatureDesc(), genome);
    for (int i = 1; i < 20; ++i) {
        data.addConnection(i, i + 1);
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(2000);

    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());

    auto const& actualCreature = actualData._creatures.front();
    ASSERT_EQ(20, actualData.getObjectsForCreature(actualCreature._id).size());

    for (int i = 1; i < 21; ++i) {
        if (i == 20) {
            EXPECT_TRUE(actualData.getObjectRef(i).getCellRef()._usableEnergy > 900.0f);
        } else {
            EXPECT_TRUE(actualData.getObjectRef(i).getCellRef()._usableEnergy < 110.0f);
        }
    }
}

TEST_F(EnergyFlowTests, usableEnergyFlowsToClosestActiveConstructor)
{
    auto constructorId1 = 10 + 1;
    auto constructorId2 = 20 + 19 + 1;

    auto genome = GenomeDesc().genes({
        GeneDesc().nodes({NodeDesc()}),
    });

    std::vector<ObjectDesc> cells;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 20; ++i) {
            auto id = i + j * 20 + 1;
            auto object = ObjectDesc().id(id).pos({100.0f + toFloat(i), 100.0f}).type(CellDesc().headCell(true));
            if (id == constructorId1 || id == constructorId2) {
                object.getCellRef()._constructor = ConstructorDesc().geneIndex(0).autoTriggerInterval(0).separation(false).numBranches(1);
            }
            cells.push_back(object);
        }
    }
    cells.at(0).getCellRef()._usableEnergy = 1000.0f;

    ContentDesc data;
    data.addCreature(cells, CreatureDesc(), genome);
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 20; ++i) {
            auto id = i + j * 20 + 1;
            if (i > 0) {
                data.addConnection(id - 1, id);
            }
            if (j == 1) {
                data.addConnection(id - 20, id);
            }
        }
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(2000);

    auto actualData = _simulationFacade->getSimulationData();

    for (int i = 1; i < 41; ++i) {
        if (i == constructorId1) {
            EXPECT_TRUE(actualData.getObjectRef(i).getCellRef()._usableEnergy > 900.0f);
        } else {
            EXPECT_TRUE(actualData.getObjectRef(i).getCellRef()._usableEnergy < 110.0f);
        }
    }
}

TEST_F(EnergyFlowTests, usableEnergyFlowsNotToFinishedConstructor)
{
    auto genome = GenomeDesc().genes({});

    std::vector<ObjectDesc> cells;
    for (int i = 0; i < 20; ++i) {
        auto object = ObjectDesc().id(i + 1).pos({100.0f + toFloat(i), 100.0f}).type(CellDesc().headCell(true));
        if (i == 19) {
            object.getCellRef()._constructor = ConstructorDesc();
        }
        cells.push_back(object);
    }
    cells.at(0).getCellRef()._usableEnergy = 1000.0f;

    ContentDesc data;
    data.addCreature(cells, CreatureDesc(), genome);
    for (int i = 1; i < 20; ++i) {
        data.addConnection(i, i + 1);
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(2000);

    auto actualData = _simulationFacade->getSimulationData();

    for (int i = 0; i < 20; ++i) {
        EXPECT_TRUE(actualData.getObjectRef(i + 1).getCellRef()._usableEnergy < 150.0f);
    }
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, usableEnergyFlowsBranches)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(0).pos({100.0f, 99.0f}).type(CellDesc().headCell(true).usableEnergy(100.0f)),
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().usableEnergy(240.0f)),
        ObjectDesc().id(2).pos({100.0f, 101.0f}).type(CellDesc().usableEnergy(100.0f)),
        ObjectDesc().id(3).pos({99.0f, 100.0f}).type(CellDesc().usableEnergy(100.0f)),
    });
    data.addConnection(0, 1);
    data.addConnection(1, 2);
    data.addConnection(1, 3);

    _simulationFacade->setSimulationData(data);
    for (int i = 0; i < 100; ++i) {
        _simulationFacade->calcTimesteps(1);

        auto actualData = _simulationFacade->getSimulationData();

        EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));

        for (auto const& object : actualData._objects) {
            EXPECT_TRUE(object.getCellRef()._usableEnergy > 100.0f - NEAR_ZERO);
        }
    }
    {
        auto actualData = _simulationFacade->getSimulationData();
        for (auto const& object : actualData._objects) {
            EXPECT_TRUE(object.getCellRef()._usableEnergy > 540.0f / 4 - 5.0f);
            EXPECT_TRUE(object.getCellRef()._usableEnergy < 540.0f / 4 + 5.0f);
        }
    }
}

TEST_F(EnergyFlowTests, usableEnergyFlowsNotToConstructorUnderConstruction)
{
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});

    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];
    ContentDesc data;
    data.addCreature(
        {ObjectDesc()
             .id(1)
             .pos({100.0f, 100.0f})
             .type(CellDesc()
                       .headCell(true)
                       .constructor(ConstructorDesc().autoTriggerInterval(0).separation(false).lastConstructedCellId(2))
                       .usableEnergy(normalCellEnergy * 10))},
        CreatureDesc().id(0),
        genome);
    data.addCreature(
        {ObjectDesc()
             .id(2)
             .pos({100.0f + 1.0f, 100.0f})
             .type(CellDesc().headCell(true).cellState(CellState_UnderConstruction).constructor(ConstructorDesc().separation(false)).usableEnergy(normalCellEnergy))},
        CreatureDesc().id(1),
        genome);
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(1000);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualEnergy = getEnergy(actualData);
    EXPECT_TRUE(approxCompare(getEnergy(data), actualEnergy));

    EXPECT_EQ(2, actualData.getNumObjects());
    auto object1 = actualData.getObjectRef(1);
    auto object2 = actualData.getObjectRef(2);
    EXPECT_TRUE(abs(object1.getCellRef()._usableEnergy - normalCellEnergy * 10) < 1.0f);
    EXPECT_TRUE(abs(object2.getCellRef()._usableEnergy - normalCellEnergy) < 1.0f);
}

TEST_F(EnergyFlowTests, usableEnergyFlowsEquallyToActiveConstructors)
{
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});

    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];
    ContentDesc data;
    data.addCreature(
        {ObjectDesc()
             .id(1)
             .pos({100.0f, 100.0f})
             .type(CellDesc().headCell(true).constructor(ConstructorDesc().autoTriggerInterval(0).separation(false)).usableEnergy(normalCellEnergy * 10)),
         ObjectDesc()
             .id(2)
             .pos({101.0f, 100.0f})
             .type(CellDesc().headCell(true).constructor(ConstructorDesc().autoTriggerInterval(0).separation(false)).usableEnergy(normalCellEnergy))},
        CreatureDesc(),
        genome);
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(2000);

    auto actualData = _simulationFacade->getSimulationData();
    auto actualEnergy = getEnergy(actualData);
    EXPECT_TRUE(approxCompare(getEnergy(data), actualEnergy));

    EXPECT_EQ(2, actualData.getNumObjects());
    auto object1 = actualData.getObjectRef(1);
    auto object2 = actualData.getObjectRef(2);
    EXPECT_TRUE(abs(object1.getCellRef()._usableEnergy - actualEnergy / 2) < 1.0f);
    EXPECT_TRUE(abs(object2.getCellRef()._usableEnergy - actualEnergy / 2) < 1.0f);
}

TEST_F(EnergyFlowTests, usableEnergyFlowsPrioritizeLowEnergyCell)
{
    // Test that energy flows preferentially to cells with low energy (below normal energy threshold)
    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];

    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 5.0f)),  // High energy cell
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.5f)),  // Low energy cell (below normal)
        ObjectDesc().id(3).pos({102.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy)),         // Normal energy cell
    });
    data.addConnection(1, 2);
    data.addConnection(2, 3);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    // Cell 2 (low energy) should receive energy preferentially from cell 1
    auto object1 = actualData.getObjectRef(1);
    auto object2 = actualData.getObjectRef(2);
    auto cell3 = actualData.getObjectRef(3);

    // Cell 2 should have gained significant energy (approaching normal energy)
    EXPECT_TRUE(object2.getCellRef()._usableEnergy > normalCellEnergy * 0.5 + 10.0f);

    // Cell 1 should have lost energy to cell 2
    EXPECT_TRUE(object1.getCellRef()._usableEnergy < normalCellEnergy * 5);

    // Total energy should be conserved
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, usableEnergyFlowsEqualizeLowEnergyCells)
{
    // Test that when connected cell has low energy, energy flows to equalize
    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];

    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().headCell(true).usableEnergy(normalCellEnergy * 0.8f)),  // Below normal
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.55f)),                // Much lower
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);

    auto actualData = _simulationFacade->getSimulationData();

    auto object1 = actualData.getObjectRef(1);
    auto object2 = actualData.getObjectRef(2);

    // Both cells should approach equal energy levels (since both are below normal)
    auto avgEnergy = (normalCellEnergy * 0.8 + normalCellEnergy * 0.55) / 2.0f;
    EXPECT_TRUE(abs(object1.getCellRef()._usableEnergy - avgEnergy) < 10.0f);
    EXPECT_TRUE(abs(object2.getCellRef()._usableEnergy - avgEnergy) < 10.0f);

    // Total energy should be conserved
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, usableEnergyFlowsFromHighToLowEnergyInChain)
{
    // Test energy flow prioritization in a chain with one low energy cell
    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];

    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().headCell(true).usableEnergy(normalCellEnergy * 2)),  // High
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy)),                     // Normal
        ObjectDesc().id(3).pos({102.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.55f)),             // Low
        ObjectDesc().id(4).pos({103.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy)),                     // Normal
    });
    data.addConnection(1, 2);
    data.addConnection(2, 3);
    data.addConnection(3, 4);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(150);

    auto actualData = _simulationFacade->getSimulationData();

    auto cell3 = actualData.getObjectRef(3);

    // Cell 3 (low energy) should receive energy and approach normal energy
    EXPECT_TRUE(cell3.getCellRef()._usableEnergy > normalCellEnergy * 0.4 + 10.0f);

    // Total energy should be conserved
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, usableEnergyFlowsMultipleLowEnergyCells)
{
    // Test that multiple low energy cells all receive energy
    auto normalCellEnergy = _parameters.normalCellEnergy.value[0];

    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().headCell(true).usableEnergy(normalCellEnergy * 10)),  // Very high energy
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.55f)),              // Low
        ObjectDesc().id(3).pos({102.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.6f)),               // Low
        ObjectDesc().id(4).pos({103.0f, 100.0f}).type(CellDesc().usableEnergy(normalCellEnergy * 0.7f)),               // Low
    });
    data.addConnection(1, 2);
    data.addConnection(1, 3);
    data.addConnection(1, 4);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);

    auto actualData = _simulationFacade->getSimulationData();

    auto object2 = actualData.getObjectRef(2);
    auto cell3 = actualData.getObjectRef(3);
    auto cell4 = actualData.getObjectRef(4);

    // All low energy cells should have gained energy
    EXPECT_TRUE(object2.getCellRef()._usableEnergy > normalCellEnergy * 0.3);
    EXPECT_TRUE(cell3.getCellRef()._usableEnergy > normalCellEnergy * 0.4);
    EXPECT_TRUE(cell4.getCellRef()._usableEnergy > normalCellEnergy * 0.5);

    // Total energy should be conserved
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_nonDigestor_nonDigestor)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(100.0f)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(approxCompare(100.0f, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(0.0f, actualData.getObjectRef(2).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_nonDigestor_digestor)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(10.0f)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc())),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(approxCompare(0.0f, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(10.0f, actualData.getObjectRef(2).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestor_nonDigestor)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc()).rawEnergy(10.0f)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(approxCompare(10.0f, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(0.0f, actualData.getObjectRef(2).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestor_digestor)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(0.7f)).rawEnergy(10.0f)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(0.3f))),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(5);

    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(approxCompare(3.0f, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(7.0f, actualData.getObjectRef(2).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_keepsColors)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(6.0f, 1).rawEnergy(3.0f, 2)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc())),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    auto const& rawEnergies = actualData.getObjectRef(2).getCellRef()._rawEnergies;
    EXPECT_TRUE(approxCompare(0.0f, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(6.0f, rawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(3.0f, rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestorsBalanceEachColor)
{
    auto digestor = DigestorDesc().rawEnergyConductivity(0.5f);
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().cellType(digestor).rawEnergy(10.0f, 1)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(digestor).rawEnergy(10.0f, 2)),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    for (auto id : {1, 2}) {
        auto const& rawEnergies = actualData.getObjectRef(id).getCellRef()._rawEnergies;
        EXPECT_TRUE(approxCompare(5.0f, rawEnergies.at(1)));
        EXPECT_TRUE(approxCompare(5.0f, rawEnergies.at(2)));
    }
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlows_highConductivity)
{
    // Test that higher rawEnergyConductivity increases flow rate
    ContentDesc dataLowConductivity;
    ContentDesc dataHighConductivity;

    // Setup two identical scenarios with different conductivity
    for (int scenario = 0; scenario < 2; ++scenario) {
        auto& data = (scenario == 0) ? dataLowConductivity : dataHighConductivity;
        float conductivity = (scenario == 0) ? 0.1f : 0.9f;

        std::vector<ObjectDesc> cells;
        for (int i = 0; i < 10; ++i) {
            auto object = ObjectDesc().id(i + 1).pos({100.0f + toFloat(i), 100.0f});
            // Make all cells Digestors with different conductivity
            object.getCellRef()._cellType = DigestorDesc().rawEnergyConductivity(conductivity);
            cells.emplace_back(object);
        }
        // Put all raw energy in the first cell
        cells.at(0).getCellRef().rawEnergy(100.0f);

        data.addCreature(cells);
        for (int i = 1; i < 10; ++i) {
            data.addConnection(i, i + 1);
        }
    }

    // Run simulations for a shorter time to see difference in flow rate
    _simulationFacade->setSimulationData(dataLowConductivity);
    _simulationFacade->calcTimesteps(100);
    auto actualDataLow = _simulationFacade->getSimulationData();

    _simulationFacade->setSimulationData(dataHighConductivity);
    _simulationFacade->calcTimesteps(100);
    auto actualDataHigh = _simulationFacade->getSimulationData();

    // With high conductivity, energy should have spread further
    // Check the last cell - it should have more energy with high conductivity
    auto lastObjectLow = actualDataLow.getObjectRef(10);
    auto lastObjectHigh = actualDataHigh.getObjectRef(10);

    EXPECT_TRUE(lastObjectHigh.getCellRef().getRawEnergy() > lastObjectLow.getCellRef().getRawEnergy() + NEAR_ZERO);

    // Energy conservation
    EXPECT_TRUE(approxCompare(getEnergy(dataLowConductivity), getEnergy(actualDataLow)));
    EXPECT_TRUE(approxCompare(getEnergy(dataHighConductivity), getEnergy(actualDataHigh)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_exceedRawEnergyThreshold)
{
    auto data = ContentDesc().addCreature({
        ObjectDesc()
            .id(1)
            .pos({100.0f, 100.0f})
            .type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(0.7f)).rawEnergy(SimulationParameters::maxRawEnergyThresholdForConduction * 2)),
        ObjectDesc()
            .id(2)
            .pos({101.0f, 100.0f})
            .type(CellDesc()
                      .cellType(DigestorDesc().rawEnergyConductivity(0.3f))
                      .rawEnergy(SimulationParameters::maxRawEnergyThresholdForConduction + NEAR_ZERO)),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(5);

    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(approxCompare(SimulationParameters::maxRawEnergyThresholdForConduction * 2, actualData.getObjectRef(1).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(SimulationParameters::maxRawEnergyThresholdForConduction + NEAR_ZERO, actualData.getObjectRef(2).getCellRef().getRawEnergy()));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestionRules_limitPerColorByMaxInputShare)
{
    setDigestionRules({
        DigestionRule{.digestorColor = 0, .inputColor1 = 1, .inputColor2 = {.value = 2, .enabled = true}, .inputShare1 = 0.6f},
        DigestionRule{.digestorColor = 0, .inputColor1 = 1, .inputColor2 = {.value = 3, .enabled = true}, .inputShare1 = 0.35f},
    });
    auto conductivity = 0.5f;
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(200.0f, 1).rawEnergy(200.0f, 2).rawEnergy(200.0f, 3)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(conductivity))),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    auto const& rawEnergies = actualData.getObjectRef(2).getCellRef()._rawEnergies;
    auto maxFlow = getMaxRawEnergyFlowPerTimestep(conductivity);
    auto threshold = SimulationParameters::maxRawEnergyThresholdForConduction;
    EXPECT_TRUE(rawEnergies.at(1) >= threshold * 0.6f - NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(1) < threshold * 0.6f + maxFlow + NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(2) >= threshold * 0.4f - NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(2) < threshold * 0.4f + maxFlow + NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(3) >= threshold * 0.65f - NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(3) < threshold * 0.65f + maxFlow + NEAR_ZERO);
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestionRules_fullColorDoesNotBlockOtherColor)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1, .inputColor2 = {.value = 2, .enabled = true}, .inputShare1 = 0.6f}});
    auto conductivity = 0.5f;
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(50.0f, 1).rawEnergy(200.0f, 2)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(conductivity)).rawEnergy(150.0f, 1)),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    auto const& sourceRawEnergies = actualData.getObjectRef(1).getCellRef()._rawEnergies;
    auto const& rawEnergies = actualData.getObjectRef(2).getCellRef()._rawEnergies;
    auto threshold = SimulationParameters::maxRawEnergyThresholdForConduction;
    EXPECT_TRUE(approxCompare(50.0f, sourceRawEnergies.at(1)));
    EXPECT_TRUE(approxCompare(150.0f, rawEnergies.at(1)));
    EXPECT_TRUE(rawEnergies.at(2) >= threshold * 0.4f - NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(2) < threshold * 0.4f + getMaxRawEnergyFlowPerTimestep(conductivity) + NEAR_ZERO);
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestionRules_colorWithoutRuleIsNotTakenIn)
{
    setDigestionRules({DigestionRule{.digestorColor = 0, .inputColor1 = 1}});
    auto conductivity = 0.5f;
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(200.0f, 1).rawEnergy(30.0f, 2)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(conductivity))),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    auto const& sourceRawEnergies = actualData.getObjectRef(1).getCellRef()._rawEnergies;
    auto const& rawEnergies = actualData.getObjectRef(2).getCellRef()._rawEnergies;
    auto threshold = SimulationParameters::maxRawEnergyThresholdForConduction;
    EXPECT_TRUE(approxCompare(30.0f, sourceRawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(0.0f, rawEnergies.at(2)));
    EXPECT_TRUE(rawEnergies.at(1) >= threshold - NEAR_ZERO);
    EXPECT_TRUE(rawEnergies.at(1) < threshold + getMaxRawEnergyFlowPerTimestep(conductivity) + NEAR_ZERO);
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}

TEST_F(EnergyFlowTests, rawEnergyFlow_digestionRules_otherDigestorColorKeepsTotalLimit)
{
    setDigestionRules({DigestionRule{.digestorColor = 5, .inputColor1 = 1}});
    auto conductivity = 0.5f;
    auto data = ContentDesc().addCreature({
        ObjectDesc().id(1).pos({100.0f, 100.0f}).type(CellDesc().rawEnergy(200.0f, 1).rawEnergy(200.0f, 2)),
        ObjectDesc().id(2).pos({101.0f, 100.0f}).type(CellDesc().cellType(DigestorDesc().rawEnergyConductivity(conductivity))),
    });
    data.addConnection(1, 2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);

    auto actualData = _simulationFacade->getSimulationData();

    auto const& digestor = actualData.getObjectRef(2).getCellRef();
    auto threshold = SimulationParameters::maxRawEnergyThresholdForConduction;
    EXPECT_TRUE(digestor.getRawEnergy() >= threshold - NEAR_ZERO);
    EXPECT_TRUE(digestor.getRawEnergy() < threshold + getMaxRawEnergyFlowPerTimestep(conductivity) + NEAR_ZERO);
    EXPECT_TRUE(approxCompare(digestor._rawEnergies.at(1), digestor._rawEnergies.at(2)));
    EXPECT_TRUE(approxCompare(getEnergy(data), getEnergy(actualData)));
}
