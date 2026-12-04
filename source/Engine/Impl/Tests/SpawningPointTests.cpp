#include <algorithm>
#include <ranges>

#include <gtest/gtest.h>

#include <Data/Descs.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class SpawningPointTests : public IntegrationTestFramework
{
public:
    SpawningPointTests()
        : IntegrationTestFramework()
    {}

    ~SpawningPointTests() = default;

protected:
    GenomeDesc createGenome(std::string const& name, int numNodes, int color = 0) const
    {
        std::vector<NodeDesc> nodes(numNodes, NodeDesc().color(color));
        return GenomeDesc().name(name).genes({GeneDesc().nodes(nodes)});
    }

    SpawningPointDesc createDueSpawningPoint(GenomeDesc const& genome, int lineageId) const
    {
        return SpawningPointDesc()
            .pos({100.0f, 100.0f})
            .interval(1000)
            .timestepsSinceSpawn(1000)
            .genomes({SpawningPointGenomeDesc().genome(genome).lineageId(lineageId)});
    }

    void addSingleCellCreatures(ContentDesc& data, std::string const& genomeName, int lineageId, int color, int numCreatures, float posY) const
    {
        for (int i = 0; i < numCreatures; ++i) {
            data.addCreature(
                {ObjectDesc().pos({100.0f + toFloat(i) * 10.0f, posY}).color(color).type(CellDesc().headCell(true))},
                CreatureDesc().lineageId(lineageId),
                createGenome(genomeName, 1, color));
        }
    }

    void setExternalEnergy(float value)
    {
        _parameters.externalEnergy.value = value;
        _simulationFacade->setSimulationParameters(_parameters);
    }

    void setGenomeUptakeInterval(int value)
    {
        _parameters.spawningPointGenomeUptakeInterval.value = value;
        _simulationFacade->setSimulationParameters(_parameters);
    }
};

TEST_F(SpawningPointTests, dataTransfer)
{
    auto data = ContentDesc().spawningPoints({
        SpawningPointDesc()
            .pos({50.0f, 60.0f})
            .mode(SpawningPointMode_Collecting)
            .interval(321)
            .restrictToColors(0b110)
            .maxNumGenomes(5)
            .color({0.2f, 0.4f, 0.6f})
            .radius(3.5f)
            .timestepsSinceSpawn(12)
            .genomes({
                SpawningPointGenomeDesc().genome(createGenome("First", 3, 2)).lineageId(4),
                SpawningPointGenomeDesc().genome(createGenome("Second", 2, 1)).lineageId(9),
            }),
        SpawningPointDesc().pos({70.0f, 80.0f}).genomes({SpawningPointGenomeDesc().genome(createGenome("Third", 1)).lineageId(1)}),
    });

    _simulationFacade->setSimulationData(data);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
    EXPECT_TRUE(actualData._genomes.empty());
}

TEST_F(SpawningPointTests, garbageCollection)
{
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 4), 3)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_cleanupAfterDataManipulation();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_F(SpawningPointTests, spawnCreature)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._spawningPoints.size());
    ASSERT_EQ(1, actualData._creatures.size());
    EXPECT_EQ(3, actualData._objects.size());
    auto const& creature = actualData._creatures.front();
    EXPECT_EQ(1, creature._generation);
    EXPECT_EQ(7, creature._lineageId);
    EXPECT_EQ("Genome", actualData._genomes.front()._name);

    auto normalEnergy = _parameters.normalCellEnergy.value[0];
    EXPECT_NEAR(10000.0f - 3 * normalEnergy, _simulationFacade->getSimulationParameters().externalEnergy.value, 1.0f);
    EXPECT_NEAR(3 * normalEnergy, getEnergy(actualData), 1.0f);
}

TEST_F(SpawningPointTests, spawnCreature_infiniteExternalEnergy)
{
    setExternalEnergy(Infinity<float>::value);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 2), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(400);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());
    EXPECT_EQ(2, actualData._objects.size());
}

TEST_F(SpawningPointTests, spawnCreatures_randomGenomesOfFixedList)
{
    setExternalEnergy(10000.0f);
    ContentDesc data;
    for (auto i : std::views::iota(0, 20)) {
        data._spawningPoints.emplace_back(SpawningPointDesc()
                                              .pos({100.0f + toFloat(i) * 40.0f, 100.0f})
                                              .interval(1000)
                                              .timestepsSinceSpawn(1000)
                                              .genomes({
                                                  SpawningPointGenomeDesc().genome(createGenome("First", 1)).lineageId(1),
                                                  SpawningPointGenomeDesc().genome(createGenome("Second", 1)).lineageId(2),
                                              }));
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(20, actualData._creatures.size());
    auto numFirstLineage = std::ranges::count_if(actualData._creatures, [](auto const& creature) { return creature._lineageId == 1; });
    EXPECT_GT(numFirstLineage, 0);
    EXPECT_LT(numFirstLineage, 20);
}

TEST_F(SpawningPointTests, noSpawn_insufficientExternalEnergy)
{
    setExternalEnergy(250.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(250.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, noSpawn_beforeInterval)
{
    setExternalEnergy(10000.0f);
    auto data =
        ContentDesc().spawningPoints({SpawningPointDesc().interval(1000).genomes({SpawningPointGenomeDesc().genome(createGenome("Genome", 3)).lineageId(7)})});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(500);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    ASSERT_EQ(1, actualData._spawningPoints.size());
    EXPECT_EQ(500, actualData._spawningPoints.front()._timestepsSinceSpawn);
}

TEST_F(SpawningPointTests, seedWithLostConstructionDies)
{
    setExternalEnergy(1000.0f);
    auto data = ContentDesc().addCreature(
        {ObjectDesc()
             .pos({100.0f, 100.0f})
             .isStatic(true)
             .type(CellDesc().usableEnergy(0).headCell(true).constructor(
                 ConstructorDesc().dieAfterOffspring(true).separation(true).reservedEnergy(200.0f).lastConstructedCellId(12345)))},
        CreatureDesc().lineageId(1),
        createGenome("Genome", 3));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, seedExceedingMaxAgeDies)
{
    setExternalEnergy(1000.0f);
    auto data = ContentDesc().addCreature(
        {ObjectDesc()
             .pos({100.0f, 100.0f})
             .isStatic(true)
             .type(CellDesc().usableEnergy(0).headCell(true).age(1000000).constructor(
                 ConstructorDesc().dieAfterOffspring(true).separation(true).reservedEnergy(200.0f)))},
        CreatureDesc().lineageId(1),
        createGenome("Genome", 3));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, genomeUptake_mostFrequentLineage)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    addSingleCellCreatures(data, "Rare", 2, 0, 1, 300.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._spawningPoints.size());
    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(1, genomes.front()._lineageId);
    EXPECT_EQ("Frequent", genomes.front()._genome._name);
}

TEST_F(SpawningPointTests, genomeUptake_excludeLineageInCollection)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    addSingleCellCreatures(data, "Rare", 2, 0, 1, 300.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc()
                                          .pos({500.0f, 500.0f})
                                          .mode(SpawningPointMode_Collecting)
                                          .genomes({SpawningPointGenomeDesc().genome(createGenome("Frequent", 1)).lineageId(1)}));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(2, genomes.size());
    EXPECT_EQ(1, genomes.at(0)._lineageId);
    EXPECT_EQ(2, genomes.at(1)._lineageId);
    EXPECT_EQ("Rare", genomes.at(1)._genome._name);
}

TEST_F(SpawningPointTests, genomeUptake_colorFilter)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    addSingleCellCreatures(data, "Rare", 2, 1, 1, 300.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting).restrictToColors(1 << 1));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(2, genomes.front()._lineageId);
}

TEST_F(SpawningPointTests, genomeUptake_replaceOldestGenomeWhenFull)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc()
                                          .pos({500.0f, 500.0f})
                                          .mode(SpawningPointMode_Collecting)
                                          .maxNumGenomes(1)
                                          .genomes({SpawningPointGenomeDesc().genome(createGenome("Old", 1)).lineageId(99)}));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(1, genomes.front()._lineageId);
}

TEST_F(SpawningPointTests, genomeUptake_fixedListUnchanged)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc()
                                          .pos({500.0f, 500.0f})
                                          .genomes({
                                              SpawningPointGenomeDesc().genome(createGenome("First", 1)).lineageId(5),
                                              SpawningPointGenomeDesc().genome(createGenome("Second", 1)).lineageId(6),
                                          }));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(2, genomes.size());
    EXPECT_EQ(5, genomes.at(0)._lineageId);
    EXPECT_EQ(6, genomes.at(1)._lineageId);
}

TEST_F(SpawningPointTests, selectMoveAndRemove)
{
    auto data = ContentDesc().spawningPoints({SpawningPointDesc().pos({100.0f, 100.0f})});
    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({90.0f, 90.0f}, {110.0f, 110.0f});
    EXPECT_EQ(1, _simulationFacade->getSelectionShallowData().numSpawningPoints);

    ShallowUpdateSelectionData updateData;
    updateData.posDeltaX = 10.0f;
    _simulationFacade->shallowUpdateSelectedObjects(updateData);
    auto actualData = _simulationFacade->getSimulationData();
    ASSERT_EQ(1, actualData._spawningPoints.size());
    EXPECT_TRUE(approxCompare(RealVector2D{110.0f, 100.0f}, actualData._spawningPoints.front()._pos));

    _simulationFacade->removeSelectedObjects(false);
    EXPECT_TRUE(_simulationFacade->getSimulationData()._spawningPoints.empty());
}

TEST_F(SpawningPointTests, copyAndPaste)
{
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 2), 3)});
    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({90.0f, 90.0f}, {110.0f, 110.0f});
    auto selectedData = _simulationFacade->getSelectedSimulationData(false);
    ASSERT_EQ(1, selectedData._spawningPoints.size());
    _simulationFacade->addAndSelectSimulationData(std::move(selectedData));

    auto actualData = _simulationFacade->getSimulationData();
    ASSERT_EQ(2, actualData._spawningPoints.size());
    EXPECT_NE(actualData._spawningPoints.at(0)._id, actualData._spawningPoints.at(1)._id);
    EXPECT_EQ("Genome", actualData._spawningPoints.at(1)._genomes.front()._genome._name);
}

TEST_F(SpawningPointTests, changeSpawningPoint)
{
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 2), 3)});
    _simulationFacade->setSimulationData(data);

    auto spawningPoint = _simulationFacade->getSimulationData()._spawningPoints.front();
    spawningPoint._interval = 77;
    spawningPoint._genomes.emplace_back(SpawningPointGenomeDesc().genome(createGenome("Added", 4)).lineageId(8));
    _simulationFacade->changeSpawningPoint(spawningPoint);

    auto actualData = _simulationFacade->getSimulationData();
    ASSERT_EQ(1, actualData._spawningPoints.size());
    auto const& actualSpawningPoint = actualData._spawningPoints.front();
    EXPECT_EQ(77, actualSpawningPoint._interval);
    ASSERT_EQ(2, actualSpawningPoint._genomes.size());
    EXPECT_EQ("Added", actualSpawningPoint._genomes.at(1)._genome._name);
    EXPECT_EQ(8, actualSpawningPoint._genomes.at(1)._lineageId);
}
