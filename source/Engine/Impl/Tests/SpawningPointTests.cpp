#include <algorithm>
#include <ranges>
#include <set>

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

    std::vector<SpawningPointGenomeDesc> createGenomeEntries(int numGenomes, int firstLineageId) const
    {
        std::vector<SpawningPointGenomeDesc> result;
        for (int i = 0; i < numGenomes; ++i) {
            result.emplace_back(SpawningPointGenomeDesc().genome(createGenome("Genome " + std::to_string(i), 1)).lineageId(firstLineageId + i));
        }
        return result;
    }

    SpawningPointDesc createDueSpawningPoint(GenomeDesc const& genome, int lineageId) const
    {
        return SpawningPointDesc()
            .pos({100.0f, 100.0f})
            .interval(1000)
            .timestepsSinceSpawn(1000)
            .genomes({SpawningPointGenomeDesc().genome(genome).lineageId(lineageId)});
    }

    SpawningPointDesc createSpawningPointWithoutSeparation(GenomeDesc const& genome, int lineageId, int numConcatenations = 1) const
    {
        return SpawningPointDesc()
            .pos({100.0f, 100.0f})
            .separation(false)
            .numConcatenations(numConcatenations)
            .autoTriggerInterval(6)
            .genomes({SpawningPointGenomeDesc().genome(genome).lineageId(lineageId)});
    }

    ObjectDesc createBoundConstructor(uint64_t spawningPointId, float reservedEnergy = 0.0f) const
    {
        return ObjectDesc()
            .pos({100.0f, 100.0f})
            .isStatic(true)
            .type(CellDesc().usableEnergy(0).headCell(true).constructor(ConstructorDesc()
                                                                            .autoTriggerInterval(6)
                                                                            .provideEnergy(ProvideEnergy_TransitiveCells)
                                                                            .spawningPointId(spawningPointId)
                                                                            .reservedEnergy(reservedEnergy)));
    }

    ObjectDesc createSeparatingSeed(uint64_t spawningPointId, float reservedEnergy = 0.0f) const
    {
        auto result = createBoundConstructor(spawningPointId, reservedEnergy);
        result.getCellRef()._constructor->_separation = true;
        return result;
    }

    std::vector<ObjectDesc> getSeeds(ContentDesc const& data, bool separation) const
    {
        std::vector<ObjectDesc> result;
        std::ranges::copy_if(data._objects, std::back_inserter(result), [&](auto const& object) {
            return object.getObjectType() == ObjectType_Cell && object.getCellRef()._constructor.has_value()
                && object.getCellRef()._constructor->_spawningPointId.has_value() && object.getCellRef()._constructor->_separation == separation;
        });
        return result;
    }

    std::vector<ObjectDesc> getBoundConstructors(ContentDesc const& data) const { return getSeeds(data, false); }

    std::set<uint64_t> getObjectIds(std::vector<ObjectDesc> const& objects) const
    {
        std::set<uint64_t> result;
        for (auto const& object : objects) {
            result.insert(object._id);
        }
        return result;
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

    void setInflowForSpawningPoints(float value)
    {
        _parameters.externalEnergyInflowForSpawningPoints.value = ColorVector<float>::uniform(value);
        _simulationFacade->setSimulationParameters(_parameters);
    }

    void setInflowForSpawningPoints(int color, float value)
    {
        _parameters.externalEnergyInflowForSpawningPoints.value[color] = value;
        _simulationFacade->setSimulationParameters(_parameters);
    }

    void setGenomeUptakeInterval(int value)
    {
        _parameters.spawningPointGenomeUptakeInterval.value = value;
        _simulationFacade->setSimulationParameters(_parameters);
    }
};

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

TEST_F(SpawningPointTests, spawnCreature_continueGenerationOfGenome)
{
    setExternalEnergy(10000.0f);
    auto spawningPoint = createDueSpawningPoint(createGenome("Genome", 3), 7);
    spawningPoint._genomes.front()._generation = 5;
    auto data = ContentDesc().spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());
    EXPECT_EQ(6, actualData._creatures.front()._generation);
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

TEST_F(SpawningPointTests, spawnCreature_concatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 2), 7).numConcatenations(3)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(900);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());
    EXPECT_EQ(6, actualData._objects.size());

    auto normalEnergy = _parameters.normalCellEnergy.value[0];
    EXPECT_NEAR(10000.0f - 6 * normalEnergy, _simulationFacade->getSimulationParameters().externalEnergy.value, 1.0f);
    EXPECT_NEAR(6 * normalEnergy, getEnergy(actualData), 1.0f);
}

TEST_F(SpawningPointTests, spawnCreature_manyConcatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 1), 7).numConcatenations(10).autoTriggerInterval(50)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(900);
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());
    EXPECT_EQ(10, actualData._objects.size());
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, spawnCreature_infiniteConcatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints(
        {createDueSpawningPoint(createGenome("Genome", 1), 7).numConcatenations(ConstructorDesc::NumConcatenations_Infinite).autoTriggerInterval(6)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(300);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, getSeeds(actualData, true).size());
    EXPECT_GT(toInt(actualData._objects.size()), 10);
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, spawnCreature_infiniteConcatenationsWaitForExternalEnergy)
{
    setExternalEnergy(1.5f * _parameters.normalCellEnergy.value[0]);
    auto data = ContentDesc().spawningPoints(
        {createDueSpawningPoint(createGenome("Genome", 1), 7).numConcatenations(ConstructorDesc::NumConcatenations_Infinite).autoTriggerInterval(6)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, getSeeds(actualData, true).size());
    EXPECT_EQ(2, actualData._objects.size());
    EXPECT_NEAR(0.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
    EXPECT_NEAR(1.5 * _parameters.normalCellEnergy.value[0], getEnergy(actualData), 0.01);
}

TEST_F(SpawningPointTests, spawnCreatures_oneSeedAtATime)
{
    setExternalEnergy(10000.0f);
    auto data =
        ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7).interval(10).timestepsSinceSpawn(10).autoTriggerInterval(50)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(50);
    EXPECT_EQ(1, getSeeds(_simulationFacade->getSimulationData(), true).size());

    _simulationFacade->calcTimesteps(950);
    auto actualData = _simulationFacade->getSimulationData();
    EXPECT_LE(toInt(getSeeds(actualData, true).size()), 1);
    EXPECT_GE(toInt(actualData._objects.size()), 6);
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, seedMovesWithSpawningPoint)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7).vel({0.2f, 0.1f}).autoTriggerInterval(600)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(120);
    auto actualData = _simulationFacade->getSimulationData();

    auto seeds = getSeeds(actualData, true);
    ASSERT_EQ(1, seeds.size());
    auto const& spawningPoint = actualData._spawningPoints.front();
    auto expectedPos = RealVector2D{100.0f, 100.0f} + RealVector2D{0.2f, 0.1f} * 120.0f * _parameters.timestepSize.value;
    EXPECT_TRUE(approxCompare(expectedPos, spawningPoint._pos, 0.01f));
    EXPECT_TRUE(approxCompare(spawningPoint._pos, seeds.front()._pos, 0.01f));
    EXPECT_TRUE(approxCompare(spawningPoint._vel, seeds.front()._vel));
}

TEST_F(SpawningPointTests, seedWaitsForEnergyOfWholeCreature)
{
    setExternalEnergy(250.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    auto seeds = getSeeds(actualData, true);
    ASSERT_EQ(1, seeds.size());
    EXPECT_EQ(1, actualData._objects.size());
    EXPECT_NEAR(250.0f, seeds.front().getCellRef()._constructor->_reservedEnergy, 0.01f);
    EXPECT_NEAR(0.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, seedWithoutInflow)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(0.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, getSeeds(actualData, true).size());
    EXPECT_EQ(1, actualData._objects.size());
    EXPECT_NEAR(0.0, getEnergy(actualData), 0.01);
    EXPECT_NEAR(10000.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, seedWithLimitedInflow)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(5.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3), 7)});

    // 300 energy at 5 per cell function step take about 360 time steps
    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(300);
    auto actualData = _simulationFacade->getSimulationData();
    auto seeds = getSeeds(actualData, true);
    ASSERT_EQ(1, seeds.size());
    EXPECT_EQ(1, actualData._objects.size());
    auto reservedEnergy = seeds.front().getCellRef()._constructor->_reservedEnergy;
    EXPECT_GT(reservedEnergy, 0.0f);
    EXPECT_LE(reservedEnergy, 5.0f * 300 / TIMESTEPS_PER_CELL_FUNCTION + 0.01f);
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);

    _simulationFacade->calcTimesteps(600);
    actualData = _simulationFacade->getSimulationData();
    EXPECT_TRUE(getSeeds(actualData, true).empty());
    EXPECT_EQ(3, actualData._objects.size());
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, seedInflowOfSpawningPointColor)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(0, 0.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3, 0), 7).color(2)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(getSeeds(actualData, true).empty());
    EXPECT_EQ(3, actualData._objects.size());
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, seedWithoutInflowOfSpawningPointColor)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(2, 0.0f);
    auto data = ContentDesc().spawningPoints({createDueSpawningPoint(createGenome("Genome", 3, 0), 7).color(2)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(600);
    auto actualData = _simulationFacade->getSimulationData();

    auto seeds = getSeeds(actualData, true);
    ASSERT_EQ(1, seeds.size());
    EXPECT_EQ(1, actualData._objects.size());
    EXPECT_EQ(0, seeds.front()._color);
    EXPECT_NEAR(0.0, getEnergy(actualData), 0.01);
    EXPECT_NEAR(10000.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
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
                 ConstructorDesc().spawningPointId(1).separation(true).reservedEnergy(200.0f).lastConstructedCellId(12345)))},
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
                 ConstructorDesc().spawningPointId(1).separation(true).reservedEnergy(400.0f)))},
        CreatureDesc().lineageId(1),
        createGenome("Genome", 3));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1400.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, waitingSeedWithoutSpawningPointDies)
{
    setExternalEnergy(1000.0f);
    auto data = ContentDesc().addCreature({createSeparatingSeed(1, 200.0f)}, CreatureDesc().lineageId(1), createGenome("Genome", 3));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, waitingSeedDoesNotAge)
{
    setExternalEnergy(0.0f);
    auto spawningPoint = createDueSpawningPoint(createGenome("Genome", 3), 1);
    auto data = ContentDesc()
                    .addCreature({createSeparatingSeed(spawningPoint._id, 200.0f)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(10000);
    auto actualData = _simulationFacade->getSimulationData();

    auto seeds = getSeeds(actualData, true);
    ASSERT_EQ(1, seeds.size());
    EXPECT_EQ(0, seeds.front().getCellRef()._age);
    EXPECT_NEAR(200.0f, seeds.front().getCellRef()._constructor->_reservedEnergy, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_growAttachedCreature)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(4, actualData._objects.size());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    auto const& boundConstructor = boundConstructors.front();
    EXPECT_TRUE(boundConstructor._isStatic);
    EXPECT_TRUE(approxCompare(RealVector2D{100.0f, 100.0f}, boundConstructor._pos));
    EXPECT_EQ(1, boundConstructor._connections.size());
    EXPECT_FALSE(boundConstructor.getCellRef()._constructor->_separation);
    for (auto const& creature : actualData._creatures) {
        EXPECT_EQ(7, creature._lineageId);
    }

    auto normalEnergy = _parameters.normalCellEnergy.value[0];
    EXPECT_NEAR(10000.0f - 3 * normalEnergy, _simulationFacade->getSimulationParameters().externalEnergy.value, 1.0f);
    EXPECT_NEAR(3 * normalEnergy, getEnergy(actualData), 1.0f);
}

TEST_F(SpawningPointTests, withoutSeparation_boundConstructorMovesWithSpawningPoint)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 3), 7).vel({0.1f, 0.0f})});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto spawningPoint = _simulationFacade->getSimulationData()._spawningPoints.front();
    spawningPoint._vel = {-0.2f, 0.1f};
    _simulationFacade->changeSpawningPoint(spawningPoint);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(4, actualData._objects.size());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    auto const& actualSpawningPoint = actualData._spawningPoints.front();
    auto expectedPos = spawningPoint._pos + RealVector2D{-0.2f, 0.1f} * 200.0f * _parameters.timestepSize.value;
    EXPECT_TRUE(approxCompare(expectedPos, actualSpawningPoint._pos, 0.01f));
    EXPECT_TRUE(approxCompare(actualSpawningPoint._pos, boundConstructors.front()._pos, 0.01f));
}

TEST_F(SpawningPointTests, withoutSeparation_concatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 2), 7, 3)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(300);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(7, actualData._objects.size());
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, withoutSeparation_infiniteConcatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 1), 7, ConstructorDesc::NumConcatenations_Infinite)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(300);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_GT(toInt(actualData._objects.size()), 10);
    EXPECT_EQ(1, getBoundConstructors(actualData).size());
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, withoutSeparation_insufficientExternalEnergy)
{
    setExternalEnergy(50.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, actualData._objects.size());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    EXPECT_NEAR(50.0f, boundConstructors.front().getCellRef()._constructor->_reservedEnergy, 0.01f);
    EXPECT_NEAR(0.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_noInflow)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(0.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 3), 7)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, actualData._objects.size());
    EXPECT_EQ(1, getBoundConstructors(actualData).size());
    EXPECT_NEAR(0.0, getEnergy(actualData), 0.01);
    EXPECT_NEAR(10000.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_noInflowOfSpawningPointColor)
{
    setExternalEnergy(10000.0f);
    setInflowForSpawningPoints(3, 0.0f);
    auto data = ContentDesc().spawningPoints({createSpawningPointWithoutSeparation(createGenome("Genome", 3, 0), 7).color(3)});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, actualData._objects.size());
    EXPECT_EQ(1, getBoundConstructors(actualData).size());
    EXPECT_NEAR(0.0, getEnergy(actualData), 0.01);
    EXPECT_NEAR(10000.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_rebuildWithGenomeOfListAfterSeparation)
{
    setExternalEnergy(10000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("New", 2), 9);
    auto boundConstructor = createBoundConstructor(spawningPoint._id);
    boundConstructor.getCellRef()._constructor->_lastConstructedCellId = 12345;
    auto data = ContentDesc().addCreature({boundConstructor}, CreatureDesc().lineageId(1), createGenome("Old", 3)).spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(3, actualData._objects.size());
    EXPECT_EQ(1, getBoundConstructors(actualData).size());
    for (auto const& creature : actualData._creatures) {
        EXPECT_EQ(9, creature._lineageId);
    }
    for (auto const& genome : actualData._genomes) {
        EXPECT_EQ("New", genome._name);
    }
}

TEST_F(SpawningPointTests, withoutSeparation_rebuildContinuesGenerationOfGenome)
{
    setExternalEnergy(10000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("New", 2), 9);
    spawningPoint._genomes.front()._generation = 5;
    auto boundConstructor = createBoundConstructor(spawningPoint._id);
    boundConstructor.getCellRef()._constructor->_lastConstructedCellId = 12345;
    auto data =
        ContentDesc().addCreature({boundConstructor}, CreatureDesc().lineageId(1).generation(2), createGenome("Old", 3)).spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    std::multiset<int> generations;
    for (auto const& creature : actualData._creatures) {
        generations.insert(creature._generation);
    }
    EXPECT_EQ((std::multiset<int>{5, 6}), generations);
}

TEST_F(SpawningPointTests, withoutSeparation_boundConstructorWithoutSpawningPointDies)
{
    setExternalEnergy(1000.0f);
    auto data = ContentDesc().addCreature({createBoundConstructor(1, 200.0f)}, CreatureDesc().lineageId(1), createGenome("Genome", 3));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_secondBoundConstructorDies)
{
    setExternalEnergy(1000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1);
    auto data = ContentDesc()
                    .addCreature({createBoundConstructor(spawningPoint._id, 200.0f)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .addCreature({createBoundConstructor(spawningPoint._id, 200.0f)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1, getBoundConstructors(actualData).size());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_boundConstructorFollowsSpawningPoint)
{
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1, 5).autoTriggerInterval(120);
    auto data = ContentDesc()
                    .addCreature({createBoundConstructor(spawningPoint._id)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    auto const& constructor = *boundConstructors.front().getCellRef()._constructor;
    EXPECT_EQ(5, constructor._numConcatenations);
    EXPECT_EQ(120, constructor._autoTriggerInterval);
}

TEST_F(SpawningPointTests, withoutSeparation_switchToSeparationRemovesBoundConstructor)
{
    setExternalEnergy(1000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1).separation(true);
    auto data = ContentDesc()
                    .addCreature({createBoundConstructor(spawningPoint._id)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(getBoundConstructors(actualData).empty());
}

TEST_F(SpawningPointTests, withoutSeparation_separatingSeedBecomesBoundConstructor)
{
    setExternalEnergy(1000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1);
    auto seed = createSeparatingSeed(spawningPoint._id, 400.0f);
    auto data = ContentDesc().addCreature({seed}, CreatureDesc().lineageId(1), createGenome("Genome", 3)).spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(200);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(getSeeds(actualData, true).empty());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    EXPECT_EQ(seed._id, boundConstructors.front()._id);
    EXPECT_EQ(4, actualData._objects.size());
    EXPECT_NEAR(1400.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, withoutSeparation_switchOffSeparationWhileSeedBuildsInfiniteConcatenations)
{
    setExternalEnergy(10000.0f);
    auto data = ContentDesc().spawningPoints(
        {createDueSpawningPoint(createGenome("Genome", 1), 7).numConcatenations(ConstructorDesc::NumConcatenations_Infinite).autoTriggerInterval(6)});
    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto seeds = getSeeds(_simulationFacade->getSimulationData(), true);
    ASSERT_EQ(1, seeds.size());

    auto spawningPoint = _simulationFacade->getSimulationData()._spawningPoints.front();
    spawningPoint._separation = false;
    _simulationFacade->changeSpawningPoint(spawningPoint);
    auto numObjects = _simulationFacade->getSimulationData()._objects.size();
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(getSeeds(actualData, true).empty());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(1, boundConstructors.size());
    EXPECT_EQ(seeds.front()._id, boundConstructors.front()._id);
    EXPECT_GT(actualData._objects.size(), numObjects);
    EXPECT_NEAR(10000.0, _simulationFacade->getSimulationParameters().externalEnergy.value + getEnergy(actualData), 1.0);
}

TEST_F(SpawningPointTests, withoutSeparation_removeSpawningPointRemovesBoundConstructor)
{
    setExternalEnergy(1000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1);
    auto boundConstructor = createBoundConstructor(spawningPoint._id, 200.0f).pos({100.3f, 100.0f});
    auto data = ContentDesc().addCreature({boundConstructor}, CreatureDesc().lineageId(1), createGenome("Genome", 3)).spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->setSelection({99.0f, 99.0f}, {100.1f, 101.0f});
    _simulationFacade->removeSelectedObjects(false);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._spawningPoints.empty());
    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_removeSpawningPointKeepsOtherBoundConstructors)
{
    ContentDesc data;
    for (auto posX : {100.0f, 200.0f, 300.0f}) {
        auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1).pos({posX, 100.0f});
        data.addCreature({createBoundConstructor(spawningPoint._id).pos({posX, 100.0f})}, CreatureDesc().lineageId(1), createGenome("Genome", 3));
        data._spawningPoints.emplace_back(spawningPoint);
    }
    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({90.0f, 90.0f}, {110.0f, 110.0f});
    _simulationFacade->removeSelectedObjects(false);
    auto boundConstructorIds = getObjectIds(getBoundConstructors(_simulationFacade->getSimulationData()));
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(2, actualData._spawningPoints.size());
    ASSERT_EQ(2, boundConstructorIds.size());
    EXPECT_EQ(boundConstructorIds, getObjectIds(getBoundConstructors(actualData)));
}

TEST_F(SpawningPointTests, withoutSeparation_boundConstructorOfRemovedSpawningPointDiesAfterReload)
{
    setExternalEnergy(1000.0f);
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1);
    auto boundConstructor = createBoundConstructor(spawningPoint._id, 200.0f).pos({100.3f, 100.0f});
    auto data = ContentDesc().addCreature({boundConstructor}, CreatureDesc().lineageId(1), createGenome("Genome", 3)).spawningPoints({spawningPoint});
    _simulationFacade->setSimulationData(data);
    _simulationFacade->setSelection({99.0f, 99.0f}, {100.1f, 101.0f});
    _simulationFacade->removeSelectedObjects(false);

    _simulationFacade->setSimulationData(_simulationFacade->getSimulationData());
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(actualData._objects.empty());
    EXPECT_NEAR(1200.0f, _simulationFacade->getSimulationParameters().externalEnergy.value, 0.01f);
}

TEST_F(SpawningPointTests, withoutSeparation_manySpawningPoints)
{
    ContentDesc data;
    for (auto i : std::views::iota(0, 1500)) {
        RealVector2D pos{20.0f + toFloat(i % 50) * 18.0f, 20.0f + toFloat(i / 50) * 18.0f};
        auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1).pos(pos);
        data.addCreature({createBoundConstructor(spawningPoint._id).pos(pos)}, CreatureDesc().lineageId(1), createGenome("Genome", 3));
        data._spawningPoints.emplace_back(spawningPoint);
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_EQ(1500, actualData._spawningPoints.size());
    EXPECT_EQ(getObjectIds(data._objects), getObjectIds(getBoundConstructors(actualData)));
}

TEST_F(SpawningPointTests, withoutSeparation_copyAndPasteKeepsBoundConstructors)
{
    auto spawningPoint = createSpawningPointWithoutSeparation(createGenome("Genome", 3), 1);
    auto data = ContentDesc()
                    .addCreature({createBoundConstructor(spawningPoint._id)}, CreatureDesc().lineageId(1), createGenome("Genome", 3))
                    .spawningPoints({spawningPoint});
    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({90.0f, 90.0f}, {110.0f, 110.0f});
    _simulationFacade->addAndSelectSimulationData(_simulationFacade->getSelectedSimulationData(false));
    auto boundConstructorIds = getObjectIds(getBoundConstructors(_simulationFacade->getSimulationData()));
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(2, actualData._spawningPoints.size());
    auto boundConstructors = getBoundConstructors(actualData);
    ASSERT_EQ(2, boundConstructors.size());
    EXPECT_EQ(boundConstructorIds, getObjectIds(boundConstructors));
    std::set<uint64_t> spawningPointIds;
    for (auto const& constructor : boundConstructors) {
        spawningPointIds.insert(constructor.getCellRef()._constructor->_spawningPointId.value());
    }
    EXPECT_EQ((std::set<uint64_t>{actualData._spawningPoints.at(0)._id, actualData._spawningPoints.at(1)._id}), spawningPointIds);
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

TEST_F(SpawningPointTests, genomeUptake_generationOfCreature)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    data._creatures.at(0)._generation = 40;
    data._creatures.at(1)._generation = 42;
    data._creatures.at(2)._generation = 41;
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(42, genomes.front()._generation);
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

TEST_F(SpawningPointTests, genomeUptake_colorFilterTakesGenomeOfMatchingCreature)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    addSingleCellCreatures(data, "Mutant", 1, 1, 1, 250.0f);
    addSingleCellCreatures(data, "Rare", 2, 1, 2, 300.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting).restrictToColors(1 << 1));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(1, genomes.front()._lineageId);
    EXPECT_EQ("Mutant", genomes.front()._genome._name);
}

TEST_F(SpawningPointTests, genomeUptake_mostFrequentLineageCountsCreaturesOfAllColors)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Mixed", 1, 0, 2, 200.0f);
    addSingleCellCreatures(data, "Mixed", 1, 1, 2, 250.0f);
    addSingleCellCreatures(data, "Uniform", 2, 0, 3, 300.0f);
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(1, genomes.size());
    EXPECT_EQ(1, genomes.front()._lineageId);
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

TEST_F(SpawningPointTests, genomeUptake_growGenomeList)
{
    setGenomeUptakeInterval(100);
    ContentDesc data;
    addSingleCellCreatures(data, "Frequent", 1, 0, 3, 200.0f);
    auto initialGenomes = createGenomeEntries(30, 100);
    data._spawningPoints.emplace_back(SpawningPointDesc().pos({500.0f, 500.0f}).mode(SpawningPointMode_Collecting).maxNumGenomes(100).genomes(initialGenomes));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->calcTimesteps(100);
    _simulationFacade->testOnly_cleanupAfterDataManipulation();
    auto actualData = _simulationFacade->getSimulationData();

    auto const& genomes = actualData._spawningPoints.front()._genomes;
    ASSERT_EQ(31, genomes.size());
    for (auto const& [initialGenome, genome] : std::views::zip(initialGenomes, genomes)) {
        EXPECT_EQ(initialGenome._lineageId, genome._lineageId);
        EXPECT_EQ(initialGenome._genome._name, genome._genome._name);
    }
    EXPECT_EQ(1, genomes.back()._lineageId);
    EXPECT_EQ("Frequent", genomes.back()._genome._name);
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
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
    spawningPoint._color = 5;
    spawningPoint._genomes.emplace_back(SpawningPointGenomeDesc().genome(createGenome("Added", 4)).lineageId(8));
    _simulationFacade->changeSpawningPoint(spawningPoint);

    auto actualData = _simulationFacade->getSimulationData();
    ASSERT_EQ(1, actualData._spawningPoints.size());
    auto const& actualSpawningPoint = actualData._spawningPoints.front();
    EXPECT_EQ(77, actualSpawningPoint._interval);
    EXPECT_EQ(5, actualSpawningPoint._color);
    ASSERT_EQ(2, actualSpawningPoint._genomes.size());
    EXPECT_EQ("Added", actualSpawningPoint._genomes.at(1)._genome._name);
    EXPECT_EQ(8, actualSpawningPoint._genomes.at(1)._lineageId);
}
