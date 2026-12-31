#include <algorithm>
#include <ranges>

#include <gtest/gtest.h>

#include <Base/NumberGenerator.h>

#include <Data/CreatorService.h>
#include <Data/DescEditService.h>
#include <Data/Descs.h>

#include <Engine/Interface/SimulationFacade.h>

#include <Engine/Interface/TestData/DescTestDataFactory.h>

#include "IntegrationTestFramework.h"


class DataTransferTests : public IntegrationTestFramework
{
public:
    DataTransferTests()
        : IntegrationTestFramework()
    {
        _descTestDataFactory = &DescTestDataFactory::get();
    }

protected:
    DescTestDataFactory* _descTestDataFactory;
};

using ObjectParameter = DescTestDataFactory::ObjectParameter;
class DataTransferTests_AllObjectTypes
    : public DataTransferTests
    , public testing::WithParamInterface<ObjectParameter>
{};

INSTANTIATE_TEST_SUITE_P(
    DataTransferTests_AllObjectTypes,
    DataTransferTests_AllObjectTypes,
    ::testing::ValuesIn(DescTestDataFactory::get().getAllObjectParameters()));

TEST_P(DataTransferTests_AllObjectTypes, objectsWithEmptyGenomes)
{
    auto objectParameter = GetParam();

    ContentDesc data;
    if (objectParameter.objectType == ObjectType_Cell) {
        data.addCreature({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)}, CreatureDesc(), GenomeDesc());
        data.addCreature({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)}, CreatureDesc(), GenomeDesc());
    } else {
        data.objects({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter), _descTestDataFactory->createNonDefaultObjectDesc(objectParameter)});
    }

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_P(DataTransferTests_AllObjectTypes, objectsWithEmptyGenomes_preview)
{
    auto objectParameter = GetParam();

    ContentDesc data;
    if (objectParameter.objectType == ObjectType_Cell) {
        data.addCreature({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)}, CreatureDesc(), GenomeDesc());
        data.addCreature({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)}, CreatureDesc(), GenomeDesc());
    } else {
        data.objects({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter), _descTestDataFactory->createNonDefaultObjectDesc(objectParameter)});
    }

    _simulationFacade->setPreviewData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getPreviewData();

    // Preview mode resets lastUpdate to 0
    for (auto& object : data._objects) {
        if (object.getObjectType() == ObjectType_Cell) {
            object.getCellRef()._lastUpdate = 0;
        }
    }

    EXPECT_TRUE(compare(data, actualData));
}

using NodeParameter = DescTestDataFactory::NodeParameter;
class DataTransferTests_AllNodeTypes
    : public DataTransferTests
    , public testing::WithParamInterface<NodeParameter>
{};

INSTANTIATE_TEST_SUITE_P(
    DataTransferTests_AllNodeTypes,
    DataTransferTests_AllNodeTypes,
    ::testing::ValuesIn(DescTestDataFactory::get().getAllNodeParameters()));

TEST_P(DataTransferTests_AllNodeTypes, objectsWithNonEmptyGenomes_oneNode)
{
    auto nodeParameter = GetParam();

    auto [creature1, genome1] = _descTestDataFactory->createNonDefaultCreatureDesc(nodeParameter);
    auto [creature2, genome2] = _descTestDataFactory->createNonDefaultCreatureDesc(nodeParameter);

    ContentDesc data;
    data.addCreature({ObjectDesc()}, creature1, genome1);
    data.addCreature({ObjectDesc()}, creature2, genome2);

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_P(DataTransferTests_AllNodeTypes, objectsWithNonEmptyGenomes_oneNode_preview)
{
    auto nodeParameter = GetParam();

    auto [creature, genome] = _descTestDataFactory->createNonDefaultCreatureDesc(nodeParameter);

    ContentDesc data;
    data.addCreature({ObjectDesc()}, creature, genome);

    _simulationFacade->setPreviewData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getPreviewData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_F(DataTransferTests, multipleCells_genome_multipleGenes_multipleNodes)
{
    auto hexagon = CreatorService::get().createHexagon(CreatorService::ObjectProperties(), {100.0f, 100.0f}, 10, 1.0f);
    for (auto& object : hexagon._objects) {
        object.type(CellDesc());
    }


    auto data = ContentDesc().addCreature(
        hexagon._objects,
        CreatureDesc(),
        GenomeDesc().genes({
            GeneDesc().nodes({NodeDesc(), NodeDesc()}),
            GeneDesc().nodes({NodeDesc(), NodeDesc(), NodeDesc()}),
        }));

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_F(DataTransferTests, spawningPoints)
{
    auto data = ContentDesc().spawningPoints({
        SpawningPointDesc()
            .pos({50.0f, 60.0f})
            .vel({0.3f, -0.2f})
            .mode(SpawningPointMode_Collecting)
            .separation(false)
            .interval(321)
            .numConcatenations(4)
            .autoTriggerInterval(77)
            .restrictToColors(0b110)
            .maxNumGenomes(5)
            .color(3)
            .radius(3.5f)
            .timestepsSinceSpawn(12)
            .genomes({
                SpawningPointGenomeDesc()
                    .genome(GenomeDesc().name("First").genes({GeneDesc().nodes({NodeDesc().color(2), NodeDesc(), NodeDesc()})}))
                    .lineageId(4)
                    .generation(17),
                SpawningPointGenomeDesc().genome(GenomeDesc().name("Second").genes({GeneDesc().nodes({NodeDesc().color(1), NodeDesc()})})).lineageId(9),
            }),
        SpawningPointDesc()
            .pos({70.0f, 80.0f})
            .genomes({SpawningPointGenomeDesc().genome(GenomeDesc().name("Third").genes({GeneDesc().nodes({NodeDesc()})})).lineageId(1)}),
    });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
    EXPECT_TRUE(actualData._genomes.empty());
}

TEST_F(DataTransferTests, spawningPoint_manyGenomesWithMemoryNodes)
{
    std::vector<SpawningPointGenomeDesc> genomes;
    for (int i = 0; i < 50; ++i) {
        auto memoryNode =
            NodeDesc().color(i % 7).cellType(MemoryGenomeDesc().signalEntries({SignalEntryGenomeDesc().channels({toFloat(i), 0, 0, 0, 0, 0, 0, 1.0f})}));
        genomes.emplace_back(SpawningPointGenomeDesc()
                                 .genome(GenomeDesc().name("Genome " + std::to_string(i)).genes({GeneDesc().nodes({memoryNode, NodeDesc()})}))
                                 .lineageId(i + 1));
    }
    auto data =
        ContentDesc()
            .addCreature(
                {ObjectDesc().pos({10.0f, 10.0f}).type(CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc()})))}, CreatureDesc(), GenomeDesc())
            .spawningPoints({
                SpawningPointDesc().pos({50.0f, 60.0f}).mode(SpawningPointMode_Collecting).maxNumGenomes(100).genomes(genomes),
                SpawningPointDesc().pos({70.0f, 80.0f}),
            });

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_F(DataTransferTests, spawningPointWithBoundConstructor)
{
    auto spawningPoint = SpawningPointDesc().pos({50.0f, 60.0f}).separation(false).genomes({SpawningPointGenomeDesc().genome(GenomeDesc()).lineageId(1)});
    auto data = ContentDesc()
                    .addCreature(
                        {ObjectDesc().pos({50.0f, 60.0f}).isStatic(true).type(CellDesc().constructor(ConstructorDesc().spawningPointId(spawningPoint._id)))},
                        CreatureDesc(),
                        GenomeDesc())
                    .spawningPoints({spawningPoint});

    _simulationFacade->setSimulationData(data);
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    EXPECT_TRUE(compare(data, actualData));
}

TEST_F(DataTransferTests, setSimulationData_keepIdsStable)
{
    auto data = ContentDesc()
                    .objects({ObjectDesc().id(0).type(ElasticSolidDesc()), ObjectDesc().id(1).type(FreeCellDesc())})
                    .energies({EnergyDesc().id(2), EnergyDesc().id(3)});
    data.addCreature({ObjectDesc().id(5)}, CreatureDesc().id(4), GenomeDesc());
    data.addCreature({ObjectDesc().id(6)}, CreatureDesc().id(5), GenomeDesc());

    _simulationFacade->setSimulationData(data);
    _simulationFacade->setSimulationData(data);

    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    std::unordered_set<uint64_t> expectedCellIds;
    for (auto const& object : data._objects) {
        expectedCellIds.insert(object._id);
    }
    std::unordered_set<uint64_t> actualCellIds;
    for (auto const& object : actualData._objects) {
        actualCellIds.insert(object._id);
    }
    EXPECT_EQ(expectedCellIds, actualCellIds);

    std::unordered_set<uint64_t> expectedCreatureIds;
    for (auto const& creature : data._creatures) {
        expectedCreatureIds.insert(creature._id);
    }
    std::unordered_set<uint64_t> actualCreatureIds;
    for (auto const& creature : actualData._creatures) {
        actualCreatureIds.insert(creature._id);
    }
    EXPECT_EQ(expectedCreatureIds, actualCreatureIds);

    std::unordered_set<uint64_t> expectedParticleIds;
    for (auto const& energyParticle : data._energies) {
        expectedParticleIds.insert(energyParticle._id);
    }
    std::unordered_set<uint64_t> actualParticleIds;
    for (auto const& energyParticle : actualData._energies) {
        actualParticleIds.insert(energyParticle._id);
    }
    EXPECT_EQ(expectedParticleIds, actualParticleIds);
}

TEST_F(DataTransferTests, setSimulationData_reserveIds)
{
    auto data = ContentDesc().objects({ObjectDesc().id(10).type(FreeCellDesc())}).energies({EnergyDesc().id(20)});

    NumberGenerator::get().setIds(Ids());
    _simulationFacade->setSimulationData(data);

    EXPECT_EQ(21, NumberGenerator::get().createEntityId());
}

TEST_F(DataTransferTests, addAndSelectSimulationData_assignNewIds)
{
    auto data = ContentDesc()
                    .objects({ObjectDesc().id(0).type(FreeCellDesc()), ObjectDesc().id(1).type(FreeCellDesc())})
                    .energies({EnergyDesc().id(2), EnergyDesc().id(3)});
    data.addCreature({ObjectDesc().id(5)}, CreatureDesc().id(4), GenomeDesc());
    data.addCreature({ObjectDesc().id(6)}, CreatureDesc().id(5), GenomeDesc());

    _simulationFacade->setSimulationData(data);
    _simulationFacade->addAndSelectSimulationData(std::move(data));

    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    std::unordered_set<uint64_t> actualCellIds;
    for (auto const& object : actualData._objects) {
        actualCellIds.insert(object._id);
    }
    EXPECT_EQ(2 * 4, actualCellIds.size());

    std::unordered_set<uint64_t> actualCreatureIds;
    for (auto const& creature : actualData._creatures) {
        actualCreatureIds.insert(creature._id);
    }
    EXPECT_EQ(2 * 2, actualCreatureIds.size());

    std::unordered_set<uint64_t> actualParticleIds;
    for (auto const& energyParticle : actualData._energies) {
        actualParticleIds.insert(energyParticle._id);
    }
    EXPECT_EQ(2 * 2, actualParticleIds.size());
}

TEST_F(DataTransferTests, injectGenomeToSelectedCreatures_singleCreature)
{
    auto constexpr CreatureId = 1;

    auto data = ContentDesc().addCreature({ObjectDesc().pos({100, 100})}, CreatureDesc().id(CreatureId), GenomeDesc());

    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({99, 99}, {101, 101});

    auto newGenome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    _simulationFacade->injectGenomeToSelectedCreatures(newGenome);

    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());

    auto creature = actualData._creatures.front();
    EXPECT_EQ(CreatureId, creature._id);

    auto genomeIt = std::find_if(actualData._genomes.begin(), actualData._genomes.end(), [&creature](auto const& g) { return g._id == creature._genomeId; });
    ASSERT_NE(genomeIt, actualData._genomes.end());
    ASSERT_EQ(1, genomeIt->_genes.size());
    EXPECT_EQ(2, genomeIt->_genes.front()._nodes.size());
}

TEST_F(DataTransferTests, injectGenomeToSelectedCreatures_noSelection)
{
    auto constexpr CreatureId = 1;

    auto originalGenome = GenomeDesc();
    auto data = ContentDesc().addCreature({ObjectDesc().pos({100, 100})}, CreatureDesc().id(CreatureId), originalGenome);

    _simulationFacade->setSimulationData(data);

    _simulationFacade->removeSelection();

    auto newGenome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    _simulationFacade->injectGenomeToSelectedCreatures(newGenome);

    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(1, actualData._creatures.size());
    ASSERT_EQ(1, actualData._genomes.size());
    EXPECT_EQ(0, actualData._genomes.front()._genes.size());
}

TEST_F(DataTransferTests, injectGenomeToSelectedCreatures_multipleCreatures_onlySelectedAffected)
{
    auto constexpr CreatureId1 = 1;
    auto constexpr CreatureId2 = 2;

    auto originalGenome1 = GenomeDesc();
    auto originalGenome2 = GenomeDesc();

    auto data = ContentDesc()
                    .addCreature({ObjectDesc().pos({100, 100})}, CreatureDesc().id(CreatureId1), originalGenome1)
                    .addCreature({ObjectDesc().pos({200, 200})}, CreatureDesc().id(CreatureId2), originalGenome2);

    _simulationFacade->setSimulationData(data);

    _simulationFacade->setSelection({99, 99}, {101, 101});

    auto newGenome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    _simulationFacade->injectGenomeToSelectedCreatures(newGenome);

    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    ASSERT_EQ(2, actualData._creatures.size());

    for (auto const& creature : actualData._creatures) {
        auto genomeIt =
            std::find_if(actualData._genomes.begin(), actualData._genomes.end(), [&creature](auto const& g) { return g._id == creature._genomeId; });
        ASSERT_NE(genomeIt, actualData._genomes.end());

        if (creature._id == CreatureId1) {
            ASSERT_EQ(1, genomeIt->_genes.size());
            EXPECT_EQ(2, genomeIt->_genes.front()._nodes.size());
        } else {
            EXPECT_EQ(0, genomeIt->_genes.size());
        }
    }
}

TEST_F(DataTransferTests, changeCell_creatureLineage)
{
    auto genome = GenomeDesc();
    ContentDesc data;
    data.addCreature({ObjectDesc().id(1)}, CreatureDesc().id(1).lineageId(5), genome);
    _simulationFacade->setSimulationData(data);

    auto inspectedData = _simulationFacade->getInspectedSimulationData({1});
    auto objects = DescEditService::get().getObjects(inspectedData);
    ASSERT_EQ(1, objects.size());
    auto extended = std::get<ExtendedObjectDesc>(objects.front());
    ASSERT_TRUE(extended.creature.has_value());
    EXPECT_EQ(5, extended.creature->_lineageId);

    extended.creature->_lineageId = 9;
    extended.creature->_accumulatedMutations = 3.5f;
    _simulationFacade->changeCell(extended);

    auto after = _simulationFacade->getSimulationData();
    auto creature = after.getCreatureRef(1);
    EXPECT_EQ(9, creature._lineageId);
    EXPECT_EQ(3.5f, creature._accumulatedMutations);

    // Same readback path the GUI uses for its periodic refresh
    auto reinspected = _simulationFacade->getInspectedSimulationData({1});
    auto creature2 = reinspected.getCreatureRef(1);
    EXPECT_EQ(9, creature2._lineageId);
    EXPECT_EQ(3.5f, creature2._accumulatedMutations);
}

TEST_F(DataTransferTests, getInspectedSimulationData)
{
    auto constexpr CreatureId1 = 1;
    auto constexpr CreatureId2 = 2;
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    auto genome2 = GenomeDesc();

    ContentDesc data;
    data.addCreature({ObjectDesc().id(1), ObjectDesc().id(2)}, CreatureDesc().id(CreatureId1), genome);
    data.addCreature({ObjectDesc().id(3)}, CreatureDesc().id(CreatureId2), genome2);

    data.addConnection(1, 2);
    data.addConnection(2, 3);
    _simulationFacade->setSimulationData(data);

    _simulationFacade->testOnly_zeroTransferData();
    auto inspectedData = _simulationFacade->getInspectedSimulationData({1, 2});
    ASSERT_EQ(2, inspectedData._creatures.size());

    auto creature = inspectedData.getCreatureRef(CreatureId1);

    EXPECT_EQ(2, inspectedData.getObjectsForCreature(creature._id).size());

    auto object1 = inspectedData.getObjectRef(1);
    auto object2 = inspectedData.getObjectRef(2);

    // Find the genome for this creature
    auto genomeIt =
        std::find_if(inspectedData._genomes.begin(), inspectedData._genomes.end(), [&creature](auto const& g) { return g._id == creature._genomeId; });
    ASSERT_NE(genomeIt, inspectedData._genomes.end());
    EXPECT_EQ(genome, *genomeIt);
}

TEST_F(DataTransferTests, adaptIdGenerator_objects)
{
    auto constexpr HighId = 1000000;
    auto data = ContentDesc().objects({ObjectDesc().id(HighId).type(ElasticSolidDesc())});
    _simulationFacade->setSimulationData(data);

    NumberGenerator::get().setIds({1});
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    auto newId = NumberGenerator::get().createEntityId();
    EXPECT_TRUE(newId > HighId);
}

TEST_F(DataTransferTests, adaptIdGenerator_energyParticles)
{
    auto constexpr HighId = 1000000;
    auto data = ContentDesc().energies({EnergyDesc().id(HighId)});
    _simulationFacade->setSimulationData(data);

    NumberGenerator::get().setIds({1});
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    auto newId = NumberGenerator::get().createEntityId();
    EXPECT_TRUE(newId > HighId);
}

TEST_F(DataTransferTests, adaptIdGenerator_creatures)
{
    auto constexpr HighId = 1000000;
    auto data = ContentDesc().addCreature({ObjectDesc().id(1)}, CreatureDesc().id(HighId));
    _simulationFacade->setSimulationData(data);

    NumberGenerator::get().setIds({1});
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    auto newId = NumberGenerator::get().createEntityId();
    EXPECT_TRUE(newId > HighId);
}

TEST_F(DataTransferTests, adaptIdGenerator_genomes)
{
    auto constexpr HighId = 1000000;
    auto data = ContentDesc().addCreature({ObjectDesc().id(2)}, CreatureDesc().id(1), GenomeDesc().id(HighId));
    _simulationFacade->setSimulationData(data);

    NumberGenerator::get().setIds({1});
    _simulationFacade->testOnly_zeroTransferData();
    auto actualData = _simulationFacade->getSimulationData();

    auto newId = NumberGenerator::get().createEntityId();
    EXPECT_TRUE(newId > HighId);
}

TEST_F(DataTransferTests, adaptIdGenerator_injectGenomeToSelectedCreatures)
{
    auto constexpr CreatureId = 1;
    auto constexpr HighId = 1000000;

    auto data = ContentDesc().addCreature({ObjectDesc().pos({100, 100})}, CreatureDesc().id(CreatureId), GenomeDesc());
    _simulationFacade->setSimulationData(data);
    _simulationFacade->setSelection({99, 99}, {101, 101});

    // Force the injected genome to receive a high id from the number generator
    NumberGenerator::get().setIds({HighId});
    auto newGenome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})});
    _simulationFacade->injectGenomeToSelectedCreatures(newGenome);

    // Sync host number generator from GPU; the injected genome's id must have been registered on the GPU during injection
    _simulationFacade->testOnly_syncNumberGenerator();

    auto newId = NumberGenerator::get().createEntityId();
    EXPECT_TRUE(newId > HighId);
}
