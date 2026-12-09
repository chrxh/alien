#include <algorithm>

#include <gtest/gtest.h>

#include <Base/NumberGenerator.h>

#include <Data/CreatorService.h>
#include <Data/Descs.h>
#include <Data/GenomeDesc.h>

#include <Engine/Interface/SimulationFacade.h>

#include "IntegrationTestFramework.h"

class GarbageCollectorTests : public IntegrationTestFramework
{
public:
    GarbageCollectorTests()
        : IntegrationTestFramework()
    {}

    ~GarbageCollectorTests() = default;
};

enum class CleanupAction
{
    CleanupAfterTimestep,
    CleanupAfterDataManipulation,
    ResizeArrays,
};

class GarbageCollectorTests_AllCleanupActions
    : public GarbageCollectorTests
    , public testing::WithParamInterface<CleanupAction>
{};

INSTANTIATE_TEST_SUITE_P(
    GarbageCollectorTests_AllCleanupActions,
    GarbageCollectorTests_AllCleanupActions,
    ::testing::Values(CleanupAction::CleanupAfterTimestep, CleanupAction::CleanupAfterDataManipulation, CleanupAction::ResizeArrays));

TEST_P(GarbageCollectorTests_AllCleanupActions, cleanupAfterTimestep_cellsAndParticles)
{
    auto cleanupAction = GetParam();

    auto& numberGen = NumberGenerator::get();

    auto data = CreatorService::get().createHexagon(CreatorService::ObjectProperties(), {100.0f, 100.0f}, 10, 1.0f);
    for (int i = 0; i < 100; ++i) {
        data._energies.emplace_back(EnergyDesc()
                                        .pos({numberGen.getRandomFloat(0.0f, 100.0f), numberGen.getRandomFloat(0.0f, 100.0f)})
                                        .vel({numberGen.getRandomFloat(-1.0f, 1.0f), numberGen.getRandomFloat(-1.0f, 1.0f)})
                                        .energy(numberGen.getRandomFloat(0.0f, 100.0f)));
    }
    _simulationFacade->setSimulationData(data);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 1000000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
}

TEST_P(GarbageCollectorTests_AllCleanupActions, spawningPointsWithMemoryNodes)
{
    auto cleanupAction = GetParam();

    auto genome = GenomeDesc()
                      .name("Memory genome")
                      .genes({GeneDesc().nodes({
                          NodeDesc().cellType(MemoryGenomeDesc().signalEntries({SignalEntryGenomeDesc().channels({0.5f, -0.25f, 0, 0, 0, 0, 0, 1.0f})})),
                          NodeDesc(),
                      })});
    auto data = ContentDesc().spawningPoints({
        SpawningPointDesc().pos({100.0f, 100.0f}).genomes({SpawningPointGenomeDesc().genome(genome).lineageId(2)}),
        SpawningPointDesc()
            .pos({200.0f, 100.0f})
            .mode(SpawningPointMode_Collecting)
            .genomes({
                SpawningPointGenomeDesc().genome(genome).lineageId(3).generation(8),
                SpawningPointGenomeDesc().genome(GenomeDesc().name("Other").genes({GeneDesc().nodes({NodeDesc()})})).lineageId(4),
            }),
    });
    _simulationFacade->setSimulationData(data);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 1000000, .spawningPointArray = 100000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
    EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
}

TEST_P(GarbageCollectorTests_AllCleanupActions, spawningPointWithManyGenomes)
{
    auto cleanupAction = GetParam();

    std::vector<SpawningPointGenomeDesc> genomes;
    for (int i = 0; i < 50; ++i) {
        genomes.emplace_back(SpawningPointGenomeDesc()
                                 .genome(GenomeDesc().name("Genome " + std::to_string(i)).genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})}))
                                 .lineageId(i + 1));
    }
    auto data = ContentDesc().spawningPoints({SpawningPointDesc().pos({100.0f, 100.0f}).genomes(genomes)});
    _simulationFacade->setSimulationData(data);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 1000000, .spawningPointArray = 100000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
    EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
}

TEST_P(GarbageCollectorTests_AllCleanupActions, boundConstructorFollowsSpawningPoint)
{
    auto cleanupAction = GetParam();

    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})});
    auto spawningPoint = SpawningPointDesc().pos({100.0f, 100.0f}).separation(false).genomes({SpawningPointGenomeDesc().genome(genome).lineageId(1)});
    auto boundConstructor = ObjectDesc()
                                .pos({100.0f, 100.0f})
                                .isStatic(true)
                                .type(CellDesc().usableEnergy(0).headCell(true).constructor(
                                    ConstructorDesc().provideEnergy(ProvideEnergy_TransitiveCells).spawningPointId(spawningPoint._id)));
    auto data = ContentDesc().addCreature({boundConstructor}, CreatureDesc().lineageId(1), genome).spawningPoints({spawningPoint});
    _simulationFacade->setSimulationData(data);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 1000000, .spawningPointArray = 100000});
        break;
    }
    _simulationFacade->changeSpawningPoint(spawningPoint.numConcatenations(5));
    _simulationFacade->testOnly_calcTimestepWithCellFunctions();

    auto actualData = _simulationFacade->getSimulationData();
    auto actualBoundConstructor = std::ranges::find_if(actualData._objects, [&](auto const& object) { return object._id == boundConstructor._id; });
    ASSERT_NE(actualData._objects.end(), actualBoundConstructor);
    EXPECT_EQ(5, actualBoundConstructor->getCellRef()._constructor->_numConcatenations);
}

TEST_P(GarbageCollectorTests_AllCleanupActions, cleanupAfterTimestep_memoryCellsWithMemoryNodes)
{
    auto cleanupAction = GetParam();

    // Create a genome with memory cell type nodes that have memory entries
    auto genome = GenomeDesc().genes({GeneDesc().nodes({
        NodeDesc().cellType(MemoryGenomeDesc().signalEntries({SignalEntryGenomeDesc()})),
        NodeDesc().cellType(MemoryGenomeDesc().signalEntries({SignalEntryGenomeDesc(), SignalEntryGenomeDesc(), SignalEntryGenomeDesc()})),
    })});

    auto data = ContentDesc().addCreature(
        {
            ObjectDesc().pos({100.0f, 100.0f}).type(CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc()}))),
            ObjectDesc().pos({101.0f, 100.0f}).type(CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc(), SignalEntryDesc()}))),
        },
        CreatureDesc(),
        genome);
    _simulationFacade->setSimulationData(data);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 1000000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
}
