#include <algorithm>
#include <functional>

#include <gtest/gtest.h>

#include <Base/AlienExceptions.h>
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

class GarbageCollectorTests_LimitedMemory : public GarbageCollectorTests
{
public:
    GarbageCollectorTests_LimitedMemory() { resetSimulation(); }

    ~GarbageCollectorTests_LimitedMemory()
    {
        _simulationFacade->testOnly_setAvailableMemory(UnlimitedMemory);
        resetSimulation();
    }

protected:
    static auto constexpr UnlimitedMemory = 1ull << 40;

    // The arrays get their initial capacities again
    void resetSimulation()
    {
        _simulationFacade->closeSimulation();
        _simulationFacade->newSimulation(0, {1000, 1000}, _parameters);
    }

    void addObjects()
    {
        RealVector2D center{500.0f, toFloat(_numObjects) / 40};
        _simulationFacade->addAndSelectSimulationData(
            CreatorService::get().createRectangle(CreatorService::ObjectProperties().material(CreationMaterial_FreeCell), center, {200, 5}, 5.0f));
        _numObjects += 1000;
    }

    // Without any available memory, the simulation can grow up to the limit of its arrays
    void addObjectsUpToLimit(uint64_t availableMemory = 0)
    {
        addObjects();
        _simulationFacade->testOnly_setAvailableMemory(availableMemory);
        EXPECT_THROW(while (_numObjects < 100000) { addObjects(); }, MemoryAllocationException);
    }

    // The function must not change the simulation until the available memory suffices
    void executeWithIncreasingMemory(std::function<void()> const& func)
    {
        auto data = _simulationFacade->getSimulationData();
        auto isExecuted = false;
        auto numFailures = 0;
        for (auto availableMemory = 0ull; !isExecuted && availableMemory < 1ull << 30; availableMemory += 1ull << 24) {
            _simulationFacade->testOnly_setAvailableMemory(availableMemory);
            try {
                func();
                isExecuted = true;
            } catch (MemoryAllocationException const&) {
                ++numFailures;
            }
            _simulationFacade->testOnly_setAvailableMemory(UnlimitedMemory);
            EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
            if (!isExecuted) {
                EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
            }
        }
        EXPECT_TRUE(isExecuted);
        EXPECT_GT(numFailures, 0);
    }

    int _numObjects = 0;
};

TEST_F(GarbageCollectorTests_LimitedMemory, resizeArrays)
{
    auto data = CreatorService::get().createHexagon(CreatorService::ObjectProperties(), {100.0f, 100.0f}, 10, 1.0f);
    _simulationFacade->setSimulationData(data);

    executeWithIncreasingMemory([&] { _simulationFacade->testOnly_resizeArrays({.objectArray = 10000, .energyArray = 10000, .heap = 10000000}); });

    EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
}

TEST_F(GarbageCollectorTests_LimitedMemory, growingSimulation)
{
    for (int i = 0; i < MAX_COLORS; ++i) {
        _parameters.radiationType1_strength.baseValue[i] = 0.001f;
    }
    _simulationFacade->setSimulationParameters(_parameters);

    addObjectsUpToLimit();

    // The arrays are enlarged less than usual with little available memory
    _simulationFacade->testOnly_setAvailableMemory(10ull << 20);
    addObjects();

    _simulationFacade->testOnly_setAvailableMemory(0);
    EXPECT_THROW(_simulationFacade->calcTimesteps(1000), MemoryAllocationException);
    auto timestep = _simulationFacade->getCurrentTimestep();
    EXPECT_THROW(_simulationFacade->calcTimesteps(1), MemoryAllocationException);
    EXPECT_EQ(timestep, _simulationFacade->getCurrentTimestep());

    _simulationFacade->testOnly_setAvailableMemory(UnlimitedMemory);
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
    EXPECT_EQ(_numObjects, toInt(_simulationFacade->getSimulationData()._objects.size()));

    // The simulation can continue after objects have been removed
    _simulationFacade->testOnly_setAvailableMemory(0);
    _simulationFacade->setSelection({0, 0}, {1000.0f, 1000.0f});
    _simulationFacade->removeSelectedObjects(true);
    _simulationFacade->calcTimesteps(1);
    EXPECT_EQ(timestep + 1, _simulationFacade->getCurrentTimestep());
}

TEST_F(GarbageCollectorTests_LimitedMemory, saveAndLoadSimulation)
{
    addObjectsUpToLimit(50ull << 20);

    auto data = _simulationFacade->getSimulationData();
    resetSimulation();
    _simulationFacade->setSimulationData(data);

    EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
}

TEST_F(GarbageCollectorTests_LimitedMemory, replaceObjects)
{
    addObjectsUpToLimit();

    // The download also provides the memory for the following uploads
    _simulationFacade->testOnly_setAvailableMemory(UnlimitedMemory);
    auto data = _simulationFacade->getSimulationData();

    // The memory of the replaced objects can be used again
    _simulationFacade->testOnly_setAvailableMemory(0);
    _simulationFacade->setSelection({0, 0}, {1000.0f, 1000.0f});
    _simulationFacade->replaceSelectedObjects(ContentDesc(data));
    _simulationFacade->setSimulationData(data);

    _simulationFacade->testOnly_setAvailableMemory(UnlimitedMemory);
    auto largeData = data;
    largeData.add(
        CreatorService::get().createRectangle(CreatorService::ObjectProperties().material(CreationMaterial_FreeCell), {500.0f, 500.0f}, {200, 500}, 1.0f));
    executeWithIncreasingMemory([&] {
        _simulationFacade->setSelection({0, 0}, {1000.0f, 1000.0f});
        _simulationFacade->replaceSelectedObjects(ContentDesc(largeData));
    });
    EXPECT_EQ(largeData._objects.size(), _simulationFacade->getSimulationData()._objects.size());

    resetSimulation();
    _simulationFacade->setSimulationData(data);
    executeWithIncreasingMemory([&] { _simulationFacade->setSimulationData(largeData); });
    EXPECT_TRUE(compare(largeData, _simulationFacade->getSimulationData()));
}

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
    std::vector<ObjectDesc> cells;
    for (int i = 0; i < 50; ++i) {
        cells.emplace_back(ObjectDesc().pos({200.0f + toFloat(i), 100.0f}).type(CellDesc().cellType(MemoryDesc().signalEntries({SignalEntryDesc()}))));
    }
    auto genome = GenomeDesc().genes({GeneDesc().nodes({NodeDesc().cellType(MemoryGenomeDesc().signalEntries({SignalEntryGenomeDesc()})), NodeDesc()})});
    data.addCreature(cells, CreatureDesc(), genome);

    auto dataWithRemovedObjects = CreatorService::get().createHexagon(CreatorService::ObjectProperties(), {500.0f, 500.0f}, 10, 1.0f);
    dataWithRemovedObjects.add(ContentDesc(data), false);
    _simulationFacade->setSimulationData(dataWithRemovedObjects);
    _simulationFacade->setSelection({450.0f, 450.0f}, {550.0f, 550.0f});
    _simulationFacade->removeSelectedObjects(true);

    switch (cleanupAction) {
    case CleanupAction::CleanupAfterTimestep:
        _simulationFacade->testOnly_cleanupAfterTimestep();
        break;
    case CleanupAction::CleanupAfterDataManipulation:
        _simulationFacade->testOnly_cleanupAfterDataManipulation();
        break;
    case CleanupAction::ResizeArrays:
        _simulationFacade->testOnly_resizeArrays(ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 10000000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
    EXPECT_TRUE(compare(data, _simulationFacade->getSimulationData()));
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
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 10000000, .spawningPointArray = 100000});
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
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 10000000, .spawningPointArray = 100000});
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
            ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 10000000, .spawningPointArray = 100000});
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
        _simulationFacade->testOnly_resizeArrays(ArraySizesForGpuEntities{.objectArray = 1000, .energyArray = 1000, .heap = 10000000});
        break;
    }
    EXPECT_TRUE(_simulationFacade->testOnly_isDataValid());
}
