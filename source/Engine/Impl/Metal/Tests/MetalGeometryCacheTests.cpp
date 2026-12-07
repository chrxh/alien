#include <array>
#include <chrono>
#include <cstring>
#include <future>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <Engine/Interface/AsyncGeometryTransfer.h>
#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Impl/SimulationFacadeImpl.h>

namespace
{
    class CountingGeometryBuffers : public _GeometryBuffers
    {
    public:
        int uploads = 0;

        bool isMemoryShareable() const override { return false; }
        SharedGeometryMemory shareMemory(GeometryBufferType) override { return {}; }

        void upload(GeometryBufferType type, void const* data, uint64_t size) override
        {
            ++uploads;
            std::memcpy(_storage.at(type).data(), data, size);
        }

        void download(GeometryBufferType type, void* data, uint64_t size) const override { std::memcpy(data, _storage.at(type).data(), size); }

    protected:
        void reallocate(GeometryBufferType type, uint64_t size) override { _storage.at(type).resize(size); }

    private:
        std::array<std::vector<uint8_t>, GeometryBufferType_Count> _storage;
    };
}

TEST(MetalGeometryCacheTests, PausedFramesReuseGeometryAndChangesRemainVisible)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {128, 128}, {});
    auto content = ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).vel({0.1f, 0}).type(SolidDesc())});
    facade.setSimulationData(content);
    auto buffers = std::make_shared<CountingGeometryBuffers>();
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    auto render = [&] { facade.tryCopyBuffersFromCudaToRenderer(buffers, request); };
    render();
    ASSERT_EQ(1, buffers->getCellData().size());
    auto uploads = buffers->uploads;
    ASSERT_GT(uploads, 0);
    for (int i = 0; i < 100; ++i)
    {
        render();
    }
    EXPECT_EQ(uploads, buffers->uploads);
    EXPECT_EQ(0, facade.getCurrentTimestep());

    facade.switchSelection({20, 20}, 1);
    render();
    EXPECT_EQ(1, buffers->getSelectedObjectData().size());
    facade.removeSelection();
    render();
    EXPECT_TRUE(buffers->getSelectedObjectData().empty());

    auto parameters = facade.getSimulationParameters();
    parameters.objectColoring.value = ColorVector<CellColoring>::uniform(CellColoring_None);
    facade.setSimulationParameters(parameters, {});
    render();
    auto vertex = buffers->getCellData().at(0);
    EXPECT_FLOAT_EQ(vertex.color[0], vertex.color[1]);
    EXPECT_FLOAT_EQ(vertex.color[1], vertex.color[2]);

    request.visibleWorldRect = {{60, 60}, {80, 80}};
    render();
    EXPECT_TRUE(buffers->getCellData().empty());
    request.visibleWorldRect = {{0, 0}, {128, 128}};
    request.shadowGrid = {{0, 0}, 2, {64, 64}};
    render();
    EXPECT_EQ(4096, buffers->getShadowGridData().size());
    EXPECT_EQ(1, buffers->getCellData().size());

    content._objects.at(0)._pos.x = 25;
    facade.setSimulationData(content);
    render();
    EXPECT_FLOAT_EQ(25, buffers->getCellData().at(0).pos[0]);
    facade.calcTimesteps(1);
    render();
    EXPECT_GT(buffers->getCellData().at(0).pos[0], 25);
    uploads = buffers->uploads;
    facade.setCurrentTimestep(100);
    render();
    EXPECT_GT(buffers->uploads, uploads);

    buffers = std::make_shared<CountingGeometryBuffers>();
    render();
    EXPECT_GT(buffers->uploads, 0);
    EXPECT_EQ(1, buffers->getCellData().size());
    facade.clear();
    render();
    EXPECT_TRUE(buffers->getCellData().empty());
    EXPECT_THROW(facade.tryCopyBuffersFromCudaToRenderer({}, request), std::invalid_argument);
}

TEST(MetalGeometryCacheTests, RuntimeFreeCellAttacksAndSelectionsRemainVisible)
{
    SimulationParameters parameters;
    parameters.friction.baseValue = 0;
    parameters.innerFriction.value = 0;
    parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
    parameters.attackerStrength.value = 0.1f;
    parameters.attackerRadius.value = ColorVector<float>::uniform(3.5f);
    parameters.attackerEnergyCost.baseValue = ColorVector<float>::uniform(0);
    parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
    parameters.particleTransformationAllowed.value = false;
    auto content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20}).type(
        CellDesc().rawEnergy(0).usableEnergy(1000).cellType(AttackerDesc().mode(AttackFreeCellDesc())).neuralNetwork(NeuralNetDesc().bias(0, 1)))});
    content._objects.push_back(ObjectDesc().id(2000).pos({20, 23}).type(FreeCellDesc().energy(100)));
    content._energies.push_back(EnergyDesc().id(3000).pos({40, 40}).energy(350));
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, parameters);
    facade.setSimulationDataOwned(std::move(content));
    facade.calcTimesteps(1);
    auto data = facade.getSimulationData();
    EXPECT_LT(data._objects.at(1).getFreeCellRef()._energy, 100);
    auto buffers = _HostGeometryBuffers::create();
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {64, 64}}};
    auto render = [&] { facade.tryCopyBuffersFromCudaToRenderer(buffers, request); };
    render();
    ASSERT_EQ(2, buffers->getAttackEventData().size());
    EXPECT_TRUE(buffers->getSelectedObjectData().empty());
    facade.switchSelection(data._objects.at(1)._pos, 0.25f);
    facade.swapSelection({40, 40}, 0.25f);
    render();
    EXPECT_EQ(2, buffers->getAttackEventData().size());
    EXPECT_EQ(2, buffers->getSelectedObjectData().size());
    facade.removeSelection();
    render();
    EXPECT_EQ(2, buffers->getAttackEventData().size());
    EXPECT_TRUE(buffers->getSelectedObjectData().empty());
}

TEST(MetalGeometryCacheTests, BackgroundGeometryUsesTheProductionWorkerAndResetsAcrossSessions)
{
    auto facade = std::make_shared<_SimulationFacadeImpl>();
    SimulationParameters parameters;
    parameters.friction.baseValue = 0;
    facade->newSimulation(0, {64, 64}, parameters);
    facade->setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(SolidDesc())}));
    facade->setTpsRestriction(15);
    facade->runSimulation();
    AsyncGeometryTransfer transfer;
    auto copy = [facade](GeometryBuffers const& buffers, GeometryRequest const& request) { facade->tryCopyBuffersFromCudaToRenderer(buffers, request); };
    auto collect = [&]
    {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (auto result = transfer.poll())
            {
                return *result;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        throw std::runtime_error("The background geometry transfer did not finish");
    };
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {64, 64}}};
    transfer.start(facade->getSessionId(), request, copy);
    auto first = collect();
    facade->pauseSimulation();
    ASSERT_FALSE(first.exception);
    ASSERT_EQ(1, first.buffers->getCellData().size());
    EXPECT_FLOAT_EQ(20, first.buffers->getCellData().at(0).pos[0]);
    facade->closeSimulation();
    facade->newSimulation(0, {64, 64}, parameters);
    transfer.start(facade->getSessionId(), request, copy);
    auto nextSession = collect();
    ASSERT_FALSE(nextSession.exception);
    EXPECT_NE(first.sessionId, nextSession.sessionId);
    EXPECT_NE(first.buffers, nextSession.buffers);
    EXPECT_TRUE(nextSession.buffers->getCellData().empty());
}

TEST(MetalGeometryCacheTests, RenderRequestsCompleteWhenPhysicsExceedsTheTpsInterval)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, {});
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(SolidDesc())}));
    facade.setTpsRestriction(1000000);
    facade.runSimulation();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade.getCurrentTimestep() < 2 && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    auto initial = facade.getCurrentTimestep();
    auto buffers = _HostGeometryViewBuffers::create();
    facade.tryCopyBuffersFromCudaToRenderer(buffers, {.visibleWorldRect = {{0, 0}, {64, 64}}});
    auto counts = buffers->getNumObjects();
    facade.pauseSimulation();
    ASSERT_GT(initial, 0);
    EXPECT_EQ(1, counts.objects);
    EXPECT_FALSE(facade.isSimulationRunning());
}

TEST(MetalGeometryCacheTests, FailedAndConcurrentGeometryRequestsReleaseThePhysicsWorker)
{
    _SimulationFacadeImpl facade;
    facade.newSimulation(0, {64, 64}, {});
    facade.setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({20, 20}).type(SolidDesc())}));
    facade.setTpsRestriction(1000000);
    facade.runSimulation();
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {64, 64}}};
    EXPECT_THROW(facade.tryCopyBuffersFromCudaToRenderer({}, request), std::invalid_argument);
    auto first = _HostGeometryViewBuffers::create();
    auto second = _HostGeometryViewBuffers::create();
    auto producer = std::async(std::launch::async, [&] { facade.tryCopyBuffersFromCudaToRenderer(first, request); });
    facade.tryCopyBuffersFromCudaToRenderer(second, request);
    producer.get();
    auto initial = facade.getCurrentTimestep();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (facade.getCurrentTimestep() <= initial && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    facade.pauseSimulation();
    EXPECT_EQ(1, first->getNumObjects().objects);
    EXPECT_EQ(1, second->getNumObjects().objects);
    EXPECT_GT(facade.getCurrentTimestep(), initial);
}
