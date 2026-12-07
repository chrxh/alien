#include <chrono>
#include <stdexcept>
#include <thread>
#include <future>

#include <gtest/gtest.h>

#include <Engine/Interface/AsyncGeometryTransfer.h>
#include <Engine/Interface/SimulationGeometryExtractor.h>

namespace
{
    AsyncGeometryTransfer::Result awaitResult(AsyncGeometryTransfer& transfer)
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
        throw std::runtime_error("The geometry producer did not finish");
    }
}

TEST(AsyncGeometryTransferTests, pendingWorkDoesNotBlockPollingOrQueueAnotherProducer)
{
    AsyncGeometryTransfer transfer;
    std::promise<void> entered;
    std::promise<void> release;
    auto released = release.get_future();
    bool first = transfer.start(
        7,
        {},
        [&](GeometryBuffers const&, GeometryRequest const&)
        {
            entered.set_value();
            released.wait();
        });
    entered.get_future().wait();
    auto result = transfer.poll();
    bool second = transfer.start(8, {}, [](GeometryBuffers const&, GeometryRequest const&) {});
    release.set_value();
    auto completed = awaitResult(transfer);
    EXPECT_TRUE(first);
    EXPECT_FALSE(result.has_value());
    EXPECT_FALSE(second);
    EXPECT_EQ(7, completed.sessionId);
    EXPECT_FALSE(transfer.isPending());
}

TEST(AsyncGeometryTransferTests, reusesBuffersWithinASessionAndClearsThemForANewSession)
{
    AsyncGeometryTransfer transfer;
    GeometryRequest request{.visibleWorldRect = {{1, 2}, {3, 4}}};
    transfer.start(
        7,
        request,
        [](GeometryBuffers const& buffers, GeometryRequest const& request)
        {
            buffers->updateNumObjects({.objects = 1});
            ObjectVertexData object{};
            object.pos[0] = request.visibleWorldRect.topLeft.x;
            buffers->upload(GeometryBufferType_Objects, &object, sizeof(object));
        });
    auto first = awaitResult(transfer);
    EXPECT_FLOAT_EQ(1, first.buffers->getCellData().at(0).pos[0]);
    transfer.start(7, {}, [](GeometryBuffers const&, GeometryRequest const&) {});
    auto second = awaitResult(transfer);
    EXPECT_EQ(first.buffers, second.buffers);
    transfer.start(8, {}, [](GeometryBuffers const&, GeometryRequest const&) {});
    auto nextSession = awaitResult(transfer);
    EXPECT_NE(first.buffers, nextSession.buffers);
    EXPECT_EQ(0, nextSession.buffers->getNumObjects().objects);
}

TEST(AsyncGeometryTransferTests, retainsProducerErrorsAndWaitsBeforeShutdown)
{
    AsyncGeometryTransfer transfer;
    transfer.start(7, {}, [](GeometryBuffers const&, GeometryRequest const&) { throw std::runtime_error("Geometry extraction failed"); });
    auto failed = awaitResult(transfer);
    ASSERT_TRUE(failed.exception);
    EXPECT_THROW(std::rethrow_exception(failed.exception), std::runtime_error);
    transfer.start(7, {}, [](GeometryBuffers const& buffers, GeometryRequest const&) { buffers->updateNumObjects({.locations = 1}); });
    transfer.finish();
    EXPECT_FALSE(transfer.isPending());
    EXPECT_EQ(1, failed.buffers->getNumObjects().locations);
}

TEST(AsyncGeometryTransferTests, CachedBorrowedSnapshotSurvivesNoOpProducerAndShutdown)
{
    AsyncGeometryTransfer transfer;
    SimulationGeometryExtractor extractor;
    ContentDesc scene;
    scene._objects.push_back(ObjectDesc().id(1).pos({17, 19}).type(SolidDesc()));
    SettingsForSimulation settings{128, 128, {}, {}};
    GeometryRequest request{.visibleWorldRect = {{0, 0}, {128, 128}}};
    transfer.start(7, request, [&](GeometryBuffers const& buffers, GeometryRequest const& request)
    {
        extractor.copy(buffers, scene, settings, 0, request);
    });
    auto first = awaitResult(transfer);
    ASSERT_FALSE(first.exception);
    EXPECT_FLOAT_EQ(17, first.buffers->getCellData().at(0).pos[0]);
    transfer.start(7, request, [](GeometryBuffers const&, GeometryRequest const&) {});
    auto cached = awaitResult(transfer);
    EXPECT_EQ(first.buffers, cached.buffers);
    EXPECT_FLOAT_EQ(17, cached.buffers->getCellData().at(0).pos[0]);
    extractor.reset();
    transfer.finish();
    EXPECT_FLOAT_EQ(19, cached.buffers->getCellData().at(0).pos[1]);
}
