#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

#include <Engine/Interface/GeometryBuffers.h>

namespace
{
    class TestGeometryBuffers : public _GeometryBuffers
    {
    public:
        bool isMemoryShareable() const override { return false; }
        SharedGeometryMemory shareMemory(GeometryBufferType type) override { return {}; }

        void upload(GeometryBufferType type, void const* data, uint64_t sizeInBytes) override {}
        void download(GeometryBufferType type, void* data, uint64_t sizeInBytes) const override {}

        std::optional<GeometryBufferType> failingType;

    protected:
        void reallocate(GeometryBufferType type, uint64_t sizeInBytes) override
        {
            if (failingType == type) {
                throw std::runtime_error("Out of memory");
            }
        }
    };
}

class GeometryBuffersTests : public ::testing::Test
{
public:
    GeometryBuffersTests() = default;
    virtual ~GeometryBuffersTests() = default;

protected:
    TestGeometryBuffers _geometryBuffers;
};

TEST_F(GeometryBuffersTests, growth_changesAllocationId)
{
    _geometryBuffers.updateNumObjects({});
    auto capacity = _geometryBuffers.getCapacity(GeometryBufferType_Objects);
    auto allocationId = _geometryBuffers.getAllocationId(GeometryBufferType_Objects);

    _geometryBuffers.updateNumObjects({.objects = capacity});

    EXPECT_GT(_geometryBuffers.getCapacity(GeometryBufferType_Objects), capacity);
    EXPECT_NE(allocationId, _geometryBuffers.getAllocationId(GeometryBufferType_Objects));
    EXPECT_EQ(capacity, _geometryBuffers.getNumObjects().objects);
}

TEST_F(GeometryBuffersTests, failedGrowth_keepsBuffer)
{
    _geometryBuffers.updateNumObjects({});
    auto capacity = _geometryBuffers.getCapacity(GeometryBufferType_Objects);
    auto allocationId = _geometryBuffers.getAllocationId(GeometryBufferType_Objects);

    _geometryBuffers.failingType = GeometryBufferType_Objects;
    EXPECT_THROW(_geometryBuffers.updateNumObjects({.objects = capacity}), std::runtime_error);

    EXPECT_EQ(capacity, _geometryBuffers.getCapacity(GeometryBufferType_Objects));
    EXPECT_EQ(allocationId, _geometryBuffers.getAllocationId(GeometryBufferType_Objects));
    EXPECT_EQ(0u, _geometryBuffers.getNumObjects().objects);
}

TEST(HostGeometryViewTests, BorrowedDataSharesStorageAndRetainsItsOwner)
{
    auto buffers = _HostGeometryViewBuffers::create();
    auto views = std::dynamic_pointer_cast<_HostGeometryViewBuffers>(buffers);
    auto objects = std::make_shared<std::vector<ObjectVertexData>>(1);
    objects->at(0).pos[0] = 17;
    std::weak_ptr<void const> lifetime = objects;
    buffers->updateNumObjects({.objects = 1});
    views->borrowData(GeometryBufferType_Objects, std::as_bytes(std::span(*objects)), objects);
    // Mutating the fixture demonstrates that borrowing did not create a copy.
    objects->at(0).pos[0] = 29;
    EXPECT_FLOAT_EQ(29, buffers->getCellData().at(0).pos[0]);
    objects.reset();
    EXPECT_FALSE(lifetime.expired());
    EXPECT_FLOAT_EQ(29, buffers->getCellData().at(0).pos[0]);
    views->clearBorrowedData();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_THROW(buffers->getCellData(), std::out_of_range);
}

TEST(HostGeometryViewTests, UploadOwnsTemporaryDataAndReplacesBorrowedStorage)
{
    auto buffers = _HostGeometryViewBuffers::create();
    auto views = std::dynamic_pointer_cast<_HostGeometryViewBuffers>(buffers);
    buffers->updateNumObjects({.objects = 1});
    auto objects = std::make_shared<std::vector<ObjectVertexData>>(1);
    std::weak_ptr<void const> lifetime = objects;
    views->borrowData(GeometryBufferType_Objects, std::as_bytes(std::span(*objects)), objects);
    objects.reset();
    {
        ObjectVertexData object{};
        object.pos[0] = 41;
        buffers->upload(GeometryBufferType_Objects, &object, sizeof(object));
        object.pos[0] = -1;
        EXPECT_TRUE(lifetime.expired());
    }
    EXPECT_FLOAT_EQ(41, buffers->getCellData().at(0).pos[0]);
    views->clearBorrowedData();
    EXPECT_FLOAT_EQ(41, buffers->getCellData().at(0).pos[0]);
    ObjectVertexData object{};
    EXPECT_THROW(views->borrowData(GeometryBufferType_Objects, std::as_bytes(std::span(&object, 1)), {}), std::invalid_argument);
    std::array<std::byte, sizeof(ObjectVertexData) + 1> oversized{};
    EXPECT_THROW(buffers->download(GeometryBufferType_Objects, oversized.data(), oversized.size()), std::out_of_range);
    buffers->updateNumObjects({});
    EXPECT_TRUE(buffers->getCellData().empty());
}
