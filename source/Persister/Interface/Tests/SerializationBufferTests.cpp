#include <array>
#include <filesystem>
#include <random>
#include <sstream>

#include <gtest/gtest.h>

#include <Persister/Interface/SerializationScope.h>
#include <Persister/Interface/ZstdStream.h>

namespace
{
    template <typename Archive, typename Value>
    void writeLegacyDescription(Archive& archive, Value const& value)
    {
        std::ostringstream stream(std::ios::binary);
        {
            cereal::PortableBinaryOutputArchive nested(stream);
            nested(value);
        }
        auto bytes = std::move(stream).str();
        archive(uint64_t(bytes.size()));
        archive(cereal::binary_data(bytes.data(), bytes.size()));
    }

    template <bool Legacy>
    struct BufferNode
    {
        std::string label;
        std::vector<uint8_t> payload;
        std::vector<BufferNode> children;

        bool operator==(BufferNode const&) const = default;

        template <typename Archive>
        void serialize(Archive& archive)
        {
            if constexpr (Legacy)
            {
                static_assert(Archive::is_saving::value);
                cereal::AttributeMap attributes;
                attributes.emplace(1, label);
                archive(attributes);
                archive(std::vector<int>{2, 3});
                writeLegacyDescription(archive, payload);
                writeLegacyDescription(archive, children);
            }
            else
            {
                auto scope = cereal::getSerializationScope(Archive::is_saving::value ? SerializationTask::Save : SerializationTask::Load, archive);
                scope.addMember(SerializationKey(1), label, std::string());
                scope.addDesc(SerializationKey(3), children);
                scope.addDesc(SerializationKey(2), payload);
            }
        }
    };

    template <bool Legacy>
    BufferNode<Legacy> makeNode(size_t payloadSize, int depth)
    {
        BufferNode<Legacy> node;
        node.label = "Node " + std::to_string(depth);
        node.payload.resize(payloadSize);
        for (size_t i = 0; i < payloadSize; ++i)
        {
            node.payload.at(i) = uint8_t((i * 131 + depth) % 251);
        }
        if (depth > 0)
        {
            node.children.push_back(makeNode<Legacy>(payloadSize / 2, depth - 1));
            node.children.push_back(makeNode<Legacy>(payloadSize / 3, depth - 1));
        }
        return node;
    }

    template <bool Legacy>
    std::string encode(BufferNode<Legacy> const& node)
    {
        SerializationContext context;
        std::ostringstream stream(std::ios::binary);
        {
            cereal::PortableBinaryOutputArchive archive(stream);
            archive(node);
        }
        context.throwOnFailure();
        return std::move(stream).str();
    }

    class FailingOutputBuffer : public std::streambuf
    {
        int sync() override { return -1; }
    };

    class LimitedReadBuffer : public std::stringbuf
    {
    public:
        explicit LimitedReadBuffer(std::string bytes)
            : std::stringbuf(std::move(bytes), std::ios::in | std::ios::binary)
        {}

    protected:
        std::streamsize xsgetn(char* destination, std::streamsize count) override
        {
            if (count > 64 * 1024)
            {
                throw std::runtime_error("A nested load requested an unbounded input transfer");
            }
            return std::stringbuf::xsgetn(destination, count);
        }
    };

    struct FailingDescription
    {
        template <typename Archive>
        void serialize(Archive&)
        {
            throw std::runtime_error("Description failure");
        }
    };
}

TEST(SerializationBufferTests, ChunkBoundariesKeepTheLegacyWireFormat)
{
    for (auto size : std::array<size_t, 17>{0, 1, 502, 503, 504, 1526, 1527, 1528, 65014, 65015, 65016, 130550, 130551, 130552, 196087, 196088, 250000})
    {
        SCOPED_TRACE(size);
        auto original = makeNode<false>(size, 0);
        auto encoded = encode(original);
        EXPECT_EQ(encode(makeNode<true>(size, 0)), encoded);
        std::istringstream stream(std::move(encoded), std::ios::binary);
        BufferNode<false> decoded;
        DeserializationContext context;
        cereal::PortableBinaryInputArchive archive(stream);
        archive(decoded);
        context.throwOnFailure();
        EXPECT_EQ(original, decoded);
    }
}

TEST(SerializationBufferTests, NestedDescriptionsKeepTheLegacyWireFormat)
{
    auto original = makeNode<false>(200000, 3);
    auto encoded = encode(original);
    EXPECT_EQ(encode(makeNode<true>(200000, 3)), encoded);
    std::istringstream stream(std::move(encoded), std::ios::binary);
    BufferNode<false> decoded;
    DeserializationContext context;
    cereal::PortableBinaryInputArchive archive(stream);
    archive(decoded);
    context.throwOnFailure();
    EXPECT_EQ(original, decoded);
}

TEST(SerializationBufferTests, LargeNestedInputUsesBoundedParentTransfers)
{
    auto original = makeNode<false>(2 * 1024 * 1024 + 1, 2);
    original.payload.at(65527) = 255;
    original.payload.at(65528) = 255;
    LimitedReadBuffer buffer(encode(original));
    std::istream stream(&buffer);
    DeserializationContext context;
    cereal::PortableBinaryInputArchive archive(stream);
    BufferNode<false> decoded;
    archive(decoded);
    context.throwOnFailure();
    EXPECT_EQ(original, decoded);
}

TEST(SerializationBufferTests, BigEndianParentKeepsIndependentNestedArchiveByteOrder)
{
    auto original = makeNode<false>(200000, 2);
    std::ostringstream encoded(std::ios::binary);
    {
        SerializationContext context;
        cereal::PortableBinaryOutputArchive archive(encoded, cereal::PortableBinaryOutputArchive::Options::BigEndian());
        archive(original);
        context.throwOnFailure();
    }
    LimitedReadBuffer buffer(std::move(encoded).str());
    std::istream stream(&buffer);
    DeserializationContext context;
    cereal::PortableBinaryInputArchive archive(stream);
    BufferNode<false> decoded;
    archive(decoded);
    context.throwOnFailure();
    EXPECT_EQ(original, decoded);
}

TEST(SerializationBufferTests, UnknownLargeDescriptionIsSkippedBeforeReadingTheKnownSibling)
{
    std::ostringstream encoded(std::ios::binary);
    {
        cereal::PortableBinaryOutputArchive archive(encoded);
        archive(cereal::AttributeMap{});
        archive(std::vector<int>{1, 2});
        writeLegacyDescription(archive, std::vector<uint8_t>(2 * 1024 * 1024 + 1, 37));
        writeLegacyDescription(archive, uint64_t(123456789));
    }
    LimitedReadBuffer buffer(std::move(encoded).str());
    std::istream stream(&buffer);
    DeserializationContext context;
    cereal::PortableBinaryInputArchive archive(stream);
    uint64_t sibling = 0;
    {
        auto scope = cereal::getSerializationScope(SerializationTask::Load, archive);
        scope.addDesc(SerializationKey(2), sibling);
    }
    context.throwOnFailure();
    EXPECT_EQ(123456789u, sibling);
}

TEST(SerializationBufferTests, UnreadNestedTailIsDiscardedWithoutConsumingTheNextParentValue)
{
    std::ostringstream payload(std::ios::binary);
    {
        cereal::PortableBinaryOutputArchive archive(payload);
        archive(uint64_t(123456789));
        auto tail = std::string(128 * 1024, 'x');
        archive(cereal::binary_data(tail.data(), tail.size()));
    }
    auto bytes = std::move(payload).str();
    std::ostringstream encoded(std::ios::binary);
    {
        cereal::PortableBinaryOutputArchive archive(encoded);
        archive(uint64_t(bytes.size()));
        archive(cereal::binary_data(bytes.data(), bytes.size()));
        archive(uint32_t(987654321));
    }
    LimitedReadBuffer source(std::move(encoded).str());
    std::istream stream(&source);
    cereal::PortableBinaryInputArchive archive(stream);
    uint64_t size = 0;
    archive(size);
    SerializationInputBuffer buffer(archive, size);
    std::istream nestedStream(&buffer);
    uint64_t value = 0;
    {
        cereal::PortableBinaryInputArchive nested(nestedStream);
        nested(value);
    }
    buffer.discardRemaining();
    uint32_t sibling = 0;
    archive(sibling);
    EXPECT_EQ(123456789u, value);
    EXPECT_EQ(987654321u, sibling);
}

TEST(SerializationBufferTests, NestedOverreadCannotConsumeTheNextParentValue)
{
    std::ostringstream encoded(std::ios::binary);
    {
        cereal::PortableBinaryOutputArchive archive(encoded);
        writeLegacyDescription(archive, uint64_t(123456789));
        archive(uint32_t(987654321));
    }
    std::istringstream stream(std::move(encoded).str(), std::ios::binary);
    cereal::PortableBinaryInputArchive archive(stream);
    uint64_t size = 0;
    archive(size);
    SerializationInputBuffer buffer(archive, size);
    std::istream nestedStream(&buffer);
    {
        cereal::PortableBinaryInputArchive nested(nestedStream);
        uint64_t value = 0;
        nested(value);
        EXPECT_EQ(123456789u, value);
        uint8_t extra = 0;
        EXPECT_THROW(nested(extra), cereal::Exception);
    }
    uint32_t sibling = 0;
    archive(sibling);
    EXPECT_EQ(987654321u, sibling);
}

TEST(SerializationBufferTests, TruncatedNestedInputFailsWithoutPoisoningTheNextLoad)
{
    auto original = makeNode<false>(200000, 2);
    auto bytes = encode(original);
    auto decode = [](std::string bytes)
    {
        std::istringstream stream(std::move(bytes), std::ios::binary);
        DeserializationContext context;
        cereal::PortableBinaryInputArchive archive(stream);
        BufferNode<false> decoded;
        archive(decoded);
        context.throwOnFailure();
        return decoded;
    };
    auto truncated = bytes.substr(0, bytes.size() - 1);
    EXPECT_THROW(decode(std::move(truncated)), std::exception);
    EXPECT_EQ(original, decode(std::move(bytes)));
}

TEST(SerializationBufferTests, SingleCharacterAndBulkWritesKeepAllBytesInBoundedChunks)
{
    SerializationBuffer buffer;
    std::ostream stream(&buffer);
    auto data = makeNode<false>(200000, 0).payload;
    for (size_t i = 0; i < 100000; ++i)
    {
        stream.put(char(data.at(i)));
    }
    stream.write(reinterpret_cast<char const*>(data.data() + 100000), data.size() - 100000);
    ASSERT_TRUE(stream);
    EXPECT_EQ(data.size(), buffer.getSize());
    std::vector<uint8_t> actual;
    buffer.forEachChunk(
        [&](std::span<char const> chunk)
        {
            EXPECT_LE(chunk.size(), 64 * 1024);
            actual.insert(actual.end(), chunk.begin(), chunk.end());
        });
    EXPECT_EQ(data, actual);
}

TEST(SerializationBufferTests, LargeNestedDescriptionsSpillWithoutChangingTheWireFormat)
{
    auto original = makeNode<false>(9 * 1024 * 1024, 2);
    auto encoded = encode(original);
    EXPECT_EQ(encode(makeNode<true>(9 * 1024 * 1024, 2)), encoded);
    std::istringstream stream(std::move(encoded), std::ios::binary);
    BufferNode<false> decoded;
    DeserializationContext context;
    cereal::PortableBinaryInputArchive archive(stream);
    archive(decoded);
    context.throwOnFailure();
    EXPECT_EQ(original, decoded);
}

TEST(SerializationBufferTests, SpillBoundaryRepeatsReadsAndAllowsAppendingAfterAConsumerException)
{
    auto data = makeNode<false>(200000, 0).payload;
    SerializationBuffer buffer(1024);
    std::ostream stream(&buffer);
    stream.write(reinterpret_cast<char const*>(data.data()), 1024);
    EXPECT_FALSE(buffer.isFileBacked());
    stream.put(char(data.at(1024)));
    ASSERT_TRUE(buffer.isFileBacked());
    stream.write(reinterpret_cast<char const*>(data.data() + 1025), data.size() - 1025);
    stream.flush();
    ASSERT_TRUE(stream);
    EXPECT_EQ(data.size(), buffer.getSize());
    auto read = [&]
    {
        std::vector<uint8_t> result;
        buffer.forEachChunk(
            [&](std::span<char const> chunk)
            {
                EXPECT_LE(chunk.size(), 64 * 1024);
                result.insert(result.end(), chunk.begin(), chunk.end());
            });
        return result;
    };
    EXPECT_EQ(data, read());
    EXPECT_EQ(data, read());
    EXPECT_THROW(buffer.forEachChunk([](std::span<char const>) { throw std::runtime_error("Consumer failure"); }), std::runtime_error);
    data.push_back(77);
    stream.put(char(77));
    ASSERT_TRUE(stream);
    EXPECT_EQ(data.size(), buffer.getSize());
    EXPECT_EQ(data, read());
}

TEST(SerializationBufferTests, TemporaryStorageIsRemovedAfterConsumerFailure)
{
    auto directory = std::filesystem::temp_directory_path() / ("alien-buffer-test-" + std::to_string(std::random_device{}()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    {
        SerializationBuffer buffer(512, directory);
        std::ostream stream(&buffer);
        stream << std::string(10000, 'x');
        ASSERT_TRUE(stream);
        ASSERT_TRUE(buffer.isFileBacked());
        EXPECT_THROW(buffer.forEachChunk([](std::span<char const>) { throw std::runtime_error("Consumer failure"); }), std::runtime_error);
    }
    EXPECT_TRUE(std::filesystem::is_empty(directory));
    std::filesystem::remove(directory);
}

TEST(SerializationBufferTests, MissingTemporaryDirectoryFailsInsteadOfGrowingMemoryWithoutABound)
{
    auto directory = std::filesystem::temp_directory_path() / ("alien-buffer-missing-" + std::to_string(std::random_device{}()));
    ASSERT_FALSE(std::filesystem::exists(directory));
    SerializationBuffer buffer(512, directory);
    std::ostream stream(&buffer);
    stream.exceptions(std::ios::badbit);
    EXPECT_THROW(stream << std::string(10000, 'x'), std::runtime_error);
    EXPECT_FALSE(stream);
    EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST(SerializationBufferTests, DeferredSaveFailureReachesTheCallerAndDoesNotPoisonTheNextSave)
{
    SerializationContext context;
    std::ostringstream stream(std::ios::binary);
    cereal::PortableBinaryOutputArchive archive(stream);
    FailingDescription value;
    {
        auto scope = cereal::getSerializationScope(SerializationTask::Save, archive);
        scope.addDesc(SerializationKey(1), value);
    }
    EXPECT_THROW(context.throwOnFailure(), std::runtime_error);
    EXPECT_NO_THROW(encode(makeNode<false>(10000, 1)));
}

TEST(SerializationBufferTests, CompressedFileCloseReportsFailureAndCleanupDoesNotThrow)
{
    auto filename = std::filesystem::temp_directory_path() / ("alien-close-test-" + std::to_string(std::random_device{}()) + ".tmp");
    {
        zstd::ofstream stream(filename);
        ASSERT_TRUE(stream.is_open());
        delete stream.rdbuf(new FailingOutputBuffer());
        EXPECT_THROW(stream.close(), std::ios_base::failure);
        EXPECT_FALSE(stream);
    }
    EXPECT_TRUE(std::filesystem::remove(filename));
}
