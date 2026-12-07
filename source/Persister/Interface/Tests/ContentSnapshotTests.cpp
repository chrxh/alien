#include <bit>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

#include <gtest/gtest.h>

#include <Persister/Interface/ContentSnapshot.h>
#include <Persister/Interface/SerializerService.h>

TEST(ContentSnapshotTests, StreamsTheExistingFormatAndPreservesRuntimeBits)
{
    auto nan = std::bit_cast<float>(std::uint32_t(0x7fc12345));
    auto content = ContentDesc().objects({ObjectDesc().id(1).pos({nan, -0.0f}).type(CellDesc())});
    auto& serializer = SerializerService::get();
    auto expected = serializer.serializeContentSnapshot(content);
    std::ostringstream output(std::ios::binary);
    serializer.serializeContentSnapshot(content, output);
    EXPECT_EQ(expected, output.str());
    std::istringstream input(output.str(), std::ios::binary);
    EXPECT_EQ(expected, serializer.serializeContentSnapshot(serializer.deserializeContentSnapshot(input)));
    auto snapshot = ContentSnapshot::create(content);
    EXPECT_EQ(expected.size(), snapshot->getSize());
    std::ifstream file(snapshot->getPath(), std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    EXPECT_EQ(expected, bytes);
    for (int repetition = 0; repetition < 2; ++repetition)
    {
        EXPECT_EQ(expected, serializer.serializeContentSnapshot(snapshot->read()));
    }
    auto directory = snapshot->getPath().parent_path();
    file.close();
    snapshot.reset();
    EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST(ContentSnapshotTests, EnforcesCompressedSizeWithoutReplacingAnExistingSnapshot)
{
    auto content = ContentDesc().objects({ObjectDesc().id(1).type(SolidDesc().energy(42))});
    auto snapshot = ContentSnapshot::create(content);
    auto size = snapshot->getSize();
    ASSERT_GT(size, 0);
    EXPECT_THROW(snapshot = ContentSnapshot::create(content, size - 1), std::exception);
    EXPECT_EQ(content, snapshot->read());
    EXPECT_EQ(size, snapshot->getSize());
    EXPECT_NO_THROW(ContentSnapshot::create(content, size));
    EXPECT_THROW(ContentSnapshot::create(content, ContentSnapshot::MAX_COMPRESSED_BYTES + 1), std::invalid_argument);
}

TEST(ContentSnapshotTests, RejectsTruncatedOrMissingFiles)
{
    auto content = ContentDesc().objects({ObjectDesc().id(1)});
    auto snapshot = ContentSnapshot::create(content);
    std::filesystem::resize_file(snapshot->getPath(), snapshot->getSize() - 1);
    EXPECT_THROW(snapshot->read(), std::runtime_error);
    std::filesystem::remove(snapshot->getPath());
    EXPECT_THROW(snapshot->read(), std::exception);
}

TEST(ContentSnapshotTests, ReportsOutputStreamFailure)
{
    class FailedBuffer : public std::streambuf
    {
        std::streamsize xsputn(char const*, std::streamsize) override { return 0; }
    } buffer;
    std::ostream output(&buffer);
    EXPECT_THROW(SerializerService::get().serializeContentSnapshot(ContentDesc(), output), std::exception);
}
