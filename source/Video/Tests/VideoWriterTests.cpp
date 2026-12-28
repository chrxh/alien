#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

#include <gtest/gtest.h>

#include <Base/AlienExceptions.h>

#include <Video/VideoWriter.h>

class VideoWriterTests : public ::testing::Test
{
protected:
    // Windows and browsers have an own encoder, other systems need an installed ffmpeg
    bool isEncoderAvailable() const
    {
#if defined(_WIN32) || defined(__EMSCRIPTEN__)
        return true;
#else
        return std::system("ffmpeg -version > /dev/null 2>&1") == 0;
#endif
    }

    std::filesystem::path createFilename(std::string const& name) const
    {
        auto result = std::filesystem::temp_directory_path() / name;
        std::filesystem::remove(result);
        return result;
    }

    RgbImage createImage(IntVector2D const& resolution, int frame) const
    {
        RgbImage result{.width = resolution.x, .height = resolution.y};
        for (int y = 0; y < resolution.y; ++y) {
            for (int x = 0; x < resolution.x; ++x) {
                result.pixels.emplace_back(static_cast<uint8_t>(x * 4 + frame));
                result.pixels.emplace_back(static_cast<uint8_t>(y * 4));
                result.pixels.emplace_back(static_cast<uint8_t>(128));
            }
        }
        return result;
    }

    uint32_t readUInt32(std::string const& data, size_t position) const
    {
        uint32_t result = 0;
        for (auto character : data.substr(position, 4)) {
            result = result * 256 + static_cast<uint8_t>(character);
        }
        return result;
    }

    // Returns the content of a box that lies in other boxes, e.g. the path moov, trak
    std::string getBoxContent(std::string const& data, std::vector<std::string> const& path) const
    {
        auto result = data;
        for (auto const& type : path) {
            size_t position = 0;
            size_t headerSize = 8;
            uint64_t size = 0;
            while (true) {
                if (position + headerSize > result.size()) {
                    return {};
                }
                size = readUInt32(result, position);
                if (size == 1) {
                    headerSize = 16;
                    size = static_cast<uint64_t>(readUInt32(result, position + 8)) << 32 | readUInt32(result, position + 12);
                }
                if (size < headerSize) {
                    return {};
                }
                if (result.substr(position + 4, 4) == type) {
                    break;
                }
                position += size;
                headerSize = 8;
            }
            result = result.substr(position + headerSize, size - headerSize);
        }
        return result;
    }
};

TEST_F(VideoWriterTests, oddResolution_isRejected)
{
    EXPECT_THROW(_VideoWriter(createFilename("alien-video-writer-test-odd.mp4"), {63, 48}, 30, 1000000), AlienException);
}

TEST_F(VideoWriterTests, fileThatCannotBeCreated_isReportedWithItsName)
{
    if (!isEncoderAvailable()) {
        GTEST_SKIP() << "ffmpeg is not installed";
    }

    auto filename = std::filesystem::temp_directory_path() / "alien-video-writer-non-existent-folder" / "video.mp4";
    try {
        _VideoWriter writer(filename, {64, 48}, 30, 1000000);
        ADD_FAILURE() << "The video should not be created in a folder that does not exist.";
    } catch (AlienException const& exception) {
        EXPECT_NE(std::string::npos, std::string(exception.what()).find(filename.string()));
    }
}

TEST_F(VideoWriterTests, writesMp4File)
{
    if (!isEncoderAvailable()) {
        GTEST_SKIP() << "ffmpeg is not installed";
    }
    auto filename = createFilename("alien-video-writer-test.mp4");
    IntVector2D resolution{64, 48};
    {
        _VideoWriter writer(filename, resolution, 30, 1000000);
        for (int frame = 0; frame < 30; ++frame) {
            writer.addFrame(createImage(resolution, frame));
        }
        writer.finish();
        EXPECT_FALSE(writer.getError().has_value());
    }

    ASSERT_TRUE(std::filesystem::exists(filename));
    std::ifstream stream(filename, std::ios::binary);
    std::string data(std::istreambuf_iterator<char>(stream), {});
    stream.close();
    EXPECT_EQ("ftyp", data.substr(4, 4));

    // The header of a box with version 1 is longer because it has 64 bit times
    auto mediaHeader = getBoxContent(data, {"moov", "trak", "mdia", "mdhd"});
    ASSERT_FALSE(mediaHeader.empty());
    auto ticksPerSecond = readUInt32(mediaHeader, mediaHeader.at(0) == 1 ? 20 : 12);
    uint32_t numFrames = 0;
    uint32_t duration = 0;
    auto durations = getBoxContent(data, {"moov", "trak", "mdia", "minf", "stbl", "stts"});
    for (size_t position = 8; position < durations.size(); position += 8) {
        numFrames += readUInt32(durations, position);
        duration += readUInt32(durations, position) * readUInt32(durations, position + 4);
    }
    EXPECT_EQ(30, numFrames);
    EXPECT_EQ(ticksPerSecond, duration);
    EXPECT_EQ(30, readUInt32(getBoxContent(data, {"moov", "trak", "mdia", "minf", "stbl", "stsz"}), 8));

    std::filesystem::remove(filename);
}

TEST_F(VideoWriterTests, cancel_removesFile)
{
    if (!isEncoderAvailable()) {
        GTEST_SKIP() << "ffmpeg is not installed";
    }
    auto filename = createFilename("alien-video-writer-test-cancelled.mp4");
    IntVector2D resolution{64, 48};
    {
        _VideoWriter writer(filename, resolution, 30, 1000000);
        writer.addFrame(createImage(resolution, 0));
        writer.cancel();
        EXPECT_FALSE(writer.getError().has_value());
    }

    EXPECT_FALSE(std::filesystem::exists(filename));
}
