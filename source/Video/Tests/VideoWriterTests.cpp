#include <cstdlib>
#include <filesystem>
#include <fstream>

#include <gtest/gtest.h>

#include <Base/AlienExceptions.h>

#include <Video/VideoWriter.h>

class VideoWriterTests : public ::testing::Test
{
protected:
    // Media Foundation is part of Windows, other systems need an installed ffmpeg
    bool isEncoderAvailable() const
    {
#ifdef _WIN32
        return true;
#else
        auto filename = createFilename("alien-video-writer-availability.mp4");
        try
        {
            _VideoWriter writer(filename, {2, 2}, 1, 1000000);
            writer.cancel();
            return true;
        }
        catch (AlienException const&)
        {
            return false;
        }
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
    std::string header(8, '\0');
    stream.read(header.data(), header.size());
    EXPECT_EQ("ftyp", header.substr(4, 4));
    stream.close();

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

#ifndef _WIN32
TEST_F(VideoWriterTests, configuredEncoderWithSpacesAndQuotes_writesVideo)
{
    auto executable = std::getenv("ALIEN_FFMPEG");
    if (executable == nullptr || !std::filesystem::is_regular_file(executable))
    {
        GTEST_SKIP() << "Set ALIEN_FFMPEG to test the configured encoder path";
    }
    std::string original = executable;
    auto alias = createFilename("alien encoder's test executable");
    std::filesystem::create_symlink(original, alias);
    setenv("ALIEN_FFMPEG", alias.c_str(), 1);
    auto filename = createFilename("alien video's test.mp4");
    try
    {
        _VideoWriter writer(filename, {64, 48}, 60, 1000000);
        for (int frame = 0; frame < 60; ++frame)
        {
            writer.addFrame(createImage({64, 48}, frame));
        }
        writer.finish();
        EXPECT_GT(std::filesystem::file_size(filename), 0u);
    }
    catch (...)
    {
        setenv("ALIEN_FFMPEG", original.c_str(), 1);
        std::filesystem::remove(alias);
        std::filesystem::remove(filename);
        throw;
    }
    setenv("ALIEN_FFMPEG", original.c_str(), 1);
    std::filesystem::remove(alias);
    std::filesystem::remove(filename);
}

TEST_F(VideoWriterTests, invalidConfiguredEncoder_doesNotOverwriteDestination)
{
    auto configured = std::getenv("ALIEN_FFMPEG");
    std::optional<std::string> original = configured == nullptr ? std::nullopt : std::make_optional(std::string(configured));
    auto filename = createFilename("alien-video-writer-existing.mp4");
    {
        std::ofstream stream(filename);
        stream << "keep existing video";
    }
    setenv("ALIEN_FFMPEG", "/nonexistent/alien-ffmpeg", 1);
    EXPECT_THROW(_VideoWriter(filename, {64, 48}, 60, 1000000), AlienException);
    if (original)
    {
        setenv("ALIEN_FFMPEG", original->c_str(), 1);
    }
    else
    {
        unsetenv("ALIEN_FFMPEG");
    }
    std::ifstream stream(filename);
    std::string contents;
    std::getline(stream, contents);
    EXPECT_EQ(contents, "keep existing video");
    stream.close();
    std::filesystem::remove(filename);
}
#endif
