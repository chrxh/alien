#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>
#include <span>

#include <Base/Definitions.h>

// Writes a video that has been encoded with H.264 into an MP4 file. The frames are written as they arrive, only their positions are kept.
class Mp4Writer
{
public:
    // Throws an AlienException if the file cannot be created
    Mp4Writer(std::filesystem::path const& filename, IntVector2D const& resolution, int fps);

    // Removes the file if it has not been finished since no player could open it
    ~Mp4Writer();

    // The frames are added in the order of their decoding. The index tells their position in the video.
    void addFrame(std::span<uint8_t const> data, int index, bool isKeyFrame);

    // The decoder configuration is the content of the avcC box
    void finish(std::span<uint8_t const> decoderConfiguration);

private:
    struct Frame
    {
        uint64_t offset = 0;
        uint32_t size = 0;
        int index = 0;
        bool isKeyFrame = false;
    };

    void write(std::span<uint8_t const> data);
    std::vector<uint8_t> createIndex(std::span<uint8_t const> decoderConfiguration) const;

    std::filesystem::path _filename;
    IntVector2D _resolution;
    int _fps = 0;
    std::ofstream _stream;
    uint64_t _size = 0;
    std::vector<Frame> _frames;
    bool _finished = false;
};
