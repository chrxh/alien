#pragma once

#include <filesystem>
#include <vector>

#include <Base/Definitions.h>
#include <Base/RgbImage.h>

#include <Video/VideoEncoder.h>

#include "Mp4Writer.h"

// Lets the browser encode a video with H.264 (WebCodecs) and writes it into an MP4 file
class WebVideoEncoder : public VideoEncoder
{
public:
    // Throws an AlienException if the file cannot be created or if the browser cannot encode the video
    WebVideoEncoder(std::filesystem::path const& filename, IntVector2D const& resolution, int fps, int bitRate);
    ~WebVideoEncoder() override;

    void addFrame(RgbImage const& image) override;
    void finish() override;

private:
    void writeEncodedFrames();
    void checkError() const;

    Mp4Writer _file;
    int _fps = 0;
    int _encoderId = 0;
    int _numFrames = 0;
    std::vector<uint8_t> _pixels;
    std::vector<uint8_t> _encodedFrame;
};
