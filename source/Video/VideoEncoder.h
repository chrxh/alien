#pragma once

#include <Base/RgbImage.h>

// Encodes the images of a video and writes them into a file. Errors are reported as exceptions.
class VideoEncoder
{
public:
    virtual ~VideoEncoder() = default;

    virtual void addFrame(RgbImage const& image) = 0;
    virtual void finish() = 0;
};
