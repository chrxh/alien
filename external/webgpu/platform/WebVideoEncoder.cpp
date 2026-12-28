#include "WebVideoEncoder.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <format>
#include <span>

#include <emscripten.h>

#include <Base/AlienExceptions.h>

#include "Threads.h"

EM_JS_DEPS(video_encoder, "$stringToUTF8");

// clang-format off
// Returns 0 if the browser cannot encode such a video. The software encoder supports more resolutions and frame rates than the graphics cards
// and also works on in hidden pages.
EM_ASYNC_JS(int, video_encoder_open, (int width, int height, int fps, int bitRate), {
    for (const hardwareAcceleration of ["prefer-software", "no-preference"]) {
        const configuration = { codec: "avc1.640034", width, height, framerate: fps, bitrate: bitRate, avc: { format: "avc" }, hardwareAcceleration };
        const support = await globalThis.VideoEncoder?.isConfigSupported(configuration).catch(() => null);
        if (!support?.supported) {
            continue;
        }
        const video = { encodedFrames: [], decoderConfiguration: new Uint8Array(0), error: "", onProgress: () => {} };
        video.encoder = new VideoEncoder({
            output: (frame, metadata) => {
                video.encodedFrames.push(frame);
                const description = metadata?.decoderConfig?.description;
                if (description) {
                    video.decoderConfiguration = new Uint8Array(description.buffer ?? description, description.byteOffset ?? 0, description.byteLength);
                }
            },
            error: (error) => {
                video.error ||= String(error);
                video.onProgress();
            },
        });
        video.encoder.ondequeue = () => video.onProgress();
        video.encoder.configure(configuration);
        const videos = globalThis.alienVideos ??= new Map();
        const id = Math.max(0, ...videos.keys()) + 1;
        videos.set(id, video);
        return id;
    }
    return 0;
});

EM_JS(void, video_encoder_close, (int id), {
    const encoder = globalThis.alienVideos.get(id).encoder;
    if (encoder.state !== "closed") {
        encoder.close();
    }
    globalThis.alienVideos.delete(id);
});

// Waits while the encoder lags behind
EM_ASYNC_JS(void, video_encoder_add_frame, (int id, void const* pixels, int width, int height, double timestamp, double duration, int isKeyFrame), {
    const video = globalThis.alienVideos.get(id);
    const data = HEAPU8.subarray(pixels >>> 0, (pixels >>> 0) + width * height * 4);
    try {
        const frame = new VideoFrame(data, { format: "RGBX", codedWidth: width, codedHeight: height, timestamp, duration });
        video.encoder.encode(frame, { keyFrame: isKeyFrame !== 0 });
        frame.close();
    } catch (error) {
        video.error ||= String(error);
    }
    while (video.encoder.encodeQueueSize > 2 && !video.error) {
        await new Promise((resolve) => video.onProgress = resolve);
    }
});

EM_ASYNC_JS(void, video_encoder_flush, (int id), {
    const video = globalThis.alienVideos.get(id);
    await video.encoder.flush().catch((error) => video.error ||= String(error));
});

// Returns 0 if there is no encoded frame
EM_JS(int, video_encoder_get_encoded_size, (int id), {
    return globalThis.alienVideos.get(id).encodedFrames[0]?.byteLength ?? 0;
});

EM_JS(void, video_encoder_fetch_encoded_frame, (int id, void* data, double* timestamp, int* isKeyFrame), {
    const frame = globalThis.alienVideos.get(id).encodedFrames.shift();
    frame.copyTo(HEAPU8.subarray(data >>> 0, (data >>> 0) + frame.byteLength));
    HEAPF64[(timestamp >>> 0) / 8] = frame.timestamp;
    HEAP32[(isKeyFrame >>> 0) / 4] = frame.type === "key" ? 1 : 0;
});

// Returns the size
EM_JS(int, video_encoder_get_decoder_configuration, (int id, void* data), {
    const configuration = globalThis.alienVideos.get(id).decoderConfiguration;
    if (data) {
        HEAPU8.set(configuration, data >>> 0);
    }
    return configuration.length;
});

// The text is empty if there is no error
EM_JS(void, video_encoder_get_error, (int id, char* text, int size), {
    stringToUTF8(globalThis.alienVideos.get(id).error, text >>> 0, size);
});
// clang-format on

namespace
{
    auto constexpr MicrosecondsPerSecond = 1.0e6;
    auto constexpr SecondsBetweenKeyFrames = 2;

    // Browsers refuse higher bit rates
    auto constexpr MaxBitRate = 240000000;
}

WebVideoEncoder::WebVideoEncoder(std::filesystem::path const& filename, IntVector2D const& resolution, int fps, int bitRate)
    : _file(filename, resolution, fps)
    , _fps(fps)
    , _pixels(static_cast<size_t>(resolution.x) * resolution.y * 4, 255)
{
    webgpu::suspend([&] { _encoderId = video_encoder_open(resolution.x, resolution.y, fps, std::min(bitRate, MaxBitRate)); });
    if (_encoderId == 0) {
        throw AlienException(
            std::format("This browser cannot record {} x {} pixels at {} fps.\nPlease try lower values, Chrome or Edge.", resolution.x, resolution.y, fps));
    }
}

WebVideoEncoder::~WebVideoEncoder()
{
    if (_encoderId != 0) {
        video_encoder_close(_encoderId);
    }
}

void WebVideoEncoder::addFrame(RgbImage const& image)
{
    auto source = std::span(image.pixels);
    auto destination = std::span(_pixels);
    for (size_t index = 0; index < destination.size() / 4; ++index) {
        destination[index * 4] = source[index * 3];
        destination[index * 4 + 1] = source[index * 3 + 1];
        destination[index * 4 + 2] = source[index * 3 + 2];
    }
    webgpu::suspend([&] {
        auto duration = MicrosecondsPerSecond / _fps;
        auto isKeyFrame = _numFrames % (_fps * SecondsBetweenKeyFrames) == 0;
        video_encoder_add_frame(_encoderId, _pixels.data(), image.width, image.height, _numFrames * duration, duration, isKeyFrame);
    });
    ++_numFrames;
    writeEncodedFrames();
}

void WebVideoEncoder::finish()
{
    webgpu::suspend([&] { video_encoder_flush(_encoderId); });
    writeEncodedFrames();

    std::vector<uint8_t> decoderConfiguration(video_encoder_get_decoder_configuration(_encoderId, nullptr));
    if (decoderConfiguration.empty()) {
        throw AlienException("The browser did not describe the format of the video.");
    }
    video_encoder_get_decoder_configuration(_encoderId, decoderConfiguration.data());
    _file.finish(decoderConfiguration);
}

void WebVideoEncoder::writeEncodedFrames()
{
    checkError();
    while (auto size = video_encoder_get_encoded_size(_encoderId)) {
        auto timestamp = 0.0;
        auto isKeyFrame = 0;
        _encodedFrame.resize(size);
        video_encoder_fetch_encoded_frame(_encoderId, _encodedFrame.data(), &timestamp, &isKeyFrame);
        _file.addFrame(_encodedFrame, toInt(std::round(timestamp * _fps / MicrosecondsPerSecond)), isKeyFrame != 0);
    }
}

void WebVideoEncoder::checkError() const
{
    char error[512];
    video_encoder_get_error(_encoderId, error, sizeof(error));
    if (error[0] != '\0') {
        throw AlienException(std::string("The browser could not encode the video: ") + error);
    }
}
