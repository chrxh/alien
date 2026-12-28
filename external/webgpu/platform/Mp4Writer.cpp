#include "Mp4Writer.h"

#include <algorithm>
#include <string_view>
#include <format>

#include <Base/AlienExceptions.h>

namespace
{
    auto constexpr TicksPerFrame = 1000;

    // Builds the boxes of an MP4 file, see ISO/IEC 14496-12 and 14496-15
    class BoxBuilder
    {
    public:
        std::vector<uint8_t> const& getData() const { return _data; }

        void addBytes(std::span<uint8_t const> bytes) { _data.insert(_data.end(), bytes.begin(), bytes.end()); }
        void addText(std::string_view text) { _data.insert(_data.end(), text.begin(), text.end()); }
        void addZeros(int numBytes) { _data.insert(_data.end(), numBytes, 0); }
        void addUInt16(uint32_t value) { addInteger(value, 2); }
        void addUInt32(uint32_t value) { addInteger(value, 4); }
        void addUInt64(uint64_t value) { addInteger(value, 8); }

        // Rotates and scales nothing
        void addIdentityMatrix()
        {
            for (auto value : {0x10000u, 0u, 0u, 0u, 0x10000u, 0u, 0u, 0u, 0x40000000u}) {
                addUInt32(value);
            }
        }

        template <typename Func>
        void addBox(std::string_view type, Func const& addContent)
        {
            auto start = _data.size();
            addUInt32(0);
            addText(type);
            addContent();
            auto size = _data.size() - start;
            for (int i = 0; i < 4; ++i) {
                _data.at(start + i) = static_cast<uint8_t>(size >> (24 - i * 8));
            }
        }

        template <typename Func>
        void addFullBox(std::string_view type, uint32_t versionAndFlags, Func const& addContent)
        {
            addBox(type, [&] {
                addUInt32(versionAndFlags);
                addContent();
            });
        }

    private:
        void addInteger(uint64_t value, int numBytes)
        {
            for (int i = numBytes - 1; i >= 0; --i) {
                _data.emplace_back(static_cast<uint8_t>(value >> (i * 8)));
            }
        }

        std::vector<uint8_t> _data;
    };
}

Mp4Writer::Mp4Writer(std::filesystem::path const& filename, IntVector2D const& resolution, int fps)
    : _filename(filename)
    , _resolution(resolution)
    , _fps(fps)
    , _stream(filename, std::ios::binary)
{
    if (!_stream) {
        throw AlienException(std::format("{} could not be created. Please choose another file name.", filename.string()));
    }
    BoxBuilder builder;
    builder.addBox("ftyp", [&] {
        builder.addText("isom");
        builder.addUInt32(0x200);
        builder.addText("isomiso2avc1mp41");
    });

    // The size of the following frames is only known at the end
    builder.addUInt32(1);
    builder.addText("mdat");
    builder.addUInt64(0);
    write(builder.getData());
}

Mp4Writer::~Mp4Writer()
{
    if (!_finished) {
        _stream.close();
        std::error_code errorCode;
        std::filesystem::remove(_filename, errorCode);
    }
}

void Mp4Writer::addFrame(std::span<uint8_t const> data, int index, bool isKeyFrame)
{
    _frames.emplace_back(Frame{.offset = _size, .size = toUInt32(data.size()), .index = index, .isKeyFrame = isKeyFrame});
    write(data);
}

void Mp4Writer::finish(std::span<uint8_t const> decoderConfiguration)
{
    if (_frames.empty()) {
        throw AlienException("The video has no frames.");
    }
    auto constexpr FrameHeaderSize = 16;
    auto frameHeaderOffset = _frames.front().offset - FrameHeaderSize;
    BoxBuilder frameHeader;
    frameHeader.addUInt32(1);
    frameHeader.addText("mdat");
    frameHeader.addUInt64(_size - frameHeaderOffset);

    write(createIndex(decoderConfiguration));
    _stream.seekp(static_cast<std::streamoff>(frameHeaderOffset));
    write(frameHeader.getData());
    _stream.close();
    if (!_stream) {
        throw AlienException(std::format("{} could not be written.", _filename.string()));
    }
    _finished = true;
}

void Mp4Writer::write(std::span<uint8_t const> data)
{
    _stream.write(reinterpret_cast<char const*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!_stream) {
        throw AlienException(std::format("{} could not be written.", _filename.string()));
    }
    _size += data.size();
}

std::vector<uint8_t> Mp4Writer::createIndex(std::span<uint8_t const> decoderConfiguration) const
{
    auto numFrames = toUInt32(_frames.size());
    auto ticksPerSecond = toUInt32(_fps * TicksPerFrame);
    auto duration = numFrames * TicksPerFrame;
    auto constexpr UndefinedLanguage = 0x55c40000u;

    BoxBuilder builder;
    auto addSampleDescription = [&] {
        builder.addUInt32(1);
        builder.addBox("avc1", [&] {
            builder.addZeros(6);
            builder.addUInt16(1);
            builder.addZeros(16);
            builder.addUInt16(toUInt32(_resolution.x));
            builder.addUInt16(toUInt32(_resolution.y));
            builder.addUInt32(72 << 16);
            builder.addUInt32(72 << 16);
            builder.addZeros(4);
            builder.addUInt16(1);
            builder.addZeros(32);
            builder.addUInt16(24);
            builder.addUInt16(0xffff);
            builder.addBox("avcC", [&] { builder.addBytes(decoderConfiguration); });
        });
    };
    auto addSampleTable = [&] {
        builder.addFullBox("stsd", 0, addSampleDescription);
        builder.addFullBox("stts", 0, [&] {
            builder.addUInt32(1);
            builder.addUInt32(numFrames);
            builder.addUInt32(TicksPerFrame);
        });

        // Encoders may decode frames in another order than they are shown
        auto isReordered = false;
        for (uint32_t i = 0; i < numFrames; ++i) {
            isReordered |= _frames.at(i).index != toInt(i);
        }
        if (isReordered) {
            builder.addFullBox("ctts", 1 << 24, [&] {
                builder.addUInt32(numFrames);
                for (uint32_t i = 0; i < numFrames; ++i) {
                    builder.addUInt32(1);
                    builder.addUInt32(static_cast<uint32_t>((_frames.at(i).index - toInt(i)) * TicksPerFrame));
                }
            });
        }
        builder.addFullBox("stss", 0, [&] {
            builder.addUInt32(toUInt32(std::ranges::count_if(_frames, &Frame::isKeyFrame)));
            for (uint32_t i = 0; i < numFrames; ++i) {
                if (_frames.at(i).isKeyFrame) {
                    builder.addUInt32(i + 1);
                }
            }
        });

        // Each chunk has one frame
        builder.addFullBox("stsc", 0, [&] {
            for (auto value : {1u, 1u, 1u, 1u}) {
                builder.addUInt32(value);
            }
        });
        builder.addFullBox("stsz", 0, [&] {
            builder.addUInt32(0);
            builder.addUInt32(numFrames);
            for (auto const& frame : _frames) {
                builder.addUInt32(frame.size);
            }
        });
        builder.addFullBox("co64", 0, [&] {
            builder.addUInt32(numFrames);
            for (auto const& frame : _frames) {
                builder.addUInt64(frame.offset);
            }
        });
    };
    auto addMedia = [&] {
        builder.addFullBox("mdhd", 0, [&] {
            builder.addZeros(8);
            builder.addUInt32(ticksPerSecond);
            builder.addUInt32(duration);
            builder.addUInt32(UndefinedLanguage);
        });
        builder.addFullBox("hdlr", 0, [&] {
            builder.addZeros(4);
            builder.addText("vide");
            builder.addZeros(13);
        });
        builder.addBox("minf", [&] {
            builder.addFullBox("vmhd", 1, [&] { builder.addZeros(8); });
            builder.addBox("dinf", [&] {
                builder.addFullBox("dref", 0, [&] {
                    builder.addUInt32(1);
                    builder.addFullBox("url ", 1, [] {});
                });
            });
            builder.addBox("stbl", addSampleTable);
        });
    };

    builder.addBox("moov", [&] {
        builder.addFullBox("mvhd", 0, [&] {
            builder.addZeros(8);
            builder.addUInt32(ticksPerSecond);
            builder.addUInt32(duration);
            builder.addUInt32(0x10000);
            builder.addUInt16(0x100);
            builder.addZeros(10);
            builder.addIdentityMatrix();
            builder.addZeros(24);
            builder.addUInt32(2);
        });
        builder.addBox("trak", [&] {
            builder.addFullBox("tkhd", 3, [&] {
                builder.addZeros(8);
                builder.addUInt32(1);
                builder.addZeros(4);
                builder.addUInt32(duration);
                builder.addZeros(16);
                builder.addIdentityMatrix();
                builder.addUInt32(toUInt32(_resolution.x) << 16);
                builder.addUInt32(toUInt32(_resolution.y) << 16);
            });
            builder.addBox("mdia", addMedia);
        });
    });
    return builder.getData();
}
