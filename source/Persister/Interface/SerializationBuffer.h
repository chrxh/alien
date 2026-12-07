#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <span>
#include <streambuf>

class SerializationBuffer : public std::streambuf
{
public:
    explicit SerializationBuffer(std::size_t memoryLimit = 8 * 1024 * 1024, std::filesystem::path temporaryDirectory = {})
        : _memoryLimit(std::max(memoryLimit, INLINE_BUFFER_SIZE))
        , _temporaryDirectory(std::move(temporaryDirectory))
    {
        setp(_inlineBuffer.data(), _inlineBuffer.data() + _inlineBuffer.size());
    }

    SerializationBuffer(SerializationBuffer const&) = delete;
    SerializationBuffer& operator=(SerializationBuffer const&) = delete;

    std::size_t getSize() const { return _completedSize + static_cast<std::size_t>(pptr() - pbase()); }

    bool isFileBacked() const { return static_cast<bool>(_spillFile); }

    // Chunk views are valid only during their callback.
    template <typename Function>
    void forEachChunk(Function const& function)
    {
        if (_spillFile)
        {
            flushSpillBuffer();
            auto& stream = _spillFile->stream;
            stream.flush();
            stream.seekg(0);
            try
            {
                auto remaining = _completedSize;
                while (remaining != 0)
                {
                    auto size = std::min(remaining, MAX_BLOCK_SIZE);
                    stream.read(_spillBuffer.get(), static_cast<std::streamsize>(size));
                    function(std::span<char>(_spillBuffer.get(), size));
                    remaining -= size;
                }
            }
            catch (...)
            {
                stream.clear();
                stream.seekp(0, std::ios::end);
                throw;
            }
            stream.seekp(0, std::ios::end);
            return;
        }
        if (_blocks.empty())
        {
            function(std::span<char>(_inlineBuffer.data(), getSize()));
            return;
        }
        function(std::span<char>(_inlineBuffer));
        for (std::size_t i = 0; i < _blocks.size(); ++i)
        {
            auto const& block = _blocks.at(i);
            auto size = i + 1 == _blocks.size() ? static_cast<std::size_t>(pptr() - pbase()) : block.size;
            function(std::span<char>(block.data.get(), size));
        }
    }

protected:
    int sync() override
    {
        if (_spillFile)
        {
            flushSpillBuffer();
            _spillFile->stream.flush();
        }
        return 0;
    }

    int_type overflow(int_type value) override
    {
        if (traits_type::eq_int_type(value, traits_type::eof()))
        {
            return traits_type::not_eof(value);
        }
        if (pptr() == epptr())
        {
            grow();
        }
        *pptr() = traits_type::to_char_type(value);
        pbump(1);
        return value;
    }

    std::streamsize xsputn(char const* data, std::streamsize count) override
    {
        if (count <= 0)
        {
            return 0;
        }
        auto remaining = count;
        while (remaining > 0)
        {
            if (pptr() == epptr())
            {
                grow();
            }
            auto size = std::min(remaining, static_cast<std::streamsize>(epptr() - pptr()));
            std::memcpy(pptr(), data, static_cast<std::size_t>(size));
            pbump(static_cast<int>(size));
            data += size;
            remaining -= size;
        }
        return count;
    }

private:
    void grow()
    {
        if (_spillFile)
        {
            flushSpillBuffer();
            return;
        }
        if (getSize() >= _memoryLimit)
        {
            spillToFile();
            return;
        }
        auto size = std::min(_nextBlockSize, _memoryLimit - getSize());
        auto data = std::make_unique_for_overwrite<char[]>(size);
        _blocks.push_back({std::move(data), size});
        _completedSize += static_cast<std::size_t>(pptr() - pbase());
        auto const& block = _blocks.back();
        setp(block.data.get(), block.data.get() + block.size);
        _nextBlockSize = std::min(_nextBlockSize * 2, MAX_BLOCK_SIZE);
    }

    struct SpillFile
    {
        std::fstream stream;
        std::filesystem::path path;

        ~SpillFile()
        {
            stream.exceptions(std::ios::goodbit);
            stream.close();
            if (!path.empty())
            {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        }
    };

    std::unique_ptr<SpillFile> createSpillFile() const
    {
        auto directory = _temporaryDirectory.empty() ? std::filesystem::temp_directory_path() : _temporaryDirectory;
        auto file = std::make_unique<SpillFile>();
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt)
        {
            auto path =
                directory / ("alien-serialization-" + std::to_string(random()) + "-" + std::to_string(random()) + "-" + std::to_string(random()) + ".tmp");
            file->stream.clear();
            file->stream.open(path, std::ios::in | std::ios::out | std::ios::trunc | std::ios::binary | std::ios::noreplace);
            if (!file->stream.is_open())
            {
                continue;
            }
            file->path = path;
            std::filesystem::permissions(path, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write);
            file->stream.exceptions(std::ios::badbit | std::ios::failbit);
            std::error_code error;
            if (std::filesystem::remove(path, error))
            {
                file->path.clear();
            }
            return file;
        }
        throw std::runtime_error("Could not create a temporary serialization file");
    }

    void spillToFile()
    {
        auto file = createSpillFile();
        auto data = std::make_unique_for_overwrite<char[]>(MAX_BLOCK_SIZE);
        forEachChunk([&](std::span<char const> chunk) { file->stream.write(chunk.data(), static_cast<std::streamsize>(chunk.size())); });
        auto size = getSize();
        _blocks.clear();
        _spillFile = std::move(file);
        _spillBuffer = std::move(data);
        _completedSize = size;
        setp(_spillBuffer.get(), _spillBuffer.get() + MAX_BLOCK_SIZE);
    }

    void flushSpillBuffer()
    {
        auto size = static_cast<std::size_t>(pptr() - pbase());
        _spillFile->stream.write(pbase(), static_cast<std::streamsize>(size));
        _completedSize += size;
        setp(_spillBuffer.get(), _spillBuffer.get() + MAX_BLOCK_SIZE);
    }

    struct Block
    {
        std::unique_ptr<char[]> data;
        std::size_t size;
    };

    static constexpr std::size_t INLINE_BUFFER_SIZE = 512;
    static constexpr std::size_t MAX_BLOCK_SIZE = 64 * 1024;
    std::size_t _memoryLimit;
    std::filesystem::path _temporaryDirectory;
    std::unique_ptr<SpillFile> _spillFile;
    std::unique_ptr<char[]> _spillBuffer;
    std::array<char, INLINE_BUFFER_SIZE> _inlineBuffer;
    std::vector<Block> _blocks;
    std::size_t _completedSize = 0;
    std::size_t _nextBlockSize = INLINE_BUFFER_SIZE * 2;
};
