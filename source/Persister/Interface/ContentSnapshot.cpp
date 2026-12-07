#include "ContentSnapshot.h"

#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>

#include "SerializerService.h"
#include "ContentSpool.h"

namespace
{
    std::filesystem::path createDirectory()
    {
        auto root = std::filesystem::temp_directory_path();
        std::random_device random;
        for (int attempt = 0; attempt < 10; ++attempt)
        {
            std::ostringstream name;
            name << "alien-snapshot-" << std::hex << std::setfill('0');
            for (int i = 0; i < 4; ++i)
            {
                name << std::setw(8) << random();
            }
            auto directory = root / name.str();
            if (std::filesystem::create_directory(directory))
            {
                std::error_code error;
                std::filesystem::permissions(directory, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, error);
                if (error)
                {
                    std::filesystem::remove(directory);
                    throw std::filesystem::filesystem_error("Could not protect the simulation snapshot directory", directory, error);
                }
                return directory;
            }
        }
        throw std::runtime_error("Could not create a unique simulation snapshot directory.");
    }

    class LimitedFileBuffer : public std::streambuf
    {
    public:
        LimitedFileBuffer(std::filesystem::path const& path, std::uint64_t limit)
            : _limit(limit)
        {
            if (!_file.open(path, std::ios::out | std::ios::binary | std::ios::trunc))
            {
                throw std::runtime_error("Could not open the simulation snapshot file.");
            }
        }

        std::uint64_t finish()
        {
            if (!_file.close())
            {
                throw std::runtime_error("Could not finish writing the simulation snapshot file.");
            }
            return _size;
        }

        bool limitExceeded() const { return _limitExceeded; }

    protected:
        std::streamsize xsputn(char const* data, std::streamsize count) override
        {
            if (count < 0 || std::uint64_t(count) > _limit - _size)
            {
                _limitExceeded = true;
                return 0;
            }
            auto written = _file.sputn(data, count);
            _size += std::uint64_t(written);
            return written;
        }

        int_type overflow(int_type value) override
        {
            if (traits_type::eq_int_type(value, traits_type::eof()))
            {
                return traits_type::not_eof(value);
            }
            auto character = traits_type::to_char_type(value);
            return xsputn(&character, 1) == 1 ? value : traits_type::eof();
        }

        int sync() override { return _file.pubsync(); }

    private:
        std::filebuf _file;
        std::uint64_t _limit;
        std::uint64_t _size = 0;
        bool _limitExceeded = false;
    };
}

std::unique_ptr<ContentSnapshot> ContentSnapshot::create(ContentDesc const& content, std::uint64_t maxBytes)
{
    return create(DescContentSource(content), maxBytes);
}

std::unique_ptr<ContentSnapshot> ContentSnapshot::create(ContentSource const& content, std::uint64_t maxBytes)
{
    if (maxBytes > MAX_COMPRESSED_BYTES)
    {
        throw std::invalid_argument("Simulation snapshot limit exceeds the maximum compressed size.");
    }
    auto result = std::unique_ptr<ContentSnapshot>(new ContentSnapshot);
    result->_directory = createDirectory();
    LimitedFileBuffer buffer(result->getPath(), maxBytes);
    std::ostream output(&buffer);
    try
    {
        SerializerService::get().serializeContentSnapshot(content, output);
    }
    catch (...)
    {
        if (buffer.limitExceeded())
        {
            throw std::length_error("The compressed simulation snapshot exceeds its size limit.");
        }
        throw;
    }
    result->_size = buffer.finish();
    return result;
}

ContentSnapshot::~ContentSnapshot()
{
    if (!_directory.empty())
    {
        std::error_code error;
        std::filesystem::remove_all(_directory, error);
    }
}

ContentDesc ContentSnapshot::read() const
{
    if (std::filesystem::file_size(getPath()) != _size)
    {
        throw std::runtime_error("The saved simulation snapshot has an unexpected size.");
    }
    std::ifstream input(getPath(), std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("Could not open the saved simulation snapshot.");
    }
    return SerializerService::get().deserializeContentSnapshot(input);
}

std::uint64_t ContentSnapshot::getSize() const
{
    return _size;
}

std::filesystem::path ContentSnapshot::getPath() const
{
    return _directory / "content.zst";
}

std::shared_ptr<ContentSource> ContentSnapshot::readSource() const
{
    if (std::filesystem::file_size(getPath()) != _size)
    {
        throw std::runtime_error("The saved simulation snapshot has an unexpected size");
    }
    std::ifstream input(getPath(), std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("Could not open the saved simulation snapshot");
    }
    return ContentSpool::fromSnapshot(input);
}
