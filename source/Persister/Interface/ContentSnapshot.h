#pragma once

class ContentSource;

#include <cstdint>
#include <filesystem>
#include <memory>

#include <Data/Descs.h>

class ContentSnapshot
{
public:
    static constexpr std::uint64_t MAX_COMPRESSED_BYTES = 2ull * 1024 * 1024 * 1024;

    static std::unique_ptr<ContentSnapshot> create(ContentDesc const& content, std::uint64_t maxBytes = MAX_COMPRESSED_BYTES);
    static std::unique_ptr<ContentSnapshot> create(ContentSource const& content, std::uint64_t maxBytes = MAX_COMPRESSED_BYTES);
    ~ContentSnapshot();
    ContentSnapshot(ContentSnapshot const&) = delete;
    ContentSnapshot& operator=(ContentSnapshot const&) = delete;

    ContentDesc read() const;
    std::shared_ptr<ContentSource> readSource() const;
    std::uint64_t getSize() const;
    std::filesystem::path getPath() const;

private:
    ContentSnapshot() = default;

    std::filesystem::path _directory;
    std::uint64_t _size = 0;
};
