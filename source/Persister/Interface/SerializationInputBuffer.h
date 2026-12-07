#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <streambuf>

#include <cereal/cereal.hpp>

template <typename Archive>
class SerializationInputBuffer : public std::streambuf
{
public:
    SerializationInputBuffer(Archive& archive, uint64_t size)
        : _archive(archive)
        , _remaining(size)
    {
        if (size > STREAM_CAPACITY) {
            _streamStorage = std::make_unique<char[]>(STREAM_CAPACITY);
        }
    }

    SerializationInputBuffer(SerializationInputBuffer const&) = delete;
    SerializationInputBuffer& operator=(SerializationInputBuffer const&) = delete;

    void discardRemaining()
    {
        setg(nullptr, nullptr, nullptr);
        while (_remaining != 0) {
            auto amount = std::min(uint64_t(capacity()), _remaining);
            _archive(cereal::binary_data(storage(), amount));
            _remaining -= amount;
        }
    }

protected:
    int_type underflow() override
    {
        if (gptr() != nullptr && gptr() < egptr()) {
            return traits_type::to_int_type(*gptr());
        }
        if (_remaining == 0) {
            return traits_type::eof();
        }
        auto amount = std::min(uint64_t(capacity()), _remaining);
        _archive(cereal::binary_data(storage(), amount));
        _remaining -= amount;
        auto data = storage();
        setg(data, data, data + amount);
        return traits_type::to_int_type(*gptr());
    }

    std::streamsize xsgetn(char* destination, std::streamsize count) override
    {
        std::streamsize copied = 0;
        while (copied < count && !traits_type::eq_int_type(underflow(), traits_type::eof())) {
            auto amount = std::min(count - copied, std::streamsize(egptr() - gptr()));
            std::memcpy(destination + copied, gptr(), std::size_t(amount));
            gbump(int(amount));
            copied += amount;
        }
        return copied;
    }

private:
    static constexpr std::size_t INLINE_CAPACITY = 512;
    static constexpr std::size_t STREAM_CAPACITY = 64 * 1024;

    char* storage() { return _streamStorage ? _streamStorage.get() : _inlineStorage.data(); }
    std::size_t capacity() const { return _streamStorage ? STREAM_CAPACITY : INLINE_CAPACITY; }

    Archive& _archive;
    uint64_t _remaining;
    std::array<char, INLINE_CAPACITY> _inlineStorage;
    std::unique_ptr<char[]> _streamStorage;
};
