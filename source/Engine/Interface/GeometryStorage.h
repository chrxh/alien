#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

inline std::size_t geometryStorageAllocationSize(std::size_t bytes)
{
#if defined(__APPLE__)
    static auto const pageSize = std::size_t(getpagesize());
    if (bytes > std::numeric_limits<std::size_t>::max() - (pageSize - 1))
    {
        throw std::bad_array_new_length();
    }
    return ((bytes + pageSize - 1) / pageSize) * pageSize;
#else
    return 0;
#endif
}

#if defined(__APPLE__)
template <typename T>
class GeometryStorageAllocator
{
public:
    using value_type = T;
    using is_always_equal = std::true_type;

    GeometryStorageAllocator() = default;

    template <typename U>
    GeometryStorageAllocator(GeometryStorageAllocator<U> const&) noexcept
    {}

    T* allocate(std::size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= alignof(std::max_align_t));
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        {
            throw std::bad_array_new_length();
        }
        auto bytes = geometryStorageAllocationSize(count * sizeof(T));
        auto memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (memory == MAP_FAILED)
        {
            throw std::bad_alloc();
        }
        return static_cast<T*>(memory);
    }

    void deallocate(T* data, std::size_t count) noexcept
    {
        munmap(data, count * sizeof(T));
    }

    template <typename U>
    bool operator==(GeometryStorageAllocator<U> const&) const noexcept
    {
        return true;
    }
};

template <typename T>
using GeometryStorageVector = std::vector<T, GeometryStorageAllocator<T>>;
#else
template <typename T>
using GeometryStorageVector = std::vector<T>;
#endif
