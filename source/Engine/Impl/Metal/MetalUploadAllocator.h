#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#include <new>

#if defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace AlienMetal
{
#if defined(__APPLE__)
    template <typename T>
    class UploadAllocator
    {
    public:
        using value_type = T;
        using is_always_equal = std::true_type;

        UploadAllocator() = default;

        template <typename U>
        UploadAllocator(UploadAllocator<U> const&) noexcept
        {}

        T* allocate(std::size_t count)
        {
            static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= alignof(std::max_align_t));
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                throw std::bad_array_new_length();
            }
            auto bytes = count * sizeof(T);
            if (bytes < MAPPED_ALLOCATION_THRESHOLD) {
                return std::allocator<T>().allocate(count);
            }
            auto mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (mapping == MAP_FAILED) {
                throw std::bad_alloc();
            }
            return static_cast<T*>(mapping);
        }

        void deallocate(T* data, std::size_t count) noexcept
        {
            auto bytes = count * sizeof(T);
            if (bytes < MAPPED_ALLOCATION_THRESHOLD) {
                std::allocator<T>().deallocate(data, count);
            } else {
                munmap(data, bytes);
            }
        }

        template <typename U>
        bool operator==(UploadAllocator<U> const&) const noexcept
        {
            return true;
        }

    private:
        static constexpr std::size_t MAPPED_ALLOCATION_THRESHOLD = 1024 * 1024;
    };

    template <typename T>
    using UploadVector = std::vector<T, UploadAllocator<T>>;
#else
    template <typename T>
    using UploadVector = std::vector<T>;
#endif
}
