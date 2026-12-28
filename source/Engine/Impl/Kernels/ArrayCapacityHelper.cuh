#pragma once

#include <algorithm>

#include "Base.cuh"

class ArrayCapacityHelper
{
public:
    // An array is enlarged if it is filled to a greater extent. A timestep may double the content of a small array.
    template <typename T>
    __host__ __device__ __inline__ static float getFillPercentage(uint64_t capacity)
    {
#ifdef USE_WEBGPU
        if (capacity * sizeof(T) >= LargeArrayBytes) {
            return 0.7f;
        }
#endif
        return 2.0f / 4.0f;
    }

    template <typename T>
    __host__ __inline__ static uint64_t calcMaxEntries(uint64_t capacity, bool memoryExhausted)
    {
        return toUInt64(toDouble(capacity) * (memoryExhausted ? MaxFillPercentage : getFillPercentage<T>(capacity)));
    }

    template <typename T>
    __host__ __inline__ static uint64_t calcCapacity(uint64_t numEntries, bool memoryExhausted)
    {
        if (memoryExhausted) {
            return toUInt64(toDouble(numEntries) / MaxFillPercentage) + 1;
        }
#ifdef USE_WEBGPU
        auto result = toUInt64(numEntries * 2.5);
        return result * sizeof(T) < LargeArrayBytes ? result : std::max(toUInt64(numEntries * 1.7), LargeArrayBytes / sizeof(T));
#else
        return toUInt64(numEntries * 3.0f);
#endif
    }

private:
    // Arrays are filled further if there is not enough memory to enlarge them as usual
    static float constexpr MaxFillPercentage = 0.8f;

#ifdef USE_WEBGPU
    // Browsers limit the memory of a program to a few GB, large arrays therefore reserve less
    static uint64_t constexpr LargeArrayBytes = 256 * 1024 * 1024;
#endif
};
