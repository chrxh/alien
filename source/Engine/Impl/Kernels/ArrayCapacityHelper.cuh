#pragma once

#include <algorithm>
#include <limits>

#include <Base/Resources.h>

#include "Base.cuh"

class ArrayCapacityHelper
{
public:
    // An array is enlarged if it is filled to a greater extent. A timestep may double the content of a small array.
    template <typename T>
    __host__ __device__ __inline__ static float getFillPercentage(uint64_t capacity)
    {
        return capacity * sizeof(T) < LargeArrayBytes ? 0.5f : 0.7f;
    }

    template <typename T>
    __host__ __inline__ static uint64_t calcMaxEntries(uint64_t capacity, bool memoryExhausted)
    {
        return toUInt64(toDouble(capacity) * (memoryExhausted ? MaxFillPercentage : getFillPercentage<T>(capacity)));
    }

    // Browsers limit the memory of a program to a few GB, arrays therefore grow less there
    __host__ __inline__ static uint64_t getSizeToEnlarge(uint64_t numEntries, uint64_t capacity, bool memoryExhausted)
    {
        return memoryExhausted || Const::IsWebApplication ? numEntries : capacity;
    }

    template <typename T>
    __host__ __inline__ static uint64_t calcCapacity(uint64_t numEntries, bool memoryExhausted)
    {
        if (memoryExhausted) {
            return toUInt64(toDouble(numEntries) / MaxFillPercentage) + 1;
        }
        auto result = toUInt64(numEntries * CapacityFactor);
        return result * sizeof(T) < LargeArrayBytes ? result : std::max(toUInt64(numEntries * 1.7), LargeArrayBytes / sizeof(T));
    }

private:
    // Arrays are filled further if there is not enough memory to enlarge them as usual
    static float constexpr MaxFillPercentage = 0.8f;

    // Large arrays reserve less in browsers for the same reason
    static double constexpr CapacityFactor = Const::IsWebApplication ? 2.5 : 3.0;
    static uint64_t constexpr LargeArrayBytes = Const::IsWebApplication ? 256 * 1024 * 1024 : std::numeric_limits<uint64_t>::max();
};
