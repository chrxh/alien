#pragma once

#include "Base.cuh"

// Counters that many threads access at the same time
class CounterHelper
{
public:
    template <typename T>
    __device__ __inline__ static T load(T const* counter)
    {
#ifdef USE_WEBGPU
        if constexpr (std::is_same_v<T, float>) {
            return __uint_as_float(gpu_loadCounter(counter));
        } else {
            return static_cast<T>(gpu_loadCounter(counter));
        }
#else
        return *counter;
#endif
    }

    // Returns the previous value
    __device__ __inline__ static uint64_t increase(uint64_t* counter, uint64_t value)
    {
#ifdef USE_WEBGPU
        // Browsers have no atomic operations with 64 bits. Their replacement accesses the counter twice, but the upper half is always zero here.
        return gpu_atomicAdd(counter, static_cast<uint32_t>(value));
#else
        return alienAtomicAdd64(counter, value);
#endif
    }
};
