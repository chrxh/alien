#pragma once

#include <type_traits>
#include <vector>

#include <cuda_fp16.h>

#include <Data/EngineConstants.h>

#include <Engine/Interface/KernelLaunchSettings.h>

#include "Definitions.cuh"
#include "HashSet.cuh"
#include "Macros.cuh"

template <typename T>
__device__ __host__ inline float toFloat(T value)
{
    return static_cast<float>(value);
}

template <typename T>
__device__ __host__ inline double toDouble(T value)
{
    return static_cast<double>(value);
}

template <typename T>
__device__ __host__ inline int toInt(T value)
{
    return static_cast<int>(value);
}

template <typename T>
__device__ __host__ inline uint64_t toUInt64(T value)
{
    return static_cast<uint64_t>(value);
}

template <typename Pointer, typename HeapPointer>
__device__ __host__ inline bool isPointerValid(Pointer pointer, HeapPointer heapArray, uint64_t heapCapacity)
{
    return reinterpret_cast<uint64_t>(pointer) >= reinterpret_cast<uint64_t>(heapArray)
        && reinterpret_cast<uint64_t>(pointer) < reinterpret_cast<uint64_t>(heapArray + heapCapacity);
}

struct PartitionData
{
    int startIndex;
    int endIndex;
    int step;

    __inline__ __device__ int numElements() const
    {
        if (startIndex > endIndex) {
            return 0;
        }
        return (endIndex - startIndex) / step + 1;
    }

    // A few entities are spread over many warps, since the threads of a warp have to wait for each other. Returns the number of consecutive groups of
    // threads of which only the first one gets an entity.
    __inline__ __device__ static int calcNumGroupsPerEntity(int numEntities, int numGroups, int groupSize)
    {
        return min(max(numGroups / max(numEntities, 1), 1), max(MaxThreadsPerEntity / groupSize, 1));
    }

private:
    static auto constexpr MaxThreadsPerEntity = 32;
};

// Each entity is processed by a group of consecutive threads
__device__ __inline__ PartitionData calcSystemThreadPartition(uint64_t numEntities, int groupSize = 1)
{
    auto numGroups = toInt(blockDim.x * gridDim.x) / groupSize;
    auto groupIndex = toInt(blockIdx.x * blockDim.x + threadIdx.x) / groupSize;
    auto numGroupsPerEntity = PartitionData::calcNumGroupsPerEntity(toInt(numEntities), numGroups, groupSize);
    auto startIndex = groupIndex % numGroupsPerEntity == 0 ? groupIndex / numGroupsPerEntity : toInt(numEntities);
    return PartitionData{.startIndex = startIndex, .endIndex = toInt(numEntities - 1), .step = numGroups};
}

__device__ __inline__ PartitionData calcBlockPartition(uint64_t numEntities)
{
    auto numBlocksPerEntity = PartitionData::calcNumGroupsPerEntity(toInt(numEntities), toInt(gridDim.x), toInt(blockDim.x));
    if (numBlocksPerEntity > 1) {
        auto startIndex = blockIdx.x % numBlocksPerEntity == 0 ? toInt(blockIdx.x) / numBlocksPerEntity : toInt(numEntities);
        return PartitionData{.startIndex = startIndex, .endIndex = min(startIndex, toInt(numEntities - 1)), .step = 1};
    }

    PartitionData result;
    int entitiesByDivisions = numEntities / gridDim.x;
    int remainder = numEntities % gridDim.x;

    int length = blockIdx.x < remainder ? entitiesByDivisions + 1 : entitiesByDivisions;
    result.startIndex = blockIdx.x < remainder ? (entitiesByDivisions + 1) * blockIdx.x
                                               : (entitiesByDivisions + 1) * remainder + entitiesByDivisions * (blockIdx.x - remainder);
    result.endIndex = result.startIndex + length - 1;
    result.step = 1;
    return result;
}

// Splits the entities over the warps of the grid instead of its blocks, for kernels where one warp handles one
// entity cooperatively. Requires blockDim.x to be a multiple of the warp size.
__device__ __inline__ PartitionData calcWarpPartition(uint64_t numEntities)
{
    auto const numWarpsPerBlock = toInt(blockDim.x) / WARP_SIZE;
    auto const warpIndex = toInt(blockIdx.x) * numWarpsPerBlock + toInt(threadIdx.x) / WARP_SIZE;
    auto const numWarps = toInt(gridDim.x) * numWarpsPerBlock;

    PartitionData result;
    int entitiesByDivisions = numEntities / numWarps;
    int remainder = numEntities % numWarps;

    int length = warpIndex < remainder ? entitiesByDivisions + 1 : entitiesByDivisions;
    result.startIndex =
        warpIndex < remainder ? (entitiesByDivisions + 1) * warpIndex : (entitiesByDivisions + 1) * remainder + entitiesByDivisions * (warpIndex - remainder);
    result.endIndex = result.startIndex + length - 1;
    result.step = 1;
    return result;
}

__device__ __inline__ PartitionData calcThreadBlockPartition(uint64_t numEntities)
{
    PartitionData result;
    int entitiesByDivisions = numEntities / blockDim.x;
    int remainder = numEntities % blockDim.x;

    int length = threadIdx.x < remainder ? entitiesByDivisions + 1 : entitiesByDivisions;
    result.startIndex = threadIdx.x < remainder ? (entitiesByDivisions + 1) * threadIdx.x
                                                : (entitiesByDivisions + 1) * remainder + entitiesByDivisions * (threadIdx.x - remainder);
    result.endIndex = result.startIndex + length - 1;
    result.step = 1;
    return result;
}

__host__ __device__ __inline__ int2 toInt2(float2 const& p)
{
    return {static_cast<int>(p.x), static_cast<int>(p.y)};
}

__host__ __device__ __inline__ float2 toFloat2(int2 const& p)
{
    return {static_cast<float>(p.x), static_cast<float>(p.y)};
}

__host__ __device__ __inline__ int floorInt(float v)
{
    return static_cast<int>(floorf(v));
}

__host__ __device__ __inline__ bool isContainedInRect(int2 const& rectUpperLeft, int2 const& rectLowerRight, float2 const& pos)
{
    return pos.x >= rectUpperLeft.x && pos.x <= rectLowerRight.x && pos.y >= rectUpperLeft.y && pos.y <= rectLowerRight.y;
}

__host__ __device__ __inline__ bool isContainedInRect(float2 const& rectUpperLeft, float2 const& rectLowerRight, float2 const& pos)
{
    return pos.x >= rectUpperLeft.x && pos.x <= rectLowerRight.x && pos.y >= rectUpperLeft.y && pos.y <= rectLowerRight.y;
}

__host__ __device__ __inline__ bool isContainedInRect(int2 const& rectUpperLeft, int2 const& rectLowerRight, int2 const& pos, int boundary = 0)
{
    return pos.x >= rectUpperLeft.x + boundary && pos.x <= rectLowerRight.x - boundary && pos.y >= rectUpperLeft.y + boundary
        && pos.y <= rectLowerRight.y - boundary;
}

// Integer type with the size of a pointer for atomic operations, pointers have 32 bits in the WebGPU build
using AtomicPointer = std::conditional_t<sizeof(void*) == sizeof(unsigned int), unsigned int, unsigned long long>;

template <typename T>
__device__ __inline__ T alienAtomicRead(T* const& address)
{
    return atomicAdd(address, 0);
}

template <typename T>
__device__ __inline__ T* alienAtomicRead(T** const& address)
{
    static_assert(sizeof(AtomicPointer) == sizeof(T*));
    return reinterpret_cast<T*>(atomicAdd(reinterpret_cast<AtomicPointer*>(address), AtomicPointer{0}));
}

// CUDA headers use "unsigned long long" for 64bit types, which
// may not be structurally equivalent to std::uint64_t
//
// Due to this, we need an ugly type casting workaround here
//
template <typename T>
__device__ __inline__ T alienAtomicAdd64(T* address, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(atomicAdd(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicAdd32(T* address, T value)
{
    static_assert(sizeof(unsigned int) == sizeof(T));
    return reinterpret_cast<T>(atomicAdd(reinterpret_cast<unsigned int*>(address), reinterpret_cast<unsigned int>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicSub32(T* address, T value)
{
    static_assert(sizeof(unsigned int) == sizeof(T));
    return reinterpret_cast<T>(atomicSub(reinterpret_cast<unsigned int*>(address), reinterpret_cast<unsigned int>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicOr32(T* address, T value)
{
    static_assert(sizeof(unsigned int) == sizeof(T));
    return reinterpret_cast<T>(atomicOr(reinterpret_cast<unsigned int*>(address), reinterpret_cast<unsigned int>(value)));
}

// Sum to which many threads add at the same time. WebGPU has no atomic operations for double values and their replacement would serialize
// the threads, so that a fixed-point number is used there.
#ifdef USE_WEBGPU
template <int NumFractionalBits>
class AtomicSum
{
public:
    __device__ __inline__ friend void atomicAdd(AtomicSum* address, double value)
    {
        alienAtomicAdd64(&address->_value, static_cast<uint64_t>(static_cast<int64_t>(static_cast<float>(value) * Unit)));
    }
    __device__ __inline__ void operator=(float value) { _value = static_cast<uint64_t>(static_cast<int64_t>(value * Unit)); }
    __device__ __inline__ operator double() const { return toDouble(static_cast<float>(static_cast<int64_t>(_value)) / Unit); }

private:
    static auto constexpr Unit = static_cast<float>(1ull << NumFractionalBits);

    uint64_t _value;
};

template <int NumFractionalBits>
using AtomicFloat = AtomicSum<NumFractionalBits>;

template <int NumFractionalBits>
struct AtomicFloat2
{
    AtomicFloat<NumFractionalBits> x;
    AtomicFloat<NumFractionalBits> y;

    __device__ __inline__ operator float2() const { return {toFloat(x), toFloat(y)}; }
};
#else
template <int NumFractionalBits>
using AtomicSum = double;
template <int NumFractionalBits>
using AtomicFloat = float;
template <int NumFractionalBits>
using AtomicFloat2 = float2;
#endif

template <typename T>
__device__ __inline__ T alienAtomicOr64(T* address, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(atomicOr(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicMin64(T* address, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(atomicMin(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicMax64(T* address, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(atomicMax(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicMax32(T* address, T const& value)
{
    static_assert(sizeof(unsigned int) == sizeof(T));
    return static_cast<T>(atomicMax(reinterpret_cast<unsigned int*>(address), static_cast<unsigned int>(value)));
}

__device__ __forceinline__ float alienAtomicMax(float* addr, float value)
{
    float old;
    old = !signbit(value) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
                          : __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));

    return old;
}

__device__ __forceinline__ float alienAtomicMin(float* addr, float value)
{
    float old;
    old = !signbit(value) ? __int_as_float(atomicMin((int*)addr, __float_as_int(value)))
                          : __uint_as_float(atomicMax((unsigned int*)addr, __float_as_uint(value)));

    return old;
}

template <typename T>
__device__ __inline__ T alienAtomicExch64(T* address, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(atomicExch(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T alienAtomicCAS64(T* address, T const& compare, T const& value)
{
    static_assert(sizeof(unsigned long long) == sizeof(T));
    return static_cast<T>(
        atomicCAS(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(compare), static_cast<unsigned long long>(value)));
}

template <typename T>
__device__ __inline__ T* alienAtomicExch(T** address, T* value)
{
    static_assert(sizeof(AtomicPointer) == sizeof(T*));
    return reinterpret_cast<T*>(atomicExch(reinterpret_cast<AtomicPointer*>(address), reinterpret_cast<AtomicPointer>(value)));
}

class SystemLock
{
public:
    __device__ __inline__ void init() { lock = 0; }

    __device__ __inline__ void getLock()
    {
        while (1 == atomicExch(&lock, 1)) {
        }
    }

    __device__ __inline__ bool tryLock() { return 0 == atomicExch(&lock, 1); }

    __device__ __inline__ void releaseLock() { atomicExch(&lock, 0); }

private:
    int lock;  // 0 = unlocked, 1 = locked
};

class SystemDoubleLock
{
public:
    __device__ __inline__ void init(int* lock1, int* lock2)
    {
        if (lock1 <= lock2) {
            _lock1 = lock1;
            _lock2 = lock2;
        } else {
            _lock1 = lock2;
            _lock2 = lock1;
        }
    }

    __device__ __inline__ void init(int* lock1, int* lock2, bool reverse)
    {
        if (!reverse) {
            _lock1 = lock1;
            _lock2 = lock2;
        } else {
            _lock1 = lock2;
            _lock2 = lock1;
        }
    }

    __device__ __inline__ bool tryLock()
    {
        _lockState1 = atomicExch(_lock1, 1);
        _lockState2 = atomicExch(_lock2, 1);
        if (0 != _lockState1 || 0 != _lockState2) {
            releaseLock();
            return false;
        }
        __threadfence();
        return true;
    }

    __device__ __inline__ bool isLocked() { return _lockState1 == 0 && _lockState2 == 0; }

    __device__ __inline__ void releaseLock()
    {
        __threadfence();
        if (0 == _lockState1) {
            atomicExch(_lock1, 0);
        }
        if (0 == _lockState2) {
            atomicExch(_lock2, 0);
        }
    }

private:
    int* _lock1;
    int* _lock2;
    int _lockState1;
    int _lockState2;
};

inline float random(float max)
{
    return ((float)rand() / RAND_MAX) * max;
}

template <typename T>
inline T copyToHost(T* source)
{
    T result;
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, source, sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}

template <typename T>
inline void copyToHost(T* target, T* source, int count = 1)
{
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(target, source, sizeof(T) * count, cudaMemcpyDeviceToHost));
}

template <typename T>
inline void copyToDevice(T* target, T* source, int count = 1)
{
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(target, source, sizeof(T) * count, cudaMemcpyHostToDevice));
}

template <typename T>
void setValueToDevice(T* target, T const& value)
{
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(target, &value, sizeof(T), cudaMemcpyHostToDevice));
}

__device__ __inline__ int calcMod(char value, int count)
{
    return static_cast<unsigned char>(value) % count;
}

template <typename Container, typename LessFunc>
__device__ __inline__ void bubbleSort(Container& container, int size, LessFunc lessFunc)
{
    bool newRound = true;
    for (int i = size - 1; i >= 1; --i) {
        if (newRound) {
            newRound = false;
            for (int j = 0; j <= i - 1; ++j) {
                if (lessFunc(container[j + 1], container[j])) {
                    auto temp = container[j];
                    container[j] = container[j + 1];
                    container[j + 1] = temp;
                    newRound = true;
                }
            }
        } else {
            break;
        }
    }
}

// Efficient channel copy using float4 vectorized operations
__device__ __forceinline__ void copyChannels(float* __restrict__ dst, float const* __restrict__ src)
{
    static_assert(STANDARD_NEURONS_PER_CELL == 8, "copyChannels requires STANDARD_NEURONS_PER_CELL == 8 for float4 optimization");
    float4 const* src4 = reinterpret_cast<float4 const*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    dst4[0] = src4[0];
    dst4[1] = src4[1];
}
