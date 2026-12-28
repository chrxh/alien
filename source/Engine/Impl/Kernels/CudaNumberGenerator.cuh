#pragma once

#include <bit>
#include <map>
#include <mutex>
#include <vector>

#include <cooperative_groups.h>
#include <cuda/helper_cuda.h>
#include <cuda_runtime.h>

#include <Base/Macros.h>

#include <Base/Ids.h>

#include <device_launch_parameters.h>
#include "Array.cuh"

namespace cg = cooperative_groups;

class CudaNumberGenerator
{
public:
    // Methods for host
    __host__ void init(int size)
    {
        initRandomNumbers(size);

        CudaMemoryManager::getInstance().acquireMemory(1, _ids);
        Ids hostIds;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_ids, &hostIds, sizeof(hostIds), cudaMemcpyHostToDevice));
    }

    __host__ void free()
    {
        CudaMemoryManager::getInstance().freeMemory(_currentRandomNumberIndex);
        CudaMemoryManager::getInstance().freeMemory(_array);
        CudaMemoryManager::getInstance().freeMemory(_ids);
    }

    __host__ __inline__ Ids getIds_host()
    {
        Ids hostIds;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&hostIds, _ids, sizeof(hostIds), cudaMemcpyDeviceToHost));
        return hostIds;
    }

    // Methods for device
    __device__ __inline__ int random(int maxVal)
    {
        int number = getRandomNumber();
        return number % (maxVal + 1);
    }

    __device__ __inline__ float random(float maxVal)
    {
        int number = getRandomNumber();
        return maxVal * static_cast<float>(number) / RAND_MAX;
    }

    __device__ __inline__ float random(float minVal, float maxVal)
    {
        int number = getRandomNumber();
        return minVal + (maxVal - minVal) * static_cast<float>(number) / RAND_MAX;
    }

    __device__ __inline__ float random()
    {
        int number = getRandomNumber();
        return static_cast<float>(number) / RAND_MAX;
    }

    // Same result as random(), but one atomic serves the whole warp.
    __device__ __inline__ float randomForAllThreads()
    {
        int number = getRandomNumberForAllThreads();
        return static_cast<float>(number) / RAND_MAX;
    }

    __device__ __inline__ bool randomBool() { return random(1) == 0; }

    __device__ __inline__ uint8_t randomByte() { return static_cast<uint8_t>(random(255)); }

    __device__ __inline__ void randomBytes(uint8_t* data, int size)
    {
        for (int i = 0; i < size; ++i) {
            data[i] = randomByte();
        }
    }

    __device__ __inline__ uint64_t createEntityId() { return alienAtomicAdd64(&_ids->entityId, static_cast<uint64_t>(1)); }
    __device__ __inline__ uint64_t createLineageId() { return alienAtomicAdd32(&_ids->lineageId, static_cast<uint32_t>(1)); }

    __device__ __inline__ void adaptMaxIds(Ids const& ids)
    {
        alienAtomicMax64(&_ids->entityId, ids.entityId + 1);
        alienAtomicMax32(&_ids->lineageId, ids.lineageId + 1);
    }

private:
#ifdef USE_WEBGPU
    // Each thread has its own sequence because the atomic operation would slow down the kernels considerably
    __host__ void initRandomNumbers(int) {}
    __device__ __inline__ int getRandomNumber() { return gpu_randomNumber(); }
    __device__ __inline__ int getRandomNumberForAllThreads() { return gpu_randomNumber(); }
#else
    __host__ void initRandomNumbers(int size)
    {
        CHECK(std::has_single_bit(static_cast<uint32_t>(size)));
        _indexMask = static_cast<uint32_t>(size) - 1;

        CudaMemoryManager::getInstance().acquireMemory(1, _currentRandomNumberIndex);
        CudaMemoryManager::getInstance().acquireMemory(size, _array);
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_currentRandomNumberIndex, 0, sizeof(uint32_t)));
        auto const& randomNumbers = getRandomNumbers_host(size);
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_array, randomNumbers.data(), sizeof(int) * size, cudaMemcpyHostToDevice));
    }

    __host__ __inline__ static std::vector<int> const& getRandomNumbers_host(int size)
    {
        static std::mutex mutex;
        static std::map<int, std::vector<int>> randomNumbersBySize;

        std::lock_guard lock(mutex);
        auto& result = randomNumbersBySize[size];
        if (result.empty()) {
            result.resize(size);
            for (auto& randomNumber : result) {
                randomNumber = rand();
            }
        }
        return result;
    }

    __device__ __inline__ int getRandomNumber() { return _array[atomicAdd(_currentRandomNumberIndex, 1u) & _indexMask]; }

    __device__ __inline__ int getRandomNumberForAllThreads()
    {
        auto const warp = cg::coalesced_threads();
        uint32_t firstIndex = 0;
        if (warp.thread_rank() == 0) {
            firstIndex = atomicAdd(_currentRandomNumberIndex, warp.size());
        }
        firstIndex = warp.shfl(firstIndex, 0);
        return _array[(firstIndex + warp.thread_rank()) & _indexMask];
    }
#endif

    uint32_t* _currentRandomNumberIndex = nullptr;
    int* _array = nullptr;
    uint32_t _indexMask = 0;

    Ids* _ids = nullptr;
};
