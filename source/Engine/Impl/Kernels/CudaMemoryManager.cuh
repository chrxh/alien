#pragma once

#include <map>

#include <cuda/helper_cuda.h>
#include "Macros.cuh"

#ifndef USE_WEBGPU
#define cudaMallocForArray cudaMalloc
#define cudaMallocNonAtomic cudaMalloc
#endif

class CudaMemoryManager
{
public:
    static CudaMemoryManager& getInstance()
    {
        static CudaMemoryManager instance;
        return instance;
    }

    CudaMemoryManager(CudaMemoryManager const&) = delete;
    void operator=(CudaMemoryManager const&) = delete;

    void reset()
    {
        _bytes = 0;
        _pointerToSizeMap.clear();
    }

    template <typename T>
    void acquireMemory(uint64_t arraySize, T*& result)
    {
        CHECK_FOR_DEVICE_ERRORS(cudaMalloc(&result, sizeof(T) * arraySize));
        registerMemory(arraySize, result);
    }

    // For values that kernels never modify with atomic operations, a browser reads them faster
    template <typename T>
    void acquireNonAtomicMemory(uint64_t arraySize, T*& result)
    {
        CHECK_FOR_DEVICE_ERRORS(cudaMallocNonAtomic(&result, sizeof(T) * arraySize));
        registerMemory(arraySize, result);
    }

    // For memory that kernels only access by pointers from the GPU memory
    template <typename T>
    void acquireArrayMemory(uint64_t arraySize, T*& result)
    {
        CHECK_FOR_DEVICE_ERRORS(cudaMallocForArray(&result, sizeof(T) * arraySize));
        registerMemory(arraySize, result);
    }

    template <typename T>
    void freeMemory(T*& memory)
    {
        if (!memory) {
            return;
        }
        auto const pointer = reinterpret_cast<void*>(memory);
        auto findResult = _pointerToSizeMap.find(pointer);
        if (findResult != _pointerToSizeMap.end()) {
            if (!CudaContextState::get().isInvalid()) {
                CHECK_FOR_DEVICE_ERRORS(cudaFree(memory));
            }
            _bytes -= sizeof(T) * findResult->second;
            _pointerToSizeMap.erase(findResult->first);
        }
        memory = nullptr;
    }

    uint64_t getSizeOfAcquiredMemory() const { return _bytes; }

private:
    CudaMemoryManager() {}
    ~CudaMemoryManager() {}

    template <typename T>
    void registerMemory(uint64_t arraySize, T* memory)
    {
        _bytes += sizeof(T) * arraySize;
        _pointerToSizeMap.emplace(reinterpret_cast<void*>(memory), arraySize);
    }

    uint64_t _bytes = 0;
    std::map<void*, uint64_t> _pointerToSizeMap;
};
