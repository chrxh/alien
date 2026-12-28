#pragma once

#include <cuda/helper_cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "ArrayCapacityHelper.cuh"
#include "Base.cuh"
#include "Constants.cuh"
#include "CounterHelper.cuh"
#include "CudaMemoryManager.cuh"

template <typename T>
class Array
{
protected:
    uint64_t* _capacity;
    uint64_t* _numEntries;
    uint64_t* _numOrigEntries;

public:
    T** _data;
    Array() {}

    // Methods for host
    __host__ __inline__ void init()
    {
        T* data = nullptr;
        CudaMemoryManager::getInstance().acquireMemory<T*>(1, _data);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _numEntries);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _numOrigEntries);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _capacity);

        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_data, &data, sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numEntries, 0, sizeof(uint64_t)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numOrigEntries, 0, sizeof(uint64_t)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_capacity, 0, sizeof(uint64_t)));
    }

    __host__ __inline__ void init(uint64_t size)
    {
        T* data = nullptr;
        CudaMemoryManager::getInstance().acquireArrayMemory<T>(size, data);
        CudaMemoryManager::getInstance().acquireMemory<T*>(1, _data);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _numEntries);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _numOrigEntries);
        CudaMemoryManager::getInstance().acquireMemory<uint64_t>(1, _capacity);

        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_data, &data, sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numEntries, 0, sizeof(uint64_t)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numOrigEntries, 0, sizeof(uint64_t)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_capacity, size, sizeof(uint64_t)));
    }

    __host__ __inline__ void free()
    {
        T* data = nullptr;
        cudaMemcpy(&data, _data, sizeof(T*), cudaMemcpyDeviceToHost);

        CudaMemoryManager::getInstance().freeMemory(data);
        CudaMemoryManager::getInstance().freeMemory(_data);
        CudaMemoryManager::getInstance().freeMemory(_numEntries);
        CudaMemoryManager::getInstance().freeMemory(_numOrigEntries);
        CudaMemoryManager::getInstance().freeMemory(_capacity);
    }

    __host__ __inline__ void resize(uint64_t newSize) const
    {
        auto size = getCapacity_host();

        if (size == newSize) {
            return;
        }
        if (size > 0) {
            T* data;
            CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&data, _data, sizeof(T*), cudaMemcpyDeviceToHost));
            CudaMemoryManager::getInstance().freeMemory(data);
            CHECK_FOR_DEVICE_ERRORS(cudaMemset(_capacity, 0, sizeof(uint64_t)));  // The allocation may fail
        }
        T* newData;
        CudaMemoryManager::getInstance().acquireArrayMemory<T>(newSize, newData);
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_data, &newData, sizeof(T*), cudaMemcpyHostToDevice));
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_capacity, &newSize, sizeof(uint64_t), cudaMemcpyHostToDevice));
    }

    __host__ __inline__ T* getArray_host() const
    {
        T* result;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, _data, sizeof(T*), cudaMemcpyDeviceToHost));
        return result;
    }
    __host__ __inline__ void setArray_host(T* data) const { CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(_data, &data, sizeof(T*), cudaMemcpyHostToDevice)); }

    __host__ __inline__ uint64_t getCapacity_host() const
    {
        uint64_t result;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, _capacity, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return result;
    }

    __host__ __inline__ uint64_t getNumEntries_host() const
    {
        uint64_t result;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&result, _numEntries, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return result;
    }
    __host__ __inline__ void setNumEntries_host(uint64_t value) { checkCudaErrors(cudaMemcpy(_numEntries, &value, sizeof(uint64_t), cudaMemcpyHostToDevice)); }

    __host__ __inline__ bool shouldResize_host(uint64_t arraySizeInc, bool memoryExhausted) const
    {
        return getNumEntries_host() + arraySizeInc > ArrayCapacityHelper::calcMaxEntries<T>(getCapacity_host(), memoryExhausted);
    }

    // Methods for device
#ifdef USE_WEBGPU
    __device__ __inline__ T* getArray() const
    {
        if constexpr (std::is_same_v<T, uint8_t>) {
            return *_data;
        } else {
            return static_cast<T*>(gpu_listPointer(*_data));
        }
    }
#else
    __device__ __inline__ T* getArray() const { return *_data; }
#endif

    __device__ __inline__ uint64_t getCapacity() const { return *_capacity; }

    __device__ __inline__ uint64_t getNumEntries() const { return CounterHelper::load(_numEntries); }
    __device__ __inline__ void setNumEntries(uint64_t value) const { *_numEntries = value; }
    __device__ __inline__ uint64_t getNumOrigEntries() const { return CounterHelper::load(_numOrigEntries); }
    __device__ __inline__ uint64_t saveNumEntries() const { return *_numOrigEntries = *_numEntries; }

    __device__ __inline__ void swapContent(Array& other)
    {
        swapValues(*_capacity, *other._capacity);
        swapValues(*_numEntries, *other._numEntries);
        swapValues(*_data, *other._data);
    }

    __device__ __inline__ void reset()
    {
        *_numEntries = 0;
        *_numOrigEntries = 0;
    }

    __device__ __inline__ T* getSubArray(uint64_t size)
    {
        uint64_t oldIndex = CounterHelper::increase(_numEntries, size);
        if (oldIndex + size - 1 >= CounterHelper::load(_capacity)) {
            alienAtomicAdd64(_numEntries, -size);
            printf("Not enough fixed memory! Acquired size: %llu, total size: %llu\n", size, oldIndex + size - 1);
            ABORT();
        }
        return &getArray()[oldIndex];
    }

    __device__ __inline__ T* getNewElement(uint64_t* index = nullptr)
    {
        uint64_t oldIndex = CounterHelper::increase(_numEntries, 1);
        if (oldIndex >= CounterHelper::load(_capacity)) {
            alienAtomicAdd64(_numEntries, uint64_t(-1));
            printf("Not enough fixed memory!\n");
            ABORT();
        }
        if (index) {
            *index = oldIndex;
        }
        return &getArray()[oldIndex];
    }

    __device__ __inline__ T& at(uint64_t index) { return getArray()[index]; }
    __device__ __inline__ T const& at(uint64_t index) const { return getArray()[index]; }

    __device__ __inline__ uint64_t decNumEntriesAndReturnOrigSize() { return alienAtomicAdd64(_numEntries, uint64_t(-1)); }

    __device__ __inline__ bool shouldResize(uint64_t arraySizeInc) const
    {
        return getNumEntries() + arraySizeInc > getCapacity() * ArrayCapacityHelper::getFillPercentage<T>(getCapacity());
    }
};

class Heap : public Array<uint8_t>
{
public:
    template <typename T>
    __device__ __inline__ T* getTypedSubArray(uint64_t numElements)
    {
        if (0 == numElements) {
            return nullptr;
        }
        uint64_t size = numElements * sizeof(T);
        size = size + GpuMemoryAlignmentBytes - (size % GpuMemoryAlignmentBytes);
        return reinterpret_cast<T*>(getSubArray(size));
    }

    __device__ __inline__ uint8_t* getRawSubArray(uint64_t size)
    {
        if (0 == size) {
            return nullptr;
        }
        size = size + GpuMemoryAlignmentBytes - (size % GpuMemoryAlignmentBytes);
        return getSubArray(size);
    }

    template <typename T>
    __device__ __inline__ T& atType(uint64_t address)
    {
        return *reinterpret_cast<T*>(*_data + address);
    }
    template <typename T>
    __device__ __inline__ T const& atType(uint64_t address) const
    {
        return *reinterpret_cast<T*>(*_data + address);
    }
};

// Data of UnmanagedArray is stored elsewhere
template <typename T>
class UnmanagedArray
{
private:
    int* _size;
    int* _numEntries;
    int* _numOrigEntries;

public:
    T** _data;

    UnmanagedArray() {}

    // Methods for host
    __host__ __inline__ void init()
    {
        CudaMemoryManager::getInstance().acquireMemory<int>(1, _numEntries);
        CudaMemoryManager::getInstance().acquireMemory<int>(1, _numOrigEntries);
        CudaMemoryManager::getInstance().acquireMemory<int>(1, _size);
        CudaMemoryManager::getInstance().acquireMemory<T*>(1, _data);

        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numOrigEntries, 0, sizeof(int)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numEntries, 0, sizeof(int)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_size, 0, sizeof(int)));
    }

    __host__ __inline__ void free()
    {
        CudaMemoryManager::getInstance().freeMemory(_numOrigEntries);
        CudaMemoryManager::getInstance().freeMemory(_numEntries);
        CudaMemoryManager::getInstance().freeMemory(_size);
        CudaMemoryManager::getInstance().freeMemory(_data);
    }

    // Methods for device
    __device__ __inline__ void setMemory(T* data, int size) const
    {
        *_data = data;
        *_size = size;
        *_numEntries = 0;
        *_numOrigEntries = 0;
    }
    __device__ __inline__ int getSize() const { return *_size; }
    __device__ __inline__ int saveNumEntries() const { return *_numOrigEntries = *_numEntries; }
    __device__ __inline__ int getNumEntries() const { return CounterHelper::load(_numEntries); }
    __device__ __inline__ int getNumOrigEntries() const { return CounterHelper::load(_numOrigEntries); }

    __device__ __inline__ T& at(int index) { return (*_data)[index]; }
    __device__ __inline__ T const& at(int index) const { return (*_data)[index]; }

    // Returns index if successful, otherwise -1
    __device__ __inline__ int tryAddEntry(T const& entry)
    {
        auto index = atomicAdd(_numEntries, 1);
        if (index < CounterHelper::load(_size)) {
            (*_data)[index] = entry;
            return index;
        } else {
            atomicSub(_numEntries, 1);
            return -1;
        }
    }

    __device__ __inline__ int tryGetEntries(int numEntries)
    {
        auto index = atomicAdd(_numEntries, numEntries);
        if (numEntries >= 0 && index <= CounterHelper::load(_size) - numEntries) {
            return index;
        } else {
            atomicSub(_numEntries, numEntries);
            return -1;
        }
    }
};
