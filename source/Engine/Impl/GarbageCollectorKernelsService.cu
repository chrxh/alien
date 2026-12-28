#include "GarbageCollectorKernelsService.cuh"

#include <vector>
#include <new>

#include <Engine/Impl/Kernels/DebugKernels.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>

void GarbageCollectorKernelsService::init()
{
    CudaMemoryManager::getInstance().acquireMemory<bool>(1, _cudaBool);
    CudaMemoryManager::getInstance().acquireMemory<int>(1, _cudaNumWindows);
}

void GarbageCollectorKernelsService::shutdown()
{
    CudaMemoryManager::getInstance().freeMemory(_cudaBool);
    CudaMemoryManager::getInstance().freeMemory(_cudaNumWindows);
}

void GarbageCollectorKernelsService::cleanupAfterTimestep(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupGridsAndPointerArrays), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptRemainingObjectsAndEnergies), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptNumRemainingObjectsAndEnergies), LaunchConfig{1, 1}, data);

    launchKernelOnDefaultStream(KERNEL(cudaCheckIfCleanupIsNecessary), LaunchConfig{1, 1}, data, _cudaBool);
    cudaDeviceSynchronize();
    if (copyToHost(_cudaBool)) {
        cleanupHeap(launchSettings, data);
    }
}

void GarbageCollectorKernelsService::cleanupHeap(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearHeapGranules), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaMarkHeapGranulesOfObjects), LaunchConfig{launchSettings.numBlocks, 8}, data);
    calcHeapOffsets(launchSettings, data);
    launchKernelOnDefaultStream(KERNEL(cudaGroupObjects), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptGroupedObjects), LaunchConfig{1, 1}, data);

    launchKernelOnDefaultStream(KERNEL(cudaClearHeapGranules), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaMarkLiveHeapGranules), LaunchConfig{launchSettings.numBlocks, 8}, data);
    calcHeapOffsets(launchSettings, data);
    launchKernelOnDefaultStream(KERNEL(cudaUpdateHeapPointers), LaunchConfig{launchSettings.numBlocks, 8}, data);

    cudaDeviceSynchronize();
    auto numWindows = copyToHost(_cudaNumWindows);
    for (int windowIndex = 0; windowIndex < numWindows; ++windowIndex) {
        launchKernelOnDefaultStream(KERNEL(cudaCopyLiveHeapGranulesToWindow), LaunchConfig{launchSettings.numBlocks, 8}, data, windowIndex);
        launchKernelOnDefaultStream(KERNEL(cudaCopyWindowToHeap), LaunchConfig{launchSettings.numBlocks, 8}, data, windowIndex);
    }
    launchKernelOnDefaultStream(KERNEL(cudaAdoptNumLiveHeapBytes), LaunchConfig{1, 1}, data);
}

void GarbageCollectorKernelsService::cleanupAfterDataManipulation(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaPreparePointerArraysForCleanup), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupPointerArrays), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptRemainingObjectsAndEnergies), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptNumRemainingObjectsAndEnergies), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCleanupSpawningPointArray), LaunchConfig{1, 32}, data);
    launchKernelOnDefaultStream(KERNEL(cudaRemapSpawningPointIndices), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdoptRemainingSpawningPoints), LaunchConfig{1, 32}, data);

    cleanupHeap(launchSettings, data);
}

namespace
{
    template <typename T>
    void changeCapacityViaHost(Array<T> const& array, uint64_t numBytes, uint64_t newCapacity)
    {
        std::vector<uint8_t> content;
        try {
            content.resize(numBytes);
        } catch (std::bad_alloc const&) {
            throw MemoryAllocationException();
        }
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(content.data(), array.getArray_host(), numBytes, cudaMemcpyDeviceToHost));

        auto resizeAndRestoreContent = [&](uint64_t capacity) {
            array.resize(capacity);
            CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(array.getArray_host(), content.data(), numBytes, cudaMemcpyHostToDevice));
        };
        auto origCapacity = array.getCapacity_host();
        try {
            resizeAndRestoreContent(newCapacity);
        } catch (MemoryAllocationException const&) {
            try {
                resizeAndRestoreContent(origCapacity);
            } catch (MemoryAllocationException const& exception) {
                throw AlienException(exception.what());
            }
            throw;
        }
    }

    template <typename T>
    void changeCapacity(KernelLaunchSettings const& launchSettings, Array<T> const& array, uint64_t newCapacity)
    {
        if (array.getCapacity_host() == newCapacity) {
            return;
        }
        auto numBytes = array.getNumEntries_host() * sizeof(T);
        T* newData = nullptr;
        try {
            CudaMemoryManager::getInstance().acquireArrayMemory<T>(newCapacity, newData);
        } catch (MemoryAllocationException const&) {
            changeCapacityViaHost(array, numBytes, newCapacity);
            return;
        }
        launchKernelOnDefaultStream(
            KERNEL(cudaCopyMemory),
            LaunchConfig{launchSettings.numBlocks, 8},
            reinterpret_cast<uint64_t*>(newData),
            reinterpret_cast<uint64_t const*>(array.getArray_host()),
            (numBytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
        CHECK_FOR_DEVICE_ERRORS(cudaDeviceSynchronize());
        array.freeContent();
        array.setContent(newData, newCapacity);
    }
}

void GarbageCollectorKernelsService::changeCapacities(
    KernelLaunchSettings const& launchSettings,
    SimulationData const& data,
    ArraySizesForGpuEntities const& capacities)
{
    changeCapacity(launchSettings, data.entities.heap, capacities.heap);
    changeCapacity(launchSettings, data.entities.objects, capacities.objectArray);
    changeCapacity(launchSettings, data.entities.energies, capacities.energyArray);
    changeCapacity(launchSettings, data.entities.spawningPoints, capacities.spawningPointArray);
}

void GarbageCollectorKernelsService::relocateHeapPointers(KernelLaunchSettings const& launchSettings, SimulationData const& data, uint8_t* origHeap)
{
    if (data.entities.heap.getArray_host() == origHeap) {
        return;
    }
    launchKernelOnDefaultStream(KERNEL(cudaClearHeapGranules), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaRelocateHeapPointers), LaunchConfig{launchSettings.numBlocks, 8}, data, origHeap);
}

void GarbageCollectorKernelsService::calcHeapOffsets(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaCountLiveHeapGranules), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaCalcHeapSectionOffsets), LaunchConfig{1, 1}, data, _cudaNumWindows);
    launchKernelOnDefaultStream(KERNEL(cudaCalcHeapWordOffsets), LaunchConfig{launchSettings.numBlocks, 8}, data);
}
