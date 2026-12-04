#include "DataAccessKernelsService.cuh"

#include <Engine/Impl/Kernels/DataAccessKernels.cuh>
#include <Engine/Impl/Kernels/DebugKernels.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>

#include "EditKernelsService.cuh"
#include "GarbageCollectorKernelsService.cuh"
#include "SelectionKernelsService.cuh"

void DataAccessKernelsService::init()
{
    CudaMemoryManager::getInstance().acquireMemory(1, _cudaCellArray);
    CudaMemoryManager::getInstance().acquireMemory(1, _arraySizesGPU);
    CudaMemoryManager::getInstance().acquireMemory(1, _arraySizesTO);
    CudaMemoryManager::getInstance().acquireMemory(1, _foundResult);
}

void DataAccessKernelsService::shutdown()
{
    CudaMemoryManager::getInstance().freeMemory(_cudaCellArray);
    CudaMemoryManager::getInstance().freeMemory(_arraySizesGPU);
    CudaMemoryManager::getInstance().freeMemory(_arraySizesTO);
    CudaMemoryManager::getInstance().freeMemory(_foundResult);
}

ArraySizesForTOs DataAccessKernelsService::estimateCapacityNeededForTO(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    setValueToDevice(_arraySizesTO, ArraySizesForTOs{});
    launchKernelOnDefaultStream(KERNEL(cudaEstimateCapacityNeededForTO_step1), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaEstimateCapacityNeededForTO_step2), LaunchConfig{launchSettings.numBlocks, 8}, data, _arraySizesTO);
    cudaDeviceSynchronize();

    return copyToHost(_arraySizesTO);
}

void DataAccessKernelsService::getData(
    KernelLaunchSettings const& launchSettings,
    SimulationData const& data,
    int2 const& rectUpperLeft,
    int2 const& rectLowerRight,
    TOs const& to)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearDataTO), LaunchConfig{1, 1}, to);
    launchKernelOnDefaultStream(
        KERNEL(cudaPrepareCreaturesAndGenomesForConversionToTO), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data);
    launchKernelOnDefaultStream(KERNEL(cudaGetGenomeData), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetCreatureData), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetObjectDataWithoutConnections), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaResolveConnections), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetParticleData), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetSpawningPointData), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
}

void DataAccessKernelsService::getSelectedData(KernelLaunchSettings const& launchSettings, SimulationData const& data, bool includeClusters, TOs const& to)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearDataTO), LaunchConfig{1, 1}, to);
    launchKernelOnDefaultStream(KERNEL(cudaPrepareSelectedCreaturesForConversionToTO), LaunchConfig{launchSettings.numBlocks, 8}, includeClusters, data);
    launchKernelOnDefaultStream(KERNEL(cudaGetSelectedGenomeData), LaunchConfig{launchSettings.numBlocks, 8}, data, includeClusters, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetSelectedCreatureData), LaunchConfig{launchSettings.numBlocks, 8}, data, includeClusters, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetSelectedObjectDataWithoutConnections), LaunchConfig{launchSettings.numBlocks, 8}, data, includeClusters, to);
    launchKernelOnDefaultStream(KERNEL(cudaResolveConnections), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetSelectedEnergyData), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetSelectedSpawningPointData), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
}

void DataAccessKernelsService::getInspectedData(
    KernelLaunchSettings const& launchSettings,
    SimulationData const& data,
    InspectedEntityIds entityIds,
    TOs const& to)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearDataTO), LaunchConfig{1, 1}, to);
    launchKernelOnDefaultStream(KERNEL(cudaPrepareInspectedCreaturesAndGenomesForConversionToTO), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data);
    launchKernelOnDefaultStream(KERNEL(cudaGetInspectedGenomeData), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetInspectedCreatureData), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetInspectedObjectDataWithoutConnections), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaResolveConnections), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetInspectedEnergyData), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetInspectedSpawningPointData), LaunchConfig{launchSettings.numBlocks, 8}, entityIds, data, to);
}

void DataAccessKernelsService::getOverlayData(
    KernelLaunchSettings const& launchSettings,
    SimulationData const& data,
    int2 rectUpperLeft,
    int2 rectLowerRight,
    TOs const& to)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearDataTO), LaunchConfig{1, 1}, to);
    launchKernelOnDefaultStream(KERNEL(cudaGetOverlayData), LaunchConfig{launchSettings.numBlocks, 8}, rectUpperLeft, rectLowerRight, data, to);
}

ArraySizesForGpuEntities DataAccessKernelsService::estimateCapacityNeededForGpu(KernelLaunchSettings const& launchSettings, TOs const& to)
{
    setValueToDevice(_arraySizesGPU, ArraySizesForGpuEntities{});
    launchKernelOnDefaultStream(KERNEL(cudaEstimateCapacityNeededForGpu), LaunchConfig{launchSettings.numBlocks, 8}, to, _arraySizesGPU);
    cudaDeviceSynchronize();

    return copyToHost(_arraySizesGPU);
}

void DataAccessKernelsService::addData(KernelLaunchSettings const& launchSettings, SimulationData const& data, TOs const& to, bool selectData)
{
    launchKernelOnDefaultStream(KERNEL(cudaSaveNumEntries), LaunchConfig{1, 1}, data);
    launchKernelOnDefaultStream(KERNEL(cudaAdaptNumberGenerator), LaunchConfig{launchSettings.numBlocks, 8}, data.primaryNumberGen, to);

    launchKernelOnDefaultStream(KERNEL(cudaGetArraysBasedOnTO), LaunchConfig{1, 1}, data, to, _cudaCellArray);
    launchKernelOnDefaultStream(KERNEL(cudaSetGenomeDataFromTO), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaSetCreatureDataFromTO), LaunchConfig{launchSettings.numBlocks, 8}, data, to);
    launchKernelOnDefaultStream(KERNEL(cudaSetSpawningPointDataFromTO), LaunchConfig{1, 1}, data, to, selectData);
    launchKernelOnDefaultStream(KERNEL(cudaSetCellAndParticleDataFromTO), LaunchConfig{launchSettings.numBlocks, 8}, data, to, _cudaCellArray, selectData);
    GarbageCollectorKernelsService::get().cleanupAfterDataManipulation(launchSettings, data);
    if (selectData) {
        SelectionKernelsService::get().rolloutSelection(launchSettings, data);
    }
}

void DataAccessKernelsService::clearData(KernelLaunchSettings const& launchSettings, SimulationData const& data)
{
    launchKernelOnDefaultStream(KERNEL(cudaClearData), LaunchConfig{launchSettings.numBlocks, 8}, data);
}
