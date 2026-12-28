#pragma once

#include <Base/Singleton.h>

#include <Engine/Interface/ArraySizesForGpuEntities.h>
#include <Engine/Interface/KernelLaunchSettings.h>

#include <Engine/Impl/Kernels/Base.cuh>
#include <Engine/Impl/Kernels/Definitions.cuh>
#include <Engine/Impl/Kernels/GarbageCollectorKernels.cuh>
#include <Engine/Impl/Kernels/Macros.cuh>

class GarbageCollectorKernelsService
{
    MAKE_SINGLETON_NO_DEFAULT_CONSTRUCTION(GarbageCollectorKernelsService);

public:
    void init();
    void shutdown();

    void cleanupAfterTimestep(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData);
    void cleanupHeap(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData);
    void cleanupAfterDataManipulation(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData);
    void changeCapacities(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData, ArraySizesForGpuEntities const& capacities);
    void relocateHeapPointers(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData, uint8_t* origHeap);

private:
    GarbageCollectorKernelsService() = default;

    void calcHeapOffsets(KernelLaunchSettings const& launchSettings, SimulationData const& simulationData);

    // GPU memory
    bool* _cudaBool = nullptr;
    int* _cudaNumWindows = nullptr;
};
