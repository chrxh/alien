#include "StatisticsKernelsService.cuh"

#include <Engine/Impl/Kernels/KernelLauncher.cuh>
#include <Engine/Impl/Kernels/StatisticsKernels.cuh>

void StatisticsKernelsService::init() {}

void StatisticsKernelsService::shutdown() {}

void StatisticsKernelsService::updateStatistics(
    KernelLaunchSettings const& launchSettings,
    SimulationData const& data,
    SimulationStatistics const& simulationStatistics,
    BodyFormMap const& bodyFormMap,
    bool lineageAccumulatorGCNeeded)
{
    launchKernelOnDefaultStream(KERNEL(cudaResetStatistics), LaunchConfig{launchSettings.numBlocks, 8}, data, simulationStatistics, bodyFormMap);
    launchKernelOnDefaultStream(
        KERNEL(cudaCollectObjectAndCreatureStatistics), LaunchConfig{launchSettings.numBlocks, 8}, data, simulationStatistics, bodyFormMap);
    launchKernelOnDefaultStream(KERNEL(cudaCollectGenomeAndEnergyStatistics), LaunchConfig{launchSettings.numBlocks, 8}, data, simulationStatistics);
    launchKernelOnDefaultStream(KERNEL(cudaCompactLineageStatistics), LaunchConfig{launchSettings.numBlocks, 8}, simulationStatistics, bodyFormMap);
    if (lineageAccumulatorGCNeeded) {
        launchKernelOnDefaultStream(KERNEL(cudaPrepareLineageAccumulatorGC), LaunchConfig{launchSettings.numBlocks, 8}, simulationStatistics);
        launchKernelOnDefaultStream(KERNEL(cudaLineageAccumulatorGC), LaunchConfig{launchSettings.numBlocks, 8}, simulationStatistics);
        launchKernelOnDefaultStream(KERNEL(cudaFinishLineageAccumulatorGC), LaunchConfig{1, 1}, simulationStatistics);
    }
}
