#include "KernelLaunchSettingsService.cuh"

#include <algorithm>
#include <ranges>

#include <cuda_runtime.h>

#include <Base/LoggingService.h>

#include <Data/EngineConstants.h>

#include <Engine/Impl/Kernels/Base.cuh>
#include <Engine/Impl/Kernels/SimulationKernels.cuh>

namespace
{
    auto constexpr MinBlocks = 1024;

    // Accounts for the register and shared memory budget of the actual kernel, including on future architectures
    int getBlocksPerMultiProcessor(int threadsPerBlock)
    {
        int result = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&result, cudaNextTimestep_physics_calcFluidForces, threadsPerBlock, 0) != cudaSuccess) {
            return 0;
        }
        return result;
    }
}

KernelLaunchSettings KernelLaunchSettingsService::deriveFromDevice(int deviceNumber) const
{
    KernelLaunchSettings result;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, deviceNumber) != cudaSuccess) {
        return result;
    }
    result.numBlocks = calcNumBlocks(prop.multiProcessorCount);
    result.fluidWarpsPerBlock = calcFluidWarpsPerBlock();

    log(Priority::Unimportant,
        "kernel launch: " + std::to_string(result.numBlocks) + " blocks, " + std::to_string(result.fluidWarpsPerBlock) + " warps per fluid block ("
            + std::to_string(prop.multiProcessorCount) + " multiprocessors, "
            + std::to_string(getBlocksPerMultiProcessor(result.fluidWarpsPerBlock * WARP_SIZE) * result.fluidWarpsPerBlock) + " resident warps each)");
    return result;
}

// Each block costs a few microseconds per kernel even without entities, which dominates the timestep of small simulations
int KernelLaunchSettingsService::calcNumBlocksForEntities(KernelLaunchSettings const& launchSettings, uint64_t numEntities) const
{
    auto constexpr EntitiesPerBlock = 16;
    auto result = MinBlocks;
    while (result < launchSettings.numBlocks && toUInt64(result) * EntitiesPerBlock < numEntities) {
        result *= 2;
    }
    return std::min(result, launchSettings.numBlocks);
}

int KernelLaunchSettingsService::calcNumBlocks(int multiProcessorCount) const
{
    auto constexpr BlocksPerMultiProcessor = 128;
    return std::max(MinBlocks, multiProcessorCount * BlocksPerMultiProcessor);
}

std::vector<int> KernelLaunchSettingsService::calcFluidResidentWarps() const
{
    std::vector<int> result;
    for (int warpsPerBlock = 1; warpsPerBlock <= MAX_FLUID_WARPS_PER_BLOCK; ++warpsPerBlock) {
        result.emplace_back(getBlocksPerMultiProcessor(warpsPerBlock * WARP_SIZE) * warpsPerBlock);
    }
    return result;
}

// Maximizes resident warps: with one warp per block the blocks-per-multiprocessor limit caps them below the warp
// slots. max_element takes the first maximum, so ties go to the smallest block, which divides the grid more evenly.
int KernelLaunchSettingsService::calcFluidWarpsPerBlock() const
{
    auto const residentWarps = calcFluidResidentWarps();
    return toInt(std::distance(residentWarps.begin(), std::ranges::max_element(residentWarps))) + 1;
}
