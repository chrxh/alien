#include "BenchmarkKernelsService.cuh"

#include <algorithm>
#include <chrono>

#include <cuda_runtime.h>

#include <Base/LoggingService.h>
#include <Base/StringHelper.h>

#include <Engine/Impl/Kernels/BenchmarkKernels.cuh>
#include <Engine/Impl/Kernels/CudaMemoryManager.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>

namespace
{
    auto constexpr MinMemorySize = 1u << 30;  // Browsers report the size of the largest buffer

    auto constexpr NumWords = 1 << 25;  // Exceeds the caches of GPUs
    auto constexpr NumResults = 1 << 20;
    auto constexpr NumLaunches = 5;

    // 5 times the duration of an RTX 4090
    auto constexpr MaxMilliseconds = 40.0;

    // GPUs need this time to raise their clock rates
    auto constexpr MeasuringTime = std::chrono::milliseconds(500);

    double measureMilliseconds(uint32_t* memory, uint32_t* results)
    {
        auto startTimepoint = std::chrono::steady_clock::now();
        for (int i = 0; i < NumLaunches; ++i) {
            launchKernelOnDefaultStream(KERNEL(cudaBenchmarkMemory), LaunchConfig{4096, 256}, memory, NumWords, results, NumResults);
        }
        CHECK_FOR_DEVICE_ERRORS(cudaStreamSynchronize(cudaStream_t{nullptr}));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTimepoint).count();
    }

    double measureMinMilliseconds(uint32_t* memory, uint32_t* results)
    {
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(memory, 0, sizeof(uint32_t) * NumWords));

        // The first measurement contains the preparation of the kernel
        auto result = measureMilliseconds(memory, results);

        auto startTimepoint = std::chrono::steady_clock::now();
        while (result > MaxMilliseconds && std::chrono::steady_clock::now() - startTimepoint < MeasuringTime) {
            result = std::min(result, measureMilliseconds(memory, results));
        }
        return result;
    }
}

bool BenchmarkKernelsService::isGpuSlow()
{
    size_t freeMemorySize = 0;
    size_t memorySize = 0;
    CHECK_FOR_DEVICE_ERRORS(cudaMemGetInfo(&freeMemorySize, &memorySize));
    if (memorySize < MinMemorySize) {
        log(Priority::Important, "GPU benchmark: insufficient memory");
        return true;
    }

    auto& memoryManager = CudaMemoryManager::getInstance();
    uint32_t* memory = nullptr;
    uint32_t* results = nullptr;
    auto result = true;
    try {
        memoryManager.acquireMemory(NumWords, memory);
        memoryManager.acquireMemory(NumResults, results);
        auto milliseconds = measureMinMilliseconds(memory, results);
        result = milliseconds > MaxMilliseconds;
        log(Priority::Important, "GPU benchmark: " + StringHelper::format(milliseconds, 1) + " ms, " + (result ? "slow" : "fast"));
    } catch (MemoryAllocationException const&) {
        log(Priority::Important, "GPU benchmark: insufficient memory");
    }
    memoryManager.freeMemory(results);
    memoryManager.freeMemory(memory);
    return result;
}
