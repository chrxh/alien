#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <sstream>
#include <string>
#include <vector>

#include <Base/AlienExceptions.h>
#include <Base/GlobalSettings.h>
#include <Base/KernelProfiler.h>
#include <Base/KernelTracer.h>
#include <Base/LoggingService.h>
#include <Base/Resources.h>
#include <Base/Singleton.h>

#include <cuda/helper_cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

class CudaContextState
{
    MAKE_SINGLETON(CudaContextState);

public:
    void setInvalid() { _invalid = true; }
    void reset() { _invalid = false; }
    bool isInvalid() const { return _invalid; }

private:
    bool _invalid = false;
};

// A simulation can continue after a failed allocation, but not if a kernel could not be executed. A browser executes the kernels in any case.
template <typename T>
void checkAndThrowError(T result, bool isAllocation = Const::IsWebApplication)
{
    if (result) {
        if (cudaError::cudaErrorMemoryAllocation == result && isAllocation) {
            cudaGetLastError();  // Reset error code
            log(Priority::Important, "GPU memory could not be allocated");
            throw MemoryAllocationException();
        }
        CudaContextState::get().setInvalid();
        std::stringstream stream;
        switch (result) {
        case cudaError::cudaErrorInsufficientDriver:
            stream << "Your graphics driver is not compatible with the required CUDA version. Please update your NVIDIA graphics driver and restart.";
            break;
        case cudaError::cudaErrorOperatingSystem:
            stream << "An operating system call within the CUDA API failed. Please check if your monitor is plugged to the correct graphics card.";
            break;
        case cudaError::cudaErrorInitializationError:
            stream
                << "CUDA could not be initialized. Please check the minimum hardware requirements. If fulfilled please update your NVIDIA graphics driver and "
                   "restart.";
            break;
        case cudaError::cudaErrorUnsupportedPtxVersion:
            stream << "A CUDA error occurred (cudaErrorUnsupportedPtxVersion). Please update your NVIDIA graphics driver and restart.";
            break;
        case cudaError::cudaErrorMemoryAllocation:
            stream << "A CUDA error occurred while allocating memory. A possible reason could be that there is not enough memory available.";
            break;
        case cudaError::cudaErrorIllegalAddress:
            stream << "A CUDA error occurred (cudaErrorIllegalAddress).";
            break;
        case cudaError::cudaErrorLaunchFailure:
            stream << "A CUDA error occurred (cudaErrorLaunchFailure).";
            break;
        default: {
            stream << "CUDA error.";
        } break;
        }
        stream << " Error code: " << result;
        auto text = stream.str();
        log(Priority::Important, text);
        DEVICE_RESET

        throw AlienException(text);
    }
}

#define CHECK_FOR_DEVICE_ERRORS(val) checkAndThrowError((val))
#define CHECK_FOR_ALLOCATION_ERRORS(val) checkAndThrowError((val), true)

#define ABORT() __trap()

#define NEAR_ZERO 1.0e-4f

#define DEVICE_CHECK(condition) \
    if (!(condition)) { \
        printf("Check failed. File: %s, Line: %d\n", __FILE__, __LINE__); \
        ABORT(); \
    }

// Some algorithms require one thread per row. A WebGPU block has a single thread that processes all rows.
#ifdef USE_WEBGPU
#define CHECK_BLOCK_SIZE(size)
#else
#define CHECK_BLOCK_SIZE(size) DEVICE_CHECK(blockDim.x == (size))
#endif

#define DEVICE_THROW_NOT_IMPLEMENTED() \
    printf("Not implemented error. File: %s, Line: %d\n", __FILE__, __LINE__); \
    ABORT();
