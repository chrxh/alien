#include "KernelCompilationHelper.h"

#ifdef USE_WEBGPU
#include <WebGpuContext.h>

float KernelCompilationHelper::getProgress()
{
    return webgpu::getKernelCompilationProgress();
}

bool KernelCompilationHelper::isFinishedForDisplay()
{
    return webgpu::isKernelGroupReady(webgpu::KernelGroup::Display);
}

bool KernelCompilationHelper::isFinishedForSimulation()
{
    return webgpu::isKernelGroupReady(webgpu::KernelGroup::Simulation);
}
#else
float KernelCompilationHelper::getProgress()
{
    return 1.0f;
}

bool KernelCompilationHelper::isFinishedForDisplay()
{
    return true;
}

bool KernelCompilationHelper::isFinishedForSimulation()
{
    return true;
}
#endif
