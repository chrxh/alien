#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include <webgpu/webgpu_cpp.h>

// WebGPU device shared by the simulation engine and the renderer
class WebGpuContext
{
public:
    static WebGpuContext& get();

    // Throws a std::runtime_error if the browser does not offer a suitable device
    void init();

    wgpu::Instance const& getInstance();
    wgpu::Device const& getDevice();
    wgpu::Queue const& getQueue();
    std::string const& getDeviceName();
    wgpu::Limits const& getLimits();

    // Suspends the WebAssembly stack until the future is completed (JSPI)
    void wait(wgpu::Future future);

    bool isDeviceLost() const { return _deviceLost; }

    // First uncaptured validation error since the last call
    std::string takeError();

private:
    wgpu::Instance _instance;
    wgpu::Adapter _adapter;
    wgpu::Device _device;
    wgpu::Queue _queue;
    wgpu::Limits _limits;
    std::string _deviceName;
    std::string _error;
    bool _deviceLost = false;
};

// Executes the kernels and manages the GPU heap
namespace webgpu
{
    // Starts to compile all kernels except those of the tests in parallel. Without this call they are compiled when they are needed.
    void startKernelCompilation();

    // Lies between 0 and 1, throws a std::runtime_error if a kernel could not be compiled
    float getKernelCompilationProgress();

    // Submits all recorded commands
    void flush();
}
