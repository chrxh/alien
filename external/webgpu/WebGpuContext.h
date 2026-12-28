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

    // The results are empty if the memory does not suffice. The memory for small ones is not checked because the GPU needs time for the answer.
    wgpu::Buffer tryToCreateBuffer(uint64_t size, wgpu::BufferUsage usage, std::string const& label);
    wgpu::Texture tryToCreateTexture(wgpu::TextureDescriptor const& descriptor);

    // Reads the submitted content of the buffer. The callback is called with the information whether it was successful.
    wgpu::Future mapForReading(wgpu::Buffer const& buffer, size_t size, std::function<void(bool)> const& callback);

    // Firefox compiles one shader after another and delivers neither pictures nor results in the meantime
    bool isCompilingInParallel() const { return !_isFirefox; }

    // Some kernels hang on Intel GPUs if their loops do not count the iterations
    bool needsLoopCounters() const { return _isIntel; }

    // Time since mapForReading had to deliver a result the last time
    double getIdleMilliseconds() const;

    bool isDeviceLost() const { return _deviceLost; }

    // First uncaptured validation error since the last call
    std::string takeError();

private:
    bool isMemorySufficient(uint64_t size, std::function<void()> const& createFunc);

    wgpu::Instance _instance;
    wgpu::Adapter _adapter;
    wgpu::Device _device;
    wgpu::Queue _queue;
    wgpu::Limits _limits;
    std::string _deviceName;
    std::string _error;
    bool _deviceLost = false;
    bool _isFirefox = false;
    bool _isIntel = false;
    int _numMissingResults = 0;
    double _lastResultTime = 0;
};

// Executes the kernels and manages the GPU heap
namespace webgpu
{
    // In the order of the compilation
    enum class KernelGroup
    {
        Display,  // Loads, saves and shows simulations
        Simulation,
        Editing,
        Test
    };

    // Starts to compile the kernels except those of the tests. Kernels that are still missing are compiled when they are needed.
    void startKernelCompilation();

    // Lies between 0 and 1, throws a std::runtime_error if a kernel could not be compiled
    float getKernelCompilationProgress();

    // The program ends as soon as the running compilations are finished
    void stopKernelCompilation();

    // Is also true if the compilation has not been started
    bool isKernelGroupReady(KernelGroup group);

    // Submits all recorded commands
    void flush();
}
