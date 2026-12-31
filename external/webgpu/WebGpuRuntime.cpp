#include "WebGpuContext.h"
#include "cuda_to_webgpu.h"
#include "platform/Threads.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <numeric>

#include <boost/json.hpp>

#include <emscripten.h>

// clang-format off
EM_JS_DEPS(webgpu_runtime, "$UTF8ToString,$stringToNewUTF8");

// WebGPU only reveals the vendor and the architecture of the GPU, but WebGL the model. The result is empty if both do not use the same GPU.
EM_JS(char*, gpu_get_model, (char const* vendor), {
    const context = new OffscreenCanvas(1, 1).getContext("webgl2", {powerPreference: "high-performance"});
    const extension = context?.getExtension("WEBGL_debug_renderer_info");
    const renderer = String(context?.getParameter(extension?.UNMASKED_RENDERER_WEBGL ?? context.RENDERER) ?? "").replace(/[(](R|TM)[)]/g, "");
    context?.getExtension("WEBGL_lose_context")?.loseContext();
    if (!renderer.toLowerCase().includes(UTF8ToString(vendor))) {
        return stringToNewUTF8("");
    }
    const isSimilarModel = renderer.includes("or similar");  // Firefox hides the model
    const pattern = isSimilarModel ? /NVIDIA|AMD|Intel|Apple|Qualcomm/ : /(NVIDIA|AMD|Radeon|Intel|Apple|Qualcomm) (?!NVIDIA|AMD|Intel|Qualcomm|Corporation)[^,()/]+/;
    return stringToNewUTF8((renderer.match(pattern)?.[0] ?? "").replace(/ Direct3D.*/, "").trim());
});

// Browsers check only every few milliseconds, Firefox every 100 ms, and after each submission whether the GPU has finished its work. Therefore, empty
// submissions follow as long as results are missing. The program waits for some of them, they are checked without a break for a short time.
EM_JS(void, queue_add_missing_results, (WGPUQueue queue, int number, int numWaits), {
    if (!globalThis.alienMissingResults) {
        const MaxMillisecondsWithoutBreak = 5;
        const MillisecondsBetweenSubmissions = 0.25;
        const missingResults = { number: 0, numWaits: 0, waitStart: 0, round: 0, isPolling: false, lastSubmission: 0 };
        const channel = new MessageChannel();
        const poll = round => {
            if (round === missingResults.round) {
                missingResults.isPolling = missingResults.number > 0;
                if (missingResults.isPolling) {
                    if (performance.now() - missingResults.lastSubmission >= MillisecondsBetweenSubmissions) {
                        WebGPU.getJsObject(queue).submit([]);
                        missingResults.lastSubmission = performance.now();
                    }
                    channel.port2.postMessage(round);
                }
            }
        };
        // Timers that start each other are delayed by at least 4 ms, those that are started by a message are not
        channel.port1.onmessage = event => {
            if (missingResults.numWaits > 0 && performance.now() - missingResults.waitStart < MaxMillisecondsWithoutBreak) {
                poll(event.data);
            } else {
                setTimeout(poll, 1, event.data);
            }
        };
        missingResults.startPolling = () => channel.port2.postMessage(++missingResults.round);
        globalThis.alienMissingResults = missingResults;
    }
    alienMissingResults.number += number;
    alienMissingResults.numWaits += numWaits;
    if (numWaits > 0) {
        alienMissingResults.waitStart = performance.now();
    }
    if (alienMissingResults.number > 0 && (!alienMissingResults.isPolling || numWaits > 0)) {
        alienMissingResults.isPolling = true;
        alienMissingResults.startPolling();
    }
});
// clang-format on

namespace
{
    char const* const KernelFile = "/kernels.json";

    auto constexpr ReservedCounterBytes = 0x50000u;  // Trap flag and locks for 64-bit atomics, see wasm_to_wgsl.py
    auto constexpr MaxCounterBytes = 4096u;          // Larger allocations are no counters
    auto constexpr MemoryAlignment = 256u;
    auto constexpr InitialMemoryBytes = 64ull * 1024 * 1024;
    auto constexpr MinCheckedBytes = 1024ull * 1024;
    auto constexpr MaxBytesPerPixel = 8ull;
    auto constexpr MaxReserveBytes = 64ull * 1024 * 1024;  // Larger buffers for downloads have exactly the needed size
    auto constexpr MinReadbackBytes = uint64_t(64) * 1024;
    auto constexpr MaxUnusedReadbackBuffers = 8u;
    auto constexpr UploadBufferBytes = 8u * 1024 * 1024;
    auto constexpr ArgumentBufferBytes = 4u * 1024 * 1024;
    auto constexpr ArgumentAlignment = 256u;
    auto constexpr WorkgroupSize = 64u;
    auto constexpr MaxWorkgroups = 65535u;
    auto constexpr MinInvocationsPerBlock = 32u;
    auto constexpr MaxParallelCompilations = 12;  // More of them delay the pictures and are not faster
    auto constexpr MinIdleMilliseconds = 5;
    auto constexpr MaxPauseMilliseconds = 1000;
    auto constexpr LaunchNumberIndex = 29;
    auto constexpr ArgsBlobWordsIndex = 31;

    char const* const FillShader = R"(
struct Parameters { base: u32, pitch: u32, width: u32, height: u32, value: u32, }
@group(0) @binding(2) var<uniform> parameters: Parameters;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= parameters.width * parameters.height { return; }
    memory[parameters.base + (index / parameters.width) * parameters.pitch + index % parameters.width] = parameters.value;
}
)";

    // The limit is never reached because the word of the arguments is zero, see wasm_to_wgsl.py. But the compiler does not know this.
    char const* const LoopCounter = R"(
var<private> numIterations = 0u;
fn countIteration() -> bool {
    numIterations += 1u;
    if numIterations < ~args[7][2] { return false; }
    atomicStore(&counters[0], 1u);
    return true;
}
)";

    void addLoopCounters(std::string& kernelCode)
    {
        std::string const loopStart = "++) {\n";
        for (auto position = kernelCode.find(loopStart); position != std::string::npos; position = kernelCode.find(loopStart, position)) {
            position += loopStart.size();
            kernelCode.insert(position, "if countIteration() { break; }\n");
        }
        kernelCode.append(LoopCounter);
    }

    // A kernel in the wrong group only results in a short waiting time
    webgpu::KernelGroup getGroup(std::string const& kernelName)
    {
        auto containsAny = [&](std::initializer_list<char const*> const& words) {
            return std::ranges::any_of(words, [&](char const* word) { return kernelName.contains(word); });
        };
        if (kernelName.starts_with("cudaTest")) {
            return webgpu::KernelGroup::Test;
        }
        if (kernelName.contains("rigidBodies")) {
            return webgpu::KernelGroup::Editing;  // Only few simulations need them
        }
        if (containsAny({"NextTimestep", "ApplyForceFields", "CleanupGrids", "LineageAccumulator", "Reconnection", "Cluster", "TakeUp", "Uptake"})) {
            return webgpu::KernelGroup::Simulation;
        }
        if (!kernelName.contains("Extract") && containsAny({"Select", "Inspect", "Change", "Create", "Stick", "DEBUG"})) {
            return webgpu::KernelGroup::Editing;
        }
        return webgpu::KernelGroup::Display;
    }

    uint64_t alignUp(uint64_t value, uint64_t alignment)
    {
        return (value + alignment - 1) / alignment * alignment;
    }

    std::string toString(wgpu::StringView view)
    {
        return std::string(static_cast<std::string_view>(view));
    }

    // Part of the GPU heap with an own buffer, see MEMORIES in wasm_to_wgsl.py
    struct Memory
    {
        std::string name;
        uint32_t base = 0;
        uint32_t binding = 0;
        uint64_t maxSize = 0;
        uint64_t size = 0;
        wgpu::Buffer buffer;
        wgpu::ComputePipeline fillPipeline;
        std::map<uint64_t, uint64_t> freeRegions;  // Offset to size
        std::unordered_map<uint64_t, uint64_t> allocations;
    };

    struct Kernel
    {
        std::string name;
        webgpu::KernelGroup group = webgpu::KernelGroup::Display;
        std::string code;
        wgpu::ComputePipeline pipeline;
        std::optional<wgpu::Future> compilation;
        bool scheduled = false;  // Counts for the progress
        bool failed = false;
    };

    struct MemoryRegion
    {
        void* target = nullptr;
        uint32_t source = 0;
        size_t size = 0;
    };

    // Reads the GPU heap while the calculations go on
    struct Download
    {
        std::vector<MemoryRegion> regions;
        wgpu::Buffer buffer;
        uint64_t size = 0;
        std::optional<wgpu::Future> future;
        bool finished = false;
        std::chrono::steady_clock::time_point finishTimepoint;
        bool success = false;
        cudaError_t error = cudaSuccess;
    };

    class Runtime
    {
    public:
        static Runtime& get()
        {
            static auto& instance = *new Runtime();  // Is not released for the same reason as WebGpuContext
            return instance;
        }

        void init();
        cudaError_t reset();

        cudaError_t allocate(void** pointer, uint64_t size, webgpu::MemoryUsage usage);
        cudaError_t free(void* pointer);
        cudaError_t upload(uint32_t target, void const* source, size_t size);
        cudaError_t download(void* target, uint32_t source, size_t size);
        std::shared_ptr<Download> startDownload(std::vector<MemoryRegion> const& regions);
        cudaError_t finishDownload(Download& download);
        void requestRegion(MemoryRegion const& region) { _requestedRegions.emplace_back(region); }
        std::shared_ptr<Download> startDownloadOfRequestedRegions() { return startDownload(std::exchange(_requestedRegions, {})); }
        cudaError_t fill(uint32_t target, size_t pitch, int value, size_t width, size_t height);
        cudaError_t copyToSymbol(std::string const& symbol, void const* source, size_t size);
        cudaError_t map(void** pointer, wgpu::Buffer const& target, size_t size);
        void copyMappedBuffers();
        void dispatch(char const* name, int gridSize, int blockSize, webgpu::KernelArguments const& arguments);
        void flush();

        void startCompilation();
        void stopCompilation();
        float getCompilationProgress() const;
        bool isReady(webgpu::KernelGroup group) const { return _missingCode.at(static_cast<int>(group)) == 0; }

        cudaError_t takeError()
        {
            auto result = _error;
            _error = cudaSuccess;
            return result;
        }

    private:
        void startCompilation(Kernel& kernel);
        void startWaitingCompilations();
        void checkCompilation(Kernel const& kernel) const;
        wgpu::ComputePipeline const& getPipeline(Kernel& kernel);
        wgpu::ComputePipelineDescriptor createPipelineDescriptor(wgpu::ShaderModule const& module);
        wgpu::ShaderModule createShaderModule(std::string const& name, std::string const& code);
        bool grow(Memory& memory, uint64_t requiredSize);
        Memory& getMemory(uint32_t address);
        Memory& getMemory(webgpu::MemoryUsage usage) { return _memories.at(static_cast<int>(usage)); }
        void updateBindGroup();
        wgpu::CommandEncoder& getEncoder();
        wgpu::ComputePassEncoder& getComputePass();
        void endComputePass();
        uint32_t writeArguments(void const* data, uint32_t size);
        void markAsModified(uint32_t address);
        wgpu::Buffer getReadbackBuffer(uint64_t size);

        bool _initialized = false;
        cudaError_t _error = cudaSuccess;

        uint32_t _constBase = 0;
        uint32_t _argsBase = 0;
        uint32_t _argsBlobOffset = 0;
        std::unordered_map<std::string, uint32_t> _symbols;
        std::unordered_map<std::string, Kernel> _kernels;
        std::deque<Kernel*> _waitingKernels;
        int _numRunningCompilations = 0;
        double _lastCompilationTime = 0;
        bool _isCompilationPostponed = false;
        std::array<size_t, 4> _missingCode = {};  // Size of the scheduled code that is not compiled yet for each kernel group
        size_t _scheduledCode = 0;

        std::vector<Memory> _memories;  // In the order of webgpu::MemoryUsage, sorted by the address

        struct MappedBuffer
        {
            wgpu::Buffer target;
            uint64_t size = 0;
            bool modified = false;
        };
        std::unordered_map<uint32_t, MappedBuffer> _mappedBuffers;

        wgpu::Buffer _constants;
        wgpu::Buffer _upload;
        uint64_t _uploadPosition = 0;
        wgpu::Buffer _arguments;
        std::vector<uint8_t> _pendingArguments;  // Uploaded by the next flush
        uint32_t _numLaunches = 0;
        std::vector<wgpu::Buffer> _unusedReadbackBuffers;
        std::vector<MemoryRegion> _requestedRegions;

        wgpu::BindGroupLayout _bindGroupLayout;
        wgpu::PipelineLayout _pipelineLayout;
        wgpu::BindGroup _bindGroup;

        wgpu::CommandEncoder _encoder;
        wgpu::ComputePassEncoder _computePass;
    };
}

struct WebGpuEvent
{
    std::shared_ptr<Download> download;
};

/************************************************************************/
/* Context                                                              */
/************************************************************************/
WebGpuContext& WebGpuContext::get()
{
    // The WebGPU library does not support that its objects are released when the program ends
    static auto& instance = *new WebGpuContext();
    return instance;
}

void WebGpuContext::init()
{
    if (_device) {
        return;
    }
    // clang-format off
    auto isSupported = EM_ASM_INT({ return typeof navigator !== 'undefined' && !!navigator.gpu; });
    // clang-format on
    if (!isSupported) {
        throw std::runtime_error("This browser does not support WebGPU.");
    }
    wgpu::InstanceFeatureName features[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor instanceDescriptor;
    instanceDescriptor.requiredFeatureCount = 1;
    instanceDescriptor.requiredFeatures = features;
    _instance = wgpu::CreateInstance(&instanceDescriptor);

    wgpu::RequestAdapterOptions adapterOptions;
    adapterOptions.powerPreference = wgpu::PowerPreference::HighPerformance;
    wait(_instance.RequestAdapter(
        &adapterOptions, wgpu::CallbackMode::WaitAnyOnly, [this](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message) {
            if (status == wgpu::RequestAdapterStatus::Success) {
                _adapter = std::move(adapter);
            } else {
                _error = toString(message);
            }
        }));
    if (!_adapter) {
        throw std::runtime_error("No GPU is available for WebGPU. " + takeError());
    }

    _isFirefox = EM_ASM_INT({ return navigator.userAgent.includes('Firefox'); });

    wgpu::Limits supportedLimits;
    _adapter.GetLimits(&supportedLimits);
    _limits.maxBufferSize = supportedLimits.maxBufferSize;
    _limits.maxStorageBufferBindingSize = supportedLimits.maxStorageBufferBindingSize;
    _limits.maxTextureDimension2D = supportedLimits.maxTextureDimension2D;

    wgpu::AdapterInfo info;
    _adapter.GetInfo(&info);
    _deviceName = toString(info.description);
    if (_deviceName.empty()) {
        auto vendor = toString(info.vendor);
        auto model = gpu_get_model(vendor.c_str());
        _deviceName = *model != 0 ? std::string(model) : vendor + " " + toString(info.architecture);
        std::free(model);
    }
    _isIntel = toString(info.vendor) == "intel" || _deviceName.contains("Intel");  // Firefox hides the vendor

    wgpu::DeviceDescriptor deviceDescriptor;
    deviceDescriptor.requiredLimits = &_limits;
    deviceDescriptor.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous, [this](wgpu::Device const&, wgpu::DeviceLostReason reason, wgpu::StringView message) {
            _deviceLost = true;
            if (reason != wgpu::DeviceLostReason::Destroyed) {
                std::fprintf(stderr, "WebGPU device lost: %s\n", toString(message).c_str());
            }
        });
    deviceDescriptor.SetUncapturedErrorCallback([](wgpu::Device const&, wgpu::ErrorType, wgpu::StringView message) {
        auto& error = WebGpuContext::get()._error;
        if (error.empty()) {
            error = toString(message);
            std::fprintf(stderr, "WebGPU error: %s\n", error.c_str());
        }
    });
    wait(_adapter.RequestDevice(
        &deviceDescriptor, wgpu::CallbackMode::WaitAnyOnly, [this](wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
            if (status == wgpu::RequestDeviceStatus::Success) {
                _device = std::move(device);
            } else {
                _error = toString(message);
            }
        }));
    if (!_device) {
        throw std::runtime_error("The GPU could not be initialized. " + takeError());
    }
    _device.GetLimits(&_limits);
    _queue = _device.GetQueue();

    // The page remains open after the end of the program, its GPU memory is not needed any more
    std::atexit([] {
        EM_ASM({
            if (globalThis.alienMissingResults) {
                alienMissingResults.number = 0;
            }
        });
        get()._device.Destroy();
    });
}

wgpu::Instance const& WebGpuContext::getInstance()
{
    init();
    return _instance;
}

wgpu::Device const& WebGpuContext::getDevice()
{
    init();
    return _device;
}

wgpu::Queue const& WebGpuContext::getQueue()
{
    init();
    return _queue;
}

std::string const& WebGpuContext::getDeviceName()
{
    init();
    return _deviceName;
}

wgpu::Limits const& WebGpuContext::getLimits()
{
    init();
    return _limits;
}

void WebGpuContext::wait(wgpu::Future future)
{
    if (_queue) {
        queue_add_missing_results(_queue.Get(), 1, 1);
    }
    webgpu::suspend([&] { _instance.WaitAny(future, UINT64_MAX); });
    if (_queue) {
        queue_add_missing_results(_queue.Get(), -1, -1);
    }
}

wgpu::Buffer WebGpuContext::tryToCreateBuffer(uint64_t size, wgpu::BufferUsage usage, std::string const& label)
{
    if (size > _limits.maxBufferSize) {
        return nullptr;
    }
    wgpu::BufferDescriptor descriptor;
    descriptor.size = size;
    descriptor.usage = usage;
    descriptor.label = wgpu::StringView(label.data(), label.size());
    wgpu::Buffer result;
    return isMemorySufficient(size, [&] { result = _device.CreateBuffer(&descriptor); }) ? result : nullptr;
}

wgpu::Texture WebGpuContext::tryToCreateTexture(wgpu::TextureDescriptor const& descriptor)
{
    auto size = MaxBytesPerPixel * descriptor.size.width * descriptor.size.height;
    wgpu::Texture result;
    return isMemorySufficient(size, [&] { result = _device.CreateTexture(&descriptor); }) ? result : nullptr;
}

double WebGpuContext::getIdleMilliseconds() const
{
    return _numMissingResults > 0 ? 0 : emscripten_get_now() - _lastResultTime;
}

bool WebGpuContext::isMemorySufficient(uint64_t size, std::function<void()> const& createFunc)
{
    if (size < MinCheckedBytes) {
        createFunc();
        return true;
    }
    _device.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
    createFunc();
    auto result = true;
    ++_numMissingResults;
    wait(_device.PopErrorScope(wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView) {
        result = type == wgpu::ErrorType::NoError;
    }));
    --_numMissingResults;
    _lastResultTime = emscripten_get_now();
    return result;
}

wgpu::Future WebGpuContext::mapForReading(wgpu::Buffer const& buffer, size_t size, std::function<void(bool)> const& callback)
{
    ++_numMissingResults;
    queue_add_missing_results(_queue.Get(), 1, 0);
    return buffer.MapAsync(wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::AllowSpontaneous, [this, callback](wgpu::MapAsyncStatus status, wgpu::StringView) {
        --_numMissingResults;
        _lastResultTime = emscripten_get_now();
        queue_add_missing_results(_queue.Get(), -1, 0);
        callback(status == wgpu::MapAsyncStatus::Success);
    });
}

std::string WebGpuContext::takeError()
{
    auto result = std::move(_error);
    _error.clear();
    return result;
}

/************************************************************************/
/* Runtime                                                              */
/************************************************************************/
void Runtime::init()
{
    if (_initialized) {
        return;
    }
    auto& context = WebGpuContext::get();
    auto const& device = context.getDevice();

    // Kernels
    auto file = std::fopen(KernelFile, "rb");
    if (!file) {
        throw std::runtime_error("The GPU kernels are missing.");
    }
    std::fseek(file, 0, SEEK_END);
    std::string content(std::ftell(file), '\0');
    std::rewind(file);
    std::fread(content.data(), 1, content.size(), file);
    std::fclose(file);
    auto const json = boost::json::parse(content).as_object();
    auto toAddress = [](boost::json::value const& value) { return value.to_number<uint32_t>(); };
    _constBase = toAddress(json.at("constBase"));
    _argsBase = toAddress(json.at("argsBase"));
    _argsBlobOffset = toAddress(json.at("argsBlobOffset"));
    for (auto const& [name, address] : json.at("symbols").as_object()) {
        _symbols.emplace(std::string(name), toAddress(address));
    }
    auto const& functions = json.at("functions").as_object();
    for (auto const& [name, description] : json.at("kernels").as_object()) {
        Kernel kernel;
        kernel.name = name;
        kernel.group = getGroup(kernel.name);
        auto append = [&](boost::json::value const& code) {
            auto const& string = code.as_string();
            kernel.code.append(string.data(), string.size()).append("\n");
        };
        auto const& memory = json.at("memory").at(description.at("memory").as_string());
        append(memory.at("bindings"));
        for (auto const& declaration : description.at("library").as_array()) {
            append(json.at("library").at(declaration.as_string()));
        }
        for (auto const& declaration : description.at("memoryLibrary").as_array()) {
            append(memory.at("library").at(declaration.as_string()));
        }
        for (auto const& function : description.at("functions").as_array()) {
            append(functions.at(std::to_string(toAddress(function))));
        }
        append(description.at("entry"));
        if (context.needsLoopCounters()) {
            addLoopCounters(kernel.code);
        }
        _kernels.emplace(kernel.name, std::move(kernel));
    }

    // Buffers
    auto createBuffer = [&](uint64_t size, wgpu::BufferUsage usage, char const* label) {
        wgpu::BufferDescriptor descriptor;
        descriptor.size = size;
        descriptor.usage = usage;
        descriptor.label = label;
        return device.CreateBuffer(&descriptor);
    };
    _upload = createBuffer(UploadBufferBytes, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc, "upload");
    _arguments = createBuffer(ArgumentBufferBytes, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform, "arguments");

    auto const& encodedConstants = json.at("constants").as_string();
    std::vector<uint8_t> constants;
    uint32_t bits = 0;
    int numBits = 0;
    for (auto character : encodedConstants) {
        static std::string const Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        auto value = Alphabet.find(character);
        if (value == std::string::npos) {
            break;
        }
        bits = bits << 6 | static_cast<uint32_t>(value);
        numBits += 6;
        if (numBits >= 8) {
            numBits -= 8;
            constants.emplace_back(static_cast<uint8_t>(bits >> numBits));
        }
    }
    constants.resize(alignUp(constants.size(), 16));
    _constants = createBuffer(constants.size(), wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform, "constants");
    context.getQueue().WriteBuffer(_constants, 0, constants.data(), constants.size());

    // Layout
    auto const& memories = json.at("memories").as_array();
    for (size_t i = 0; i < memories.size(); ++i) {
        auto const& description = memories.at(i);
        Memory memory;
        memory.name = description.at("name").as_string();
        memory.base = toAddress(description.at("base"));
        memory.binding = toAddress(description.at("binding"));
        auto end = i + 1 < memories.size() ? toAddress(memories.at(i + 1).at("base")) : uint64_t(0xffffffff);
        memory.maxSize = std::min({context.getLimits().maxBufferSize, context.getLimits().maxStorageBufferBindingSize, end - memory.base}) / 4096 * 4096;
        _memories.emplace_back(std::move(memory));
    }
    std::vector<wgpu::BindGroupLayoutEntry> entries(2 + _memories.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        entries.at(i).binding = i < 2 ? i + 1 : _memories.at(i - 2).binding;
        entries.at(i).visibility = wgpu::ShaderStage::Compute;
        entries.at(i).buffer.type = i < 2 ? wgpu::BufferBindingType::Uniform : wgpu::BufferBindingType::Storage;
        entries.at(i).buffer.hasDynamicOffset = entries.at(i).binding == 2;
    }
    wgpu::BindGroupLayoutDescriptor layoutDescriptor;
    layoutDescriptor.entryCount = entries.size();
    layoutDescriptor.entries = entries.data();
    _bindGroupLayout = device.CreateBindGroupLayout(&layoutDescriptor);
    wgpu::PipelineLayoutDescriptor pipelineLayoutDescriptor;
    pipelineLayoutDescriptor.bindGroupLayoutCount = 1;
    pipelineLayoutDescriptor.bindGroupLayouts = &_bindGroupLayout;
    _pipelineLayout = device.CreatePipelineLayout(&pipelineLayoutDescriptor);

    _initialized = true;
    for (auto& memory : _memories) {
        auto binding = "@group(0) @binding(" + std::to_string(memory.binding) + ") var<storage, read_write> memory: array<u32>;\n";
        auto fillDescriptor = createPipelineDescriptor(createShaderModule("fill " + memory.name, binding + FillShader));
        memory.fillPipeline = device.CreateComputePipeline(&fillDescriptor);
    }
    if (reset() != cudaSuccess) {
        throw std::runtime_error("Not enough GPU memory available.");
    }
}

// Releases all allocations
cudaError_t Runtime::reset()
{
    flush();
    _error = cudaSuccess;
    _mappedBuffers.clear();
    for (auto& buffer : _unusedReadbackBuffers) {
        buffer.Destroy();
    }
    _unusedReadbackBuffers.clear();
    for (auto& memory : _memories) {
        if (memory.buffer) {
            memory.buffer.Destroy();
            memory.buffer = nullptr;
        }
        memory.size = 0;
        memory.freeRegions.clear();
        memory.allocations.clear();
    }
    for (auto& memory : _memories) {
        if (!grow(memory, std::min(InitialMemoryBytes, memory.maxSize))) {
            return cudaErrorMemoryAllocation;
        }
    }
    return cudaSuccess;
}

wgpu::ShaderModule Runtime::createShaderModule(std::string const& name, std::string const& code)
{
    wgpu::ShaderSourceWGSL source;
    source.code = wgpu::StringView(code.data(), code.size());
    wgpu::ShaderModuleDescriptor descriptor;
    descriptor.nextInChain = &source;
    descriptor.label = wgpu::StringView(name.data(), name.size());
    return WebGpuContext::get().getDevice().CreateShaderModule(&descriptor);
}

wgpu::ComputePipelineDescriptor Runtime::createPipelineDescriptor(wgpu::ShaderModule const& module)
{
    wgpu::ComputePipelineDescriptor result;
    result.layout = _pipelineLayout;
    result.compute.module = module;
    result.compute.entryPoint = "main";
    return result;
}

void Runtime::startCompilation(Kernel& kernel)
{
    if (kernel.compilation) {
        return;
    }
    auto descriptor = createPipelineDescriptor(createShaderModule(kernel.name, kernel.code));
    ++_numRunningCompilations;
    auto callback = [this, &kernel](wgpu::CreatePipelineAsyncStatus status, wgpu::ComputePipeline pipeline, wgpu::StringView message) {
        --_numRunningCompilations;
        _lastCompilationTime = emscripten_get_now();
        if (status == wgpu::CreatePipelineAsyncStatus::Success) {
            kernel.pipeline = std::move(pipeline);
            if (kernel.scheduled) {
                _missingCode.at(static_cast<int>(kernel.group)) -= kernel.code.size();
            }
        } else {
            kernel.failed = true;
            std::fprintf(stderr, "Kernel %s: %s\n", kernel.name.c_str(), toString(message).c_str());
        }
        startWaitingCompilations();
    };
    kernel.compilation = WebGpuContext::get().getDevice().CreateComputePipelineAsync(&descriptor, wgpu::CallbackMode::AllowSpontaneous, callback);
}

void Runtime::startWaitingCompilations()
{
    auto const& context = WebGpuContext::get();
    auto maxRunningCompilations = context.isCompilingInParallel() ? MaxParallelCompilations : 1;
    while (!_waitingKernels.empty() && _numRunningCompilations < maxRunningCompilations) {

        // Loading and saving a simulation needs many results of the GPU in succession
        if (!context.isCompilingInParallel() && context.getIdleMilliseconds() < MinIdleMilliseconds
            && emscripten_get_now() - _lastCompilationTime < MaxPauseMilliseconds) {
            if (!_isCompilationPostponed) {
                _isCompilationPostponed = true;
                auto callback = [](void* runtime) {
                    static_cast<Runtime*>(runtime)->_isCompilationPostponed = false;
                    static_cast<Runtime*>(runtime)->startWaitingCompilations();
                };
                emscripten_async_call(callback, this, MinIdleMilliseconds);
            }
            return;
        }
        auto& kernel = *_waitingKernels.front();
        _waitingKernels.pop_front();
        if (!kernel.compilation) {
            startCompilation(kernel);
        }
    }
}

void Runtime::checkCompilation(Kernel const& kernel) const
{
    if (kernel.failed) {
        throw std::runtime_error("The GPU kernel " + kernel.name + " could not be compiled.");
    }
}

wgpu::ComputePipeline const& Runtime::getPipeline(Kernel& kernel)
{
    if (!kernel.compilation && _waitingKernels.empty()) {
        // The other kernels with this prefix are needed next and compile in parallel
        auto prefix = kernel.name.substr(0, kernel.name.find('_'));
        for (auto& [name, otherKernel] : _kernels) {
            if (name.substr(0, name.find('_')) == prefix) {
                startCompilation(otherKernel);
            }
        }
    }
    startCompilation(kernel);
    if (!kernel.pipeline) {
        WebGpuContext::get().wait(*kernel.compilation);
    }
    checkCompilation(kernel);
    return kernel.pipeline;
}

void Runtime::startCompilation()
{
    init();
    auto isCompilingInParallel = WebGpuContext::get().isCompilingInParallel();
    auto lastGroup = isCompilingInParallel ? webgpu::KernelGroup::Editing : webgpu::KernelGroup::Simulation;
    for (auto& [name, kernel] : _kernels) {
        if (kernel.group <= lastGroup && !kernel.compilation) {
            kernel.scheduled = true;
            _missingCode.at(static_cast<int>(kernel.group)) += kernel.code.size();
            _scheduledCode += kernel.code.size();
            _waitingKernels.emplace_back(&kernel);
        }
    }

    // Large kernels determine the time of a parallel compilation, small ones let the user interface react soon otherwise
    std::ranges::sort(_waitingKernels, {}, [&](Kernel const* kernel) {
        auto size = static_cast<int64_t>(kernel->code.size());
        return std::pair(kernel->group, isCompilingInParallel ? -size : size);
    });
    startWaitingCompilations();
}

void Runtime::stopCompilation()
{
    _waitingKernels.clear();
}

float Runtime::getCompilationProgress() const
{
    for (auto const& [name, kernel] : _kernels) {
        checkCompilation(kernel);
    }
    auto missingCode = std::accumulate(_missingCode.begin(), _missingCode.end(), size_t(0));
    return missingCode == 0 ? 1.0f : 1.0f - static_cast<float>(missingCode) / static_cast<float>(_scheduledCode);
}

bool Runtime::grow(Memory& memory, uint64_t requiredSize)
{
    if (requiredSize > memory.maxSize) {
        return false;
    }
    auto constexpr Usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
    auto newSize = std::min(std::max(requiredSize, memory.size * 2), memory.maxSize);
    auto newBuffer = WebGpuContext::get().tryToCreateBuffer(newSize, Usage, memory.name);
    if (!newBuffer) {
        newSize = requiredSize;
        newBuffer = WebGpuContext::get().tryToCreateBuffer(newSize, Usage, memory.name);
    }
    if (!newBuffer) {
        return false;
    }

    if (memory.buffer) {
        endComputePass();
        getEncoder().CopyBufferToBuffer(memory.buffer, 0, newBuffer, 0, memory.size);
        flush();
        memory.buffer.Destroy();
    }
    auto isNewCounterMemory = memory.size == 0 && &memory == &getMemory(webgpu::MemoryUsage::Counter);
    auto oldSize = isNewCounterMemory ? ReservedCounterBytes : memory.size;
    memory.buffer = newBuffer;
    memory.size = newSize;
    updateBindGroup();

    // Append the new region
    if (!memory.freeRegions.empty()) {
        auto& [offset, size] = *memory.freeRegions.rbegin();
        if (offset + size == oldSize) {
            size += newSize - oldSize;
            return true;
        }
    }
    memory.freeRegions.emplace(oldSize, newSize - oldSize);
    return true;
}

Memory& Runtime::getMemory(uint32_t address)
{
    auto index = 0;
    for (int i = 1; i < static_cast<int>(_memories.size()); ++i) {
        if (address >= _memories.at(i).base) {
            index = i;
        }
    }
    return _memories.at(index);
}

void Runtime::updateBindGroup()
{
    std::vector<wgpu::BindGroupEntry> entries(2);
    entries.at(0).binding = 1;
    entries.at(0).buffer = _constants;
    entries.at(1).binding = 2;
    entries.at(1).buffer = _arguments;
    entries.at(1).size = webgpu::KernelArguments::MaxBytes + 256;
    for (auto const& memory : _memories) {
        if (!memory.buffer) {
            return;
        }
        wgpu::BindGroupEntry entry;
        entry.binding = memory.binding;
        entry.buffer = memory.buffer;
        entries.emplace_back(entry);
    }
    wgpu::BindGroupDescriptor descriptor;
    descriptor.layout = _bindGroupLayout;
    descriptor.entryCount = entries.size();
    descriptor.entries = entries.data();
    _bindGroup = WebGpuContext::get().getDevice().CreateBindGroup(&descriptor);
}

wgpu::CommandEncoder& Runtime::getEncoder()
{
    if (!_encoder) {
        _encoder = WebGpuContext::get().getDevice().CreateCommandEncoder();
    }
    return _encoder;
}

wgpu::ComputePassEncoder& Runtime::getComputePass()
{
    if (!_computePass) {
        _computePass = getEncoder().BeginComputePass();
    }
    return _computePass;
}

void Runtime::endComputePass()
{
    if (_computePass) {
        _computePass.End();
        _computePass = nullptr;
    }
}

void Runtime::flush()
{
    if (!_encoder) {
        return;
    }
    endComputePass();
    if (!_pendingArguments.empty()) {
        WebGpuContext::get().getQueue().WriteBuffer(_arguments, 0, _pendingArguments.data(), _pendingArguments.size());
        _pendingArguments.clear();
    }
    auto commands = _encoder.Finish();
    _encoder = nullptr;
    WebGpuContext::get().getQueue().Submit(1, &commands);
    _uploadPosition = 0;
}

cudaError_t Runtime::allocate(void** pointer, uint64_t size, webgpu::MemoryUsage usage)
{
    init();
    if (usage == webgpu::MemoryUsage::Counter && size > MaxCounterBytes) {
        usage = webgpu::MemoryUsage::Grid;
    }
    auto& memory = getMemory(usage);
    auto& freeRegions = memory.freeRegions;
    auto alignedSize = alignUp(std::max(size, uint64_t(1)), MemoryAlignment);
    while (true) {
        for (auto it = freeRegions.begin(); it != freeRegions.end(); ++it) {
            auto [offset, regionSize] = *it;
            if (regionSize < alignedSize) {
                continue;
            }
            freeRegions.erase(it);
            if (regionSize > alignedSize) {
                freeRegions.emplace(offset + alignedSize, regionSize - alignedSize);
            }
            memory.allocations.emplace(offset, alignedSize);
            *pointer = reinterpret_cast<void*>(static_cast<uintptr_t>(memory.base + offset));
            return cudaSuccess;
        }
        auto requiredSize = memory.size + alignedSize;
        if (!freeRegions.empty()) {
            auto [offset, regionSize] = *freeRegions.rbegin();
            if (offset + regionSize == memory.size) {
                requiredSize -= regionSize;
            }
        }
        if (!grow(memory, requiredSize)) {
            return cudaErrorMemoryAllocation;
        }
    }
}

cudaError_t Runtime::free(void* pointer)
{
    if (!pointer) {
        return cudaSuccess;
    }
    uint32_t address = reinterpret_cast<uintptr_t>(pointer);
    auto& memory = getMemory(address);
    auto& freeRegions = memory.freeRegions;
    auto findResult = memory.allocations.find(address - memory.base);
    if (findResult == memory.allocations.end()) {
        return cudaErrorIllegalAddress;
    }
    auto [offset, size] = *findResult;
    memory.allocations.erase(findResult);
    _mappedBuffers.erase(address);

    // Merge with the neighbors
    auto next = freeRegions.lower_bound(offset);
    if (next != freeRegions.end() && offset + size == next->first) {
        size += next->second;
        next = freeRegions.erase(next);
    }
    if (next != freeRegions.begin()) {
        auto previous = std::prev(next);
        if (previous->first + previous->second == offset) {
            previous->second += size;
            return cudaSuccess;
        }
    }
    freeRegions.emplace(offset, size);
    return cudaSuccess;
}

cudaError_t Runtime::upload(uint32_t target, void const* source, size_t size)
{
    init();
    if (size == 0) {
        return cudaSuccess;
    }
    auto& memory = getMemory(target);
    uint64_t offset = target - memory.base;
    if (offset % 4 != 0 || offset + size > memory.size) {
        return cudaErrorIllegalAddress;
    }
    auto const& queue = WebGpuContext::get().getQueue();

    // The size must be a multiple of 4
    auto alignedSize = size / 4 * 4;
    std::array<uint8_t, 4> tail = {};
    std::memcpy(tail.data(), static_cast<uint8_t const*>(source) + alignedSize, size - alignedSize);

    // Writes of the queue overtake recorded commands, therefore small amounts are copied in order
    auto stagingSize = alignUp(size, 4);
    if (_encoder && stagingSize > UploadBufferBytes / 4) {
        flush();
    }
    if (!_encoder) {
        if (alignedSize > 0) {
            queue.WriteBuffer(memory.buffer, offset, source, alignedSize);
        }
        if (alignedSize < size) {
            queue.WriteBuffer(memory.buffer, offset + alignedSize, tail.data(), 4);
        }
        return cudaSuccess;
    }
    if (_uploadPosition + stagingSize > UploadBufferBytes) {
        flush();
        return upload(target, source, size);
    }
    if (alignedSize > 0) {
        queue.WriteBuffer(_upload, _uploadPosition, source, alignedSize);
    }
    if (alignedSize < size) {
        queue.WriteBuffer(_upload, _uploadPosition + alignedSize, tail.data(), 4);
    }
    endComputePass();
    getEncoder().CopyBufferToBuffer(_upload, _uploadPosition, memory.buffer, offset, stagingSize);
    _uploadPosition += stagingSize;
    return cudaSuccess;
}

cudaError_t Runtime::download(void* target, uint32_t source, size_t size)
{
    if (size == 0) {
        return cudaSuccess;
    }
    return finishDownload(*startDownload({MemoryRegion{.target = target, .source = source, .size = size}}));
}

wgpu::Buffer Runtime::getReadbackBuffer(uint64_t size)
{
    auto fits = [&](wgpu::Buffer const& buffer) { return buffer.GetSize() >= size; };
    if (auto findResult = std::ranges::find_if(_unusedReadbackBuffers, fits); findResult != _unusedReadbackBuffers.end()) {
        auto result = *findResult;
        _unusedReadbackBuffers.erase(findResult);
        return result;
    }
    auto bufferSize = size < MaxReserveBytes ? std::bit_ceil(std::max(size, MinReadbackBytes)) : size;
    return WebGpuContext::get().tryToCreateBuffer(bufferSize, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "readback");
}

std::shared_ptr<Download> Runtime::startDownload(std::vector<MemoryRegion> const& regions)
{
    init();
    auto result = std::make_shared<Download>();
    result->regions = regions;

    // The first counter is the trap flag, which is always read back as well. The regions can only be read at multiples of 8 bytes.
    result->size = 8;
    for (auto const& [target, source, size] : regions) {
        auto const& memory = getMemory(source);
        if (source % 4 != 0 || source - memory.base + size > memory.size) {
            result->error = cudaErrorIllegalAddress;
            return result;
        }
        result->size += alignUp(size, 8);
    }
    result->buffer = getReadbackBuffer(result->size);
    if (!result->buffer) {
        result->error = cudaErrorMemoryAllocation;
        return result;
    }
    endComputePass();
    auto& encoder = getEncoder();
    encoder.CopyBufferToBuffer(getMemory(webgpu::MemoryUsage::Counter).buffer, 0, result->buffer, 0, 4);
    auto position = uint64_t{8};
    for (auto const& [target, source, size] : regions) {
        auto const& memory = getMemory(source);
        encoder.CopyBufferToBuffer(memory.buffer, source - memory.base, result->buffer, position, alignUp(size, 4));
        position += alignUp(size, 8);
    }
    flush();
    result->future = WebGpuContext::get().mapForReading(result->buffer, result->size, [result](bool success) {
        result->finished = true;
        result->finishTimepoint = std::chrono::steady_clock::now();
        result->success = success;
    });
    return result;
}

cudaError_t Runtime::finishDownload(Download& download)
{
    if (download.error != cudaSuccess) {
        return download.error;
    }
    if (!download.finished) {
        WebGpuContext::get().wait(*download.future);
    }
    if (!download.success) {
        return _error = download.error = cudaErrorLaunchFailure;
    }
    if (!download.buffer) {
        return cudaSuccess;
    }
    auto trapped = uint32_t{0};
    download.buffer.ReadMappedRange(0, &trapped, sizeof(trapped));
    auto position = uint64_t{8};
    for (auto const& [target, source, size] : download.regions) {
        auto alignedSize = size / 8 * 8;
        if (alignedSize > 0) {
            download.buffer.ReadMappedRange(position, target, alignedSize);
        }
        if (alignedSize < size) {
            auto tail = uint64_t{0};
            download.buffer.ReadMappedRange(position + alignedSize, &tail, alignUp(size - alignedSize, 4));
            std::memcpy(static_cast<uint8_t*>(target) + alignedSize, &tail, size - alignedSize);
        }
        position += alignUp(size, 8);
    }
    download.buffer.Unmap();
    if (download.buffer.GetSize() <= MaxReserveBytes && _unusedReadbackBuffers.size() < MaxUnusedReadbackBuffers) {
        _unusedReadbackBuffers.emplace_back(download.buffer);
    } else {
        download.buffer.Destroy();
    }
    download.buffer = nullptr;
    if (trapped != 0) {
        uint32_t zero = 0;
        WebGpuContext::get().getQueue().WriteBuffer(getMemory(webgpu::MemoryUsage::Counter).buffer, 0, &zero, sizeof(zero));
        return _error = download.error = cudaErrorLaunchFailure;
    }
    return cudaSuccess;
}

cudaError_t Runtime::fill(uint32_t target, size_t pitch, int value, size_t width, size_t height)
{
    init();
    auto numBytes = static_cast<uint64_t>(width) * height;
    if (numBytes == 0) {
        return cudaSuccess;
    }
    markAsModified(target);
    auto& memory = getMemory(target);
    uint64_t offset = target - memory.base;
    if (offset % 4 != 0 || pitch % 4 != 0) {
        return cudaErrorIllegalAddress;
    }
    if (height == 1 && (value & 0xff) == 0) {
        endComputePass();
        getEncoder().ClearBuffer(memory.buffer, offset, alignUp(width, 4));
        return cudaSuccess;
    }
    uint32_t widthInWords = static_cast<uint32_t>(alignUp(width, 4) / 4);
    std::array<uint32_t, 5> parameters = {
        static_cast<uint32_t>(offset / 4), static_cast<uint32_t>(pitch / 4), widthInWords, static_cast<uint32_t>(height), (value & 0xffu) * 0x01010101u};
    auto argumentOffset = writeArguments(parameters.data(), sizeof(parameters));
    auto numWorkgroups = alignUp(static_cast<uint64_t>(widthInWords) * height, 64) / 64;
    auto numRows = (numWorkgroups + MaxWorkgroups - 1) / MaxWorkgroups;
    auto& pass = getComputePass();
    pass.SetPipeline(memory.fillPipeline);
    pass.SetBindGroup(0, _bindGroup, 1, &argumentOffset);
    pass.DispatchWorkgroups(static_cast<uint32_t>((numWorkgroups + numRows - 1) / numRows), static_cast<uint32_t>(numRows));
    return cudaSuccess;
}

cudaError_t Runtime::copyToSymbol(std::string const& symbol, void const* source, size_t size)
{
    init();
    // Commands recorded so far still need the old value
    flush();
    WebGpuContext::get().getQueue().WriteBuffer(_constants, _symbols.at(symbol) - _constBase, source, alignUp(size, 4));
    return cudaSuccess;
}

cudaError_t Runtime::map(void** pointer, wgpu::Buffer const& target, size_t size)
{
    if (auto result = allocate(pointer, size, webgpu::MemoryUsage::Grid); result != cudaSuccess) {
        return result;
    }
    _mappedBuffers.emplace(reinterpret_cast<uintptr_t>(*pointer), MappedBuffer{.target = target, .size = alignUp(size, 4)});
    return cudaSuccess;
}

void Runtime::markAsModified(uint32_t address)
{
    if (auto findResult = _mappedBuffers.find(address); findResult != _mappedBuffers.end()) {
        findResult->second.modified = true;
    }
}

void Runtime::copyMappedBuffers()
{
    for (auto& [address, buffer] : _mappedBuffers) {
        if (buffer.modified) {
            endComputePass();
            auto& memory = getMemory(address);
            getEncoder().CopyBufferToBuffer(memory.buffer, address - memory.base, buffer.target, 0, buffer.size);
            buffer.modified = false;
        }
    }
}

uint32_t Runtime::writeArguments(void const* data, uint32_t size)
{
    // The binding always covers the maximum size
    if (_pendingArguments.size() + webgpu::KernelArguments::MaxBytes + 256 > ArgumentBufferBytes) {
        flush();
    }
    auto result = static_cast<uint32_t>(_pendingArguments.size());
    _pendingArguments.resize(result + alignUp(size, ArgumentAlignment));
    std::memcpy(_pendingArguments.data() + result, data, size);
    return result;
}

void Runtime::dispatch(char const* name, int gridSize, int blockSize, webgpu::KernelArguments const& arguments)
{
    init();
    auto findResult = _kernels.find(name);
    if (findResult == _kernels.end()) {
        throw std::runtime_error(std::string("Unknown GPU kernel: ") + name);
    }

    // Kernels with one block are sequential. The others spread their entities over the invocations, of which more are useful than CUDA threads
    // because the threads of a CUDA block may share the work on one entity.
    auto numInvocations = gridSize == 1
        ? 1u
        : std::min(static_cast<uint32_t>(gridSize) * std::max(static_cast<uint32_t>(blockSize), MinInvocationsPerBlock), MaxWorkgroups * WorkgroupSize);
    auto numWorkgroups = (numInvocations + WorkgroupSize - 1) / WorkgroupSize;
    auto const& pipeline = getPipeline(findResult->second);

    alignas(16) std::array<uint8_t, 128 + webgpu::KernelArguments::MaxBytes> data = {};
    auto words = reinterpret_cast<uint32_t*>(data.data());
    words[0] = numInvocations;
    std::memcpy(words + 1, arguments.getParameters(), sizeof(uint32_t) * arguments.getNumParameters());
    for (int i = 0; i < arguments.getNumParameters(); ++i) {
        if (arguments.isStructure(i)) {
            words[1 + i] += _argsBase + _argsBlobOffset;
        } else {
            markAsModified(words[1 + i]);
        }
    }
    words[LaunchNumberIndex] = _numLaunches++;  // Random numbers depend on it
    words[ArgsBlobWordsIndex] = (arguments.getNumBytes() + 3) / 4;
    std::memcpy(data.data() + _argsBlobOffset, arguments.getBytes(), arguments.getNumBytes());
    auto argumentOffset = writeArguments(data.data(), _argsBlobOffset + arguments.getNumBytes());

    auto& pass = getComputePass();
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, _bindGroup, 1, &argumentOffset);
    pass.DispatchWorkgroups(numWorkgroups);
}

/************************************************************************/
/* CUDA API                                                             */
/************************************************************************/
namespace
{
    uint32_t toAddress(void const* pointer)
    {
        return reinterpret_cast<uintptr_t>(pointer);
    }
}

void webgpu::KernelArguments::addStructure(void const* data, int size)
{
    auto position = static_cast<int>(alignUp(_numBytes, 16));
    if (position + size > MaxBytes || _numParameters >= MaxParameters) {
        throw std::runtime_error("The arguments of a GPU kernel are too large.");
    }
    std::memcpy(_bytes + position, data, size);
    _structureMask |= 1u << _numParameters;
    _parameters[_numParameters++] = position;
    _numBytes = position + size;
}

void webgpu::dispatch(char const* kernelName, int gridSize, int blockSize, KernelArguments const& arguments)
{
    Runtime::get().dispatch(kernelName, gridSize, blockSize, arguments);
}

cudaError_t webgpu::allocate(void** pointer, uint64_t size, MemoryUsage usage)
{
    return Runtime::get().allocate(pointer, size, usage);
}

cudaError_t webgpu::copyToSymbol(char const* symbol, void const* source, size_t size)
{
    return Runtime::get().copyToSymbol(symbol, source, size);
}

void webgpu::startKernelCompilation()
{
    Runtime::get().startCompilation();
}

void webgpu::stopKernelCompilation()
{
    Runtime::get().stopCompilation();
}

float webgpu::getKernelCompilationProgress()
{
    return Runtime::get().getCompilationProgress();
}

bool webgpu::isKernelGroupReady(KernelGroup group)
{
    return Runtime::get().isReady(group);
}

void webgpu::flush()
{
    Runtime::get().flush();
}

char const* cudaGetErrorString(cudaError_t error)
{
    switch (error) {
    case cudaSuccess:
        return "no error";
    case cudaErrorMemoryAllocation:
        return "out of memory";
    case cudaErrorIllegalAddress:
        return "illegal address";
    case cudaErrorLaunchFailure:
        return "kernel aborted";
    default:
        return "unknown error";
    }
}

cudaError_t cudaGetLastError()
{
    if (WebGpuContext::get().isDeviceLost()) {
        return cudaErrorLaunchFailure;
    }
    if (!WebGpuContext::get().takeError().empty()) {
        return cudaErrorLaunchFailure;
    }
    return Runtime::get().takeError();
}

cudaError_t cudaGetDeviceCount(int* count)
{
    WebGpuContext::get().init();
    *count = 1;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int)
{
    *properties = {};
    auto& context = WebGpuContext::get();
    std::snprintf(properties->name, sizeof(properties->name), "%s", context.getDeviceName().c_str());
    properties->major = 7;  // WebGPU does not have a compute capability, the lowest supported one is given instead
    properties->minor = 5;
    properties->multiProcessorCount = 32;  // Not available in WebGPU
    properties->totalGlobalMem = static_cast<size_t>(std::min<uint64_t>(context.getLimits().maxStorageBufferBindingSize, SIZE_MAX));
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int)
{
    Runtime::get().init();
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize()
{
    Runtime::get().copyMappedBuffers();
    Runtime::get().flush();
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t)
{
    auto& context = WebGpuContext::get();
    cudaDeviceSynchronize();
    context.wait(context.getQueue().OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}));
    return cudaGetLastError();
}

cudaError_t cudaMemcpyAsync(void* target, void const* source, size_t size, cudaMemcpyKind kind, cudaStream_t)
{
    if (kind != cudaMemcpyDeviceToHost) {
        return cudaErrorInitializationError;
    }
    Runtime::get().requestRegion(MemoryRegion{.target = target, .source = toAddress(source), .size = size});
    return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t* event)
{
    *event = new WebGpuEvent();
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event)
{
    delete event;
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t)
{
    Runtime::get().copyMappedBuffers();
    event->download = Runtime::get().startDownloadOfRequestedRegions();
    return event->download->error;
}

cudaError_t cudaEventQuery(cudaEvent_t event)
{
    auto isReady = !event->download || event->download->finished || event->download->error != cudaSuccess;
    return isReady ? cudaEventSynchronize(event) : cudaErrorNotReady;
}

cudaError_t cudaEventSynchronize(cudaEvent_t event)
{
    return event->download ? Runtime::get().finishDownload(*event->download) : cudaSuccess;
}

cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end)
{
    if (!start->download || !start->download->finished || !end->download || !end->download->finished) {
        return cudaErrorNotReady;
    }
    *milliseconds = std::chrono::duration<float, std::milli>(end->download->finishTimepoint - start->download->finishTimepoint).count();
    return cudaSuccess;
}

cudaError_t cudaDeviceReset()
{
    return Runtime::get().reset();
}

cudaError_t cudaMemGetInfo(size_t* free, size_t* total)
{
    *total = static_cast<size_t>(std::min<uint64_t>(WebGpuContext::get().getLimits().maxStorageBufferBindingSize, SIZE_MAX));
    *free = *total;
    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer)
{
    return Runtime::get().free(pointer);
}

cudaError_t cudaMemcpy(void* target, void const* source, size_t size, cudaMemcpyKind kind)
{
    switch (kind) {
    case cudaMemcpyHostToDevice:
        return Runtime::get().upload(toAddress(target), source, size);
    case cudaMemcpyDeviceToHost:
        return Runtime::get().download(target, toAddress(source), size);
    }
    return cudaErrorIllegalAddress;
}

cudaError_t cudaMemset(void* target, int value, size_t size)
{
    return Runtime::get().fill(toAddress(target), alignUp(size, 4), value, size, 1);
}

cudaError_t cudaMemset2D(void* target, size_t pitch, int value, size_t width, size_t height)
{
    return Runtime::get().fill(toAddress(target), pitch, value, width, height);
}

cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* memory, cudaExternalMemoryHandleDesc const* description)
{
    *memory = reinterpret_cast<void*>(description->handle.fd);
    return cudaSuccess;
}

cudaError_t cudaExternalMemoryGetMappedBuffer(void** pointer, cudaExternalMemory_t memory, cudaExternalMemoryBufferDesc const* description)
{
    return Runtime::get().map(pointer, wgpu::Buffer(static_cast<WGPUBuffer>(memory)), description->size);
}

cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t)
{
    return cudaSuccess;
}
