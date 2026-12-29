#pragma once

// CUDA-to-WebGPU compatibility shim for the browser build (USE_WEBGPU).
//
// The kernels are compiled twice from the same sources:
//  1. For the GPU (ALIEN_WEBGPU_KERNELS): clang compiles them to a WebAssembly module, which wasm_to_wgsl.py translates
//     to WGSL compute shaders. Everything WebAssembly cannot express is an import of the module "gpu" that the
//     translator maps to WGSL.
//  2. For the host: the kernels only serve as typed handles for WebGpuRuntime, their bodies are discarded by the linker.
//
// Both sides are wasm32, hence pointers and structures have the same layout on the host and on the GPU.
//
// Every invocation of a compute shader is a block with a single thread. __shared__ variables therefore are private and
// barriers vanish, which avoids the uniformity restrictions of WGSL.

#ifdef USE_WEBGPU

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>
#include <cstdio>

// The declarations are kept compact
// clang-format off

// --- qualifiers ---
#define __device__
#define __host__
#ifdef ALIEN_WEBGPU_KERNELS
#define __global__ __attribute__((used, visibility("default")))
#else
#define __global__
#endif
#define __constant__
#define __shared__
#define __forceinline__ inline __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))

// --- vector types ---
struct int2 { int x, y; };
struct int3 { int x, y, z; };
struct int4 { int x, y, z, w; };
struct uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct dim3 { unsigned int x, y, z; };

// --- imports of the kernel module ---
#ifdef ALIEN_WEBGPU_KERNELS
#define GPU_IMPORT(name) extern "C" __attribute__((import_module("gpu"), import_name(#name)))
#define GPU_PURE __attribute__((const))
GPU_IMPORT(blockIndex) unsigned int gpu_blockIndex() GPU_PURE;
GPU_IMPORT(gridSize) unsigned int gpu_gridSize() GPU_PURE;
GPU_IMPORT(trap) void gpu_trap();
GPU_IMPORT(fence) void gpu_fence();
GPU_IMPORT(opaque) int gpu_opaque(int value);
GPU_IMPORT(randomNumber) int gpu_randomNumber();
GPU_IMPORT(listPointer) void* gpu_listPointer(void* pointer) GPU_PURE;
GPU_IMPORT(forcePointer) void* gpu_forcePointer(void* pointer) GPU_PURE;
GPU_IMPORT(waitForLock) void gpu_waitForLock(int attempt);
GPU_IMPORT(atomicAdd) unsigned int gpu_atomicAdd(void* address, unsigned int value);
GPU_IMPORT(loadCounter) unsigned int gpu_loadCounter(void const* address);
GPU_IMPORT(atomicOr) unsigned int gpu_atomicOr(void* address, unsigned int value);
GPU_IMPORT(atomicAnd) unsigned int gpu_atomicAnd(void* address, unsigned int value);
GPU_IMPORT(atomicExchange) unsigned int gpu_atomicExchange(void* address, unsigned int value);
GPU_IMPORT(atomicCompareExchange) unsigned int gpu_atomicCompareExchange(void* address, unsigned int compare, unsigned int value);
GPU_IMPORT(atomicMinU) unsigned int gpu_atomicMinU(void* address, unsigned int value);
GPU_IMPORT(atomicMaxU) unsigned int gpu_atomicMaxU(void* address, unsigned int value);
GPU_IMPORT(atomicMinS) int gpu_atomicMinS(void* address, int value);
GPU_IMPORT(atomicMaxS) int gpu_atomicMaxS(void* address, int value);
GPU_IMPORT(atomicAddF) float gpu_atomicAddF(void* address, float value);
GPU_IMPORT(atomicAddD) double gpu_atomicAddD(void* address, double value);
GPU_IMPORT(atomicAdd64) uint64_t gpu_atomicAdd64(void* address, uint64_t value);
GPU_IMPORT(atomicOr64) uint64_t gpu_atomicOr64(void* address, uint64_t value);
GPU_IMPORT(atomicLoad64) uint64_t gpu_atomicLoad64(void* address);
GPU_IMPORT(atomicMin64) uint64_t gpu_atomicMin64(void* address, uint64_t value);
GPU_IMPORT(atomicMax64) uint64_t gpu_atomicMax64(void* address, uint64_t value);
GPU_IMPORT(atomicExchange64) uint64_t gpu_atomicExchange64(void* address, uint64_t value);
GPU_IMPORT(atomicCompareExchange64) uint64_t gpu_atomicCompareExchange64(void* address, uint64_t compare, uint64_t value);
GPU_IMPORT(unpackHalf) float gpu_unpackHalf(unsigned int value) GPU_PURE;
GPU_IMPORT(packHalf) unsigned int gpu_packHalf(float value) GPU_PURE;
#else
// The host never executes kernels, these definitions only satisfy the compiler
#define GPU_HOST_STUB(type, name, ...) inline type name(__VA_ARGS__) { __builtin_trap(); }
GPU_HOST_STUB(unsigned int, gpu_blockIndex)
GPU_HOST_STUB(unsigned int, gpu_gridSize)
GPU_HOST_STUB(void, gpu_trap)
GPU_HOST_STUB(void, gpu_fence)
GPU_HOST_STUB(int, gpu_opaque, int)
GPU_HOST_STUB(int, gpu_randomNumber)
GPU_HOST_STUB(void*, gpu_listPointer, void*)
GPU_HOST_STUB(void*, gpu_forcePointer, void*)
GPU_HOST_STUB(void, gpu_waitForLock, int)
GPU_HOST_STUB(unsigned int, gpu_atomicAdd, void*, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_loadCounter, void const*)
GPU_HOST_STUB(unsigned int, gpu_atomicOr, void*, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_atomicAnd, void*, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_atomicExchange, void*, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_atomicCompareExchange, void*, unsigned int, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_atomicMinU, void*, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_atomicMaxU, void*, unsigned int)
GPU_HOST_STUB(int, gpu_atomicMinS, void*, int)
GPU_HOST_STUB(int, gpu_atomicMaxS, void*, int)
GPU_HOST_STUB(float, gpu_atomicAddF, void*, float)
GPU_HOST_STUB(double, gpu_atomicAddD, void*, double)
GPU_HOST_STUB(uint64_t, gpu_atomicAdd64, void*, uint64_t)
GPU_HOST_STUB(uint64_t, gpu_atomicOr64, void*, uint64_t)
GPU_HOST_STUB(uint64_t, gpu_atomicLoad64, void*)
GPU_HOST_STUB(uint64_t, gpu_atomicMin64, void*, uint64_t)
GPU_HOST_STUB(uint64_t, gpu_atomicMax64, void*, uint64_t)
GPU_HOST_STUB(uint64_t, gpu_atomicExchange64, void*, uint64_t)
GPU_HOST_STUB(uint64_t, gpu_atomicCompareExchange64, void*, uint64_t, uint64_t)
GPU_HOST_STUB(float, gpu_unpackHalf, unsigned int)
GPU_HOST_STUB(unsigned int, gpu_packHalf, float)
#endif

// --- launch parameters ---
#define threadIdx (dim3{0, 0, 0})
#define blockDim (dim3{1, 1, 1})
#define blockIdx (dim3{gpu_blockIndex(), 0, 0})
#define gridDim (dim3{gpu_gridSize(), 1, 1})
#define __syncthreads() ((void)0)
#define __threadfence() gpu_fence()
#define __threadfence_block() ((void)0)
#define __trap() gpu_trap()

// --- atomics ---
inline int atomicAdd(int* address, int value) { return static_cast<int>(gpu_atomicAdd(address, static_cast<unsigned int>(value))); }
inline unsigned int atomicAdd(unsigned int* address, unsigned int value) { return gpu_atomicAdd(address, value); }
inline float atomicAdd(float* address, float value) { return gpu_atomicAddF(address, value); }
inline double atomicAdd(double* address, double value) { return gpu_atomicAddD(address, value); }
inline unsigned long atomicAdd(unsigned long* address, unsigned long value) { return gpu_atomicAdd(address, value); }
inline unsigned long long atomicAdd(unsigned long long* address, unsigned long long value) { return gpu_atomicAdd64(address, value); }
inline int atomicSub(int* address, int value) { return atomicAdd(address, -value); }
inline unsigned int atomicSub(unsigned int* address, unsigned int value) { return atomicAdd(address, 0u - value); }
inline int atomicOr(int* address, int value) { return static_cast<int>(gpu_atomicOr(address, static_cast<unsigned int>(value))); }
inline unsigned int atomicOr(unsigned int* address, unsigned int value) { return gpu_atomicOr(address, value); }
inline unsigned long long atomicOr(unsigned long long* address, unsigned long long value) { return gpu_atomicOr64(address, value); }
inline int atomicAnd(int* address, int value) { return static_cast<int>(gpu_atomicAnd(address, static_cast<unsigned int>(value))); }
inline unsigned int atomicAnd(unsigned int* address, unsigned int value) { return gpu_atomicAnd(address, value); }
inline int atomicExch(int* address, int value) { return static_cast<int>(gpu_atomicExchange(address, static_cast<unsigned int>(value))); }
inline unsigned int atomicExch(unsigned int* address, unsigned int value) { return gpu_atomicExchange(address, value); }
inline float atomicExch(float* address, float value)
{
    return std::bit_cast<float>(gpu_atomicExchange(address, std::bit_cast<unsigned int>(value)));
}
inline unsigned long long atomicExch(unsigned long long* address, unsigned long long value) { return gpu_atomicExchange64(address, value); }
inline int atomicCAS(int* address, int compare, int value)
{
    return static_cast<int>(gpu_atomicCompareExchange(address, static_cast<unsigned int>(compare), static_cast<unsigned int>(value)));
}
inline unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int value) { return gpu_atomicCompareExchange(address, compare, value); }
inline unsigned long long atomicCAS(unsigned long long* address, unsigned long long compare, unsigned long long value)
{
    return gpu_atomicCompareExchange64(address, compare, value);
}
inline int atomicMin(int* address, int value) { return gpu_atomicMinS(address, value); }
inline unsigned int atomicMin(unsigned int* address, unsigned int value) { return gpu_atomicMinU(address, value); }
inline unsigned long long atomicMin(unsigned long long* address, unsigned long long value) { return gpu_atomicMin64(address, value); }
inline int atomicMax(int* address, int value) { return gpu_atomicMaxS(address, value); }
inline unsigned int atomicMax(unsigned int* address, unsigned int value) { return gpu_atomicMaxU(address, value); }
inline unsigned long long atomicMax(unsigned long long* address, unsigned long long value) { return gpu_atomicMax64(address, value); }
#define atomicAdd_block atomicAdd
#define atomicExch_block atomicExch

// --- math ---
using std::abs;
using std::log;
using std::log2;
using std::max;
using std::min;
using std::round;
using std::sqrt;
using std::signbit;
#ifdef ALIEN_WEBGPU_KERNELS
// The shader compilers assume finite values, therefore the bits are tested. So does clang because of -ffast-math, the empty
// assembler statement hides from it that the bits belong to a float.
inline uint32_t gpu_getBits(float value)
{
    auto result = std::bit_cast<uint32_t>(value);
    __asm__("" : "=r"(result) : "0"(result));
    return result;
}
inline bool gpu_isfinite(float value) { return (gpu_getBits(value) & 0x7f800000u) != 0x7f800000u; }
inline bool gpu_isnan(float value) { return (gpu_getBits(value) & 0x7fffffffu) > 0x7f800000u; }
#define isfinite gpu_isfinite
#define isnan gpu_isnan
#else
using std::isfinite;
using std::isnan;
#endif

inline int max(int a, unsigned int b) { return static_cast<int>(max(static_cast<unsigned int>(a), b)); }
inline float max(float a, int b) { return max(a, static_cast<float>(b)); }
inline float max(int a, float b) { return max(static_cast<float>(a), b); }
inline float min(float a, int b) { return min(a, static_cast<float>(b)); }
inline float min(int a, float b) { return min(static_cast<float>(a), b); }

#define __sinf sinf
#define __cosf cosf
#define __expf expf
inline int __float_as_int(float value) { return std::bit_cast<int>(value); }
inline unsigned int __float_as_uint(float value) { return std::bit_cast<unsigned int>(value); }
inline float __int_as_float(int value) { return std::bit_cast<float>(value); }
inline float __uint_as_float(unsigned int value) { return std::bit_cast<float>(value); }
inline int __float2int_rd(float value) { return static_cast<int>(floorf(value)); }
inline int __popc(unsigned int value) { return __builtin_popcount(value); }
inline int __ffsll(unsigned long long value) { return __builtin_ffsll(value); }

struct __half
{
    uint16_t bits;
};
#ifdef ALIEN_WEBGPU_KERNELS
inline __half __float2half(float value) { return {static_cast<uint16_t>(gpu_packHalf(value))}; }
inline float __half2float(__half value) { return gpu_unpackHalf(value.bits); }
#else
// WebAssembly has no type for half precision
inline __half __float2half(float value)
{
    auto bits = std::bit_cast<uint32_t>(value);
    auto sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
    auto magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) {
        return {static_cast<uint16_t>(sign | 0x7e00)};
    }
    if (magnitude >= 0x477ff000) {
        return {static_cast<uint16_t>(sign | 0x7c00)};
    }
    if (magnitude < 0x38800000) {
        // Subnormal: the addition rounds the value to a multiple of 2^-24
        return {static_cast<uint16_t>(sign | (std::bit_cast<uint32_t>(std::bit_cast<float>(magnitude) + 0.5f) - 0x3f000000))};
    }
    auto rounded = magnitude - 0x38000000 + 0xfff + ((magnitude >> 13) & 1);
    return {static_cast<uint16_t>(sign | (rounded >> 13))};
}
inline float __half2float(__half value)
{
    auto sign = static_cast<uint32_t>(value.bits & 0x8000) << 16;
    auto magnitude = static_cast<uint32_t>(value.bits & 0x7fff);
    if (magnitude >= 0x7c00) {
        return std::bit_cast<float>(sign | 0x7f800000 | ((magnitude & 0x3ff) << 13));
    }
    if (magnitude < 0x400) {
        auto result = static_cast<float>(magnitude) * 0x1p-24f;
        return sign != 0 ? -result : result;
    }
    return std::bit_cast<float>(sign | ((magnitude << 13) + 0x38000000));
}
#endif

// --- cooperative groups with a single thread ---
namespace cooperative_groups
{
    struct SingleThreadGroup
    {
        int size() const { return 1; }
        int thread_rank() const { return 0; }
        void sync() const {}
        template <typename T>
        T shfl(T value, int) const { return value; }
        unsigned int ballot(bool value) const { return value ? 1u : 0u; }
    };
    using thread_block = SingleThreadGroup;
    using coalesced_group = SingleThreadGroup;
    template <unsigned int Size>
    using thread_block_tile = SingleThreadGroup;

    inline thread_block this_thread_block() { return {}; }
    inline coalesced_group coalesced_threads() { return {}; }
    template <unsigned int Size>
    inline SingleThreadGroup tiled_partition(thread_block const&) { return {}; }

    template <typename T> struct plus {};
    template <typename T> struct less {};
    template <typename T> struct greater {};
    template <typename Group, typename T, typename Op>
    inline T reduce(Group const&, T value, Op) { return value; }
}

// --- error handling ---
enum cudaError
{
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorInsufficientDriver = 35,
    cudaErrorUnsupportedPtxVersion = 222,
    cudaErrorOperatingSystem = 304,
    cudaErrorNotReady = 600,
    cudaErrorIllegalAddress = 700,
    cudaErrorLaunchFailure = 719,
};
using cudaError_t = cudaError;
char const* cudaGetErrorString(cudaError_t error);
cudaError_t cudaGetLastError();

// --- device management ---
struct cudaUUID_t { char bytes[16]; };
struct cudaDeviceProp
{
    char name[256];
    cudaUUID_t uuid;
    int major;
    int minor;
    int multiProcessorCount;
    size_t totalGlobalMem;
    int integrated;

    // Not available in WebGPU
    int maxThreadsPerMultiProcessor;
    int maxBlocksPerMultiProcessor;
    int regsPerMultiprocessor;
    size_t sharedMemPerMultiprocessor;
    size_t reservedSharedMemPerBlock;
};
struct cudaFuncAttributes
{
    size_t sharedSizeBytes;
    size_t localSizeBytes;
    int numRegs;
    int ptxVersion;
    int binaryVersion;
};
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device);
template <typename Kernel>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, Kernel, int threadsPerBlock, size_t)
{
    *numBlocks = 64 / threadsPerBlock;
    return cudaSuccess;
}
template <typename Kernel>
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes*, Kernel) { return cudaErrorInitializationError; }
cudaError_t cudaSetDevice(int device);
cudaError_t cudaDeviceSynchronize();  // Only submits the launched kernels, use cudaStreamSynchronize to wait for them
cudaError_t cudaDeviceReset();
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);

// --- memory ---
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
namespace webgpu
{
    // The GPU heap consists of several buffers, see MEMORIES in wasm_to_wgsl.py
    enum class MemoryUsage
    {
        Counter,
        Pointer,
        Grid,
        List,
        Force,
        Entity
    };
    template <typename T>
    constexpr MemoryUsage getArrayUsage()
    {
        return std::is_same_v<T, uint8_t> ? MemoryUsage::Entity : std::is_same_v<T, float2> ? MemoryUsage::Force : MemoryUsage::List;
    }
    // Tells the translator in which memory the content of an array is
    template <typename T>
    T* toArrayPointer(T* pointer)
    {
        if constexpr (getArrayUsage<T>() == MemoryUsage::Force) {
            return static_cast<T*>(gpu_forcePointer(pointer));
        } else if constexpr (getArrayUsage<T>() == MemoryUsage::List) {
            return static_cast<T*>(gpu_listPointer(pointer));
        } else {
            return pointer;
        }
    }
    cudaError_t allocate(void** pointer, uint64_t size, MemoryUsage usage);
    cudaError_t copyToSymbol(char const* symbol, void const* source, size_t size);
}
template <typename T>
cudaError_t cudaMalloc(T** pointer, uint64_t size)
{
    auto usage = std::is_pointer_v<T> && size == sizeof(T) ? webgpu::MemoryUsage::Pointer : webgpu::MemoryUsage::Counter;
    return webgpu::allocate(reinterpret_cast<void**>(pointer), size, usage);
}
template <typename T>
cudaError_t cudaMallocForArray(T** pointer, uint64_t size)
{
    return webgpu::allocate(reinterpret_cast<void**>(pointer), size, webgpu::getArrayUsage<T>());
}
template <typename T>
cudaError_t cudaMallocNonAtomic(T** pointer, uint64_t size)
{
    return webgpu::allocate(reinterpret_cast<void**>(pointer), size, webgpu::MemoryUsage::Pointer);
}
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* target, void const* source, size_t size, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* target, int value, size_t size);
cudaError_t cudaMemset2D(void* target, size_t pitch, int value, size_t width, size_t height);
#define cudaMemcpyToSymbol(symbol, source, size, ...) webgpu::copyToSymbol(#symbol, source, size)

// --- external memory ---
// Kernels can only write into the GPU heap. A mapped buffer is a part of the heap that is copied into the buffer of the renderer on the
// next synchronization after a kernel has used it. The handle is the WGPUBuffer.
using cudaExternalMemory_t = void*;
enum cudaExternalMemoryHandleType { cudaExternalMemoryHandleTypeOpaqueFd, cudaExternalMemoryHandleTypeOpaqueWin32 };
struct cudaExternalMemoryHandleDesc
{
    cudaExternalMemoryHandleType type;
    union
    {
        int fd;
        struct { void* handle; } win32;
    } handle;
    unsigned long long size;
    unsigned int flags;
};
struct cudaExternalMemoryBufferDesc
{
    unsigned long long offset;
    unsigned long long size;
};
auto constexpr cudaExternalMemoryDedicated = 1u;
cudaError_t cudaImportExternalMemory(cudaExternalMemory_t* memory, cudaExternalMemoryHandleDesc const* description);
cudaError_t cudaExternalMemoryGetMappedBuffer(void** pointer, cudaExternalMemory_t memory, cudaExternalMemoryBufferDesc const* description);
cudaError_t cudaDestroyExternalMemory(cudaExternalMemory_t memory);

// --- streams ---
struct WebGpuStream;
using cudaStream_t = WebGpuStream*;
inline cudaError_t cudaStreamCreate(cudaStream_t* stream) { *stream = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t stream);

// Only from the device to the host. The content is written by the first successful query or synchronization of the event that is recorded next.
cudaError_t cudaMemcpyAsync(void* target, void const* source, size_t size, cudaMemcpyKind kind, cudaStream_t stream);

// --- events ---
struct WebGpuEvent;
using cudaEvent_t = WebGpuEvent*;
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end);

// --- graphs ---
// Not offered by WebGPU, the kernels are always launched one by one
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal };
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) { return cudaErrorInitializationError; }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return cudaErrorInitializationError; }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, void*, void*, unsigned long long) { return cudaErrorInitializationError; }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return cudaErrorInitializationError; }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }

// --- kernel launch ---
namespace webgpu
{
    // Collects the arguments the way the WebAssembly calling convention passes them: scalars and structures with a
    // single scalar by value, all other structures by address
    class KernelArguments
    {
    public:
        static constexpr int MaxParameters = 24;
        static constexpr int MaxBytes = 4096;

        template <typename T>
        void add(T const& value)
        {
            static_assert(std::is_trivially_copyable_v<T> || std::is_class_v<T>);
            if constexpr (std::is_same_v<T, float>) {
                _parameters[_numParameters++] = std::bit_cast<uint32_t>(value);
            } else if constexpr (std::is_pointer_v<T>) {
                _parameters[_numParameters++] = reinterpret_cast<uintptr_t>(value);
            } else if constexpr ((std::is_integral_v<T> || std::is_enum_v<T>) && sizeof(T) <= 4) {
                _parameters[_numParameters++] = static_cast<uint32_t>(value);
            } else if constexpr (std::is_integral_v<T>) {
                _parameters[_numParameters++] = static_cast<uint32_t>(value);
                _parameters[_numParameters++] = static_cast<uint32_t>(static_cast<uint64_t>(value) >> 32);
            } else if constexpr (sizeof(T) == 4) {
                _parameters[_numParameters++] = std::bit_cast<uint32_t>(value);
            } else {
                addStructure(&value, sizeof(T));
            }
        }

        uint32_t const* getParameters() const { return _parameters; }
        int getNumParameters() const { return _numParameters; }
        uint8_t const* getBytes() const { return _bytes; }
        int getNumBytes() const { return _numBytes; }
        bool isStructure(int parameterIndex) const { return (_structureMask >> parameterIndex) & 1; }

    private:
        void addStructure(void const* data, int size);

        uint32_t _parameters[MaxParameters] = {};
        int _numParameters = 0;
        uint32_t _structureMask = 0;  // Parameters that are offsets of structures in _bytes
        alignas(16) uint8_t _bytes[MaxBytes] = {};
        int _numBytes = 0;
    };

    void dispatch(char const* kernelName, int gridSize, int blockSize, KernelArguments const& arguments);

    template <typename... Params, typename... Args>
    void launch(char const* kernelName, void (*)(Params...), int gridSize, int blockSize, Args const&... args)
    {
        KernelArguments arguments;
        (arguments.add<std::remove_cvref_t<Params>>(static_cast<std::remove_cvref_t<Params> const&>(args)), ...);
        dispatch(kernelName, gridSize, blockSize, arguments);
    }
}

#endif
