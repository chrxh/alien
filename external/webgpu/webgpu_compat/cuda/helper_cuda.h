#pragma once

#include <cstdlib>
#include <cstdio>

#include <cuda_to_webgpu.h>

template <typename T>
inline void check(T result, char const* func, char const* file, int line)
{
    if (result) {
        fprintf(stderr, "WebGPU error at %s:%d code=%d \"%s\" \"%s\"\n", file, line, static_cast<int>(result), cudaGetErrorString(result), func);
        exit(EXIT_FAILURE);
    }
}

#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)

#ifndef DEVICE_RESET
#define DEVICE_RESET cudaDeviceReset();
#endif
