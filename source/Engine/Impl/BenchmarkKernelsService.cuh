#pragma once

#include <Base/Singleton.h>

class BenchmarkKernelsService
{
    MAKE_SINGLETON(BenchmarkKernelsService);

public:
    // Large simulations run slowly or do not fit into the memory
    bool isGpuSlow();
};
