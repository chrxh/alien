#include "BenchmarkKernels.cuh"

__global__ void cudaBenchmarkMemory(uint32_t* memory, int numWords, uint32_t* results, int numResults)
{
    auto constexpr NumJumps = 16;

    auto partition = calcSystemThreadPartition(numResults);
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto position = static_cast<uint32_t>(index);
        for (int i = 0; i < NumJumps; ++i) {
            position = position * 1664525u + 1013904223u;
            position += memory[(position >> 4) % static_cast<uint32_t>(numWords)];
        }
        results[index] = position;
    }
}
