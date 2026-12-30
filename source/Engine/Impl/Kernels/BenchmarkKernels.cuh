#pragma once

#include "Base.cuh"

// Jumps randomly through the memory, whose speed limits the simulations as well
__global__ void cudaBenchmarkMemory(uint32_t* memory, int numWords, uint32_t* results, int numResults);
