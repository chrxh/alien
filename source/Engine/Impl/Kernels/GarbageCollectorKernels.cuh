#pragma once

#include "cuda_runtime_api.h"
#include "sm_60_atomic_functions.h"

#include "SimulationData.cuh"

__global__ void cudaPreparePointerArraysForCleanup(SimulationData data);
__global__ void cudaCleanupGrids(SimulationData data);
__global__ void cudaCleanupPointerArrays(SimulationData data);
__global__ void cudaCleanupGridsAndPointerArrays(SimulationData data);
__global__ void cudaAdoptRemainingObjectsAndEnergies(SimulationData data);
__global__ void cudaAdoptNumRemainingObjectsAndEnergies(SimulationData data);
__global__ void cudaCleanupSpawningPointArray(SimulationData data);
__global__ void cudaRemapSpawningPointIndices(SimulationData data);
__global__ void cudaAdoptRemainingSpawningPoints(SimulationData data);

__global__ void cudaCheckIfCleanupIsNecessary(SimulationData data, bool* result);
__global__ void cudaClearHeapGranules(SimulationData data);
__global__ void cudaMarkHeapGranulesOfObjects(SimulationData data);
__global__ void cudaGroupObjects(SimulationData data);
__global__ void cudaAdoptGroupedObjects(SimulationData data);
__global__ void cudaMarkLiveHeapGranules(SimulationData data);
__global__ void cudaCountLiveHeapGranules(SimulationData data);
__global__ void cudaCalcHeapSectionOffsets(SimulationData data, int* numWindows);
__global__ void cudaCalcHeapWordOffsets(SimulationData data);
__global__ void cudaUpdateHeapPointers(SimulationData data);
__global__ void cudaCopyLiveHeapGranulesToWindow(SimulationData data, int windowIndex);
__global__ void cudaCopyWindowToHeap(SimulationData data, int windowIndex);
__global__ void cudaAdoptNumLiveHeapBytes(SimulationData data);

__global__ void cudaRelocateHeapPointers(SimulationData data, uint8_t* origHeap);
__global__ void cudaCopyMemory(uint64_t* target, uint64_t const* source, uint64_t numWords);
