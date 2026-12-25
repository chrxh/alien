#pragma once

#include "cuda_runtime_api.h"
#include "sm_60_atomic_functions.h"

#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

#ifdef USE_WEBGPU
__global__ void cudaTestPrepareMutation(SimulationData data, uint64_t objectId);
#else
__global__ void cudaTestMutate(SimulationData data, SimulationStatistics statistics, uint64_t objectId);
#endif
__global__ void cudaTestVoidUnreachableNodes(SimulationData data, uint64_t objectId);
__global__ void cudaTestRemoveUnreachableGenesFromRoot(SimulationData data, uint64_t objectId);
__global__ void cudaTestRemoveGeneCycles(SimulationData data, uint64_t objectId);
__global__ void cudaTestLimitGenesWithSeparation(SimulationData data, uint64_t objectId);
__global__ void cudaTestCreateConnection(SimulationData data, uint64_t objectId1, uint64_t objectId2);
__global__ void cudaTestCreateConnectionWithAbsAngle(
    SimulationData data,
    uint64_t objectId1,
    uint64_t objectId2,
    float desiredDistance,
    float desiredAbsAngle1,
    float desiredAbsAngle2);
__global__ void cudaTestIsDataValid(SimulationData data, bool* result);
