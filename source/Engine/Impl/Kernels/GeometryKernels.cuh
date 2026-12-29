#pragma once

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include "CudaGeometryBuffers.cuh"
#include "SimulationData.cuh"
#include "TOs.cuh"

struct GeometryExtractionContext
{
    float2 visibleTopLeft;
    float2 visibleBottomRight;
    float cullingMargin;
};

struct ShadowGridContext
{
    float2 origin;
    float nodeDistance;
    int2 size;
};

__global__ void cudaCorrectPositionsForRendering(SimulationData data, float2 renderedWorldTopLeft);
__global__ void
cudaExtractObjectData(SimulationData data, ObjectVertexData* objectData, uint64_t maxObjects, uint64_t* numObjects, GeometryExtractionContext context);
__global__ void cudaSmoothSolidOutlines(SimulationData data, ObjectVertexData* objectData, GeometryExtractionContext context, bool fromTemporaryPositions);
__global__ void cudaExtractFluidParticleData(
    SimulationData data,
    FluidParticleVertexData* fluidParticleData,
    uint64_t maxFluidParticles,
    uint64_t* numFluidParticles,
    GeometryExtractionContext context);
__global__ void
cudaExtractLocationData(SimulationData data, LocationVertexData* locationData, uint64_t maxLocations, uint64_t* numLocations, float2 renderedWorldTopLeft);
__global__ void cudaExtractSpawningPointLocationData(SimulationData data, LocationVertexData* locationData, uint64_t maxLocations, uint64_t* numLocations);
__global__ void cudaExtractSelectedObjectData(
    SimulationData data,
    SelectedObjectVertexData* selectedObjectData,
    uint64_t maxSelectedObjects,
    uint64_t* numSelectedObjects,
    GeometryExtractionContext context);
__global__ void cudaExtractSelectedConnectionData(
    SimulationData data,
    ConnectionArrowVertexData* connectionArrowData,
    uint64_t maxConnectionArrowVertices,
    uint64_t* numConnectionArrowVertices,
    GeometryExtractionContext context);
__global__ void
cudaExtractLineIndices(SimulationData data, unsigned int* lineIndices, uint64_t maxLineIndices, uint64_t* numLineIndices, GeometryExtractionContext context);
__global__ void cudaExtractTriangleIndices(
    SimulationData data,
    unsigned int* triangleIndices,
    uint64_t maxTriangleIndices,
    uint64_t* numTriangleIndices,
    GeometryExtractionContext context);
__global__ void cudaExtractAttackEventData(
    SimulationData data,
    AttackEventVertexData* attackEventData,
    uint64_t maxAttackEventVertices,
    uint64_t* numAttackEventVertices,
    GeometryExtractionContext context);
__global__ void cudaExtractDetonationEventData(
    SimulationData data,
    DetonationEventVertexData* detonationEventData,
    uint64_t maxDetonationEventVertices,
    uint64_t* numDetonationEventVertices,
    GeometryExtractionContext context);
__global__ void
cudaExtractShadowGrid(SimulationData data, ShadowGridNodeData* shadowGrid, GeometryExtractionContext context, ShadowGridContext shadowGridContext);
