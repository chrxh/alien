#include "GeometryKernelsService.cuh"

#include <ranges>
#include <vector>

#include <Data/EngineConstants.h>

#include <Engine/Interface/SettingsForSimulation.h>

#include <Engine/Impl/Kernels/CudaGeometryBuffers.cuh>
#include <Engine/Impl/Kernels/GeometryKernels.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>

namespace
{
    // Each pass smooths the steps in the outlines of the solids a little further, see cudaSmoothSolidOutlines. The passes alternate between the
    // vertex data and temporary positions, the last one writes the vertex data.
    auto constexpr SolidOutlineSmoothingPasses = 4;
    static_assert(SolidOutlineSmoothingPasses % 2 == 0);

    float computeCullingMargin(SettingsForSimulation const& settings)
    {
        float result = 10.0f;
        for (int i = 0; i < MAX_COLORS; ++i) {
            result = std::max(result, settings.simulationParameters.maxBindingDistance.value[i]);
        }
        return result;
    }

    // Borderless rendering places the objects of the periodic world in a part of the size of the world that is centered on the view, so that
    // they leave the view on all sides alike. A view larger than the world repeats the part that starts at its top left, see
    // Rendering/Impl/Shaders/ModuloCopyFS.h.
    float2 getRenderedWorldTopLeft(SimulationData const& data, RealRect const& visibleWorldRect)
    {
        auto getStart = [](float visibleStart, float visibleEnd, int period) {
            return visibleStart - std::max(0.0f, (toFloat(period) - (visibleEnd - visibleStart)) / 2);
        };
        auto worldSize = data.world.getSize();
        return {
            getStart(visibleWorldRect.topLeft.x, visibleWorldRect.bottomRight.x, worldSize.x),
            getStart(visibleWorldRect.topLeft.y, visibleWorldRect.bottomRight.y, worldSize.y)};
    }
}

void GeometryKernelsService::init()
{
    CudaMemoryManager::getInstance().acquireMemory(1, _counters);
}

void GeometryKernelsService::shutdown()
{
    CudaMemoryManager::getInstance().freeMemory(_counters);
}

namespace
{
    // Writes a known pattern into the shared memory through CUDA and reads it back through the geometry buffers.
    // Only if that value survives do both APIs really address the same allocation.
    bool isPatternVisibleInGeometryBuffers(GeometryBuffers const& geometryBuffers, CudaGeometryBuffers const& renderingData)
    {
        auto constexpr NumValues = 64;
        auto constexpr PatternByte = 0xA5;
        auto constexpr ExpectedValue = 0xA5A5A5A5u;
        auto constexpr SizeInBytes = NumValues * sizeof(uint32_t);

        if (cudaMemset(renderingData.getBuffer<void>(GeometryBufferType_Objects), PatternByte, SizeInBytes) != cudaSuccess
            || cudaDeviceSynchronize() != cudaSuccess) {
            return false;
        }
        std::vector<uint32_t> readBack(NumValues, 0);
        try {
            geometryBuffers->download(GeometryBufferType_Objects, readBack.data(), SizeInBytes);
        } catch (std::exception const&) {
            return false;
        }
        return std::ranges::all_of(readBack, [](uint32_t value) { return value == ExpectedValue; });
    }
}

bool GeometryKernelsService::isSharedMemoryWorking(GeometryBuffers const& geometryBuffers)
{
    CudaGeometryBuffers renderingData;
    auto result = renderingData.importSharedMemory(geometryBuffers) == cudaSuccess && isPatternVisibleInGeometryBuffers(geometryBuffers, renderingData);
    renderingData.release();

    // A failed check must not leave the error state behind for the rest of the program
    cudaGetLastError();
    return result;
}

void GeometryKernelsService::correctPositionsForRendering(SettingsForSimulation const& settings, SimulationData data, RealRect const& visibleWorldRect)
{
    auto const& launchSettings = settings.kernelLaunchSettings;

    launchKernelOnDefaultStream(
        KERNEL(cudaCorrectPositionsForRendering), LaunchConfig{launchSettings.numBlocks, 8}, data, getRenderedWorldTopLeft(data, visibleWorldRect));
}

void GeometryKernelsService::restorePositions(SettingsForSimulation const& settings, SimulationData data)
{
    auto const& launchSettings = settings.kernelLaunchSettings;

    launchKernelOnDefaultStream(KERNEL(cudaCorrectPositionsForRendering), LaunchConfig{launchSettings.numBlocks, 8}, data, float2{0, 0});
}

NumRenderObjects GeometryKernelsService::getNumRenderObjects(SettingsForSimulation const& settings, SimulationData data, RealRect const& visibleWorldRect)
{
    auto const& launchSettings = settings.kernelLaunchSettings;
    float2 const visibleTopLeft{visibleWorldRect.topLeft.x, visibleWorldRect.topLeft.y};
    float2 const visibleBottomRight{visibleWorldRect.bottomRight.x, visibleWorldRect.bottomRight.y};
    GeometryExtractionContext const context{visibleTopLeft, visibleBottomRight, computeCullingMargin(settings)};

    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_counters, 0, sizeof(NumRenderObjects)));

    launchKernelOnDefaultStream(KERNEL(cudaExtractObjectData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->objects, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractFluidParticleData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->fluidParticles, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractSelectedObjectData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->selectedObjects, context);
    launchKernelOnDefaultStream(KERNEL(cudaExtractLineIndices), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->lineIndices, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractTriangleIndices), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->triangleIndices, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractSelectedConnectionData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->connectionArrowVertices, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractAttackEventData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->attackEventVertices, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractDetonationEventData), LaunchConfig{launchSettings.numBlocks, 8}, data, nullptr, &_counters->detonationEventVertices, context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractLocationData), LaunchConfig{1, 1}, data, nullptr, &_counters->locations, getRenderedWorldTopLeft(data, visibleWorldRect));

    NumRenderObjects result;
    copyToHost(&result, _counters);
    return result;
}

void GeometryKernelsService::extractObjectData(
    SettingsForSimulation const& settings,
    SimulationData data,
    CudaGeometryBuffers const& renderingData,
    GeometryRequest const& request)
{
    auto const& launchSettings = settings.kernelLaunchSettings;
    auto const& visibleWorldRect = request.visibleWorldRect;
    float2 const visibleTopLeft{visibleWorldRect.topLeft.x, visibleWorldRect.topLeft.y};
    float2 const visibleBottomRight{visibleWorldRect.bottomRight.x, visibleWorldRect.bottomRight.y};
    GeometryExtractionContext const context{visibleTopLeft, visibleBottomRight, computeCullingMargin(settings)};

    CHECK_FOR_DEVICE_ERRORS(cudaMemset(_counters, 0, sizeof(NumRenderObjects)));

    auto objectData = renderingData.getBuffer<ObjectVertexData>(GeometryBufferType_Objects);
    launchKernelOnDefaultStream(KERNEL(cudaExtractObjectData), LaunchConfig{launchSettings.numBlocks, 8}, data, objectData, &_counters->objects, context);
    for (auto pass : std::views::iota(0, SolidOutlineSmoothingPasses)) {
        launchKernelOnDefaultStream(KERNEL(cudaSmoothSolidOutlines), LaunchConfig{launchSettings.numBlocks, 8}, data, objectData, context, pass % 2 == 1);
    }
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractFluidParticleData),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<FluidParticleVertexData>(GeometryBufferType_FluidParticles),
        &_counters->fluidParticles,
        context);
    auto locationData = renderingData.getBuffer<LocationVertexData>(GeometryBufferType_Locations);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractLocationData), LaunchConfig{1, 1}, data, locationData, &_counters->locations, getRenderedWorldTopLeft(data, visibleWorldRect));
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractSpawningPointLocationData), LaunchConfig{launchSettings.numBlocks, 8}, data, locationData, &_counters->locations);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractSelectedObjectData),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<SelectedObjectVertexData>(GeometryBufferType_SelectedObjects),
        &_counters->selectedObjects,
        context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractLineIndices),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<unsigned int>(GeometryBufferType_LineIndices),
        &_counters->lineIndices,
        context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractTriangleIndices),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<unsigned int>(GeometryBufferType_TriangleIndices),
        &_counters->triangleIndices,
        context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractSelectedConnectionData),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<ConnectionArrowVertexData>(GeometryBufferType_SelectedConnections),
        &_counters->connectionArrowVertices,
        context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractAttackEventData),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<AttackEventVertexData>(GeometryBufferType_AttackEvents),
        &_counters->attackEventVertices,
        context);
    launchKernelOnDefaultStream(
        KERNEL(cudaExtractDetonationEventData),
        LaunchConfig{launchSettings.numBlocks, 8},
        data,
        renderingData.getBuffer<DetonationEventVertexData>(GeometryBufferType_DetonationEvents),
        &_counters->detonationEventVertices,
        context);

    auto const& shadowGridLayout = request.shadowGrid;
    if (auto numNodes = shadowGridLayout.getNumNodes(); numNodes > 0) {
        auto shadowGrid = renderingData.getBuffer<ShadowGridNodeData>(GeometryBufferType_ShadowGrid);
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(shadowGrid, 0, numNodes * sizeof(ShadowGridNodeData)));
        ShadowGridContext shadowGridContext{
            {shadowGridLayout.origin.x, shadowGridLayout.origin.y}, shadowGridLayout.nodeDistance, {shadowGridLayout.size.x, shadowGridLayout.size.y}};
        launchKernelOnDefaultStream(KERNEL(cudaExtractShadowGrid), LaunchConfig{launchSettings.numBlocks, 8}, data, shadowGrid, context, shadowGridContext);
    }
}
