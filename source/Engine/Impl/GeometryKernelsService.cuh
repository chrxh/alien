#pragma once

#include <Base/Singleton.h>

#include <Engine/Interface/GeometryBuffers.h>

#include <Engine/Impl/Kernels/Base.cuh>
#include <Engine/Impl/Kernels/CudaEvent.cuh>
#include <Engine/Impl/Kernels/DataAccessKernels.cuh>
#include <Engine/Impl/Kernels/Definitions.cuh>
#include <Engine/Impl/Kernels/Macros.cuh>

class GeometryKernelsService
{
    MAKE_SINGLETON_NO_DEFAULT_CONSTRUCTION(GeometryKernelsService);

public:
    void init();
    void shutdown();

    bool isSharedMemoryWorking(GeometryBuffers const& geometryBuffers);

    void correctPositionsForRendering(SettingsForSimulation const& settings, SimulationData data, RealRect const& visibleWorldRect);
    void restorePositions(SettingsForSimulation const& settings, SimulationData data);
    void
    extractObjectData(SettingsForSimulation const& settings, SimulationData data, CudaGeometryBuffers const& renderingData, GeometryRequest const& request);
    void startDownloadOfNumRenderObjects(NumRenderObjects& result, CudaEvent& event);

private:
    GeometryKernelsService() = default;

    NumRenderObjects* _counters = nullptr;
};
