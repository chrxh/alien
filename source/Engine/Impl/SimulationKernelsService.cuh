#pragma once

#include <unordered_map>

#include <Base/Singleton.h>

#include <Engine/Interface/SettingsForSimulation.h>

#include <Engine/Impl/Kernels/CudaEvent.cuh>
#include <Engine/Impl/Kernels/Definitions.cuh>
#include <Engine/Impl/Kernels/Macros.cuh>
#include <Engine/Impl/Kernels/TimestepResult.cuh>

// Configuration key for CUDA Graph caching
// Captures all runtime-varying parameters that affect kernel execution
struct CudaGraphConfig
{
    int timestepMod3;          // Not every kernel needs to be executed each time
    bool executeCellFunction;  // Cell type functions need to be executed
    bool hasLayers;            // settings.simulationParameters.numLayers > 0
    bool rigidityEnabled;      // isRigidityUpdateEnabled(settings)
    bool hasRigidSolids;       // The motion of rigid bodies needs to be calculated
    int numBlocks;             // Follows the number of entities, at most settings.kernelLaunchSettings.numBlocks

    bool operator==(CudaGraphConfig const& other) const = default;
    auto operator<=>(CudaGraphConfig const& other) const = default;
};

// Configuration key for Preview CUDA Graph caching
struct CudaGraphPreviewConfig
{
    int timestepMod3;           // Not every kernel needs to be executed each time
    bool executeCellFunctions;  // Cell type functions need to be executed each TIMESTEPS_PER_CELL_FUNCTION
    bool detailSimulation;      // Whether detail simulation is enabled
    int numBlocks;              // settings.kernelLaunchSettings.numBlocks

    bool operator==(CudaGraphPreviewConfig const& other) const = default;
    auto operator<=>(CudaGraphPreviewConfig const& other) const = default;
};

class SimulationKernelsService
{
    MAKE_SINGLETON_NO_DEFAULT_CONSTRUCTION(SimulationKernelsService);

public:
    void init();
    void shutdown();

    // Returns without waiting for the timestep, several timesteps can be launched in a row
    void launchTimestep(
        SettingsForSimulation const& settings,
        int numBlocks,
        bool hasRigidSolids,
        SimulationData const& simulationData,
        SimulationStatistics const& statistics,
        uint64_t timestep,
        bool forceCellFunctionExecution);
    void startResultDownload(TimestepResult& result, CudaEvent& event);  // The result of the last launched timestep is available after the event
    void calcTimestepForPreview(
        SettingsForSimulation const& settings,
        SimulationData const& simulationData,
        SimulationStatistics const& statistics,
        uint64_t timestep,
        bool forceCellFunctionExecution,
        bool detailSimulation);
    void takeUpGenomesBySpawningPoints(SettingsForSimulation const& settings, SimulationData const& simulationData);
    void prepareForSimulationParametersChanges(SettingsForSimulation const& settings, SimulationData const& simulationData);

private:
    SimulationKernelsService() = default;

    bool isRigidityUpdateEnabled(SettingsForSimulation const& settings) const;

    CudaGraphConfig
    buildGraphConfig(SettingsForSimulation const& settings, int numBlocks, bool hasRigidSolids, uint64_t timestep, bool forceCellFunctionExecution) const;

    cudaGraphExec_t captureTimestepGraph(
        CudaGraphConfig const& config,
        SettingsForSimulation const& settings,
        SimulationData const& data,
        SimulationStatistics const& statistics);

    void launchTimestepKernels(
        CudaGraphConfig const& config,
        SettingsForSimulation const& settings,
        SimulationData const& data,
        SimulationStatistics const& statistics);

    CudaGraphPreviewConfig buildPreviewGraphConfig(
        SettingsForSimulation const& settings,
        SimulationData const& data,
        uint64_t timestep,
        bool forceCellFunctionExecution,
        bool detailSimulation) const;

    cudaGraphExec_t capturePreviewGraph(
        CudaGraphPreviewConfig const& config,
        SettingsForSimulation const& settings,
        SimulationData const& data,
        SimulationStatistics const& statistics);

    void launchPreviewKernels(
        CudaGraphPreviewConfig const& config,
        SettingsForSimulation const& settings,
        SimulationData const& data,
        SimulationStatistics const& statistics);

    cudaStream_t _stream = nullptr;
    TimestepResult* _cudaTimestepResult = nullptr;
    std::map<CudaGraphConfig, cudaGraphExec_t> _graphCache;
    std::map<CudaGraphPreviewConfig, cudaGraphExec_t> _previewGraphCache;
};
