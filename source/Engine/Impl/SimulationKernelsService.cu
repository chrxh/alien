#include "SimulationKernelsService.cuh"

#include <algorithm>
#include <ranges>

#include <Base/KernelTracer.h>

#include <Data/SpaceCalculator.h>

#include <Engine/Impl/Kernels/ForceFieldKernels.cuh>
#include <Engine/Impl/Kernels/GarbageCollectorKernels.cuh>
#include <Engine/Impl/Kernels/KernelLauncher.cuh>
#include <Engine/Impl/Kernels/SimulationKernels.cuh>
#include <Engine/Impl/Kernels/SimulationStatistics.cuh>


void SimulationKernelsService::init()
{
    _graphCache.clear();
    _previewGraphCache.clear();
    _stream = nullptr;
    CHECK_FOR_DEVICE_ERRORS(cudaStreamCreate(&_stream));
    CudaMemoryManager::getInstance().acquireMemory<TimestepResult>(1, _cudaTimestepResult);
}

void SimulationKernelsService::shutdown()
{
    for (cudaGraphExec_t& graphExec : _graphCache | std::views::values) {
        CHECK_FOR_DEVICE_ERRORS(cudaGraphExecDestroy(graphExec));
    }
    for (cudaGraphExec_t& graphExec : _previewGraphCache | std::views::values) {
        CHECK_FOR_DEVICE_ERRORS(cudaGraphExecDestroy(graphExec));
    }
    if (_stream) {
        CHECK_FOR_DEVICE_ERRORS(cudaStreamDestroy(_stream));
    }
    CudaMemoryManager::getInstance().freeMemory(_cudaTimestepResult);
    _graphCache.clear();
    _previewGraphCache.clear();
    _stream = nullptr;
}


namespace
{
    // Without graphs the kernels are launched one by one, which identifies the one that crashes. WebGPU does not offer graphs.
    bool shouldUseGraphs()
    {
#ifdef USE_WEBGPU
        return false;
#else
        return !GlobalSettings::get().isDebugMode();
#endif
    }

    LaunchConfig calcFluidLaunchConfig(KernelLaunchSettings const& settings)
    {
        auto const warpsPerBlock = settings.fluidWarpsPerBlock;
        return LaunchConfig{std::max(1, settings.numBlocks / warpsPerBlock), warpsPerBlock * WARP_SIZE};
    }

    // Only energy particles near solids are processed, so a smaller grid avoids the overhead of idle blocks
    LaunchConfig calcNearSolidParticlesLaunchConfig(int numBlocks)
    {
        auto constexpr BlockSize = 128;
        return LaunchConfig{std::max(1, numBlocks / 16), BlockSize};
    }

    void launchGridKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
        launchKernel(KERNEL(cudaNextTimestep_physics_fillGrids), LaunchConfig{numBlocks, 64}, stream, data);
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_physics_radiation), LaunchConfig{numBlocks, 64}, stream, data);
#endif
    }

    void launchFluidForceKernels(cudaStream_t stream, KernelLaunchSettings const& settings, int numBlocks, SimulationData const& data)
    {
        launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidForces), calcFluidLaunchConfig(settings), stream, data);
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_physics_fillDensityAndEnergyGrids), LaunchConfig{numBlocks, 64}, stream, data);
#endif
    }

    void launchNearSolidParticlesKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
        launchKernel(KERNEL(cudaNextTimestep_physics_moveEnergyParticlesNearSolids), calcNearSolidParticlesLaunchConfig(numBlocks), stream, data);
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_physics_mergeOrAbsorbEnergyParticles), LaunchConfig{numBlocks, 16}, stream, data);
#endif
    }

    void launchConnectionForcesKernel(cudaStream_t stream, int numBlocks, SimulationData const& data, bool calcAngularForces, bool tearOverstretchedConnections)
    {
#ifdef USE_WEBGPU
        if (!calcAngularForces) {
            launchKernel(KERNEL(cudaNextTimestep_physics_calcDistanceForces), LaunchConfig{numBlocks, 16}, stream, data, tearOverstretchedConnections);
            return;
        }
#endif
        launchKernel(
            KERNEL(cudaNextTimestep_physics_calcConnectionForces), LaunchConfig{numBlocks, 16}, stream, data, calcAngularForces, tearOverstretchedConnections);
    }

    void launchEnergyFlowKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_calcEnergyFlow), LaunchConfig{numBlocks, 32}, stream, data);
#endif
        launchKernel(KERNEL(cudaNextTimestep_energyFlow), LaunchConfig{numBlocks, 32}, stream, data);
    }

    // The constructor mutates the host genome before cloning; the mutation needs NEURAL_NET_INPUTS threads per block.
    void launchMutationKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics, bool isPreview)
    {
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutate), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data, statistics, isPreview);
#ifdef USE_WEBGPU
        LaunchConfig launchConfig{std::max(1, numBlocks / 64), NEURAL_NET_INPUTS};
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNodes), launchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNumNodes), launchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNodeSections), launchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateRepetitions), launchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateGenes), launchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_finishMutations), launchConfig, stream, data, statistics);
#endif
    }

    void launchConstructionKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics, bool isPreview)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_constructor_startBranches), LaunchConfig{numBlocks, 1}, stream, data, statistics, isPreview);
        launchKernel(KERNEL(cudaNextTimestep_constructor_continueBranches), LaunchConfig{numBlocks, 1}, stream, data, statistics, isPreview);
#else
        launchKernel(KERNEL(cudaNextTimestep_constructor_construct), LaunchConfig{numBlocks, 1}, stream, data, statistics, isPreview);
#endif
    }

    void launchAttackerKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_cellType_attacker_findTargets), LaunchConfig{numBlocks, 4}, stream, data);
#endif
        launchKernel(KERNEL(cudaNextTimestep_cellType_attacker), LaunchConfig{numBlocks, 4}, stream, data, statistics);
    }

    void launchMuscleKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_cellType_muscle_bending), LaunchConfig{numBlocks, 8}, stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_muscle_movement), LaunchConfig{numBlocks, 8}, stream, data, statistics);
#else
        launchKernel(KERNEL(cudaNextTimestep_cellType_muscle), LaunchConfig{numBlocks, 8}, stream, data, statistics);
#endif
    }

    void launchDetonatorKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_cellType_detonator_updateStates), LaunchConfig{numBlocks, 64}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_detonator_executeActions), LaunchConfig{numBlocks, 64}, stream, data);
#else
        launchKernel(KERNEL(cudaNextTimestep_cellType_detonator), LaunchConfig{numBlocks, 64}, stream, data, statistics);
#endif
    }

    void launchSensorKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
#ifdef USE_WEBGPU
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_prepareScan), LaunchConfig{1, 1}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_scan), LaunchConfig{numBlocks, 64}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_publish), LaunchConfig{numBlocks, 64}, stream, data);
#else
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor), LaunchConfig{numBlocks, 64}, stream, data);
#endif
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_registerDetections), LaunchConfig{numBlocks, 64}, stream, data);
    }

    void launchGeneGraphKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_voidNodesUnreachableFromLastNode), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_removeCyclesNotThroughRoot), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_removeUnreachableGenesFromRoot), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_limitGenesWithSeparation), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_updateTransitiveNumCells), LaunchConfig{numBlocks, NEURAL_NET_INPUTS}, stream, data);
    }
}

CudaGraphConfig
SimulationKernelsService::buildGraphConfig(SettingsForSimulation const& settings, int numBlocks, uint64_t timestep, bool forceCellFunctionExecution) const
{
    CudaGraphConfig config;
    config.timestepMod3 = toInt(timestep % 3);
    config.executeCellFunction = forceCellFunctionExecution ? true : timestep % TIMESTEPS_PER_CELL_FUNCTION == 0;
    config.hasLayers = settings.simulationParameters.numLayers > 0;
    config.rigidityEnabled = isRigidityUpdateEnabled(settings);
    config.numBlocks = numBlocks;
    return config;
}

void SimulationKernelsService::launchTimestepKernels(
    CudaGraphConfig const& config,
    SettingsForSimulation const& settings,
    SimulationData const& data,
    SimulationStatistics const& statistics)
{
    auto numBlocks = config.numBlocks;
    auto maxNumBlocks = settings.kernelLaunchSettings.numBlocks;
    bool calcAngularForces = (config.timestepMod3 == 0);
    bool considerInnerFriction = (config.timestepMod3 == 0);
    bool considerRigidityUpdate = (config.timestepMod3 == 0);

    launchKernel(KERNEL(cudaNextTimestep_prepare), LaunchConfig{1, 1}, _stream, data, false);

    launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 8}, _stream, data);
    launchGridKernels(_stream, numBlocks, data);
    launchFluidForceKernels(_stream, settings.kernelLaunchSettings, numBlocks, data);
    launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidBoundaryForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);

    if (config.hasLayers) {
        launchKernel(KERNEL(cudaApplyForceFields), LaunchConfig{numBlocks, 8}, _stream, data);
    }

    launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
    launchNearSolidParticlesKernels(_stream, numBlocks, data);
    launchConnectionForcesKernel(_stream, numBlocks, data, calcAngularForces, false);
    launchKernel(KERNEL(cudaNextTimestep_physics_verletPositionUpdate), LaunchConfig{numBlocks, 16}, _stream, data);
    launchConnectionForcesKernel(_stream, numBlocks, data, calcAngularForces, true);
    launchKernel(KERNEL(cudaNextTimestep_physics_verletVelocityUpdate), LaunchConfig{numBlocks, 16}, _stream, data);

    // Energy flow
    launchEnergyFlowKernels(_stream, numBlocks, data);

    // Cell state transitions and front angle updates (run every timestep)
    launchKernel(KERNEL(cudaNextTimestep_cellState_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_cellState_substep2), LaunchConfig{numBlocks, 8}, _stream, data);


    // Signal processing and cell type-specific functions
    if (config.executeCellFunction) {
        launchKernel(KERNEL(cudaNextTimestep_signal_calcSignal), LaunchConfig{maxNumBlocks, WARP_SIZE}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_signal_setSignal), LaunchConfig{numBlocks, 8}, _stream, data);

        // Cell type-specific functions
        launchKernel(KERNEL(cudaNextTimestep_cellType_prepare_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_generator), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_constructor_processSpawnedSeeds), LaunchConfig{numBlocks, 8}, _stream, data);
        launchMutationKernels(_stream, numBlocks, data, statistics, false);
        launchKernel(KERNEL(cudaNextTimestep_spawningPoints_createSeeds), LaunchConfig{1, 64}, _stream, data);
        launchGeneGraphKernels(_stream, numBlocks, data);
        launchConstructionKernels(_stream, numBlocks, data, statistics, false);
        launchKernel(KERNEL(cudaNextTimestep_constructor_countConstructorsNeedingEnergy), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_prepareExternalEnergyInflow), LaunchConfig{1, 1}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_provideExternalEnergy), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_injector), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchSensorKernels(_stream, numBlocks, data);  // Sensor must run before attackers
        launchAttackerKernels(_stream, numBlocks, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_depot), LaunchConfig{numBlocks, 4}, _stream, data, statistics);
        launchMuscleKernels(_stream, numBlocks, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_reconnector), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchDetonatorKernels(_stream, numBlocks, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_digestor), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_memory), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_communicator), LaunchConfig{numBlocks, 64}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_void), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
    }

    if (considerInnerFriction) {
        launchKernel(KERNEL(cudaNextTimestep_physics_applyInnerFriction), LaunchConfig{numBlocks, 16}, _stream, data);
    }
    launchKernel(KERNEL(cudaNextTimestep_physics_applyFriction), LaunchConfig{numBlocks, 16}, _stream, data, false);

    if (considerRigidityUpdate && config.rigidityEnabled) {
        launchKernel(KERNEL(cudaInitClusterData), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaFindClusterIteration), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaFindClusterIteration), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaFindClusterIteration), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaFindClusterBoundaries), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaAccumulateClusterPosAndVel), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaAccumulateClusterAngularProp), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaApplyClusterData), LaunchConfig{numBlocks, 8}, _stream, data);
    }

    launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep2), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep3), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep4), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep5), LaunchConfig{numBlocks, 8}, _stream, data);

    launchKernel(KERNEL(cudaCleanupGridsAndPointerArrays), LaunchConfig{numBlocks, 8}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_finish), LaunchConfig{1, 1}, _stream, data, _cudaTimestepResult);
}

cudaGraphExec_t SimulationKernelsService::captureTimestepGraph(
    CudaGraphConfig const& config,
    SettingsForSimulation const& settings,
    SimulationData const& data,
    SimulationStatistics const& statistics)
{
    cudaGraph_t graph;

    // Timesteps launched before may still be running
    CHECK_FOR_DEVICE_ERRORS(cudaStreamSynchronize(_stream));
    CHECK_FOR_DEVICE_ERRORS(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeGlobal));

    launchTimestepKernels(config, settings, data, statistics);

    CHECK_FOR_DEVICE_ERRORS(cudaStreamEndCapture(_stream, &graph));

    cudaGraphExec_t graphExec;
    CHECK_FOR_DEVICE_ERRORS(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    CHECK_FOR_DEVICE_ERRORS(cudaGraphDestroy(graph));

    _graphCache[config] = graphExec;
    return graphExec;
}

void SimulationKernelsService::launchTimestep(
    SettingsForSimulation const& settings,
    int numBlocks,
    SimulationData const& data,
    SimulationStatistics const& statistics,
    uint64_t timestep,
    bool forceCellFunctionExecution)
{
    // Build configuration key for graph caching
    auto config = buildGraphConfig(settings, numBlocks, timestep, forceCellFunctionExecution);

    if (!shouldUseGraphs()) {
        KernelTracer::get().setTimestep(timestep);
        launchTimestepKernels(config, settings, data, statistics);
    } else {
        // Check if we have a cached graph for this configuration
        cudaGraphExec_t graphExec;
        auto it = _graphCache.find(config);
        if (it == _graphCache.end()) {
            // Capture a new graph for this configuration
            graphExec = captureTimestepGraph(config, settings, data, statistics);
        } else {
            graphExec = it->second;
        }

        // Execute the cached graph
        CHECK_FOR_DEVICE_ERRORS(cudaGraphLaunch(graphExec, _stream));
    }
}

TimestepResult SimulationKernelsService::finishTimesteps()
{
    CHECK_FOR_DEVICE_ERRORS(cudaStreamSynchronize(_stream));
    return copyToHost(_cudaTimestepResult);
}

#ifdef USE_WEBGPU
webgpu::Download SimulationKernelsService::startResultDownload()
{
    webgpu::Download result;
    result.add(_cudaTimestepResult, sizeof(TimestepResult));
    result.start();
    return result;
}
#endif

CudaGraphPreviewConfig SimulationKernelsService::buildPreviewGraphConfig(
    SettingsForSimulation const& settings,
    SimulationData const& data,
    uint64_t timestep,
    bool forceCellFunctionExecution,
    bool detailSimulation) const
{
    CudaGraphPreviewConfig config;
    config.timestepMod3 = toInt(timestep % 3);
    config.executeCellFunctions = forceCellFunctionExecution ? true : timestep % TIMESTEPS_PER_CELL_FUNCTION == 0;
    config.detailSimulation = detailSimulation;
    config.numBlocks = settings.kernelLaunchSettings.numBlocks;
    return config;
}

void SimulationKernelsService::launchPreviewKernels(
    CudaGraphPreviewConfig const& config,
    SettingsForSimulation const& settings,
    SimulationData const& data,
    SimulationStatistics const& statistics)
{
    auto numBlocks = config.numBlocks;
    bool considerForcesFromAngleDifferences = (config.timestepMod3 == 0);
    bool considerInnerFriction = (config.timestepMod3 == 0);

    if (!config.detailSimulation) {
        launchKernel(KERNEL(cudaNextTimestep_prepare), LaunchConfig{1, 1}, _stream, data, true);

        launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 8}, _stream, data);
        launchGridKernels(_stream, numBlocks, data);
        launchFluidForceKernels(_stream, settings.kernelLaunchSettings, numBlocks, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidBoundaryForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
        launchNearSolidParticlesKernels(_stream, numBlocks, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, false);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletPositionUpdate), LaunchConfig{numBlocks, 16}, _stream, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, true);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletVelocityUpdate), LaunchConfig{numBlocks, 16}, _stream, data);

        // Cell state transitions and front angle updates (run every timestep)
        launchKernel(KERNEL(cudaNextTimestep_cellState_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellState_substep2), LaunchConfig{numBlocks, 8}, _stream, data);

        if (config.executeCellFunctions) {
            // Cell type-specific functions
            launchKernel(KERNEL(cudaNextTimestep_cellType_prepare_substep1), LaunchConfig{numBlocks, 8}, _stream, data);

            launchMutationKernels(_stream, numBlocks, data, statistics, true);
            launchGeneGraphKernels(_stream, numBlocks, data);
            launchConstructionKernels(_stream, numBlocks, data, statistics, true);
        }

        if (considerInnerFriction) {
            launchKernel(KERNEL(cudaNextTimestep_physics_applyInnerFriction), LaunchConfig{numBlocks, 16}, _stream, data);
        }
        launchKernel(KERNEL(cudaNextTimestep_physics_applyFriction), LaunchConfig{numBlocks, 16}, _stream, data, true);

        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep2), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep3), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep4), LaunchConfig{numBlocks, 8}, _stream, data);

        launchKernel(KERNEL(cudaCleanupGridsAndPointerArrays), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_finish), LaunchConfig{1, 1}, _stream, data, _cudaTimestepResult);
    } else {
        launchKernel(KERNEL(cudaNextTimestep_prepare), LaunchConfig{1, 1}, _stream, data, true);

        launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 8}, _stream, data);
        launchGridKernels(_stream, numBlocks, data);
        launchFluidForceKernels(_stream, settings.kernelLaunchSettings, numBlocks, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidBoundaryForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
        launchNearSolidParticlesKernels(_stream, numBlocks, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, false);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletPositionUpdate), LaunchConfig{numBlocks, 16}, _stream, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, true);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletVelocityUpdate), LaunchConfig{numBlocks, 16}, _stream, data);

        // Energy flow
        launchEnergyFlowKernels(_stream, numBlocks, data);

        // Cell state transitions and front angle updates (run every timestep)
        launchKernel(KERNEL(cudaNextTimestep_cellState_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellState_substep2), LaunchConfig{numBlocks, 8}, _stream, data);

        if (config.executeCellFunctions) {
            // Signal processing
            launchKernel(KERNEL(cudaNextTimestep_signal_calcSignal), LaunchConfig{numBlocks, WARP_SIZE}, _stream, data, statistics);
            launchKernel(KERNEL(cudaNextTimestep_signal_setSignal), LaunchConfig{numBlocks, 8}, _stream, data);

            // Cell type-specific functions
            launchKernel(KERNEL(cudaNextTimestep_cellType_prepare_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
            launchKernel(KERNEL(cudaNextTimestep_cellType_generator), LaunchConfig{numBlocks, 8}, _stream, data, statistics);

            launchMutationKernels(_stream, numBlocks, data, statistics, true);
            launchGeneGraphKernels(_stream, numBlocks, data);
            launchConstructionKernels(_stream, numBlocks, data, statistics, true);
            launchMuscleKernels(_stream, numBlocks, data, statistics);
            launchKernel(KERNEL(cudaNextTimestep_cellType_void), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        }

        if (considerInnerFriction) {
            launchKernel(KERNEL(cudaNextTimestep_physics_applyInnerFriction), LaunchConfig{numBlocks, 16}, _stream, data);
        }
        launchKernel(KERNEL(cudaNextTimestep_physics_applyFriction), LaunchConfig{numBlocks, 16}, _stream, data, true);

        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep1), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep2), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep3), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_structuralOperations_substep4), LaunchConfig{numBlocks, 8}, _stream, data);

        launchKernel(KERNEL(cudaCleanupGridsAndPointerArrays), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_finish), LaunchConfig{1, 1}, _stream, data, _cudaTimestepResult);
    }
}

cudaGraphExec_t SimulationKernelsService::capturePreviewGraph(
    CudaGraphPreviewConfig const& config,
    SettingsForSimulation const& settings,
    SimulationData const& data,
    SimulationStatistics const& statistics)
{
    cudaGraph_t graph;

    CHECK_FOR_DEVICE_ERRORS(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeGlobal));

    launchPreviewKernels(config, settings, data, statistics);

    CHECK_FOR_DEVICE_ERRORS(cudaStreamEndCapture(_stream, &graph));

    cudaGraphExec_t graphExec;
    CHECK_FOR_DEVICE_ERRORS(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    CHECK_FOR_DEVICE_ERRORS(cudaGraphDestroy(graph));

    _previewGraphCache[config] = graphExec;
    return graphExec;
}

void SimulationKernelsService::calcTimestepForPreview(
    SettingsForSimulation const& settings,
    SimulationData const& data,
    SimulationStatistics const& statistics,
    uint64_t timestep,
    bool forceCellFunctionExecution,
    bool detailSimulation)
{
    // Build configuration key for graph caching
    auto config = buildPreviewGraphConfig(settings, data, timestep, forceCellFunctionExecution, detailSimulation);

    if (!shouldUseGraphs()) {
        KernelTracer::get().setTimestep(timestep);
        launchPreviewKernels(config, settings, data, statistics);
        CHECK_FOR_DEVICE_ERRORS(cudaStreamSynchronize(_stream));
    } else {
        // Check if we have a cached graph for this configuration
        cudaGraphExec_t graphExec;
        auto it = _previewGraphCache.find(config);
        if (it == _previewGraphCache.end()) {
            // Capture a new graph for this configuration
            graphExec = capturePreviewGraph(config, settings, data, statistics);
        } else {
            graphExec = it->second;
        }

        // Execute the cached graph
        CHECK_FOR_DEVICE_ERRORS(cudaGraphLaunch(graphExec, _stream));
        CHECK_FOR_DEVICE_ERRORS(cudaStreamSynchronize(_stream));
    }
}

void SimulationKernelsService::takeUpGenomesBySpawningPoints(SettingsForSimulation const& settings, SimulationData const& data)
{
    auto const& launchSettings = settings.kernelLaunchSettings;
    launchKernelOnDefaultStream(KERNEL(cudaSelectGenomesForUptakeBySpawningPoints), LaunchConfig{launchSettings.numBlocks, 8}, data);
    launchKernelOnDefaultStream(KERNEL(cudaTakeUpGenomesBySpawningPoints), LaunchConfig{launchSettings.numBlocks, 8}, data);
}

void SimulationKernelsService::prepareForSimulationParametersChanges(SettingsForSimulation const& settings, SimulationData const& data)
{
    // Invalidate graph cache when simulation parameters change
    // The cache will be rebuilt lazily on next calcTimestep call
    for (auto& pair : _graphCache) {
        CHECK_FOR_DEVICE_ERRORS(cudaGraphExecDestroy(pair.second));
    }
    _graphCache.clear();

    // Also invalidate preview graph cache
    for (auto& pair : _previewGraphCache) {
        CHECK_FOR_DEVICE_ERRORS(cudaGraphExecDestroy(pair.second));
    }
    _previewGraphCache.clear();

    auto const launchSettings = settings.kernelLaunchSettings;
    launchKernelOnDefaultStream(KERNEL(cudaResetDensity), LaunchConfig{launchSettings.numBlocks, 8}, data);
}

bool SimulationKernelsService::isRigidityUpdateEnabled(SettingsForSimulation const& settings) const
{
    for (int i = 0; i < settings.simulationParameters.numLayers; ++i) {
        if (settings.simulationParameters.rigidity.layerValues[i].value != 0) {
            return true;
        }
    }
    return settings.simulationParameters.rigidity.baseValue != 0;
}
