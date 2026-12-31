#include "SimulationKernelsService.cuh"

#include <algorithm>
#include <ranges>

#include <Base/KernelTracer.h>
#include <Base/Resources.h>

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
    // More iterations carry forces through longer chains of touching bodies in one timestep
    auto constexpr NumRigidContactIterations = 10;

    // Without graphs the kernels are launched one by one, which identifies the one that crashes. WebGPU does not offer graphs.
    bool shouldUseGraphs()
    {
        return !Const::IsWebApplication && !GlobalSettings::get().isDebugMode();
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

    // Only few genomes are mutated in a timestep. The mutation needs NEURAL_NET_INPUTS threads per block.
    LaunchConfig calcMutationLaunchConfig(int numBlocks)
    {
        return LaunchConfig{std::max(1, numBlocks / 16), NEURAL_NET_INPUTS};
    }

    LaunchConfig calcAdoptionLaunchConfig(int numBlocks)
    {
        auto constexpr BlockSize = 128;
        return LaunchConfig{std::max(1, numBlocks / 16), BlockSize};
    }

    void launchConnectionForcesKernel(cudaStream_t stream, int numBlocks, SimulationData const& data, bool calcAngularForces, bool tearOverstretchedConnections)
    {
        LaunchConfig launchConfig{numBlocks, 16};
        if (calcAngularForces) {
            launchKernel(KERNEL(cudaNextTimestep_physics_calcDistanceAndAngularForces), launchConfig, stream, data, tearOverstretchedConnections);
        } else {
            launchKernel(KERNEL(cudaNextTimestep_physics_calcDistanceForces), launchConfig, stream, data, tearOverstretchedConnections);
        }
    }

    // Few threads, so that each of them sums up several objects before it adds them to the sums of the bodies
    LaunchConfig calcRigidBodySumsLaunchConfig(int numBlocks)
    {
        return LaunchConfig{std::max(1, numBlocks / 64), 32};
    }

    void launchRigidBodyKernels(cudaStream_t stream, int numBlocks, SimulationData const& data)
    {
        auto sumsLaunchConfig = calcRigidBodySumsLaunchConfig(numBlocks);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_collectObjects), LaunchConfig{numBlocks, 32}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_mergeConnectedObjects), LaunchConfig{numBlocks, 32}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_countObjects), sumsLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_accumulateCenters), sumsLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_accumulatePositions), sumsLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_accumulateRotations), sumsLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_calcMotions), LaunchConfig{numBlocks, 32}, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_findContacts), LaunchConfig{numBlocks, 32}, stream, data);
        for (int i = 0; i < NumRigidContactIterations; ++i) {
            launchKernel(KERNEL(cudaNextTimestep_rigidBodies_activateContacts), LaunchConfig{numBlocks, 32}, stream, data);
            launchKernel(KERNEL(cudaNextTimestep_rigidBodies_calcImpulses), LaunchConfig{numBlocks, 32}, stream, data);
            launchKernel(KERNEL(cudaNextTimestep_rigidBodies_applyImpulses), LaunchConfig{numBlocks, 32}, stream, data);
        }
        launchKernel(KERNEL(cudaNextTimestep_rigidBodies_moveObjects), LaunchConfig{numBlocks, 32}, stream, data);
    }

    void launchConstructorKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics, bool isPreview)
    {
        launchKernel(KERNEL(cudaNextTimestep_constructor_prepare), LaunchConfig{numBlocks, 8}, stream, data, isPreview);

        auto mutationLaunchConfig = calcMutationLaunchConfig(numBlocks);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNodes), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNumNodes), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateNodeSections), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateRepetitions), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_mutateGenes), mutationLaunchConfig, stream, data, statistics);

        launchKernel(KERNEL(cudaNextTimestep_geneGraph_voidNodesUnreachableFromLastNode), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_removeCyclesNotThroughRoot), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_removeUnreachableGenesFromRoot), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_limitGenesWithSeparation), mutationLaunchConfig, stream, data);
        launchKernel(KERNEL(cudaNextTimestep_geneGraph_updateTransitiveNumCells), mutationLaunchConfig, stream, data);

        launchKernel(KERNEL(cudaNextTimestep_constructor_startBranches), LaunchConfig{numBlocks, 1}, stream, data, statistics, isPreview);
        launchKernel(KERNEL(cudaNextTimestep_constructor_continueBranches), LaunchConfig{numBlocks, 1}, stream, data, statistics, isPreview);
    }

    void launchMuscleKernels(cudaStream_t stream, int numBlocks, SimulationData const& data, SimulationStatistics const& statistics)
    {
        launchKernel(KERNEL(cudaNextTimestep_cellType_muscle_bending), LaunchConfig{numBlocks, 8}, stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_muscle_movement), LaunchConfig{numBlocks, 8}, stream, data, statistics);
    }
}

CudaGraphConfig SimulationKernelsService::buildGraphConfig(
    SettingsForSimulation const& settings,
    int numBlocks,
    bool hasRigidSolids,
    uint64_t timestep,
    bool forceCellFunctionExecution) const
{
    CudaGraphConfig config;
    config.timestepMod3 = toInt(timestep % 3);
    config.executeCellFunction = forceCellFunctionExecution ? true : timestep % TIMESTEPS_PER_CELL_FUNCTION == 0;
    config.hasLayers = settings.simulationParameters.numLayers > 0;
    config.rigidityEnabled = isRigidityUpdateEnabled(settings);
    config.hasRigidSolids = hasRigidSolids;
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

    launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 64}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_physics_fillGrids), LaunchConfig{numBlocks, 64}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);

    if (config.hasLayers) {
        launchKernel(KERNEL(cudaApplyForceFields), LaunchConfig{numBlocks / 4, 32}, _stream, data);
    }

    launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
    launchKernel(KERNEL(cudaNextTimestep_physics_moveEnergyParticlesNearSolids), calcNearSolidParticlesLaunchConfig(numBlocks), _stream, data);
    launchConnectionForcesKernel(_stream, numBlocks, data, calcAngularForces, false);
    launchKernel(KERNEL(cudaNextTimestep_physics_verletPositionUpdate), LaunchConfig{numBlocks, 16}, _stream, data);
    if (config.hasRigidSolids) {
        launchRigidBodyKernels(_stream, numBlocks, data);
    }
    launchConnectionForcesKernel(_stream, numBlocks, data, calcAngularForces, true);
    launchKernel(KERNEL(cudaNextTimestep_physics_verletVelocityUpdate), LaunchConfig{numBlocks, 16}, _stream, data);

    // Energy flow
    launchKernel(KERNEL(cudaNextTimestep_energyFlow), LaunchConfig{numBlocks, 32}, _stream, data);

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
        launchKernel(KERNEL(cudaNextTimestep_spawningPoints_createSeeds), LaunchConfig{1, 64}, _stream, data);
        launchConstructorKernels(_stream, numBlocks, data, statistics, false);
        launchKernel(KERNEL(cudaNextTimestep_constructor_countConstructorsNeedingEnergy), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_prepareExternalEnergyInflow), LaunchConfig{1, 1}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_constructor_provideExternalEnergy), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_injector), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_scan), LaunchConfig{numBlocks, 64}, _stream, data);  // Sensor must run before attackers
        launchKernel(KERNEL(cudaNextTimestep_cellType_sensor_publish), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_attacker_findTargets), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_attacker_excludeHiddenTargets), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_attacker), LaunchConfig{numBlocks, 4}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_depot), LaunchConfig{numBlocks, 4}, _stream, data, statistics);
        launchMuscleKernels(_stream, numBlocks, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_reconnector), LaunchConfig{numBlocks, 8}, _stream, data, statistics);
        launchKernel(KERNEL(cudaNextTimestep_cellType_detonator_updateStates), LaunchConfig{numBlocks, 8}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_cellType_detonator_propagateExplosions), LaunchConfig{numBlocks, 64}, _stream, data);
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
    launchKernel(KERNEL(cudaAdoptRemainingObjectsAndEnergies), calcAdoptionLaunchConfig(numBlocks), _stream, data);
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
    bool hasRigidSolids,
    SimulationData const& data,
    SimulationStatistics const& statistics,
    uint64_t timestep,
    bool forceCellFunctionExecution)
{
    // Build configuration key for graph caching
    auto config = buildGraphConfig(settings, numBlocks, hasRigidSolids, timestep, forceCellFunctionExecution);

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

void SimulationKernelsService::startResultDownload(TimestepResult& result, CudaEvent& event)
{
    CHECK_FOR_DEVICE_ERRORS(cudaMemcpyAsync(&result, _cudaTimestepResult, sizeof(TimestepResult), cudaMemcpyDeviceToHost, _stream));
    event.record(_stream);
}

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

        launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_fillGrids), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_moveEnergyParticlesNearSolids), calcNearSolidParticlesLaunchConfig(numBlocks), _stream, data);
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

            launchConstructorKernels(_stream, numBlocks, data, statistics, true);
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
        launchKernel(KERNEL(cudaAdoptRemainingObjectsAndEnergies), calcAdoptionLaunchConfig(numBlocks), _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_finish), LaunchConfig{1, 1}, _stream, data, _cudaTimestepResult);
    } else {
        launchKernel(KERNEL(cudaNextTimestep_prepare), LaunchConfig{1, 1}, _stream, data, true);

        launchKernel(KERNEL(cudaNextTimestep_physics_init), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_fillGrids), LaunchConfig{numBlocks, 64}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_calcFluidForces), calcFluidLaunchConfig(settings.kernelLaunchSettings), _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_applyForces), LaunchConfig{numBlocks, 16}, _stream, data);
        launchKernel(KERNEL(cudaNextTimestep_physics_moveEnergyParticlesNearSolids), calcNearSolidParticlesLaunchConfig(numBlocks), _stream, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, false);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletPositionUpdate), LaunchConfig{numBlocks, 16}, _stream, data);
        launchConnectionForcesKernel(_stream, numBlocks, data, considerForcesFromAngleDifferences, true);
        launchKernel(KERNEL(cudaNextTimestep_physics_verletVelocityUpdate), LaunchConfig{numBlocks, 16}, _stream, data);

        // Energy flow
        launchKernel(KERNEL(cudaNextTimestep_energyFlow), LaunchConfig{numBlocks, 32}, _stream, data);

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

            launchConstructorKernels(_stream, numBlocks, data, statistics, true);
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
        launchKernel(KERNEL(cudaAdoptRemainingObjectsAndEnergies), calcAdoptionLaunchConfig(numBlocks), _stream, data);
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
