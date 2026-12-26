#include "AttackerProcessor.cuh"
#include "ClusterProcessor.cuh"
#include "CommunicatorProcessor.cuh"
#include "ConstructorProcessor.cuh"
#include "DepotProcessor.cuh"
#include "DetonatorProcessor.cuh"
#include "DigestorProcessor.cuh"
#include "ForceFieldKernels.cuh"
#include "GeneratorProcessor.cuh"
#include "InjectorProcessor.cuh"
#include "MemoryProcessor.cuh"
#include "MutationProcessor.cuh"
#include "ObjectProcessor.cuh"
#include "ReconnectorProcessor.cuh"
#include "SensorProcessor.cuh"
#include "SimulationKernels.cuh"
#include "SpawningPointProcessor.cuh"
#include "VoidProcessor.cuh"

__global__ void cudaNextTimestep_prepare(SimulationData data, bool isPreview)
{
    data.objectGrid.reset();
    data.energyParticleGrid.reset();
    data.processMemory.reset();
    data.tempEntities.energies.reset();
    data.tempEntities.objects.reset();
    data.tempEntities.spawningPoints.reset();

    // Heuristics
    auto maxStructureOperations = 1000 + data.entities.objects.getNumEntries() / 2;
    auto maxCellTypeOperations = data.entities.objects.getNumEntries();
#ifdef USE_WEBGPU
    auto maxAttackerTargets = 1000 + data.entities.objects.getNumEntries() * 8;
#endif

    data.structuralOperations.setMemory(data.processMemory.getTypedSubArray<StructuralOperation>(maxStructureOperations), maxStructureOperations);

    for (int i = CellType_Base; i < CellType_Count; ++i) {
        data.cellTypeOperations[i].setMemory(data.processMemory.getTypedSubArray<CellTypeOperation>(maxCellTypeOperations), maxCellTypeOperations);
    }
    data.mutatedGenomes.setMemory(data.processMemory.getTypedSubArray<Genome*>(maxCellTypeOperations), maxCellTypeOperations);
    auto numEnergyParticles = data.entities.energies.getNumEntries();
    data.energyParticlesNearSolids.setMemory(data.processMemory.getTypedSubArray<int>(numEnergyParticles), numEnergyParticles);
#ifdef USE_WEBGPU
    data.energyParticlesWithContact.setMemory(data.processMemory.getTypedSubArray<int>(numEnergyParticles), numEnergyParticles);
    data.attackerTargets.setMemory(data.processMemory.getTypedSubArray<AttackerTarget>(maxAttackerTargets), maxAttackerTargets);
    data.genomeMutations.setMemory(data.processMemory.getTypedSubArray<GenomeMutation>(maxCellTypeOperations), maxCellTypeOperations);
#endif
    *data.externalEnergy = isPreview ? cudaSimulationParameters.externalEnergy.value : *data.externalEnergyParameter;
    for (int i = 0; i < MAX_COLORS; ++i) {
        data.numConstructorsNeedingEnergyByColor[i] = 0;
        data.externalEnergyInflowPerConstructorByColor[i] = 0.0f;
        data.numSpawnedSeedsNeedingEnergyByColor[i] = 0;
        data.externalEnergyInflowPerSpawnedSeedByColor[i] = 0.0f;
    }

    data.entities.saveNumEntries();
}

__global__ void cudaNextTimestep_physics_init(SimulationData data)
{
    ObjectProcessor::init(data);
    EnergyProcessor::calcActiveSources(data);
}

__global__ void cudaNextTimestep_physics_fillGrids(SimulationData data)
{
    ObjectProcessor::updateGrids(data);
#ifdef USE_WEBGPU
}

__global__ void cudaNextTimestep_physics_radiation(SimulationData data)
{
#endif
    ObjectProcessor::radiation(data);  // Do not use EnergyParticleProcessor in this calcKernel
    ObjectProcessor::clearDensityGrid(data);
}

__global__ void cudaNextTimestep_physics_calcFluidForces(SimulationData data)
{
    ObjectProcessor::calcFluidForces_reconnectCells_correctOverlap(data);
#ifdef USE_WEBGPU  // Atomic operations on the grids would slow down the calculation of the forces considerably
}

__global__ void cudaNextTimestep_physics_fillDensityAndEnergyGrids(SimulationData data)
{
#endif
    ObjectProcessor::fillDensityGrid(data);
    EnergyProcessor::fillDensityGrid(data);

    EnergyProcessor::updateGrid(data);
}

__global__ void cudaNextTimestep_physics_calcFluidBoundaryForces(SimulationData data)
{
    ObjectProcessor::calcFluidBoundaryForces(data);
}

__global__ void cudaNextTimestep_physics_applyForces(SimulationData data)
{
    ObjectProcessor::checkForces(data);
    ObjectProcessor::applyForces(data);

    EnergyProcessor::moveParticlesFarFromSolids(data);
}

__global__ void cudaNextTimestep_physics_moveEnergyParticlesNearSolids(SimulationData data)
{
    EnergyProcessor::moveParticlesNearSolids(data);
}

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_physics_mergeOrAbsorbEnergyParticles(SimulationData data)
{
    EnergyProcessor::mergeOrAbsorbParticlesWithContact(data);
}

// Faster than cudaNextTimestep_physics_calcConnectionForces because it does not use atomic operations on the entities
__global__ void cudaNextTimestep_physics_calcDistanceForces(SimulationData data, bool tearOverstretchedConnections)
{
    ObjectProcessor::calcConnectionForces(data, false, tearOverstretchedConnections);
}
#endif

__global__ void cudaNextTimestep_physics_verletPositionUpdate(SimulationData data)
{
    ObjectProcessor::verletPositionUpdate(data);

    EnergyProcessor::splitHighEnergyParticles(data);
    SpawningPointProcessor::move(data);
}

__global__ void cudaNextTimestep_physics_calcConnectionForces(SimulationData data, bool considerAngles, bool tearOverstretchedConnections)
{
    ObjectProcessor::calcConnectionForces(data, considerAngles, tearOverstretchedConnections);
}

__global__ void cudaNextTimestep_physics_verletVelocityUpdate(SimulationData data)
{
    ObjectProcessor::verletVelocityUpdate(data);
}

__global__ void cudaNextTimestep_signal_calcSignal(SimulationData data, SimulationStatistics statistics)
{
    NeuronProcessor::calcSignal(data, statistics);
}

__global__ void cudaNextTimestep_signal_setSignal(SimulationData data)
{
    NeuronProcessor::setSignal(data);
}

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_calcEnergyFlow(SimulationData data)
{
    CellProcessor::calcEnergyFlow(data);
}
#endif

__global__ void cudaNextTimestep_energyFlow(SimulationData data)
{
    CellProcessor::performEnergyFlow(data);
    EnergyProcessor::provideExternalEnergyForSources(data);
}

__global__ void cudaNextTimestep_spawningPoints_createSeeds(SimulationData data)
{
    SpawningPointProcessor::createMissingSeeds(data);
}

__global__ void cudaNextTimestep_cellState_substep1(SimulationData data)
{
    CellProcessor::updateCellState_substep1(data);
    SpawningPointProcessor::countTimestepsSinceSpawn(data);
}

__global__ void cudaNextTimestep_cellState_substep2(SimulationData data)
{
    CellProcessor::updateCellState_substep2(data);
}

__global__ void cudaNextTimestep_cellType_prepare_substep1(SimulationData data)
{
    CellProcessor::collectCellTypeOperations(data);
    CellProcessor::updateCellEvents(data);
    SensorProcessor::resetSensorDetections(data);
}

__global__ void cudaNextTimestep_cellType_generator(SimulationData data, SimulationStatistics statistics)
{
    GeneratorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_constructor_processSpawnedSeeds(SimulationData data)
{
    ConstructorProcessor::processSpawnedSeeds(data);
}

__global__ void cudaNextTimestep_constructor_mutate(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    // The mutation code takes the address of data, which would make every thread copy the whole parameter struct to its stack
    alignas(SimulationData) __shared__ unsigned char sharedDataBuffer[sizeof(SimulationData)];
    auto& sharedData = *reinterpret_cast<SimulationData*>(sharedDataBuffer);
    if (0 == threadIdx.x) {
        sharedData = data;
    }
    __syncthreads();

    ConstructorProcessor::checkReadyAndMutate(sharedData, statistics, isPreview);
}

#ifdef USE_WEBGPU
namespace
{
    template <typename MutationFunc>
    __device__ __inline__ void executeForEachGenomeMutation(SimulationData& data, MutationFunc const& mutationFunc)
    {
        auto partition = calcSystemThreadPartition(data.genomeMutations.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto& mutation = data.genomeMutations.at(index);
            auto accumulatedMutations = mutation.accumulatedMutations;
            mutationFunc(data, mutation.genome, accumulatedMutations);
            mutation.accumulatedMutations = accumulatedMutations;
        }
    }
}

__global__ void cudaNextTimestep_constructor_mutateNodes(SimulationData data)
{
    executeForEachGenomeMutation(data, MutationProcessor::applyNodeMutations);
}

__global__ void cudaNextTimestep_constructor_mutateNumNodes(SimulationData data)
{
    executeForEachGenomeMutation(data, MutationProcessor::applyNumNodesMutations);
}

__global__ void cudaNextTimestep_constructor_mutateNodeSections(SimulationData data)
{
    executeForEachGenomeMutation(data, MutationProcessor::applyNodeSectionMutations);
}

__global__ void cudaNextTimestep_constructor_mutateRepetitions(SimulationData data)
{
    executeForEachGenomeMutation(data, MutationProcessor::applyRepetitionMutations);
}

__global__ void cudaNextTimestep_constructor_mutateGenes(SimulationData data)
{
    executeForEachGenomeMutation(data, MutationProcessor::applyGeneMutations);
}

__global__ void cudaNextTimestep_constructor_finishMutations(SimulationData data, SimulationStatistics statistics)
{
    auto partition = calcSystemThreadPartition(data.genomeMutations.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& mutation = data.genomeMutations.at(index);
        MutationProcessor::updateAccumulatedMutationsAndLineageId(data, statistics, mutation.creature, mutation.genome, mutation.accumulatedMutations);
        ConstructorProcessor::adoptMutatedGenome(data, mutation.creature, mutation.genome);
    }
}
#endif

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_constructor_startBranches(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    ConstructorProcessor::construct<ConstructorProcessor::ConstructionStep::StartBranches>(data, statistics, isPreview);
}

__global__ void cudaNextTimestep_constructor_continueBranches(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    ConstructorProcessor::construct<ConstructorProcessor::ConstructionStep::ContinueBranches>(data, statistics, isPreview);
}
#else
__global__ void cudaNextTimestep_constructor_construct(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    ConstructorProcessor::construct(data, statistics, isPreview);
}
#endif

__global__ void cudaNextTimestep_constructor_countConstructorsNeedingEnergy(SimulationData data)
{
    ConstructorProcessor::countConstructorsNeedingEnergy(data);
}

__global__ void cudaNextTimestep_constructor_prepareExternalEnergyInflow(SimulationData data)
{
    auto totalEnergyNeeded = 0.0;
    for (int color = 0; color < MAX_COLORS; ++color) {
        totalEnergyNeeded += data.numConstructorsNeedingEnergyByColor[color] * cudaSimulationParameters.externalEnergyInflowForConstructor.value[color];
        totalEnergyNeeded += data.numSpawnedSeedsNeedingEnergyByColor[color] * cudaSimulationParameters.externalEnergyInflowForSpawningPoints.value[color];
    }
    auto externalEnergy = *data.externalEnergy;
    auto factor = 0.0;
    if (totalEnergyNeeded > 0.0 && externalEnergy > 0.0) {
        factor = externalEnergy == Infinity<float>::value ? 1.0 : min(1.0, externalEnergy / totalEnergyNeeded);
    }
    for (int color = 0; color < MAX_COLORS; ++color) {
        data.externalEnergyInflowPerConstructorByColor[color] = toFloat(cudaSimulationParameters.externalEnergyInflowForConstructor.value[color] * factor);
        data.externalEnergyInflowPerSpawnedSeedByColor[color] = toFloat(cudaSimulationParameters.externalEnergyInflowForSpawningPoints.value[color] * factor);
    }
    if (factor > 0.0 && externalEnergy != Infinity<float>::value) {
        *data.externalEnergy = max(0.0, externalEnergy - totalEnergyNeeded);
    }
}

__global__ void cudaNextTimestep_constructor_provideExternalEnergy(SimulationData data)
{
    ConstructorProcessor::provideExternalEnergy(data);
}

__global__ void cudaNextTimestep_geneGraph_voidNodesUnreachableFromLastNode(SimulationData data)
{
    auto const partition = calcBlockPartition(data.mutatedGenomes.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::voidNodesUnreachableFromLastNode(data, data.mutatedGenomes.at(i));
    }
}

__global__ void cudaNextTimestep_geneGraph_removeCyclesNotThroughRoot(SimulationData data)
{
    auto const partition = calcBlockPartition(data.mutatedGenomes.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::removeCyclesNotThroughRoot(data, data.mutatedGenomes.at(i));
    }
}

__global__ void cudaNextTimestep_geneGraph_removeUnreachableGenesFromRoot(SimulationData data)
{
    auto const partition = calcBlockPartition(data.mutatedGenomes.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::removeUnreachableGenesFromRoot(data, data.mutatedGenomes.at(i));
    }
}

__global__ void cudaNextTimestep_geneGraph_limitGenesWithSeparation(SimulationData data)
{
    auto const partition = calcBlockPartition(data.mutatedGenomes.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::limitGenesWithSeparation(data, data.mutatedGenomes.at(i));
    }
}

__global__ void cudaNextTimestep_geneGraph_updateTransitiveNumCells(SimulationData data)
{
    if (threadIdx.x != 0) {
        return;
    }
    auto const partition = calcBlockPartition(data.mutatedGenomes.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::updateTransitiveNumCells(data, data.mutatedGenomes.at(i));
    }
}

__global__ void cudaNextTimestep_cellType_injector(SimulationData data, SimulationStatistics statistics)
{
    InjectorProcessor::process(data, statistics);
}

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_cellType_attacker_findTargets(SimulationData data)
{
    AttackerProcessor::findTargets(data);
}
#endif

__global__ void cudaNextTimestep_cellType_attacker(SimulationData data, SimulationStatistics statistics)
{
    AttackerProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_depot(SimulationData data, SimulationStatistics statistics)
{
    DepotProcessor::process(data, statistics);
}

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_cellType_muscle_bending(SimulationData data, SimulationStatistics statistics)
{
    MuscleProcessor::process<true, false>(data, statistics);
}

__global__ void cudaNextTimestep_cellType_muscle_movement(SimulationData data, SimulationStatistics statistics)
{
    MuscleProcessor::process<false, true>(data, statistics);
}
#else
__global__ void cudaNextTimestep_cellType_muscle(SimulationData data, SimulationStatistics statistics)
{
    MuscleProcessor::process(data, statistics);
}
#endif

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_cellType_sensor_prepareScan(SimulationData data)
{
    SensorProcessor::prepareScan_oneThread(data);
}

__global__ void cudaNextTimestep_cellType_sensor_scan(SimulationData data)
{
    SensorProcessor::scan_system(data);
}

__global__ void cudaNextTimestep_cellType_sensor_publish(SimulationData data)
{
    SensorProcessor::publish_system(data);
}
#else
__global__ void cudaNextTimestep_cellType_sensor(SimulationData data)
{
    SensorProcessor::process(data);
}
#endif

__global__ void cudaNextTimestep_cellType_sensor_registerDetections(SimulationData data)
{
    SensorProcessor::registerDetections(data);
}

__global__ void cudaNextTimestep_cellType_reconnector(SimulationData data, SimulationStatistics statistics)
{
    ReconnectorProcessor::process(data, statistics);
}

#ifdef USE_WEBGPU
__global__ void cudaNextTimestep_cellType_detonator_updateStates(SimulationData data)
{
    DetonatorProcessor::updateStates(data);
}

__global__ void cudaNextTimestep_cellType_detonator_executeActions(SimulationData data)
{
    DetonatorProcessor::executeActions(data);
}
#else
__global__ void cudaNextTimestep_cellType_detonator(SimulationData data, SimulationStatistics statistics)
{
    DetonatorProcessor::process(data, statistics);
}
#endif

__global__ void cudaNextTimestep_cellType_digestor(SimulationData data, SimulationStatistics statistics)
{
    DigestorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_memory(SimulationData data, SimulationStatistics statistics)
{
    MemoryProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_communicator(SimulationData data, SimulationStatistics statistics)
{
    CommunicatorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_void(SimulationData data, SimulationStatistics statistics)
{
    VoidProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_physics_applyInnerFriction(SimulationData data)
{
    ObjectProcessor::applyInnerFriction(data);
}

__global__ void cudaNextTimestep_physics_applyFriction(SimulationData data, bool isPreview)
{
    ObjectProcessor::applyFriction(data);
    CellProcessor::decay(data, isPreview);
}

__global__ void cudaNextTimestep_structuralOperations_substep1(SimulationData data)
{
    ObjectConnectionProcessor::processAddOperations(data);
    ObjectConnectionProcessor::processDeleteConnectionObjectOperations_prepare(data);
}

__global__ void cudaNextTimestep_structuralOperations_substep2(SimulationData data)
{
    ObjectConnectionProcessor::processDeleteConnectionObjectOperations_step1(data);
}

__global__ void cudaNextTimestep_structuralOperations_substep3(SimulationData data)
{
    ObjectConnectionProcessor::processDeleteConnectionObjectOperations_step2(data);
}

__global__ void cudaNextTimestep_structuralOperations_substep4(SimulationData data)
{
    ObjectConnectionProcessor::processDeleteObjectOperations(data);
}

__global__ void cudaNextTimestep_structuralOperations_substep5(SimulationData data)
{
    EnergyProcessor::transformIntoFreeCells(data);
}

namespace
{
    __device__ __inline__ bool isExternalEnergyPresent(SimulationData const& data)
    {
        if (*data.externalEnergyParameter > 0 || data.entities.spawningPoints.getNumEntries() > 0) {
            return true;
        }
        for (int i = 0; i < MAX_COLORS; ++i) {
            if (cudaSimulationParameters.externalEnergyBackflowFactor.value[i] > 0) {
                return true;
            }
        }
        return false;
    }
}

__global__ void cudaNextTimestep_finish(SimulationData data, TimestepResult* result)
{
    data.entities.energies.swapContent(data.tempEntities.energies);
    data.entities.objects.swapContent(data.tempEntities.objects);
    ++(*data.timestep);

    // Energy returned to an unused pool is lost
    if (isExternalEnergyPresent(data)) {
        *data.externalEnergyParameter = toFloat(*data.externalEnergy);
    }

    result->numObjects = data.entities.objects.getNumEntries();
    result->objectCapacity = data.entities.objects.getCapacity();
    result->numEnergyParticles = data.entities.energies.getNumEntries();
    result->energyParticleCapacity = data.entities.energies.getCapacity();
    result->heapSize = data.entities.heap.getNumEntries();
    result->heapCapacity = data.entities.heap.getCapacity();
    result->externalEnergy = *data.externalEnergyParameter;
}

__global__ void cudaInitClusterData(SimulationData data)
{
    ClusterProcessor::initClusterData(data);
}

__global__ void cudaFindClusterIteration(SimulationData data)
{
    ClusterProcessor::findClusterIteration(data);
}

__global__ void cudaFindClusterBoundaries(SimulationData data)
{
    ClusterProcessor::findClusterBoundaries(data);
}

__global__ void cudaAccumulateClusterPosAndVel(SimulationData data)
{
    ClusterProcessor::accumulateClusterPosAndVel(data);
}

__global__ void cudaAccumulateClusterAngularProp(SimulationData data)
{
    ClusterProcessor::accumulateClusterAngularProp(data);
}

__global__ void cudaApplyClusterData(SimulationData data)
{
    ClusterProcessor::applyClusterData(data);
}

__global__ void cudaResetDensity(SimulationData data)
{
    ObjectProcessor::resetDensity(data);
}

__global__ void cudaSelectGenomesForUptakeBySpawningPoints(SimulationData data)
{
    SpawningPointProcessor::selectGenomesForUptake(data);
}

__global__ void cudaTakeUpGenomesBySpawningPoints(SimulationData data)
{
    SpawningPointProcessor::takeUpGenomes(data);
}
