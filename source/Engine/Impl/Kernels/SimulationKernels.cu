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
#include "PointerArrayCompactor.cuh"
#include "ReconnectorProcessor.cuh"
#include "RigidBodyProcessor.cuh"
#include "SensorProcessor.cuh"
#include "SimulationKernels.cuh"
#include "SpawningPointProcessor.cuh"
#include "VoidProcessor.cuh"

namespace
{
    template <typename ExecFunc>
    __device__ __inline__ void executeForEachTemporaryArray(SimulationData& data, ExecFunc const& execFunc)
    {
        auto numObjects = toInt(data.entities.objects.getNumEntries());
        auto numEnergyParticles = toInt(data.entities.energies.getNumEntries());
        execFunc(data.structuralOperations, SimulationData::calcMaxStructuralOperations(numObjects));
        execFunc(data.objectsWithConnectionsToDelete, toInt(data.entities.objects.getCapacity()));
        execFunc(data.changingCells, toInt(data.entities.objects.getCapacity()));
        execFunc(data.rigidSolids, numObjects);
        for (auto& cellTypeOperations : data.cellTypeOperations) {
            execFunc(cellTypeOperations, numObjects);
        }
        execFunc(data.energyParticlesNearSolids, numEnergyParticles);
        execFunc(data.energyParticlesWithContact, numEnergyParticles);
        execFunc(data.genomeMutations, numObjects);
        execFunc(data.sensorScanResults, SimulationData::calcMaxSensorScanResults(numObjects));
        execFunc(data.sensorDetections, SimulationData::calcMaxSensorDetections(numObjects));
        execFunc(data.firstSensorDetections, SimulationData::calcMaxSensorDetections(numObjects));
        execFunc(data.attackerTargets, SimulationData::calcMaxAttackerTargets(numObjects));
        execFunc(data.firstAttackerTargets, SimulationData::calcMaxFirstAttackerTargets(numObjects));
    }

    // One allocation for all arrays is faster than separate ones, which would have to wait for each other
    __device__ __inline__ void allocateTemporaryArrays_oneThread(SimulationData& data)
    {
        uint64_t numBytes = 0;
        executeForEachTemporaryArray(data, [&]<typename T>(UnmanagedArray<T> const&, int size) { numBytes += Heap::calcNumBytes<T>(size); });

        auto memory = data.processMemory.getRawSubArray(numBytes);
        executeForEachTemporaryArray(data, [&]<typename T>(UnmanagedArray<T> const& array, int size) {
            array.setMemory(reinterpret_cast<T*>(memory), size);
            memory += Heap::calcNumBytes<T>(size);
        });

        auto numSharedBytes = sizeof(AttackerTarget) * data.attackerTargets.getSize();
        data.softContacts.setMemory(reinterpret_cast<SoftContact*>(&data.attackerTargets.at(0)), toInt(numSharedBytes / sizeof(SoftContact)));
    }
}

__global__ void cudaNextTimestep_prepare(SimulationData data, bool isPreview)
{
    data.objectGrid.reset();
    data.energyParticleGrid.reset();
    PointerArrayCompactor::init_oneThread(data);

    allocateTemporaryArrays_oneThread(data);

    *data.externalEnergy = isPreview ? cudaSimulationParameters.externalEnergy.value : *data.externalEnergyParameter;
    for (int i = 0; i < MAX_COLORS; ++i) {
        data.numConstructorsNeedingEnergyByColor[i] = 0;
        data.externalEnergyInflowPerConstructorByColor[i] = 0.0f;
        data.numSpawnedSeedsNeedingEnergyByColor[i] = 0;
        data.externalEnergyInflowPerSpawnedSeedByColor[i] = 0.0f;
    }

    data.entities.saveNumEntries();

    EnergyProcessor::calcActiveSources_oneThread(data);
}

__global__ void cudaNextTimestep_physics_init(SimulationData data)
{
    ObjectProcessor::clearDensityGrid(data);
    ObjectProcessor::radiation(data);
}

__global__ void cudaNextTimestep_physics_fillGrids(SimulationData data)
{
    ObjectProcessor::fillGrids(data);
    EnergyProcessor::fillGrids(data);
}

__global__ void cudaNextTimestep_physics_calcFluidForces(SimulationData data)
{
    ObjectProcessor::calcFluidForces_reconnectCells_correctOverlap(data);
}

__global__ void cudaNextTimestep_physics_applyForces(SimulationData data)
{
    ObjectProcessor::checkAndApplyForces(data);

    EnergyProcessor::moveParticlesFarFromSolids(data);
}

__global__ void cudaNextTimestep_physics_moveEnergyParticlesNearSolids(SimulationData data)
{
    EnergyProcessor::moveParticlesNearSolids(data);
}

__global__ void cudaNextTimestep_physics_verletPositionUpdate(SimulationData data)
{
    ObjectProcessor::verletPositionUpdate(data);

    EnergyProcessor::splitHighEnergyParticles(data);
    SpawningPointProcessor::move(data);
}

__global__ void cudaNextTimestep_rigidBodies_collectObjects(SimulationData data)
{
    RigidBodyProcessor::collectObjects(data);
}

__global__ void cudaNextTimestep_rigidBodies_mergeConnectedObjects(SimulationData data)
{
    RigidBodyProcessor::mergeConnectedObjects(data);
}

__global__ void cudaNextTimestep_rigidBodies_countObjects(SimulationData data)
{
    RigidBodyProcessor::countObjects(data);
}

__global__ void cudaNextTimestep_rigidBodies_accumulateCenters(SimulationData data)
{
    RigidBodyProcessor::accumulateCenters(data);
}

__global__ void cudaNextTimestep_rigidBodies_accumulatePositions(SimulationData data)
{
    RigidBodyProcessor::accumulatePositions(data);
}

__global__ void cudaNextTimestep_rigidBodies_accumulateRotations(SimulationData data)
{
    RigidBodyProcessor::accumulateRotations(data);
}

__global__ void cudaNextTimestep_rigidBodies_calcMotions(SimulationData data)
{
    RigidBodyProcessor::calcMotions(data);
}

__global__ void cudaNextTimestep_rigidBodies_findContacts(SimulationData data)
{
    RigidBodyProcessor::findContacts(data);
}

__global__ void cudaNextTimestep_rigidBodies_activateContacts(SimulationData data)
{
    RigidBodyProcessor::activateContacts(data);
}

__global__ void cudaNextTimestep_rigidBodies_calcImpulses(SimulationData data)
{
    RigidBodyProcessor::calcImpulses(data);
}

__global__ void cudaNextTimestep_rigidBodies_applyImpulses(SimulationData data)
{
    RigidBodyProcessor::applyImpulses(data);
}

__global__ void cudaNextTimestep_rigidBodies_moveObjects(SimulationData data)
{
    RigidBodyProcessor::moveObjects(data);
}

__global__ void cudaNextTimestep_physics_calcDistanceForces(SimulationData data, bool tearOverstretchedConnections)
{
    ObjectProcessor::calcConnectionForces<false>(data, tearOverstretchedConnections);
}

__global__ void cudaNextTimestep_physics_calcDistanceAndAngularForces(SimulationData data, bool tearOverstretchedConnections)
{
    ObjectProcessor::calcConnectionForces<true>(data, tearOverstretchedConnections);
}

__global__ void cudaNextTimestep_physics_verletVelocityUpdate(SimulationData data)
{
    ObjectProcessor::verletVelocityUpdate(data);

    CellProcessor::calcEnergyFlow(data);
}

__global__ void cudaNextTimestep_signal_calcSignal(SimulationData data, SimulationStatistics statistics)
{
    NeuronProcessor::calcSignal(data, statistics);
}

__global__ void cudaNextTimestep_signal_setSignal(SimulationData data)
{
    NeuronProcessor::setSignal(data);
}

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

    EnergyProcessor::mergeOrAbsorbParticlesWithContact(data);
}

__global__ void cudaNextTimestep_cellType_prepare_substep1(SimulationData data)
{
    CellProcessor::collectCellTypeOperations(data);
    CellProcessor::updateCellEvents(data);
    SensorDetectionHelper::clear(data);
}

__global__ void cudaNextTimestep_cellType_generator(SimulationData data, SimulationStatistics statistics)
{
    GeneratorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_constructor_processSpawnedSeeds(SimulationData data)
{
    ConstructorProcessor::processSpawnedSeeds(data);
}

__global__ void cudaNextTimestep_constructor_prepare(SimulationData data, bool isPreview)
{
    ConstructorProcessor::checkReadyAndPrepareMutations(data, isPreview);
}

namespace
{
    // One thread block per genome so that the whole block is available for its mutation
    template <auto MutationFunc>
    __device__ __inline__ void executeForEachGenomeMutation(SimulationData const& data)
    {
        CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

        // The mutation code takes the address of data, which would make every thread copy the whole parameter struct to its stack
        alignas(SimulationData) __shared__ unsigned char sharedDataBuffer[sizeof(SimulationData)];
        auto& sharedData = *reinterpret_cast<SimulationData*>(sharedDataBuffer);
        if (0 == threadIdx.x) {
            sharedData = data;
        }
        __syncthreads();

        __shared__ float accumulatedMutations;
        auto partition = calcBlockPartition(data.genomeMutations.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
            auto& mutation = sharedData.genomeMutations.at(index);
            if (0 == threadIdx.x) {
                accumulatedMutations = mutation.accumulatedMutations;
            }
            __syncthreads();

            MutationFunc(sharedData, mutation.genome, accumulatedMutations);
            __syncthreads();

            if (0 == threadIdx.x) {
                mutation.accumulatedMutations = accumulatedMutations;
            }
            __syncthreads();
        }
    }
}

__global__ void cudaNextTimestep_constructor_mutateNodes(SimulationData data)
{
    executeForEachGenomeMutation<MutationProcessor::applyNodeMutations>(data);
}

__global__ void cudaNextTimestep_constructor_mutateNumNodes(SimulationData data)
{
    executeForEachGenomeMutation<MutationProcessor::applyNumNodesMutations>(data);
}

__global__ void cudaNextTimestep_constructor_mutateNodeSections(SimulationData data)
{
    executeForEachGenomeMutation<MutationProcessor::applyNodeSectionMutations>(data);
}

__global__ void cudaNextTimestep_constructor_mutateRepetitions(SimulationData data)
{
    executeForEachGenomeMutation<MutationProcessor::applyRepetitionMutations>(data);
}

__global__ void cudaNextTimestep_constructor_mutateGenes(SimulationData data, SimulationStatistics statistics)
{
    executeForEachGenomeMutation<MutationProcessor::applyGeneMutations>(data);

    if (0 == threadIdx.x) {
        auto partition = calcBlockPartition(data.genomeMutations.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
            MutationProcessor::adoptMutatedGenome(data, statistics, data.genomeMutations.at(index));
        }
    }
}

__global__ void cudaNextTimestep_constructor_startBranches(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    ConstructorProcessor::construct<ConstructorProcessor::ConstructionStep::StartBranches>(data, statistics, isPreview);
}

__global__ void cudaNextTimestep_constructor_continueBranches(SimulationData data, SimulationStatistics statistics, bool isPreview)
{
    ConstructorProcessor::construct<ConstructorProcessor::ConstructionStep::ContinueBranches>(data, statistics, isPreview);
}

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
    auto const partition = calcBlockPartition(data.genomeMutations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::voidNodesUnreachableFromLastNode(data, data.genomeMutations.at(i).genome);
    }
}

__global__ void cudaNextTimestep_geneGraph_removeCyclesNotThroughRoot(SimulationData data)
{
    auto const partition = calcBlockPartition(data.genomeMutations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::removeCyclesNotThroughRoot(data, data.genomeMutations.at(i).genome);
    }
}

__global__ void cudaNextTimestep_geneGraph_removeUnreachableGenesFromRoot(SimulationData data)
{
    auto const partition = calcBlockPartition(data.genomeMutations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::removeUnreachableGenesFromRoot(data, data.genomeMutations.at(i).genome);
    }
}

__global__ void cudaNextTimestep_geneGraph_limitGenesWithSeparation(SimulationData data)
{
    auto const partition = calcBlockPartition(data.genomeMutations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::limitGenesWithSeparation(data, data.genomeMutations.at(i).genome);
    }
}

__global__ void cudaNextTimestep_geneGraph_updateTransitiveNumCells(SimulationData data)
{
    if (threadIdx.x != 0) {
        return;
    }
    auto const partition = calcBlockPartition(data.genomeMutations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        GeneGraphProcessor::updateTransitiveNumCells(data, data.genomeMutations.at(i).genome);
    }
}

__global__ void cudaNextTimestep_cellType_injector(SimulationData data, SimulationStatistics statistics)
{
    InjectorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_attacker_findTargets(SimulationData data)
{
    AttackerProcessor::findTargets(data);
}

__global__ void cudaNextTimestep_cellType_attacker_excludeHiddenTargets(SimulationData data)
{
    AttackerProcessor::excludeHiddenTargets(data);
}

__global__ void cudaNextTimestep_cellType_attacker(SimulationData data, SimulationStatistics statistics)
{
    AttackerProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_depot(SimulationData data, SimulationStatistics statistics)
{
    DepotProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_muscle_bending(SimulationData data, SimulationStatistics statistics)
{
    MuscleProcessor::process<true>(data, statistics);
}

__global__ void cudaNextTimestep_cellType_muscle_movement(SimulationData data, SimulationStatistics statistics)
{
    MuscleProcessor::process<false>(data, statistics);
}

__global__ void cudaNextTimestep_cellType_sensor_scan(SimulationData data)
{
    SensorProcessor::scan(data);
}

__global__ void cudaNextTimestep_cellType_sensor_publish(SimulationData data)
{
    SensorProcessor::publishAndRegisterDetections(data);
}

__global__ void cudaNextTimestep_cellType_reconnector(SimulationData data, SimulationStatistics statistics)
{
    ReconnectorProcessor::process(data, statistics);
}

__global__ void cudaNextTimestep_cellType_detonator_updateStates(SimulationData data)
{
    DetonatorProcessor::updateStates(data);
}

__global__ void cudaNextTimestep_cellType_detonator_propagateExplosions(SimulationData data)
{
    DetonatorProcessor::propagateExplosions(data);
}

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
    PointerArrayCompactor::adoptNumRemainingEntities_oneThread(data);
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
