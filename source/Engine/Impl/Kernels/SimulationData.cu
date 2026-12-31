#include "ConstantMemory.cuh"
#include "HeapCompactor.cuh"

void SimulationData::init(int2 const& worldSize, uint64_t timestep_)
{
    entities.init();
    preprocessedSimulationData.init(worldSize);
    world.init(worldSize);
    objectGrid.init(worldSize);
    energyParticleGrid.init(worldSize);
    solidGrid.init(worldSize);

    CudaMemoryManager::getInstance().acquireMemory<double>(1, externalEnergy);
    CudaMemoryManager::getInstance().acquireMemory<float>(1, externalEnergyParameter);
    CudaMemoryManager::getInstance().acquireMemory<uint32_t>(MAX_COLORS, numConstructorsNeedingEnergyByColor);
    CudaMemoryManager::getInstance().acquireNonAtomicMemory<float>(MAX_COLORS, externalEnergyInflowPerConstructorByColor);
    CudaMemoryManager::getInstance().acquireMemory<uint32_t>(MAX_COLORS, numSpawnedSeedsNeedingEnergyByColor);
    CudaMemoryManager::getInstance().acquireNonAtomicMemory<float>(MAX_COLORS, externalEnergyInflowPerSpawnedSeedByColor);
    CudaMemoryManager::getInstance().acquireNonAtomicMemory<uint64_t>(1, timestep);
    copyToDevice(timestep, &timestep_);
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(externalEnergy, 0, sizeof(double)));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(externalEnergyParameter, 0, sizeof(float)));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(numConstructorsNeedingEnergyByColor, 0, sizeof(uint32_t) * MAX_COLORS));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(externalEnergyInflowPerConstructorByColor, 0, sizeof(float) * MAX_COLORS));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(numSpawnedSeedsNeedingEnergyByColor, 0, sizeof(uint32_t) * MAX_COLORS));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(externalEnergyInflowPerSpawnedSeedByColor, 0, sizeof(float) * MAX_COLORS));

    processMemory.init();
    primaryNumberGen.init(1 << 25);    // Array size for random numbers (~ 134 MB)
    secondaryNumberGen.init(1 << 20);  // Array size for random numbers (~ 4 MB)

    forces.init();
    previousForces.init();
    structuralOperations.init();
    objectsWithConnectionsToDelete.init();
    changingCells.init();
    rigidSolids.init();
    for (int i = 0; i < CellType_Count; ++i) {
        cellTypeOperations[i].init();
    }
    energyFlows.init();
    energyParticlesNearSolids.init();
    energyParticlesWithContact.init();
    genomeMutations.init();
    sensorScanResults.init();
    sensorDetections.init();
    firstSensorDetections.init();
    attackerTargets.init();
    firstAttackerTargets.init();
    softContacts.init();
    remainingObjects.init();
    remainingEnergies.init();
    remainingSpawningPoints.init();
}

namespace
{
    void calcArraySizes(uint64_t& cellArraySizeResult, uint64_t& particleArraySizeResult, uint64_t desiredCellArraySize, uint64_t desiredParticleArraySize)
    {
        auto max = std::max(desiredCellArraySize, desiredParticleArraySize);
        cellArraySizeResult = desiredCellArraySize * 7 / 10 + max * 3 / 10;
        particleArraySizeResult = desiredParticleArraySize * 7 / 10 + max * 3 / 10;
    }

    template <typename Entity>
    uint64_t calcEnlargedCapacity(Array<Entity> const& array, uint64_t additionalEntities, bool memoryExhausted)
    {
        auto capacity = array.getCapacity_host();
        if (!array.shouldResize_host(additionalEntities, memoryExhausted)) {
            return capacity;
        }
        auto currentSize = ArrayCapacityHelper::getSizeToEnlarge(array.getNumEntries_host(), capacity, memoryExhausted);
        return ArrayCapacityHelper::calcCapacity<Entity>(currentSize + additionalEntities, memoryExhausted);
    }
}

bool SimulationData::shouldResize(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted)
{
    uint64_t cellArraySizeResult, particleArraySizeResult;
    calcArraySizes(cellArraySizeResult, particleArraySizeResult, sizeDelta.objectArray, sizeDelta.energyArray);
    // Spawning points are only added by the host, so their array cannot fill up without a size delta
    return entities.objects.shouldResize_host(cellArraySizeResult, memoryExhausted)
        || entities.energies.shouldResize_host(particleArraySizeResult, memoryExhausted)
        || (sizeDelta.spawningPointArray > 0 && entities.spawningPoints.shouldResize_host(sizeDelta.spawningPointArray, memoryExhausted))
        || entities.heap.shouldResize_host(sizeDelta.heap, memoryExhausted);
}

ArraySizesForGpuEntities SimulationData::getNumEntries() const
{
    return {
        .objectArray = entities.objects.getNumEntries_host(),
        .energyArray = entities.energies.getNumEntries_host(),
        .heap = entities.heap.getNumEntries_host(),
        .spawningPointArray = entities.spawningPoints.getNumEntries_host()};
}

ArraySizesForGpuEntities SimulationData::getCapacities() const
{
    return {
        .objectArray = entities.objects.getCapacity_host(),
        .energyArray = entities.energies.getCapacity_host(),
        .heap = entities.heap.getCapacity_host(),
        .spawningPointArray = entities.spawningPoints.getCapacity_host()};
}

ArraySizesForGpuEntities SimulationData::calcEnlargedCapacities(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted) const
{
    uint64_t cellArraySizeResult, particleArraySizeResult;
    calcArraySizes(cellArraySizeResult, particleArraySizeResult, sizeDelta.objectArray, sizeDelta.energyArray);

    return {
        .objectArray = calcEnlargedCapacity(entities.objects, cellArraySizeResult, memoryExhausted),
        .energyArray = calcEnlargedCapacity(entities.energies, particleArraySizeResult, memoryExhausted),
        .heap = calcEnlargedCapacity(entities.heap, sizeDelta.heap, memoryExhausted),
        .spawningPointArray = calcEnlargedCapacity(entities.spawningPoints, sizeDelta.spawningPointArray, memoryExhausted)};
}

void SimulationData::resizeEmptyArrays(ArraySizesForGpuEntities const& size)
{
    uint64_t cellArraySizeResult, particleArraySizeResult;
    calcArraySizes(cellArraySizeResult, particleArraySizeResult, size.objectArray, size.energyArray);

    entities.objects.resize(cellArraySizeResult);
    entities.energies.resize(particleArraySizeResult);
    entities.spawningPoints.resize(size.spawningPointArray);
    entities.heap.resize(size.heap);

    resizeAuxiliaryData();
}

void SimulationData::free()
{
    entities.free();
    preprocessedSimulationData.free();
    objectGrid.free();
    energyParticleGrid.free();
    solidGrid.free();
    primaryNumberGen.free();
    secondaryNumberGen.free();
    processMemory.free();
    CudaMemoryManager::getInstance().freeMemory(externalEnergy);
    CudaMemoryManager::getInstance().freeMemory(externalEnergyParameter);
    CudaMemoryManager::getInstance().freeMemory(numConstructorsNeedingEnergyByColor);
    CudaMemoryManager::getInstance().freeMemory(externalEnergyInflowPerConstructorByColor);
    CudaMemoryManager::getInstance().freeMemory(numSpawnedSeedsNeedingEnergyByColor);
    CudaMemoryManager::getInstance().freeMemory(externalEnergyInflowPerSpawnedSeedByColor);
    CudaMemoryManager::getInstance().freeMemory(timestep);

    forces.free();
    previousForces.free();
    structuralOperations.free();
    objectsWithConnectionsToDelete.free();
    changingCells.free();
    rigidSolids.free();
    for (int i = 0; i < CellType_Count; ++i) {
        cellTypeOperations[i].free();
    }
    energyFlows.free();
    energyParticlesNearSolids.free();
    energyParticlesWithContact.free();
    genomeMutations.free();
    sensorScanResults.free();
    sensorDetections.free();
    firstSensorDetections.free();
    attackerTargets.free();
    firstAttackerTargets.free();
    softContacts.free();
    remainingObjects.free();
    remainingEnergies.free();
    remainingSpawningPoints.free();
}

void SimulationData::resizeAuxiliaryData()
{
    auto maxObjects = entities.objects.getCapacity_host();
    objectGrid.resize(maxObjects);
    forces.resize(maxObjects);
    previousForces.resize(maxObjects);
    energyFlows.resize(maxObjects);
    auto maxEnergyParticles = entities.energies.getCapacity_host();
    energyParticleGrid.resize(maxEnergyParticles);

    auto constexpr NumSubArrays = CellType_Count + 12;
    uint64_t requiredSizeForOperations = sizeof(StructuralOperation) * calcMaxStructuralOperations(maxObjects)
        + sizeof(Object*) * 3 * maxObjects  // For objectsWithConnectionsToDelete, changingCells and rigidSolids
        + sizeof(CellTypeOperation) * CellType_Count * maxObjects
        + sizeof(int) * 2 * maxEnergyParticles  // For energyParticlesNearSolids and energyParticlesWithContact
        + sizeof(GenomeMutation) * maxObjects + sizeof(uint64_t) * calcMaxSensorScanResults(maxObjects)
        + (sizeof(SensorDetection) + sizeof(int)) * calcMaxSensorDetections(maxObjects)  // For sensorDetections and firstSensorDetections
        + sizeof(AttackerTarget) * calcMaxAttackerTargets(maxObjects) + sizeof(int) * calcMaxFirstAttackerTargets(maxObjects)
        + GpuMemoryAlignmentBytes * NumSubArrays + 1;

    auto constexpr NumPointerArrays = 3;
    auto maxPointers = maxObjects + maxEnergyParticles + entities.spawningPoints.getCapacity_host();
    uint64_t requiredSizeForPointers = sizeof(void*) * maxPointers + GpuMemoryAlignmentBytes * NumPointerArrays + 1;

    auto requiredSizeForHeap = HeapCompactor::calcRequiredProcessMemory(entities.heap.getCapacity_host());
    processMemory.resize(std::max({requiredSizeForOperations, requiredSizeForPointers, requiredSizeForHeap}));
}
