#include "ConstantMemory.cuh"
#include "GarbageCollectorKernels.cuh"

void SimulationData::init(int2 const& worldSize, uint64_t timestep_)
{
    entities.init();
    tempEntities.init();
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

    structuralOperations.init();
    for (int i = 0; i < CellType_Count; ++i) {
        cellTypeOperations[i].init();
    }
    mutatedGenomes.init();
    energyParticlesNearSolids.init();
#ifdef USE_WEBGPU
    energyFlows.init();
    energyParticlesWithContact.init();
    attackerTargets.init();
    genomeMutations.init();
    sensorScanResults.init();
#endif
}

namespace
{
    void calcArraySizes(uint64_t& cellArraySizeResult, uint64_t& particleArraySizeResult, uint64_t desiredCellArraySize, uint64_t desiredParticleArraySize)
    {
        auto max = std::max(desiredCellArraySize, desiredParticleArraySize);
        cellArraySizeResult = desiredCellArraySize * 7 / 10 + max * 3 / 10;
        particleArraySizeResult = desiredParticleArraySize * 7 / 10 + max * 3 / 10;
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

void SimulationData::setTempCapacities(ArraySizesForGpuEntities const& capacities)
{
    tempEntities.objects.resize(capacities.objectArray);
    tempEntities.energies.resize(capacities.energyArray);
    tempEntities.spawningPoints.resize(capacities.spawningPointArray);
    tempEntities.heap.resize(capacities.heap);
}

void SimulationData::resizeTempObjects(ArraySizesForGpuEntities const& size, bool memoryExhausted)
{
    uint64_t cellArraySizeResult, particleArraySizeResult;
    calcArraySizes(cellArraySizeResult, particleArraySizeResult, size.objectArray, size.energyArray);

    resizeTargetIntern(entities.objects, tempEntities.objects, cellArraySizeResult, memoryExhausted);
    resizeTargetIntern(entities.energies, tempEntities.energies, particleArraySizeResult, memoryExhausted);
    resizeTargetIntern(entities.spawningPoints, tempEntities.spawningPoints, size.spawningPointArray, memoryExhausted);
    resizeTargetIntern(entities.heap, tempEntities.heap, size.heap, memoryExhausted);
}

void SimulationData::resizeObjectsAndTempObjects(ArraySizesForGpuEntities const& size)
{
    uint64_t cellArraySizeResult, particleArraySizeResult;
    calcArraySizes(cellArraySizeResult, particleArraySizeResult, size.objectArray, size.energyArray);

    entities.objects.resize(cellArraySizeResult);
    entities.energies.resize(particleArraySizeResult);
    entities.spawningPoints.resize(size.spawningPointArray);
    entities.heap.resize(size.heap);
    tempEntities.objects.resize(cellArraySizeResult);
    tempEntities.energies.resize(particleArraySizeResult);
    tempEntities.spawningPoints.resize(size.spawningPointArray);
    tempEntities.heap.resize(size.heap);

    resizeAuxiliaryData();
}

void SimulationData::resizeObjectsByMatchingTempObjects()
{
    entities.objects.resize(tempEntities.objects.getCapacity_host());
    entities.energies.resize(tempEntities.energies.getCapacity_host());
    entities.spawningPoints.resize(tempEntities.spawningPoints.getCapacity_host());
    entities.heap.resize(tempEntities.heap.getCapacity_host());

    resizeAuxiliaryData();
}

bool SimulationData::isEmpty()
{
    return 0 == entities.heap.getNumEntries_host();
}

void SimulationData::free()
{
    entities.free();
    tempEntities.free();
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

    structuralOperations.free();
    for (int i = 0; i < CellType_Count; ++i) {
        cellTypeOperations[i].free();
    }
    mutatedGenomes.free();
    energyParticlesNearSolids.free();
#ifdef USE_WEBGPU
    energyFlows.free();
    energyParticlesWithContact.free();
    attackerTargets.free();
    genomeMutations.free();
    sensorScanResults.free();
#endif
}

void SimulationData::resizeAuxiliaryData()
{
    auto estimatedMaxActiveCells = entities.objects.getCapacity_host();
    objectGrid.resize(estimatedMaxActiveCells);
#ifdef USE_WEBGPU
    energyFlows.resize(estimatedMaxActiveCells);
#endif
    auto estimatedMaxActiveParticles = entities.energies.getCapacity_host();
    energyParticleGrid.resize(estimatedMaxActiveParticles);

    auto upperBoundDynamicMemory =
        (sizeof(StructuralOperation) + sizeof(CellTypeOperation) * CellType_Count + sizeof(Genome*) + 200) * (estimatedMaxActiveCells + 1000)  // Heuristics
        + sizeof(int) * estimatedMaxActiveParticles + GpuMemoryAlignmentBytes;  // For energyParticlesNearSolids
#ifdef USE_WEBGPU
    upperBoundDynamicMemory += sizeof(int) * estimatedMaxActiveParticles + GpuMemoryAlignmentBytes;  // For energyParticlesWithContact
#endif
    processMemory.resize(upperBoundDynamicMemory);
}

template <typename Entity>
void SimulationData::resizeTargetIntern(Array<Entity> const& sourceArray, Array<Entity>& targetArray, uint64_t additionalEntities, bool memoryExhausted)
{
    if (sourceArray.shouldResize_host(additionalEntities, memoryExhausted)) {
#ifdef USE_WEBGPU
        auto currentSize = sourceArray.getNumEntries_host();
#else
        auto currentSize = memoryExhausted ? sourceArray.getNumEntries_host() : sourceArray.getCapacity_host();
#endif
        targetArray.resize(ArrayCapacityHelper::calcCapacity<Entity>(currentSize + additionalEntities, memoryExhausted));
    }
}
