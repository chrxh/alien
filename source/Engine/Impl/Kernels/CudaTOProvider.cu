#include "Base.cuh"
#include "CudaMemoryManager.cuh"
#include "CudaTOProvider.cuh"

_CudaTOProvider::_CudaTOProvider() {}

_CudaTOProvider::~_CudaTOProvider() noexcept
{
    try {
        release();
    } catch (...) {
    }
}

namespace
{
    template <typename T>
    void checkAndExtendCapacity(T*& array, uint64_t& actualSize, uint64_t& actualCapacity, uint64_t requiredCapacity)
    {
        if (actualCapacity < requiredCapacity) {
            CudaMemoryManager::getInstance().freeMemory(array);
            actualCapacity = 0;
            CudaMemoryManager::getInstance().acquireMemory(requiredCapacity, array);
            actualCapacity = requiredCapacity;
            setValueToDevice(&actualSize, static_cast<uint64_t>(0));
        }
    };
}

TOs _CudaTOProvider::provideDataTO(ArraySizesForTOs const& requiredCapacity)
{
    try {
        extendCapacities(requiredCapacity);
        return _to.value();
    } catch (MemoryAllocationException const&) {
        release();
    }

    // The previous arrays may have been larger than necessary
    try {
        extendCapacities(requiredCapacity);
        return _to.value();
    } catch (MemoryAllocationException const&) {
        release();
        throw;
    }
}

void _CudaTOProvider::extendCapacities(ArraySizesForTOs const& requiredCapacity)
{
    if (!_to.has_value()) {
        TOs result;
        CudaMemoryManager::getInstance().acquireMemory(1, result.numObjects);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numEnergyParticles);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numSpawningPoints);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numCreatures);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numGenomes);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numGenes);
        CudaMemoryManager::getInstance().acquireMemory(1, result.numNodes);
        CudaMemoryManager::getInstance().acquireMemory(1, result.heapSize);
        setValueToDevice(result.numObjects, static_cast<uint64_t>(0));
        setValueToDevice(result.numEnergyParticles, static_cast<uint64_t>(0));
        setValueToDevice(result.numSpawningPoints, static_cast<uint64_t>(0));
        setValueToDevice(result.numCreatures, static_cast<uint64_t>(0));
        setValueToDevice(result.numGenomes, static_cast<uint64_t>(0));
        setValueToDevice(result.numGenes, static_cast<uint64_t>(0));
        setValueToDevice(result.numNodes, static_cast<uint64_t>(0));
        setValueToDevice(result.heapSize, static_cast<uint64_t>(0));

        _to = result;
    }
    checkAndExtendCapacity(_to->objects, *_to->numObjects, _to->capacities.objects, requiredCapacity.objects);
    checkAndExtendCapacity(_to->energyParticles, *_to->numEnergyParticles, _to->capacities.energyParticles, requiredCapacity.energyParticles);
    checkAndExtendCapacity(_to->creatures, *_to->numCreatures, _to->capacities.creatures, requiredCapacity.creatures);
    checkAndExtendCapacity(_to->genomes, *_to->numGenomes, _to->capacities.genomes, requiredCapacity.genomes);
    checkAndExtendCapacity(_to->genes, *_to->numGenes, _to->capacities.genes, requiredCapacity.genes);
    checkAndExtendCapacity(_to->nodes, *_to->numNodes, _to->capacities.nodes, requiredCapacity.nodes);
    checkAndExtendCapacity(_to->heap, *_to->heapSize, _to->capacities.heap, requiredCapacity.heap);
    checkAndExtendCapacity(_to->spawningPoints, *_to->numSpawningPoints, _to->capacities.spawningPoints, requiredCapacity.spawningPoints);
}

void _CudaTOProvider::release()
{
    if (!_to) {
        return;
    }
    CudaMemoryManager::getInstance().freeMemory(_to->objects);
    CudaMemoryManager::getInstance().freeMemory(_to->energyParticles);
    CudaMemoryManager::getInstance().freeMemory(_to->creatures);
    CudaMemoryManager::getInstance().freeMemory(_to->genomes);
    CudaMemoryManager::getInstance().freeMemory(_to->genes);
    CudaMemoryManager::getInstance().freeMemory(_to->nodes);
    CudaMemoryManager::getInstance().freeMemory(_to->heap);
    CudaMemoryManager::getInstance().freeMemory(_to->spawningPoints);

    CudaMemoryManager::getInstance().freeMemory(_to->numObjects);
    CudaMemoryManager::getInstance().freeMemory(_to->numEnergyParticles);
    CudaMemoryManager::getInstance().freeMemory(_to->numSpawningPoints);
    CudaMemoryManager::getInstance().freeMemory(_to->numCreatures);
    CudaMemoryManager::getInstance().freeMemory(_to->numGenomes);
    CudaMemoryManager::getInstance().freeMemory(_to->numGenes);
    CudaMemoryManager::getInstance().freeMemory(_to->numNodes);
    CudaMemoryManager::getInstance().freeMemory(_to->heapSize);
    _to.reset();
}

uint64_t _CudaTOProvider::getSizeOfMemory() const
{
    if (!_to) {
        return 0;
    }
    auto const& capacities = _to->capacities;
    return capacities.objects * sizeof(ObjectTO) + capacities.energyParticles * sizeof(EnergyTO) + capacities.creatures * sizeof(CreatureTO)
        + capacities.genomes * sizeof(GenomeTO) + capacities.genes * sizeof(GeneTO) + capacities.nodes * sizeof(NodeTO) + capacities.heap
        + capacities.spawningPoints * sizeof(SpawningPointTO);
}
