#include <new>

#include <Base/AlienExceptions.h>

#include "TOProvider.cuh"

_TOProvider::_TOProvider() {}

_TOProvider::~_TOProvider()
{
    if (_to) {
        destroy(_to.value());
    }
}

namespace
{
    auto constexpr OutOfMemoryMessage = "There is not enough main memory available for this operation.";

    template <typename T>
    void checkAndExtendCapacity(T*& array, uint64_t& actualSize, uint64_t& actualCapacity, uint64_t requiredCapacity)
    {
        if (actualCapacity < requiredCapacity) {
            delete[] array;
            array = nullptr;
            actualCapacity = 0;
            array = new T[requiredCapacity];
            actualCapacity = requiredCapacity;
            actualSize = 0;
        }
    };
}

TOs _TOProvider::provideDataTO(ArraySizesForTOs const& requiredCapacity)
{
    try {
        if (_to.has_value()) {
            checkAndExtendCapacity(_to->objects, *_to->numObjects, _to->capacities.objects, requiredCapacity.objects);
            checkAndExtendCapacity(_to->energyParticles, *_to->numEnergyParticles, _to->capacities.energyParticles, requiredCapacity.energyParticles);
            checkAndExtendCapacity(_to->creatures, *_to->numCreatures, _to->capacities.creatures, requiredCapacity.creatures);
            checkAndExtendCapacity(_to->genomes, *_to->numGenomes, _to->capacities.genomes, requiredCapacity.genomes);
            checkAndExtendCapacity(_to->genes, *_to->numGenes, _to->capacities.genes, requiredCapacity.genes);
            checkAndExtendCapacity(_to->nodes, *_to->numNodes, _to->capacities.nodes, requiredCapacity.nodes);
            checkAndExtendCapacity(_to->heap, *_to->heapSize, _to->capacities.heap, requiredCapacity.heap);
            checkAndExtendCapacity(_to->spawningPoints, *_to->numSpawningPoints, _to->capacities.spawningPoints, requiredCapacity.spawningPoints);
        } else {
            _to = provideNewUnmanagedDataTO(requiredCapacity);
        }
        return _to.value();
    } catch (std::bad_alloc const&) {
        throw MemoryAllocationException(OutOfMemoryMessage);
    }
}

TOs _TOProvider::provideNewUnmanagedDataTO(ArraySizesForTOs const& requiredCapacity)
{
    TOs result;
    try {
        result.capacities = requiredCapacity;

        result.numObjects = new uint64_t;
        result.numEnergyParticles = new uint64_t;
        result.numSpawningPoints = new uint64_t;
        result.numCreatures = new uint64_t;
        result.numGenomes = new uint64_t;
        result.numGenes = new uint64_t;
        result.numNodes = new uint64_t;
        result.heapSize = new uint64_t;

        *result.numObjects = 0;
        *result.numEnergyParticles = 0;
        *result.numSpawningPoints = 0;
        *result.numCreatures = 0;
        *result.numGenomes = 0;
        *result.numGenes = 0;
        *result.numNodes = 0;
        *result.heapSize = 0;

        result.objects = new ObjectTO[requiredCapacity.objects];
        result.energyParticles = new EnergyTO[requiredCapacity.energyParticles];
        result.spawningPoints = new SpawningPointTO[requiredCapacity.spawningPoints];
        result.creatures = new CreatureTO[requiredCapacity.creatures];
        result.genomes = new GenomeTO[requiredCapacity.genomes];
        result.genes = new GeneTO[requiredCapacity.genes];
        result.nodes = new NodeTO[requiredCapacity.nodes];
        result.heap = new uint8_t[requiredCapacity.heap];

        return result;

    } catch (std::bad_alloc const&) {
        destroy(result);
        throw MemoryAllocationException(OutOfMemoryMessage);
    }
}

void _TOProvider::destroyUnmanagedDataTO(TOs const& to)
{
    destroy(to);
}

void _TOProvider::destroy(TOs const& to)
{
    delete to.numObjects;
    delete to.numEnergyParticles;
    delete to.numSpawningPoints;
    delete to.numCreatures;
    delete to.numGenomes;
    delete to.numGenes;
    delete to.numNodes;
    delete to.heapSize;

    delete[] to.objects;
    delete[] to.energyParticles;
    delete[] to.spawningPoints;
    delete[] to.creatures;
    delete[] to.genomes;
    delete[] to.genes;
    delete[] to.nodes;
    delete[] to.heap;
}
