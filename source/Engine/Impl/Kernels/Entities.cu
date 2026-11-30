#include "Entities.cuh"

void Entities::init()
{
    objects.init();
    energies.init();
    spawningPoints.init();
    spawningPoints.resize(MAX_SPAWNING_POINTS);
    heap.init();
}

void Entities::free()
{
    objects.free();
    energies.free();
    spawningPoints.free();
    heap.free();
}

__device__ void Entities::saveNumEntries()
{
    objects.saveNumEntries();
    energies.saveNumEntries();
    spawningPoints.saveNumEntries();
}
