#pragma once

#include "Entities.cuh"
#include "WorldGeometry.cuh"

// One energy particle at each integer position of the world
class EnergyParticleGrid
{
public:
    __host__ __inline__ void init(int2 const& size)
    {
        _world.init(size);
        _size = size;
        CudaMemoryManager::getInstance().acquireMemory<Energy*>(size.x * size.y, _map);
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_map, 0, sizeof(Energy*) * size.x * size.y));
        _mapEntries.init();
    }

    __host__ __inline__ void resize(int maxEntries) { _mapEntries.resize(maxEntries); }

    __device__ __inline__ void reset() { _mapEntries.reset(); }

    __device__ __inline__ void setNumParticles(int value) { _mapEntries.setNumEntries(value); }

    __host__ __inline__ void free()
    {
        CudaMemoryManager::getInstance().freeMemory(_map);
        _mapEntries.free();
    }

    __device__ __inline__ void set(int index, Energy* particle)
    {
        int2 posInt = {floorInt(particle->pos.x), floorInt(particle->pos.y)};
        _world.correctPosition(posInt);
        auto mapEntry = posInt.x + posInt.y * _size.x;
        _map[mapEntry] = particle;
        _mapEntries.at(index) = mapEntry;
    }

    __device__ __inline__ Energy* get(float2 const& pos) const
    {
        int2 posInt = {floorInt(pos.x), floorInt(pos.y)};
        _world.correctPosition(posInt);
        auto mapEntry = posInt.x + posInt.y * _size.x;
        return _map[mapEntry];
    }

    __device__ __inline__ void cleanup_system()
    {
        auto partition = calcSystemThreadPartition(_mapEntries.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& mapEntry = _mapEntries.at(index);
            _map[mapEntry] = nullptr;
        }
    }

private:
    WorldGeometry _world;
    int2 _size;
    Energy** _map;
    Array<int> _mapEntries;
};
