#pragma once

#include <cstdint>

#include <Data/EngineConstants.h>

#include "Base.cuh"
#include "LineageIdMap.cuh"

// Numbers of creatures with the same body form and genome colors for each lineage and over all lineages. They are kept apart
// from the other statistics since larger parameters would slow down the simulation kernels.
class BodyFormMap
{
public:
    __host__ void init() { _map.init(); }
    __host__ void free() { _map.free(); }

    // Only the slots used in the last statistics timestep have to be reset
    __inline__ __device__ int getNumSlotsToReset() const { return _map.getNumOrigUsedSlots(); }
    __inline__ __device__ void resetSlot(int index) { _map.resetSlot(_map.getUsedSlot(index)); }
    __inline__ __device__ void resetCounters() { _map.resetNumUsedSlots(); }
    __inline__ __device__ void saveNumUsedSlots() { _map.saveNumUsedSlots(); }

    // Both return the new number of creatures
    __inline__ __device__ uint32_t addCreatureOfLineage(uint32_t lineageId, uint32_t genomeColorBitset, uint32_t bodyForm)
    {
        return addCreature(bodyForm << 16 | genomeColorBitset, lineageId);
    }
    __inline__ __device__ uint32_t addCreatureOfAnyLineage(uint32_t genomeColorBitset, uint32_t bodyForm)
    {
        return addCreature(bodyForm << 16 | AnyLineageFlag | genomeColorBitset, 0);
    }

private:
    struct Entry
    {
        uint64_t key;  // Upper half: body form and genome colors, lower half: lineage id scrambled with the upper half
        uint32_t numCreatures;
    };
    using Map = LineageIdMap<Entry>;

    static auto constexpr GoldenRatioHashFactor = 0x9e3779b1u;
    static auto constexpr AnyLineageFlag = 1u << 15;
    static_assert(MAX_COLORS <= 15);

    __inline__ __device__ uint32_t addCreature(uint32_t bodyFormAndColors, uint32_t lineageId)
    {
        // The slot index only depends on the lower half of the key
        auto hash = bodyFormAndColors * GoldenRatioHashFactor;
        hash ^= hash >> 16;
        auto slotIndex = _map.insertOrFind(Map::toKey(lineageId ^ hash, bodyFormAndColors));
        if (slotIndex == Map::NoLineageSlot) {
            return 0;
        }
        return atomicAdd(&_map.at(slotIndex).numCreatures, 1u) + 1;
    }

    Map _map;
};
