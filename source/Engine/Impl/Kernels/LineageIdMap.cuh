#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "Base.cuh"
#include "CounterHelper.cuh"
#include "CudaMemoryManager.cuh"

// Fixed-size hash map in global device memory with open addressing and linear probing, keyed by a lineage id that can be
// combined with a color bitset (see toKey). Entries are never removed; a map is either reset as a whole or rebuilt into a
// second map (see SimulationStatistics). The slot index only depends on the lineage id, so all keys of a lineage lie in one
// probe sequence (see containsLineage).
// The entry type must be trivially copyable and start with the key member `uint64_t key`, because free slots are marked
// by writing EmptyKey into the leading eight bytes of every entry.
template <typename Entry>
class LineageIdMap
{
public:
    static auto constexpr EmptyKey = 0xffffffffffffffffull;  // Marks an unused slot
    static auto constexpr NoLineageSlot = -1;                // Returned if a key is not present or the map is full
    static auto constexpr Capacity = 1 << 18;

    __inline__ __host__ __device__ static uint64_t toKey(uint32_t lineageId, uint32_t colorBitset = 0)
    {
        return (static_cast<uint64_t>(colorBitset) << 32) | lineageId;
    }
    __inline__ __host__ __device__ static uint32_t toLineageId(uint64_t key) { return static_cast<uint32_t>(key); }
    __inline__ __host__ __device__ static uint32_t toColorBitset(uint64_t key) { return static_cast<uint32_t>(key >> 32); }

    __host__ void init()
    {
        static_assert(std::is_trivially_copyable_v<Entry>);
        static_assert(offsetof(Entry, key) == 0);
        static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two so that probing can use a bit mask");

        CudaMemoryManager::getInstance().acquireMemory<Entry>(Capacity, _entries);
        CudaMemoryManager::getInstance().acquireMemory<int>(Capacity, _usedSlots);
        CudaMemoryManager::getInstance().acquireMemory<uint32_t>(1, _numUsedSlots);
        CudaMemoryManager::getInstance().acquireMemory<uint32_t>(1, _numOrigUsedSlots);
        clear();
    }

    __host__ void free()
    {
        CudaMemoryManager::getInstance().freeMemory(_entries);
        CudaMemoryManager::getInstance().freeMemory(_usedSlots);
        CudaMemoryManager::getInstance().freeMemory(_numUsedSlots);
        CudaMemoryManager::getInstance().freeMemory(_numOrigUsedSlots);
    }

    // All values start at zero; only the leading key member is set to EmptyKey
    __host__ void clear()
    {
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_entries, 0, sizeof(Entry) * Capacity));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset2D(_entries, sizeof(Entry), 0xff, sizeof(uint64_t), Capacity));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numUsedSlots, 0, sizeof(uint32_t)));
        CHECK_FOR_DEVICE_ERRORS(cudaMemset(_numOrigUsedSlots, 0, sizeof(uint32_t)));
    }

    __host__ uint32_t const* getNumUsedSlotsPointer() const { return _numUsedSlots; }

    __inline__ __device__ Entry& at(int index) { return _entries[index]; }
    __inline__ __device__ Entry const& at(int index) const { return _entries[index]; }

    __inline__ __device__ int getNumUsedSlots() const { return toInt(CounterHelper::load(_numUsedSlots)); }
    __inline__ __device__ int getUsedSlot(int index) const { return _usedSlots[index]; }

    // The number saved last, allows the used slots to be processed while the current number is reset
    __inline__ __device__ int getNumOrigUsedSlots() const { return toInt(CounterHelper::load(_numOrigUsedSlots)); }
    __inline__ __device__ void saveNumUsedSlots() { *_numOrigUsedSlots = *_numUsedSlots; }

    __inline__ __device__ int insertOrFind(uint64_t key)
    {
        auto index = toSlotIndex(key);
        for (int i = 0; i < Capacity; ++i) {
            if (_entries[index].key == key) {
                return index;
            }
            auto origKey = atomicCAS(reinterpret_cast<unsigned long long*>(&_entries[index].key), EmptyKey, static_cast<unsigned long long>(key));
            if (origKey == EmptyKey) {
                _usedSlots[atomicAdd(_numUsedSlots, 1u)] = index;
                return index;
            }
            if (origKey == key) {
                return index;
            }
            index = toNextSlotIndex(index);
        }
        return NoLineageSlot;
    }

    __inline__ __device__ int find(uint64_t key) const
    {
        auto index = toSlotIndex(key);
        for (int i = 0; i < Capacity; ++i) {
            auto slotKey = _entries[index].key;
            if (slotKey == key) {
                return index;
            }
            if (slotKey == EmptyKey) {
                return NoLineageSlot;
            }
            index = toNextSlotIndex(index);
        }
        return NoLineageSlot;
    }

    // Whether there is a key of the lineage with any color bitset
    __inline__ __device__ bool containsLineage(uint32_t lineageId) const
    {
        auto index = toSlotIndex(toKey(lineageId));
        for (int i = 0; i < Capacity; ++i) {
            auto slotKey = _entries[index].key;
            if (slotKey == EmptyKey) {
                return false;
            }
            if (toLineageId(slotKey) == lineageId) {
                return true;
            }
            index = toNextSlotIndex(index);
        }
        return false;
    }

    // Not synchronized: may only be called while no other thread accesses the map
    __inline__ __device__ void resetSlot(int index)
    {
        auto& entry = _entries[index];
        entry = Entry{};
        entry.key = EmptyKey;
    }
    __inline__ __device__ void resetNumUsedSlots() { *_numUsedSlots = 0; }

private:
    static auto constexpr KnuthHashFactor = 2654435761u;

    __inline__ __device__ static int toSlotIndex(uint64_t key) { return toInt((toLineageId(key) * KnuthHashFactor) & (Capacity - 1)); }
    __inline__ __device__ static int toNextSlotIndex(int index) { return (index + 1) & (Capacity - 1); }

    Entry* _entries;
    int* _usedSlots;
    uint32_t* _numUsedSlots;
    uint32_t* _numOrigUsedSlots;
};
