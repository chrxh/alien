#pragma once

#include "MetalTypes.h"

namespace AlienMetal
{
    enum : UInt
    {
        PACKED_CELL_HEADER_WORDS = 4,
        PACKED_CELL_DEFAULT_SLOT = 0,
        PACKED_CELL_ZERO_SLOT = 1,
        PACKED_CELL_SHARED_SLOTS = 2
    };

    struct PackedCellStorageHeader
    {
        UInt dataOffsetWords;
        UInt slotCount;
        UInt slotCapacity;
        UInt objectCapacity;
    };

#ifdef __METAL_VERSION__
    template <typename T>
    inline UInt packedCellSlot(device T const* storage, UInt index)
    {
        return reinterpret_cast<device UInt const*>(storage)[PACKED_CELL_HEADER_WORDS + index];
    }

    template <typename T>
    inline device T& packedCell(device T* storage, UInt index)
    {
        auto words = reinterpret_cast<device UInt*>(storage);
        auto values = reinterpret_cast<device T*>(words + words[0]);
        return values[words[PACKED_CELL_HEADER_WORDS + index]];
    }

    template <typename T>
    inline device T const& packedCell(device T const* storage, UInt index)
    {
        auto words = reinterpret_cast<device UInt const*>(storage);
        auto values = reinterpret_cast<device T const*>(words + words[0]);
        return values[words[PACKED_CELL_HEADER_WORDS + index]];
    }

    template <typename T>
    inline void resetPackedCell(device T* storage, UInt index)
    {
        reinterpret_cast<device UInt*>(storage)[PACKED_CELL_HEADER_WORDS + index] = PACKED_CELL_ZERO_SLOT;
    }
#else
    static_assert(sizeof(PackedCellStorageHeader) == PACKED_CELL_HEADER_WORDS * sizeof(UInt));
#endif
}
