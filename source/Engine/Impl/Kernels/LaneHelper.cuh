#pragma once

#include "Base.cuh"

class LaneHelper
{
public:
    // Distributes the work for each entity among NumLanes threads. If the blocks have fewer threads, the lanes of an entity belong to several blocks.
    template <int NumLanes, typename Func>
    __device__ __inline__ static void executeForEachEntity(int numEntities, Func const& func)
    {
        auto blockSize = toInt(blockDim.x);
        auto numParts = NumLanes / blockSize;
        auto partition = calcBlockPartition(numEntities * numParts);
        for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
            func(index / numParts, index % numParts * blockSize + toInt(threadIdx.x), NumLanes);
        }
    }
};
