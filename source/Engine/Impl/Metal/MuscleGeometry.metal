#include "MetalMath.h"

struct MuscleBendingInfo
{
    uint pivot;
    uint connection;
    uint previous;
    uint next;
};

inline MuscleBendingInfo muscleBendingInfo(uint index, device const Particle* particles, device const Connection* connections)
{
    MuscleBendingInfo result{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX};
    auto object = particles[index];
    if (object.connectionCount == 0)
    {
        return result;
    }
    auto pivot = connections[object.connectionStart].particleIndex;
    auto pivotObject = particles[pivot];
    for (uint i = 0; i < pivotObject.connectionCount; ++i)
    {
        if (connections[pivotObject.connectionStart + i].particleIndex == index)
        {
            result = {pivot, pivotObject.connectionStart + i,
                pivotObject.connectionStart + (i + pivotObject.connectionCount - 1u) % pivotObject.connectionCount,
                pivotObject.connectionStart + (i + 1u) % pivotObject.connectionCount};
            break;
        }
    }
    return result;
}

inline bool muscleHasValidBendingConnections(uint index, device const Particle* particles, device const Connection* connections)
{
    auto object = particles[index];
    if (object.connectionCount == 1)
    {
        return true;
    }
    if (object.connectionCount != 2)
    {
        return false;
    }
    auto first = particles[connections[object.connectionStart].particleIndex];
    auto second = connections[object.connectionStart + 1u].particleIndex;
    for (uint i = 0; i < first.connectionCount; ++i)
    {
        if (connections[first.connectionStart + i].particleIndex == second)
        {
            return false;
        }
    }
    return true;
}

inline float muscleInitialAngleFromPrevious(
    uint index, uint connectionIndex,
    device const Particle* particles, device const ParticleProperties* properties,
    device const Connection* connections, device const SignalCellData* signalCells, device const MuscleCellData* muscles)
{
    auto object = particles[index];
    auto connection = object.connectionStart + connectionIndex;
    for (uint i = 0; i < object.connectionCount; ++i)
    {
        auto other = connections[object.connectionStart + i].particleIndex;
        if (properties[other].type != CELL_PARTICLE || signalCells[other].type != SIGNAL_MUSCLE_CELL)
        {
            continue;
        }
        auto muscle = muscles[other];
        if ((muscle.mode != MUSCLE_AUTO_BENDING && muscle.mode != MUSCLE_MANUAL_BENDING)
            || muscle.initialValue == BIOLOGY_UNSET_FRONT_ANGLE)
        {
            continue;
        }
        auto bending = muscleBendingInfo(other, particles, connections);
        if (bending.pivot != index)
        {
            continue;
        }
        if (bending.connection == connection)
        {
            return muscle.initialValue;
        }
        if (bending.next == connection)
        {
            return connections[bending.next].angleFromPrevious - (muscle.initialValue - connections[bending.connection].angleFromPrevious);
        }
    }
    return connections[connection].angleFromPrevious;
}
