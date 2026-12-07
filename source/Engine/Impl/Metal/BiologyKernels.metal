#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(CellStateData) == 112 && sizeof(CreatureStateData) == 96 && sizeof(BiologyParameters) == 264, "Biology layouts must match the host");
static_assert(sizeof(EnergyFlowParameters) == 376, "Energy flow layout must match the host");

inline bool constructorNeedsEnergy(
    uint index,
    device const Particle* particles,
    device const ParticleProperties* properties,
    device const Connection* connections,
    device const CellStateData* cells,
    coherent(device) device const ObjectEnergy* energies)
{
    auto cell = cells[index];
    if (cell.state != BIOLOGY_READY || (cell.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE) == 0)
    {
        return false;
    }
    uint node = 0;
    uint concatenation = 0;
    uint branch = 0;
    auto object = particles[index];
    if (cell.lastConstructedCellId != BIOLOGY_NO_CONSTRUCTED_CELL)
    {
        for (uint i = 0; i < object.connectionCount; ++i)
        {
            auto other = connections[object.connectionStart + i].particleIndex;
            if (energies[other].id != cell.lastConstructedCellId || properties[other].type != CELL_PARTICLE)
            {
                continue;
            }
            node = (cells[other].nodeIndex + 1u) & 65535u;
            concatenation = cells[other].concatenationIndex;
            branch = cells[other].branchIndex;
            if (node >= cell.constructorNodeCount)
            {
                node = 0;
                ++concatenation;
                if (concatenation >= cell.constructorNumConcatenations)
                {
                    concatenation = 0;
                    branch = (branch + 1u) & 255u;
                }
            }
            break;
        }
    }
    return node < cell.constructorNodeCount && concatenation < cell.constructorNumConcatenations && branch < cell.constructorBranchLimit;
}

inline float headReferenceSpan(
    uint objectIndex, device const Particle* particles, device const ParticleProperties* properties,
    device const Connection* connections, device const SignalCellData* signalCells, device const MuscleCellData* muscles,
    uint first, uint second)
{
    auto object = particles[objectIndex];
    if (object.connectionCount == 0 || first == second)
    {
        return 0.0f;
    }
    float result = 0.0f;
    for (uint step = 1; step < object.connectionCount; ++step)
    {
        auto index = (first + step) % object.connectionCount;
        result += muscleInitialAngleFromPrevious(objectIndex, index, particles, properties, connections, signalCells, muscles);
        if (index == second)
        {
            break;
        }
    }
    return normalizedAngle(result, -180.0f);
}

kernel void prepareCreatureHeadUpdates(
    device CreatureStateData* creatures [[buffer(0)]],
    constant BiologyParameters& arguments [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.creatureCount)
    {
        atomic_store_explicit(&creatures[index].active, 0u, memory_order_relaxed);
    }
}

kernel void confirmConstructorOffspring(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const ObjectEnergy* energies [[buffer(3)]],
    device const CellStateData* cells [[buffer(4)]],
    device CreatureStateData* creatures [[buffer(5)]],
    constant BiologyParameters& arguments [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE)
    {
        return;
    }
    auto cell = cells[index];
    atomic_store_explicit(&creatures[cell.creatureIndex].active, 1u, memory_order_relaxed);
    if ((cell.flags & BIOLOGY_CONSTRUCTOR) == 0 || cell.lastConstructedCellId == BIOLOGY_NO_CONSTRUCTED_CELL)
    {
        return;
    }
    auto object = particles[index];
    for (uint i = 0; i < object.connectionCount; ++i)
    {
        auto other = connections[object.connectionStart + i].particleIndex;
        if (energies[other].id == cell.lastConstructedCellId && properties[other].type == CELL_PARTICLE)
        {
            auto offspring = cells[other].creatureIndex;
            if (offspring != cell.creatureIndex)
            {
                atomic_store_explicit(&creatures[offspring].hostConfirmed, 1u, memory_order_relaxed);
            }
            break;
        }
    }
}

kernel void proposeCellStatesAndHeadUpdates(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    device const CreatureStateData* creatures [[buffer(4)]],
    device FutureCellState* future [[buffer(5)]],
    device const SignalCellData* signalCells [[buffer(6)]],
    device const MuscleCellData* muscles [[buffer(7)]],
    constant BiologyParameters& arguments [[buffer(8)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE)
    {
        return;
    }
    auto object = particles[index];
    auto cell = cells[index];
    auto state = cell.state;
    auto neighborActivated = false;
    if (object.connectionCount != 0)
    {
        auto neighbor = connections[object.connectionStart].particleIndex;
        neighborActivated = properties[neighbor].type == CELL_PARTICLE && cells[neighbor].state == BIOLOGY_BEING_ACTIVATED;
    }
    if ((object.flags & STATIC_PARTICLE) != 0)
    {
        state = BIOLOGY_READY;
    }
    else
    {
        if (cell.state == BIOLOGY_BEING_ACTIVATED)
        {
            state = BIOLOGY_READY;
        }
        else if (cell.state == BIOLOGY_UNDER_CONSTRUCTION && neighborActivated)
        {
            state = BIOLOGY_BEING_ACTIVATED;
        }
        if (cell.lastUpdate >= 2 * BIOLOGY_UPDATE_INTERVAL)
        {
            state = BIOLOGY_DYING;
        }
        if (cell.state == BIOLOGY_UNDER_CONSTRUCTION && (cell.flags & BIOLOGY_HEAD_CELL) != 0
            && arguments.timestep % BIOLOGY_UPDATE_INTERVAL == 1
            && atomic_load_explicit(&creatures[cell.creatureIndex].hostConfirmed, memory_order_relaxed) == 0)
        {
            state = BIOLOGY_DYING;
        }
    }
    FutureCellState proposal{state, cell.headUpdateId, cell.frontAngle, 0u};
    if (cell.headUpdateId != creatures[cell.creatureIndex].headUpdateId && (cell.flags & BIOLOGY_HEAD_CELL) == 0)
    {
        for (uint i = 0; i < object.connectionCount; ++i)
        {
            auto neighbor = connections[object.connectionStart + i].particleIndex;
            auto other = cells[neighbor];
            if (properties[neighbor].type != CELL_PARTICLE || other.creatureIndex != cell.creatureIndex || other.headUpdateId <= cell.headUpdateId)
            {
                continue;
            }
            auto otherObject = particles[neighbor];
            float span = 0.0f;
            for (uint j = 0; j < otherObject.connectionCount; ++j)
            {
                if (connections[otherObject.connectionStart + j].particleIndex == index)
                {
                    span = headReferenceSpan(neighbor, particles, properties, connections, signalCells, muscles, j, 0u);
                    break;
                }
            }
            auto first = normalizedAngle(-span - other.frontAngle, -180.0f);
            auto second = normalizedAngle(180.0f - first, -180.0f);
            proposal.headUpdateId = other.headUpdateId;
            proposal.frontAngle = normalizedAngle(second
                + headReferenceSpan(index, particles, properties, connections, signalCells, muscles, 0u, i), -180.0f);
            break;
        }
    }
    future[index] = proposal;
}

kernel void advanceCreatureHeadUpdates(
    device CreatureStateData* creatures [[buffer(0)]],
    constant BiologyParameters& arguments [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.creatureCount && atomic_load_explicit(&creatures[index].active, memory_order_relaxed) != 0)
    {
        ++creatures[index].headUpdateId;
    }
}

kernel void applyCellStates(
    device const ParticleProperties* properties [[buffer(0)]],
    device CellStateData* cells [[buffer(1)]],
    device const FutureCellState* future [[buffer(2)]],
    device CreatureStateData* creatures [[buffer(3)]],
    device ObjectEnergy* energies [[buffer(4)]],
    constant BiologyParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.physics.particleCount && properties[index].type == CELL_PARTICLE)
    {
        auto state = future[index].state;
        cells[index].state = state;
        energies[index].flags = (energies[index].flags & ~uint(ENERGY_UNDER_CONSTRUCTION))
            | (state == BIOLOGY_UNDER_CONSTRUCTION ? uint(ENERGY_UNDER_CONSTRUCTION) : 0u);
        if (state == BIOLOGY_BEING_ACTIVATED)
        {
            atomic_store_explicit(&creatures[cells[index].creatureIndex].hostConfirmed, 1u, memory_order_relaxed);
        }
    }
}

kernel void applyCellHeadUpdates(
    device const ParticleProperties* properties [[buffer(0)]],
    device CellStateData* cells [[buffer(1)]],
    device const FutureCellState* future [[buffer(2)]],
    device CreatureStateData* creatures [[buffer(3)]],
    constant BiologyParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE)
    {
        return;
    }
    auto cell = cells[index];
    if ((cell.flags & BIOLOGY_HEAD_CELL) != 0)
    {
        if (arguments.timestep % BIOLOGY_UPDATE_INTERVAL == 1)
        {
            cell.headUpdateId = creatures[cell.creatureIndex].headUpdateId;
            cell.frontAngle = creatures[cell.creatureIndex].frontAngle;
            if (cell.state == BIOLOGY_UNDER_CONSTRUCTION)
            {
                atomic_store_explicit(&creatures[cell.creatureIndex].hostConfirmed, 0u, memory_order_relaxed);
            }
        }
    }
    else
    {
        cell.lastUpdate = (cell.lastUpdate + 1u) & 255u;
        if (future[index].headUpdateId > cell.headUpdateId)
        {
            cell.headUpdateId = future[index].headUpdateId;
            cell.frontAngle = future[index].frontAngle;
            cell.lastUpdate = 0u;
        }
    }
    cells[index] = cell;
}
