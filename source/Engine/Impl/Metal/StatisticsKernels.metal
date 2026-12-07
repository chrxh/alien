#include "MetalMath.h"

inline void addStatisticsWord(device atomic_uint* words, uint index, uint value)
{
    while (value != 0 && index < STATISTICS_ENERGY_WORDS)
    {
        auto previous = atomic_fetch_add_explicit(&words[index], value, memory_order_relaxed);
        value = previous > 0xffffffffu - value ? 1u : 0u;
        ++index;
    }
}

inline void addStatisticsWord(threadgroup atomic_uint* words, uint index, uint value)
{
    while (value != 0 && index < STATISTICS_ENERGY_WORDS)
    {
        auto previous = atomic_fetch_add_explicit(&words[index], value, memory_order_relaxed);
        value = previous > 0xffffffffu - value ? 1u : 0u;
        ++index;
    }
}

inline void addStatisticsEnergy(device atomic_uint* words, uint bits)
{
    uint exponent = (bits >> 23) & 255u;
    uint mantissa = (bits & 0x7fffffu) | (exponent == 0 ? 0u : 0x800000u);
    uint shift = exponent == 0 ? 0u : exponent - 1;
    uint offset = shift % 32;
    addStatisticsWord(words, shift / 32, mantissa << offset);
    if (offset != 0)
    {
        addStatisticsWord(words, shift / 32 + 1, mantissa >> (32 - offset));
    }
}

inline void addStatisticsEnergy(threadgroup atomic_uint* words, uint bits)
{
    uint exponent = (bits >> 23) & 255u;
    uint mantissa = (bits & 0x7fffffu) | (exponent == 0 ? 0u : 0x800000u);
    uint shift = exponent == 0 ? 0u : exponent - 1;
    uint offset = shift % 32;
    addStatisticsWord(words, shift / 32, mantissa << offset);
    if (offset != 0)
    {
        addStatisticsWord(words, shift / 32 + 1, mantissa >> (32 - offset));
    }
}

inline bool validStatisticsEnergy(uint bits)
{
    return (bits & 0x7fffffffu) == 0 || (bits < 0x7f800000u);
}

inline bool requiresCpuStatisticsEnergy(float value)
{
    uint bits = as_type<uint>(value) & 0x7fffffffu;
    return (bits != 0 && bits < 0x00800000u) || !validStatisticsEnergy(as_type<uint>(value));
}

kernel void initializeStatistics(
    device StatisticsCreatureData* creatures [[buffer(0)]],
    device atomic_uint* activeGenomes [[buffer(1)]],
    device uint* colors [[buffer(2)]],
    constant uint* arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments[0])
    {
        creatures[index].firstObjectIndex = INVALID_INDEX;
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            creatures[index].energy[j] = 0;
        }
    }
    if (index < arguments[1])
    {
        atomic_store_explicit(&activeGenomes[index], 0u, memory_order_relaxed);
        colors[index] = 0;
    }
}

kernel void collectObjectStatistics(
    device const ParticleProperties* properties [[buffer(0)]],
    device const ObjectEnergy* energies [[buffer(1)]],
    device const CellStateData* cells [[buffer(2)]],
    device const SignalCellData* signals [[buffer(3)]],
    device StatisticsCreatureData* creatures [[buffer(4)]],
    device const uint* creatureGenomes [[buffer(5)]],
    device atomic_uint* activeGenomes [[buffer(6)]],
    device StatisticsBlockData* blocks [[buffer(7)]],
    device atomic_uint* status [[buffer(8)]],
    constant uint* arguments [[buffer(9)]],
    uint index [[thread_position_in_grid]],
    uint localIndex [[thread_index_in_threadgroup]],
    uint groupIndex [[threadgroup_position_in_grid]])
{
    threadgroup atomic_uint counts[4];
    threadgroup atomic_uint total[STATISTICS_ENERGY_WORDS];
    threadgroup atomic_uint cellTotal[STATISTICS_ENERGY_WORDS];
    threadgroup atomic_uint minimumCreature;
    threadgroup atomic_uint maximumCreature;
    threadgroup atomic_uint firstCell;
    uint creatureIndex = INVALID_INDEX;
    uint energyBits = 0;
    bool validEnergy = false;
    if (localIndex == 0)
    {
        for (uint j = 0; j < 4; ++j)
        {
            atomic_store_explicit(&counts[j], 0u, memory_order_relaxed);
        }
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            atomic_store_explicit(&total[j], 0u, memory_order_relaxed);
            atomic_store_explicit(&cellTotal[j], 0u, memory_order_relaxed);
        }
        atomic_store_explicit(&minimumCreature, uint(INVALID_INDEX), memory_order_relaxed);
        atomic_store_explicit(&maximumCreature, 0u, memory_order_relaxed);
        atomic_store_explicit(&firstCell, uint(INVALID_INDEX), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index < arguments[0])
    {
        auto type = properties[index].type;
        if (type > CELL_PARTICLE)
        {
            atomic_fetch_or_explicit(status, uint(STATISTICS_INVALID_TYPE), memory_order_relaxed);
        }
        else
        {
            atomic_fetch_add_explicit(&counts[type], 1u, memory_order_relaxed);
            float energy = energies[index].energy;
            bool fallback = false;
            if (type == CELL_PARTICLE)
            {
                creatureIndex = cells[index].creatureIndex;
                fallback = requiresCpuStatisticsEnergy(energy) || requiresCpuStatisticsEnergy(energies[index].usableEnergy);
                energy = energies[index].usableEnergy + energy;
                if ((cells[index].flags & BIOLOGY_CONSTRUCTOR) != 0)
                {
                    fallback |= requiresCpuStatisticsEnergy(cells[index].constructorReservedEnergy);
                    energy += cells[index].constructorReservedEnergy;
                }
                if (signals[index].type == SIGNAL_DEPOT_CELL)
                {
                    fallback |= requiresCpuStatisticsEnergy(signals[index].depotStored);
                    energy += signals[index].depotStored;
                }
                if (creatureIndex >= arguments[1])
                {
                    atomic_fetch_or_explicit(status, uint(STATISTICS_INVALID_CREATURE), memory_order_relaxed);
                    creatureIndex = INVALID_INDEX;
                }
                else
                {
                    auto genome = creatureGenomes[creatureIndex];
                    if (genome >= arguments[2])
                    {
                        atomic_fetch_or_explicit(status, uint(STATISTICS_INVALID_GENOME), memory_order_relaxed);
                    }
                    atomic_fetch_min_explicit(&minimumCreature, creatureIndex, memory_order_relaxed);
                    atomic_fetch_max_explicit(&maximumCreature, creatureIndex, memory_order_relaxed);
                    atomic_fetch_min_explicit(&firstCell, index, memory_order_relaxed);
                    if (energies[index].id == 0)
                    {
                        atomic_fetch_or_explicit(status, uint(STATISTICS_ZERO_CELL_ID), memory_order_relaxed);
                    }
                }
            }
            uint bits = as_type<uint>(energy);
            if (fallback || !validStatisticsEnergy(bits))
            {
                atomic_fetch_or_explicit(status, uint(STATISTICS_CPU_ENERGY), memory_order_relaxed);
            }
            else
            {
                energyBits = bits;
                validEnergy = true;
                addStatisticsEnergy(total, bits);
                if (creatureIndex != INVALID_INDEX)
                {
                    addStatisticsEnergy(cellTotal, bits);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto minimum = atomic_load_explicit(&minimumCreature, memory_order_relaxed);
    auto maximum = atomic_load_explicit(&maximumCreature, memory_order_relaxed);
    bool homogeneous = minimum != INVALID_INDEX && minimum == maximum;
    if (homogeneous && localIndex == 0)
    {
        atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(&creatures[minimum].firstObjectIndex),
            atomic_load_explicit(&firstCell, memory_order_relaxed), memory_order_relaxed);
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            addStatisticsWord(reinterpret_cast<device atomic_uint*>(creatures[minimum].energy), j,
                atomic_load_explicit(&cellTotal[j], memory_order_relaxed));
        }
        auto genome = creatureGenomes[minimum];
        if (genome < arguments[2])
        {
            atomic_store_explicit(&activeGenomes[genome], 1u, memory_order_relaxed);
        }
    }
    else if (!homogeneous && creatureIndex != INVALID_INDEX)
    {
        atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>(&creatures[creatureIndex].firstObjectIndex), index, memory_order_relaxed);
        if (validEnergy)
        {
            addStatisticsEnergy(reinterpret_cast<device atomic_uint*>(creatures[creatureIndex].energy), energyBits);
        }
        auto genome = creatureGenomes[creatureIndex];
        if (genome < arguments[2])
        {
            atomic_store_explicit(&activeGenomes[genome], 1u, memory_order_relaxed);
        }
    }
    if (localIndex == 0)
    {
        for (uint j = 0; j < 4; ++j)
        {
            blocks[groupIndex].typeCounts[j] = atomic_load_explicit(&counts[j], memory_order_relaxed);
        }
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            blocks[groupIndex].energy[j] = atomic_load_explicit(&total[j], memory_order_relaxed);
        }
    }
}

kernel void collectEnergyStatistics(
    device const EnergyParticle* energies [[buffer(0)]],
    device StatisticsBlockData* blocks [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]],
    constant uint* arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]],
    uint localIndex [[thread_index_in_threadgroup]],
    uint groupIndex [[threadgroup_position_in_grid]])
{
    threadgroup atomic_uint total[STATISTICS_ENERGY_WORDS];
    if (localIndex == 0)
    {
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            atomic_store_explicit(&total[j], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (index < arguments[0])
    {
        uint bits = as_type<uint>(energies[index].energy);
        if (validStatisticsEnergy(bits))
        {
            addStatisticsEnergy(total, bits);
        }
        else
        {
            atomic_fetch_or_explicit(status, uint(STATISTICS_CPU_ENERGY), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (localIndex == 0)
    {
        auto block = groupIndex + arguments[1];
        for (uint j = 0; j < 4; ++j)
        {
            blocks[block].typeCounts[j] = 0;
        }
        for (uint j = 0; j < STATISTICS_ENERGY_WORDS; ++j)
        {
            blocks[block].energy[j] = atomic_load_explicit(&total[j], memory_order_relaxed);
        }
    }
}

kernel void collectGenomeStatistics(
    device const GenomeStateData* genomes [[buffer(0)]],
    device const GenomeNodeTemplate* nodes [[buffer(1)]],
    device const atomic_uint* activeGenomes [[buffer(2)]],
    device uint* colors [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    constant uint* arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments[0] || atomic_load_explicit(&activeGenomes[index], memory_order_relaxed) == 0)
    {
        return;
    }
    auto genome = genomes[index];
    if (genome.nodeStart > arguments[1] || genome.nodeCount > arguments[1] - genome.nodeStart)
    {
        atomic_fetch_or_explicit(status, uint(STATISTICS_INVALID_GENOME), memory_order_relaxed);
        return;
    }
    uint mask = 0;
    for (uint j = 0; j < genome.nodeCount; ++j)
    {
        auto color = nodes[genome.nodeStart + j].color;
        if (color >= COLOR_COUNT)
        {
            atomic_fetch_or_explicit(status, uint(STATISTICS_INVALID_COLOR), memory_order_relaxed);
        }
        else
        {
            mask |= 1u << color;
        }
    }
    colors[index] = mask;
}
