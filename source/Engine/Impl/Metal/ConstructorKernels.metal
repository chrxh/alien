#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(ConstructorParameters) == 432 && sizeof(ConstructorGeneData) == 16 && sizeof(ConstructorNodeData) == 24,
    "Constructor layouts must match the host");
static_assert(sizeof(GenomeGeneData) == 36 && sizeof(GenomeNodeTemplate) == 712, "Genome template layouts must match the host");

inline uint4 nextConstructorIndices(uint index, uint nodeCount, device const Particle* particles, device const Connection* connections,
    device const ParticleProperties* properties, device const ObjectEnergy* energies, device const CellStateData* cells)
{
    auto cell = cells[index];
    auto object = particles[index];
    uint4 result(0, 0, 0, INVALID_INDEX);
    for (uint i = 0; i < object.connectionCount; ++i)
    {
        auto other = connections[object.connectionStart + i].particleIndex;
        if (cell.lastConstructedCellId == BIOLOGY_NO_CONSTRUCTED_CELL || energies[other].id != cell.lastConstructedCellId
            || properties[other].type != CELL_PARTICLE)
        {
            continue;
        }
        result = uint4((cells[other].nodeIndex + 1u) & 65535u, cells[other].concatenationIndex, cells[other].branchIndex, other);
        if (result.x >= nodeCount)
        {
            result.x = 0;
            ++result.y;
            if (result.y >= cell.constructorNumConcatenations)
            {
                result.y = 0;
                result.z = (result.z + 1u) & 255u;
            }
        }
        break;
    }
    return result;
}

inline uint nextConstructorBirthTemplate(uint index, uint last, device const Particle* particles, device const Connection* connections,
    device const ParticleProperties* properties, device const ObjectEnergy* energies, device const CellStateData* cells,
    device coherent(device) const CreatureStateData* creatures, device const ConstructorGeneData* genes, constant ConstructorParameters& arguments)
{
    auto cell = cells[index];
    auto birthCreature = cell.creatureIndex;
    if (cell.constructorOffspringIndex < arguments.biology.creatureCount
        && (last != INVALID_INDEX || creatures[cell.constructorOffspringIndex].numCells == 0))
    {
        birthCreature = cell.constructorOffspringIndex;
    }
    else if ((cell.constructorGeneIndex == 0 || cell.constructorSeparation != 0) && last != INVALID_INDEX)
    {
        birthCreature = cells[last].creatureIndex;
    }
    if (birthCreature < arguments.biology.creatureCount && cell.constructorGeneIndex < creatures[birthCreature].geneCount)
    {
        auto gene = genes[creatures[birthCreature].geneStart + cell.constructorGeneIndex];
        auto indices = nextConstructorIndices(index, gene.nodeCount, particles, connections, properties, energies, cells);
        if (indices.x < gene.nodeCount)
        {
            return gene.nodeStart + indices.x;
        }
    }
    return INVALID_INDEX;
}

inline uint effectiveGenomeType(uint index, device const GenomeNodeTemplate* templates)
{
    auto node = templates[index];
    auto type = (node.flags & GENOME_HOMOGENEOUS_TYPE) != 0 ? index - node.nodeIndex : index;
    return templates[type].signal.type;
}

kernel void countConstructorBirthMemory(
    device const Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    device const ParticleProperties* properties [[buffer(2)]],
    device const ObjectEnergy* energies [[buffer(3)]],
    device const CellStateData* cells [[buffer(4)]],
    device coherent(device) const CreatureStateData* creatures [[buffer(5)]],
    device const ConstructorGeneData* genes [[buffer(6)]],
    device const GenomeNodeTemplate* templates [[buffer(7)]],
    device atomic_uint* requests [[buffer(8)]],
    constant ConstructorParameters& arguments [[buffer(9)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.biology.physics.particleCount || properties[index].type != CELL_PARTICLE || cells[index].constructorReady == 0)
    {
        return;
    }
    auto indices = nextConstructorIndices(index, INVALID_INDEX, particles, connections, properties, energies, cells);
    auto node = nextConstructorBirthTemplate(index, indices.w, particles, connections, properties, energies, cells, creatures, genes, arguments);
    if (node != INVALID_INDEX && effectiveGenomeType(node, templates) == SIGNAL_MEMORY_CELL)
    {
        atomic_fetch_add_explicit(&requests[CONSTRUCTOR_READY_MEMORY_COUNT], 1u, memory_order_relaxed);
    }
}

inline void markConstructorReady(uint index, uint node, device CellStateData* cells, device const GenomeNodeTemplate* templates,
    uint mutationState, device atomic_uint* requests, constant ConstructorParameters& arguments)
{
    cells[index].constructorReady = 1;
    if (arguments.constructionEnabled != 0)
    {
        if ((cells[index].constructorGeneIndex == 0 || cells[index].constructorSeparation != 0)
            && (arguments.constructionEnabled < 2u || (mutationState != BIOLOGY_MUTATED && arguments.constructionEnabled < 4u)))
        {
            atomic_fetch_add_explicit(&requests[CONSTRUCTOR_UNSUPPORTED_COUNT], 1u, memory_order_relaxed);
        }
        else
        {
            atomic_fetch_add_explicit(&requests[CONSTRUCTOR_READY_COUNT], 1u, memory_order_relaxed);
            if (node != INVALID_INDEX && effectiveGenomeType(node, templates) == SIGNAL_MEMORY_CELL)
            {
                atomic_fetch_add_explicit(&requests[CONSTRUCTOR_READY_MEMORY_COUNT], 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void resetConstructorPreparation(
    device CellStateData* cells [[buffer(0)]],
    device uint* completed [[buffer(1)]],
    constant Parameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.particleCount)
    {
        cells[index].constructorReady = 0;
        cells[index].constructorEnergyNeeded = 0;
        completed[index] = 0;
    }
}

kernel void markReadyConstructorFlags(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device uint* flags [[buffer(2)]],
    constant Parameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.particleCount)
    {
        flags[index] = properties[index].type == CELL_PARTICLE && cells[index].constructorReady != 0 ? 1u : 0u;
    }
}

kernel void gatherReadyConstructorIndices(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    constant Parameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.particleCount)
    {
        return;
    }
    if (flags[index] != 0)
    {
        indices[1u + offsets[index]] = index;
    }
    if (index + 1u == arguments.particleCount)
    {
        indices[0] = offsets[index] + flags[index];
    }
}

kernel void prepareConstructors(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device CellStateData* cells [[buffer(3)]],
    coherent(device) device CreatureStateData* creatures [[buffer(4)]],
    device const ObjectEnergy* energies [[buffer(5)]],
    device const NeuralStateData* neural [[buffer(6)]],
    device const ConstructorGeneData* genes [[buffer(7)]],
    device const ConstructorNodeData* nodes [[buffer(8)]],
    device uint* completed [[buffer(9)]],
    device atomic_uint* remaining [[buffer(10)]],
    device atomic_uint* requests [[buffer(11)]],
    device const GenomeNodeTemplate* templates [[buffer(12)]],
    constant ConstructorParameters& arguments [[buffer(13)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.biology.physics.particleCount || completed[index] != 0)
    {
        return;
    }
    auto cell = cells[index];
    if (properties[index].type != CELL_PARTICLE || (cell.flags & BIOLOGY_CONSTRUCTOR) == 0
        || cell.state == BIOLOGY_UNDER_CONSTRUCTION || cell.state == BIOLOGY_BEING_ACTIVATED || cell.activationTime != 0
        || cell.creatureIndex >= arguments.biology.creatureCount)
    {
        completed[index] = 1;
        return;
    }
    device auto& creature = creatures[cell.creatureIndex];
    auto genomeCreature = cell.constructorOffspringIndex < arguments.biology.creatureCount ? cell.constructorOffspringIndex : cell.creatureIndex;
    device auto& genome = creatures[genomeCreature];
    auto interval = ulong(max(CELL_FUNCTION_INTERVAL, cell.constructorAutoTriggerInterval));
    auto triggered = cell.constructorAutoTriggerInterval == 0 ? abs(neural[index].activity.signals[0]) >= 0.1f
        : (arguments.biology.timestep + (arguments.preview != 0 ? 0ul : creature.id)) % interval < CELL_FUNCTION_INTERVAL;
    if (!triggered || cell.constructorGeneIndex >= genome.geneCount)
    {
        completed[index] = 1;
        return;
    }
    auto gene = genes[genome.geneStart + cell.constructorGeneIndex];
    auto indices = nextConstructorIndices(index, gene.nodeCount, particles, connections, properties, energies, cells);
    auto node = indices.x;
    auto concatenation = indices.y;
    auto branch = indices.z;
    if (node >= gene.nodeCount || concatenation >= cell.constructorNumConcatenations
        || (cell.constructorSeparation == 0 && branch >= cell.constructorBranchLimit))
    {
        completed[index] = 1;
        return;
    }
    auto memoryNode = nextConstructorBirthTemplate(index, indices.w, particles, connections, properties, energies, cells, creatures, genes, arguments);
    if (cell.constructorProvideEnergy == 2)
    {
        markConstructorReady(index, memoryNode, cells, templates, creature.mutationState, requests, arguments);
        completed[index] = 1;
        return;
    }
    auto color = properties[index].color;
    auto normal = arguments.normalEnergy[color];
    auto required = normal;
    if (cell.constructorGeneIndex < creature.geneCount)
    {
        auto hostGene = genes[creature.geneStart + cell.constructorGeneIndex];
        auto hostIndices = nextConstructorIndices(index, hostGene.nodeCount, particles, connections, properties, energies, cells);
        if (hostIndices.x < hostGene.nodeCount)
        {
            auto child = nodes[hostGene.nodeStart + hostIndices.x];
            if (cell.constructorProvideEnergy == 1 && child.available != 0 && child.geneIndex != 0 && child.geneIndex < creature.geneCount)
            {
                auto reached = genes[creature.geneStart + child.geneIndex];
                auto count = ulong(child.provideEnergy == 1 ? reached.transitiveCells : reached.nodeCount);
                auto branches = child.separation != 0 ? 1u : child.numBranches;
                auto concatenations = child.numConcatenations == 0x7fffffffu ? 1u : uint(max(1, as_type<int>(child.numConcatenations)));
                auto supplied = min(count * ulong(branches) * ulong(concatenations), 1000000ul);
                required += float(supplied) * normal;
            }
        }
    }
    auto available = cell.constructorReservedEnergy + max(0.0f, energies[index].usableEnergy - normal);
    if (available >= required)
    {
        markConstructorReady(index, memoryNode, cells, templates, creature.mutationState, requests, arguments);
        completed[index] = 1;
        return;
    }
    auto allowed = arguments.inflowRates[color] > 0.0f;
    if (allowed && arguments.onlyFirstOffspring[color] != 0 && (cell.constructorSeparation != 0 || cell.constructorGeneIndex == 0))
    {
        if (cell.constructorCurrentOffspring != 0)
        {
            allowed = false;
        }
        else
        {
            if (atomic_exchange_explicit(&creature.constructorInflowLock, 1u, memory_order_relaxed) != 0)
            {
                atomic_fetch_add_explicit(remaining, 1u, memory_order_relaxed);
                return;
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            auto claimant = creature.constructorInflowCellId;
            allowed = claimant == BIOLOGY_NO_CONSTRUCTED_CELL || claimant == energies[index].id;
            if (allowed)
            {
                creature.constructorInflowCellId = energies[index].id;
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(&creature.constructorInflowLock, 0u, memory_order_relaxed);
        }
    }
    if (allowed && available >= required * arguments.inflowThresholds[color])
    {
        cells[index].constructorEnergyNeeded = 1;
        atomic_fetch_add_explicit(&requests[color], 1u, memory_order_relaxed);
    }
    completed[index] = 1;
}

kernel void provideConstructorInflow(
    device CellStateData* cells [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    constant ConstructorParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.biology.physics.particleCount && cells[index].constructorEnergyNeeded != 0)
    {
        cells[index].constructorReservedEnergy += arguments.inflowRates[properties[index].color];
    }
}
