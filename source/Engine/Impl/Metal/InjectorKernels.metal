#include "MetalMath.h"

static_assert(sizeof(InjectorParameters) == 896 && sizeof(InjectorResult) == 32, "Injector layouts must match the host");

kernel void proposeInjections(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device CellStateData* cells [[buffer(3)]],
    device const CreatureStateData* creatures [[buffer(4)]],
    device SignalCellData* signals [[buffer(5)]],
    device ObjectEnergy* energies [[buffer(6)]],
    device NeuralStateData* neural [[buffer(7)]],
    device const atomic_uint* heads [[buffer(8)]],
    device const atomic_uint* links [[buffer(9)]],
    device const Layer* layers [[buffer(10)]],
    device RandomState* randomStates [[buffer(11)]],
    device InjectorResult* results [[buffer(12)]],
    device uint* cloneFlags [[buffer(13)]],
    device uint* costFlags [[buffer(14)]],
    device EnergyParticle* costs [[buffer(15)]],
    device const RadiationSource* sources [[buffer(16)]],
    device const uint* activeSources [[buffer(17)]],
    constant InjectorParameters& arguments [[buffer(18)]],
    uint index [[thread_position_in_grid]])
{
    constant auto& settings = arguments.functions;
    if (index >= settings.physics.particleCount)
    {
        return;
    }
    results[index] = {INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, 0u, 0.0f, 0u, {0u, 0u}};
    cloneFlags[index] = 0u;
    costFlags[index] = 0u;
    if (signals[index].type != SIGNAL_INJECTOR_CELL || !signalCellReady(index, properties, cells)
        || abs(neural[index].activity.signals[0]) < 0.1f)
    {
        return;
    }
    neural[index].activity.signals[INJECTOR_SUCCESS_CHANNEL] = 0.0f;
    AttackerContext context{particles, properties, connections, cells, creatures, signals, energies, heads, links, &settings};
    auto radius = settings.radius[properties[index].color];
    auto center = int2(floor(particles[index].position));
    auto range = int(ceil(radius));
    uint target = INVALID_INDEX;
    for (int y = -range; y <= range && target == INVALID_INDEX; ++y)
    {
        for (int x = -range; x <= range && target == INVALID_INDEX; ++x)
        {
            auto other = attackerFirstObject(context, center + int2(x, y));
            for (uint level = 0; level < 10 && other != INVALID_INDEX; ++level)
            {
                auto candidate = other;
                other = atomic_load_explicit(&links[other], memory_order_relaxed);
                if (properties[candidate].type != CELL_PARTICLE || cells[candidate].creatureIndex == cells[index].creatureIndex
                    || (particles[candidate].flags & STATIC_PARTICLE) != 0 || (cells[candidate].flags & BIOLOGY_CONSTRUCTOR) == 0
                    || creatures[cells[candidate].creatureIndex].resistanceToInjection != 0
                    || !attackerInRange(context, index, candidate, radius) || attackerConnectionBlocked(context, index, candidate, radius))
                {
                    continue;
                }
                target = candidate;
                break;
            }
        }
    }
    if (target == INVALID_INDEX)
    {
        return;
    }
    uint defenders = 0;
    auto victim = particles[target];
    for (uint connection = 0; connection < victim.connectionCount; ++connection)
    {
        auto other = connections[victim.connectionStart + connection].particleIndex;
        if (properties[other].type == CELL_PARTICLE && signals[other].type == SIGNAL_DEFENDER_CELL && signals[other].mode == DEFEND_AGAINST_INJECTOR)
        {
            ++defenders;
        }
    }
    auto color = properties[index].color;
    auto cost = settings.energyCost[color] * (1.0f + float(defenders) * settings.defenderStrength[color]);
    auto minimum = settings.minEnergy[color];
    for (uint layer = 0; layer < settings.physics.layerCount; ++layer)
    {
        if ((layers[layer].flags & LAYER_MIN_CELL_ENERGY_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[layer], particles[index].position, settings.physics.worldSize);
            minimum = minimum * weight + layers[layer].minCellEnergy[color] * (1.0f - weight);
        }
    }
    if (attackerReadEnergy(&energies[index].usableEnergy) - cost < minimum)
    {
        return;
    }
    results[index].target = target;
    results[index].sourceCreature = cells[index].creatureIndex;
    results[index].succeeded = 1u;
    cloneFlags[index] = 1u;
    if (cost > 0.0f)
    {
        auto amount = min(attackerReadEnergy(&energies[index].usableEnergy), cost);
        auto original = attackerAddEnergy(&energies[index].usableEnergy, -amount);
        if (original < 1.0f)
        {
            attackerAddEnergy(&energies[index].usableEnergy, amount);
            return;
        }
        results[index].radiatedEnergy = amount;
        auto random = randomStates[index];
        auto velocity = particles[index].velocity * settings.radiationVelocityMultiplier
            + float2(randomUnit(random) - 0.5f, randomUnit(random) - 0.5f) * settings.radiationVelocityPerturbation;
        auto position = wrapPosition(particles[index].position + normalizedSourceDirection(velocity) * 1.5f - velocity, settings.physics.worldSize);
        routeRadiationThroughSource(sources, activeSources, settings.sourceCount, position, velocity, random);
        costs[index] = {wrapPosition(position, settings.physics.worldSize), velocity, amount, color};
        costFlags[index] = settings.backflowEnabled != 0 || amount > 1.0e-4f ? 1u : 0u;
        randomStates[index] = random;
    }
}

kernel void indexInjectorClones(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device InjectorResult* results [[buffer(2)]],
    device uint* counts [[buffer(3)]],
    constant InjectorParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.functions.physics.particleCount)
    {
        if (flags[index] != 0)
        {
            results[index].cloneIndex = arguments.creatureCount + offsets[index];
        }
        if (index + 1u == arguments.functions.physics.particleCount)
        {
            counts[2] = offsets[index] + flags[index];
        }
    }
}

kernel void indexInjectorBirths(
    device const uint* costFlags [[buffer(0)]],
    device const uint* costOffsets [[buffer(1)]],
    device InjectorResult* results [[buffer(2)]],
    device uint* birthFlags [[buffer(3)]],
    constant Parameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.particleCount)
    {
        results[index].particleOffset = costOffsets[index];
        birthFlags[index] = results[index].succeeded + costFlags[index];
    }
}

kernel void commitInjections(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* radiation [[buffer(2)]],
    device const uint* splits [[buffer(3)]],
    device const uint* inflow [[buffer(4)]],
    device const uint* attackRadiation [[buffer(5)]],
    device InjectorResult* results [[buffer(6)]],
    device ObjectEnergy* energies [[buffer(7)]],
    device NeuralStateData* neural [[buffer(8)]],
    device CreatureStateData* creatures [[buffer(9)]],
    device const EnergyParticle* costs [[buffer(10)]],
    device EnergyParticle* output [[buffer(11)]],
    device EnergyMetadata* metadata [[buffer(12)]],
    device RandomState* randomStates [[buffer(13)]],
    device atomic_uint* owners [[buffer(14)]],
    device uint* counts [[buffer(15)]],
    constant InjectorParameters& arguments [[buffer(16)]],
    uint index [[thread_position_in_grid]])
{
    auto objectCount = arguments.functions.physics.particleCount;
    if (index >= objectCount)
    {
        return;
    }
    auto last = objectCount - 1u;
    auto births = offsets[last] + flags[last];
    auto preceding = ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(attackRadiation[0]);
    auto invalidStart = arguments.nextId == 0 || preceding > ~ulong(0) - arguments.nextId;
    auto firstId = invalidStart ? 0ul : arguments.nextId + preceding;
    auto exhausted = births != 0 && (firstId == 0 || ulong(births - 1u) > ~ulong(0) - firstId);
    auto creatureBirths = counts[2];
    if (index == last)
    {
        counts[0] = exhausted ? 0u : births - creatureBirths;
        counts[1] = exhausted ? 1u : 0u;
        counts[3] = exhausted ? 0u : births;
    }
    auto result = results[index];
    if (result.succeeded == 0)
    {
        return;
    }
    if (exhausted)
    {
        attackerAddEnergy(&energies[index].usableEnergy, result.radiatedEnergy);
        results[index].radiatedEnergy = 0.0f;
        results[index].succeeded = 0u;
        neural[index].activity.signals[INJECTOR_SUCCESS_CHANNEL] = 0.0f;
        return;
    }
    auto id = firstId + ulong(offsets[index]);
    device auto& source = creatures[result.sourceCreature];
    device auto& clone = creatures[result.cloneIndex];
    clone.id = id;
    clone.headUpdateId = source.headUpdateId;
    atomic_store_explicit(&clone.hostConfirmed, 1u, memory_order_relaxed);
    clone.frontAngle = source.frontAngle;
    atomic_store_explicit(&clone.active, 0u, memory_order_relaxed);
    clone.lineageId = source.lineageId;
    clone.numCells = 1u;
    clone.ancestorId = source.id;
    clone.genomeId = source.genomeId;
    clone.generation = source.generation + 1u;
    clone.mutationState = BIOLOGY_NOT_MUTATED;
    clone.accumulatedMutations = source.accumulatedMutations;
    clone.accumulatedMutationsInLineage = source.accumulatedMutationsInLineage;
    clone.nextConstructionId = source.nextConstructionId;
    clone.resistanceToInjection = source.resistanceToInjection;
    clone.geneStart = source.geneStart;
    clone.geneCount = source.geneCount;
    clone.constructorInflowCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
    atomic_store_explicit(&clone.constructorInflowLock, 0u, memory_order_relaxed);
    clone.constructorPadding = 0;
    atomic_fetch_max_explicit(&owners[result.target], index + 1u, memory_order_relaxed);
    neural[index].activity.signals[INJECTOR_SUCCESS_CHANNEL] = 1.0f;
    if (flags[index] == 2u)
    {
        auto destination = result.particleOffset;
        output[destination] = costs[index];
        metadata[destination] = {id + 1ul, INVALID_INDEX, 1u};
        randomStates[destination] = makeRandom(arguments.randomSeed ^ (id + 1ul), id + 1ul);
    }
}

kernel void applyInjectedConstructors(
    device ParticleProperties* properties [[buffer(0)]],
    device CellStateData* cells [[buffer(1)]],
    device const CreatureStateData* creatures [[buffer(2)]],
    device const SignalCellData* signals [[buffer(3)]],
    device const InjectorResult* results [[buffer(4)]],
    device const atomic_uint* owners [[buffer(5)]],
    device const uint* counts [[buffer(6)]],
    device const uint* geneNodeCounts [[buffer(7)]],
    constant Parameters& arguments [[buffer(8)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.particleCount && counts[1] == 0)
    {
        auto owner = atomic_load_explicit(&owners[index], memory_order_relaxed);
        if (owner == 0)
        {
            return;
        }
        auto source = owner - 1u;
        auto cloneIndex = results[source].cloneIndex;
        device auto& creature = creatures[cloneIndex];
        device auto& cell = cells[index];
        cell.creatureIndex = cloneIndex;
        cell.constructorGeneIndex = signals[source].injectorGeneIndex;
        cell.constructorCurrentOffspring = 1u;
        cell.lastConstructedCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
        cell.constructorOffspringIndex = INVALID_INDEX;
        cell.flags &= ~BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
        cell.constructorNodeCount = 0u;
        if (cell.constructorGeneIndex < creature.geneCount)
        {
            cell.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
            cell.constructorNodeCount = geneNodeCounts[creature.geneStart + cell.constructorGeneIndex];
        }
        properties[index].creatureIdLow = uint(creature.id);
        properties[index].creatureIdHigh = uint(creature.id >> 32);
    }
}
