#include "MetalMath.h"

static_assert(sizeof(AttackerParameters) == 872 && sizeof(AttackerResult) == 16, "Attacker layouts must match the host");

inline float attackerReadEnergy(device float* energy)
{
    return as_type<float>(atomic_load_explicit(reinterpret_cast<device atomic_uint*>(energy), memory_order_relaxed));
}

inline float attackerAddEnergy(device float* energy, float amount)
{
    auto bits = reinterpret_cast<device atomic_uint*>(energy);
    auto expected = atomic_load_explicit(bits, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(bits, &expected, as_type<uint>(as_type<float>(expected) + amount),
        memory_order_relaxed, memory_order_relaxed))
    {
    }
    return as_type<float>(expected);
}

inline float attackerAbsorbEnergy(device float* energy, float maximum)
{
    auto amount = min(attackerReadEnergy(energy), maximum);
    if (amount <= 1.0e-4f)
    {
        return 0.0f;
    }
    auto original = attackerAddEnergy(energy, -amount);
    if (original > amount - 1.0e-4f)
    {
        return amount;
    }
    attackerAddEnergy(energy, amount);
    return 0.0f;
}

struct AttackerContext
{
    device const Particle* particles;
    device const ParticleProperties* properties;
    device const Connection* connections;
    device CellStateData* cells;
    device const CreatureStateData* creatures;
    device SignalCellData* signals;
    device ObjectEnergy* energies;
    device const atomic_uint* heads;
    device const atomic_uint* links;
    constant AttackerParameters* arguments;
};

inline uint attackerFirstObject(thread const AttackerContext& context, int2 position)
{
    constant auto& physics = context.arguments->physics;
    auto x = wrapCell(position.x, physics.gridWidth);
    auto y = wrapCell(position.y, physics.gridHeight);
    return atomic_load_explicit(&context.heads[x + y * physics.gridWidth], memory_order_relaxed);
}

inline bool attackerInRange(thread const AttackerContext& context, uint index, uint other, float radius)
{
    return length(context.particles[other].position - context.particles[index].position) <= radius
        && ((context.particles[index].flags & DETACHED_PARTICLE) != 0) == ((context.particles[other].flags & DETACHED_PARTICLE) != 0);
}

inline bool attackerConnectionBlocked(thread const AttackerContext& context, uint index, uint target, float radius)
{
    auto origin = context.particles[index].position;
    auto center = int2(floor(origin));
    auto range = int(ceil(radius));
    for (int y = -range; y <= range; ++y)
    {
        for (int x = -range; x <= range; ++x)
        {
            auto near = attackerFirstObject(context, center + int2(x, y));
            for (uint level = 0; level < 10 && near != INVALID_INDEX; ++level)
            {
                auto candidate = near;
                near = atomic_load_explicit(&context.links[near], memory_order_relaxed);
                if (candidate == index || candidate == target || !attackerInRange(context, index, candidate, radius)
                    || (context.properties[candidate].type == CELL_PARTICLE && context.cells[candidate].creatureIndex != context.cells[index].creatureIndex))
                {
                    continue;
                }
                auto object = context.particles[candidate];
                for (uint connection = 0; connection < object.connectionCount; ++connection)
                {
                    auto other = context.connections[object.connectionStart + connection].particleIndex;
                    if (sensorSegmentsCross(object.position, context.particles[other].position, origin, context.particles[target].position))
                    {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline uint attackerDefenders(uint target, thread const AttackerContext& context)
{
    uint count = context.signals[target].type == SIGNAL_DEFENDER_CELL && context.signals[target].mode == DEFEND_AGAINST_ATTACKER ? 1u : 0u;
    auto object = context.particles[target];
    for (uint connection = 0; connection < object.connectionCount; ++connection)
    {
        auto other = context.connections[object.connectionStart + connection].particleIndex;
        if (context.properties[other].type == CELL_PARTICLE && context.signals[other].type == SIGNAL_DEFENDER_CELL
            && context.signals[other].mode == DEFEND_AGAINST_ATTACKER)
        {
            ++count;
        }
    }
    return count;
}

kernel void resetAttackerEvents(
    device atomic_uint* events [[buffer(0)]],
    constant Parameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        atomic_store_explicit(&events[index], 0u, memory_order_relaxed);
    }
}

kernel void processAttackers(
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
    device const SensorDetectionData* tags [[buffer(11)]],
    device const IndexRange* tagRanges [[buffer(12)]],
    device const uint* tagIndices [[buffer(13)]],
    device atomic_uint* events [[buffer(14)]],
    device AttackerResult* results [[buffer(15)]],
    device RandomState* randomStates [[buffer(16)]],
    device uint* costFlags [[buffer(17)]],
    device EnergyParticle* costProposals [[buffer(18)]],
    device const RadiationSource* sources [[buffer(19)]],
    device const uint* activeSources [[buffer(20)]],
    constant AttackerParameters& arguments [[buffer(21)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    results[index] = {};
    costFlags[index] = 0u;
    if (signals[index].type != SIGNAL_ATTACKER_CELL || !signalCellReady(index, properties, cells)
        || (particles[index].flags & STATIC_PARTICLE) != 0 || abs(neural[index].activity.signals[0]) < 0.1f
        || attackerReadEnergy(&energies[index].energy) >= 2.0f)
    {
        return;
    }
    auto color = properties[index].color;
    auto origin = particles[index].position;
    auto radius = arguments.radius[color];
    auto cost = arguments.energyCost[color];
    auto minimumEnergy = arguments.minEnergy[color];
    auto sizeProtection = arguments.sizeProtection;
    float foodChain[COLOR_COUNT];
    for (uint target = 0; target < COLOR_COUNT; ++target)
    {
        foodChain[target] = arguments.foodChain[color * COLOR_COUNT + target];
    }
    for (uint layer = 0; layer < arguments.physics.layerCount; ++layer)
    {
        auto weight = layerWeight(layers[layer], origin, arguments.physics.worldSize);
        if ((layers[layer].flags & LAYER_ATTACKER_COST_ENABLED) != 0)
        {
            cost = cost * weight + layers[layer].attackerEnergyCost[color] * (1.0f - weight);
        }
        if ((layers[layer].flags & LAYER_MIN_CELL_ENERGY_ENABLED) != 0)
        {
            minimumEnergy = minimumEnergy * weight + layers[layer].minCellEnergy[color] * (1.0f - weight);
        }
        if ((layers[layer].flags & LAYER_SIZE_PROTECTION_ENABLED) != 0)
        {
            sizeProtection = sizeProtection * weight + layers[layer].attackerSizeProtection * (1.0f - weight);
        }
        if ((layers[layer].flags & LAYER_FOOD_CHAIN_ENABLED) != 0)
        {
            for (uint target = 0; target < COLOR_COUNT; ++target)
            {
                foodChain[target] = foodChain[target] * weight + layers[layer].foodChain[color * COLOR_COUNT + target] * (1.0f - weight);
            }
        }
    }
    if (attackerReadEnergy(&energies[index].usableEnergy) - cost < minimumEnergy)
    {
        neural[index].activity.signals[ATTACKER_SUCCESS_CHANNEL] = 0.0f;
        return;
    }
    AttackerContext context{particles, properties, connections, cells, creatures, signals, energies, heads, links, &arguments};
    auto ownCreature = cells[index].creatureIndex;
    auto detector = uint(creatures[ownCreature].id & 65535u);
    auto fraction = min(1.0f, arguments.strength * float(CELL_FUNCTION_INTERVAL));
    float total = 0.0f;
    auto center = int2(floor(origin));
    auto range = int(ceil(radius));
    for (int y = -range; y <= range; ++y)
    {
        for (int x = -range; x <= range; ++x)
        {
            auto other = attackerFirstObject(context, center + int2(x, y));
            for (uint level = 0; level < 10 && other != INVALID_INDEX; ++level)
            {
                auto target = other;
                other = atomic_load_explicit(&links[other], memory_order_relaxed);
                auto type = properties[target].type;
                if (type == SOLID_PARTICLE || type == FLUID_PARTICLE || (particles[target].flags & STATIC_PARTICLE) != 0
                    || !attackerInRange(context, index, target, radius) || attackerConnectionBlocked(context, index, target, radius))
                {
                    continue;
                }
                auto targetColor = properties[target].color;
                if (signals[index].mode == ATTACK_FREE_CELL)
                {
                    if (type != FREE_CELL_PARTICLE || ((signals[index].attackColors >> targetColor) & 1u) == 0)
                    {
                        continue;
                    }
                    auto amount = attackerReadEnergy(&energies[target].energy) * fraction;
                    if (amount < 0.0f)
                    {
                        continue;
                    }
                    amount *= foodChain[targetColor];
                    if (amount > 1.0e-4f)
                    {
                        atomic_fetch_max_explicit(&events[target], index + 1u, memory_order_relaxed);
                        auto original = attackerAddEnergy(&energies[target].energy, -amount);
                        if (original > amount)
                        {
                            total += amount;
                        }
                        else
                        {
                            attackerAddEnergy(&energies[target].energy, amount);
                        }
                    }
                }
                else
                {
                    if (type != CELL_PARTICLE)
                    {
                        continue;
                    }
                    auto creature = cells[target].creatureIndex;
                    if (creature == ownCreature || creatures[creature].ancestorId == creatures[ownCreature].id
                        || !isSensorDetectedBy(creature, detector, targetColor, tags, tagRanges, tagIndices))
                    {
                        continue;
                    }
                    auto amount = attackerReadEnergy(&energies[target].usableEnergy);
                    if (signals[target].type == SIGNAL_DEPOT_CELL)
                    {
                        amount += attackerReadEnergy(&signals[target].depotStored);
                    }
                    if ((cells[target].flags & BIOLOGY_CONSTRUCTOR) != 0)
                    {
                        amount += attackerReadEnergy(&cells[target].constructorReservedEnergy);
                    }
                    amount *= fraction;
                    auto defenders = attackerDefenders(target, context);
                    if (defenders != 0)
                    {
                        amount /= pow(arguments.defenderStrength[color] + 1.0f, float(defenders));
                    }
                    amount *= foodChain[targetColor];
                    if (creatures[creature].lineageId == creatures[ownCreature].lineageId)
                    {
                        amount *= 1.0f - arguments.lineageProtection[color];
                    }
                    if (creatures[creature].numCells > creatures[ownCreature].numCells)
                    {
                        amount *= 1.0f - sizeProtection;
                    }
                    if (amount > 1.0e-4f)
                    {
                        atomic_fetch_max_explicit(&events[target], index + 1u, memory_order_relaxed);
                        float absorbed = 0;
                        if (signals[target].type == SIGNAL_DEPOT_CELL)
                        {
                            absorbed += attackerAbsorbEnergy(&signals[target].depotStored, amount);
                        }
                        if (absorbed < amount && (cells[target].flags & BIOLOGY_CONSTRUCTOR) != 0)
                        {
                            absorbed += attackerAbsorbEnergy(&cells[target].constructorReservedEnergy, amount - absorbed);
                        }
                        if (absorbed < amount)
                        {
                            absorbed += attackerAbsorbEnergy(&energies[target].usableEnergy, amount - absorbed);
                        }
                        total += absorbed;
                    }
                }
            }
        }
    }
    results[index].attempted = 1u;
    results[index].transferredEnergy = total;
    if (total > 1.0e-4f)
    {
        attackerAddEnergy(&energies[index].energy, total);
    }
    neural[index].activity.signals[ATTACKER_SUCCESS_CHANNEL] = clamp(total / 10.0f, 0.0f, 1.0f);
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
        auto velocity = particles[index].velocity * arguments.radiationVelocityMultiplier
            + float2(randomUnit(random) - 0.5f, randomUnit(random) - 0.5f) * arguments.radiationVelocityPerturbation;
        auto position = wrapPosition(origin + normalizedSourceDirection(velocity) * 1.5f - velocity, arguments.physics.worldSize);
        routeRadiationThroughSource(sources, activeSources, arguments.sourceCount, position, velocity, random);
        costProposals[index] = {wrapPosition(position, arguments.physics.worldSize), velocity, amount, color};
        costFlags[index] = arguments.backflowEnabled != 0 || amount > 1.0e-4f ? 1u : 0u;
        randomStates[index] = random;
    }
}

kernel void applyAttackerEvents(
    device const Particle* particles [[buffer(0)]],
    device const atomic_uint* events [[buffer(1)]],
    device const AttackerResult* results [[buffer(2)]],
    device NeuralStateData* neural [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        auto attacker = atomic_load_explicit(&events[index], memory_order_relaxed);
        if (results[index].transferredEnergy > 1.0e-4f)
        {
            neural[index].event = CELL_EVENT_ATTACKING;
            neural[index].eventCounter = 6u;
        }
        else if (attacker != 0)
        {
            neural[index].event = CELL_EVENT_ATTACKED;
            neural[index].eventCounter = 10u;
            neural[index].eventPosition = particles[attacker - 1u].position;
        }
    }
}

kernel void commitAttackerRadiation(
    device const EnergyParticle* proposals [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* radiation [[buffer(3)]],
    device const uint* splits [[buffer(4)]],
    device const uint* inflow [[buffer(5)]],
    device const uint* injections [[buffer(6)]],
    device AttackerResult* results [[buffer(7)]],
    device ObjectEnergy* energies [[buffer(8)]],
    device EnergyParticle* output [[buffer(9)]],
    device EnergyMetadata* metadata [[buffer(10)]],
    device RandomState* randomStates [[buffer(11)]],
    device uint* result [[buffer(12)]],
    constant RadiationParameters& arguments [[buffer(13)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.objectCount)
    {
        return;
    }
    auto last = arguments.objectCount - 1;
    auto count = offsets[last] + flags[last];
    auto preceding = ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(injections[3]);
    auto invalidStart = arguments.nextId == 0 || preceding > ~ulong(0) - arguments.nextId;
    auto firstId = invalidStart ? 0ul : arguments.nextId + preceding;
    auto exhausted = count != 0 && (firstId == 0 || ulong(count - 1) > ~ulong(0) - firstId);
    if (index == last)
    {
        result[0] = exhausted ? 0u : count;
        result[1] = exhausted ? 1u : 0u;
    }
    if (exhausted)
    {
        attackerAddEnergy(&energies[index].usableEnergy, results[index].radiatedEnergy);
        results[index].radiatedEnergy = 0.0f;
        return;
    }
    if (flags[index] != 0)
    {
        auto destination = offsets[index];
        auto id = firstId + ulong(destination);
        output[destination] = proposals[index];
        metadata[destination] = {id, INVALID_INDEX, 1u};
        randomStates[destination] = makeRandom(arguments.randomSeed ^ id, id);
    }
}
