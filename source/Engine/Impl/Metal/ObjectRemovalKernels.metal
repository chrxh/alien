#include "MetalMath.h"

static_assert(sizeof(ObjectCompactionParameters) == 16, "Object compaction layout must match the host");

kernel void processVoids(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device CellStateData* cells [[buffer(3)]],
    device const SignalCellData* signals [[buffer(4)]],
    device ObjectEnergy* energies [[buffer(5)]],
    device uint* executed [[buffer(6)]],
    constant CellFunctionParameters& arguments [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    executed[index] = 0u;
    if (signals[index].type != SIGNAL_VOID_CELL || !signalCellReady(index, properties, cells))
    {
        return;
    }
    executed[index] = 1u;
    auto object = particles[index];
    uint count = 0;
    for (uint i = 0; i < object.connectionCount; ++i)
    {
        auto other = connections[object.connectionStart + i].particleIndex;
        count += properties[other].type == CELL_PARTICLE && signals[other].type != SIGNAL_VOID_CELL ? 1u : 0u;
    }
    if (count != 0)
    {
        auto total = energies[index].energy + energies[index].usableEnergy;
        if ((cells[index].flags & BIOLOGY_CONSTRUCTOR) != 0)
        {
            total += cells[index].constructorReservedEnergy;
        }
        auto amount = total / float(count);
        for (uint i = 0; i < object.connectionCount; ++i)
        {
            auto other = connections[object.connectionStart + i].particleIndex;
            if (properties[other].type == CELL_PARTICLE && signals[other].type != SIGNAL_VOID_CELL)
            {
                attackerAddEnergy(&energies[other].usableEnergy, amount);
            }
        }
        energies[index].energy = 0.0f;
        energies[index].usableEnergy = 0.0f;
        if ((cells[index].flags & BIOLOGY_CONSTRUCTOR) != 0)
        {
            cells[index].constructorReservedEnergy = 0.0f;
        }
    }
    cells[index].state = BIOLOGY_INSTANT_DYING;
}

kernel void restoreVoidMuscleAngles(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device Connection* connections [[buffer(2)]],
    device const SignalCellData* signals [[buffer(3)]],
    device MuscleCellData* muscles [[buffer(4)]],
    device const uint* executed [[buffer(5)]],
    constant CellFunctionParameters& arguments [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount)
    {
        return;
    }
    auto pivot = particles[index];
    for (uint i = 0; i < pivot.connectionCount; ++i)
    {
        auto other = connections[pivot.connectionStart + i].particleIndex;
        if (properties[other].type != CELL_PARTICLE || signals[other].type != SIGNAL_MUSCLE_CELL
            || muscles[other].mode > MUSCLE_ANGLE_BENDING || muscles[other].initialValue == BIOLOGY_UNSET_FRONT_ANGLE)
        {
            continue;
        }
        auto muscle = particles[other];
        if (muscle.connectionCount == 0 || connections[muscle.connectionStart].particleIndex != index)
        {
            continue;
        }
        bool restore = false;
        for (uint j = 0; j < muscle.connectionCount; ++j)
        {
            restore = restore || executed[connections[muscle.connectionStart + j].particleIndex] != 0;
        }
        if (!restore)
        {
            continue;
        }
        device float& angle = connections[pivot.connectionStart + i].angleFromPrevious;
        device float& nextAngle = connections[pivot.connectionStart + (i + 1u) % pivot.connectionCount].angleFromPrevious;
        auto initial = muscles[other].initialValue;
        auto difference = initial - angle;
        auto available = max(0.0f, nextAngle - 1.0e-4f);
        if (difference > available)
        {
            angle += available;
            nextAngle -= available;
        }
        else
        {
            angle = initial;
            nextAngle -= difference;
        }
        muscles[other].initialValue = BIOLOGY_UNSET_FRONT_ANGLE;
    }
}

kernel void proposeCellRemoval(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device CellStateData* cells [[buffer(2)]],
    device const SignalCellData* signals [[buffer(3)]],
    device ObjectEnergy* energies [[buffer(4)]],
    device RandomState* randomStates [[buffer(5)]],
    device uint* removalFlags [[buffer(6)]],
    device uint* emissionFlags [[buffer(7)]],
    device EnergyParticle* proposals [[buffer(8)]],
    device const RadiationSource* sources [[buffer(9)]],
    device const uint* activeSources [[buffer(10)]],
    device atomic_uint* removalCount [[buffer(11)]],
    device const Layer* layers [[buffer(12)]],
    constant CellDecayParameters& arguments [[buffer(13)]],
    uint index [[thread_position_in_grid]])
{
    constant RadiationParameters& radiation = arguments.radiation;
    if (index >= radiation.objectCount)
    {
        return;
    }
    removalFlags[index] = 0u;
    emissionFlags[index] = 0u;
    auto type = properties[index].type;
    if ((type != CELL_PARTICLE && type != FREE_CELL_PARTICLE) || (particles[index].flags & STATIC_PARTICLE) != 0)
    {
        return;
    }
    auto random = randomStates[index];
    auto remove = type == CELL_PARTICLE && (cells[index].state == BIOLOGY_INSTANT_DYING || (cells[index].flags & BIOLOGY_STRUCTURAL_DELETION) != 0);
    if ((arguments.flags & GENERAL_CELL_DECAY) != 0 && !remove)
    {
        auto color = properties[index].color;
        auto minimum = arguments.minEnergy[color];
        auto probability = arguments.deathProbability[color];
        for (uint layer = 0; layer < radiation.physics.layerCount; ++layer)
        {
            auto weight = layerWeight(layers[layer], particles[index].position, radiation.physics.worldSize);
            if ((layers[layer].flags & LAYER_MIN_CELL_ENERGY_ENABLED) != 0)
            {
                minimum = minimum * weight + layers[layer].minCellEnergy[color] * (1.0f - weight);
            }
            if ((layers[layer].flags & LAYER_CELL_DEATH_PROBABILITY_ENABLED) != 0)
            {
                probability = probability * weight + layers[layer].cellDeathProbability[color] * (1.0f - weight);
            }
        }
        if (type == CELL_PARTICLE)
        {
            if (cells[index].state == BIOLOGY_DYING)
            {
                auto draw = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
                remove = draw <= probability || (arguments.flags & PREVIEW_CELL_DECAY) != 0;
            }
            auto maximumAge = arguments.maxCellAge[color];
            if (energies[index].usableEnergy < minimum || (maximumAge > 0 && energies[index].age > uint(maximumAge)))
            {
                cells[index].state = BIOLOGY_DYING;
                energies[index].flags &= ~uint(ENERGY_UNDER_CONSTRUCTION);
            }
        }
        else
        {
            if (energies[index].energy < minimum)
            {
                auto draw = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
                remove = draw <= probability;
            }
            auto maximumAge = arguments.maxFreeCellAge[color];
            remove = remove || (maximumAge > 0 && energies[index].age > uint(maximumAge));
        }
    }
    randomStates[index] = random;
    if (!remove)
    {
        return;
    }
    removalFlags[index] = 1u;
    atomic_fetch_add_explicit(removalCount, 1u, memory_order_relaxed);
    auto amount = energies[index].energy;
    if (type == CELL_PARTICLE)
    {
        amount += energies[index].usableEnergy;
        if ((cells[index].flags & BIOLOGY_CONSTRUCTOR) != 0)
        {
            amount += cells[index].constructorReservedEnergy;
        }
        if (signals[index].type == SIGNAL_DEPOT_CELL)
        {
            amount += signals[index].depotStored;
        }
    }
    auto position = particles[index].position;
    auto velocity = particles[index].velocity;
    routeRadiationThroughSource(sources, activeSources, radiation.sourceCount, position, velocity, random);
    proposals[index] = {wrapPosition(position, radiation.physics.worldSize), velocity, amount, properties[index].color};
    emissionFlags[index] = radiation.backflowEnabled != 0 || amount > 1.0e-4f ? 1u : 0u;
    randomStates[index] = random;
}

kernel void commitCellRemoval(
    device const EnergyParticle* proposals [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* radiation [[buffer(3)]],
    device const uint* splits [[buffer(4)]],
    device const uint* inflow [[buffer(5)]],
    device const uint* injections [[buffer(6)]],
    device const uint* attacks [[buffer(7)]],
    device const uint* muscles [[buffer(8)]],
    device const uint* removalFlags [[buffer(9)]],
    device const CellStateData* cells [[buffer(10)]],
    device CreatureStateData* creatures [[buffer(11)]],
    device EnergyParticle* output [[buffer(12)]],
    device EnergyMetadata* metadata [[buffer(13)]],
    device RandomState* randomStates [[buffer(14)]],
    device uint* result [[buffer(15)]],
    device const uint* removalCount [[buffer(16)]],
    device const ParticleProperties* properties [[buffer(17)]],
    constant RadiationParameters& arguments [[buffer(18)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.objectCount)
    {
        return;
    }
    auto last = arguments.objectCount - 1u;
    auto count = offsets[last] + flags[last];
    auto preceding = ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(injections[3]) + ulong(attacks[0]) + ulong(muscles[0]);
    auto invalidStart = arguments.nextId == 0 || preceding > ~ulong(0) - arguments.nextId;
    auto firstId = invalidStart ? 0ul : arguments.nextId + preceding;
    auto exhausted = count != 0 && (firstId == 0 || ulong(count - 1u) > ~ulong(0) - firstId);
    auto aborted = exhausted || radiation[1] != 0 || splits[1] != 0 || inflow[1] != 0 || injections[1] != 0 || attacks[1] != 0 || muscles[1] != 0;
    if (index == last)
    {
        result[0] = aborted ? 0u : count;
        result[1] = aborted ? 1u : 0u;
        result[2] = aborted ? 0u : removalCount[0];
    }
    if (aborted)
    {
        return;
    }
    if (removalFlags[index] != 0 && properties[index].type == CELL_PARTICLE && (cells[index].flags & BIOLOGY_STRUCTURAL_DELETION) == 0)
    {
        auto numberOfCells = reinterpret_cast<device atomic_uint*>(&creatures[cells[index].creatureIndex].numCells);
        atomic_fetch_sub_explicit(numberOfCells, 1u, memory_order_relaxed);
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

kernel void makeObjectSurvivorFlags(
    device const uint* removed [[buffer(0)]],
    device uint* live [[buffer(1)]],
    constant ObjectCompactionParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count)
    {
        live[index] = index >= arguments.originalCount || removed[index] == 0 ? 1u : 0u;
    }
}

kernel void remapCompactedAbsorptionHistory(
    device EnergyMetadata* metadata [[buffer(0)]],
    device const uint* live [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    constant ObjectCompactionParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    auto receiver = metadata[index].lastAbsorbedObject;
    if (receiver != INVALID_INDEX)
    {
        metadata[index].lastAbsorbedObject = receiver >= arguments.originalCount || live[receiver] == 0
            ? uint(INVALID_INDEX) : offsets[receiver];
    }
}

kernel void collectRemovedNeuralNetworks(
    device const uint* networkIndices [[buffer(0)]],
    device const uint* live [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device uint* released [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count && live[index] == 0)
    {
        released[index - offsets[index]] = networkIndices[index];
    }
}

kernel void collectRemovedPackedCells(
    device const uint* storage [[buffer(0)]],
    device const uint* live [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device uint* released [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count && live[index] == 0)
    {
        released[index - offsets[index]] = storage[PACKED_CELL_HEADER_WORDS + index];
    }
}

kernel void scatterObjectPlane(
    device const uint* input [[buffer(0)]],
    device uint* output [[buffer(1)]],
    device const uint* live [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count - arguments.sourceStart)
    {
        return;
    }
    index += arguments.sourceStart;
    if (index < arguments.count && live[index] != 0)
    {
        auto destination = offsets[index] - offsets[arguments.sourceStart];
        for (uint i = 0; i < arguments.strideWords; ++i)
        {
            output[ulong(destination) * arguments.strideWords + i] = input[ulong(index) * arguments.strideWords + i];
        }
    }
}

kernel void restoreCompactedObjectPlane(
    device const uint* input [[buffer(0)]],
    device uint* output [[buffer(1)]],
    device const uint* live [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    auto destinationStart = offsets[arguments.sourceStart];
    auto last = arguments.count - 1;
    auto count = offsets[last] + live[last] - destinationStart;
    if (index < count)
    {
        for (uint i = 0; i < arguments.strideWords; ++i)
        {
            output[ulong(destinationStart + index) * arguments.strideWords + i] = input[ulong(index) * arguments.strideWords + i];
        }
    }
}

kernel void scatterPackedCellIndices(
    device const uint* input [[buffer(0)]],
    device uint* output [[buffer(1)]],
    device const uint* live [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count - arguments.sourceStart)
    {
        return;
    }
    index += arguments.sourceStart;
    if (index < arguments.count && live[index] != 0)
    {
        auto destination = offsets[index] - offsets[arguments.sourceStart];
        output[destination] = input[PACKED_CELL_HEADER_WORDS + index];
    }
}

kernel void restorePackedCellIndices(
    device const uint* input [[buffer(0)]],
    device uint* output [[buffer(1)]],
    device const uint* live [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    constant ObjectCompactionParameters& arguments [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    auto destinationStart = offsets[arguments.sourceStart];
    auto last = arguments.count - 1;
    auto count = offsets[last] + live[last] - destinationStart;
    if (index < count)
    {
        output[PACKED_CELL_HEADER_WORDS + destinationStart + index] = input[index];
    }
}

kernel void compactObjectConnections(
    device const Particle* inputParticles [[buffer(0)]],
    device const Connection* inputConnections [[buffer(1)]],
    device uint* scratch [[buffer(2)]],
    device const uint* live [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device atomic_uint* counters [[buffer(5)]],
    constant ObjectCompactionParameters& arguments [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count - arguments.sourceStart)
    {
        return;
    }
    index += arguments.sourceStart;
    if (live[index] == 0)
    {
        return;
    }
    auto object = inputParticles[index];
    auto destination = offsets[index];
    auto localDestination = destination - offsets[arguments.sourceStart];
    auto start = localDestination * CONNECTION_LIMIT;
    auto particles = reinterpret_cast<device Particle*>(scratch);
    auto connections = reinterpret_cast<device Connection*>(scratch + arguments.strideWords);
    for (uint i = 0; i < CONNECTION_LIMIT; ++i)
    {
        connections[start + i] = {};
    }
    uint remaining = 0;
    float carried = 0.0f;
    for (uint i = 0; i < object.connectionCount; ++i)
    {
        auto connection = inputConnections[object.connectionStart + i];
        if (live[connection.particleIndex] == 0)
        {
            carried += connection.angleFromPrevious;
        }
        else
        {
            connection.particleIndex = offsets[connection.particleIndex];
            connection.angleFromPrevious += carried;
            carried = 0.0f;
            connections[start + remaining++] = connection;
        }
    }
    if (remaining != 0)
    {
        connections[start].angleFromPrevious += carried;
    }
    object.connectionStart = destination * CONNECTION_LIMIT;
    object.connectionCount = remaining;
    particles[localDestination] = object;
    atomic_fetch_add_explicit(&counters[7], remaining, memory_order_relaxed);
}

kernel void restoreCompactedObjectConnections(
    device const uint* scratch [[buffer(0)]],
    device Particle* particles [[buffer(1)]],
    device Connection* connections [[buffer(2)]],
    device const uint* live [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    constant ObjectCompactionParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    auto destinationStart = offsets[arguments.sourceStart];
    auto last = arguments.count - 1u;
    auto count = offsets[last] + live[last] - destinationStart;
    if (index < count)
    {
        auto inputParticles = reinterpret_cast<device const Particle*>(scratch);
        auto inputConnections = reinterpret_cast<device const Connection*>(scratch + arguments.strideWords);
        auto destination = destinationStart + index;
        particles[destination] = inputParticles[index];
        for (uint i = 0; i < CONNECTION_LIMIT; ++i)
        {
            connections[destination * CONNECTION_LIMIT + i] = inputConnections[index * CONNECTION_LIMIT + i];
        }
    }
}

kernel void countCompactedCellFunctions(
    device const ParticleProperties* properties [[buffer(0)]],
    device const SignalCellData* signals [[buffer(1)]],
    device uint* sensorFlags [[buffer(2)]],
    device atomic_uint* counters [[buffer(3)]],
    device InjectorResult* injections [[buffer(4)]],
    device const uint* live [[buffer(5)]],
    device const uint* offsets [[buffer(6)]],
    constant ObjectCompactionParameters& arguments [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count)
    {
        return;
    }
    sensorFlags[index] = 0u;
    if (injections[index].succeeded != 0 && injections[index].target < arguments.originalCount)
    {
        auto target = injections[index].target;
        injections[index].target = live[target] != 0 ? offsets[target] : INVALID_INDEX;
    }
    if (properties[index].type != CELL_PARTICLE)
    {
        return;
    }
    auto type = signals[index].type;
    sensorFlags[index] = type == SIGNAL_SENSOR_CELL ? 1u : 0u;
    if (type == SIGNAL_SENSOR_CELL)
    {
        atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    }
    else if (type == SIGNAL_ATTACKER_CELL)
    {
        atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
    }
    else if (type == SIGNAL_INJECTOR_CELL)
    {
        atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
    }
    else if (type == SIGNAL_MUSCLE_CELL)
    {
        atomic_fetch_add_explicit(&counters[3], 1u, memory_order_relaxed);
    }
    else if (type == SIGNAL_COMMUNICATOR_CELL)
    {
        auto sender = signals[index].mode == COMMUNICATOR_SENDER;
        atomic_fetch_add_explicit(&counters[sender ? 4 : 5], 1u, memory_order_relaxed);
        if (sender)
        {
            atomic_fetch_max_explicit(&counters[6], signals[index].senderRange, memory_order_relaxed);
        }
    }
}

kernel void indexCompactedSensors(
    device const uint* flags [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    constant ObjectCompactionParameters& arguments [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count && flags[index] != 0)
    {
        indices[offsets[index]] = index;
    }
}

kernel void invalidateCompactedSensorTags(
    device SensorDetectionData* detections [[buffer(0)]],
    constant ObjectCompactionParameters& arguments [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.count)
    {
        detections[index] = {INVALID_INDEX, 0u, 0u, 0u};
    }
}
