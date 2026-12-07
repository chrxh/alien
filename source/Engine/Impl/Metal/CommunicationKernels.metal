#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

kernel void processDepots(
    device const ParticleProperties* properties [[buffer(0)]],
    device const CellStateData* cells [[buffer(1)]],
    device SignalCellData* data [[buffer(2)]],
    device ObjectEnergy* energies [[buffer(3)]],
    device const NeuralStateData* states [[buffer(4)]],
    constant CellFunctionParameters& arguments [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || data[index].type != SIGNAL_DEPOT_CELL || !signalCellReady(index, properties, cells))
    {
        return;
    }
    auto action = states[index].activity.signals[0];
    if (abs(action) < 0.1f)
    {
        return;
    }
    auto normal = arguments.normalCellEnergy[properties[index].color];
    if (action > 0.0f && energies[index].usableEnergy > normal)
    {
        auto amount = max(min(energies[index].usableEnergy - normal, 2.0f), 0.0f);
        auto limit = min(data[index].depotLimit, 500.0f);
        if (data[index].depotStored + amount > limit)
        {
            amount = limit - data[index].depotStored;
        }
        energies[index].usableEnergy -= amount;
        data[index].depotStored += amount;
    }
    if (action < 0.0f && data[index].depotStored > 0.0f)
    {
        auto amount = max(min(data[index].depotStored, 2.0f), 0.0f);
        energies[index].usableEnergy += amount;
        data[index].depotStored -= amount;
    }
}

kernel void snapshotCommunicationBuckets(
    device const Particle* particles [[buffer(0)]],
    device SignalCellData* data [[buffer(1)]],
    constant CellFunctionParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < arguments.physics.particleCount)
    {
        auto position = wrapPosition(particles[index].position, arguments.physics.worldSize);
        auto x = min(uint(position.x), arguments.physics.gridWidth - 1u);
        auto y = min(uint(position.y), arguments.physics.gridHeight - 1u);
        data[index].gridCell = x + y * arguments.physics.gridWidth;
    }
}

inline float2 communicationReference(uint index, device const Particle* particles, device const Connection* connections, float2 world)
{
    if (particles[index].connectionCount == 0)
    {
        return float2(0.0f, -1.0f);
    }
    auto other = connections[particles[index].connectionStart].particleIndex;
    auto direction = wrapDirection(particles[other].position - particles[index].position, world);
    auto distance = length(direction);
    return distance > 1.0e-4f ? direction / distance : float2(1.0f, 0.0f);
}

inline float communicationDistance(float signal)
{
    return 128.0f * (1.0f / min(signal, 1.0f) - 1.0f);
}

kernel void receiveCommunicationSignals(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const CellStateData* cells [[buffer(3)]],
    device const CreatureStateData* creatures [[buffer(4)]],
    device const SignalCellData* data [[buffer(5)]],
    device NeuralStateData* states [[buffer(6)]],
    device const atomic_uint* heads [[buffer(7)]],
    device const GridEntry* entries [[buffer(8)]],
    constant CellFunctionParameters& arguments [[buffer(9)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.physics.particleCount || properties[index].type != CELL_PARTICLE
        || data[index].type != SIGNAL_COMMUNICATOR_CELL || data[index].mode != COMMUNICATOR_RECEIVER
        || cells[index].frontAngle == BIOLOGY_UNSET_FRONT_ANGLE || data[index].gridCell >= arguments.physics.gridCellCount)
    {
        return;
    }
    auto receiver = data[index];
    auto oldCell = float2(float(receiver.gridCell % arguments.physics.gridWidth), float(receiver.gridCell / arguments.physics.gridWidth));
    auto scan = makeGridScan(oldCell + 0.5f, float(arguments.communicationRange), arguments.physics);
    auto receiverReferenceAngle = angleOfVector(communicationReference(index, particles, connections, arguments.physics.worldSize));
    auto output = states[index].activity;
    for (uint dy = 0; dy < scan.height; ++dy)
    {
        auto y = wrapCell(scan.origin.y + int(dy), arguments.physics.gridHeight);
        for (uint dx = 0; dx < scan.width; ++dx)
        {
            auto x = wrapCell(scan.origin.x + int(dx), arguments.physics.gridWidth);
            auto entry = atomic_load_explicit(&heads[x + y * arguments.physics.gridWidth], memory_order_relaxed);
            while (entry != INVALID_INDEX)
            {
                auto sender = entries[entry].particleIndex;
                entry = entries[entry].next;
                if (properties[sender].type != CELL_PARTICLE || data[sender].type != SIGNAL_COMMUNICATOR_CELL
                    || data[sender].mode != COMMUNICATOR_SENDER || !signalCellReady(sender, properties, cells)
                    || abs(states[sender].activity.signals[0]) < 0.1f || cells[sender].frontAngle == BIOLOGY_UNSET_FRONT_ANGLE
                    || cells[sender].creatureIndex == cells[index].creatureIndex || ((receiver.receiverColors >> properties[sender].color) & 1u) == 0)
                {
                    continue;
                }
                auto related = creatures[cells[sender].creatureIndex].lineageId == creatures[cells[index].creatureIndex].lineageId;
                if ((receiver.lineageRestriction == 1 && !related) || (receiver.lineageRestriction == 2 && related))
                {
                    continue;
                }
                auto senderCell = floor(wrapPosition(particles[sender].position, arguments.physics.worldSize));
                auto cellDelta = wrapDirection(oldCell - senderCell, arguments.physics.worldSize);
                auto range = float(data[sender].senderRange);
                if (dot(cellDelta, cellDelta) > range * range)
                {
                    continue;
                }
                auto senderSignals = states[sender].activity;
                auto reference = communicationReference(sender, particles, connections, arguments.physics.worldSize);
                auto angle = (cells[sender].frontAngle + senderSignals.signals[1] * 180.0f) * (M_PI_F / 180.0f);
                auto sine = sin(angle);
                auto cosine = cos(angle);
                auto direction = float2(reference.x * cosine - reference.y * sine, reference.x * sine + reference.y * cosine);
                auto toReceiver = wrapDirection(particles[index].position - particles[sender].position, arguments.physics.worldSize);
                if ((data[sender].flags & COMMUNICATOR_ONEWAY) != 0
                    && dot(toReceiver, direction) >= cos(100.0f * (M_PI_F / 180.0f)) * length(toReceiver))
                {
                    continue;
                }
                auto targetDirection = direction;
                float distanceSignal = 0.0f;
                if (senderSignals.signals[3] > 0.0f)
                {
                    auto distance = communicationDistance(senderSignals.signals[3]);
                    auto relative = direction * distance - toReceiver;
                    auto relativeLength = length(relative);
                    if (relativeLength > 1.0e-4f)
                    {
                        targetDirection = relative / relativeLength;
                    }
                    auto path = distance + length(toReceiver);
                    distanceSignal = 1.0f / (1.0f + path / 128.0f);
                }
                if (output.signals[3] <= 0.0f || (distanceSignal > 0.0f && communicationDistance(distanceSignal) <= communicationDistance(output.signals[3])))
                {
                    for (uint channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
                    {
                        output.signals[channel] = senderSignals.signals[channel];
                    }
                    output.signals[1] = normalizedAngle(angleOfVector(targetDirection) - receiverReferenceAngle - cells[index].frontAngle, -180.0f) / 180.0f;
                    output.signals[3] = distanceSignal;
                }
            }
        }
    }
    states[index].activity = output;
}
