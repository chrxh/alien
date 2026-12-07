#include "MetalMath.h"

static_assert(sizeof(MuscleParameters) == 608 && sizeof(MuscleResult) == 16, "Muscle layouts must match the host");

inline float2 muscleRotateClockwise(float2 direction, float angle)
{
    auto radians = angle * (M_PI_F / 180.0f);
    auto sine = sin(radians);
    auto cosine = cos(radians);
    return float2(cosine * direction.x - sine * direction.y, sine * direction.x + cosine * direction.y);
}

inline void muscleAddVelocity(device Particle* particles, uint index, float2 change)
{
    auto components = reinterpret_cast<device float*>(&particles[index].velocity);
    attackerAddEnergy(&components[0], change.x);
    attackerAddEnergy(&components[1], change.y);
}

inline float muscleApplyAcceleration(uint index, float2 acceleration, device Particle* particles, device const Connection* connections)
{
    auto perCell = clamp(acceleration / 2.0f, -0.3f, 0.3f);
    muscleAddVelocity(particles, index, perCell);
    muscleAddVelocity(particles, connections[particles[index].connectionStart].particleIndex, perCell);
    return length(perCell) * 2.0f;
}

inline float2 muscleAverageDirection(uint index, device const Particle* particles, device const Connection* connections, float2 worldSize)
{
    auto object = particles[index];
    auto other = connections[object.connectionStart].particleIndex;
    return normalizedSourceDirection(wrapDirection(object.position - particles[other].position, worldSize)) / 2.0f;
}

inline float muscleExecutedFraction(float requested, float executed)
{
    return requested == 0.0f ? 0.0f : min(1.0f, abs(executed / requested));
}

inline float muscleBend(
    uint index, float activation, float target,
    device Particle* particles, device const ParticleProperties* properties, device Connection* connections,
    device CellStateData* cells, device const SignalCellData* signals, device MuscleCellData* muscles,
    device MuscleResult* results, constant MuscleParameters& arguments)
{
    if (!muscleHasValidBendingConnections(index, particles, connections))
    {
        return 0.0f;
    }
    auto bending = muscleBendingInfo(index, particles, connections);
    if (bending.pivot == INVALID_INDEX)
    {
        return 0.0f;
    }
    device MuscleCellData& muscle = muscles[index];
    auto leftSide = cells[index].frontAngle < -1.0e-4f;
    if (muscle.initialValue == BIOLOGY_UNSET_FRONT_ANGLE)
    {
        muscle.initialValue = attackerReadEnergy(&connections[bending.connection].angleFromPrevious);
        if (muscle.mode != MUSCLE_ANGLE_BENDING)
        {
            auto pivot = particles[bending.pivot];
            for (uint i = 0; i < pivot.connectionCount; ++i)
            {
                auto other = connections[pivot.connectionStart + i].particleIndex;
                if (properties[other].type != CELL_PARTICLE || signals[other].type != SIGNAL_MUSCLE_CELL)
                {
                    continue;
                }
                auto otherMuscle = muscles[other];
                if ((otherMuscle.mode == MUSCLE_AUTO_BENDING || otherMuscle.mode == MUSCLE_MANUAL_BENDING)
                    && otherMuscle.initialValue != BIOLOGY_UNSET_FRONT_ANGLE
                    && muscleBendingInfo(other, particles, connections).connection == bending.connection)
                {
                    muscle.initialValue = otherMuscle.initialValue;
                    break;
                }
            }
        }
        if (muscle.mode == MUSCLE_AUTO_BENDING)
        {
            muscle.forward = leftSide ? 0u : 1u;
        }
        else if (muscle.mode == MUSCLE_MANUAL_BENDING)
        {
            muscle.lastDelta = 0.0f;
        }
    }
    auto ratio = muscle.mode == MUSCLE_AUTO_BENDING && !leftSide ? 1.0f - muscle.ratio : muscle.ratio;
    if (muscle.mode == MUSCLE_AUTO_BENDING)
    {
        auto relative = normalizedAngle(target * 180.0f + cells[index].frontAngle, -180.0f);
        relative = normalizedAngle((leftSide ? -relative : relative) + 180.0f, -180.0f);
        auto factor = relative >= 0.0f && relative < 90.0f ? 0.0f : relative >= 90.0f ? 1.0f : clamp(-relative / 90.0f, -1.0f, 1.0f);
        activation *= factor * factor * factor;
    }
    auto angle = attackerReadEnergy(&connections[bending.connection].angleFromPrevious);
    auto nextAngle = attackerReadEnergy(&connections[bending.next].angleFromPrevious);
    auto sum = angle + nextAngle;
    auto deviation = min(muscle.initialValue, sum - muscle.initialValue) * muscle.maxDeviation / 2.0f;
    auto maximum = min(max(muscle.initialValue + deviation, 30.0f), sum - 30.0f);
    auto minimum = min(max(muscle.initialValue - deviation, 30.0f), sum - 30.0f);
    float delta;
    if (muscle.mode == MUSCLE_AUTO_BENDING)
    {
        if (angle > maximum - 1.0e-4f)
        {
            muscle.forward = activation >= 0.0f ? 1u : 0u;
        }
        if (angle < minimum + 1.0e-4f)
        {
            muscle.forward = activation < 0.0f ? 1u : 0u;
        }
        delta = muscle.forward != 0 ? -(0.05f + ratio) : 1.05f - ratio;
    }
    else if (muscle.mode == MUSCLE_MANUAL_BENDING)
    {
        delta = activation > 0.0f ? -1.05f + ratio : -0.05f - ratio;
        if (leftSide)
        {
            delta = -delta;
        }
    }
    else
    {
        delta = activation > 0.0f ? 1.05f - ratio : 0.05f + ratio;
        if (normalizedAngle(cells[index].frontAngle + 180.0f + target * 180.0f, -180.0f) < 0.0f)
        {
            delta = -delta;
        }
    }
    delta *= 0.5f * activation * float(CELL_FUNCTION_INTERVAL) / 3.0f;
    auto requested = delta;
    if (angle + delta > maximum)
    {
        delta = maximum - angle;
    }
    if (angle + delta < minimum)
    {
        delta = minimum - angle;
    }
    attackerAddEnergy(&connections[bending.connection].angleFromPrevious, delta);
    attackerAddEnergy(&connections[bending.next].angleFromPrevious, -delta);
    if (muscle.mode == MUSCLE_ANGLE_BENDING)
    {
        cells[index].frontAngle -= delta;
    }
    else
    {
        if (muscle.mode == MUSCLE_MANUAL_BENDING)
        {
            muscle.lastDelta = delta;
        }
        auto direction = muscleAverageDirection(index, particles, connections, arguments.radiation.physics.worldSize);
        direction = delta < 0.0f ? float2(-direction.y, direction.x) : float2(direction.y, -direction.x);
        auto powerRatio = muscle.mode == MUSCLE_AUTO_BENDING ? (muscle.forward != 0 ? ratio : 1.0f - ratio)
            : (activation > 0.0f ? 1.0f - ratio : ratio);
        auto power = min(5.0f, abs(delta)) * pow(powerRatio, 4.0f);
        results[index].activity = muscleApplyAcceleration(index,
            direction * power * arguments.bendingAcceleration[properties[index].color] / 10.0f, particles, connections);
    }
    return activation * muscleExecutedFraction(requested, delta);
}

inline float muscleCrawl(
    uint index, float activation, device Particle* particles, device const ParticleProperties* properties,
    device Connection* connections, device const CellStateData* cells, device MuscleCellData* muscles,
    device MuscleResult* results, constant MuscleParameters& arguments)
{
    auto object = particles[index];
    if (object.connectionCount != 1 && object.connectionCount != 2)
    {
        return 0.0f;
    }
    device MuscleCellData& muscle = muscles[index];
    auto connectionDistance = attackerReadEnergy(&connections[object.connectionStart].distance);
    auto otherIndex = connections[object.connectionStart].particleIndex;
    auto other = particles[otherIndex];
    auto displacement = wrapDirection(other.position - object.position, arguments.radiation.physics.worldSize);
    auto actualDistance = length(displacement);
    if (muscle.initialValue == BIOLOGY_UNSET_FRONT_ANGLE)
    {
        muscle.initialValue = connectionDistance;
        muscle.lastActualDistance = actualDistance;
        if (muscle.mode == MUSCLE_AUTO_CRAWLING)
        {
            muscle.forward = 1u;
        }
        else
        {
            muscle.lastDelta = 0.0f;
        }
    }
    auto deviation = clamp(muscle.maxDeviation, 0.0f, 1.0f);
    auto maximum = max(muscle.initialValue * (1.0f + deviation), 0.4f);
    auto minimum = min(max(muscle.initialValue * (1.0f - deviation), 0.4f), muscle.initialValue);
    auto forward = activation > 0.0f;
    if (muscle.mode == MUSCLE_AUTO_CRAWLING)
    {
        if (connectionDistance > maximum - 1.0e-4f)
        {
            muscle.forward = activation >= 0.0f ? 1u : 0u;
        }
        if (connectionDistance < minimum + 1.0e-4f)
        {
            muscle.forward = activation < 0.0f ? 1u : 0u;
        }
        forward = muscle.forward != 0;
    }
    auto delta = muscle.mode == MUSCLE_AUTO_CRAWLING
        ? (forward ? -1.05f + muscle.ratio : 0.05f + muscle.ratio)
        : (activation > 0.0f ? 1.05f - muscle.ratio : 0.05f + muscle.ratio);
    delta *= 0.025f * activation * float(CELL_FUNCTION_INTERVAL) / 3.0f;
    auto requested = delta;
    if (connectionDistance + delta > maximum)
    {
        delta = maximum - connectionDistance;
    }
    if (connectionDistance + delta < minimum)
    {
        delta = minimum - connectionDistance;
    }
    uint reciprocal = INVALID_INDEX;
    for (uint i = 0; i < other.connectionCount; ++i)
    {
        if (connections[other.connectionStart + i].particleIndex == index)
        {
            reciprocal = other.connectionStart + i;
            break;
        }
    }
    if (reciprocal == INVALID_INDEX)
    {
        return 0.0f;
    }
    attackerAddEnergy(&connections[object.connectionStart].distance, delta);
    attackerAddEnergy(&connections[reciprocal].distance, delta);
    if (muscle.mode == MUSCLE_MANUAL_CRAWLING)
    {
        muscle.lastDelta = delta;
    }
    auto power = min(1.0f, abs(delta)) * pow(forward ? 1.0f - muscle.ratio : muscle.ratio, 4.0f);
    auto direction = muscleAverageDirection(index, particles, connections, arguments.radiation.physics.worldSize);
    auto front = muscleRotateClockwise(displacement, cells[index].frontAngle);
    if (dot(front, direction) > 0.0f)
    {
        direction = -direction;
    }
    if ((muscle.mode == MUSCLE_AUTO_CRAWLING && !forward) || (muscle.mode == MUSCLE_MANUAL_CRAWLING && activation < 0.0f))
    {
        direction = -direction;
    }
    results[index].activity = muscleApplyAcceleration(index,
        direction * power * arguments.crawlingAcceleration[properties[index].color] / 7.0f * 3.0f, particles, connections);
    muscle.lastActualDistance = actualDistance;
    return activation * muscleExecutedFraction(requested, delta);
}

kernel void processMuscles(
    device Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device Connection* connections [[buffer(2)]],
    device CellStateData* cells [[buffer(3)]],
    device const SignalCellData* signals [[buffer(4)]],
    device const NeuralStateData* neural [[buffer(5)]],
    device ObjectEnergy* energies [[buffer(6)]],
    device MuscleCellData* muscles [[buffer(7)]],
    device MuscleResult* results [[buffer(8)]],
    device RandomState* randomStates [[buffer(9)]],
    device uint* costFlags [[buffer(10)]],
    device EnergyParticle* proposals [[buffer(11)]],
    device const RadiationSource* sources [[buffer(12)]],
    device const uint* activeSources [[buffer(13)]],
    constant MuscleParameters& arguments [[buffer(14)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.radiation.objectCount)
    {
        return;
    }
    results[index] = MuscleResult{};
    costFlags[index] = 0u;
    if (signals[index].type != SIGNAL_MUSCLE_CELL || !signalCellReady(index, properties, cells)
        || (particles[index].flags & STATIC_PARTICLE) != 0)
    {
        return;
    }
    results[index].processed = 1u;
    muscles[index].lastMovement = float2(0.0f);
    if (cells[index].frontAngle == BIOLOGY_UNSET_FRONT_ANGLE)
    {
        return;
    }
    auto activation = clamp(neural[index].activity.signals[0], -1.0f, 1.0f);
    auto target = clamp(neural[index].activity.signals[1], -1.0f, 1.0f);
    auto mode = muscles[index].mode;
    float executed;
    if (mode <= MUSCLE_ANGLE_BENDING)
    {
        executed = muscleBend(index, activation, target, particles, properties, connections, cells, signals, muscles, results, arguments);
    }
    else if (mode <= MUSCLE_MANUAL_CRAWLING)
    {
        executed = muscleCrawl(index, activation, particles, properties, connections, cells, muscles, results, arguments);
    }
    else
    {
        auto object = particles[index];
        auto reference = object.connectionCount == 0 ? float2(0.0f, -1.0f)
            : normalizedSourceDirection(wrapDirection(particles[connections[object.connectionStart].particleIndex].position - object.position,
                arguments.radiation.physics.worldSize));
        auto direction = muscleRotateClockwise(reference, cells[index].frontAngle + target * 180.0f)
            * arguments.movementAcceleration[properties[index].color] * activation * 0.0001f * float(CELL_FUNCTION_INTERVAL);
        muscleAddVelocity(particles, index, direction);
        muscles[index].lastMovement = direction;
        results[index].activity = length(direction);
        executed = activation;
    }
    results[index].executedActivation = executed;
    auto cost = arguments.energyCost[properties[index].color] * abs(executed) * float(CELL_FUNCTION_INTERVAL) / 3.0f;
    if (cost <= 0.0f)
    {
        return;
    }
    auto amount = min(attackerReadEnergy(&energies[index].usableEnergy), cost);
    auto original = attackerAddEnergy(&energies[index].usableEnergy, -amount);
    if (original < 1.0f)
    {
        attackerAddEnergy(&energies[index].usableEnergy, amount);
        return;
    }
    results[index].radiatedEnergy = amount;
    auto random = randomStates[index];
    auto velocity = particles[index].velocity * arguments.radiation.velocityMultiplier
        + float2(randomUnit(random) - 0.5f, randomUnit(random) - 0.5f) * arguments.radiation.velocityPerturbation;
    auto position = wrapPosition(particles[index].position + normalizedSourceDirection(velocity) * 1.5f - velocity, arguments.radiation.physics.worldSize);
    routeRadiationThroughSource(sources, activeSources, arguments.radiation.sourceCount, position, velocity, random);
    proposals[index] = {wrapPosition(position, arguments.radiation.physics.worldSize), velocity, amount, properties[index].color};
    costFlags[index] = arguments.radiation.backflowEnabled != 0 || amount > 1.0e-4f ? 1u : 0u;
    randomStates[index] = random;
}

kernel void commitMuscleRadiation(
    device const EnergyParticle* proposals [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* radiation [[buffer(3)]],
    device const uint* splits [[buffer(4)]],
    device const uint* inflow [[buffer(5)]],
    device const uint* injections [[buffer(6)]],
    device MuscleResult* results [[buffer(7)]],
    device ObjectEnergy* energies [[buffer(8)]],
    device EnergyParticle* output [[buffer(9)]],
    device EnergyMetadata* metadata [[buffer(10)]],
    device RandomState* randomStates [[buffer(11)]],
    device uint* result [[buffer(12)]],
    device const uint* attacks [[buffer(13)]],
    constant RadiationParameters& arguments [[buffer(14)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.objectCount)
    {
        return;
    }
    auto last = arguments.objectCount - 1;
    auto count = offsets[last] + flags[last];
    auto preceding = ulong(radiation[0]) + ulong(splits[0]) + ulong(inflow[0]) + ulong(injections[3]) + ulong(attacks[0]);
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
