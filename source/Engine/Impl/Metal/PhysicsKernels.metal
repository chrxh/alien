#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(Particle) == 32 && sizeof(Parameters) == 248 && sizeof(Layer) == 808, "Particle, parameter, and layer layouts must match the host");
static_assert(sizeof(Connection) == 12 && sizeof(GridEntry) == 8, "Index layouts must match the host");
static_assert(sizeof(AngularForces) == 16 && sizeof(IncomingConnection) == 8 && sizeof(IndexRange) == 8, "Angular force layouts must match the host");
static_assert(sizeof(ParticleProperties) == 20 && sizeof(SphResult) == 24, "SPH layouts must match the host");

kernel void resetGrid(
    device atomic_uint* heads [[buffer(0)]],
    device atomic_uint* entryCount [[buffer(1)]],
    constant Parameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.gridCellCount)
    {
        atomic_store_explicit(&heads[index], uint(INVALID_INDEX), memory_order_relaxed);
    }
    if (index == 0)
    {
        atomic_store_explicit(entryCount, 0u, memory_order_relaxed);
    }
}

kernel void fillGrid(
    device const Particle* particles [[buffer(0)]],
    device atomic_uint* heads [[buffer(1)]],
    device GridEntry* entries [[buffer(2)]],
    device atomic_uint* entryCount [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto position = wrapPosition(particles[index].position, parameters.worldSize);
    auto x = min(uint(position.x), parameters.gridWidth - 1);
    auto y = min(uint(position.y), parameters.gridHeight - 1);
    auto cell = x + y * parameters.gridWidth;
    auto slot = atomic_fetch_add_explicit(entryCount, 1u, memory_order_relaxed);
    if (slot < parameters.particleCount)
    {
        entries[slot].particleIndex = index;
        entries[slot].next = atomic_exchange_explicit(&heads[cell], slot, memory_order_relaxed);
    }
}

kernel void calculateAccelerations(
    device const Particle* particles [[buffer(0)]],
    device const Connection* connections [[buffer(1)]],
    device float2* accelerations [[buffer(2)]],
    device AngularForces* angularForces [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    float2 acceleration = parameters.externalAcceleration;
    float2 previousDisplacement = float2(0.0f);
    float previousAngle = 0.0f;
    if (parameters.angularForces != 0 && particle.connectionCount != 0)
    {
        auto previous = connections[particle.connectionStart + particle.connectionCount - 1];
        previousDisplacement = wrapDirection(particles[previous.particleIndex].position - particle.position, parameters.worldSize);
        previousAngle = angleOfVector(previousDisplacement);
    }
    for (uint i = 0; i < particle.connectionCount; ++i)
    {
        auto connection = connections[particle.connectionStart + i];
        auto other = particles[connection.particleIndex];
        auto displacement = wrapDirection(other.position - particle.position, parameters.worldSize);
        auto actualDistance = length(displacement);
        auto direction = actualDistance > 1.0e-4f ? displacement / actualDistance : float2(1.0f, 0.0f);
        auto stiffness = particle.stiffness * particle.stiffness + other.stiffness * other.stiffness;
        acceleration += direction * (actualDistance - connection.distance) * stiffness / 6.0f;
        if (parameters.angularForces != 0)
        {
            auto r1 = float2(-previousDisplacement.y, previousDisplacement.x);
            auto r2 = float2(displacement.y, -displacement.x);
            auto angle = angleOfVector(displacement);
            auto theta = normalizedAngle(angle - previousAngle, 0.0f);
            previousAngle = angle;
            if (theta < connection.angleFromPrevious)
            {
                r1 = -r1;
                r2 = -r2;
            }
            auto strength = 5.0e-4f * abs(normalizedAngle(theta - connection.angleFromPrevious, -180.0f)) * particle.stiffness * particle.stiffness;
            auto force1 = r2 * (strength / max(dot(r2, r2), 0.1f));
            auto force2 = r1 * (strength / max(dot(r1, r1), 0.1f));
            angularForces[particle.connectionStart + i] = {force1, force2};
            acceleration -= force1 + force2;
            previousDisplacement = displacement;
        }
    }
    accelerations[index] = acceleration;
}

kernel void gatherAngularForces(
    device float2* accelerations [[buffer(0)]],
    device const AngularForces* angularForces [[buffer(1)]],
    device const IndexRange* incomingRanges [[buffer(2)]],
    device const IncomingConnection* incoming [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto range = incomingRanges[index];
    float2 acceleration = accelerations[index];
    for (uint i = 0; i < range.count; ++i)
    {
        auto entry = incoming[range.start + i];
        acceleration += angularForces[entry.current].current + angularForces[entry.next].previous;
    }
    accelerations[index] = acceleration;
}

kernel void updatePositions(
    device Particle* particles [[buffer(0)]],
    device const float2* accelerations [[buffer(1)]],
    constant Parameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    auto increment = particle.velocity * parameters.timestepSize;
    if ((particle.flags & STATIC_PARTICLE) == 0)
    {
        increment += accelerations[index] * parameters.timestepSize * parameters.timestepSize / 2.0f;
    }
    particles[index].position = wrapPosition(particle.position + increment, parameters.worldSize);
}

kernel void updateVelocities(
    device Particle* particles [[buffer(0)]],
    device const float2* initialAccelerations [[buffer(1)]],
    device const float2* updatedAccelerations [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount && (particles[index].flags & STATIC_PARTICLE) == 0)
    {
        particles[index].velocity += (initialAccelerations[index] + updatedAccelerations[index]) * parameters.timestepSize / 2.0f;
    }
}

kernel void countNeighbors(
    device const Particle* particles [[buffer(0)]],
    device const atomic_uint* heads [[buffer(1)]],
    device const GridEntry* entries [[buffer(2)]],
    device uint* neighborCounts [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto position = wrapPosition(particles[index].position, parameters.worldSize);
    auto radius = int(ceil(parameters.neighborRadius));
    auto scanWidth = min(uint(2 * radius + 1), parameters.gridWidth);
    auto scanHeight = min(uint(2 * radius + 1), parameters.gridHeight);
    uint count = 0;
    for (uint dy = 0; dy < scanHeight; ++dy)
    {
        auto y = wrapCell(int(position.y) - radius + int(dy), parameters.gridHeight);
        for (uint dx = 0; dx < scanWidth; ++dx)
        {
            auto x = wrapCell(int(position.x) - radius + int(dx), parameters.gridWidth);
            auto entry = atomic_load_explicit(&heads[x + y * parameters.gridWidth], memory_order_relaxed);
            while (entry != INVALID_INDEX)
            {
                auto otherIndex = entries[entry].particleIndex;
                if (otherIndex != index)
                {
                    auto displacement = wrapDirection(particles[otherIndex].position - position, parameters.worldSize);
                    if (dot(displacement, displacement) <= parameters.neighborRadius * parameters.neighborRadius)
                    {
                        ++count;
                    }
                }
                entry = entries[entry].next;
            }
        }
    }
    neighborCounts[index] = count;
}

float sphKernel(float q)
{
    float result = 0.0f;
    if (q < 1.0f)
    {
        result = 2.0f / 3.0f - q * q + 0.5f * q * q * q;
    }
    else if (q < 2.0f)
    {
        result = (2.0f - q) * (2.0f - q) * (2.0f - q) / 6.0f;
    }
    return result * (3.0f / (2.0f * M_PI_F));
}

float sphKernelDerivative(float q)
{
    float result = 0.0f;
    if (q < 1.0f)
    {
        result = -2.0f * q + 1.5f * q * q;
    }
    else if (q < 2.0f)
    {
        result = -0.5f * (2.0f - q) * (2.0f - q);
    }
    return result * (3.0f / (2.0f * M_PI_F));
}

float sphMass(uint type)
{
    return type == FLUID_PARTICLE ? 0.1f : (type == SOLID_PARTICLE ? 2.0f : 1.0f);
}

struct GridScan
{
    int2 origin;
    uint width;
    uint height;
};

GridScan makeGridScan(float2 position, float radius, constant Parameters& parameters)
{
    auto wrapped = wrapPosition(position, parameters.worldSize);
    auto cellRadius = int(ceil(radius));
    return {
        int2(floor(wrapped)) - cellRadius,
        min(uint(2 * cellRadius + 1), parameters.gridWidth),
        min(uint(2 * cellRadius + 1), parameters.gridHeight)};
}

bool areDetached(Particle first, Particle second)
{
    return ((first.flags ^ second.flags) & DETACHED_PARTICLE) != 0;
}

kernel void calculateSph(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const atomic_uint* heads [[buffer(3)]],
    device const GridEntry* entries [[buffer(4)]],
    device const float* densities [[buffer(5)]],
    device SphResult* results [[buffer(6)]],
    constant Parameters& parameters [[buffer(7)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    auto property = properties[index];
    auto isFluid = property.type == FLUID_PARTICLE;
    auto h = parameters.smoothingLength * (isFluid ? 2.0f : 1.0f);
    auto scan = makeGridScan(particle.position, 2.0f * h, parameters);
    float2 pressure = float2(0.0f);
    float2 viscosity = float2(0.0f);
    float2 positionDelta = float2(0.0f);
    float density = 0.0f;
    float closestDistance = INFINITY;
    uint closestStatic = INVALID_INDEX;
    for (uint dy = 0; dy < scan.height; ++dy)
    {
        auto y = wrapCell(scan.origin.y + int(dy), parameters.gridHeight);
        for (uint dx = 0; dx < scan.width; ++dx)
        {
            auto x = wrapCell(scan.origin.x + int(dx), parameters.gridWidth);
            auto entry = atomic_load_explicit(&heads[x + y * parameters.gridWidth], memory_order_relaxed);
            while (entry != INVALID_INDEX)
            {
                auto otherIndex = entries[entry].particleIndex;
                entry = entries[entry].next;
                auto other = particles[otherIndex];
                auto otherProperty = properties[otherIndex];
                if (isFluid != (otherProperty.type == FLUID_PARTICLE) || areDetached(particle, other))
                {
                    continue;
                }
                auto delta = wrapDirection(particle.position - other.position, parameters.worldSize);
                auto distance = length(delta);
                auto adaptedDistance = distance;
                if ((particle.connectionCount < 3 || other.connectionCount < 3) && property.type == CELL_PARTICLE && otherProperty.type == CELL_PARTICLE
                    && property.creatureIdLow == otherProperty.creatureIdLow && property.creatureIdHigh == otherProperty.creatureIdHigh
                    && property.constructionId != otherProperty.constructionId)
                {
                    adaptedDistance *= 2.0f;
                }
                if (adaptedDistance > 2.0f * h)
                {
                    continue;
                }
                if ((other.flags & STATIC_PARTICLE) != 0)
                {
                    if (distance < closestDistance || (distance == closestDistance && otherIndex < closestStatic))
                    {
                        closestDistance = distance;
                        closestStatic = otherIndex;
                    }
                    continue;
                }
                auto mass = sphMass(otherProperty.type);
                density += mass * sphKernel(adaptedDistance / h) / (h * h);
                if (otherIndex == index)
                {
                    continue;
                }
                if ((particle.flags & STATIC_PARTICLE) == 0 && distance < parameters.minObjectDistance)
                {
                    positionDelta += delta * parameters.minObjectDistance / 5.0f;
                }
                bool connected = false;
                for (uint i = 0; i < particle.connectionCount; ++i)
                {
                    connected = connected || connections[particle.connectionStart + i].particleIndex == otherIndex;
                }
                if (!connected && adaptedDistance > 1.0e-4f)
                {
                    auto factor = densities[index] / max(1.0e-4f, densities[index] * densities[index])
                        + densities[otherIndex] / (densities[otherIndex] * densities[otherIndex]);
                    auto derivative = sphKernelDerivative(adaptedDistance / h) / (h * h * h);
                    pressure += delta / (-adaptedDistance) * factor * derivative * mass;
                    viscosity += (particle.velocity - other.velocity) / densities[otherIndex] * adaptedDistance * derivative
                        / (adaptedDistance * adaptedDistance + 0.25f) * mass;
                }
            }
        }
    }
    results[index] = {
        (pressure * parameters.pressureStrength * density + viscosity * parameters.viscosityStrength) * 2.0f,
        positionDelta,
        density,
        closestStatic};
}

kernel void applySphDisplacements(
    device Particle* particles [[buffer(0)]],
    device const SphResult* results [[buffer(1)]],
    constant Parameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount)
    {
        particles[index].position += results[index].positionDelta;
    }
}

float2 fluidBoundaryForce(float2 fluidPosition, float2 boundaryPosition, float fluidDensity, float boundaryMass, constant Parameters& parameters)
{
    auto delta = wrapDirection(fluidPosition - boundaryPosition, parameters.worldSize);
    auto distance = length(delta);
    auto h = parameters.smoothingLength * 2.0f;
    if (distance <= 1.0e-4f || distance > 2.0f * h)
    {
        return float2(0.0f);
    }
    auto derivative = sphKernelDerivative(distance / h) / (h * h * h);
    return delta / (-distance) * (2.0f / max(1.0e-4f, fluidDensity)) * derivative * boundaryMass * 0.3f * parameters.pressureStrength;
}

bool isAngleInBetween(float first, float second, float candidate)
{
    if (first == second && first != candidate)
    {
        return false;
    }
    if (candidate < first)
    {
        candidate += 360.0f;
        second += 360.0f;
    }
    if (second < candidate)
    {
        second += 360.0f;
    }
    return second - first < 360.0f;
}

kernel void calculateBoundaryForces(
    device const Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    device const atomic_uint* heads [[buffer(3)]],
    device const GridEntry* entries [[buffer(4)]],
    device const float* densities [[buffer(5)]],
    device const SphResult* sphResults [[buffer(6)]],
    device float2* forces [[buffer(7)]],
    constant Parameters& parameters [[buffer(8)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto particle = particles[index];
    auto property = properties[index];
    float2 force = float2(0.0f);
    auto scan = makeGridScan(particle.position, parameters.smoothingLength * 4.0f, parameters);
    for (uint dy = 0; dy < scan.height; ++dy)
    {
        auto y = wrapCell(scan.origin.y + int(dy), parameters.gridHeight);
        for (uint dx = 0; dx < scan.width; ++dx)
        {
            auto x = wrapCell(scan.origin.x + int(dx), parameters.gridWidth);
            auto entry = atomic_load_explicit(&heads[x + y * parameters.gridWidth], memory_order_relaxed);
            while (entry != INVALID_INDEX)
            {
                auto otherIndex = entries[entry].particleIndex;
                entry = entries[entry].next;
                auto other = particles[otherIndex];
                auto otherProperty = properties[otherIndex];
                if (otherIndex == index || areDetached(particle, other) || (property.type == FLUID_PARTICLE) == (otherProperty.type == FLUID_PARTICLE))
                {
                    continue;
                }
                if (property.type == FLUID_PARTICLE)
                {
                    force += fluidBoundaryForce(particle.position, other.position, densities[index], sphMass(otherProperty.type), parameters);
                }
                else
                {
                    force -= fluidBoundaryForce(other.position, particle.position, densities[otherIndex], sphMass(property.type), parameters);
                }
            }
        }
    }
    auto closest = sphResults[index].closestStaticParticle;
    if (closest != INVALID_INDEX)
    {
        auto fixed = particles[closest];
        bool connected = false;
        for (uint i = 0; i < fixed.connectionCount; ++i)
        {
            connected = connected || connections[fixed.connectionStart + i].particleIndex == index;
        }
        if (!connected)
        {
            float2 normal = float2(0.0f);
            if (fixed.connectionCount <= 1)
            {
                normal = wrapDirection(particle.position - fixed.position, parameters.worldSize);
            }
            else
            {
                auto angle = angleOfVector(wrapDirection(particle.position - fixed.position, parameters.worldSize));
                for (uint i = 0; i < fixed.connectionCount; ++i)
                {
                    auto first = particles[connections[fixed.connectionStart + i].particleIndex].position;
                    auto second = particles[connections[fixed.connectionStart + (i + 1) % fixed.connectionCount].particleIndex].position;
                    auto firstAngle = angleOfVector(wrapDirection(first - fixed.position, parameters.worldSize));
                    auto secondAngle = angleOfVector(wrapDirection(second - fixed.position, parameters.worldSize));
                    if (isAngleInBetween(firstAngle, secondAngle, angle))
                    {
                        auto delta = second - first;
                        normal = float2(delta.y, -delta.x);
                        break;
                    }
                }
            }
            auto relativeVelocity = particle.velocity - fixed.velocity;
            auto projection = dot(relativeVelocity, normal);
            if (projection < 0.0f)
            {
                auto distance = length(wrapDirection(particle.position - fixed.position, parameters.worldSize));
                force += -normal * 2.0f * projection / max(0.05f, dot(normal, normal)) / max(0.05f, distance);
            }
        }
    }
    forces[index] = force;
}

kernel void applyFluidForces(
    device Particle* particles [[buffer(0)]],
    device const SphResult* sphResults [[buffer(1)]],
    device const float2* boundaryForces [[buffer(2)]],
    device float* densities [[buffer(3)]],
    constant Parameters& parameters [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount)
    {
        return;
    }
    auto density = sphResults[index].density;
    densities[index] = density;
    if ((particles[index].flags & STATIC_PARTICLE) != 0)
    {
        return;
    }
    auto acceleration = (sphResults[index].force + boundaryForces[index]) / max(0.05f, density) * 0.5f;
    auto magnitude = length(acceleration);
    if (magnitude > parameters.maxAcceleration)
    {
        acceleration *= parameters.maxAcceleration / magnitude;
    }
    auto velocity = particles[index].velocity + acceleration;
    auto speed = length(velocity);
    if (speed > parameters.maxVelocity)
    {
        velocity *= parameters.maxVelocity / speed;
    }
    particles[index].velocity = velocity;
}

kernel void applyInnerFriction(
    device Particle* particles [[buffer(0)]],
    device const FrictionPair* pairs [[buffer(1)]],
    device const Connection* connections [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.frictionPairCount)
    {
        return;
    }
    auto pair = pairs[parameters.frictionPairStart + index];
    auto first = particles[pair.first];
    auto second = particles[pair.second];
    bool connected = false;
    for (uint i = 0; i < first.connectionCount; ++i)
    {
        connected = connected || connections[first.connectionStart + i].particleIndex == pair.second;
    }
    if (!connected)
    {
        return;
    }
    if (((first.flags | second.flags) & STATIC_PARTICLE) != 0)
    {
        return;
    }
    auto displacement = first.position - second.position;
    auto distance = length(displacement);
    if (distance > 1.0e-4f)
    {
        auto direction = displacement / distance;
        auto delta = direction * parameters.innerFriction * dot(first.velocity - second.velocity, direction) * 0.5f;
        particles[pair.first].velocity = first.velocity - delta;
        particles[pair.second].velocity = second.velocity + delta;
    }
}

kernel void applyFriction(
    device Particle* particles [[buffer(0)]],
    device const Layer* layers [[buffer(1)]],
    constant Parameters& parameters [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.particleCount && (particles[index].flags & STATIC_PARTICLE) == 0)
    {
        auto friction = parameters.friction;
        for (uint i = 0; i < parameters.layerCount; ++i)
        {
            if ((layers[i].flags & LAYER_FRICTION_ENABLED) != 0)
            {
                auto weight = layerWeight(layers[i], particles[index].position, parameters.worldSize);
                friction = friction * weight + layers[i].friction * (1.0f - weight);
            }
        }
        particles[index].velocity *= 1.0f - friction;
    }
}
