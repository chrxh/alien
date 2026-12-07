#include "MetalMath.h"

PERLIN_NOISE_SOURCE(inline)

inline float layerWeight(device const Layer& layer, float2 position, float2 worldSize)
{
    auto delta = wrapDirection(layer.position - position, worldSize);
    float distance;
    if (layer.shape == RECTANGULAR_LAYER)
    {
        distance = length(max(float2(0.0f), abs(delta) - layer.coreRect / 2.0f));
    }
    else
    {
        distance = max(0.0f, length(delta) - layer.coreRadius);
    }
    return min(1.0f, 1.0f - layer.opacity + distance / (layer.fadeoutRadius + 1.0f));
}

inline float radialHeight(device const Layer& layer, float2 position, float2 worldSize)
{
    auto distance = length(wrapDirection(layer.position - position, worldSize));
    return sqrt(distance) * layer.forceStrength * (layer.clockwise != 0 ? 1.0f : -1.0f);
}

inline float2 layerAcceleration(device const Layer& layer, float2 position, float mass, constant Parameters& parameters)
{
    switch (layer.forceField)
    {
    case RADIAL_FORCE_FIELD:
    {
        auto base = radialHeight(layer, position, parameters.worldSize);
        auto gradient = float2(
            radialHeight(layer, position + float2(1.0f, 0.0f), parameters.worldSize) - base,
            radialHeight(layer, position + float2(0.0f, 1.0f), parameters.worldSize) - base);
        auto angle = (90.0f + layer.forceAngle) * (M_PI_F / 180.0f);
        auto sine = sin(angle);
        auto cosine = cos(angle);
        return float2(gradient.x * cosine - gradient.y * sine, gradient.x * sine + gradient.y * cosine);
    }
    case CENTRAL_FORCE_FIELD:
    {
        auto direction = wrapDirection(layer.position - position, parameters.worldSize);
        return direction * layer.forceStrength / (dot(direction, direction) + 50.0f);
    }
    case LINEAR_FORCE_FIELD:
    {
        auto angle = layer.forceAngle * (M_PI_F / 180.0f);
        return float2(sin(angle), -cos(angle)) * layer.forceStrength;
    }
    case PERLIN_FORCE_FIELD:
    {
        auto relativePosition = wrapDirection(position - layer.position, parameters.worldSize);
        auto scale = 1.0f / max(layer.noiseSpatialSize, 0.1f);
        auto sample = relativePosition * scale;
        auto time = parameters.forceFieldTimestep / max(layer.noiseTemporalSize, 1.0f);
        auto timeIndex = int(floor(time));
        auto fraction = time - float(timeIndex);
        auto seed0 = perlinHash(timeIndex);
        auto seed1 = perlinHash(timeIndex + 1);
        auto base0 = perlinNoise(sample.x, sample.y, seed0);
        auto right0 = perlinNoise(sample.x + scale, sample.y, seed0);
        auto down0 = perlinNoise(sample.x, sample.y + scale, seed0);
        auto base1 = perlinNoise(sample.x, sample.y, seed1);
        auto right1 = perlinNoise(sample.x + scale, sample.y, seed1);
        auto down1 = perlinNoise(sample.x, sample.y + scale, seed1);
        auto base = base0 + fraction * (base1 - base0);
        auto right = right0 + fraction * (right1 - right0);
        auto down = down0 + fraction * (down1 - down0);
        auto force = float2(right - base, down - base) * layer.forceStrength;
        return float2(-force.y, force.x) / mass;
    }
    default:
        return float2(0.0f);
    }
}

kernel void applyLayerForces(
    device Particle* particles [[buffer(0)]],
    device const ParticleProperties* properties [[buffer(1)]],
    device const Layer* layers [[buffer(2)]],
    constant Parameters& parameters [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= parameters.particleCount || (particles[index].flags & STATIC_PARTICLE) != 0)
    {
        return;
    }
    auto particle = particles[index];
    auto type = properties[index].type;
    auto mass = type == FLUID_PARTICLE ? 0.1f : (type == SOLID_PARTICLE ? 2.0f : 1.0f);
    float2 acceleration = float2(0.0f);
    for (uint i = 0; i < parameters.layerCount; ++i)
    {
        if ((layers[i].flags & FORCE_FIELD_ENABLED) != 0)
        {
            auto weight = layerWeight(layers[i], particle.position, parameters.worldSize);
            acceleration = acceleration * weight + layerAcceleration(layers[i], particle.position, mass, parameters) * (1.0f - weight);
        }
    }
    auto velocity = particle.velocity + acceleration;
    auto speed = length(velocity);
    if (parameters.fluidForces == 0 && speed > parameters.maxVelocity)
    {
        velocity *= parameters.maxVelocity / speed;
    }
    particles[index].velocity = velocity;
}

kernel void advanceLayers(
    device Layer* layers [[buffer(0)]],
    constant Parameters& parameters [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < parameters.layerCount)
    {
        auto velocity = layers[index].velocity;
        velocity = select(float2(0.0f), velocity, abs(velocity) > 1.0e-4f);
        layers[index].position = wrapPosition(layers[index].position + velocity * parameters.timestepSize, parameters.worldSize);
    }
}
