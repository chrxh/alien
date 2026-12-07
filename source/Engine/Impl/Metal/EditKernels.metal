#include "MetalMath.h"

kernel void editSelectedEntities(
    device Particle* particles [[buffer(0)]],
    device ParticleProperties* properties [[buffer(1)]],
    device float* densities [[buffer(2)]],
    device EnergyParticle* energies [[buffer(3)]],
    device UInt const* objects [[buffer(4)]],
    device UInt const* selectedEnergies [[buffer(5)]],
    constant SelectionEditData& edit [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index < edit.objectCount)
    {
        auto object = objects[index];
        if (edit.operation == SELECTION_EDIT_COLOR)
        {
            properties[object].color = edit.value;
        }
        else if (edit.operation == SELECTION_EDIT_VELOCITY)
        {
            particles[object].velocity = edit.velocity;
        }
        else
        {
            auto flag = edit.operation == SELECTION_EDIT_STICKY ? STICKY_PARTICLE
                : edit.operation == SELECTION_EDIT_STATIC ? STATIC_PARTICLE : DETACHED_PARTICLE;
            if (flag == STATIC_PARTICLE && (particles[object].flags & STATIC_PARTICLE) != 0 && edit.value == 0)
            {
                densities[object] = 1.0f;
            }
            particles[object].flags = edit.value != 0 ? particles[object].flags | flag : particles[object].flags & ~flag;
        }
    }
    if (index < edit.energyCount)
    {
        auto energy = selectedEnergies[index];
        if (edit.operation == SELECTION_EDIT_COLOR)
        {
            energies[energy].color = edit.value;
        }
        else if (edit.operation == SELECTION_EDIT_VELOCITY)
        {
            energies[energy].velocity = edit.velocity;
        }
    }
}

kernel void transformSelectedEntities(
    device Particle* particles [[buffer(0)]],
    device EnergyParticle* energies [[buffer(1)]],
    device SelectionPosition const* objects [[buffer(2)]],
    device SelectionPosition const* selectedEnergies [[buffer(3)]],
    constant SelectionTransform& edit [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    auto sine = sin(edit.angle);
    auto cosine = cos(edit.angle);
    if (index < edit.objectCount)
    {
        auto selected = objects[index];
        auto relative = selected.position - edit.center;
        auto rotated = float2(cosine * relative.x - sine * relative.y, sine * relative.x + cosine * relative.y);
        if (edit.angle != 0 || any(edit.translation != float2(0)))
        {
            particles[selected.index].position = wrapPosition(rotated + edit.center + edit.translation, edit.worldSize);
        }
        if (edit.setVelocity != 0)
        {
            particles[selected.index].velocity = edit.velocity;
        }
        if (edit.setAngularVelocity != 0)
        {
            particles[selected.index].velocity = float2(-relative.y, relative.x) * edit.angularVelocity;
        }
    }
    if (index < edit.energyCount)
    {
        auto selected = selectedEnergies[index];
        auto relative = selected.position - edit.center;
        auto rotated = float2(cosine * relative.x - sine * relative.y, sine * relative.x + cosine * relative.y);
        if (edit.angle != 0 || any(edit.translation != float2(0)))
        {
            energies[selected.index].position = wrapPosition(rotated + edit.center + edit.translation, edit.worldSize);
        }
        if (edit.setVelocity != 0)
        {
            energies[selected.index].velocity = edit.velocity;
        }
    }
}

inline float distanceToDragSegment(float2 position, constant DragForce& edit)
{
    auto segment = edit.end - edit.start;
    auto squaredLength = dot(segment, segment);
    if (squaredLength < 1.0e-10f)
    {
        return edit.radius + 1.0f;
    }
    auto t = dot(position - edit.start, segment) / squaredLength;
    return t < 0 || t > 1 ? edit.radius + 1.0f : length(position - edit.start - t * segment);
}

kernel void applyDragForce(
    device Particle* particles [[buffer(0)]],
    device EnergyParticle* energies [[buffer(1)]],
    constant DragForce& edit [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index < edit.objectCount)
    {
        auto particle = particles[index];
        auto position = edit.start + wrapDirection(particle.position - edit.start, edit.worldSize);
        if ((particle.flags & STATIC_PARTICLE) == 0 && distanceToDragSegment(position, edit) < edit.radius)
        {
            particles[index].velocity += edit.force;
        }
    }
    if (index < edit.energyCount && distanceToDragSegment(energies[index].position, edit) < edit.radius)
    {
        energies[index].velocity += edit.force;
    }
}
