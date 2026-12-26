#pragma once

#include <string_view>

namespace Shaders
{
    // Replaces the acceleration structure on GPUs without ray tracing hardware. The rays through the pixels run vertically, so the boxes that a
    // ray hits are those that cover its position. The scene grid divides the view into slots, each of which lists the boxes that overlap it.
    // The passes are defined in front of the source: COUNT_ENTRIES counts the entries of each slot, SUM_ROWS, SUM_SLOTS and START_ENTRIES
    // derive from them where the entries of each slot start, and WRITE_ENTRIES writes the entries. Entries beyond the capacity of the buffer
    // are dropped.
    std::string_view const RayTracingSceneGridCS = R"(
// The sums of the rows lie behind the starts of the slots
const uint RowSums = uint(MaxSceneGridSlots * MaxSceneGridSlots) + 1u;

#ifdef COUNT_ENTRIES
void addEntry(uint slot, uint kind, uint primitive, vec2 lower, vec2 upper)
{
    atomicAdd(sceneGridCounters[slot], 1u);
}
#endif

// An entry consists of the kind and the index of the box and of its bounds within the slot in 255 steps, which are rounded outwards
#ifdef WRITE_ENTRIES
void addEntry(uint slot, uint kind, uint primitive, vec2 lower, vec2 upper)
{
    uint entry = atomicAdd(sceneGridCounters[slot], 1u);
    if (entry < frame.sceneGridSize.z) {
        vec4 bounds = vec4(floor(clamp(lower, 0.0, 1.0) * 255.0), ceil(clamp(upper, 0.0, 1.0) * 255.0));
        sceneGridEntries[entry] = uvec2((kind << 30) | primitive, packUnorm4x8(bounds / 255.0));
    }
}
#endif

#ifdef PER_BOX
void addBox(uint kind, uint primitive, Aabb box)
{
    vec2 lower = (vec2(box.minX, box.minY) - frame.rect.xy) / frame.sceneGrid.x;
    vec2 upper = (vec2(box.maxX, box.maxY) - frame.rect.xy) / frame.sceneGrid.x;
    uvec2 size = frame.sceneGridSize.xy;
    if (lower.x > upper.x || any(lessThan(upper, vec2(0.0))) || any(greaterThanEqual(lower, vec2(size)))) {
        return;
    }
    uvec2 first = uvec2(max(lower, vec2(0.0)));
    uvec2 last = min(uvec2(upper), size - 1u);
    for (uint y = first.y; y <= last.y; ++y) {
        for (uint x = first.x; x <= last.x; ++x) {
            vec2 corner = vec2(float(x), float(y));
            addEntry(y * size.x + x, kind, primitive, lower - corner, upper - corner);
        }
    }
}

void main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index < frame.counts.x) {
        addBox(Kind_Sphere, index, sphereAabbs[index]);
    }
    if (index < frame.counts.y) {
        addBox(Kind_Capsule, index, capsuleAabbs[index]);
    }
    if (index < frame.counts.z) {
        addBox(Kind_Triangle, index, triangleAabbs[index]);
    }
}
#endif

#ifdef SUM_ROWS
void main()
{
    uint row = gl_GlobalInvocationID.x;
    if (row >= frame.sceneGridSize.y) {
        return;
    }
    uint sum = 0u;
    for (uint x = 0u; x < frame.sceneGridSize.x; ++x) {
        sum += sceneGridCounters[row * frame.sceneGridSize.x + x];
    }
    sceneGridStarts[RowSums + row] = sum;
}
#endif

#ifdef SUM_SLOTS
void main()
{
    uint sum = 0u;
    for (uint row = 0u; row < frame.sceneGridSize.y; ++row) {
        uint rowSum = sceneGridStarts[RowSums + row];
        sceneGridStarts[RowSums + row] = sum;
        sum += rowSum;
    }
    sceneGridStarts[frame.sceneGridSize.x * frame.sceneGridSize.y] = sum;
}
#endif

// The counters become the positions of the next entries
#ifdef START_ENTRIES
void main()
{
    uint row = gl_GlobalInvocationID.x;
    if (row >= frame.sceneGridSize.y) {
        return;
    }
    uint start = sceneGridStarts[RowSums + row];
    for (uint x = 0u; x < frame.sceneGridSize.x; ++x) {
        uint slot = row * frame.sceneGridSize.x + x;
        uint numEntries = sceneGridCounters[slot];
        sceneGridStarts[slot] = start;
        sceneGridCounters[slot] = start;
        start += numEntries;
    }
}
#endif
)";
}
