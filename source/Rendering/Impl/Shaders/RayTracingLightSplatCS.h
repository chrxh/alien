#pragma once

#include <string_view>

namespace Shaders
{
    // Adds the objects to the light field on the gas grid, see Shaders/RayTracingLightFieldCS.h. Cells and free cells shine the more energy they
    // hold, all objects block light. Of the solids, only the rigid ones shine if they hold much energy. The activity of the neurons, which lets a
    // cell itself flash, does not change its light, so that the surroundings do not flicker.
    std::string_view const RayTracingLightSplatCS = R"(
// Light of a cell relative to its brightness. Cells with much energy shine disproportionately, so that they stand out as lamps among the
// others.
const float CellEmission = 3.5;
const float RichCellEmission = 25.0;
const float RichCellStart = 0.5;
const float RichCellEnd = 1.6;

void main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index >= frame.counts.x) {
        return;
    }
    ObjectVertex object = objects[index];
    int objectType = getObjectType(object);
    if (objectType == ObjectType_Fluid) {
        return;
    }
    float radius = objectType == ObjectType_Solid ? SolidRadius : objectType == ObjectType_FreeCell ? FreeCellRadius : CellRadius;
    float extinction = 2.0 * radius;
    vec3 emission = vec3(0.0);
    if (objectType != ObjectType_Solid || isRigid(object)) {
        vec3 color = vec3(object.color[0], object.color[1], object.color[2]);
        float objectBrightness = getBrightness(color);
        float minEmission = objectType == ObjectType_Solid ? 0.0 : CellEmission;
        float strength = mix(minEmission, RichCellEmission, smoothstep(RichCellStart, RichCellEnd, objectBrightness));
        emission = getHue(color) * (objectBrightness * strength);
    }
    addToLightField(vec2(object.pos[0], object.pos[1]), emission, extinction);
}
)";
}
