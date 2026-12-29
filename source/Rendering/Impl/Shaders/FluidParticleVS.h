#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const FluidParticleVS = R"(
#version 450
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in float aGlow;
layout (location = 3) in vec2 aVel;

out vec3 vColor;
out vec2 vAxis;
out float vElongation;

uniform vec2 worldSize;
uniform vec2 rectUpperLeft;
uniform float zoom;
uniform float radius;
uniform vec2 viewportSize;
uniform bool onBackground;
uniform float renderScale;

// The particles of the layer, see FluidParticleSelection in SimulationRenderer.cpp. The rasterized view renders the fluids and the energy
// particles in layers of their own. The ray tracing renders the fluids itself as gas, only the cores of glowing fluids stay beside the
// energy particles. The z coordinate of fluids is 1.
const int Selection_Fluids = 0;
const int Selection_EnergyParticles = 1;
const int Selection_EnergyParticlesAndGlowCores = 2;
uniform int particleSelection;

const float CoreHiddenZoom = 2.0;
const float CoreDetailZoom = 7.0;

// The glow of the cores fades out when zooming out, the stronger the glow the later. It vanishes where the zoom times the glow falls to
// GlowCoreHiddenZoomGlow and is complete from twice that value.
const float GlowCoreHiddenZoomGlow = 0.3;
const float GlowCoreFadeZoomFactor = 2.0;

// Weak energy particles contribute to the clouds with a softly raised minimum intensity, so that crowds of them merge into visible clouds. A
// higher minimum would let a few particles passing each other flash up as a cloud.
const float MinEnergyCloudIntensity = 0.2;

// The contributions of energy particles to the clouds stretch along their way into ellipses of the same area, the faster the longer. The
// cores and points of a few pixels stay round.
const float ElongationPerSpeed = 2.5;
const float MaxElongation = 5.0;
const float MinElongatedSize = 1.5;

// The clouds are rendered at a lower resolution. Small ones are widened by about one pixel while they keep their light, so that they do not
// flicker when they move across the pixels.
const float CloudFilterSize = 2.0;

void main()
{
    vAxis = vec2(1.0, 0.0);
    vElongation = 1.0;
    float screenZoom = zoom / renderScale;
    float glow = clamp(aGlow, 0.0, 1.0);
    float glowCoreVisibility = smoothstep(GlowCoreHiddenZoomGlow, GlowCoreHiddenZoomGlow * GlowCoreFadeZoomFactor, screenZoom * glow);
    bool energyParticle = aPos.z < 0.5;
    bool hidden = particleSelection == Selection_Fluids ? energyParticle
        : particleSelection == Selection_EnergyParticles ? !energyParticle
        : !energyParticle && (onBackground || glowCoreVisibility <= 0.0);

    // Zoomed out, only glowing cores remain
    float coreVisibility = clamp((screenZoom - CoreHiddenZoom) / (CoreDetailZoom - CoreHiddenZoom), 0.0, 1.0);
    hidden = hidden || (!onBackground && max(coreVisibility, glow * glowCoreVisibility) <= 0.0);
    if (hidden) {
        gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
        gl_PointSize = 0.0;
        vColor = vec3(0.0);
        return;
    }

    // Transform world position to normalized device coordinates
    vec2 relativePos = aPos.xy - rectUpperLeft;
    vec2 screenPos = relativePos * zoom;
    vec2 ndc = (screenPos / viewportSize) * 2.0 - 1.0;
    ndc.y = -ndc.y; // Flip Y coordinate
    gl_Position = vec4(ndc, 0.0, 1.0);

    float ballSize;
    if (onBackground) {
        ballSize = 15.0;
    } else {
        ballSize = screenZoom < CoreDetailZoom ? 0.0 : 0.2;
    }

    if (onBackground) {
        vColor = aColor * mix(1.0, 4.0, glow);
    } else {
        float coreGlow = glow * glowCoreVisibility;
        ballSize = mix(ballSize, 1.0, coreGlow);
        vColor = aColor * mix(coreVisibility, 20.0, coreGlow);

        // The ray tracing shows no raster cores of fluids without glow, hence the whole core fades out with the glow
        if (particleSelection == Selection_EnergyParticlesAndGlowCores && !energyParticle) {
            vColor *= glowCoreVisibility;
        }
    }

    float size = radius * ballSize;
    if (energyParticle && onBackground) {

        // The blue component of an energy particle is its intensity, see Engine/Impl/Kernels/GeometryKernels.cu
        float intensity = max(aColor.b, 1e-4);
        vColor *= sqrt(intensity * intensity + MinEnergyCloudIntensity * MinEnergyCloudIntensity) / intensity;

        // The rows of the render targets run from the bottom to the top, hence the point coordinates run against the world y axis
        float speed = length(aVel);
        if (speed > 1e-4) {
            vAxis = vec2(aVel.x, -aVel.y) / speed;
            vElongation = mix(1.0, min(1.0 + ElongationPerSpeed * speed, MaxElongation), smoothstep(0.5, MinElongatedSize, size));
            size *= sqrt(vElongation);
        }
    }
    if (onBackground) {
        float filteredSize = sqrt(size * size + CloudFilterSize * CloudFilterSize);
        vColor *= size * size / (filteredSize * filteredSize);
        size = filteredSize;
    }
    gl_PointSize = size;
}
)";
}
