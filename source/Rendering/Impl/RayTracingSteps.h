#pragma once

#include <functional>

#include "RayTracingResources.h"
#include "RenderSteps.h"

// The ray tracing renders the creatures as living tissue under a microscope, see Shaders/RayTracingTissueCS.h, and the
// fluids as gas around it, see Shaders/RayTracingGasShadingCS.h. The radiation sources shine, and their light forms columns of light and
// shadow behind the objects on its way, see Shaders/RayTracingGasIrradianceCS.h. The inputs are the background and the energy particles, the
// output is the light in front of the background in high dynamic range, to which the background is added after the tone mapping as in the
// rasterized view, and in the alpha channel the strength of the light of the radiation sources for the rasterized objects. Each frame is
// computed completely, except for the light in the gas, which a running simulation reuses in every second frame, see
// _RayTracingResources::isLightReused. Still pictures average several frames with jittered rays for the anti-aliasing, which reuse the
// results that do not depend on the rays.
//
// All steps but the last compute into the shared resources and have no target. The first step prepares the frame, the last step renders the
// result into its target and finishes the frame.

// Steps that compute into the shared resources. Steps that work on the scene of the objects are skipped while it is not needed, steps whose
// results do not depend on the jittered rays are skipped in the repeated frames of a still picture.
class _RayTracingStep : public _RenderStep
{
public:
    bool hasTarget() const override { return false; }

protected:
    _RayTracingStep(RayTracingResources const& resources, bool requiresScene, bool reusedInStillPicture);

    bool isSkipped(ExecutionParameters const& parameters) const;

    RayTracingResources _resources;
    bool _requiresScene = false;
    bool _reusedInStillPicture = false;
};

class _RayTracingFrameStep : public _RayTracingStep
{
public:
    static RayTracingFrameStep create(RayTracingResources const& resources);

protected:
    void execute(ExecutionParameters parameters) override;

private:
    _RayTracingFrameStep(RayTracingResources const& resources);
};

using DispatchSizeFunc = std::function<IntVector2D(_RayTracingResources const&, NumRenderObjects const&)>;

struct ComputeStepParameters
{
    // Appended to Shaders/RayTracingCommonCS.h
    MEMBER(ComputeStepParameters, std::string, shader, std::string());

    // Used instead while the tissue is not traced, so that its code does not take up registers
    MEMBER(ComputeStepParameters, std::string, shaderWithoutTissue, std::string());

    MEMBER(ComputeStepParameters, IntVector2D, workGroupSize, IntVector2D());

    // At least one invocation per element
    MEMBER(ComputeStepParameters, DispatchSizeFunc, dispatchSize, DispatchSizeFunc());

    // The barriers in between the steps follow from these accesses
    MEMBER(ComputeStepParameters, RayTracingAccesses, accesses, RayTracingAccesses());

    MEMBER(ComputeStepParameters, bool, requiresScene, false);
    MEMBER(ComputeStepParameters, bool, requiresTissue, false);

    // The result does not depend on the jittered rays of the pixels
    MEMBER(ComputeStepParameters, bool, reusedInStillPicture, false);

    // The result is part of the light in the gas
    MEMBER(ComputeStepParameters, bool, reusedInNextFrame, false);

    // The step smooths the edges of the tissue and averages the frames of still pictures, it is skipped while neither is needed
    MEMBER(ComputeStepParameters, bool, antiAliasing, false);
};

class _RayTracingComputeStep : public _RayTracingStep
{
public:
    static RayTracingComputeStep create(RayTracingResources const& resources, ComputeStepParameters const& parameters);

protected:
    void execute(ExecutionParameters parameters) override;

private:
    _RayTracingComputeStep(RayTracingResources const& resources, ComputeStepParameters const& parameters);

    RayTracingComputePipeline _pipeline;
    RayTracingComputePipeline _pipelineWithoutTissue;
    DispatchSizeFunc _dispatchSize;
    RayTracingAccesses _accesses;
    bool _reusedInNextFrame = false;
    bool _requiresTissue = false;
    bool _antiAliasing = false;
};

// Builds the acceleration structures from the boxes of the objects
class _RayTracingSceneStep : public _RayTracingStep
{
public:
    static RayTracingSceneStep create(RayTracingResources const& resources);

protected:
    void execute(ExecutionParameters parameters) override;

private:
    _RayTracingSceneStep(RayTracingResources const& resources);
};

// Merges the ray traced picture into the scene as the last step of the ray tracing
class _RayTracingMergeStep : public _PostProcessingRenderStep
{
public:
    static RayTracingMergeStep create(RayTracingResources const& resources, StepParameters const& parameters);

protected:
    void execute(ExecutionParameters parameters) override;

private:
    _RayTracingMergeStep(RayTracingResources const& resources, StepParameters const& parameters);

    RayTracingResources _resources;
};
