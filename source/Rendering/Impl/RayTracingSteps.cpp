#include "RayTracingSteps.h"

#include <Rendering/Impl/Shaders/ShaderSources.h>

#include "VulkanContext.h"

_RayTracingStep::_RayTracingStep(RayTracingResources const& resources, bool requiresScene, bool reusedInStillPicture)
    : _RenderStep(StepParameters())
    , _resources(resources)
    , _requiresScene(requiresScene)
    , _reusedInStillPicture(reusedInStillPicture)
{}

bool _RayTracingStep::isSkipped(ExecutionParameters const& parameters) const
{
    if (_reusedInStillPicture && _resources->isRepeatedStillPictureFrame()) {
        return true;
    }
    return _requiresScene && !_RayTracingResources::isSceneNeeded(parameters._view, *parameters._simulationParameters);
}

RayTracingFrameStep _RayTracingFrameStep::create(RayTracingResources const& resources)
{
    return RayTracingFrameStep(new _RayTracingFrameStep(resources));
}

void _RayTracingFrameStep::execute(ExecutionParameters parameters)
{
    _resources->beginFrame(parameters);
}

_RayTracingFrameStep::_RayTracingFrameStep(RayTracingResources const& resources)
    : _RayTracingStep(resources, false, false)
{}

RayTracingComputeStep _RayTracingComputeStep::create(RayTracingResources const& resources, ComputeStepParameters const& parameters)
{
    return RayTracingComputeStep(new _RayTracingComputeStep(resources, parameters));
}

void _RayTracingComputeStep::execute(ExecutionParameters parameters)
{
    if (isSkipped(parameters) || (_reusedInNextFrame && _resources->isLightReused()) || (_requiresTissue && !_resources->isTissueTraced())
        || (_antiAliasing && !_resources->isAntiAliasingNeeded())) {
        return;
    }
    auto commandBuffer = parameters._renderInfo.commandBuffer;
    _resources->access(commandBuffer, _accesses);
    _resources->bindDescriptorSet(commandBuffer);
    auto const& pipeline = _pipelineWithoutTissue && !_resources->isTissueTraced() ? _pipelineWithoutTissue : _pipeline;
    pipeline->dispatch(commandBuffer, _dispatchSize(*_resources, parameters._geometryBuffers->getNumObjects()));
}

_RayTracingComputeStep::_RayTracingComputeStep(RayTracingResources const& resources, ComputeStepParameters const& parameters)
    : _RayTracingStep(resources, parameters._requiresScene, parameters._reusedInStillPicture)
    , _pipeline(resources->createPipeline(parameters._shader, parameters._workGroupSize))
    , _pipelineWithoutTissue(
          parameters._shaderWithoutTissue.empty() ? nullptr : resources->createPipeline(parameters._shaderWithoutTissue, parameters._workGroupSize))
    , _dispatchSize(parameters._dispatchSize)
    , _accesses(parameters._accesses)
    , _reusedInNextFrame(parameters._reusedInNextFrame)
    , _requiresTissue(parameters._requiresTissue)
    , _antiAliasing(parameters._antiAliasing)
{}

RayTracingSceneStep _RayTracingSceneStep::create(RayTracingResources const& resources)
{
    return RayTracingSceneStep(new _RayTracingSceneStep(resources));
}

void _RayTracingSceneStep::execute(ExecutionParameters parameters)
{
    if (isSkipped(parameters)) {
        return;
    }
    _resources->buildScene(parameters._renderInfo.commandBuffer, parameters._geometryBuffers->getNumObjects());
}

_RayTracingSceneStep::_RayTracingSceneStep(RayTracingResources const& resources)
    : _RayTracingStep(resources, true, true)
{}

RayTracingMergeStep _RayTracingMergeStep::create(RayTracingResources const& resources, StepParameters const& parameters)
{
    return RayTracingMergeStep(new _RayTracingMergeStep(resources, parameters));
}

void _RayTracingMergeStep::execute(ExecutionParameters parameters)
{
    auto& image = _resources->getOutput();
    auto& irradianceImage = _resources->getIrradianceImage();
    VulkanBarriers().add(image, ImageUsage::ShaderRead).add(irradianceImage, ImageUsage::ShaderRead).record(parameters._renderInfo.commandBuffer);
    _shader->setTexture("rayTracingTexture", image);

    auto const& view = parameters._view;
    auto const& gasGrid = _resources->getGasGrid();
    _shader->setTexture("globalLightTexture", irradianceImage);
    _shader->setVec2("globalLightStart", (view.visibleWorldRect.topLeft - gasGrid.origin) / gasGrid.nodeDistance + RealVector2D{0.5f, 0.5f});
    _shader->setVec2("globalLightExtent", toRealVector2D(view.viewSize) / (view.zoomFactor * gasGrid.nodeDistance));
    _shader->setVec2("globalLightTextureSize", toRealVector2D(irradianceImage.size));
    _shader->setFloat("globalLightStrength", _resources->getGlobalLightStrength());
    _PostProcessingRenderStep::execute(parameters);

    _resources->finishFrame();
}

_RayTracingMergeStep::_RayTracingMergeStep(RayTracingResources const& resources, StepParameters const& parameters)
    : _PostProcessingRenderStep(parameters)
    , _resources(resources)
{}
