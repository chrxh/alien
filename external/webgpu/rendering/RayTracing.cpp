#include <Rendering/Impl/RayTracingResources.h>
#include <Rendering/Impl/RayTracingSteps.h>

/************************************************************************/
/* WebGPU has no hardware ray tracing. As the VulkanContext reports it  */
/* as unsupported, none of these functions is called.                   */
/************************************************************************/
RayTracingResources _RayTracingResources::create()
{
    return nullptr;
}

float _RayTracingResources::getTissueVisibility(RenderView const&)
{
    return 0.0f;
}

float _RayTracingResources::getBackgroundScale()
{
    return 1.0f;
}

bool _RayTracingResources::isSourceLightActive(SimulationParameters const&)
{
    return false;
}

bool _RayTracingResources::isSceneNeeded(RenderView const&, SimulationParameters const&)
{
    return false;
}

void _RayTracingResources::prepare(RenderView const&, RayTracingLayout const&, NumRenderObjects const&, SimulationParameters const&) {}

void _RayTracingResources::setStillPicture(bool) {}

void _RayTracingResources::resetImageStates() {}

RayTracingLayout::GasGrid const& _RayTracingResources::getGasGrid() const
{
    return _layout.gasGrid;
}

ShadowGridLayout const& _RayTracingResources::getShadowGrid() const
{
    return _shadowGrid;
}

IntVector2D const& _RayTracingResources::getViewSize() const
{
    return _view.size;
}

RayTracingFrameStep _RayTracingFrameStep::create(RayTracingResources const&)
{
    return nullptr;
}

RayTracingComputeStep _RayTracingComputeStep::create(RayTracingResources const&, ComputeStepParameters const&)
{
    return nullptr;
}

RayTracingSceneStep _RayTracingSceneStep::create(RayTracingResources const&)
{
    return nullptr;
}

RayTracingPresentStep _RayTracingPresentStep::create(RayTracingResources const&)
{
    return nullptr;
}
