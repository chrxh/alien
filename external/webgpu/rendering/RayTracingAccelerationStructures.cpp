#include <Rendering/Impl/RayTracingResources.h>

/************************************************************************/
/* WebGPU has no acceleration structures, the scene grid replaces them. */
/************************************************************************/
void _RayTracingResources::createAccelerationStructures(SceneResources&)
{
    THROW_NOT_IMPLEMENTED();
}

void _RayTracingResources::destroyAccelerationStructure(VkAccelerationStructureKHR)
{
    THROW_NOT_IMPLEMENTED();
}

void _RayTracingResources::buildScene(VkCommandBuffer, NumRenderObjects const&)
{
    THROW_NOT_IMPLEMENTED();
}
