#pragma once

#include <optional>

#include <imgui.h>

#include <Base/AlienExceptions.h>
#include <Base/Singleton.h>

#include <Data/Definitions.h>

#include <Rendering/Interface/PictureData.h>
#include <Rendering/Interface/RenderView.h>

#include "Definitions.h"
#include "RayTracingLayout.h"
#include "VulkanGeometryBuffers.h"

// Renders the simulation into the frames of the window and into pictures, by ray tracing or, if it is deactivated or not possible, by
// rasterization. The ray tracing uses the ray tracing hardware of the GPU if there is one.
class SimulationRenderer
{
    MAKE_SINGLETON(SimulationRenderer);

public:
    // The font is used for the labels of the cell types
    void setup(ImFont* labelFont);
    void shutdown();

    // Shows the simulation as background of the current frame
    void draw(RenderView const& view);

    // Throws an AlienException if the picture cannot be rendered, e.g. because the GPU memory does not suffice
    PictureData renderPicture(RenderView const& view);

    // Factor with which the bloom weights the scene
    static float getBloomSceneWeight();

    // Zoomed out, connected solids appear as smooth areas, close up the structure of their particles becomes visible
    static float getSolidDetailVisibility(RenderView const& view);

    // Time step that drives the animations of the food. It repeats with a period that the periods of all these animations divide.
    static float getAnimationTimestep(SimulationFacade const& simulationFacade);

private:
    void createRasterGraph(ImFont* labelFont);
    void createRayTracingGraph(ImFont* labelFont);
    PictureData renderPictureInternal(RenderView const& view);

    // The layout of the ray tracing is calculated first, since the engine collects the objects for the shadow grid while extracting them
    void updateGeometry(RenderView const& view);

    bool isRayTracingActive(SimulationParameters const& parameters) const;

    // Ray tracing falls back to rasterization if its resources cannot be allocated. Frames only retry once the view size has changed or the
    // scene has clearly fewer objects, so that a lack of memory does not stall every frame.
    // Selecting the ray tracing prepares its resources for the view and the parameters with which the graph is executed.
    RenderGraph const& selectGraph(RenderView const& view, SimulationParameters const& parameters, bool forPicture);

    struct RayTracingDemand
    {
        IntVector2D viewSize;
        uint64_t numSceneObjects = 0;
    };

    VulkanGeometryBuffers _geometryBuffers;
    RenderGraph _rasterGraph;
    RenderGraph _rayTracingGraph;
    RayTracingResources _rayTracingResources;
    RayTracingLayout _rayTracingLayout;
    std::optional<RayTracingDemand> _failedRayTracingDemand;

    std::optional<std::string> _memoryError;  // Of the previous frame
};
