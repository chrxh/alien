#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <Engine/Interface/GeometryBuffers.h>

#include "RayTracingComputePipeline.h"
#include "RayTracingLayout.h"
#include "RenderSteps.h"

// Resources of the ray tracing steps, see RayTracingSteps.h, which the steps access by these names
enum class RayTracingResource
{
    Spheres,
    SphereAabbs,
    CapsuleAabbs,
    TriangleAabbs,
    ShadowCasters,
    GasAccumulation,
    GasIntermediate,
    LightFieldAccumulation,
    OcclusionAccumulation,
    SceneGridCounters,
    SceneGridStarts,
    SceneGridEntries,

    // Top level acceleration structure or the starts and the entries of the scene grid
    Scene,

    GasImage,
    GasIrradiance,
    ShadowGridImage,
    OcclusionImage,
    LightFieldImage,
    LightCascadeImage0,
    LightCascadeImage1,
    SceneColor,
    AntiAliased,
    PreviousAntiAliased,
};

enum class RayTracingAccess
{
    Read,
    ReadWrite,

    // Clears the used part of a buffer to zero before the step reads and writes it
    Clear,
};

using RayTracingAccesses = std::vector<std::pair<RayTracingResource, RayTracingAccess>>;

// Holds the resources that the ray tracing steps share within a frame and across frames. All compute steps use the same descriptor set, which
// refers to all resources and is written once per frame.
class _RayTracingResources
{
public:
    static RayTracingResources create();
    ~_RayTracingResources();

    // Zoomed out, the rasterized objects replace the tissue, so that the view keeps the details of the rasterized view. They match the
    // brightness of the tissue, see SimulationRenderer.
    static float getTissueVisibility(RenderView const& view);

    // The background is scaled by the inverse of the factor with which the bloom weights the scene, see SimulationRenderer
    static float getBackgroundScale();

    // Radiation sources shine with a brightness above 0
    static bool isSourceLightActive(SimulationParameters const& parameters);

    // The objects form a scene for the tissue and for the shadows of the light of the radiation sources
    static bool isSceneNeeded(RenderView const& view, SimulationParameters const& parameters);

    // Allocates the resources for the view, its layout and the visible objects, before the commands of the frames with this view and these
    // parameters are recorded. A lack of memory thus surfaces without leaving a partially recorded frame behind.
    void prepare(RenderView const& view, RayTracingLayout const& layout, NumRenderObjects const& numObjects, SimulationParameters const& parameters);

    // Successive frames of a still picture are averaged with rays jittered within the pixels, each change starts a new average
    void setStillPicture(bool value);

    // The frames of a still picture after the first one reuse the results that do not depend on the jittered rays
    bool isRepeatedStillPictureFrame() const;

    // While the simulation runs, every second frame reuses the light in the gas of the frame before, which thus follows the moving objects
    // with a delay of a few time steps at most. The light is computed anew whenever anything else that it depends on changes.
    bool isLightReused() const;

    // The tissue is traced while it is visible
    bool isTissueTraced() const;

    // The anti-aliasing smooths the edges of the tissue and averages the frames of still pictures
    bool isAntiAliasingNeeded() const;

    void resetImageStates();

    // The pipelines share the layout of the descriptor set
    RayTracingComputePipeline createPipeline(std::string const& source, IntVector2D const& workGroupSize) const;

    // Called by the first and the last step of a frame, after prepare. The textures of the first step are the ground and the energy particles.
    void beginFrame(ExecutionParameters const& parameters);
    void finishFrame();

    void bindDescriptorSet(VkCommandBuffer commandBuffer) const;

    // Records the clears and the barriers that the accesses of a step require
    void access(VkCommandBuffer commandBuffer, RayTracingAccesses const& accesses);

    // Builds the acceleration structures from the boxes of the objects
    void buildScene(VkCommandBuffer commandBuffer, NumRenderObjects const& numObjects);

    // Anti-aliased image of the current frame, or its scene color without anti-aliasing
    VulkanImage& getOutput();

    // Light at the nodes of the gas grid
    VulkanImage& getIrradianceImage();

    RayTracingLayout::GasGrid const& getGasGrid() const;

    // Strength of the light that everything that shines casts on its surroundings
    float getGlobalLightStrength() const;

    RayTracingLayout::SceneGrid const& getSceneGrid() const;

    // Layout of the shadow grid in the geometry buffers of the current frame
    ShadowGridLayout const& getShadowGrid() const;

    IntVector2D const& getViewSize() const;

private:
    _RayTracingResources();

    // Buffers and, with ray tracing hardware, acceleration structures for a maximum number of objects, connections and triangles
    struct SceneResources
    {
        uint64_t objectCapacity = 0;
        uint64_t capsuleCapacity = 0;
        uint64_t triangleCapacity = 0;
        VulkanBuffer spheres;
        VulkanBuffer sphereAabbs;
        VulkanBuffer capsuleAabbs;
        VulkanBuffer triangleAabbs;
        VulkanBuffer shadowCasters;
        VulkanBuffer bottomLevelBuffer;
        VulkanBuffer topLevelBuffer;
        VulkanBuffer scratchBuffer;
        VulkanBuffer instanceBuffer;
        VkAccelerationStructureKHR bottomLevel = VK_NULL_HANDLE;
        VkAccelerationStructureKHR topLevel = VK_NULL_HANDLE;
    };
    SceneResources createSceneResources(uint64_t objectCapacity, uint64_t capsuleCapacity, uint64_t triangleCapacity);
    static void destroySceneResources(SceneResources& resources, bool immediately);

    static void createAccelerationStructures(SceneResources& resources);
    static void destroyAccelerationStructure(VkAccelerationStructureKHR accelerationStructure);

    // Images of the view size, the anti-aliased images of the current and the previous frame alternate
    struct ViewResources
    {
        IntVector2D size;
        VulkanImage sceneColor;
        std::array<VulkanImage, 2> antiAliased;

        std::vector<VulkanImage*> getImages();
    };
    static ViewResources createViewResources(IntVector2D const& size);
    static void destroyViewResources(ViewResources& resources, bool immediately);

    void createFrameResources();
    void reserveSceneGridEntries(uint64_t numBoxes);

    void updateFrameConstants(
        RenderView const& view,
        NumRenderObjects const& numObjects,
        SimulationParameters const& parameters,
        SimulationFacade const& simulationFacade);
    void updateLightReuse(std::span<std::byte const> lightConstants, SimulationFacade const& simulationFacade);
    void writeDescriptorSet(VulkanGeometryBuffers const& geometryBuffers, std::vector<TextureTarget> const& textures);

    VulkanBuffer& getBuffer(RayTracingResource resource);
    VulkanImage* getImage(RayTracingResource resource);
    std::vector<VulkanImage*> getGridImages();
    VkDeviceSize getUsedSize(RayTracingResource resource) const;

    int getPrevious() const;

    bool _hardwareRayTracing = false;
    VkDescriptorSetLayout _descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout _pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSet _descriptorSet = VK_NULL_HANDLE;
    VulkanBuffer _frameConstants;

    SceneResources _scene;

    // The scene grid replaces the acceleration structures without ray tracing hardware
    VulkanBuffer _sceneGridCounters;
    VulkanBuffer _sceneGridStarts;
    VulkanBuffer _sceneGridEntries;
    uint64_t _sceneGridEntryCapacity = 0;

    ViewResources _view;
    int _current = 0;

    RayTracingLayout _layout;
    VulkanBuffer _gasAccumulation;
    VulkanBuffer _gasIntermediate;
    VulkanImage _gasImage;
    VulkanImage _gasIrradiance;

    // Emission and extinction of everything that shines or blocks light, and the cascades of the rays through it
    VulkanBuffer _lightFieldAccumulation;
    VulkanImage _lightFieldImage;
    std::array<VulkanImage, 2> _lightCascadeImages;

    ShadowGridLayout _shadowGrid;
    VulkanImage _shadowGridImage;

    // Occlusion of the extracted objects at the nodes of the gas grid and the levels of the pyramid derived from it
    VulkanBuffer _occlusionAccumulation;
    VulkanImage _occlusionImage;

    bool _stillPicture = false;
    uint32_t _numAveragedFrames = 0;
    bool _tissueTraced = true;

    // State of the frame that computed the light in the gas last
    bool _lightComputed = false;
    bool _lightReused = false;
    uint64_t _lightTimestep = 0;
    std::vector<std::byte> _lightConstants;
};
