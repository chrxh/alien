#include "RayTracingResources.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ranges>
#include <format>

#include <Data/CellTypeConstants.h>

#include <Engine/Interface/SimulationFacade.h>

#include <Rendering/Impl/Shaders/ShaderSources.h>

#include "SimulationRenderer.h"
#include "VulkanContext.h"

namespace
{
    auto constexpr MinCapacity = uint64_t(4096);
    auto constexpr NumJitterPositions = 16u;

    // Between these screen zoom factors, the tissue fades in over the rasterized objects. It starts from this visibility of the transition,
    // below which it would hardly show and is not traced.
    auto constexpr TissueZoomStart = 4.0f;
    auto constexpr TissueZoomEnd = 10.0f;
    auto constexpr TissueVisibilityStart = 0.05f;

    // The light in the gas is only reused while it lags behind the objects by at most this number of time steps
    auto constexpr MaxLightDelay = uint64_t(4);

    // Between these screen zoom factors, the thin lines of the zoomed out view grow into the tissue
    auto constexpr CloseUpZoomStart = 3.0f;
    auto constexpr CloseUpZoomEnd = 12.0f;

    // The inner details of the cells appear between these screen zoom factors, the walls already with the tissue
    auto constexpr DetailZoomStart = 8.0f;
    auto constexpr DetailZoomEnd = 20.0f;

    // Layouts of the sums at the nodes of the gas grid, the sizes here and of the grids are declared for the shaders as well, see
    // createPipeline. The light field and the occlusion of the extracted objects have sums of their own, see Shaders/RayTracingCommonCS.h.
    auto constexpr GasAccumulationStride = 4;
    auto constexpr LightFieldStride = 4;
    auto constexpr OcclusionStride = 3;

    // The irradiance image holds several grids side by side, see Shaders/RayTracingCommonCS.h
    auto constexpr IrradianceRegions = 3;

    // Factor of the light in the gas at the highest fluid illumination
    auto constexpr MaxFluidIllumination = 4.0f;

    auto constexpr MaxShadowGridBlurRadius = 16;

    auto constexpr SphereSize = VkDeviceSize(80);

    // The boxes of the connections and the triangles overlap about 9 to 12 slots of the scene grid
    auto constexpr MaxSceneGridEntriesPerBox = uint64_t(16);
    auto constexpr SceneGridEntrySize = VkDeviceSize(8);

    auto constexpr ViewImageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    // Entries per capsule and per triangle in the buffer of the shadow casters, see Shaders/RayTracingCommonCS.h
    auto constexpr ShadowCasterEntrySize = VkDeviceSize(16);
    auto constexpr CapsuleShadowEntries = VkDeviceSize(2);
    auto constexpr TriangleShadowEntries = VkDeviceSize(3);

    // The levels of an occlusion pyramid lie side by side in the image of its grid, see Shaders/RayTracingCommonCS.h. Each level has exactly
    // half the size of the level before.
    IntVector2D getPyramidImageSize(int gridImageSize)
    {
        return {gridImageSize + gridImageSize / 2, gridImageSize};
    }
    auto constexpr CoarsestPyramidLevelScale = 1 << (RayTracingLayout::OcclusionLevels - 1);
    static_assert(RayTracingLayout::MaxGasNodes % CoarsestPyramidLevelScale == 0 && RayTracingLayout::MaxShadowGridNodes % CoarsestPyramidLevelScale == 0);

    // Bindings declared in Shaders/RayTracingCommonCS.h
    enum Binding_ : uint32_t
    {
        Binding_FrameConstants,
        Binding_Scene,
        Binding_Objects,
        Binding_LineIndices,
        Binding_TriangleIndices,
        Binding_Spheres,
        Binding_SphereAabbs,
        Binding_CapsuleAabbs,
        Binding_TriangleAabbs,
        Binding_SceneColor,
        Binding_AntiAliased,
        Binding_PreviousAntiAliased,
        Binding_GroundTexture,
        Binding_GasSampler,
        Binding_SceneColorSampler,
        Binding_FluidParticles,
        Binding_GasAccumulation,
        Binding_GasIntermediate,
        Binding_GasImage,
        Binding_EnergyParticleTexture,
        Binding_LightFieldAccumulation,
        Binding_GasIrradiance,
        Binding_GasIrradianceSampler,
        Binding_ShadowGridNodes,
        Binding_ShadowGridImage,
        Binding_ShadowGridSampler,
        Binding_ShadowCasters,
        Binding_OcclusionAccumulation,
        Binding_OcclusionImage,
        Binding_OcclusionSampler,
        Binding_SceneGridCounters,
        Binding_SceneGridStarts,
        Binding_SceneGridEntries,
        Binding_LightFieldImage,
        Binding_LightFieldSampler,
        Binding_LightCascadeImage0,
        Binding_LightCascadeSampler0,
        Binding_LightCascadeImage1,
        Binding_LightCascadeSampler1,
        Binding_Count
    };

    bool isBindingUsed(uint32_t binding, bool hardwareRayTracing)
    {
        switch (binding) {
        case Binding_Scene:
        case Binding_ShadowCasters:
            return hardwareRayTracing;
        case Binding_SceneGridCounters:
        case Binding_SceneGridStarts:
        case Binding_SceneGridEntries:
            return !hardwareRayTracing;
        default:
            return true;
        }
    }

    VkDescriptorType getDescriptorType(uint32_t binding)
    {
        switch (binding) {
        case Binding_FrameConstants:
            return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case Binding_Scene:
            return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        case Binding_SceneColor:
        case Binding_AntiAliased:
        case Binding_GasImage:
        case Binding_GasIrradiance:
        case Binding_ShadowGridImage:
        case Binding_OcclusionImage:
        case Binding_LightFieldImage:
        case Binding_LightCascadeImage0:
        case Binding_LightCascadeImage1:
            return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case Binding_PreviousAntiAliased:
        case Binding_GroundTexture:
        case Binding_GasSampler:
        case Binding_SceneColorSampler:
        case Binding_EnergyParticleTexture:
        case Binding_GasIrradianceSampler:
        case Binding_ShadowGridSampler:
        case Binding_OcclusionSampler:
        case Binding_LightFieldSampler:
        case Binding_LightCascadeSampler0:
        case Binding_LightCascadeSampler1:
            return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        default:
            return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
    }

    // Layouts of the uniform block FrameConstants and its struct SourceLight in Shaders/RayTracingCommonCS.h
    struct SourceLightConstants
    {
        float centerRangeShape[4];
        float color[4];
        float extent[4];
    };

    struct FrameConstants
    {
        float view[4];
        float rect[4];
        uint32_t counts[4];
        float tissue[4];
        float parameters[4];
        float gasGrid[4];
        int32_t gasSize[4];
        float lighting[4];
        float world[4];
        float shadowGrid[4];
        int32_t shadowGridSize[4];
        int32_t numSourceLights[4];
        float sceneGrid[4];
        uint32_t sceneGridSize[4];
        SourceLightConstants sourceLights[MAX_SOURCES];
    };
}

RayTracingResources _RayTracingResources::create()
{
    return RayTracingResources(new _RayTracingResources());
}

_RayTracingResources::~_RayTracingResources()
{
    auto& context = VulkanContext::get();
    if (!context.isActive()) {
        return;
    }
    destroySceneResources(_scene, false);
    destroyViewResources(_view, false);
    for (auto buffer :
         {&_frameConstants,
          &_gasAccumulation,
          &_gasIntermediate,
          &_lightFieldAccumulation,
          &_occlusionAccumulation,
          &_sceneGridCounters,
          &_sceneGridStarts,
          &_sceneGridEntries}) {
        context.destroyBufferLater(*buffer);
    }
    for (auto image : getGridImages()) {
        context.destroyImageLater(*image);
    }
    context.destroyLater([device = context.getDevice(), pipelineLayout = _pipelineLayout, descriptorSetLayout = _descriptorSetLayout] {
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    });
}

void _RayTracingResources::prepare(
    RenderView const& view,
    RayTracingLayout const& layout,
    NumRenderObjects const& numObjects,
    SimulationParameters const& parameters)
{
    CHECK(!layout.isEmpty());
    if (_frameConstants.buffer == VK_NULL_HANDLE) {
        createFrameResources();
    }

    // The descriptor set always refers to the scene, which only grows while it is needed
    auto sceneNeeded = isSceneNeeded(view, parameters);
    auto numSpheres = sceneNeeded ? numObjects.objects : 0;
    auto numCapsules = sceneNeeded ? numObjects.lineIndices / 2 : 0;
    auto numTriangles = sceneNeeded ? numObjects.triangleIndices / 3 : 0;
    if (_scene.objectCapacity == 0 || numSpheres > _scene.objectCapacity || numCapsules > _scene.capsuleCapacity || numTriangles > _scene.triangleCapacity) {
        auto grow = [](uint64_t capacity, uint64_t required) { return std::max({MinCapacity, capacity, required * 3 / 2}); };
        auto scene = createSceneResources(
            grow(_scene.objectCapacity, numSpheres), grow(_scene.capsuleCapacity, numCapsules), grow(_scene.triangleCapacity, numTriangles));
        destroySceneResources(_scene, false);
        _scene = scene;
    }
    if (!_hardwareRayTracing) {
        reserveSceneGridEntries(getTissueVisibility(view) > 0.0f ? numSpheres + numCapsules + numTriangles : 0);
    }

    _layout = layout;

    if (_view.size != view.viewSize) {
        destroyViewResources(_view, false);
        _view = createViewResources(view.viewSize);
        _current = 0;
        _numAveragedFrames = 0;
    }
}

void _RayTracingResources::setStillPicture(bool value)
{
    _stillPicture = value;
    _numAveragedFrames = 0;
    _lightComputed = false;
}

bool _RayTracingResources::isRepeatedStillPictureFrame() const
{
    return _stillPicture && _numAveragedFrames > 0;
}

bool _RayTracingResources::isLightReused() const
{
    return _lightReused;
}

bool _RayTracingResources::isTissueTraced() const
{
    return _tissueTraced;
}

bool _RayTracingResources::isAntiAliasingNeeded() const
{
    return _tissueTraced || _stillPicture;
}

void _RayTracingResources::resetImageStates()
{
    auto images = _view.getImages();
    std::ranges::copy(getGridImages(), std::back_inserter(images));
    for (auto image : images) {
        image->layout = VK_IMAGE_LAYOUT_UNDEFINED;
        image->lastStages = VK_PIPELINE_STAGE_2_NONE;
        image->lastAccesses = VK_ACCESS_2_NONE;
    }
    _numAveragedFrames = 0;
    _lightComputed = false;
}

// The sizes shared with the shaders and the work group size are declared here, so that they cannot diverge
RayTracingComputePipeline _RayTracingResources::createPipeline(std::string const& source, IntVector2D const& workGroupSize) const
{
    static_assert(sizeof(ShadowGridNodeData) == 6 * sizeof(uint32_t), "The struct ShadowGridNode in Shaders/RayTracingCommonCS.h mirrors ShadowGridNodeData");
    auto version = std::string("#version 460\n");
    if (_hardwareRayTracing) {
        version += "#extension GL_EXT_ray_query : require\n"
                   "#extension GL_KHR_shader_subgroup_clustered : require\n"
                   "#define HARDWARE_RAY_TRACING\n";
    }
    auto declarations = std::format(
        "layout(local_size_x = {}, local_size_y = {}, local_size_z = 1) in;\n"
        "const int MaxSourceLights = {};\n"
        "const float CellRadius = {:.6f};\n"
        "const float FreeCellRadius = {:.6f};\n"
        "const float SolidRadius = {:.6f};\n"
        "const float StrandHalfWidth = {:.6f};\n"
        "const int GasImageSize = {};\n"
        "const uint GasAccumulationStride = {}u;\n"
        "const uint LightFieldStride = {}u;\n"
        "const int LightFieldLevels = {};\n"
        "const uint OcclusionStride = {}u;\n"
        "const int OcclusionLevels = {};\n"
        "const int GasIrradianceImageSize = {};\n"
        "const float SourceLightSpread = {:.6f};\n"
        "const int ShadowGridImageSize = {};\n"
        "const float ShadowGridFixedPointScale = {:.6f};\n"
        "const int MaxSceneGridSlots = {};\n"
        "const float CellType_Attacker = {}.0;\n"
        "const float CellType_Digestor = {}.0;\n",
        workGroupSize.x,
        workGroupSize.y,
        MAX_SOURCES,
        RayTracedObjectSizes::CellRadius,
        RayTracedObjectSizes::FreeCellRadius,
        RayTracedObjectSizes::SolidRadius,
        RayTracedObjectSizes::StrandHalfWidth,
        RayTracingLayout::MaxGasNodes,
        GasAccumulationStride,
        LightFieldStride,
        RayTracingLayout::LightFieldLevels,
        OcclusionStride,
        RayTracingLayout::OcclusionLevels,
        RayTracingLayout::GasIrradianceImageSize,
        RayTracingLayout::SourceLightSpread,
        RayTracingLayout::MaxShadowGridNodes,
        ShadowGridNodeData::FixedPointScale,
        RayTracingLayout::MaxSceneGridSlots,
        static_cast<int>(CellType_Attacker),
        static_cast<int>(CellType_Digestor));
    return _RayTracingComputePipeline::create(version + declarations + std::string(Shaders::RayTracingCommonCS) + source, _pipelineLayout, workGroupSize);
}

void _RayTracingResources::beginFrame(ExecutionParameters const& parameters)
{
    auto const& view = parameters._view;
    CHECK(_frameConstants.buffer != VK_NULL_HANDLE && _view.size == view.viewSize);

    auto const& textures = parameters._textures;
    CHECK(textures.size() >= 2);
    VulkanBarriers()
        .add(textures.at(0)->color, ImageUsage::ShaderRead)
        .add(textures.at(1)->color, ImageUsage::ShaderRead)
        .record(parameters._renderInfo.commandBuffer);

    auto const& geometryBuffers = parameters._geometryBuffers;
    _shadowGrid = geometryBuffers->getShadowGridLayout();
    _tissueTraced = getTissueVisibility(view) > 0.0f;
    updateFrameConstants(view, geometryBuffers->getNumObjects(), *parameters._simulationParameters, parameters._simulationFacade);
    writeDescriptorSet(geometryBuffers, textures);
}

void _RayTracingResources::finishFrame()
{
    _numAveragedFrames = _stillPicture ? _numAveragedFrames + 1 : 0;
    _current = getPrevious();
}

void _RayTracingResources::bindDescriptorSet(VkCommandBuffer commandBuffer) const
{
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, _pipelineLayout, 0, 1, &_descriptorSet, 0, nullptr);
}

void _RayTracingResources::access(VkCommandBuffer commandBuffer, RayTracingAccesses const& accesses)
{
    auto clears = accesses | std::views::filter([](auto const& access) { return access.second == RayTracingAccess::Clear; }) | std::views::keys;
    if (!clears.empty()) {
        VulkanBarriers barriers;
        for (auto resource : clears) {
            barriers.add(getBuffer(resource), BufferUsage::ClearDestination);
        }
        barriers.record(commandBuffer);
        for (auto resource : clears) {
            vkCmdFillBuffer(commandBuffer, getBuffer(resource).buffer, 0, getUsedSize(resource), 0);
        }
    }

    VulkanBarriers barriers;
    for (auto const& [resource, access] : accesses) {
        auto write = access != RayTracingAccess::Read;
        if (auto image = getImage(resource)) {
            CHECK(access != RayTracingAccess::Clear);
            barriers.add(*image, write ? ImageUsage::ComputeReadWrite : ImageUsage::ComputeRead);
        } else if (resource == RayTracingResource::Scene) {
            CHECK(!write);
            if (_hardwareRayTracing) {
                barriers.add(_scene.topLevelBuffer, BufferUsage::RayQuery);
            } else {
                barriers.add(_sceneGridStarts, BufferUsage::ComputeRead).add(_sceneGridEntries, BufferUsage::ComputeRead);
            }
        } else {
            barriers.add(getBuffer(resource), write ? BufferUsage::ComputeReadWrite : BufferUsage::ComputeRead);
        }
    }
    barriers.record(commandBuffer);
}

VulkanImage& _RayTracingResources::getOutput()
{
    return isAntiAliasingNeeded() ? _view.antiAliased.at(_current) : _view.sceneColor;
}

RayTracingLayout::GasGrid const& _RayTracingResources::getGasGrid() const
{
    return _layout.gasGrid;
}

RayTracingLayout::SceneGrid const& _RayTracingResources::getSceneGrid() const
{
    return _layout.sceneGrid;
}

ShadowGridLayout const& _RayTracingResources::getShadowGrid() const
{
    return _shadowGrid;
}

IntVector2D const& _RayTracingResources::getViewSize() const
{
    return _view.size;
}

_RayTracingResources::_RayTracingResources()
    : _hardwareRayTracing(VulkanContext::get().isHardwareRayTracingSupported())
{
    auto device = VulkanContext::get().getDevice();
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    auto isUsed = [&](uint32_t binding) { return isBindingUsed(binding, _hardwareRayTracing); };
    for (auto binding : std::views::iota(0u, static_cast<uint32_t>(Binding_Count)) | std::views::filter(isUsed)) {
        bindings.emplace_back(VkDescriptorSetLayoutBinding{
            .binding = binding,
            .descriptorType = getDescriptorType(binding),
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        });
    }
    VkDescriptorSetLayoutCreateInfo setLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data(),
    };
    checkVkResult(vkCreateDescriptorSetLayout(device, &setLayoutInfo, nullptr, &_descriptorSetLayout), "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &_descriptorSetLayout,
    };
    auto result = vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &_pipelineLayout);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(device, _descriptorSetLayout, nullptr);
        checkVkResult(result, "vkCreatePipelineLayout");
    }
}

_RayTracingResources::SceneResources _RayTracingResources::createSceneResources(uint64_t objectCapacity, uint64_t capsuleCapacity, uint64_t triangleCapacity)
{
    auto& context = VulkanContext::get();
    SceneResources result{.objectCapacity = objectCapacity, .capsuleCapacity = capsuleCapacity, .triangleCapacity = triangleCapacity};
    try {
        result.spheres = context.createBuffer(objectCapacity * SphereSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VulkanMemory::DeviceLocal);
        auto aabbBufferUsage = static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        if (_hardwareRayTracing) {
            aabbBufferUsage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        result.sphereAabbs = context.createBuffer(objectCapacity * sizeof(VkAabbPositionsKHR), aabbBufferUsage, VulkanMemory::DeviceLocal);
        result.capsuleAabbs = context.createBuffer(capsuleCapacity * sizeof(VkAabbPositionsKHR), aabbBufferUsage, VulkanMemory::DeviceLocal);
        result.triangleAabbs = context.createBuffer(triangleCapacity * sizeof(VkAabbPositionsKHR), aabbBufferUsage, VulkanMemory::DeviceLocal);
        if (_hardwareRayTracing) {
            result.shadowCasters = context.createBuffer(
                (capsuleCapacity * CapsuleShadowEntries + triangleCapacity * TriangleShadowEntries) * ShadowCasterEntrySize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VulkanMemory::DeviceLocal);
            createAccelerationStructures(result);
        }
    } catch (...) {
        destroySceneResources(result, true);
        throw;
    }
    return result;
}

void _RayTracingResources::destroySceneResources(SceneResources& resources, bool immediately)
{
    auto& context = VulkanContext::get();
    if (context.isActive() && resources.bottomLevel != VK_NULL_HANDLE) {
        auto destroyFunc = [bottomLevel = resources.bottomLevel, topLevel = resources.topLevel] {
            destroyAccelerationStructure(topLevel);
            destroyAccelerationStructure(bottomLevel);
        };
        if (immediately) {
            destroyFunc();
        } else {
            context.destroyLater(destroyFunc);
        }
    }
    for (auto buffer : {
             &resources.spheres,
             &resources.sphereAabbs,
             &resources.capsuleAabbs,
             &resources.triangleAabbs,
             &resources.shadowCasters,
             &resources.bottomLevelBuffer,
             &resources.topLevelBuffer,
             &resources.scratchBuffer,
             &resources.instanceBuffer,
         }) {
        if (immediately) {
            context.destroyBuffer(*buffer);
        } else {
            context.destroyBufferLater(*buffer);
        }
    }
    resources = SceneResources();
}

std::vector<VulkanImage*> _RayTracingResources::ViewResources::getImages()
{
    return {&sceneColor, &antiAliased.at(0), &antiAliased.at(1)};
}

_RayTracingResources::ViewResources _RayTracingResources::createViewResources(IntVector2D const& size)
{
    auto& context = VulkanContext::get();
    ViewResources result{.size = size};
    try {
        for (auto image : result.getImages()) {
            *image = context.createImage(size, VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
        }
    } catch (...) {
        destroyViewResources(result, true);
        throw;
    }
    return result;
}

void _RayTracingResources::destroyViewResources(ViewResources& resources, bool immediately)
{
    auto& context = VulkanContext::get();
    for (auto image : resources.getImages()) {
        if (immediately) {
            context.destroyImage(*image);
        } else {
            context.destroyImageLater(*image);
        }
    }
    resources = ViewResources();
}

void _RayTracingResources::createFrameResources()
{
    auto& context = VulkanContext::get();
    for (auto buffer : {&_gasAccumulation, &_gasIntermediate, &_lightFieldAccumulation, &_occlusionAccumulation, &_sceneGridCounters, &_sceneGridStarts}) {
        context.destroyBufferLater(*buffer);
    }
    for (auto image : getGridImages()) {
        context.destroyImageLater(*image);
    }
    auto maxGasNodes = RayTracingLayout::MaxGasNodes;
    auto numNodes = static_cast<VkDeviceSize>(maxGasNodes) * maxGasNodes;
    auto clearableUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    _gasAccumulation = context.createBuffer(numNodes * GasAccumulationStride * sizeof(uint32_t), clearableUsage, VulkanMemory::DeviceLocal);

    // The blurs of the gas grid and of the shadow grid pass their intermediate results through the same buffer
    auto maxShadowGridNodes = RayTracingLayout::MaxShadowGridNodes;
    auto numShadowGridNodes = static_cast<VkDeviceSize>(maxShadowGridNodes) * maxShadowGridNodes;
    auto numIntermediateEntries = std::max(numNodes, numShadowGridNodes);
    _gasIntermediate = context.createBuffer(numIntermediateEntries * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VulkanMemory::DeviceLocal);

    _lightFieldAccumulation = context.createBuffer(numNodes * LightFieldStride * sizeof(uint32_t), clearableUsage, VulkanMemory::DeviceLocal);
    _gasImage = context.createImage({maxGasNodes, maxGasNodes}, VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    _lightFieldImage = context.createImage(getPyramidImageSize(maxGasNodes), VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    for (auto& image : _lightCascadeImages) {
        image = context.createImage({maxGasNodes, maxGasNodes}, VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    }
    auto irradianceImageSize = RayTracingLayout::GasIrradianceImageSize;
    _gasIrradiance = context.createImage({IrradianceRegions * irradianceImageSize, irradianceImageSize}, VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    _shadowGridImage = context.createImage(getPyramidImageSize(maxShadowGridNodes), VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    _occlusionAccumulation = context.createBuffer(numNodes * OcclusionStride * sizeof(uint32_t), clearableUsage, VulkanMemory::DeviceLocal);
    _occlusionImage = context.createImage(getPyramidImageSize(maxGasNodes), VK_FORMAT_R16G16B16A16_SFLOAT, ViewImageUsage);
    if (!_hardwareRayTracing) {
        auto maxSceneGridSlots = RayTracingLayout::MaxSceneGridSlots;
        auto numSlots = static_cast<VkDeviceSize>(maxSceneGridSlots) * maxSceneGridSlots;
        _sceneGridCounters = context.createBuffer(numSlots * sizeof(uint32_t), clearableUsage, VulkanMemory::DeviceLocal);

        // The end of the last slot and the sums of the rows follow the starts of the slots
        _sceneGridStarts =
            context.createBuffer((numSlots + 1 + maxSceneGridSlots) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VulkanMemory::DeviceLocal);
    }
    _lightComputed = false;

    // Created last since it marks the resources as complete
    _frameConstants = context.createBuffer(sizeof(FrameConstants), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VulkanMemory::HostVisible);
}

// The descriptor set always refers to the entries, which only grow while the tissue is traced
void _RayTracingResources::reserveSceneGridEntries(uint64_t numBoxes)
{
    auto numEntries = numBoxes * MaxSceneGridEntriesPerBox;
    if (_sceneGridEntryCapacity > 0 && numEntries <= _sceneGridEntryCapacity) {
        return;
    }
    auto& context = VulkanContext::get();
    auto capacity = std::max(MinCapacity * MaxSceneGridEntriesPerBox, numEntries * 3 / 2);
    auto entries = context.createBuffer(capacity * SceneGridEntrySize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VulkanMemory::DeviceLocal);
    context.destroyBufferLater(_sceneGridEntries);
    _sceneGridEntries = entries;
    _sceneGridEntryCapacity = capacity;
}

namespace
{
    float getHaltonValue(uint32_t index, uint32_t base)
    {
        auto result = 0.0f;
        auto fraction = 1.0f;
        while (index > 0) {
            fraction /= toFloat(base);
            result += fraction * toFloat(index % base);
            index /= base;
        }
        return result;
    }

    float getSmoothTransition(float value, float start, float end)
    {
        auto fraction = std::clamp((value - start) / (end - start), 0.0f, 1.0f);
        return fraction * fraction * (3.0f - 2.0f * fraction);
    }
}

float _RayTracingResources::getTissueVisibility(RenderView const& view)
{
    auto transition = getSmoothTransition(view.getScreenZoomFactor(), TissueZoomStart, TissueZoomEnd);
    return std::max(0.0f, (transition - TissueVisibilityStart) / (1.0f - TissueVisibilityStart));
}

float _RayTracingResources::getBackgroundScale()
{
    return 1.0f / SimulationRenderer::getBloomSceneWeight();
}

float _RayTracingResources::getGlobalLightStrength() const
{
    return _layout.globalLightStrength;
}

bool _RayTracingResources::isSourceLightActive(SimulationParameters const& parameters)
{
    for (auto index : std::views::iota(0, parameters.numSources)) {
        if (parameters.sourceLightBrightness.sourceValues[index] > 0.0f) {
            return true;
        }
    }
    return false;
}

bool _RayTracingResources::isSceneNeeded(RenderView const& view, SimulationParameters const& parameters)
{
    return getTissueVisibility(view) > 0.0f || isSourceLightActive(parameters);
}

void _RayTracingResources::updateFrameConstants(
    RenderView const& view,
    NumRenderObjects const& numObjects,
    SimulationParameters const& parameters,
    SimulationFacade const& simulationFacade)
{
    auto worldSize = simulationFacade->getWorldSize();
    auto const& topLeft = view.visibleWorldRect.topLeft;
    RealVector2D jitter;
    if (_stillPicture) {
        auto jitterIndex = _numAveragedFrames % NumJitterPositions + 1;
        jitter = {getHaltonValue(jitterIndex, 2) - 0.5f, getHaltonValue(jitterIndex, 3) - 0.5f};
    }
    auto screenZoom = view.getScreenZoomFactor();
    auto closeUpWeight = getSmoothTransition(screenZoom, CloseUpZoomStart, CloseUpZoomEnd);
    auto detailVisibility = getSmoothTransition(screenZoom, DetailZoomStart, DetailZoomEnd);

    auto const& gasGrid = _layout.gasGrid;
    auto shadowGridBlur = gasGrid.cloudSpreadInNodes * gasGrid.nodeDistance / _shadowGrid.nodeDistance;
    auto shadowGridBlurRadius = std::min(toInt(std::ceil(3.0f * shadowGridBlur)), MaxShadowGridBlurRadius);

    FrameConstants constants{
        .view = {toFloat(view.viewSize.x), toFloat(view.viewSize.y), view.zoomFactor, screenZoom},
        .rect = {topLeft.x, topLeft.y, jitter.x, jitter.y},
        .counts =
            {static_cast<uint32_t>(numObjects.objects),
             static_cast<uint32_t>(numObjects.lineIndices / 2),
             static_cast<uint32_t>(numObjects.triangleIndices / 3),
             0},
        .tissue = {closeUpWeight, detailVisibility, 1.0f / view.zoomFactor, getTissueVisibility(view)},
        .parameters =
            {getBackgroundScale(), _stillPicture ? 0.0f : 1.0f, 1.0f / toFloat(_numAveragedFrames + 1), SimulationRenderer::getSolidDetailVisibility(view)},
        .gasGrid = {gasGrid.origin.x, gasGrid.origin.y, gasGrid.nodeDistance, gasGrid.cloudSpreadInNodes},
        .gasSize = {gasGrid.size.x, gasGrid.size.y, gasGrid.blurRadius, static_cast<int32_t>(numObjects.fluidParticles)},
        .lighting =
            {_layout.globalLightStrength, MaxFluidIllumination * parameters.fluidIllumination.value, gasGrid.sourceLightNodeDistance, gasGrid.margin},
        .world =
            {toFloat(worldSize.x),
             toFloat(worldSize.y),
             parameters.borderlessRendering.value ? 1.0f : 0.0f,
             SimulationRenderer::getAnimationTimestep(simulationFacade)},
        .shadowGrid = {_shadowGrid.origin.x, _shadowGrid.origin.y, _shadowGrid.nodeDistance, shadowGridBlur},
        .shadowGridSize = {_shadowGrid.size.x, _shadowGrid.size.y, shadowGridBlurRadius, 0},
        .numSourceLights = {static_cast<int32_t>(_layout.sourceLights.size()), 0, gasGrid.sourceLightSize.x, gasGrid.sourceLightSize.y},
        .sceneGrid = {_layout.sceneGrid.slotSize, 0.0f, 0.0f, 0.0f},
        .sceneGridSize =
            {static_cast<uint32_t>(_layout.sceneGrid.size.x),
             static_cast<uint32_t>(_layout.sceneGrid.size.y),
             static_cast<uint32_t>(_sceneGridEntryCapacity),
             0},
    };
    for (auto&& [light, lightConstants] : std::views::zip(_layout.sourceLights, constants.sourceLights)) {
        lightConstants = SourceLightConstants{
            .centerRangeShape = {light.center.x, light.center.y, light.range, light.circular ? 0.0f : 1.0f},
            .color = {light.color.r, light.color.g, light.color.b, light.shadowStrength},
            .extent = {light.halfExtent.x, light.halfExtent.y, 0.0f, 0.0f},
        };
    }
    std::memcpy(_frameConstants.mapped, &constants, sizeof(constants));

    // Apart from the objects, the light in the gas depends on the constants without the numbers of the objects and the time of the animations
    auto lightConstants = constants;
    std::ranges::fill(lightConstants.counts, 0u);
    lightConstants.gasSize[3] = 0;
    lightConstants.world[3] = 0.0f;
    std::ranges::fill(lightConstants.sceneGridSize, 0u);
    updateLightReuse(std::as_bytes(std::span(&lightConstants, 1)), simulationFacade);
}

void _RayTracingResources::updateLightReuse(std::span<std::byte const> lightConstants, SimulationFacade const& simulationFacade)
{
    auto timestep = simulationFacade->getCurrentTimestep();
    _lightReused = _lightComputed && !_lightReused && !_stillPicture && simulationFacade->isSimulationRunning() && timestep >= _lightTimestep
        && timestep - _lightTimestep <= MaxLightDelay && std::ranges::equal(lightConstants, _lightConstants);
    if (!_lightReused) {
        _lightComputed = true;
        _lightTimestep = timestep;
        _lightConstants.assign(lightConstants.begin(), lightConstants.end());
    }
}

void _RayTracingResources::writeDescriptorSet(VulkanGeometryBuffers const& geometryBuffers, std::vector<TextureTarget> const& textures)
{
    _descriptorSet = VulkanContext::get().allocateFrameDescriptorSet(_descriptorSetLayout);
    auto constexpr General = VK_IMAGE_LAYOUT_GENERAL;
    auto constexpr ShaderReadOnly = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    DescriptorSetWriter writer;
    writer.uniformBuffer(Binding_FrameConstants, _frameConstants.buffer)
        .storageBuffer(Binding_Objects, geometryBuffers->getBuffer(GeometryBufferType_Objects))
        .storageBuffer(Binding_LineIndices, geometryBuffers->getBuffer(GeometryBufferType_LineIndices))
        .storageBuffer(Binding_TriangleIndices, geometryBuffers->getBuffer(GeometryBufferType_TriangleIndices))
        .storageBuffer(Binding_Spheres, _scene.spheres.buffer)
        .storageBuffer(Binding_SphereAabbs, _scene.sphereAabbs.buffer)
        .storageBuffer(Binding_CapsuleAabbs, _scene.capsuleAabbs.buffer)
        .storageBuffer(Binding_TriangleAabbs, _scene.triangleAabbs.buffer)
        .storageImage(Binding_SceneColor, _view.sceneColor.view)
        .storageImage(Binding_AntiAliased, _view.antiAliased.at(_current).view)
        .sampledImage(Binding_PreviousAntiAliased, _view.antiAliased.at(getPrevious()).view, General)
        .sampledImage(Binding_GroundTexture, textures.at(0)->color.view, ShaderReadOnly)
        .sampledImage(Binding_GasSampler, _gasImage.view, General)
        .sampledImage(Binding_SceneColorSampler, _view.sceneColor.view, General)
        .storageBuffer(Binding_FluidParticles, geometryBuffers->getBuffer(GeometryBufferType_FluidParticles))
        .storageBuffer(Binding_GasAccumulation, _gasAccumulation.buffer)
        .storageBuffer(Binding_GasIntermediate, _gasIntermediate.buffer)
        .storageImage(Binding_GasImage, _gasImage.view)
        .sampledImage(Binding_EnergyParticleTexture, textures.at(1)->color.view, ShaderReadOnly)
        .storageBuffer(Binding_LightFieldAccumulation, _lightFieldAccumulation.buffer)
        .storageImage(Binding_GasIrradiance, _gasIrradiance.view)
        .sampledImage(Binding_GasIrradianceSampler, _gasIrradiance.view, General)
        .storageBuffer(Binding_ShadowGridNodes, geometryBuffers->getBuffer(GeometryBufferType_ShadowGrid))
        .storageImage(Binding_ShadowGridImage, _shadowGridImage.view)
        .sampledImage(Binding_ShadowGridSampler, _shadowGridImage.view, General)
        .storageBuffer(Binding_OcclusionAccumulation, _occlusionAccumulation.buffer)
        .storageImage(Binding_OcclusionImage, _occlusionImage.view)
        .sampledImage(Binding_OcclusionSampler, _occlusionImage.view, General)
        .storageImage(Binding_LightFieldImage, _lightFieldImage.view)
        .sampledImage(Binding_LightFieldSampler, _lightFieldImage.view, General)
        .storageImage(Binding_LightCascadeImage0, _lightCascadeImages.at(0).view)
        .sampledImage(Binding_LightCascadeSampler0, _lightCascadeImages.at(0).view, General)
        .storageImage(Binding_LightCascadeImage1, _lightCascadeImages.at(1).view)
        .sampledImage(Binding_LightCascadeSampler1, _lightCascadeImages.at(1).view, General);
    if (_hardwareRayTracing) {
        writer.accelerationStructure(Binding_Scene, _scene.topLevel).storageBuffer(Binding_ShadowCasters, _scene.shadowCasters.buffer);
    } else {
        writer.storageBuffer(Binding_SceneGridCounters, _sceneGridCounters.buffer)
            .storageBuffer(Binding_SceneGridStarts, _sceneGridStarts.buffer)
            .storageBuffer(Binding_SceneGridEntries, _sceneGridEntries.buffer);
    }
    writer.write(_descriptorSet);
}

std::vector<VulkanImage*> _RayTracingResources::getGridImages()
{
    return {
        &_gasImage,
        &_gasIrradiance,
        &_shadowGridImage,
        &_occlusionImage,
        &_lightFieldImage,
        &_lightCascadeImages.at(0),
        &_lightCascadeImages.at(1),
    };
}

VulkanImage& _RayTracingResources::getIrradianceImage()
{
    return _gasIrradiance;
}

VulkanBuffer& _RayTracingResources::getBuffer(RayTracingResource resource)
{
    switch (resource) {
    case RayTracingResource::Spheres:
        return _scene.spheres;
    case RayTracingResource::SphereAabbs:
        return _scene.sphereAabbs;
    case RayTracingResource::CapsuleAabbs:
        return _scene.capsuleAabbs;
    case RayTracingResource::TriangleAabbs:
        return _scene.triangleAabbs;
    case RayTracingResource::ShadowCasters:
        return _scene.shadowCasters;
    case RayTracingResource::GasAccumulation:
        return _gasAccumulation;
    case RayTracingResource::GasIntermediate:
        return _gasIntermediate;
    case RayTracingResource::LightFieldAccumulation:
        return _lightFieldAccumulation;
    case RayTracingResource::OcclusionAccumulation:
        return _occlusionAccumulation;
    case RayTracingResource::SceneGridCounters:
        return _sceneGridCounters;
    case RayTracingResource::SceneGridStarts:
        return _sceneGridStarts;
    case RayTracingResource::SceneGridEntries:
        return _sceneGridEntries;
    default:
        THROW_NOT_IMPLEMENTED();
    }
}

VulkanImage* _RayTracingResources::getImage(RayTracingResource resource)
{
    switch (resource) {
    case RayTracingResource::GasImage:
        return &_gasImage;
    case RayTracingResource::GasIrradiance:
        return &_gasIrradiance;
    case RayTracingResource::ShadowGridImage:
        return &_shadowGridImage;
    case RayTracingResource::OcclusionImage:
        return &_occlusionImage;
    case RayTracingResource::LightFieldImage:
        return &_lightFieldImage;
    case RayTracingResource::LightCascadeImage0:
        return &_lightCascadeImages.at(0);
    case RayTracingResource::LightCascadeImage1:
        return &_lightCascadeImages.at(1);
    case RayTracingResource::SceneColor:
        return &_view.sceneColor;
    case RayTracingResource::AntiAliased:
        return &_view.antiAliased.at(_current);
    case RayTracingResource::PreviousAntiAliased:
        return &_view.antiAliased.at(getPrevious());
    default:
        return nullptr;
    }
}

VkDeviceSize _RayTracingResources::getUsedSize(RayTracingResource resource) const
{
    switch (resource) {
    case RayTracingResource::GasAccumulation:
        return static_cast<VkDeviceSize>(_layout.gasGrid.size.x) * _layout.gasGrid.size.y * GasAccumulationStride * sizeof(uint32_t);
    case RayTracingResource::LightFieldAccumulation:
        return static_cast<VkDeviceSize>(_layout.gasGrid.size.x) * _layout.gasGrid.size.y * LightFieldStride * sizeof(uint32_t);
    case RayTracingResource::OcclusionAccumulation:
        return static_cast<VkDeviceSize>(_layout.gasGrid.size.x) * _layout.gasGrid.size.y * OcclusionStride * sizeof(uint32_t);
    case RayTracingResource::SceneGridCounters:
        return static_cast<VkDeviceSize>(_layout.sceneGrid.size.x) * _layout.sceneGrid.size.y * sizeof(uint32_t);
    default:
        THROW_NOT_IMPLEMENTED();
    }
}

int _RayTracingResources::getPrevious() const
{
    return 1 - _current;
}
