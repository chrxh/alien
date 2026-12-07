#include "VulkanContext.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ranges>
#include <stdexcept>

#if defined(_WIN32)
#include <vulkan/vulkan_win32.h>
#endif

#include <GLFW/glfw3.h>

#include <Base/ExitScopeGuard.h>
#include <Base/GlobalSettings.h>
#include <Base/LoggingService.h>
#include <Base/Resources.h>

namespace
{
    auto constexpr ApiVersion = VK_API_VERSION_1_3;
    auto constexpr ValidationLayerName = "VK_LAYER_KHRONOS_validation";
    auto constexpr FrameDescriptorPoolSize = 512;
    auto constexpr ImageWriteAccesses = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT
        | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    auto constexpr BufferWriteAccesses =
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

#if defined(_WIN32)
    auto constexpr ExternalMemoryHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    auto constexpr ExternalMemoryExtensionName = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
#else
    auto constexpr ExternalMemoryHandleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    auto constexpr ExternalMemoryExtensionName = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
#endif

    std::vector<char const*> const RayTracingExtensions = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    };

    // The ray traced light of a node of the irradiance grid is summed over 16 threads of a subgroup, see SimulationRenderer.cpp
    auto constexpr MinRayTracingSubgroupSize = 16u;
}

void checkVkResult(VkResult result, char const* operation)
{
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string("Vulkan error ") + std::to_string(result) + " in " + operation + ".");
    }
}

void VulkanContext::setup(GLFWwindow* window, std::optional<GpuUuid> const& preferredGpu)
{
    if (volkInitialize() != VK_SUCCESS || !glfwVulkanSupported()) {
        throw std::runtime_error("Vulkan is not supported on this system. Please update your graphics driver.");
    }
    createInstance();
    checkVkResult(glfwCreateWindowSurface(_instance, window, nullptr, &_surface), "glfwCreateWindowSurface");
    selectPhysicalDevice(preferredGpu);
    createDevice();
    createSampler();
    _active = true;
    auto requireHardware = std::getenv("ALIEN_REQUIRE_HARDWARE_RAY_TRACING");
    if (requireHardware != nullptr && std::strcmp(requireHardware, "1") == 0 && !_rayTracingSupported)
    {
        shutdown();
        throw std::runtime_error("Native hardware ray tracing was requested but is unavailable on the selected graphics driver or GPU.");
    }
}

void VulkanContext::shutdown()
{
    if (!_active) {
        return;
    }
    waitIdle();
    runPendingDestructions(std::nullopt);

    for (auto const& pool : _frameDescriptorPools) {
        vkDestroyDescriptorPool(_device, pool, nullptr);
    }
    _frameDescriptorPools.clear();
    if (_dummyImage) {
        destroyImage(*_dummyImage);
        _dummyImage.reset();
    }
    vkDestroySampler(_device, _linearClampSampler, nullptr);
    vkDestroyFence(_device, _submitFence, nullptr);
    vkDestroyCommandPool(_device, _commandPool, nullptr);
    vkDestroyDevice(_device, nullptr);
    vkDestroySurfaceKHR(_instance, _surface, nullptr);
    if (_debugMessenger != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(_instance, _debugMessenger, nullptr);
    }
    vkDestroyInstance(_instance, nullptr);
    _commandBufferCompletions.clear();
    _active = false;
}

bool VulkanContext::isActive() const
{
    return _active;
}

VkInstance VulkanContext::getInstance() const
{
    return _instance;
}

VkPhysicalDevice VulkanContext::getPhysicalDevice() const
{
    return _physicalDevice;
}

VkDevice VulkanContext::getDevice() const
{
    return _device;
}

uint32_t VulkanContext::getQueueFamily() const
{
    return _queueFamily;
}

VkQueue VulkanContext::getQueue() const
{
    return _queue;
}

VkSurfaceKHR VulkanContext::getSurface() const
{
    return _surface;
}

VkPhysicalDeviceProperties const& VulkanContext::getProperties() const
{
    return _properties;
}

VkSampler VulkanContext::getLinearClampSampler() const
{
    return _linearClampSampler;
}

VulkanImage const& VulkanContext::getDummyImage()
{
    if (!_dummyImage) {
        auto image = createImage({1, 1}, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        submitAndWait([&image](VkCommandBuffer commandBuffer) {
            useImage(commandBuffer, image, ImageUsage::TransferDestination);
            VkClearColorValue black{.float32 = {0.0f, 0.0f, 0.0f, 1.0f}};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            useImage(commandBuffer, image, ImageUsage::ShaderRead);
        });
        _dummyImage = image;
    }
    return *_dummyImage;
}

bool VulkanContext::isMemorySharingSupported() const
{
    return _memorySharingSupported;
}

bool VulkanContext::isRayTracingSupported() const
{
    return _rayTracingSupported;
}

bool VulkanContext::isGeometryShaderSupported() const
{
    return _geometryShaderSupported;
}

VkDeviceSize VulkanContext::getAccelerationStructureScratchAlignment() const
{
    return _accelerationStructureScratchAlignment;
}

VulkanBuffer VulkanContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VulkanMemory memory)
{
    VulkanBuffer result;
    result.size = size;

    auto shareable = memory == VulkanMemory::DeviceLocalShareable;
    VkExternalMemoryBufferCreateInfo externalBufferInfo{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(ExternalMemoryHandleType),
    };
    VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = shareable ? &externalBufferInfo : nullptr,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    checkVkResult(vkCreateBuffer(_device, &bufferInfo, nullptr, &result.buffer), "vkCreateBuffer");
    try {
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(_device, result.buffer, &requirements);

        auto hostVisible = memory == VulkanMemory::HostVisible || memory == VulkanMemory::HostReadback || memory == VulkanMemory::DeviceLocalHostVisible;
        auto properties = hostVisible ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (memory == VulkanMemory::DeviceLocalHostVisible)
        {
            properties |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }
        auto cachedMemoryType = memory == VulkanMemory::HostReadback
            ? tryFindMemoryType(requirements.memoryTypeBits, properties | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            : std::nullopt;

        VkExportMemoryAllocateInfo exportInfo{
            .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(ExternalMemoryHandleType),
        };
        VkMemoryDedicatedAllocateInfo dedicatedInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .pNext = &exportInfo,
            .buffer = result.buffer,
        };
        if (shareable) {
            VkPhysicalDeviceExternalBufferInfo externalInfo{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
                .usage = usage,
                .handleType = ExternalMemoryHandleType,
            };
            VkExternalBufferProperties externalProperties{.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
            vkGetPhysicalDeviceExternalBufferProperties(_physicalDevice, &externalInfo, &externalProperties);
            result.dedicatedAllocation =
                (externalProperties.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
        }

        void const* sharingInfo =
            shareable ? (result.dedicatedAllocation ? static_cast<void const*>(&dedicatedInfo) : static_cast<void const*>(&exportInfo)) : nullptr;
        VkMemoryAllocateFlagsInfo flagsInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .pNext = sharingInfo,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        auto withDeviceAddress = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
        VkMemoryAllocateInfo allocateInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = withDeviceAddress ? &flagsInfo : sharingInfo,
            .allocationSize = requirements.size,
            .memoryTypeIndex = cachedMemoryType ? *cachedMemoryType : findMemoryType(requirements.memoryTypeBits, properties),
        };
        checkVkResult(vkAllocateMemory(_device, &allocateInfo, nullptr, &result.memory), "vkAllocateMemory");
        result.allocationSize = requirements.size;
        checkVkResult(vkBindBufferMemory(_device, result.buffer, result.memory, 0), "vkBindBufferMemory");

        if (hostVisible) {
            checkVkResult(vkMapMemory(_device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory");
        }
        if (shareable) {
            exportSharedHandle(result);
        }
    } catch (...) {
        destroyBuffer(result);
        throw;
    }
    return result;
}

VkDeviceSize VulkanContext::getHostImportAlignment() const
{
    return _hostImportAlignment;
}

std::optional<VulkanBuffer> VulkanContext::tryImportHostBuffer(
    std::span<std::byte const> data, uint64_t allocationSize, std::shared_ptr<void const> owner, VkBufferUsageFlags usage)
{
    if (_hostImportAlignment == 0 || data.empty() || !owner || allocationSize < data.size()
        || allocationSize % _hostImportAlignment != 0 || reinterpret_cast<uintptr_t>(data.data()) % _hostImportAlignment != 0)
    {
        return std::nullopt;
    }
    VkPhysicalDeviceExternalBufferInfo externalInfo{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = usage,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    VkExternalBufferProperties external{.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(_physicalDevice, &externalInfo, &external);
    if ((external.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0)
    {
        return std::nullopt;
    }
    VkMemoryHostPointerPropertiesEXT hostProperties{.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    auto status = vkGetMemoryHostPointerPropertiesEXT(_device, externalInfo.handleType, data.data(), &hostProperties);
    if (status == VK_ERROR_INVALID_EXTERNAL_HANDLE)
    {
        return std::nullopt;
    }
    checkVkResult(status, "vkGetMemoryHostPointerPropertiesEXT");

    VulkanBuffer result;
    result.size = data.size();
    VkExternalMemoryBufferCreateInfo externalBuffer{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    VkBufferCreateInfo bufferInfo{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &externalBuffer,
        .size = result.size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    checkVkResult(vkCreateBuffer(_device, &bufferInfo, nullptr, &result.buffer), "vkCreateBuffer");
    try
    {
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(_device, result.buffer, &requirements);
        auto properties = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        auto type = tryFindMemoryType(requirements.memoryTypeBits & hostProperties.memoryTypeBits, properties);
        if (!type || requirements.size > allocationSize)
        {
            destroyBuffer(result);
            return std::nullopt;
        }
        VkImportMemoryHostPointerInfoEXT importInfo{
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            .pHostPointer = const_cast<std::byte*>(data.data()),
        };
        result.dedicatedAllocation = (external.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
        VkMemoryDedicatedAllocateInfo dedicated{
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .pNext = &importInfo,
            .buffer = result.buffer,
        };
        VkMemoryAllocateInfo allocate{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = result.dedicatedAllocation ? static_cast<void const*>(&dedicated) : &importInfo,
            .allocationSize = allocationSize,
            .memoryTypeIndex = *type,
        };
        status = vkAllocateMemory(_device, &allocate, nullptr, &result.memory);
        if (status == VK_ERROR_INVALID_EXTERNAL_HANDLE)
        {
            destroyBuffer(result);
            return std::nullopt;
        }
        checkVkResult(status, "vkAllocateMemory");
        result.allocationSize = allocationSize;
        checkVkResult(vkBindBufferMemory(_device, result.buffer, result.memory, 0), "vkBindBufferMemory");
        checkVkResult(vkMapMemory(_device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory");
        result.importedHostPointer = data.data();
        result.hostOwner = std::move(owner);
    }
    catch (...)
    {
        destroyBuffer(result);
        throw;
    }
    return result;
}

void VulkanContext::destroyBuffer(VulkanBuffer& buffer)
{
    if (_active) {
        if (buffer.mapped != nullptr) {
            vkUnmapMemory(_device, buffer.memory);
        }
        vkDestroyBuffer(_device, buffer.buffer, nullptr);
        vkFreeMemory(_device, buffer.memory, nullptr);
    }
#if defined(_WIN32)
    if (buffer.sharedHandle != nullptr) {
        CloseHandle(buffer.sharedHandle);
    }
#else
    if (buffer.sharedFd != -1) {
        close(buffer.sharedFd);
    }
#endif
    buffer = VulkanBuffer();
}

SharedGeometryMemory VulkanContext::exportMemory(VulkanBuffer const& buffer)
{
    SharedGeometryMemory result{.allocationSize = buffer.allocationSize, .dedicatedAllocation = buffer.dedicatedAllocation};
#if defined(_WIN32)
    result.win32Handle = buffer.sharedHandle;
#else
    result.fd = dup(buffer.sharedFd);
#endif
    return result;
}

VkDeviceAddress VulkanContext::getDeviceAddress(VulkanBuffer const& buffer) const
{
    VkBufferDeviceAddressInfo addressInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer.buffer};
    return vkGetBufferDeviceAddress(_device, &addressInfo);
}

VulkanImage VulkanContext::createImage(IntVector2D const& size, VkFormat format, VkImageUsageFlags usage, uint32_t mipLevels)
{
    VulkanImage result;
    result.format = format;
    result.size = size;
    result.mipLevels = mipLevels;
    auto isDepth = format == VK_FORMAT_D32_SFLOAT;
    result.aspect = isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageCreateInfo imageInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), 1},
        .mipLevels = mipLevels,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    checkVkResult(vkCreateImage(_device, &imageInfo, nullptr, &result.image), "vkCreateImage");
    try {
        VkMemoryRequirements requirements;
        vkGetImageMemoryRequirements(_device, result.image, &requirements);
        VkMemoryAllocateInfo allocateInfo{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = requirements.size,
            .memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
        };
        checkVkResult(vkAllocateMemory(_device, &allocateInfo, nullptr, &result.memory), "vkAllocateMemory");
        checkVkResult(vkBindImageMemory(_device, result.image, result.memory, 0), "vkBindImageMemory");

        VkImageViewCreateInfo viewInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = result.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format,
            .subresourceRange = {result.aspect, 0, mipLevels, 0, 1},
        };
        checkVkResult(vkCreateImageView(_device, &viewInfo, nullptr, &result.view), "vkCreateImageView");
    } catch (...) {
        destroyImage(result);
        throw;
    }
    return result;
}

VulkanImage VulkanContext::createSampledImage(uint8_t const* pixels, IntVector2D const& size)
{
    auto sizeInBytes = static_cast<VkDeviceSize>(size.x) * size.y * 4;
    auto stagingBuffer = createBuffer(sizeInBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanMemory::HostVisible);
    ExitScopeGuard destroyStagingBuffer([&] { destroyBuffer(stagingBuffer); });
    std::memcpy(stagingBuffer.mapped, pixels, sizeInBytes);

    auto result = createImage(size, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    try {
        submitAndWait([&](VkCommandBuffer commandBuffer) {
            useImage(commandBuffer, result, ImageUsage::TransferDestination);
            VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), 1},
            };
            vkCmdCopyBufferToImage(commandBuffer, stagingBuffer.buffer, result.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            useImage(commandBuffer, result, ImageUsage::ShaderRead);
        });
    } catch (...) {
        destroyImage(result);
        throw;
    }
    return result;
}

void VulkanContext::destroyImage(VulkanImage& image)
{
    if (_active) {
        vkDestroyImageView(_device, image.view, nullptr);
        vkDestroyImage(_device, image.image, nullptr);
        vkFreeMemory(_device, image.memory, nullptr);
    }
    image = VulkanImage();
}

namespace
{
    struct ImageAccess
    {
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 accesses = VK_ACCESS_2_NONE;
    };

    ImageAccess getImageAccess(ImageUsage usage)
    {
        switch (usage) {
        case ImageUsage::ColorAttachment:
            return {
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
        case ImageUsage::DepthAttachment:
            return {
                VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
        case ImageUsage::ShaderRead:
            return {
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case ImageUsage::ComputeRead:
            return {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT};
        case ImageUsage::ComputeReadWrite:
            return {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        case ImageUsage::TransferSource:
            return {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case ImageUsage::TransferDestination:
            return {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        }
        THROW_NOT_IMPLEMENTED();
    }
}

VulkanBarriers& VulkanBarriers::add(VulkanImage& image, ImageUsage usage)
{
    auto access = getImageAccess(usage);
    auto pendingWrites = image.lastAccesses & ImageWriteAccesses;
    if (image.layout == access.layout && pendingWrites == 0 && (access.accesses & ImageWriteAccesses) == 0) {
        image.lastStages |= access.stages;
        image.lastAccesses |= access.accesses;
        return *this;
    }
    _imageBarriers.emplace_back(VkImageMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = image.lastStages,
        .srcAccessMask = pendingWrites,
        .dstStageMask = access.stages,
        .dstAccessMask = access.accesses,
        .oldLayout = image.layout,
        .newLayout = access.layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image.image,
        .subresourceRange = {image.aspect, 0, image.mipLevels, 0, 1},
    });
    image.layout = access.layout;
    image.lastStages = access.stages;
    image.lastAccesses = access.accesses;
    return *this;
}

namespace
{
    struct BufferAccess
    {
        VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 accesses = VK_ACCESS_2_NONE;
    };

    BufferAccess getBufferAccess(BufferUsage usage)
    {
        switch (usage) {
        case BufferUsage::ComputeRead:
            return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
        case BufferUsage::ComputeReadWrite:
            return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        case BufferUsage::ClearDestination:
            return {VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        case BufferUsage::BuildInput:
            return {VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};
        case BufferUsage::BuildOutput:
            return {
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
        case BufferUsage::RayQuery:
            return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};
        }
        THROW_NOT_IMPLEMENTED();
    }
}

VulkanBarriers& VulkanBarriers::add(VulkanBuffer& buffer, BufferUsage usage)
{
    auto access = getBufferAccess(usage);
    auto pendingWrites = buffer.lastAccesses & BufferWriteAccesses;
    auto writes = (access.accesses & BufferWriteAccesses) != 0;
    if (pendingWrites == 0 && (!writes || buffer.lastStages == VK_PIPELINE_STAGE_2_NONE)) {
        buffer.lastStages |= access.stages;
        buffer.lastAccesses |= access.accesses;
        return *this;
    }
    if (!_memoryBarrier) {
        _memoryBarrier = VkMemoryBarrier2{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    }
    _memoryBarrier->srcStageMask |= buffer.lastStages;
    _memoryBarrier->srcAccessMask |= pendingWrites;
    _memoryBarrier->dstStageMask |= access.stages;
    _memoryBarrier->dstAccessMask |= access.accesses;
    buffer.lastStages = access.stages;
    buffer.lastAccesses = access.accesses;
    return *this;
}

void VulkanBarriers::record(VkCommandBuffer commandBuffer)
{
    if (_imageBarriers.empty() && !_memoryBarrier) {
        return;
    }
    VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = _memoryBarrier ? 1u : 0u,
        .pMemoryBarriers = _memoryBarrier ? &*_memoryBarrier : nullptr,
        .imageMemoryBarrierCount = static_cast<uint32_t>(_imageBarriers.size()),
        .pImageMemoryBarriers = _imageBarriers.data(),
    };
    vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    _imageBarriers.clear();
    _memoryBarrier.reset();
}

void VulkanContext::useImage(VkCommandBuffer commandBuffer, VulkanImage& image, ImageUsage usage)
{
    VulkanBarriers().add(image, usage).record(commandBuffer);
}

void VulkanContext::submitAndWait(std::function<void(VkCommandBuffer)> const& recordFunc)
{
    VkCommandBufferAllocateInfo allocateInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = _commandPool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer commandBuffer;
    checkVkResult(vkAllocateCommandBuffers(_device, &allocateInfo, &commandBuffer), "vkAllocateCommandBuffers");
    ExitScopeGuard freeCommandBuffer([&]
    {
        forgetCommandBuffer(commandBuffer);
        vkFreeCommandBuffers(_device, _commandPool, 1, &commandBuffer);
    });

    VkCommandBufferBeginInfo beginInfo{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    checkVkResult(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer");
    startCommandBufferTracking(commandBuffer);
    recordFunc(commandBuffer);

    // A fence alone does not make the results of copies visible to reads of mapped memory
    VkMemoryBarrier2 hostReadBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
    };
    VkDependencyInfo dependencyInfo{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &hostReadBarrier};
    vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    checkVkResult(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

    VkSubmitInfo submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &commandBuffer,
    };
    checkVkResult(vkResetFences(_device, 1, &_submitFence), "vkResetFences");
    checkVkResult(vkQueueSubmit(_queue, 1, &submitInfo, _submitFence), "vkQueueSubmit");
    checkVkResult(vkWaitForFences(_device, 1, &_submitFence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    notifyCommandBufferCompleted(commandBuffer);
}

void VulkanContext::startCommandBufferTracking(VkCommandBuffer commandBuffer)
{
    _commandBufferCompletions[commandBuffer] = std::make_shared<VulkanCommandBufferCompletion>();
}

void VulkanContext::notifyCommandBufferCompleted(VkCommandBuffer commandBuffer)
{
    if (auto found = _commandBufferCompletions.find(commandBuffer); found != _commandBufferCompletions.end())
    {
        found->second->completed = true;
    }
}

void VulkanContext::forgetCommandBuffer(VkCommandBuffer commandBuffer)
{
    _commandBufferCompletions.erase(commandBuffer);
}

std::shared_ptr<VulkanCommandBufferCompletion const> VulkanContext::getCommandBufferCompletion(VkCommandBuffer commandBuffer) const
{
    auto found = _commandBufferCompletions.find(commandBuffer);
    return found == _commandBufferCompletions.end() ? nullptr : found->second;
}

void VulkanContext::waitIdle()
{
    if (_active) {
        vkDeviceWaitIdle(_device);
    }
}

void VulkanContext::releasePendingResources()
{
    waitIdle();
    runPendingDestructions(std::nullopt);
}

VkDescriptorSet VulkanContext::allocateFrameDescriptorSet(VkDescriptorSetLayout layout)
{
    while (true) {
        if (_currentFrameDescriptorPool == _frameDescriptorPools.size()) {
            createDescriptorPool();
        }
        VkDescriptorSetAllocateInfo allocateInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = _frameDescriptorPools.at(_currentFrameDescriptorPool),
            .descriptorSetCount = 1,
            .pSetLayouts = &layout,
        };
        VkDescriptorSet result;
        auto allocateResult = vkAllocateDescriptorSets(_device, &allocateInfo, &result);
        if (allocateResult == VK_SUCCESS) {
            return result;
        }
        if (allocateResult != VK_ERROR_OUT_OF_POOL_MEMORY && allocateResult != VK_ERROR_FRAGMENTED_POOL) {
            checkVkResult(allocateResult, "vkAllocateDescriptorSets");
        }
        ++_currentFrameDescriptorPool;
    }
}

void VulkanContext::destroyLater(std::function<void()> const& destroyFunc)
{
    if (!_active) {
        return;
    }
    _pendingDestructions.emplace_back(_frameNumber, destroyFunc);
}

void VulkanContext::destroyBufferLater(VulkanBuffer& buffer)
{
    if (buffer.buffer != VK_NULL_HANDLE) {
        destroyLater([this, buffer]() mutable { destroyBuffer(buffer); });
    }
    buffer = VulkanBuffer();
}

void VulkanContext::destroyImageLater(VulkanImage& image)
{
    if (image.image != VK_NULL_HANDLE) {
        destroyLater([this, image]() mutable { destroyImage(image); });
    }
    image = VulkanImage();
}

void VulkanContext::onFrameCompleted(uint64_t frameNumber)
{
    runPendingDestructions(frameNumber);

    for (auto const& pool : _frameDescriptorPools) {
        vkResetDescriptorPool(_device, pool, 0);
    }
    _currentFrameDescriptorPool = 0;
}

uint64_t VulkanContext::getFrameNumber() const
{
    return _frameNumber;
}

void VulkanContext::advanceFrameNumber()
{
    ++_frameNumber;
}

namespace
{
    bool isLayerAvailable(char const* layerName)
    {
        uint32_t numLayers = 0;
        vkEnumerateInstanceLayerProperties(&numLayers, nullptr);
        std::vector<VkLayerProperties> layers(numLayers);
        vkEnumerateInstanceLayerProperties(&numLayers, layers.data());
        return std::ranges::any_of(layers, [&](auto const& layer) { return std::strcmp(layer.layerName, layerName) == 0; });
    }

    VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT,
        VkDebugUtilsMessengerCallbackDataEXT const* callbackData,
        void*)
    {
        auto priority = severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? Priority::Important : Priority::Unimportant;
        log(priority, std::string("Vulkan: ") + callbackData->pMessage);
        return VK_FALSE;
    }
}

void VulkanContext::createInstance()
{
    uint32_t numGlfwExtensions = 0;
    auto glfwExtensions = glfwGetRequiredInstanceExtensions(&numGlfwExtensions);
    if (glfwExtensions == nullptr) {
        throw std::runtime_error("The Vulkan surface extensions are not available.");
    }
    std::vector<char const*> extensions(glfwExtensions, glfwExtensions + numGlfwExtensions);

    uint32_t numInstanceExtensions = 0;
    checkVkResult(vkEnumerateInstanceExtensionProperties(nullptr, &numInstanceExtensions, nullptr), "vkEnumerateInstanceExtensionProperties");
    std::vector<VkExtensionProperties> instanceExtensions(numInstanceExtensions);
    checkVkResult(vkEnumerateInstanceExtensionProperties(nullptr, &numInstanceExtensions, instanceExtensions.data()), "vkEnumerateInstanceExtensionProperties");
    auto portabilityEnumeration = std::ranges::any_of(instanceExtensions, [](auto const& extension)
    {
        return std::strcmp(extension.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
    });
    if (portabilityEnumeration)
    {
        extensions.emplace_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    }

    std::vector<char const*> layers;
    auto validationEnabled = GlobalSettings::get().isDebugMode() && isLayerAvailable(ValidationLayerName);
    if (validationEnabled) {
        layers.emplace_back(ValidationLayerName);
        extensions.emplace_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        log(Priority::Important, "Vulkan validation layer enabled");
    }

    VkApplicationInfo applicationInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "alien",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "alien",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = ApiVersion,
    };
    VkInstanceCreateInfo instanceInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .flags = portabilityEnumeration ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : VkInstanceCreateFlags{0},
        .pApplicationInfo = &applicationInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data(),
    };
    auto result = vkCreateInstance(&instanceInfo, nullptr, &_instance);
    if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
        throw std::runtime_error("Vulkan 1.3 is not supported by the graphics driver. Please update your graphics driver.");
    }
    checkVkResult(result, "vkCreateInstance");
    volkLoadInstance(_instance);

    if (validationEnabled) {
        VkDebugUtilsMessengerCreateInfoEXT messengerInfo{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debugCallback,
        };
        vkCreateDebugUtilsMessengerEXT(_instance, &messengerInfo, nullptr, &_debugMessenger);
    }
}

namespace
{
    bool hasExtension(std::vector<VkExtensionProperties> const& extensions, char const* name)
    {
        return std::ranges::any_of(extensions, [&](auto const& extension) { return std::strcmp(extension.extensionName, name) == 0; });
    }

    std::vector<VkExtensionProperties> getDeviceExtensions(VkPhysicalDevice device)
    {
        uint32_t numExtensions = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &numExtensions, nullptr);
        std::vector<VkExtensionProperties> result(numExtensions);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &numExtensions, result.data());
        return result;
    }

    std::optional<uint32_t> findGraphicsAndPresentQueueFamily(VkPhysicalDevice device, VkSurfaceKHR surface)
    {
        uint32_t numFamilies = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &numFamilies, nullptr);
        std::vector<VkQueueFamilyProperties> families(numFamilies);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &numFamilies, families.data());
        for (uint32_t index = 0; index < numFamilies; ++index) {
            VkBool32 presentSupported = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, index, surface, &presentSupported);
            if ((families.at(index).queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 && presentSupported == VK_TRUE) {
                return index;
            }
        }
        return std::nullopt;
    }

    GpuUuid getDeviceUuid(VkPhysicalDevice device)
    {
        VkPhysicalDeviceIDProperties idProperties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &idProperties};
        vkGetPhysicalDeviceProperties2(device, &properties);
        GpuUuid result;
        std::memcpy(result.data(), idProperties.deviceUUID, result.size());
        return result;
    }

    bool isRayTracingAvailable(VkPhysicalDevice device, std::vector<VkExtensionProperties> const& extensions)
    {
        if (!std::ranges::all_of(RayTracingExtensions, [&](auto const& name) { return hasExtension(extensions, name); })) {
            return false;
        }
        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
            .pNext = &rayQueryFeatures,
        };
        VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &accelerationStructureFeatures};
        VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features12};
        vkGetPhysicalDeviceFeatures2(device, &features);
        VkPhysicalDeviceSubgroupProperties subgroupProperties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroupProperties};
        vkGetPhysicalDeviceProperties2(device, &properties);
        auto hasClusteredSubgroups = (subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0
            && (subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 && subgroupProperties.subgroupSize >= MinRayTracingSubgroupSize;
        return rayQueryFeatures.rayQuery == VK_TRUE && accelerationStructureFeatures.accelerationStructure == VK_TRUE
            && features12.bufferDeviceAddress == VK_TRUE && hasClusteredSubgroups;
    }
}

void VulkanContext::selectPhysicalDevice(std::optional<GpuUuid> const& preferredGpu)
{
    uint32_t numDevices = 0;
    vkEnumeratePhysicalDevices(_instance, &numDevices, nullptr);
    std::vector<VkPhysicalDevice> devices(numDevices);
    vkEnumeratePhysicalDevices(_instance, &numDevices, devices.data());

    auto bestScore = -1;
    for (auto const& device : devices) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(device, &properties);
        VkPhysicalDeviceVulkan13Features features13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features13};
        vkGetPhysicalDeviceFeatures2(device, &features);
        auto extensions = getDeviceExtensions(device);
        auto queueFamily = findGraphicsAndPresentQueueFamily(device, _surface);

        if (properties.apiVersion < ApiVersion || !queueFamily || features13.dynamicRendering != VK_TRUE || features13.synchronization2 != VK_TRUE
            || !hasExtension(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            log(Priority::Important, std::string("Vulkan device ") + properties.deviceName + " is not suitable");
            continue;
        }
        auto score = 0;
        if (preferredGpu && getDeviceUuid(device) == *preferredGpu) {
            score += 1000;
        }
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            score += 100;
        }
        if (score > bestScore) {
            bestScore = score;
            _physicalDevice = device;
            _queueFamily = *queueFamily;
        }
    }
    if (_physicalDevice == VK_NULL_HANDLE) {
        throw std::runtime_error("No graphics device with Vulkan 1.3, dynamic rendering, and synchronization2 support found. Please update your graphics driver.");
    }

    vkGetPhysicalDeviceProperties(_physicalDevice, &_properties);
    vkGetPhysicalDeviceMemoryProperties(_physicalDevice, &_memoryProperties);
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(_physicalDevice, &features);
    _largePointsSupported = features.largePoints == VK_TRUE;
    _geometryShaderSupported = features.geometryShader == VK_TRUE;

    auto extensions = getDeviceExtensions(_physicalDevice);
    auto sameGpuAsEngine = preferredGpu.has_value() && getDeviceUuid(_physicalDevice) == *preferredGpu;
    _memorySharingSupported = sameGpuAsEngine && hasExtension(extensions, ExternalMemoryExtensionName);
    _rayTracingSupported = isRayTracingAvailable(_physicalDevice, extensions);
    if (_rayTracingSupported) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationStructureProperties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &accelerationStructureProperties};
        vkGetPhysicalDeviceProperties2(_physicalDevice, &properties);
        _accelerationStructureScratchAlignment = std::max(1u, accelerationStructureProperties.minAccelerationStructureScratchOffsetAlignment);
    }

    log(Priority::Important, std::string("Vulkan device ") + _properties.deviceName + " selected");
    if (!sameGpuAsEngine) {
        log(Priority::Important, "the Vulkan device does not share memory with the simulation engine, rendering data transfers through host memory");
    }
    log(Priority::Important, std::string("hardware ray tracing is ") + (_rayTracingSupported ? "available" : "not available"));
    log(Priority::Important, std::string("geometry shaders use ") + (_geometryShaderSupported ? "native support" : "vertex-stage expansion"));
}

void VulkanContext::createDevice()
{
    std::vector<char const*> extensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (hasExtension(getDeviceExtensions(_physicalDevice), "VK_KHR_portability_subset"))
    {
        extensions.emplace_back("VK_KHR_portability_subset");
    }
    if (_memorySharingSupported) {
        extensions.emplace_back(ExternalMemoryExtensionName);
    }
    if (_rayTracingSupported) {
        extensions.insert(extensions.end(), RayTracingExtensions.begin(), RayTracingExtensions.end());
    }
    _hostImportAlignment = 0;
#if defined(__APPLE__)
    if (_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        && hasExtension(getDeviceExtensions(_physicalDevice), VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME))
    {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &host};
        vkGetPhysicalDeviceProperties2(_physicalDevice, &properties);
        _hostImportAlignment = host.minImportedHostPointerAlignment;
        extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
#endif

    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = _queueFamily,
        .queueCount = 1,
        .pQueuePriorities = &queuePriority,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, .rayQuery = VK_TRUE};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rayQueryFeatures,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features features12{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &accelerationStructureFeatures,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan13Features features13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = _rayTracingSupported ? &features12 : nullptr,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &features13,
    };
    features.features.geometryShader = _geometryShaderSupported ? VK_TRUE : VK_FALSE;
    features.features.largePoints = _largePointsSupported ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo deviceInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &features,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queueInfo,
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data(),
    };
    checkVkResult(vkCreateDevice(_physicalDevice, &deviceInfo, nullptr, &_device), "vkCreateDevice");
    volkLoadDevice(_device);
    vkGetDeviceQueue(_device, _queueFamily, 0, &_queue);

    VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = _queueFamily,
    };
    checkVkResult(vkCreateCommandPool(_device, &poolInfo, nullptr, &_commandPool), "vkCreateCommandPool");

    VkFenceCreateInfo fenceInfo{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    checkVkResult(vkCreateFence(_device, &fenceInfo, nullptr, &_submitFence), "vkCreateFence");
}

void VulkanContext::createDescriptorPool()
{
    std::vector<VkDescriptorPoolSize> poolSizes{
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, FrameDescriptorPoolSize * 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, FrameDescriptorPoolSize},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, FrameDescriptorPoolSize},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, FrameDescriptorPoolSize / 8},
    };
    if (_rayTracingSupported) {
        poolSizes.emplace_back(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, FrameDescriptorPoolSize / 8);
    }
    VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = FrameDescriptorPoolSize,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    };
    VkDescriptorPool pool;
    checkVkResult(vkCreateDescriptorPool(_device, &poolInfo, nullptr, &pool), "vkCreateDescriptorPool");
    _frameDescriptorPools.emplace_back(pool);
}

void VulkanContext::createSampler()
{
    VkSamplerCreateInfo samplerInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 0.0f,
    };
    checkVkResult(vkCreateSampler(_device, &samplerInfo, nullptr, &_linearClampSampler), "vkCreateSampler");
}

void VulkanContext::exportSharedHandle(VulkanBuffer& buffer)
{
    // The NVIDIA driver rejects every further import of the memory into CUDA once its first exported handle is closed.
    // Therefore, the handle stays open as long as the buffer exists.
#if defined(_WIN32)
    auto getHandle = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(vkGetDeviceProcAddr(_device, "vkGetMemoryWin32HandleKHR"));
    if (getHandle == nullptr) {
        throw std::runtime_error("vkGetMemoryWin32HandleKHR is not available.");
    }
    VkMemoryGetWin32HandleInfoKHR handleInfo{
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
        .memory = buffer.memory,
        .handleType = ExternalMemoryHandleType,
    };
    HANDLE handle = nullptr;
    checkVkResult(getHandle(_device, &handleInfo, &handle), "vkGetMemoryWin32HandleKHR");
    buffer.sharedHandle = handle;
#else
    auto getFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(_device, "vkGetMemoryFdKHR"));
    if (getFd == nullptr) {
        throw std::runtime_error("vkGetMemoryFdKHR is not available.");
    }
    VkMemoryGetFdInfoKHR fdInfo{
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = buffer.memory,
        .handleType = ExternalMemoryHandleType,
    };
    checkVkResult(getFd(_device, &fdInfo, &buffer.sharedFd), "vkGetMemoryFdKHR");
#endif
}

uint32_t VulkanContext::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties) const
{
    if (auto result = tryFindMemoryType(typeBits, properties)) {
        return *result;
    }
    throw std::runtime_error("No suitable Vulkan memory type found.");
}

std::optional<uint32_t> VulkanContext::tryFindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties) const
{
    // Host visible memory should not come from the small device local heap that is mapped into the address space
    auto undesiredProperties = (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0u;
    std::optional<uint32_t> fallback;
    for (uint32_t index = 0; index < _memoryProperties.memoryTypeCount; ++index) {
        auto flags = _memoryProperties.memoryTypes[index].propertyFlags;
        if ((typeBits & (1u << index)) == 0 || (flags & properties) != properties) {
            continue;
        }
        if ((flags & undesiredProperties) == 0) {
            return index;
        }
        if (!fallback) {
            fallback = index;
        }
    }
    return fallback;
}

void VulkanContext::runPendingDestructions(std::optional<uint64_t> completedFrameNumber)
{
    auto pendingDestructions = std::move(_pendingDestructions);
    _pendingDestructions.clear();
    for (auto& pending : pendingDestructions) {
        if (!completedFrameNumber || pending.frameNumber <= *completedFrameNumber) {
            pending.destroyFunc();
        } else {
            _pendingDestructions.emplace_back(std::move(pending));
        }
    }
}
