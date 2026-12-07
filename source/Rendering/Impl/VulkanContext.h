#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <volk.h>

#include <Base/Definitions.h>
#include <Base/Singleton.h>

#include <Engine/Interface/Definitions.h>
#include <Engine/Interface/GeometryBuffers.h>

#include "Definitions.h"

struct VulkanBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize allocationSize = 0;
    bool dedicatedAllocation = false;
    void* mapped = nullptr;
    void* sharedHandle = nullptr;  // Windows
    int sharedFd = -1;             // Linux
    void const* importedHostPointer = nullptr;
    std::shared_ptr<void const> hostOwner;

    // State after the commands recorded so far, only tracked for buffers used with VulkanBarriers
    VkPipelineStageFlags2 lastStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 lastAccesses = VK_ACCESS_2_NONE;
};

struct VulkanImage
{
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    IntVector2D size;
    uint32_t mipLevels = 1;

    // State after the commands recorded so far
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 lastStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 lastAccesses = VK_ACCESS_2_NONE;
};

enum class ImageUsage
{
    ColorAttachment,
    DepthAttachment,
    ShaderRead,

    // Accesses of compute shaders to images that stay in the general layout, read either as storage image or through a sampler
    ComputeRead,
    ComputeReadWrite,

    TransferSource,
    TransferDestination,
};

enum class BufferUsage
{
    ComputeRead,
    ComputeReadWrite,
    ClearDestination,

    // Inputs and outputs of acceleration structure builds, the outputs include the acceleration structures and the scratch memory
    BuildInput,
    BuildOutput,

    // Acceleration structure traversed by ray queries in compute shaders
    RayQuery,
};

// Collects the barriers before images and buffers are used in another way and records them in one command. Reads after reads need none.
// The buffers share one memory barrier.
class VulkanBarriers
{
public:
    VulkanBarriers& add(VulkanImage& image, ImageUsage usage);
    VulkanBarriers& add(VulkanBuffer& buffer, BufferUsage usage);
    void record(VkCommandBuffer commandBuffer);

private:
    std::vector<VkImageMemoryBarrier2> _imageBarriers;
    std::optional<VkMemoryBarrier2> _memoryBarrier;
};

enum class VulkanMemory
{
    DeviceLocal,
    DeviceLocalShareable,
    HostVisible,
    DeviceLocalHostVisible,

    // Host visible memory that is cached on the host if possible, so that reading results back is fast
    HostReadback,
};

void checkVkResult(VkResult result, char const* operation);

struct VulkanCommandBufferCompletion
{
    bool completed = false;
};

// Owns the Vulkan instance and device and provides the basic resource handling
class VulkanContext
{
    MAKE_SINGLETON(VulkanContext);

public:
    // The device whose UUID matches the one of the GPU engine is preferred, so that both can share memory
    void setup(GLFWwindow* window, std::optional<GpuUuid> const& preferredGpu);
    void shutdown();
    bool isActive() const;

    VkInstance getInstance() const;
    VkPhysicalDevice getPhysicalDevice() const;
    VkDevice getDevice() const;
    uint32_t getQueueFamily() const;
    VkQueue getQueue() const;
    VkSurfaceKHR getSurface() const;
    VkPhysicalDeviceProperties const& getProperties() const;
    VkSampler getLinearClampSampler() const;

    // Black image in shader read layout for samplers without texture
    VulkanImage const& getDummyImage();

    // Whether buffer memory can be exported to the GPU engine
    bool isMemorySharingSupported() const;

    // Whether acceleration structures and ray queries are available, i.e. whether the GPU has ray tracing hardware
    bool isRayTracingSupported() const;
    bool isGeometryShaderSupported() const;
    VkDeviceSize getAccelerationStructureScratchAlignment() const;

    // Buffers with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT get memory that provides a device address
    VulkanBuffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VulkanMemory memory);
    VkDeviceSize getHostImportAlignment() const;
    std::optional<VulkanBuffer>
    tryImportHostBuffer(std::span<std::byte const> data, uint64_t allocationSize, std::shared_ptr<void const> owner, VkBufferUsageFlags usage);
    void destroyBuffer(VulkanBuffer& buffer);
    SharedGeometryMemory exportMemory(VulkanBuffer const& buffer);
    VkDeviceAddress getDeviceAddress(VulkanBuffer const& buffer) const;

    VulkanImage createImage(IntVector2D const& size, VkFormat format, VkImageUsageFlags usage, uint32_t mipLevels = 1);

    // Creates an image in shader read layout from RGBA pixels
    VulkanImage createSampledImage(uint8_t const* pixels, IntVector2D const& size);
    void destroyImage(VulkanImage& image);
    static void useImage(VkCommandBuffer commandBuffer, VulkanImage& image, ImageUsage usage);

    // Records the commands into an own command buffer, submits it and waits for its completion
    void submitAndWait(std::function<void(VkCommandBuffer)> const& recordFunc);
    void startCommandBufferTracking(VkCommandBuffer commandBuffer);
    void notifyCommandBufferCompleted(VkCommandBuffer commandBuffer);
    void forgetCommandBuffer(VkCommandBuffer commandBuffer);
    std::shared_ptr<VulkanCommandBufferCompletion const> getCommandBufferCompletion(VkCommandBuffer commandBuffer) const;
    void waitIdle();

    // Waits for the GPU and destroys all resources whose destruction has been postponed
    void releasePendingResources();

    // Descriptor sets that stay valid until the current frame has been rendered
    VkDescriptorSet allocateFrameDescriptorSet(VkDescriptorSetLayout layout);

    // Destroys resources once the GPU has finished the frame being prepared, which may still use them
    void destroyLater(std::function<void()> const& destroyFunc);
    void destroyBufferLater(VulkanBuffer& buffer);
    void destroyImageLater(VulkanImage& image);

    // Called by the frame renderer when all commands of a frame have been executed
    void onFrameCompleted(uint64_t frameNumber);
    uint64_t getFrameNumber() const;
    void advanceFrameNumber();

private:
    void createInstance();
    void selectPhysicalDevice(std::optional<GpuUuid> const& preferredGpu);
    void createDevice();
    void createDescriptorPool();
    void createSampler();

    void exportSharedHandle(VulkanBuffer& buffer);
    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties) const;
    std::optional<uint32_t> tryFindMemoryType(uint32_t typeBits, VkMemoryPropertyFlags properties) const;
    void runPendingDestructions(std::optional<uint64_t> completedFrameNumber);

    bool _active = false;
    VkInstance _instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT _debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR _surface = VK_NULL_HANDLE;
    VkPhysicalDevice _physicalDevice = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties _properties = {};
    VkPhysicalDeviceMemoryProperties _memoryProperties = {};
    bool _memorySharingSupported = false;
    bool _largePointsSupported = false;
    bool _geometryShaderSupported = false;
    bool _rayTracingSupported = false;
    VkDeviceSize _hostImportAlignment = 0;
    VkDeviceSize _accelerationStructureScratchAlignment = 256;
    VkDevice _device = VK_NULL_HANDLE;
    uint32_t _queueFamily = 0;
    VkQueue _queue = VK_NULL_HANDLE;
    VkCommandPool _commandPool = VK_NULL_HANDLE;
    VkFence _submitFence = VK_NULL_HANDLE;
    VkSampler _linearClampSampler = VK_NULL_HANDLE;
    std::optional<VulkanImage> _dummyImage;

    std::vector<VkDescriptorPool> _frameDescriptorPools;
    size_t _currentFrameDescriptorPool = 0;

    uint64_t _frameNumber = 0;
    struct PendingDestruction
    {
        uint64_t frameNumber = 0;
        std::function<void()> destroyFunc;
    };
    std::vector<PendingDestruction> _pendingDestructions;
    std::unordered_map<VkCommandBuffer, std::shared_ptr<VulkanCommandBufferCompletion>> _commandBufferCompletions;
};
