#pragma once

// The part of the Vulkan API that the renderer uses, implemented with WebGPU. The structures have the fields and the order of the original
// ones. WebGPU tracks the use of the resources itself, so barriers and image layouts have no effect.

#include <cstddef>
#include <cstdint>

#define VK_NULL_HANDLE nullptr
#define VK_DEFINE_HANDLE(Name) using Name = struct Name##_T*;

VK_DEFINE_HANDLE(VkInstance)
VK_DEFINE_HANDLE(VkPhysicalDevice)
VK_DEFINE_HANDLE(VkDevice)
VK_DEFINE_HANDLE(VkQueue)
VK_DEFINE_HANDLE(VkSurfaceKHR)
VK_DEFINE_HANDLE(VkSwapchainKHR)
VK_DEFINE_HANDLE(VkDebugUtilsMessengerEXT)
VK_DEFINE_HANDLE(VkCommandPool)
VK_DEFINE_HANDLE(VkCommandBuffer)
VK_DEFINE_HANDLE(VkFence)
VK_DEFINE_HANDLE(VkSemaphore)
VK_DEFINE_HANDLE(VkDeviceMemory)
VK_DEFINE_HANDLE(VkBuffer)
VK_DEFINE_HANDLE(VkImage)
VK_DEFINE_HANDLE(VkImageView)
VK_DEFINE_HANDLE(VkSampler)
VK_DEFINE_HANDLE(VkShaderModule)
VK_DEFINE_HANDLE(VkPipeline)
VK_DEFINE_HANDLE(VkPipelineLayout)
VK_DEFINE_HANDLE(VkDescriptorPool)
VK_DEFINE_HANDLE(VkDescriptorSet)
VK_DEFINE_HANDLE(VkDescriptorSetLayout)
VK_DEFINE_HANDLE(VkAccelerationStructureKHR)

using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkDeviceAddress = uint64_t;

enum VkResult
{
    VK_SUCCESS = 0,
    VK_ERROR_UNKNOWN = -13,
};

enum VkStructureType
{
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
    VK_STRUCTURE_TYPE_RENDERING_INFO,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
};

enum VkFormat
{
    VK_FORMAT_UNDEFINED,
    VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_D32_SFLOAT,
};

enum VkColorSpaceKHR
{
    VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
};

enum VkImageLayout
{
    VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_LAYOUT_GENERAL,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
};

enum VkPrimitiveTopology
{
    VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
    VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
};

enum VkPipelineBindPoint
{
    VK_PIPELINE_BIND_POINT_COMPUTE,
};

enum VkDescriptorType
{
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
};

enum VkIndexType
{
    VK_INDEX_TYPE_UINT32,
};

enum VkFilter
{
    VK_FILTER_NEAREST,
    VK_FILTER_LINEAR,
};

enum VkSamplerMipmapMode
{
    VK_SAMPLER_MIPMAP_MODE_NEAREST,
    VK_SAMPLER_MIPMAP_MODE_LINEAR,
};

enum VkSamplerAddressMode
{
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
};

enum VkAttachmentLoadOp
{
    VK_ATTACHMENT_LOAD_OP_LOAD,
    VK_ATTACHMENT_LOAD_OP_CLEAR,
};

enum VkAttachmentStoreOp
{
    VK_ATTACHMENT_STORE_OP_STORE,
};

using VkImageAspectFlags = VkFlags;
inline constexpr VkImageAspectFlags VK_IMAGE_ASPECT_COLOR_BIT = 1;
inline constexpr VkImageAspectFlags VK_IMAGE_ASPECT_DEPTH_BIT = 2;

using VkImageUsageFlags = VkFlags;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_TRANSFER_SRC_BIT = 1;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_TRANSFER_DST_BIT = 2;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_SAMPLED_BIT = 4;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_STORAGE_BIT = 8;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT = 16;
inline constexpr VkImageUsageFlags VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 32;

using VkBufferUsageFlags = VkFlags;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 1;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT = 2;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 16;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 32;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_INDEX_BUFFER_BIT = 64;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_VERTEX_BUFFER_BIT = 128;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0;
inline constexpr VkBufferUsageFlags VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR = 0;

using VkMemoryPropertyFlags = VkFlags;
using VkShaderStageFlags = VkFlags;
using VkShaderStageFlagBits = VkFlags;
inline constexpr VkShaderStageFlagBits VK_SHADER_STAGE_COMPUTE_BIT = 32;

using VkPipelineStageFlags2 = uint64_t;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_NONE = 0;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT = 0;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_COPY_BIT = 0;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT = 0;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT = 0;
inline constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT = 0;

using VkAccessFlags2 = uint64_t;
inline constexpr VkAccessFlags2 VK_ACCESS_2_NONE = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_MEMORY_READ_BIT = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_MEMORY_WRITE_BIT = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_TRANSFER_WRITE_BIT = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_INDEX_READ_BIT = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT = 0;
inline constexpr VkAccessFlags2 VK_ACCESS_2_SHADER_STORAGE_READ_BIT = 0;

inline constexpr uint32_t VK_QUEUE_FAMILY_IGNORED = ~0u;
inline constexpr float VK_LOD_CLAMP_NONE = 32.0f;
inline constexpr VkDeviceSize VK_WHOLE_SIZE = ~0ull;

struct VkOffset2D
{
    int32_t x;
    int32_t y;
};

struct VkExtent2D
{
    uint32_t width;
    uint32_t height;
};

struct VkRect2D
{
    VkOffset2D offset;
    VkExtent2D extent;
};

struct VkOffset3D
{
    int32_t x;
    int32_t y;
    int32_t z;
};

struct VkExtent3D
{
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct VkViewport
{
    float x;
    float y;
    float width;
    float height;
    float minDepth;
    float maxDepth;
};

struct VkSurfaceFormatKHR
{
    VkFormat format;
    VkColorSpaceKHR colorSpace;
};

struct VkPhysicalDeviceProperties
{
    struct
    {
        uint32_t maxImageDimension2D = 0;
    } limits;
};

struct VkPhysicalDeviceMemoryProperties
{};

struct VkDescriptorBufferInfo
{
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkDescriptorImageInfo
{
    VkSampler sampler;
    VkImageView imageView;
    VkImageLayout imageLayout;
};

struct VkWriteDescriptorSet
{
    VkStructureType sType;
    void const* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    VkDescriptorType descriptorType;
    VkDescriptorImageInfo const* pImageInfo;
    VkDescriptorBufferInfo const* pBufferInfo;
};

struct VkWriteDescriptorSetAccelerationStructureKHR
{
    VkStructureType sType;
    void const* pNext;
    uint32_t accelerationStructureCount;
    VkAccelerationStructureKHR const* pAccelerationStructures;
};

struct VkDescriptorSetLayoutBinding
{
    uint32_t binding;
    VkDescriptorType descriptorType;
    uint32_t descriptorCount;
    VkShaderStageFlags stageFlags;
};

struct VkDescriptorSetLayoutCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    VkDescriptorSetLayoutBinding const* pBindings;
};

struct VkPipelineLayoutCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    VkDescriptorSetLayout const* pSetLayouts;
};

// Contains GLSL instead of SPIR-V, see GlslCompiler.cpp
struct VkShaderModuleCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    size_t codeSize;
    uint32_t const* pCode;
};

struct VkPipelineShaderStageCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    VkShaderStageFlagBits stage;
    VkShaderModule module;
    char const* pName;
};

struct VkComputePipelineCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
};

struct VkAabbPositionsKHR
{
    float minX;
    float minY;
    float minZ;
    float maxX;
    float maxY;
    float maxZ;
};

struct VkImageSubresourceRange
{
    VkImageAspectFlags aspectMask;
    uint32_t baseMipLevel;
    uint32_t levelCount;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
};

struct VkImageSubresourceLayers
{
    VkImageAspectFlags aspectMask;
    uint32_t mipLevel;
    uint32_t baseArrayLayer;
    uint32_t layerCount;
};

struct VkMemoryBarrier2
{
    VkStructureType sType;
    void const* pNext;
    VkPipelineStageFlags2 srcStageMask;
    VkAccessFlags2 srcAccessMask;
    VkPipelineStageFlags2 dstStageMask;
    VkAccessFlags2 dstAccessMask;
};

struct VkImageMemoryBarrier2
{
    VkStructureType sType;
    void const* pNext;
    VkPipelineStageFlags2 srcStageMask;
    VkAccessFlags2 srcAccessMask;
    VkPipelineStageFlags2 dstStageMask;
    VkAccessFlags2 dstAccessMask;
    VkImageLayout oldLayout;
    VkImageLayout newLayout;
    uint32_t srcQueueFamilyIndex;
    uint32_t dstQueueFamilyIndex;
    VkImage image;
    VkImageSubresourceRange subresourceRange;
};

struct VkDependencyInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags dependencyFlags;
    uint32_t memoryBarrierCount;
    VkMemoryBarrier2 const* pMemoryBarriers;
    uint32_t bufferMemoryBarrierCount;
    void const* pBufferMemoryBarriers;
    uint32_t imageMemoryBarrierCount;
    VkImageMemoryBarrier2 const* pImageMemoryBarriers;
};

struct VkBufferCopy
{
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct VkBufferImageCopy
{
    VkDeviceSize bufferOffset;
    uint32_t bufferRowLength;
    uint32_t bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D imageOffset;
    VkExtent3D imageExtent;
};

struct VkImageBlit
{
    VkImageSubresourceLayers srcSubresource;
    VkOffset3D srcOffsets[2];
    VkImageSubresourceLayers dstSubresource;
    VkOffset3D dstOffsets[2];
};

union VkClearColorValue
{
    float float32[4];
    int32_t int32[4];
    uint32_t uint32[4];
};

struct VkClearDepthStencilValue
{
    float depth;
    uint32_t stencil;
};

union VkClearValue
{
    VkClearColorValue color;
    VkClearDepthStencilValue depthStencil;
};

struct VkRenderingAttachmentInfo
{
    VkStructureType sType;
    void const* pNext;
    VkImageView imageView;
    VkImageLayout imageLayout;
    VkFlags resolveMode;
    VkImageView resolveImageView;
    VkImageLayout resolveImageLayout;
    VkAttachmentLoadOp loadOp;
    VkAttachmentStoreOp storeOp;
    VkClearValue clearValue;
};

struct VkRenderingInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    VkRect2D renderArea;
    uint32_t layerCount;
    uint32_t viewMask;
    uint32_t colorAttachmentCount;
    VkRenderingAttachmentInfo const* pColorAttachments;
    VkRenderingAttachmentInfo const* pDepthAttachment;
    VkRenderingAttachmentInfo const* pStencilAttachment;
};

struct VkSamplerCreateInfo
{
    VkStructureType sType;
    void const* pNext;
    VkFlags flags;
    VkFilter magFilter;
    VkFilter minFilter;
    VkSamplerMipmapMode mipmapMode;
    VkSamplerAddressMode addressModeU;
    VkSamplerAddressMode addressModeV;
    VkSamplerAddressMode addressModeW;
    float mipLodBias;
    uint32_t anisotropyEnable;
    float maxAnisotropy;
    uint32_t compareEnable;
    VkFlags compareOp;
    float minLod;
    float maxLod;
};

VkResult vkCreateSampler(VkDevice device, VkSamplerCreateInfo const* info, void const* allocator, VkSampler* sampler);
void vkDestroySampler(VkDevice device, VkSampler sampler, void const* allocator);

// The pipelines derive the layouts of their descriptor sets from the shaders
VkResult
vkCreateDescriptorSetLayout(VkDevice device, VkDescriptorSetLayoutCreateInfo const* info, void const* allocator, VkDescriptorSetLayout* descriptorSetLayout);
void vkDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout, void const* allocator);
VkResult vkCreatePipelineLayout(VkDevice device, VkPipelineLayoutCreateInfo const* info, void const* allocator, VkPipelineLayout* pipelineLayout);
void vkDestroyPipelineLayout(VkDevice device, VkPipelineLayout pipelineLayout, void const* allocator);
void vkUpdateDescriptorSets(VkDevice device, uint32_t numWrites, VkWriteDescriptorSet const* writes, uint32_t numCopies, void const* copies);

VkResult vkCreateShaderModule(VkDevice device, VkShaderModuleCreateInfo const* info, void const* allocator, VkShaderModule* shaderModule);
void vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule, void const* allocator);
VkResult vkCreateComputePipelines(
    VkDevice device,
    void const* pipelineCache,
    uint32_t numPipelines,
    VkComputePipelineCreateInfo const* infos,
    void const* allocator,
    VkPipeline* pipelines);
void vkDestroyPipeline(VkDevice device, VkPipeline pipeline, void const* allocator);

inline void vkCmdPipelineBarrier2(VkCommandBuffer, VkDependencyInfo const*) {}

void vkCmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, uint32_t data);
void vkCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint bindPoint, VkPipeline pipeline);
void vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint bindPoint,
    VkPipelineLayout layout,
    uint32_t firstSet,
    uint32_t numSets,
    VkDescriptorSet const* descriptorSets,
    uint32_t numDynamicOffsets,
    uint32_t const* dynamicOffsets);
void vkCmdDispatch(VkCommandBuffer commandBuffer, uint32_t numGroupsX, uint32_t numGroupsY, uint32_t numGroupsZ);

void vkCmdBeginRendering(VkCommandBuffer commandBuffer, VkRenderingInfo const* info);
void vkCmdEndRendering(VkCommandBuffer commandBuffer);
void vkCmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t numViewports, VkViewport const* viewports);
void vkCmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t numScissors, VkRect2D const* scissors);
void vkCmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t numBindings, VkBuffer const* buffers, VkDeviceSize const* offsets);
void vkCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType indexType);
void vkCmdDraw(VkCommandBuffer commandBuffer, uint32_t numVertices, uint32_t numInstances, uint32_t firstVertex, uint32_t firstInstance);
void vkCmdDrawIndexed(
    VkCommandBuffer commandBuffer,
    uint32_t numIndices,
    uint32_t numInstances,
    uint32_t firstIndex,
    int32_t vertexOffset,
    uint32_t firstInstance);

void vkCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer source, VkBuffer target, uint32_t numRegions, VkBufferCopy const* regions);
void vkCmdCopyBufferToImage(
    VkCommandBuffer commandBuffer,
    VkBuffer source,
    VkImage target,
    VkImageLayout targetLayout,
    uint32_t numRegions,
    VkBufferImageCopy const* regions);
void vkCmdCopyImageToBuffer(
    VkCommandBuffer commandBuffer,
    VkImage source,
    VkImageLayout sourceLayout,
    VkBuffer target,
    uint32_t numRegions,
    VkBufferImageCopy const* regions);
void vkCmdBlitImage(
    VkCommandBuffer commandBuffer,
    VkImage source,
    VkImageLayout sourceLayout,
    VkImage target,
    VkImageLayout targetLayout,
    uint32_t numRegions,
    VkImageBlit const* regions,
    VkFilter filter);
