#include <Rendering/Impl/VulkanContext.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <format>

#include "VulkanCommands.h"
#include "../WebGpuContext.h"

/************************************************************************/
/* WebGPU version of source/Rendering/Impl/VulkanContext.cpp            */
/************************************************************************/
VulkanBarriers& VulkanBarriers::add(VulkanImage&, ImageUsage)
{
    return *this;
}

VulkanBarriers& VulkanBarriers::add(VulkanBuffer&, BufferUsage)
{
    return *this;
}

void VulkanBarriers::record(VkCommandBuffer) {}

void checkVkResult(VkResult result, char const* operation)
{
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string("Graphics error in ") + operation);
    }
}

void VulkanContext::setup(GLFWwindow*, std::optional<GpuUuid> const&)
{
    WebGpuContext::get().init();

    // The user interface would freeze if the kernels were compiled when they are needed
    webgpu::compileKernels();

    VkSamplerCreateInfo samplerInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    _properties.limits.maxImageDimension2D = WebGpuContext::get().getLimits().maxTextureDimension2D;
    checkVkResult(vkCreateSampler(_device, &samplerInfo, nullptr, &_linearClampSampler), "vkCreateSampler");
    _active = true;
}

void VulkanContext::shutdown()
{
    if (!_active) {
        return;
    }
    releasePendingResources();
    if (_dummyImage) {
        destroyImage(*_dummyImage);
        _dummyImage.reset();
    }
    vkDestroySampler(_device, _linearClampSampler, nullptr);
    _linearClampSampler = VK_NULL_HANDLE;
    _active = false;
}

bool VulkanContext::isActive() const
{
    return _active;
}

VkPhysicalDeviceProperties const& VulkanContext::getProperties() const
{
    return _properties;
}

VkDevice VulkanContext::getDevice() const
{
    return _device;
}

VkSampler VulkanContext::getLinearClampSampler() const
{
    return _linearClampSampler;
}

VulkanImage const& VulkanContext::getDummyImage()
{
    if (!_dummyImage) {
        uint8_t const black[] = {0, 0, 0, 255};
        _dummyImage = createSampledImage(black, {1, 1});
    }
    return *_dummyImage;
}

bool VulkanContext::isMemorySharingSupported() const
{
    return true;
}

// WebGPU has no ray queries
bool VulkanContext::isHardwareRayTracingSupported() const
{
    return false;
}

VulkanBuffer VulkanContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags, VulkanMemory memory)
{
    auto alignedSize = (std::max<VkDeviceSize>(size, 1) + 3) / 4 * 4;
    auto buffer = new VkBuffer_T();
    buffer->hostVisible = memory == VulkanMemory::HostVisible || memory == VulkanMemory::HostReadback;
    if (buffer->hostVisible) {
        buffer->hostData.resize(alignedSize);
    } else {
        wgpu::BufferDescriptor descriptor;
        descriptor.size = alignedSize;
        descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;

        // WebGPU itself reports a buffer that is too large only later
        auto const& limits = WebGpuContext::get().getLimits();
        if (alignedSize > std::min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)) {
            delete buffer;
            throw std::runtime_error(std::format("A buffer with {} bytes exceeds the limits of the GPU.", alignedSize));
        }
        buffer->buffer = WebGpuContext::get().getDevice().CreateBuffer(&descriptor);
    }
    return VulkanBuffer{.buffer = buffer, .size = size, .allocationSize = alignedSize, .mapped = buffer->hostVisible ? buffer->hostData.data() : nullptr};
}

void VulkanContext::destroyBuffer(VulkanBuffer& buffer)
{
    if (buffer.buffer != VK_NULL_HANDLE) {
        if (buffer.buffer->buffer) {
            buffer.buffer->buffer.Destroy();
        }
        delete buffer.buffer;
    }
    buffer = VulkanBuffer();
}

SharedGeometryMemory VulkanContext::exportMemory(VulkanBuffer const& buffer)
{
    // The engine uses the same device, see cudaImportExternalMemory
    return SharedGeometryMemory{.fd = reinterpret_cast<intptr_t>(buffer.buffer->buffer.Get()), .allocationSize = buffer.allocationSize};
}

VulkanImage VulkanContext::createImage(IntVector2D const& size, VkFormat format, VkImageUsageFlags usage, uint32_t mipLevels)
{
    auto isDepth = format == VK_FORMAT_D32_SFLOAT;
    wgpu::TextureDescriptor descriptor;
    descriptor.size = {static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), 1};
    descriptor.format = webgpu::toTextureFormat(format);
    descriptor.mipLevelCount = mipLevels;
    auto addUsage = [&](bool condition, wgpu::TextureUsage value) {
        if (condition) {
            descriptor.usage |= value;
        }
    };
    addUsage(usage & VK_IMAGE_USAGE_SAMPLED_BIT, wgpu::TextureUsage::TextureBinding);
    addUsage(usage & VK_IMAGE_USAGE_STORAGE_BIT, wgpu::TextureUsage::StorageBinding);
    addUsage(usage & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT), wgpu::TextureUsage::CopySrc);
    addUsage(usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT, wgpu::TextureUsage::CopyDst);

    // The mipmaps are rendered
    auto isAttachment = (usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
    addUsage(isAttachment || mipLevels > 1, wgpu::TextureUsage::RenderAttachment);

    auto texture = WebGpuContext::get().getDevice().CreateTexture(&descriptor);
    return VulkanImage{
        .image = new VkImage_T{texture},
        .view = new VkImageView_T{texture.CreateView(), texture},
        .format = format,
        .aspect = isDepth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
        .size = size,
        .mipLevels = mipLevels,
    };
}

VulkanImage VulkanContext::createSampledImage(uint8_t const* pixels, IntVector2D const& size)
{
    auto sizeInBytes = static_cast<VkDeviceSize>(size.x) * size.y * 4;
    auto stagingBuffer = createBuffer(sizeInBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanMemory::HostVisible);
    std::memcpy(stagingBuffer.mapped, pixels, sizeInBytes);
    auto result = createImage(size, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VkBufferImageCopy region{.imageExtent = {static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), 1}};
    vkCmdCopyBufferToImage(VK_NULL_HANDLE, stagingBuffer.buffer, result.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    destroyBuffer(stagingBuffer);
    return result;
}

void VulkanContext::destroyImage(VulkanImage& image)
{
    if (image.image != VK_NULL_HANDLE) {
        image.image->texture.Destroy();
        delete image.image;
        delete image.view;
    }
    image = VulkanImage();
}

void VulkanContext::useImage(VkCommandBuffer, VulkanImage&, ImageUsage) {}

void VulkanContext::submitAndWait(std::function<void(VkCommandBuffer)> const& recordFunc)
{
    VkCommandBuffer_T commandBuffer;
    recordFunc(&commandBuffer);
    commandBuffer.submit();
    commandBuffer.finishReadbacks();
}

// WebGPU keeps resources alive until the submitted commands have been executed
void VulkanContext::waitIdle() {}

void VulkanContext::releasePendingResources()
{
    runPendingDestructions(std::nullopt);
}

VkDescriptorSet VulkanContext::allocateFrameDescriptorSet(VkDescriptorSetLayout)
{
    auto result = new VkDescriptorSet_T();
    destroyLater([result] { delete result; });
    return result;
}

void VulkanContext::destroyLater(std::function<void()> const& destroyFunc)
{
    if (_active) {
        _pendingDestructions.emplace_back(_frameNumber, destroyFunc);
    }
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
}

uint64_t VulkanContext::getFrameNumber() const
{
    return _frameNumber;
}

void VulkanContext::advanceFrameNumber()
{
    ++_frameNumber;
}

void VulkanContext::completeFrame()
{
    onFrameCompleted(_frameNumber);
    advanceFrameNumber();
}

void VulkanContext::runPendingDestructions(std::optional<uint64_t> completedFrameNumber)
{
    auto pendingDestructions = std::exchange(_pendingDestructions, {});
    for (auto& pending : pendingDestructions) {
        if (!completedFrameNumber || pending.frameNumber <= *completedFrameNumber) {
            pending.destroyFunc();
        } else {
            _pendingDestructions.emplace_back(std::move(pending));
        }
    }
}
