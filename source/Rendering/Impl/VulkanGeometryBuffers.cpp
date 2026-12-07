#include "VulkanGeometryBuffers.h"

#include <algorithm>
#include <cstring>

#include <Base/Definitions.h>
#include <Base/GlobalSettings.h>

namespace
{
    // Storage access lets the ray tracing derive its scene from the buffers
    auto constexpr GeometryBufferUsage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
}

VulkanGeometryBuffers _VulkanGeometryBuffers::create(UploadMode uploadMode)
{
    return VulkanGeometryBuffers(new _VulkanGeometryBuffers(uploadMode));
}

bool _VulkanGeometryBuffers::usesDirectHostMemory() const
{
    return _directHostMemory;
}

_VulkanGeometryBuffers::MemoryUsage _VulkanGeometryBuffers::getMemoryUsage() const
{
    MemoryUsage result;
    for (auto const& buffer : _buffers)
    {
        result.geometryBytes += buffer.allocationSize;
        if (buffer.hostOwner)
        {
            result.importedBytes += buffer.allocationSize;
        }
    }
    for (auto const& buffer : _stagingBuffers)
    {
        result.stagingBytes += buffer.allocationSize;
    }
    return result;
}

std::span<std::byte const> _VulkanGeometryBuffers::getHostData(GeometryBufferType type) const
{
    auto const& buffer = _directHostMemory ? _buffers.at(type) : _stagingBuffers.at(type);
    if (buffer.mapped == nullptr)
    {
        return {};
    }
    auto size = GeometryBufferLayout::getNumElements(getNumObjects(), type) * GeometryBufferLayout::ElementSizes.at(type);
    CHECK(size <= buffer.size);
    return {static_cast<std::byte const*>(buffer.mapped), static_cast<size_t>(size)};
}

_VulkanGeometryBuffers::~_VulkanGeometryBuffers()
{
    for (auto& buffer : _buffers) {
        VulkanContext::get().destroyBufferLater(buffer);
    }
    for (auto& buffer : _stagingBuffers) {
        VulkanContext::get().destroyBufferLater(buffer);
    }
}

bool _VulkanGeometryBuffers::isMemoryShareable() const
{
    return _shareable;
}

SharedGeometryMemory _VulkanGeometryBuffers::shareMemory(GeometryBufferType type)
{
    return VulkanContext::get().exportMemory(_buffers.at(type));
}

void _VulkanGeometryBuffers::upload(GeometryBufferType type, void const* data, uint64_t sizeInBytes)
{
    detachImportedStorage(type);
    auto const& destination = _directHostMemory ? _buffers.at(type) : _stagingBuffers.at(type);
    if (destination.mapped == nullptr || sizeInBytes > destination.size)
    {
        throw AlienException("Geometry upload requires sufficient mapped memory.");
    }
    std::memcpy(destination.mapped, data, sizeInBytes);
    _pendingUploadSizes.at(type) = std::max(_pendingUploadSizes.at(type), sizeInBytes);
}

void _VulkanGeometryBuffers::download(GeometryBufferType type, void* data, uint64_t sizeInBytes) const
{
    auto const& stagingBuffer = _directHostMemory ? _buffers.at(type) : _stagingBuffers.at(type);
    if (stagingBuffer.mapped != nullptr) {
        std::memcpy(data, stagingBuffer.mapped, sizeInBytes);
        return;
    }
    auto& context = VulkanContext::get();
    auto readbackBuffer = context.createBuffer(sizeInBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostVisible);
    context.submitAndWait([&](VkCommandBuffer commandBuffer) {
        VkBufferCopy region{.size = sizeInBytes};
        vkCmdCopyBuffer(commandBuffer, _buffers.at(type).buffer, readbackBuffer.buffer, 1, &region);
    });
    std::memcpy(data, readbackBuffer.mapped, sizeInBytes);
    context.destroyBuffer(readbackBuffer);
}

void _VulkanGeometryBuffers::copyFrom(_GeometryBuffers const& source)
{
    if (&source == this) {
        return;
    }
    auto counts = source.getNumObjects();
    auto& context = VulkanContext::get();
    auto views = dynamic_cast<_HostGeometryViewBuffers const*>(&source);
    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type) {
        auto elements = GeometryBufferLayout::getNumElements(counts, type);
        auto elementSize = GeometryBufferLayout::ElementSizes.at(type);
        auto size = elements * elementSize;
        if (_directHostMemory && views && size != 0 && context.getHostImportAlignment() != 0)
        {
            auto memory = views->getBorrowedMemory(type);
            if (memory.data.size() == size && memory.owner && memory.allocationSize != 0)
            {
                auto const& current = _buffers.at(type);
                if (current.importedHostPointer == memory.data.data() && current.hostOwner == memory.owner && current.size >= size)
                {
                    _pendingUploadSizes.at(type) = size;
                    continue;
                }
                if (auto imported = context.tryImportHostBuffer(memory.data, memory.allocationSize, memory.owner, GeometryBufferUsage))
                {
                    // Prior GPU reads are complete. Headless captures do not advance the frame retirement queue.
                    context.destroyBuffer(_buffers.at(type));
                    context.destroyBuffer(_stagingBuffers.at(type));
                    _buffers.at(type) = std::move(*imported);
                    setBufferCapacity(type, elements);
                    _pendingUploadSizes.at(type) = size;
                    continue;
                }
            }
        }
        if (_buffers.at(type).hostOwner || elements >= getCapacity(type))
        {
            auto capacity = std::max(elements * 2, GeometryBufferLayout::MinCapacities.at(type));
            reallocate(type, capacity * elementSize);
            setBufferCapacity(type, capacity);
        }
        if (size != 0) {
            auto const& staging = _directHostMemory ? _buffers.at(type) : _stagingBuffers.at(type);
            if (staging.mapped == nullptr || size > staging.size) {
                throw AlienException("Geometry snapshot upload requires sufficient mapped memory.");
            }
            source.download(type, staging.mapped, size);
        }
        _pendingUploadSizes.at(type) = size;
    }
    setObjectCounts(counts, source.getShadowGridLayout());
}

void _VulkanGeometryBuffers::detachImportedStorage(GeometryBufferType type)
{
    auto previous = _buffers.at(type);
    if (!previous.hostOwner)
    {
        return;
    }
    auto capacity = std::max(getCapacity(type), GeometryBufferLayout::MinCapacities.at(type));
    reallocate(type, capacity * GeometryBufferLayout::ElementSizes.at(type));
    setBufferCapacity(type, capacity);
    std::memcpy(_buffers.at(type).mapped, previous.importedHostPointer, previous.size);
    _pendingUploadSizes.at(type) = previous.size;
}

void _VulkanGeometryBuffers::prepareForRendering(VkCommandBuffer commandBuffer)
{
    auto copied = false;
    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type) {
        auto& pendingUploadSize = _pendingUploadSizes.at(type);
        if (pendingUploadSize > 0) {
            if (!_directHostMemory)
            {
                VkBufferCopy region{.size = pendingUploadSize};
                vkCmdCopyBuffer(commandBuffer, _stagingBuffers.at(type).buffer, _buffers.at(type).buffer, 1, &region);
            }
            pendingUploadSize = 0;
            copied = true;
        }
    }
    if (!copied) {
        return;
    }
    VkMemoryBarrier2 barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = _directHostMemory ? VK_PIPELINE_STAGE_2_HOST_BIT : VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = _directHostMemory ? VK_ACCESS_2_HOST_WRITE_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        .dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
    };
    VkDependencyInfo dependencyInfo{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
}

VkBuffer _VulkanGeometryBuffers::getBuffer(GeometryBufferType type) const
{
    return _buffers.at(type).buffer;
}

void _VulkanGeometryBuffers::reallocate(GeometryBufferType type, uint64_t sizeInBytes)
{
    auto& context = VulkanContext::get();
    auto memory = _shareable ? VulkanMemory::DeviceLocalShareable : _directHostMemory ? VulkanMemory::DeviceLocalHostVisible : VulkanMemory::DeviceLocal;
    auto buffer = context.createBuffer(sizeInBytes, GeometryBufferUsage, memory);
    VulkanBuffer stagingBuffer;
    if (!_shareable && !_directHostMemory)
    {
        try {
            stagingBuffer = context.createBuffer(sizeInBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VulkanMemory::HostVisible);
        } catch (...) {
            context.destroyBuffer(buffer);
            throw;
        }
    }

    if (_buffers.at(type).hostOwner)
    {
        context.destroyBuffer(_buffers.at(type));
    }
    else
    {
        context.destroyBufferLater(_buffers.at(type));
    }
    context.destroyBufferLater(_stagingBuffers.at(type));
    _buffers.at(type) = buffer;
    _stagingBuffers.at(type) = stagingBuffer;
    _pendingUploadSizes.at(type) = 0;
}

_VulkanGeometryBuffers::_VulkanGeometryBuffers(UploadMode uploadMode)
    : _shareable(VulkanContext::get().isMemorySharingSupported() && GlobalSettings::get().isInterop())
{
    if (uploadMode == UploadMode::DirectHost)
    {
        if (_shareable)
        {
            throw AlienException("Direct host geometry cannot be combined with external engine interop.");
        }
        _directHostMemory = true;
    }
#if defined(__APPLE__)
    else if (uploadMode == UploadMode::Automatic && !_shareable
        && VulkanContext::get().getProperties().deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
    {
        VkPhysicalDeviceMemoryProperties properties;
        vkGetPhysicalDeviceMemoryProperties(VulkanContext::get().getPhysicalDevice(), &properties);
        auto required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t index = 0; index < properties.memoryTypeCount; ++index)
        {
            if ((properties.memoryTypes[index].propertyFlags & required) == required)
            {
                _directHostMemory = true;
                break;
            }
        }
    }
#endif
}
