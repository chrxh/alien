#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>

#include <Engine/Interface/GeometryBuffers.h>

#include "VulkanContext.h"

class _VulkanGeometryBuffers;
using VulkanGeometryBuffers = std::shared_ptr<_VulkanGeometryBuffers>;

// Device-local geometry, populated through engine interop, unified host mapping, or a staging buffer.
class _VulkanGeometryBuffers : public _GeometryBuffers
{
public:
    enum class UploadMode
    {
        Automatic,
        Staged,
        DirectHost,
    };

    struct MemoryUsage
    {
        uint64_t geometryBytes = 0;
        uint64_t stagingBytes = 0;
        uint64_t importedBytes = 0;
    };

    static VulkanGeometryBuffers create(UploadMode uploadMode = UploadMode::Automatic);
    ~_VulkanGeometryBuffers() override;

    bool usesDirectHostMemory() const;
    MemoryUsage getMemoryUsage() const;

    // Borrows the current CPU upload until the next upload or reallocation; empty for external GPU-only geometry.
    std::span<std::byte const> getHostData(GeometryBufferType type) const;

    bool isMemoryShareable() const override;
    SharedGeometryMemory shareMemory(GeometryBufferType type) override;

    // Complete prior GPU reads before uploads or copyFrom overwrite mapped geometry.
    void upload(GeometryBufferType type, void const* data, uint64_t sizeInBytes) override;
    void download(GeometryBufferType type, void* data, uint64_t sizeInBytes) const override;

    void copyFrom(_GeometryBuffers const& source);

    // Makes host writes or staged copies visible to the geometry consumers.
    void prepareForRendering(VkCommandBuffer commandBuffer);

    VkBuffer getBuffer(GeometryBufferType type) const;

protected:
    void reallocate(GeometryBufferType type, uint64_t sizeInBytes) override;

private:
    explicit _VulkanGeometryBuffers(UploadMode uploadMode);
    void detachImportedStorage(GeometryBufferType type);

    bool _shareable = false;
    bool _directHostMemory = false;
    std::array<VulkanBuffer, GeometryBufferType_Count> _buffers;
    std::array<VulkanBuffer, GeometryBufferType_Count> _stagingBuffers;
    std::array<uint64_t, GeometryBufferType_Count> _pendingUploadSizes = {};
};
