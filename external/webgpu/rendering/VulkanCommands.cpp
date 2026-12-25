#include "VulkanCommands.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <ranges>
#include <stdexcept>

#include <Rendering/Impl/VulkanContext.h>

#include "../WebGpuContext.h"

namespace
{
    auto constexpr UniformAlignment = 256u;
    auto constexpr UniformChunkSize = 64u * 1024;
    auto constexpr RowPitchAlignment = 256u;

    auto constexpr TextureShader = R"(
override flipped: bool = false;
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;
struct Varyings {
    @builtin(position) position: vec4f,
    @location(0) texCoord: vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> Varyings {
    let position = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(position * 2.0 - 1.0, 0.0, 1.0), vec2f(position.x, select(1.0 - position.y, position.y, flipped)));
}
@fragment fn fragmentMain(varyings: Varyings) -> @location(0) vec4f {
    return textureSampleLevel(source, linearSampler, varyings.texCoord, 0.0);
}
)";

    uint32_t alignUp(uint32_t value, uint32_t alignment)
    {
        return (value + alignment - 1) / alignment * alignment;
    }

    // Uniforms of the draw calls that have not been submitted yet. Writes to a buffer take effect in the order of the submissions, so the
    // buffers can be reused right after each of them.
    class UniformMemory
    {
    public:
        static UniformMemory& get()
        {
            static UniformMemory instance;
            return instance;
        }

        std::pair<wgpu::Buffer, uint32_t> add(std::vector<uint8_t> const& data)
        {
            auto size = alignUp(static_cast<uint32_t>(data.size()), UniformAlignment);
            if (_currentChunk < _chunks.size() && _chunks.at(_currentChunk).data.size() + size > UniformChunkSize) {
                ++_currentChunk;
            }
            if (_currentChunk == _chunks.size()) {
                wgpu::BufferDescriptor descriptor;
                descriptor.size = UniformChunkSize;
                descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
                _chunks.emplace_back(Chunk{.buffer = WebGpuContext::get().getDevice().CreateBuffer(&descriptor)});
            }
            auto& chunk = _chunks.at(_currentChunk);
            auto offset = static_cast<uint32_t>(chunk.data.size());
            chunk.data.resize(offset + size);
            std::memcpy(chunk.data.data() + offset, data.data(), data.size());
            return {chunk.buffer, offset};
        }

        void upload()
        {
            for (auto& chunk : _chunks) {
                if (!chunk.data.empty()) {
                    WebGpuContext::get().getQueue().WriteBuffer(chunk.buffer, 0, chunk.data.data(), chunk.data.size());
                    chunk.data.clear();
                }
            }
            _currentChunk = 0;
        }

    private:
        struct Chunk
        {
            wgpu::Buffer buffer;
            std::vector<uint8_t> data;
        };
        std::vector<Chunk> _chunks;
        size_t _currentChunk = 0;
    };
}

/************************************************************************/
/* Objects                                                              */
/************************************************************************/
wgpu::Buffer const& VkBuffer_T::getUploadedBuffer()
{
    if (hostVisible) {
        if (!buffer) {
            wgpu::BufferDescriptor descriptor;
            descriptor.size = hostData.size();
            descriptor.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            buffer = WebGpuContext::get().getDevice().CreateBuffer(&descriptor);
        }
        if (uploadedData != hostData) {
            WebGpuContext::get().getQueue().WriteBuffer(buffer, 0, hostData.data(), hostData.size());
            uploadedData = hostData;
        }
    }
    return buffer;
}

VkCommandBuffer_T::VkCommandBuffer_T()
    : encoder(WebGpuContext::get().getDevice().CreateCommandEncoder())
{}

void VkCommandBuffer_T::beginRendering(wgpu::RenderPassDescriptor const& descriptor)
{
    renderPass = encoder.BeginRenderPass(&descriptor);
}

void VkCommandBuffer_T::endRendering()
{
    renderPass.End();
    renderPass = nullptr;
}

void VkCommandBuffer_T::draw(uint32_t numVertices, bool indexed)
{
    auto const& device = WebGpuContext::get().getDevice();
    auto const& program = shader.module->program;

    WgslProgram::Header header{.viewportSize = {viewport.width, viewport.height}, .indexed = indexed ? 1u : 0u, .padding = 0};
    std::memcpy(shader.uniformData.data(), &header, sizeof(header));
    auto [uniformBuffer, uniformOffset] = UniformMemory::get().add(shader.uniformData);

    std::vector<wgpu::BindGroupEntry> entries(WgslProgram::FirstTextureBinding + shader.textures.size());
    for (auto const& [index, entry] : std::views::zip(std::views::iota(0u), entries)) {
        entry.binding = index;
    }
    entries.at(WgslProgram::UniformBinding).buffer = uniformBuffer;
    entries.at(WgslProgram::UniformBinding).offset = uniformOffset;
    entries.at(WgslProgram::UniformBinding).size = program.uniformBlockSize;
    entries.at(WgslProgram::VertexBinding).buffer = vertexBuffer->getUploadedBuffer();
    entries.at(WgslProgram::IndexBinding).buffer = (indexed ? indexBuffer : vertexBuffer)->getUploadedBuffer();
    entries.at(WgslProgram::SamplerBinding).sampler = VulkanContext::get().getLinearClampSampler()->sampler;
    for (auto const& [index, texture] : std::views::zip(std::views::iota(WgslProgram::FirstTextureBinding), shader.textures)) {
        entries.at(index).textureView = texture->view;
    }
    wgpu::BindGroupDescriptor bindGroupDescriptor;
    bindGroupDescriptor.layout = shader.layout->layout;
    bindGroupDescriptor.entryCount = entries.size();
    bindGroupDescriptor.entries = entries.data();
    auto bindGroup = device.CreateBindGroup(&bindGroupDescriptor);

    renderPass.SetPipeline(shader.pipeline->pipeline);
    renderPass.SetBindGroup(0, bindGroup);
    renderPass.Draw(numVertices / program.numInputVertices * program.numOutputVertices);
}

void VkCommandBuffer_T::submit()
{
    webgpu::flush();
    UniformMemory::get().upload();
    auto commands = encoder.Finish();
    encoder = nullptr;
    WebGpuContext::get().getQueue().Submit(1, &commands);
}

void VkCommandBuffer_T::finishReadbacks()
{
    for (auto const& readback : readbacks) {
        auto size = static_cast<size_t>(readback.rowPitch) * readback.numRows;
        auto successful = false;
        WebGpuContext::get().wait(readback.source.MapAsync(
            wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::WaitAnyOnly, [&successful](wgpu::MapAsyncStatus status, wgpu::StringView) {
                successful = status == wgpu::MapAsyncStatus::Success;
            }));
        if (!successful) {
            throw std::runtime_error("The rendered data could not be read back from the GPU.");
        }
        auto source = static_cast<uint8_t const*>(readback.source.GetConstMappedRange(0, size));
        for (auto row : std::views::iota(0u, readback.numRows)) {
            std::memcpy(
                readback.target->hostData.data() + static_cast<size_t>(row) * readback.rowSize,
                source + static_cast<size_t>(row) * readback.rowPitch,
                readback.rowSize);
        }
        readback.source.Destroy();
    }
    readbacks.clear();
}

auto VkCommandBuffer_T::addReadback(VkBuffer target, uint32_t rowSize, uint32_t rowPitch, uint32_t numRows) -> Readback&
{
    wgpu::BufferDescriptor descriptor;
    descriptor.size = static_cast<uint64_t>(rowPitch) * numRows;
    descriptor.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    auto source = WebGpuContext::get().getDevice().CreateBuffer(&descriptor);
    return readbacks.emplace_back(Readback{.source = source, .target = target, .rowSize = rowSize, .rowPitch = rowPitch, .numRows = numRows});
}

/************************************************************************/
/* Helpers                                                              */
/************************************************************************/
wgpu::TextureFormat webgpu::toTextureFormat(VkFormat format)
{
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
        return wgpu::TextureFormat::RGBA8Unorm;
    case VK_FORMAT_B8G8R8A8_UNORM:
        return wgpu::TextureFormat::BGRA8Unorm;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return wgpu::TextureFormat::RGBA16Float;
    case VK_FORMAT_D32_SFLOAT:
        return wgpu::TextureFormat::Depth32Float;
    default:
        throw std::runtime_error("Unsupported image format.");
    }
}

wgpu::ShaderModule webgpu::createShaderModule(std::string const& code)
{
    wgpu::ShaderSourceWGSL source;
    source.code = wgpu::StringView(code.data(), code.size());
    wgpu::ShaderModuleDescriptor descriptor;
    descriptor.nextInChain = &source;
    return WebGpuContext::get().getDevice().CreateShaderModule(&descriptor);
}

void webgpu::drawTexture(wgpu::RenderPassEncoder const& renderPass, wgpu::TextureFormat targetFormat, wgpu::TextureView const& texture, bool flipped)
{
    static std::map<std::pair<wgpu::TextureFormat, bool>, wgpu::RenderPipeline> pipelines;

    auto const& device = WebGpuContext::get().getDevice();
    auto& pipeline = pipelines[{targetFormat, flipped}];
    if (!pipeline) {
        auto module = createShaderModule(TextureShader);
        wgpu::ConstantEntry constant;
        constant.key = "flipped";
        constant.value = flipped ? 1.0 : 0.0;
        wgpu::ColorTargetState target;
        target.format = targetFormat;
        wgpu::FragmentState fragment;
        fragment.module = module;
        fragment.targetCount = 1;
        fragment.targets = &target;
        wgpu::RenderPipelineDescriptor descriptor;
        descriptor.vertex.module = module;
        descriptor.vertex.constantCount = 1;
        descriptor.vertex.constants = &constant;
        descriptor.fragment = &fragment;
        pipeline = device.CreateRenderPipeline(&descriptor);
    }

    std::array<wgpu::BindGroupEntry, 2> entries;
    entries.at(0).binding = 0;
    entries.at(0).textureView = texture;
    entries.at(1).binding = 1;
    entries.at(1).sampler = VulkanContext::get().getLinearClampSampler()->sampler;
    wgpu::BindGroupDescriptor bindGroupDescriptor;
    bindGroupDescriptor.layout = pipeline.GetBindGroupLayout(0);
    bindGroupDescriptor.entryCount = entries.size();
    bindGroupDescriptor.entries = entries.data();

    renderPass.SetPipeline(pipeline);
    renderPass.SetBindGroup(0, device.CreateBindGroup(&bindGroupDescriptor));
    renderPass.Draw(3);
}

/************************************************************************/
/* Vulkan functions                                                     */
/************************************************************************/
VkResult vkCreateSampler(VkDevice, VkSamplerCreateInfo const* info, void const*, VkSampler* sampler)
{
    auto toFilterMode = [](VkFilter filter) { return filter == VK_FILTER_LINEAR ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest; };
    wgpu::SamplerDescriptor descriptor;
    descriptor.magFilter = toFilterMode(info->magFilter);
    descriptor.minFilter = toFilterMode(info->minFilter);
    descriptor.mipmapFilter = info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
    descriptor.lodMaxClamp = info->maxLod;
    *sampler = new VkSampler_T{WebGpuContext::get().getDevice().CreateSampler(&descriptor)};
    return VK_SUCCESS;
}

void vkDestroySampler(VkDevice, VkSampler sampler, void const*)
{
    delete sampler;
}

void vkCmdBeginRendering(VkCommandBuffer commandBuffer, VkRenderingInfo const* info)
{
    auto toLoadOp = [](VkAttachmentLoadOp loadOp) { return loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load; };

    auto const& color = *info->pColorAttachments;
    auto const& clearColor = color.clearValue.color.float32;
    wgpu::RenderPassColorAttachment colorAttachment;
    colorAttachment.view = color.imageView->view;
    colorAttachment.loadOp = toLoadOp(color.loadOp);
    colorAttachment.storeOp = wgpu::StoreOp::Store;
    colorAttachment.clearValue = {clearColor[0], clearColor[1], clearColor[2], clearColor[3]};

    wgpu::RenderPassDescriptor descriptor;
    descriptor.colorAttachmentCount = 1;
    descriptor.colorAttachments = &colorAttachment;

    wgpu::RenderPassDepthStencilAttachment depthAttachment;
    if (info->pDepthAttachment != nullptr) {
        auto const& depth = *info->pDepthAttachment;
        depthAttachment.view = depth.imageView->view;
        depthAttachment.depthLoadOp = toLoadOp(depth.loadOp);
        depthAttachment.depthStoreOp = wgpu::StoreOp::Store;
        depthAttachment.depthClearValue = depth.clearValue.depthStencil.depth;
        descriptor.depthStencilAttachment = &depthAttachment;
    }
    commandBuffer->renderExtent = info->renderArea.extent;
    commandBuffer->beginRendering(descriptor);
}

void vkCmdEndRendering(VkCommandBuffer commandBuffer)
{
    commandBuffer->endRendering();
}

void vkCmdSetViewport(VkCommandBuffer commandBuffer, uint32_t, uint32_t, VkViewport const* viewports)
{
    auto const& viewport = *viewports;
    commandBuffer->viewport = viewport;
    commandBuffer->renderPass.SetViewport(viewport.x, viewport.y, viewport.width, viewport.height, viewport.minDepth, viewport.maxDepth);
}

void vkCmdSetScissor(VkCommandBuffer commandBuffer, uint32_t, uint32_t, VkRect2D const* scissors)
{
    // WebGPU requires that the rectangle lies within the target
    auto const& [offset, extent] = *scissors;
    auto const& [width, height] = commandBuffer->renderExtent;
    auto x = std::min(static_cast<uint32_t>(std::max(offset.x, 0)), width);
    auto y = std::min(static_cast<uint32_t>(std::max(offset.y, 0)), height);
    commandBuffer->renderPass.SetScissorRect(x, y, std::min(extent.width, width - x), std::min(extent.height, height - y));
}

void vkCmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t, uint32_t, VkBuffer const* buffers, VkDeviceSize const*)
{
    commandBuffer->vertexBuffer = *buffers;
}

void vkCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize, VkIndexType)
{
    commandBuffer->indexBuffer = buffer;
}

void vkCmdDraw(VkCommandBuffer commandBuffer, uint32_t numVertices, uint32_t, uint32_t, uint32_t)
{
    commandBuffer->draw(numVertices, false);
}

void vkCmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t numIndices, uint32_t, uint32_t, int32_t, uint32_t)
{
    commandBuffer->draw(numIndices, true);
}

void vkCmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer source, VkBuffer target, uint32_t, VkBufferCopy const* regions)
{
    auto size = alignUp(static_cast<uint32_t>(regions->size), 4);
    if (source->hostVisible) {
        WebGpuContext::get().getQueue().WriteBuffer(target->buffer, 0, source->hostData.data(), size);
    } else {
        auto const& readback = commandBuffer->addReadback(target, static_cast<uint32_t>(regions->size), size, 1);
        commandBuffer->encoder.CopyBufferToBuffer(source->buffer, 0, readback.source, 0, size);
    }
}

void vkCmdCopyBufferToImage(VkCommandBuffer, VkBuffer source, VkImage target, VkImageLayout, uint32_t, VkBufferImageCopy const* regions)
{
    auto const& extent = regions->imageExtent;
    wgpu::TexelCopyTextureInfo targetInfo;
    targetInfo.texture = target->texture;
    wgpu::TexelCopyBufferLayout layout;
    layout.bytesPerRow = extent.width * 4;
    layout.rowsPerImage = extent.height;
    wgpu::Extent3D size{extent.width, extent.height, 1};
    WebGpuContext::get().getQueue().WriteTexture(&targetInfo, source->hostData.data(), static_cast<size_t>(extent.width) * extent.height * 4, &layout, &size);
}

void vkCmdCopyImageToBuffer(VkCommandBuffer commandBuffer, VkImage source, VkImageLayout, VkBuffer target, uint32_t, VkBufferImageCopy const* regions)
{
    auto const& extent = regions->imageExtent;
    auto rowSize = extent.width * 4;
    auto rowPitch = alignUp(rowSize, RowPitchAlignment);
    auto const& readback = commandBuffer->addReadback(target, rowSize, rowPitch, extent.height);

    wgpu::TexelCopyTextureInfo sourceInfo;
    sourceInfo.texture = source->texture;
    wgpu::TexelCopyBufferInfo targetInfo;
    targetInfo.buffer = readback.source;
    targetInfo.layout.bytesPerRow = rowPitch;
    targetInfo.layout.rowsPerImage = extent.height;
    wgpu::Extent3D size{extent.width, extent.height, 1};
    commandBuffer->encoder.CopyTextureToBuffer(&sourceInfo, &targetInfo, &size);
}

void vkCmdBlitImage(VkCommandBuffer commandBuffer, VkImage source, VkImageLayout, VkImage target, VkImageLayout, uint32_t, VkImageBlit const* regions, VkFilter)
{
    auto createView = [](VkImage image, uint32_t level) {
        wgpu::TextureViewDescriptor descriptor;
        descriptor.baseMipLevel = level;
        descriptor.mipLevelCount = 1;
        return image->texture.CreateView(&descriptor);
    };
    wgpu::RenderPassColorAttachment colorAttachment;
    colorAttachment.view = createView(target, regions->dstSubresource.mipLevel);
    colorAttachment.loadOp = wgpu::LoadOp::Clear;
    colorAttachment.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor descriptor;
    descriptor.colorAttachmentCount = 1;
    descriptor.colorAttachments = &colorAttachment;

    commandBuffer->beginRendering(descriptor);
    webgpu::drawTexture(commandBuffer->renderPass, target->texture.GetFormat(), createView(source, regions->srcSubresource.mipLevel), false);
    commandBuffer->endRendering();
}
