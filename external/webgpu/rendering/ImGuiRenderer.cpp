#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <Rendering/Impl/VulkanContext.h>

#include "VulkanCommands.h"
#include "../WebGpuContext.h"

namespace
{
    auto constexpr UserInterfaceShader = R"(
struct Uniforms {
    scale: vec2f,
    translation: vec2f,
}
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(1) @binding(0) var texture: texture_2d<f32>;
@group(1) @binding(1) var textureSampler: sampler;
struct Varyings {
    @builtin(position) position: vec4f,
    @location(0) texCoord: vec2f,
    @location(1) color: vec4f,
}
@vertex fn vertexMain(@location(0) position: vec2f, @location(1) texCoord: vec2f, @location(2) color: vec4f) -> Varyings {
    return Varyings(vec4f(position * uniforms.scale + uniforms.translation, 0.0, 1.0), texCoord, color);
}
@fragment fn fragmentMain(varyings: Varyings) -> @location(0) vec4f {
    return varyings.color * textureSample(texture, textureSampler, varyings.texCoord);
}
)";

    struct Uniforms
    {
        float scale[2];
        float translation[2];
    };

    // Buffer that grows with its data
    class DrawBuffer
    {
    public:
        explicit DrawBuffer(wgpu::BufferUsage usage)
            : _usage(usage)
        {}

        void write(void const* data, size_t size)
        {
            auto alignedSize = (size + 3) / 4 * 4;
            if (!_buffer || _buffer.GetSize() < alignedSize) {
                if (_buffer) {
                    _buffer.Destroy();
                }
                wgpu::BufferDescriptor descriptor;
                descriptor.size = alignedSize * 2;
                descriptor.usage = _usage | wgpu::BufferUsage::CopyDst;
                _buffer = WebGpuContext::get().getDevice().CreateBuffer(&descriptor);
            }
            WebGpuContext::get().getQueue().WriteBuffer(_buffer, 0, data, alignedSize);
        }

        wgpu::Buffer const& get() const { return _buffer; }

    private:
        wgpu::BufferUsage _usage;
        wgpu::Buffer _buffer;
    };

    struct Renderer
    {
        wgpu::RenderPipeline pipeline;
        DrawBuffer uniforms{wgpu::BufferUsage::Uniform};
        DrawBuffer vertices{wgpu::BufferUsage::Vertex};
        DrawBuffer indices{wgpu::BufferUsage::Index};
        std::vector<ImDrawVert> vertexData;
        std::vector<ImDrawIdx> indexData;

        VkSampler sampler = VK_NULL_HANDLE;
        VulkanImage fontImage;
        VkDescriptorSet fontTexture = VK_NULL_HANDLE;
    };
    Renderer* renderer = nullptr;

    void createFontTexture()
    {
        auto& fonts = *ImGui::GetIO().Fonts;
        unsigned char* pixels;
        int width, height;
        fonts.GetTexDataAsRGBA32(&pixels, &width, &height);
        renderer->fontImage = VulkanContext::get().createSampledImage(pixels, {width, height});
        renderer->fontTexture = ImGui_ImplVulkan_AddTexture(renderer->sampler, renderer->fontImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        fonts.SetTexID(reinterpret_cast<ImTextureID>(renderer->fontTexture));
    }
}

bool ImGui_ImplVulkan_Init(VkFormat colorFormat)
{
    auto& io = ImGui::GetIO();
    io.BackendRendererName = "WebGPU";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;

    renderer = new Renderer();
    VkSamplerCreateInfo samplerInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    checkVkResult(vkCreateSampler(VK_NULL_HANDLE, &samplerInfo, nullptr, &renderer->sampler), "vkCreateSampler");

    std::array<wgpu::VertexAttribute, 3> attributes;
    attributes.at(0).format = wgpu::VertexFormat::Float32x2;
    attributes.at(0).offset = offsetof(ImDrawVert, pos);
    attributes.at(0).shaderLocation = 0;
    attributes.at(1).format = wgpu::VertexFormat::Float32x2;
    attributes.at(1).offset = offsetof(ImDrawVert, uv);
    attributes.at(1).shaderLocation = 1;
    attributes.at(2).format = wgpu::VertexFormat::Unorm8x4;
    attributes.at(2).offset = offsetof(ImDrawVert, col);
    attributes.at(2).shaderLocation = 2;
    wgpu::VertexBufferLayout vertexLayout;
    vertexLayout.arrayStride = sizeof(ImDrawVert);
    vertexLayout.stepMode = wgpu::VertexStepMode::Vertex;
    vertexLayout.attributeCount = attributes.size();
    vertexLayout.attributes = attributes.data();

    wgpu::BlendState blend;
    blend.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha};
    blend.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha};
    wgpu::ColorTargetState target;
    target.format = webgpu::toTextureFormat(colorFormat);
    target.blend = &blend;
    auto module = webgpu::createShaderModule(UserInterfaceShader);
    wgpu::FragmentState fragment;
    fragment.module = module;
    fragment.targetCount = 1;
    fragment.targets = &target;
    wgpu::RenderPipelineDescriptor descriptor;
    descriptor.vertex.module = module;
    descriptor.vertex.bufferCount = 1;
    descriptor.vertex.buffers = &vertexLayout;
    descriptor.fragment = &fragment;
    renderer->pipeline = WebGpuContext::get().getDevice().CreateRenderPipeline(&descriptor);
    return true;
}

void ImGui_ImplVulkan_Shutdown()
{
    ImGui_ImplVulkan_RemoveTexture(renderer->fontTexture);
    VulkanContext::get().destroyImage(renderer->fontImage);
    vkDestroySampler(VK_NULL_HANDLE, renderer->sampler, nullptr);
    delete renderer;
    renderer = nullptr;
}

void ImGui_ImplVulkan_NewFrame()
{
    if (renderer->fontTexture == VK_NULL_HANDLE) {
        createFontTexture();
    }
}

void ImGui_ImplVulkan_RenderDrawData(ImDrawData* drawData, VkCommandBuffer commandBuffer)
{
    // The size of the canvas can differ from the display size, because the page may have been resized since the start of the frame
    auto framebufferWidth = static_cast<float>(commandBuffer->renderExtent.width);
    auto framebufferHeight = static_cast<float>(commandBuffer->renderExtent.height);
    if (framebufferWidth <= 0 || framebufferHeight <= 0 || drawData->TotalIdxCount == 0) {
        return;
    }

    renderer->vertexData.clear();
    renderer->indexData.clear();
    for (auto const& drawList : drawData->CmdLists) {
        renderer->vertexData.insert(renderer->vertexData.end(), drawList->VtxBuffer.begin(), drawList->VtxBuffer.end());
        renderer->indexData.insert(renderer->indexData.end(), drawList->IdxBuffer.begin(), drawList->IdxBuffer.end());
    }
    if (renderer->indexData.size() * sizeof(ImDrawIdx) % 4 != 0) {
        renderer->indexData.emplace_back(0);
    }
    renderer->vertices.write(renderer->vertexData.data(), renderer->vertexData.size() * sizeof(ImDrawVert));
    renderer->indices.write(renderer->indexData.data(), renderer->indexData.size() * sizeof(ImDrawIdx));

    Uniforms uniforms;
    uniforms.scale[0] = 2.0f * drawData->FramebufferScale.x / framebufferWidth;
    uniforms.scale[1] = -2.0f * drawData->FramebufferScale.y / framebufferHeight;
    uniforms.translation[0] = -1.0f - drawData->DisplayPos.x * uniforms.scale[0];
    uniforms.translation[1] = 1.0f - drawData->DisplayPos.y * uniforms.scale[1];
    renderer->uniforms.write(&uniforms, sizeof(uniforms));
    wgpu::BindGroupEntry entry;
    entry.binding = 0;
    entry.buffer = renderer->uniforms.get();
    entry.size = sizeof(uniforms);
    wgpu::BindGroupDescriptor bindGroupDescriptor;
    bindGroupDescriptor.layout = renderer->pipeline.GetBindGroupLayout(0);
    bindGroupDescriptor.entryCount = 1;
    bindGroupDescriptor.entries = &entry;

    auto const& renderPass = commandBuffer->renderPass;
    renderPass.SetPipeline(renderer->pipeline);
    renderPass.SetBindGroup(0, WebGpuContext::get().getDevice().CreateBindGroup(&bindGroupDescriptor));
    renderPass.SetVertexBuffer(0, renderer->vertices.get());
    renderPass.SetIndexBuffer(renderer->indices.get(), sizeof(ImDrawIdx) == 2 ? wgpu::IndexFormat::Uint16 : wgpu::IndexFormat::Uint32);
    renderPass.SetViewport(0, 0, framebufferWidth, framebufferHeight, 0, 1);

    auto vertexOffset = 0;
    auto indexOffset = 0u;
    for (auto const& drawList : drawData->CmdLists) {
        for (auto const& command : drawList->CmdBuffer) {
            if (command.UserCallback != nullptr) {
                if (command.UserCallback != ImDrawCallback_ResetRenderState) {
                    command.UserCallback(drawList, &command);
                }
                continue;
            }
            auto toFramebuffer = [&](float value, float origin, float scale, float limit) {
                return static_cast<uint32_t>(std::clamp((value - origin) * scale, 0.0f, limit));
            };
            auto left = toFramebuffer(command.ClipRect.x, drawData->DisplayPos.x, drawData->FramebufferScale.x, framebufferWidth);
            auto top = toFramebuffer(command.ClipRect.y, drawData->DisplayPos.y, drawData->FramebufferScale.y, framebufferHeight);
            auto right = toFramebuffer(command.ClipRect.z, drawData->DisplayPos.x, drawData->FramebufferScale.x, framebufferWidth);
            auto bottom = toFramebuffer(command.ClipRect.w, drawData->DisplayPos.y, drawData->FramebufferScale.y, framebufferHeight);
            if (right <= left || bottom <= top) {
                continue;
            }
            renderPass.SetScissorRect(left, top, right - left, bottom - top);
            renderPass.SetBindGroup(1, reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(command.GetTexID()))->bindGroup);
            renderPass.DrawIndexed(command.ElemCount, 1, indexOffset + command.IdxOffset, vertexOffset + static_cast<int>(command.VtxOffset));
        }
        vertexOffset += drawList->VtxBuffer.Size;
        indexOffset += static_cast<uint32_t>(drawList->IdxBuffer.Size);
    }
}

VkDescriptorSet ImGui_ImplVulkan_AddTexture(VkSampler sampler, VkImageView imageView, VkImageLayout)
{
    std::array<wgpu::BindGroupEntry, 2> entries;
    entries.at(0).binding = 0;
    entries.at(0).textureView = imageView->view;
    entries.at(1).binding = 1;
    entries.at(1).sampler = sampler->sampler;
    wgpu::BindGroupDescriptor descriptor;
    descriptor.layout = renderer->pipeline.GetBindGroupLayout(1);
    descriptor.entryCount = entries.size();
    descriptor.entries = entries.data();
    return new VkDescriptorSet_T{.bindGroup = WebGpuContext::get().getDevice().CreateBindGroup(&descriptor)};
}

void ImGui_ImplVulkan_RemoveTexture(VkDescriptorSet descriptorSet)
{
    delete descriptorSet;
}
