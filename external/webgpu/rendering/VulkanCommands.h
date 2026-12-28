#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <volk.h>
#include <webgpu/webgpu_cpp.h>

#include "GlslToWgsl.h"

// Objects behind the Vulkan handles

struct VkBuffer_T
{
    // Buffer on the GPU with the current data. Buffers in host memory get it when it is needed.
    wgpu::Buffer const& getUploadedBuffer();

    wgpu::Buffer buffer;
    bool hostVisible = false;
    std::vector<uint8_t> hostData;
    std::vector<uint8_t> uploadedData;
};

struct VkImage_T
{
    wgpu::Texture texture;
};

struct VkImageView_T
{
    wgpu::TextureView view;
    wgpu::Texture texture;
};

struct VkSampler_T
{
    wgpu::Sampler sampler;
};

struct VkShaderModule_T
{
    WgslProgram program;
    WgslComputeProgram computeProgram;
    wgpu::ShaderModule module;
};

struct VkDescriptorSetLayout_T
{
    wgpu::BindGroupLayout layout;
};

struct VkPipelineLayout_T
{
    wgpu::PipelineLayout layout;
};

struct VkPipeline_T
{
    wgpu::RenderPipeline pipeline;
    std::shared_ptr<wgpu::ComputePipeline> computePipeline;  // Is empty until the compilation is completed
    wgpu::Future compilation;
    WgslComputeProgram computeProgram;
};

struct VkDescriptorSet_T
{
    // Texture of the user interface
    wgpu::BindGroup bindGroup;

    // Resources of the compute shaders by their binding
    struct Resource
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkImageView imageView = VK_NULL_HANDLE;
    };
    std::map<uint32_t, Resource> resources;
};

// Uniforms of the draw calls of a command buffer. Other command buffers may be submitted while it is recorded.
class UniformMemory
{
public:
    std::pair<wgpu::Buffer, uint32_t> add(std::vector<uint8_t> const& data);

    // Writes to a buffer take effect in the order of the submissions, so the chunks can be reused after the submission following the upload
    void upload();

private:
    struct Chunk
    {
        wgpu::Buffer buffer;
        std::vector<uint8_t> data;
    };
    std::vector<Chunk> _chunks;
    inline static std::vector<Chunk> _unusedChunks;
};

struct VkCommandBuffer_T
{
    VkCommandBuffer_T();

    void beginRendering(wgpu::RenderPassDescriptor const& descriptor);
    void endRendering();
    void draw(uint32_t numVertices, bool indexed);

    // Submits the commands of the simulation engine and the ones recorded here
    void submit();

    // Waits for the copies into buffers in host memory
    void finishReadbacks();

    // Everything the next draw call uses besides the buffers
    struct ShaderBinding
    {
        VkShaderModule module = VK_NULL_HANDLE;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::vector<uint8_t> uniformData;
        std::vector<VkImageView> textures;
    };

    struct Readback
    {
        wgpu::Buffer source;
        VkBuffer target = VK_NULL_HANDLE;
        uint32_t rowSize = 0;
        uint32_t rowPitch = 0;
        uint32_t numRows = 1;
    };
    Readback& addReadback(VkBuffer target, uint32_t rowSize, uint32_t rowPitch, uint32_t numRows);

    wgpu::CommandEncoder encoder;
    wgpu::RenderPassEncoder renderPass;
    VkExtent2D renderExtent = {};
    VkViewport viewport = {};
    ShaderBinding shader;
    UniformMemory uniforms;
    VkBuffer vertexBuffer = VK_NULL_HANDLE;
    VkBuffer indexBuffer = VK_NULL_HANDLE;
    VkPipeline computePipeline = VK_NULL_HANDLE;
    VkDescriptorSet computeDescriptorSet = VK_NULL_HANDLE;
    std::vector<Readback> readbacks;
};

namespace webgpu
{
    wgpu::TextureFormat toTextureFormat(VkFormat format);

    wgpu::ShaderModule createShaderModule(std::string const& code);

    // Fills the target of the render pass with a texture
    void drawTexture(wgpu::RenderPassEncoder const& renderPass, wgpu::TextureFormat targetFormat, wgpu::TextureView const& texture, bool flipped);
}
