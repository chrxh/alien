#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <cstdio>

#include <Base/AlienExceptions.h>

#include <Rendering/Impl/VulkanContext.h>

#include "VulkanCommands.h"
#include "../WebGpuContext.h"

/************************************************************************/
/* Vulkan functions for compute shaders                                 */
/************************************************************************/
VkResult vkCreateDescriptorSetLayout(VkDevice, VkDescriptorSetLayoutCreateInfo const*, void const*, VkDescriptorSetLayout* descriptorSetLayout)
{
    *descriptorSetLayout = new VkDescriptorSetLayout_T();
    return VK_SUCCESS;
}

void vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout descriptorSetLayout, void const*)
{
    delete descriptorSetLayout;
}

VkResult vkCreatePipelineLayout(VkDevice, VkPipelineLayoutCreateInfo const*, void const*, VkPipelineLayout* pipelineLayout)
{
    *pipelineLayout = new VkPipelineLayout_T();
    return VK_SUCCESS;
}

void vkDestroyPipelineLayout(VkDevice, VkPipelineLayout pipelineLayout, void const*)
{
    delete pipelineLayout;
}

void vkUpdateDescriptorSets(VkDevice, uint32_t numWrites, VkWriteDescriptorSet const* writes, uint32_t, void const*)
{
    for (auto write = writes; write != writes + numWrites; ++write) {
        auto& resource = write->dstSet->resources[write->dstBinding];
        if (write->pBufferInfo != nullptr) {
            resource.buffer = write->pBufferInfo->buffer;
        } else {
            resource.imageView = write->pImageInfo->imageView;
        }
    }
}

VkResult vkCreateShaderModule(VkDevice, VkShaderModuleCreateInfo const* info, void const*, VkShaderModule* shaderModule)
{
    auto program = translateGlslToWgsl(std::string_view(reinterpret_cast<char const*>(info->pCode), info->codeSize));
    auto module = webgpu::createShaderModule(program.code);
    *shaderModule = new VkShaderModule_T{.computeProgram = std::move(program), .module = module};
    return VK_SUCCESS;
}

void vkDestroyShaderModule(VkDevice, VkShaderModule shaderModule, void const*)
{
    delete shaderModule;
}

VkResult vkCreateComputePipelines(VkDevice, void const*, uint32_t, VkComputePipelineCreateInfo const* infos, void const*, VkPipeline* pipelines)
{
    auto const& shaderModule = *infos->stage.module;
    wgpu::ComputePipelineDescriptor descriptor;
    descriptor.compute.module = shaderModule.module;
    auto computePipeline = std::make_shared<wgpu::ComputePipeline>();
    auto callback = [computePipeline](wgpu::CreatePipelineAsyncStatus status, wgpu::ComputePipeline pipeline, wgpu::StringView message) {
        if (status == wgpu::CreatePipelineAsyncStatus::Success) {
            *computePipeline = std::move(pipeline);
        } else {
            std::fprintf(stderr, "Compute shader: %.*s\n", static_cast<int>(message.length), message.data);
        }
    };
    *pipelines = new VkPipeline_T{
        .computePipeline = computePipeline,
        .compilation = WebGpuContext::get().getDevice().CreateComputePipelineAsync(&descriptor, wgpu::CallbackMode::AllowSpontaneous, callback),
        .computeProgram = shaderModule.computeProgram,
    };
    return VK_SUCCESS;
}

void vkDestroyPipeline(VkDevice, VkPipeline pipeline, void const*)
{
    delete pipeline;
}

void vkCmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, uint32_t)
{
    commandBuffer->encoder.ClearBuffer(buffer->buffer, offset, size);
}

void vkCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint, VkPipeline pipeline)
{
    commandBuffer->computePipeline = pipeline;
}

void vkCmdBindDescriptorSets(
    VkCommandBuffer commandBuffer,
    VkPipelineBindPoint,
    VkPipelineLayout,
    uint32_t,
    uint32_t,
    VkDescriptorSet const* descriptorSets,
    uint32_t,
    uint32_t const*)
{
    commandBuffer->computeDescriptorSet = *descriptorSets;
}

namespace
{
    wgpu::ComputePipeline const& getComputePipeline(VkPipeline_T const& pipeline)
    {
        if (!*pipeline.computePipeline) {
            WebGpuContext::get().wait(pipeline.compilation);
        }
        if (!*pipeline.computePipeline) {
            throw std::runtime_error("A compute shader could not be compiled.");
        }
        return *pipeline.computePipeline;
    }

    wgpu::TextureView copyImage(wgpu::CommandEncoder const& encoder, wgpu::Texture const& source)
    {
        wgpu::TextureDescriptor descriptor;
        descriptor.size = {source.GetWidth(), source.GetHeight(), 1};
        descriptor.format = source.GetFormat();
        descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
        static wgpu::Texture copy;
        if (!copy || copy.GetWidth() != source.GetWidth() || copy.GetHeight() != source.GetHeight() || copy.GetFormat() != source.GetFormat()) {
            copy = WebGpuContext::get().tryToCreateTexture(descriptor);
            if (!copy) {
                throw MemoryAllocationException();
            }
        }
        wgpu::TexelCopyTextureInfo sourceInfo;
        sourceInfo.texture = source;
        wgpu::TexelCopyTextureInfo targetInfo;
        targetInfo.texture = copy;
        encoder.CopyTextureToTexture(&sourceInfo, &targetInfo, &descriptor.size);
        return copy.CreateView();
    }
}

void vkCmdDispatch(VkCommandBuffer commandBuffer, uint32_t numGroupsX, uint32_t numGroupsY, uint32_t numGroupsZ)
{
    auto const& computePipeline = getComputePipeline(*commandBuffer->computePipeline);
    auto const& program = commandBuffer->computePipeline->computeProgram;
    auto const& resources = commandBuffer->computeDescriptorSet->resources;
    std::vector<wgpu::BindGroupEntry> entries;
    for (auto const& binding : program.bindings) {
        auto const& resource = resources.at(binding);
        auto& entry = entries.emplace_back();
        entry.binding = binding;
        if (resource.buffer != VK_NULL_HANDLE) {
            entry.buffer = resource.buffer->getUploadedBuffer();
        } else {
            entry.textureView = resource.imageView->view;
        }
    }
    for (auto const& binding : program.imageCopyBindings) {
        auto& entry = entries.emplace_back();
        entry.binding = binding;
        entry.textureView = copyImage(commandBuffer->encoder, resources.at(binding - WgslComputeProgram::ImageCopyBindingOffset).imageView->texture);
    }
    if (program.usesSampler) {
        auto& entry = entries.emplace_back();
        entry.binding = WgslComputeProgram::SamplerBinding;
        entry.sampler = VulkanContext::get().getLinearClampSampler()->sampler;
    }
    wgpu::BindGroupDescriptor descriptor;
    descriptor.layout = computePipeline.GetBindGroupLayout(0);
    descriptor.entryCount = entries.size();
    descriptor.entries = entries.data();
    auto bindGroup = WebGpuContext::get().getDevice().CreateBindGroup(&descriptor);

    auto computePass = commandBuffer->encoder.BeginComputePass();
    computePass.SetPipeline(computePipeline);
    computePass.SetBindGroup(0, bindGroup);
    computePass.DispatchWorkgroups(numGroupsX, numGroupsY, numGroupsZ);
    computePass.End();
}
