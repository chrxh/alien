#pragma once

// Interface of the Vulkan backend of ImGui, implemented with WebGPU in ImGuiRenderer.cpp

#include <volk.h>
#include <imgui.h>

bool ImGui_ImplVulkan_Init(VkFormat colorFormat);
void ImGui_ImplVulkan_Shutdown();
void ImGui_ImplVulkan_NewFrame();

// Has to be called within a render pass and at most once per submitted command buffer
void ImGui_ImplVulkan_RenderDrawData(ImDrawData* drawData, VkCommandBuffer commandBuffer);

VkDescriptorSet ImGui_ImplVulkan_AddTexture(VkSampler sampler, VkImageView imageView, VkImageLayout imageLayout);
void ImGui_ImplVulkan_RemoveTexture(VkDescriptorSet descriptorSet);
