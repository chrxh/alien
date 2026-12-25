#include <algorithm>
#include <array>
#include <cstring>

#include "RayTracingResources.h"
#include "VulkanContext.h"

namespace
{
    VkAccelerationStructureGeometryKHR createAabbGeometry(VkDeviceAddress address)
    {
        return VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
            .geometry =
                {.aabbs =
                     {
                         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                         .data = {.deviceAddress = address},
                         .stride = sizeof(VkAabbPositionsKHR),
                     }},
            // The search for the nearest cells requires that every primitive is found exactly once
            .flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
        };
    }

    // The order determines the geometry index in the shaders
    std::vector<VkAccelerationStructureGeometryKHR>
    createBottomLevelGeometries(VulkanBuffer const& sphereAabbs, VulkanBuffer const& capsuleAabbs, VulkanBuffer const& triangleAabbs)
    {
        auto& context = VulkanContext::get();
        return {
            createAabbGeometry(context.getDeviceAddress(sphereAabbs)),
            createAabbGeometry(context.getDeviceAddress(capsuleAabbs)),
            createAabbGeometry(context.getDeviceAddress(triangleAabbs)),
        };
    }

    VkAccelerationStructureGeometryKHR createInstanceGeometry(VkDeviceAddress address)
    {
        return VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry =
                {.instances =
                     {
                         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                         .arrayOfPointers = VK_FALSE,
                         .data = {.deviceAddress = address},
                     }},
        };
    }

    // The objects change every frame and are rebuilt from scratch, a fast build pays off more than fast tracing
    VkAccelerationStructureBuildGeometryInfoKHR createBuildInfo(
        VkAccelerationStructureTypeKHR type,
        std::vector<VkAccelerationStructureGeometryKHR> const& geometries)
    {
        return VkAccelerationStructureBuildGeometryInfoKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = type,
            .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = static_cast<uint32_t>(geometries.size()),
            .pGeometries = geometries.data(),
        };
    }

    VkAccelerationStructureKHR createAccelerationStructure(VkAccelerationStructureTypeKHR type, VulkanBuffer const& buffer)
    {
        VkAccelerationStructureCreateInfoKHR createInfo{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = buffer.buffer,
            .size = buffer.size,
            .type = type,
        };
        VkAccelerationStructureKHR result;
        checkVkResult(vkCreateAccelerationStructureKHR(VulkanContext::get().getDevice(), &createInfo, nullptr, &result), "vkCreateAccelerationStructureKHR");
        return result;
    }

    VkDeviceAddress getAlignedScratchAddress(VulkanBuffer const& scratchBuffer)
    {
        auto& context = VulkanContext::get();
        auto alignment = context.getAccelerationStructureScratchAlignment();
        return (context.getDeviceAddress(scratchBuffer) + alignment - 1) / alignment * alignment;
    }
}

void _RayTracingResources::createAccelerationStructures(SceneResources& resources)
{
    auto& context = VulkanContext::get();
    auto device = context.getDevice();
    auto bottomLevelGeometries = createBottomLevelGeometries(resources.sphereAabbs, resources.capsuleAabbs, resources.triangleAabbs);
    auto bottomLevelBuildInfo = createBuildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bottomLevelGeometries);
    std::array maxPrimitiveCounts{
        static_cast<uint32_t>(resources.objectCapacity), static_cast<uint32_t>(resources.capsuleCapacity), static_cast<uint32_t>(resources.triangleCapacity)};
    VkAccelerationStructureBuildSizesInfoKHR bottomLevelSizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(
        device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bottomLevelBuildInfo, maxPrimitiveCounts.data(), &bottomLevelSizes);
    resources.bottomLevelBuffer = context.createBuffer(
        bottomLevelSizes.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VulkanMemory::DeviceLocal);
    resources.bottomLevel = createAccelerationStructure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, resources.bottomLevelBuffer);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = resources.bottomLevel,
    };
    VkAccelerationStructureInstanceKHR instance{
        .transform = {.matrix = {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f}}},
        .instanceCustomIndex = 0,
        .mask = 0xff,
        .instanceShaderBindingTableRecordOffset = 0,
        .flags = 0,
        .accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(device, &addressInfo),
    };
    resources.instanceBuffer = context.createBuffer(
        sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VulkanMemory::HostVisible);
    std::memcpy(resources.instanceBuffer.mapped, &instance, sizeof(instance));

    std::vector<VkAccelerationStructureGeometryKHR> topLevelGeometries{createInstanceGeometry(context.getDeviceAddress(resources.instanceBuffer))};
    auto topLevelBuildInfo = createBuildInfo(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, topLevelGeometries);
    uint32_t numInstances = 1;
    VkAccelerationStructureBuildSizesInfoKHR topLevelSizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &topLevelBuildInfo, &numInstances, &topLevelSizes);
    resources.topLevelBuffer = context.createBuffer(
        topLevelSizes.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VulkanMemory::DeviceLocal);
    resources.topLevel = createAccelerationStructure(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, resources.topLevelBuffer);

    // Both builds use the same scratch memory one after the other
    resources.scratchBuffer = context.createBuffer(
        std::max(bottomLevelSizes.buildScratchSize, topLevelSizes.buildScratchSize) + context.getAccelerationStructureScratchAlignment(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VulkanMemory::DeviceLocal);
}

void _RayTracingResources::destroyAccelerationStructure(VkAccelerationStructureKHR accelerationStructure)
{
    vkDestroyAccelerationStructureKHR(VulkanContext::get().getDevice(), accelerationStructure, nullptr);
}

void _RayTracingResources::buildScene(VkCommandBuffer commandBuffer, NumRenderObjects const& numObjects)
{
    VulkanBarriers()
        .add(_scene.sphereAabbs, BufferUsage::BuildInput)
        .add(_scene.capsuleAabbs, BufferUsage::BuildInput)
        .add(_scene.triangleAabbs, BufferUsage::BuildInput)
        .add(_scene.bottomLevelBuffer, BufferUsage::BuildOutput)
        .add(_scene.scratchBuffer, BufferUsage::BuildOutput)
        .record(commandBuffer);
    auto bottomLevelGeometries = createBottomLevelGeometries(_scene.sphereAabbs, _scene.capsuleAabbs, _scene.triangleAabbs);
    auto bottomLevelBuildInfo = createBuildInfo(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, bottomLevelGeometries);
    bottomLevelBuildInfo.dstAccelerationStructure = _scene.bottomLevel;
    bottomLevelBuildInfo.scratchData.deviceAddress = getAlignedScratchAddress(_scene.scratchBuffer);
    std::array bottomLevelRanges{
        VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = static_cast<uint32_t>(numObjects.objects)},
        VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = static_cast<uint32_t>(numObjects.lineIndices / 2)},
        VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = static_cast<uint32_t>(numObjects.triangleIndices / 3)},
    };
    auto bottomLevelRangesPointer = bottomLevelRanges.data();
    vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &bottomLevelBuildInfo, &bottomLevelRangesPointer);

    VulkanBarriers()
        .add(_scene.bottomLevelBuffer, BufferUsage::BuildInput)
        .add(_scene.topLevelBuffer, BufferUsage::BuildOutput)
        .add(_scene.scratchBuffer, BufferUsage::BuildOutput)
        .record(commandBuffer);
    std::vector<VkAccelerationStructureGeometryKHR> topLevelGeometries{createInstanceGeometry(VulkanContext::get().getDeviceAddress(_scene.instanceBuffer))};
    auto topLevelBuildInfo = createBuildInfo(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, topLevelGeometries);
    topLevelBuildInfo.dstAccelerationStructure = _scene.topLevel;
    topLevelBuildInfo.scratchData.deviceAddress = getAlignedScratchAddress(_scene.scratchBuffer);
    VkAccelerationStructureBuildRangeInfoKHR topLevelRange{.primitiveCount = 1};
    auto topLevelRangePointer = &topLevelRange;
    vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &topLevelBuildInfo, &topLevelRangePointer);
}
