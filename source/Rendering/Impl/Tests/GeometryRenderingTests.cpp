#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#include <span>

#include <gtest/gtest.h>
#include <imgui.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <Base/ExitScopeGuard.h>
#include <Base/GlobalSettings.h>
#include <Engine/Impl/SimulationFacadeImpl.h>
#include <Engine/Interface/GeometryStorage.h>
#include <GLFW/glfw3.h>

#include <Rendering/Impl/Shaders/ShaderSources.h>
#include <Rendering/Impl/GeometryShaderExpansion.h>
#include <Rendering/Impl/GlslCompiler.h>
#include <Rendering/Impl/RayTracingComputePipeline.h>
#include <Rendering/Impl/RayTracingResources.h>
#include <Rendering/Impl/Shaders/ComputeRayQueryCS.h>
#include <Rendering/Impl/Shader.h>
#include <Rendering/Impl/SimulationRenderer.h>
#include <Rendering/Impl/VulkanContext.h>
#include <Rendering/Impl/VulkanFrameRenderer.h>
#include <Rendering/Impl/VulkanGeometryBuffers.h>

namespace
{
    auto constexpr SIZE = 256;

    VkResult VKAPI_CALL unavailablePresentation(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t*)
    {
        return VK_ERROR_OUT_OF_DATE_KHR;
    }

    VkResult VKAPI_CALL pendingFrame(VkDevice, uint32_t, VkFence const*, VkBool32, uint64_t timeout)
    {
        EXPECT_EQ(1'000'000, timeout);
        return VK_TIMEOUT;
    }

    VkResult pendingPresentationResult = VK_TIMEOUT;

    VkResult VKAPI_CALL pendingPresentation(VkDevice, VkSwapchainKHR, uint64_t timeout, VkSemaphore, VkFence, uint32_t*)
    {
        EXPECT_EQ(1'000'000, timeout);
        return pendingPresentationResult;
    }

#if defined(__APPLE__)
    struct AccelerationBuildCounts
    {
        uint32_t bottomBuilds = 0;
        uint32_t bottomUpdates = 0;
        uint32_t topBuilds = 0;
        uint32_t topUpdates = 0;
    };
    PFN_vkCmdBuildAccelerationStructuresKHR originalAccelerationBuild = nullptr;
    AccelerationBuildCounts accelerationBuildCounts;
    bool forceFreshAccelerationBuilds = false;

    void VKAPI_CALL observeAccelerationBuilds(VkCommandBuffer commands, uint32_t count,
        VkAccelerationStructureBuildGeometryInfoKHR const* infos, VkAccelerationStructureBuildRangeInfoKHR const* const* ranges)
    {
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds(infos, infos + count);
        for (auto& build : builds)
        {
            auto update = build.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
            if (build.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
            {
                ++(update ? accelerationBuildCounts.bottomUpdates : accelerationBuildCounts.bottomBuilds);
            }
            else
            {
                ++(update ? accelerationBuildCounts.topUpdates : accelerationBuildCounts.topBuilds);
            }
            if (forceFreshAccelerationBuilds)
            {
                build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                build.srcAccelerationStructure = VK_NULL_HANDLE;
            }
        }
        originalAccelerationBuild(commands, count, builds.data(), ranges);
    }
#endif

    class GeometryRenderingTests : public ::testing::Test
    {
    protected:
        static void SetUpTestSuite()
        {
            ASSERT_EQ(glfwInit(), GLFW_TRUE);
            glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
            glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
            window = glfwCreateWindow(SIZE, SIZE, "ALIEN rendering tests", nullptr, nullptr);
            ASSERT_NE(window, nullptr);
            VulkanContext::get().setup(window, std::nullopt);
        }

        static void TearDownTestSuite()
        {
            VulkanContext::get().shutdown();
            if (window != nullptr)
            {
                glfwDestroyWindow(window);
                window = nullptr;
            }
            glfwTerminate();
        }

        void TearDown() override
        {
            auto& context = VulkanContext::get();
            context.releasePendingResources();
            for (auto& buffer : buffers)
            {
                context.destroyBuffer(buffer);
            }
            for (auto& image : images)
            {
                context.destroyImage(image);
            }
        }

        template <typename T>
        VkBuffer upload(std::span<T const> data)
        {
            auto buffer = VulkanContext::get().createBuffer(
                data.size_bytes(),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                VulkanMemory::HostVisible);
            std::memcpy(buffer.mapped, data.data(), data.size_bytes());
            buffers.emplace_back(buffer);
            return buffer.buffer;
        }

        Shader createShader(ShaderSources::ShaderSource const& sources, bool expandGeometry = true)
        {
            auto shader = _Shader::createFromSource(sources.vertex, sources.fragment, sources.geometry, expandGeometry);
            shader->setVec2("viewportSize", {SIZE, SIZE});
            shader->setVec2("worldSize", {16.0f, 16.0f});
            shader->setVec2("rectUpperLeft", {0.0f, 0.0f});
            shader->setVec2("rectLowerRight", {16.0f, 16.0f});
            shader->setFloat("zoom", 16.0f);
            shader->setFloat("radius", 16.0f);
            shader->setFloat("renderScale", 1.0f);
            shader->setFloat("solidBrightness", 1.0f);
            shader->setFloat("lifetime", 0.1f);
            return shader;
        }

        std::vector<uint8_t> render(Shader const& shader, PipelineState state, VkBuffer vertices, uint64_t count, VkBuffer indices = VK_NULL_HANDLE)
        {
            auto& context = VulkanContext::get();
            auto target = context.createImage({SIZE, SIZE}, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
            images.emplace_back(target);
            auto readback = context.createBuffer(SIZE * SIZE * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostReadback);
            buffers.emplace_back(readback);
            state.colorFormat = target.format;
            context.submitAndWait(
                [&](VkCommandBuffer commandBuffer)
                {
                    VulkanContext::useImage(commandBuffer, target, ImageUsage::ColorAttachment);
                    VkRenderingAttachmentInfo attachment{
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .imageView = target.view,
                        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                        .clearValue = {},
                    };
                    VkRenderingInfo rendering{
                        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                        .renderArea = {{0, 0}, {SIZE, SIZE}},
                        .layerCount = 1,
                        .colorAttachmentCount = 1,
                        .pColorAttachments = &attachment,
                    };
                    vkCmdBeginRendering(commandBuffer, &rendering);
                    VkViewport viewport{0.0f, 0.0f, SIZE, SIZE, 0.0f, 1.0f};
                    VkRect2D scissor{{0, 0}, {SIZE, SIZE}};
                    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
                    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);
                    shader->draw(commandBuffer, state, vertices, count, indices);
                    vkCmdEndRendering(commandBuffer);
                    VulkanContext::useImage(commandBuffer, target, ImageUsage::TransferSource);
                    VkBufferImageCopy copy{
                        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .imageExtent = {SIZE, SIZE, 1},
                    };
                    vkCmdCopyImageToBuffer(commandBuffer, target.image, target.layout, readback.buffer, 1, &copy);
                });
            std::vector<uint8_t> result(SIZE * SIZE * 4);
            std::memcpy(result.data(), readback.mapped, result.size());
            return result;
        }

        static void expectVisible(std::vector<uint8_t> const& pixels)
        {
            size_t colored = 0;
            for (size_t i = 0; i < pixels.size(); i += 4)
            {
                if (pixels.at(i) != 0 || pixels.at(i + 1) != 0 || pixels.at(i + 2) != 0)
                {
                    ++colored;
                }
            }
            EXPECT_GT(colored, 10u);
            EXPECT_LT(colored, SIZE * SIZE);
        }

        void expectMatchesNative(
            ShaderSources::ShaderSource const& sources,
            PipelineState state,
            VkBuffer vertices,
            uint64_t count,
            VkBuffer indices = VK_NULL_HANDLE)
        {
            auto shader = createShader(sources);
            auto expanded = render(shader, state, vertices, count, indices);
            expectVisible(expanded);
            if (VulkanContext::get().isGeometryShaderSupported())
            {
                auto native = render(createShader(sources, false), state, vertices, count, indices);
                ASSERT_EQ(expanded.size(), native.size());
                for (size_t i = 0; i < expanded.size(); ++i)
                {
                    ASSERT_NEAR(expanded.at(i), native.at(i), 1) << "channel " << i;
                }
            }
        }

        inline static GLFWwindow* window = nullptr;
        std::vector<VulkanBuffer> buffers;
        std::vector<VulkanImage> images;
    };

    TEST(RenderViewTests, ResizingPreservesFramingAndDetailScale)
    {
        RenderView view{.viewSize = {960, 540}, .zoomFactor = 4, .renderScale = 2, .visibleWorldRect = {{-20, 30}, {220, 165}}};
        auto native = view.resized({1920, 1080});
        EXPECT_FLOAT_EQ(view.visibleWorldRect.topLeft.x, native.visibleWorldRect.topLeft.x);
        EXPECT_FLOAT_EQ(view.visibleWorldRect.topLeft.y, native.visibleWorldRect.topLeft.y);
        EXPECT_FLOAT_EQ(view.visibleWorldRect.bottomRight.x, native.visibleWorldRect.bottomRight.x);
        EXPECT_FLOAT_EQ(view.visibleWorldRect.bottomRight.y, native.visibleWorldRect.bottomRight.y);
        EXPECT_FLOAT_EQ(view.getScreenZoomFactor(), native.getScreenZoomFactor());
        auto taller = view.resized({1920, 1200});
        EXPECT_FLOAT_EQ(-20, taller.visibleWorldRect.topLeft.x);
        EXPECT_FLOAT_EQ(220, taller.visibleWorldRect.bottomRight.x);
        EXPECT_FLOAT_EQ(22.5f, taller.visibleWorldRect.topLeft.y);
        EXPECT_FLOAT_EQ(172.5f, taller.visibleWorldRect.bottomRight.y);
        EXPECT_THROW(view.resized({0, 1080}), AlienException);
    }

    TEST(RayTracingShaderTests, HardwareAndComputeVariantsCompile)
    {
        std::vector<std::string> sources{
            std::string(Shaders::RayTracingPrepareCS),
            std::string(Shaders::RayTracingGasShadingCS) + std::string(Shaders::RayTracingTissueCS),
            std::string(Shaders::RayTracingGasIrradianceCS),
            std::string("#define SOURCE_LIGHT\n") + std::string(Shaders::RayTracingGasIrradianceCS),
            std::string("#define WITHOUT_TISSUE\n") + std::string(Shaders::RayTracingGasShadingCS) + std::string(Shaders::RayTracingTissueCS),
            std::string(Shaders::RayTracingAntiAliasingCS)};
        for (bool hardware : {true, false})
        {
            for (size_t index = 0; index < sources.size(); ++index)
            {
                SCOPED_TRACE("hardware=" + std::to_string(hardware) + " shader=" + std::to_string(index));
                auto source = _RayTracingResources::createShaderSource(sources.at(index), {16, 4}, hardware);
                EXPECT_FALSE(GlslCompiler::compile(VK_SHADER_STAGE_COMPUTE_BIT, source).empty());
            }
        }
    }

    TEST_F(GeometryRenderingTests, CommandCompletionDoesNotReviveAbortedRecordings)
    {
        auto& context = VulkanContext::get();
        std::shared_ptr<VulkanCommandBufferCompletion const> completed;
        context.submitAndWait([&](VkCommandBuffer commands)
        {
            completed = context.getCommandBufferCompletion(commands);
            ASSERT_NE(nullptr, completed);
            EXPECT_FALSE(completed->completed);
        });
        ASSERT_NE(nullptr, completed);
        EXPECT_TRUE(completed->completed);
        std::shared_ptr<VulkanCommandBufferCompletion const> aborted;
        EXPECT_THROW(context.submitAndWait([&](VkCommandBuffer commands)
        {
            aborted = context.getCommandBufferCompletion(commands);
            throw std::runtime_error("Injected recording failure");
        }), std::runtime_error);
        ASSERT_NE(nullptr, aborted);
        EXPECT_FALSE(aborted->completed);
        context.submitAndWait([](VkCommandBuffer) {});
        EXPECT_FALSE(aborted->completed);
    }

    TEST_F(GeometryRenderingTests, NativeRefitsMatchFreshBuildsAndRebuildWhenMasksOrCountsChange)
    {
#if !defined(__APPLE__)
        GTEST_SKIP() << "Native refits are enabled for the experimental Mac backend.";
#else
        if (!VulkanContext::get().isRayTracingSupported())
        {
            GTEST_SKIP() << "This driver has no native ray-query support.";
        }
        originalAccelerationBuild = vkCmdBuildAccelerationStructuresKHR;
        vkCmdBuildAccelerationStructuresKHR = observeAccelerationBuilds;
        ExitScopeGuard restoreBuildFunction([]
        {
            vkCmdBuildAccelerationStructuresKHR = originalAccelerationBuild;
            forceFreshAccelerationBuilds = false;
        });
        auto facade = std::make_shared<_SimulationFacadeImpl>();
        _SimulationFacadeImpl::set(facade);
        ExitScopeGuard closeSimulation([&]
        {
            facade->closeSimulation();
            _SimulationFacadeImpl::set(nullptr);
        });
        SimulationParameters parameters;
        parameters.hardwareRayTracing.value = true;
        facade->newSimulation(0, {128, 128}, parameters);
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto font = ImGui::GetIO().Fonts->AddFontDefault();
        unsigned char* pixels = nullptr;
        int width = 0, height = 0;
        ImGui::GetIO().Fonts->GetTexDataAsAlpha8(&pixels, &width, &height);
        auto& renderer = SimulationRenderer::get();
        ExitScopeGuard shutdownRenderer([&] { renderer.shutdown(); });
        renderer.setup(font);
        RenderView view{.viewSize = {SIZE, SIZE}, .zoomFactor = 8, .visibleWorldRect = {{0, 0}, {32, 32}}};
        auto content = ContentDesc().addCreature({
            ObjectDesc().id(101).pos({15, 15}).color(1).type(CellDesc().usableEnergy(180)),
            ObjectDesc().id(102).pos({16, 15}).color(2).type(CellDesc().usableEnergy(180)),
            ObjectDesc().id(103).pos({15.5f, 16}).color(3).type(CellDesc().usableEnergy(180))});
        content.addConnection(101, 102).addConnection(102, 103).addConnection(103, 101);
        content._objects.push_back(ObjectDesc().id(104).pos({20, 20}).type(FluidDesc().energy(120)));
        auto capture = [&](bool expectedBottomUpdate)
        {
            accelerationBuildCounts = {};
            auto actual = renderer.renderPicture(view);
            EXPECT_EQ(expectedBottomUpdate ? 1 : 0, accelerationBuildCounts.bottomUpdates);
            EXPECT_EQ(expectedBottomUpdate ? 0 : 1, accelerationBuildCounts.bottomBuilds);
            forceFreshAccelerationBuilds = true;
            auto reference = renderer.renderPicture(view);
            forceFreshAccelerationBuilds = false;
            ASSERT_EQ(reference.pixels.size(), actual.pixels.size());
            for (size_t index = 0; index < actual.pixels.size(); ++index)
            {
                ASSERT_NEAR(reference.pixels.at(index), actual.pixels.at(index), 1) << "channel " << index;
            }
        };
        facade->setSimulationData(content);
        capture(false);
        content._objects.at(0)._pos.x += 0.25f;
        facade->setSimulationData(content);
        capture(true);
        EXPECT_GT(accelerationBuildCounts.topUpdates, 0);
        content._objects.at(3)._type = SolidDesc().energy(120);
        facade->setSimulationData(content);
        capture(false);
        content._objects.at(3)._type = FluidDesc().energy(120);
        facade->setSimulationData(content);
        capture(false);
        content._objects.push_back(ObjectDesc().id(105).pos({22, 22}).type(FreeCellDesc().energy(100)));
        facade->setSimulationData(content);
        capture(false);
        accelerationBuildCounts = {};
        for (int frame = 0; frame < 34; ++frame)
        {
            renderer.renderPicture(view);
        }
        EXPECT_GT(accelerationBuildCounts.bottomUpdates, 0);
        EXPECT_GT(accelerationBuildCounts.bottomBuilds, 0);
        EXPECT_EQ(0, accelerationBuildCounts.topBuilds);
        EXPECT_EQ(34, accelerationBuildCounts.topUpdates);
        for (int index = 0; index < 4097; ++index)
        {
            content._objects.push_back(ObjectDesc().id(1000 + index)
                .pos({1.0f + float(index % 64) * 0.4f, 1.0f + float(index / 64) * 0.4f}).type(FreeCellDesc().energy(80)));
        }
        facade->setSimulationData(content);
        accelerationBuildCounts = {};
        renderer.renderPicture(view);
        EXPECT_EQ(1, accelerationBuildCounts.bottomBuilds);
        EXPECT_EQ(1, accelerationBuildCounts.topBuilds);
        EXPECT_EQ(0, accelerationBuildCounts.bottomUpdates);
        EXPECT_EQ(0, accelerationBuildCounts.topUpdates);
        facade->setSimulationData(ContentDesc{});
        capture(false);
        capture(true);
        facade->setSimulationData(ContentDesc().objects({ObjectDesc().id(7000).pos({16, 16}).type(FluidDesc().energy(120))}));
        capture(false);
        capture(true);
#endif
    }

    TEST_F(GeometryRenderingTests, SnapshotUploadPreservesEveryPlaneThroughGrowthAndShrinkage)
    {
        auto originalInterop = GlobalSettings::get().isInterop();
        GlobalSettings::get().setInterop(false);
        ExitScopeGuard restoreInterop([&] { GlobalSettings::get().setInterop(originalInterop); });
        auto source = _HostGeometryBuffers::create();
        for (auto mode : {_VulkanGeometryBuffers::UploadMode::Automatic, _VulkanGeometryBuffers::UploadMode::Staged})
        {
            SCOPED_TRACE(int(mode));
            auto destination = _VulkanGeometryBuffers::create(mode);
            auto& context = VulkanContext::get();
            for (uint64_t count : {3u, 100003u, 0u, 7u})
            {
                SCOPED_TRACE(count);
                NumRenderObjects counts{};
                ShadowGridLayout shadow{};
                if (count != 0)
                {
                    counts = {.objects = count, .fluidParticles = count / 2 + 1, .locations = count / 100 + 1, .lineIndices = count * 2,
                        .triangleIndices = count * 3, .selectedObjects = count / 100 + 1, .connectionArrowVertices = 6,
                        .attackEventVertices = 9, .detonationEventVertices = 2, .shadowGridNodes = 4};
                    shadow = {.origin = {13, 17}, .nodeDistance = 2, .size = {2, 2}};
                }
                source->updateNumObjects(counts, shadow);
                std::array<std::vector<uint8_t>, GeometryBufferType_Count> expected;
                std::array<VulkanBuffer, GeometryBufferType_Count> readback{};
                for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
                {
                    auto bytes = GeometryBufferLayout::getNumElements(counts, type) * GeometryBufferLayout::ElementSizes.at(type);
                    auto& data = expected.at(type);
                    data.resize(bytes);
                    for (size_t index = 0; index < data.size(); ++index)
                    {
                        data.at(index) = static_cast<uint8_t>(index * 17 + type * 31 + count);
                    }
                    if (bytes != 0)
                    {
                        source->upload(type, data.data(), bytes);
                        readback.at(type) = context.createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostReadback);
                        buffers.push_back(readback.at(type));
                    }
                }
                destination->copyFrom(*source);
                auto memory = destination->getMemoryUsage();
                EXPECT_GT(memory.geometryBytes, 0);
                if (destination->usesDirectHostMemory())
                {
                    EXPECT_EQ(0, memory.stagingBytes);
                }
                else
                {
                    EXPECT_GT(memory.stagingBytes, 0);
                }
                EXPECT_EQ(shadow.size, destination->getShadowGridLayout().size);
                EXPECT_FLOAT_EQ(shadow.nodeDistance, destination->getShadowGridLayout().nodeDistance);
                context.submitAndWait([&](VkCommandBuffer commandBuffer)
                {
                    destination->prepareForRendering(commandBuffer);
                    VkMemoryBarrier2 barrier{
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
                    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
                    vkCmdPipelineBarrier2(commandBuffer, &dependency);
                    for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
                    {
                        auto bytes = expected.at(type).size();
                        if (bytes != 0)
                        {
                            VkBufferCopy copy{.size = bytes};
                            vkCmdCopyBuffer(commandBuffer, destination->getBuffer(type), readback.at(type).buffer, 1, &copy);
                        }
                    }
                });
                for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
                {
                    EXPECT_EQ(GeometryBufferLayout::getNumElements(counts, type), GeometryBufferLayout::getNumElements(destination->getNumObjects(), type));
                    auto const& data = expected.at(type);
                    if (!data.empty())
                    {
                        EXPECT_EQ(0, std::memcmp(data.data(), readback.at(type).mapped, data.size())) << "plane " << type;
                    }
                }
            }
        }
    }

    TEST_F(GeometryRenderingTests, DirectHostGeometryMatchesStagedPixelsAcrossUpdatesAndGrowth)
    {
#if !defined(__APPLE__)
        GTEST_SKIP() << "Direct host geometry is enabled automatically on supported Apple integrated GPUs.";
#else
        auto originalInterop = GlobalSettings::get().isInterop();
        GlobalSettings::get().setInterop(false);
        ExitScopeGuard restoreInterop([&] { GlobalSettings::get().setInterop(originalInterop); });
        auto direct = _VulkanGeometryBuffers::create(_VulkanGeometryBuffers::UploadMode::DirectHost);
        auto staged = _VulkanGeometryBuffers::create(_VulkanGeometryBuffers::UploadMode::Staged);
        EXPECT_TRUE(direct->usesDirectHostMemory());
        EXPECT_FALSE(staged->usesDirectHostMemory());
        auto shader = createShader(ShaderSources::Triangle);
        auto& context = VulkanContext::get();
        int frame = 0;
        for (uint32_t count : {3u, 100003u, 0u, 3u})
        {
            SCOPED_TRACE(count);
            auto base = count == 0 ? 0 : count - 3;
            std::vector<ObjectVertexData> vertices(count);
            std::array<uint32_t, 3> indices{base, base + 1, base + 2};
            if (count != 0)
            {
                vertices.at(base) = {{2.0f + frame, 2.0f, 0.1f}, {1.0f, 0.2f, 0.1f}, 0, 0, 0};
                vertices.at(base + 1) = {{13.0f, 3.0f + frame, 0.2f}, {0.2f, 1.0f, 0.1f}, 0, 0, 0};
                vertices.at(base + 2) = {{7.0f, 13.0f, 0.3f}, {0.1f, 0.2f, 1.0f}, 0, 0, 0};
            }
            std::vector<uint8_t> reference;
            for (auto const& destination : {staged, direct})
            {
                destination->updateNumObjects({.objects = count, .triangleIndices = count == 0 ? 0u : 3u});
                if (count != 0)
                {
                    destination->upload(GeometryBufferType_Objects, vertices.data(), vertices.size() * sizeof(ObjectVertexData));
                    destination->upload(GeometryBufferType_TriangleIndices, indices.data(), sizeof(indices));
                }
                context.submitAndWait([&](VkCommandBuffer commands) { destination->prepareForRendering(commands); });
                auto pixels = render(shader, {.vertexLayout = VertexLayout::Objects}, destination->getBuffer(GeometryBufferType_Objects),
                    count == 0 ? 0 : 3, destination->getBuffer(GeometryBufferType_TriangleIndices));
                if (count != 0)
                {
                    expectVisible(pixels);
                }
                if (destination == staged)
                {
                    reference = std::move(pixels);
                }
                else
                {
                    EXPECT_EQ(reference, pixels);
                }
            }
            EXPECT_GT(staged->getMemoryUsage().stagingBytes, 0);
            EXPECT_EQ(0, direct->getMemoryUsage().stagingBytes);
            EXPECT_EQ(staged->getMemoryUsage().geometryBytes, direct->getMemoryUsage().geometryBytes);
            ++frame;
        }
#endif
    }

    TEST_F(GeometryRenderingTests, ImportedSnapshotsRetainAllPlanesUntilGpuCompletionAndDetachBeforeUpload)
    {
        auto& context = VulkanContext::get();
        if (context.getHostImportAlignment() == 0)
        {
            GTEST_SKIP() << "Host geometry import is unavailable.";
        }
        auto originalInterop = GlobalSettings::get().isInterop();
        GlobalSettings::get().setInterop(false);
        ExitScopeGuard restoreInterop([&] { GlobalSettings::get().setInterop(originalInterop); });
        auto source = std::dynamic_pointer_cast<_HostGeometryViewBuffers>(_HostGeometryViewBuffers::create());
        auto destination = _VulkanGeometryBuffers::create();
        NumRenderObjects counts{.objects = 3, .fluidParticles = 2, .locations = 1, .lineIndices = 6,
            .triangleIndices = 3, .selectedObjects = 2, .connectionArrowVertices = 4,
            .attackEventVertices = 2, .detonationEventVertices = 1, .shadowGridNodes = 4};
        ShadowGridLayout shadow{.origin = {13, 17}, .nodeDistance = 2, .size = {2, 2}};
        source->updateNumObjects(counts, shadow);
        std::array<std::vector<std::byte>, GeometryBufferType_Count> expected;
        std::array<std::weak_ptr<void const>, GeometryBufferType_Count> owners;
        std::byte* originalObjects = nullptr;
        uint64_t importedBytes = 0;
        for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
        {
            auto bytes = GeometryBufferLayout::getNumElements(counts, type) * GeometryBufferLayout::ElementSizes.at(type);
            auto storage = std::make_shared<GeometryStorageVector<std::byte>>(bytes);
            for (size_t index = 0; index < storage->size(); ++index)
            {
                storage->at(index) = std::byte((index * 17 + type * 31) & 255);
            }
            owners.at(type) = storage;
            if (type == GeometryBufferType_Objects)
            {
                originalObjects = storage->data();
            }
            expected.at(type).assign(storage->begin(), storage->end());
            auto allocation = geometryStorageAllocationSize(storage->capacity());
            importedBytes += allocation;
            source->borrowData(type, *storage, storage, allocation);
        }
        destination->copyFrom(*source);
        EXPECT_EQ(importedBytes, destination->getMemoryUsage().importedBytes);
        auto allocation = destination->getAllocationId(GeometryBufferType_Objects);
        destination->copyFrom(*source);
        EXPECT_EQ(allocation, destination->getAllocationId(GeometryBufferType_Objects));
        // Before GPU submission, a host edit proves the import aliases the original allocation.
        originalObjects[0] = std::byte(127);
        expected.at(GeometryBufferType_Objects).at(0) = std::byte(127);
        source->clearBorrowedData();
        for (auto const& owner : owners)
        {
            EXPECT_FALSE(owner.expired());
        }
        context.submitAndWait([&](VkCommandBuffer commands) { destination->prepareForRendering(commands); });
        for (GeometryBufferType type = 0; type < GeometryBufferType_Count; ++type)
        {
            auto const& data = expected.at(type);
            auto readback = context.createBuffer(data.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostReadback);
            ExitScopeGuard destroyReadback([&] { context.destroyBuffer(readback); });
            context.submitAndWait([&](VkCommandBuffer commands)
            {
                VkBufferCopy copy{.size = data.size()};
                vkCmdCopyBuffer(commands, destination->getBuffer(type), readback.buffer, 1, &copy);
            });
            EXPECT_EQ(0, std::memcmp(data.data(), readback.mapped, data.size())) << type;
        }
        ObjectVertexData replacement{};
        replacement.pos[0] = 91;
        destination->upload(GeometryBufferType_Objects, &replacement, sizeof(replacement));
        EXPECT_NE(allocation, destination->getAllocationId(GeometryBufferType_Objects));
        EXPECT_FLOAT_EQ(91, destination->getCellData().at(0).pos[0]);
        EXPECT_EQ(0, std::memcmp(destination->getCellData().data() + 1,
            expected.at(GeometryBufferType_Objects).data() + sizeof(replacement), 2 * sizeof(replacement)));
        EXPECT_TRUE(owners.at(GeometryBufferType_Objects).expired());
        source->updateNumObjects({});
        destination->copyFrom(*source);
        EXPECT_EQ(0, destination->getMemoryUsage().importedBytes);
        for (auto const& owner : owners)
        {
            EXPECT_TRUE(owner.expired());
        }
        auto finalStorage = std::make_shared<GeometryStorageVector<std::byte>>(sizeof(ObjectVertexData));
        std::weak_ptr<void const> finalOwner = finalStorage;
        source->updateNumObjects({.objects = 1});
        source->borrowData(GeometryBufferType_Objects, *finalStorage, finalStorage,
            geometryStorageAllocationSize(finalStorage->capacity()));
        destination->copyFrom(*source);
        source.reset();
        finalStorage.reset();
        destination.reset();
        EXPECT_FALSE(finalOwner.expired());
        context.releasePendingResources();
        EXPECT_TRUE(finalOwner.expired());
    }

    TEST_F(GeometryRenderingTests, ImportedSnapshotsMatchStagedPixelsAcrossGrowthAndCopiedFallback)
    {
        auto& context = VulkanContext::get();
        if (context.getHostImportAlignment() == 0)
        {
            GTEST_SKIP() << "Host geometry import is unavailable.";
        }
        auto originalInterop = GlobalSettings::get().isInterop();
        GlobalSettings::get().setInterop(false);
        ExitScopeGuard restoreInterop([&] { GlobalSettings::get().setInterop(originalInterop); });
        auto source = std::dynamic_pointer_cast<_HostGeometryViewBuffers>(_HostGeometryViewBuffers::create());
        auto imported = _VulkanGeometryBuffers::create();
        auto staged = _VulkanGeometryBuffers::create(_VulkanGeometryBuffers::UploadMode::Staged);
        auto shader = createShader(ShaderSources::Triangle);
        int frame = 0;
        for (uint32_t count : {3u, 100003u, 0u, 3u, 3u})
        {
            auto vertices = std::make_shared<GeometryStorageVector<ObjectVertexData>>(count);
            auto indices = std::make_shared<GeometryStorageVector<uint32_t>>();
            if (count != 0)
            {
                auto base = count - 3;
                vertices->at(base) = {{2.0f + frame, 2.0f, 0.1f}, {1, 0.2f, 0.1f}, 0, 0, 0};
                vertices->at(base + 1) = {{13, 3.0f + frame, 0.2f}, {0.2f, 1, 0.1f}, 0, 0, 0};
                vertices->at(base + 2) = {{7, 13, 0.3f}, {0.1f, 0.2f, 1}, 0, 0, 0};
                *indices = {base, base + 1, base + 2};
            }
            source->clearBorrowedData();
            source->updateNumObjects({.objects = count, .triangleIndices = indices->size()});
            if (count != 0)
            {
                if (frame == 4)
                {
                    source->upload(GeometryBufferType_Objects, vertices->data(), vertices->size() * sizeof(ObjectVertexData));
                    source->upload(GeometryBufferType_TriangleIndices, indices->data(), indices->size() * sizeof(uint32_t));
                }
                else
                {
                    source->borrowData(GeometryBufferType_Objects, std::as_bytes(std::span(*vertices)), vertices,
                        geometryStorageAllocationSize(vertices->capacity() * sizeof(ObjectVertexData)));
                    source->borrowData(GeometryBufferType_TriangleIndices, std::as_bytes(std::span(*indices)), indices,
                        geometryStorageAllocationSize(indices->capacity() * sizeof(uint32_t)));
                }
            }
            auto previous = imported->getAllocationId(GeometryBufferType_Objects);
            std::vector<uint8_t> reference;
            for (auto const& destination : {staged, imported})
            {
                destination->copyFrom(*source);
                context.submitAndWait([&](VkCommandBuffer commands) { destination->prepareForRendering(commands); });
                auto pixels = render(shader, {.vertexLayout = VertexLayout::Objects}, destination->getBuffer(GeometryBufferType_Objects),
                    count == 0 ? 0 : 3, destination->getBuffer(GeometryBufferType_TriangleIndices));
                if (count != 0)
                {
                    expectVisible(pixels);
                }
                if (destination == staged)
                {
                    reference = std::move(pixels);
                }
                else
                {
                    EXPECT_EQ(reference, pixels);
                }
            }
            EXPECT_NE(previous, imported->getAllocationId(GeometryBufferType_Objects));
            EXPECT_EQ(count != 0 && frame != 4, imported->getMemoryUsage().importedBytes != 0);
            ++frame;
        }
    }

    TEST_F(GeometryRenderingTests, CaptureRejectsReducedQualityAndRecovers)
    {
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {SIZE, SIZE};
        io.Fonts->AddFontDefault();
        unsigned char* fontPixels;
        int width, height;
        io.Fonts->GetTexDataAsAlpha8(&fontPixels, &width, &height);
        auto& renderer = VulkanFrameRenderer::get();
        renderer.setup(window);
        ExitScopeGuard shutdownRenderer([&] { renderer.shutdown(); });
        auto& context = VulkanContext::get();
        auto image = context.createImage(
            {SIZE, SIZE}, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        images.push_back(image);
        context.submitAndWait([&](VkCommandBuffer commandBuffer)
        {
            VulkanContext::useImage(commandBuffer, image, ImageUsage::TransferDestination);
            VkClearColorValue color{.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(commandBuffer, image.image, image.layout, &color, 1, &range);
        });
        auto originalAcquire = vkAcquireNextImageKHR;
        ExitScopeGuard restoreAcquire([&] { vkAcquireNextImageKHR = originalAcquire; });
        std::shared_ptr<VulkanCommandBufferCompletion const> preceding;
        for (bool presentationAvailable : {true, false})
        {
            vkAcquireNextImageKHR = presentationAvailable ? originalAcquire : unavailablePresentation;
            for (bool complete : {false, true})
            {
                renderer.newFrame();
                ImGui::NewFrame();
                ImGui::Render();
                std::shared_ptr<VulkanCommandBufferCompletion const> completion;
                renderer.drawScene([] {}, [&](VkCommandBuffer commands) -> VulkanImage&
                {
                    completion = context.getCommandBufferCompletion(commands);
                    EXPECT_NE(nullptr, completion);
                    EXPECT_NE(preceding, completion);
                    if (completion)
                    {
                        EXPECT_FALSE(completion->completed);
                    }
                    return image;
                }, [complete] { return complete; });
                renderer.captureScene(0);
                renderer.render(ImGui::GetDrawData());
                ASSERT_NE(nullptr, completion);
                EXPECT_TRUE(completion->completed);
                preceding = completion;
                if (!complete)
                {
                    EXPECT_THROW(renderer.fetchCapturedScene(), AlienException);
                    EXPECT_FALSE(renderer.fetchCapturedScene().has_value());
                }
                else
                {
                    auto result = renderer.fetchCapturedScene();
                    ASSERT_TRUE(result.has_value());
                    EXPECT_EQ(IntVector2D(SIZE, SIZE), result->resolution);
                    EXPECT_EQ(SIZE * SIZE * PictureData::NumChannels, result->pixels.size());
                    EXPECT_NEAR(64, result->pixels.at(0), 1);
                    EXPECT_NEAR(128, result->pixels.at(1), 1);
                    EXPECT_NEAR(191, result->pixels.at(2), 1);
                }
            }
        }
    }

    TEST_F(GeometryRenderingTests, PendingLiveFramesPreserveResourcesAndCaptureUntilRenderingResumes)
    {
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {SIZE, SIZE};
        io.Fonts->AddFontDefault();
        unsigned char* fontPixels;
        int width, height;
        io.Fonts->GetTexDataAsAlpha8(&fontPixels, &width, &height);
        auto& renderer = VulkanFrameRenderer::get();
        renderer.setup(window);
        ExitScopeGuard shutdownRenderer([&] { renderer.shutdown(); });
        auto& context = VulkanContext::get();
        auto image = context.createImage(
            {SIZE, SIZE}, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        images.push_back(image);
        context.submitAndWait([&](VkCommandBuffer commands)
        {
            VulkanContext::useImage(commands, image, ImageUsage::TransferDestination);
            VkClearColorValue color{.float32 = {0.25f, 0.5f, 0.75f, 1.0f}};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(commands, image.image, image.layout, &color, 1, &range);
        });
        auto originalWait = vkWaitForFences;
        auto originalAcquire = vkAcquireNextImageKHR;
        ExitScopeGuard restoreDispatch([&]
        {
            vkWaitForFences = originalWait;
            vkAcquireNextImageKHR = originalAcquire;
        });
        auto updates = 0;
        std::shared_ptr<VulkanCommandBufferCompletion const> completion;
        auto drawFrame = [&]
        {
            renderer.newFrame();
            ImGui::NewFrame();
            ImGui::Render();
            renderer.drawScene([&] { ++updates; }, [&](VkCommandBuffer commands) -> VulkanImage&
            {
                completion = context.getCommandBufferCompletion(commands);
                return image;
            });
            renderer.render(ImGui::GetDrawData());
        };

        auto frameNumber = context.getFrameNumber();
        vkAcquireNextImageKHR = pendingPresentation;
        for (auto result : {VK_TIMEOUT, VK_NOT_READY})
        {
            pendingPresentationResult = result;
            drawFrame();
            EXPECT_EQ(0, updates);
            EXPECT_EQ(frameNumber, context.getFrameNumber());
        }
        vkAcquireNextImageKHR = originalAcquire;
        auto retired = std::make_shared<bool>(false);
        context.destroyLater([retired] { *retired = true; });
        drawFrame();
        ASSERT_EQ(1, updates);
        ASSERT_NE(nullptr, completion);
        auto preceding = completion;
        EXPECT_FALSE(preceding->completed);
        frameNumber = context.getFrameNumber();
        renderer.captureScene(0);
        vkWaitForFences = pendingFrame;
        for (int attempt = 0; attempt < 3; ++attempt)
        {
            drawFrame();
            EXPECT_EQ(1, updates);
            EXPECT_EQ(frameNumber, context.getFrameNumber());
            EXPECT_FALSE(preceding->completed);
            EXPECT_FALSE(*retired);
            EXPECT_FALSE(renderer.fetchCapturedScene());
        }
        vkWaitForFences = originalWait;
        drawFrame();
        EXPECT_EQ(2, updates);
        EXPECT_TRUE(preceding->completed);
        EXPECT_TRUE(*retired);
        ASSERT_NE(nullptr, completion);
        EXPECT_TRUE(completion->completed);
        auto result = renderer.fetchCapturedScene();
        ASSERT_TRUE(result.has_value());
        EXPECT_EQ(IntVector2D(SIZE, SIZE), result->resolution);
        EXPECT_NEAR(64, result->pixels.at(0), 1);
        EXPECT_NEAR(128, result->pixels.at(1), 1);
        EXPECT_NEAR(191, result->pixels.at(2), 1);
    }

    TEST_F(GeometryRenderingTests, ComputeRayQueriesMatchBruteForceBounds)
    {
        auto& context = VulkanContext::get();
        struct Box
        {
            float minX, minY, minZ, maxX, maxY, maxZ;
        };
        struct Ray
        {
            std::array<float, 4> origin;
            std::array<float, 4> direction;
        };
        std::vector<Box> boxes;
        std::vector<Ray> rays;
        for (int index = 0; index < 9; ++index)
        {
            auto x = toFloat(index % 3) * 4.0f - 4.0f;
            auto y = toFloat(index / 3) * 4.0f - 4.0f;
            boxes.push_back({x - 0.5f, y - 0.5f, -1, x + 0.5f, y + 0.5f, 2});
            rays.push_back({{x, y, 20, 0}, {0, 0, -1, 40}});
            rays.push_back({{x - 0.5f, y, 20, 0}, {0, 0, -1, 40}});
            rays.push_back({{-20, y, 0.5f, 0}, {1, 0, 0, 40}});
        }
        boxes.at(4).minX = std::numeric_limits<float>::quiet_NaN();
        rays.push_back({{100, 100, 20, 0}, {0, 0, -1, 40}});
        rays.push_back({{-20, 0, 3, 0}, {1, 0, 0, 40}});
        rays.push_back({{-20, -4, 0.5f, 0}, {-1, 0, 0, 40}});
        rays.push_back({{-20, -4, 0.5f, 0}, {1, 0, 0, 1}});
        auto makeBuffer = [&](void const* data, size_t bytes, VkBufferUsageFlags usage)
        {
            auto buffer = context.createBuffer(bytes, usage, VulkanMemory::HostVisible);
            if (data != nullptr)
            {
                std::memcpy(buffer.mapped, data, bytes);
            }
            buffers.push_back(buffer);
            return buffer;
        };
        struct Constants
        {
            std::array<uint32_t, 4> counts{4, 3, 2, 16};
            std::array<float, 4> view{256, 256, 16, 16};
            std::array<float, 4> rect{-8, -8, 0, 0};
        } frame;
        auto constants = makeBuffer(&frame, sizeof(frame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        auto scene = makeBuffer(nullptr, 32 * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto input = makeBuffer(rays.data(), rays.size() * sizeof(Ray), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto output = makeBuffer(nullptr, rays.size() * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto spheres = makeBuffer(boxes.data(), 4 * sizeof(Box), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto capsules = makeBuffer(boxes.data() + 4, 3 * sizeof(Box), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        auto triangles = makeBuffer(boxes.data() + 7, 2 * sizeof(Box), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (auto binding : {0u, 1u, 2u, 3u, 6u, 7u, 8u})
        {
            bindings.push_back({
                binding,
                binding == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                1,
                VK_SHADER_STAGE_COMPUTE_BIT,
                nullptr});
        }
        VkDescriptorSetLayoutCreateInfo setInfo{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = static_cast<uint32_t>(bindings.size()),
            .pBindings = bindings.data()};
        VkDescriptorSetLayout setLayout;
        checkVkResult(vkCreateDescriptorSetLayout(context.getDevice(), &setInfo, nullptr, &setLayout), "test descriptor layout");
        VkPushConstantRange pushConstants{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo layoutInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &setLayout,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &pushConstants};
        VkPipelineLayout layout;
        checkVkResult(vkCreatePipelineLayout(context.getDevice(), &layoutInfo, nullptr, &layout), "test pipeline layout");
        ExitScopeGuard destroyLayouts([&]
        {
            vkDestroyPipelineLayout(context.getDevice(), layout, nullptr);
            vkDestroyDescriptorSetLayout(context.getDevice(), setLayout, nullptr);
        });
        auto prefix = std::string("#version 450\nlayout(local_size_x=64, local_size_y=1) in;\n") + std::string(Shaders::ComputeRayQueryCS) + R"(
struct Aabb { float minX; float minY; float minZ; float maxX; float maxY; float maxZ; };
layout(binding=0) uniform Constants { uvec4 counts; vec4 view; vec4 rect; } frame;
layout(binding=6, std430) readonly buffer Spheres { Aabb sphereAabbs[]; };
layout(binding=7, std430) readonly buffer Capsules { Aabb capsuleAabbs[]; };
layout(binding=8, std430) readonly buffer Triangles { Aabb triangleAabbs[]; };
)";
        auto build = _RayTracingComputePipeline::create(prefix + std::string(Shaders::ComputeSceneBuildCS), layout, {64, 1});
        auto trace = _RayTracingComputePipeline::create(prefix + R"(
struct Ray { vec4 origin; vec4 direction; };
layout(binding=2, std430) readonly buffer Rays { Ray rays[]; };
layout(binding=3, std430) writeonly buffer Results { uint results[]; };
void main()
{
    uint index = gl_GlobalInvocationID.x;
    if (index >= rays.length()) return;
    Ray ray = rays[index];
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, RayFlagsNone, 255u, ray.origin.xyz, ray.origin.w, ray.direction.xyz, ray.direction.w);
    uint result = 0u;
    while (rayQueryProceedEXT(query))
    {
        uint kind = rayQueryGetIntersectionGeometryIndexEXT(query, false);
        uint primitive = rayQueryGetIntersectionPrimitiveIndexEXT(query, false);
        uint offset = kind == 0u ? 0u : (kind == 1u ? frame.counts.x : frame.counts.x + frame.counts.y);
        result |= 1u << (primitive + offset);
    }
    results[index] = result;
}
)", layout, {64, 1});
        auto descriptor = context.allocateFrameDescriptorSet(setLayout);
        DescriptorSetWriter().uniformBuffer(0, constants.buffer).storageBuffer(1, scene.buffer)
            .storageBuffer(2, input.buffer).storageBuffer(3, output.buffer).storageBuffer(6, spheres.buffer)
            .storageBuffer(7, capsules.buffer).storageBuffer(8, triangles.buffer).write(descriptor);
        context.submitAndWait([&](VkCommandBuffer commandBuffer)
        {
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
            VulkanBarriers().add(scene, BufferUsage::ComputeReadWrite).record(commandBuffer);
            auto buildLevel = [&](uint32_t first, uint32_t stage = 0, uint32_t distance = 0)
            {
                std::array<uint32_t, 4> range{first, first, stage, distance};
                vkCmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(range), range.data());
                build->dispatch(commandBuffer, {static_cast<int>(first), 1});
                VulkanBarriers().add(scene, BufferUsage::ComputeReadWrite).record(commandBuffer);
            };
            buildLevel(16);
            for (uint32_t stage = 2; stage <= 16; stage *= 2)
            {
                for (auto distance = stage / 2; distance > 0; distance /= 2)
                {
                    buildLevel(16, stage, distance);
                }
            }
            for (uint32_t first = 8; first > 0; first /= 2)
            {
                buildLevel(first);
            }
            trace->dispatch(commandBuffer, {static_cast<int>(rays.size()), 1});
            VkMemoryBarrier2 barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT};
            VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
            vkCmdPipelineBarrier2(commandBuffer, &dependency);
        });
        auto results = std::span(static_cast<uint32_t const*>(output.mapped), rays.size());
        auto nodes = std::span(static_cast<uint32_t const*>(scene.mapped), size_t(32 * 8));
        for (size_t index = 17; index < 32; ++index)
        {
            EXPECT_LE(nodes[(index - 1) * 8 + 6], nodes[index * 8 + 6]);
        }
        for (size_t rayIndex = 0; rayIndex < rays.size(); ++rayIndex)
        {
            uint32_t expected = 0;
            auto const& ray = rays.at(rayIndex);
            for (size_t index = 0; index < boxes.size(); ++index)
            {
                auto const& box = boxes.at(index);
                if (!std::isfinite(box.minX)) continue;
                std::array lower{box.minX, box.minY, box.minZ};
                std::array upper{box.maxX, box.maxY, box.maxZ};
                auto nearDistance = ray.origin.at(3);
                auto farDistance = ray.direction.at(3);
                bool hit = true;
                for (size_t axis = 0; axis < 3; ++axis)
                {
                    auto direction = ray.direction.at(axis);
                    auto origin = ray.origin.at(axis);
                    if (direction == 0)
                    {
                        hit = hit && origin >= lower.at(axis) && origin <= upper.at(axis);
                    }
                    else
                    {
                        auto a = (lower.at(axis) - origin) / direction;
                        auto b = (upper.at(axis) - origin) / direction;
                        nearDistance = std::max(nearDistance, std::min(a, b));
                        farDistance = std::min(farDistance, std::max(a, b));
                    }
                }
                if (hit && nearDistance <= farDistance) expected |= uint32_t(1) << index;
            }
            EXPECT_EQ(expected, results[rayIndex]) << "ray " << rayIndex;
        }
    }

    TEST_F(GeometryRenderingTests, IndexedLinesAndTriangles)
    {
        std::vector<ObjectVertexData> vertices{
            {{2.0f, 2.0f, 0.1f}, {1.0f, 0.2f, 0.1f}, 0, 0.0f, 0.0f},
            {{13.0f, 3.0f, 0.2f}, {0.2f, 1.0f, 0.1f}, 0, 0.0f, 0.0f},
            {{7.0f, 13.0f, 0.3f}, {0.1f, 0.2f, 1.0f}, 0, 0.0f, 0.0f},
        };
        std::vector<uint32_t> lineIndices{2, 0, 1, 2};
        std::vector<uint32_t> triangleIndices{2, 0, 1};
        auto buffer = upload(std::span<ObjectVertexData const>(vertices));
        expectMatchesNative(
            ShaderSources::Line,
            {.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST, .vertexLayout = VertexLayout::Objects},
            buffer,
            lineIndices.size(),
            upload(std::span<uint32_t const>(lineIndices)));
        expectMatchesNative(
            ShaderSources::Triangle,
            {.vertexLayout = VertexLayout::Objects},
            buffer,
            triangleIndices.size(),
            upload(std::span<uint32_t const>(triangleIndices)));
        std::vector<ObjectVertexData> flattened;
        for (auto index : lineIndices)
        {
            flattened.emplace_back(vertices.at(index));
        }
        auto lineState = PipelineState{.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST, .vertexLayout = VertexLayout::Objects};
        auto indexed = render(createShader(ShaderSources::Line), lineState, buffer, lineIndices.size(), upload(std::span<uint32_t const>(lineIndices)));
        auto direct = render(createShader(ShaderSources::Line), lineState, upload(std::span<ObjectVertexData const>(flattened)), flattened.size());
        EXPECT_EQ(indexed, direct);
    }

    TEST_F(GeometryRenderingTests, SelectedObjectsAndIndependentInstances)
    {
        std::vector<SelectedObjectVertexData> vertices{{{4.0f, 4.0f}}, {{12.0f, 12.0f}}};
        auto shader = createShader(ShaderSources::SelectedObject);
        auto buffer = upload(std::span<SelectedObjectVertexData const>(vertices));
        auto state = PipelineState{.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .vertexLayout = VertexLayout::SelectedObjects};
        auto pixels = render(shader, state, buffer, vertices.size());
        expectVisible(pixels);
        auto litNear = [&](int x, int y)
        {
            int lit = 0;
            for (int py = y - 12; py <= y + 12; ++py)
            {
                for (int px = x - 12; px <= x + 12; ++px)
                {
                    lit += pixels.at((py * SIZE + px) * 4 + 3) != 0 ? 1 : 0;
                }
            }
            return lit;
        };
        EXPECT_GT(litNear(64, 192), 10);
        EXPECT_GT(litNear(192, 64), 10);
        EXPECT_EQ(litNear(128, 128), 0);
        expectMatchesNative(ShaderSources::SelectedObject, state, buffer, vertices.size());
    }

    TEST_F(GeometryRenderingTests, ConnectionArrowStripsAndConditionalEmission)
    {
        for (auto weights : {std::array{0.0f, 0.0f}, std::array{1.0f, -0.5f}, std::array{-1.0f, 0.0f}})
        {
            std::vector<ConnectionArrowVertexData> vertices{
                {{3.0f, 5.0f}, {1.0f, 0.2f, 0.1f}, weights.at(0), weights.at(1)},
                {{13.0f, 11.0f}, {0.1f, 0.2f, 1.0f}, weights.at(0), weights.at(1)},
            };
            expectMatchesNative(
                ShaderSources::SelectedConnection,
                {.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST, .vertexLayout = VertexLayout::SelectedConnections},
                upload(std::span<ConnectionArrowVertexData const>(vertices)),
                vertices.size());
        }
    }

    TEST_F(GeometryRenderingTests, AttackEvents)
    {
        std::vector<AttackEventVertexData> vertices{{{3.0f, 5.0f}, {1.0f, 0.1f, 0.1f}}, {{13.0f, 11.0f}, {1.0f, 0.2f, 0.1f}}};
        expectMatchesNative(
            ShaderSources::AttackEvent,
            {.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST, .vertexLayout = VertexLayout::AttackEvents},
            upload(std::span<AttackEventVertexData const>(vertices)),
            vertices.size());
    }

    TEST_F(GeometryRenderingTests, LocationShapesAndIntegerAttributes)
    {
        for (auto shape : {0, 1})
        {
            std::vector<LocationVertexData> vertices{
                {{8.0f, 8.0f}, {0.2f, 0.5f, 0.8f}, shape, 3.0f, 2.0f, 1.0f, 0.8f, 0, 0.0f, 0.0f, 1},
            };
            expectMatchesNative(
                ShaderSources::Location,
                {.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .vertexLayout = VertexLayout::Locations},
                upload(std::span<LocationVertexData const>(vertices)),
                vertices.size());
        }
    }

    TEST_F(GeometryRenderingTests, TexturedOverlaysAndDetonations)
    {
        std::vector<uint8_t> texels(SIZE * SIZE * 4, 255);
        auto texture = VulkanContext::get().createSampledImage(texels.data(), {SIZE, SIZE});
        images.emplace_back(texture);
        std::vector<uint8_t> atlasPixels(512 * 512 * 4, 255);
        for (int y = 0; y < 512; ++y)
        {
            for (int x = 0; x < 512; ++x)
            {
                atlasPixels.at((y * 512 + x) * 4) = static_cast<uint8_t>((y / 20 + 1) * 8);
            }
        }
        auto atlas = VulkanContext::get().createSampledImage(atlasPixels.data(), {512, 512});
        images.emplace_back(atlas);
        for (auto stateAndRow : {std::array{(3 << 8) | 2, 2}, std::array{0, 14}, std::array{2 << 8, 16}})
        {
            std::vector<ObjectVertexData> vertices{{{3.0f, 8.0f, 0.1f}, {0.4f, 0.6f, 0.8f}, stateAndRow.at(0), 0.0f, 0.0f}};
            auto overlay = createShader(ShaderSources::CellTypeOverlay);
            overlay->setTexture("overlayTexture", atlas);
            auto pixels = render(
                overlay,
                {.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .vertexLayout = VertexLayout::Objects},
                upload(std::span<ObjectVertexData const>(vertices)),
                vertices.size());
            expectVisible(pixels);
            EXPECT_NEAR(pixels.at((128 * SIZE + 80) * 4), (stateAndRow.at(1) + 1) * 8, 1);
        }
        std::vector<std::array<float, 4>> detonations{{8.0f, 8.0f, 0.5f, 0.04f}};
        auto detonation = createShader(ShaderSources::DetonationEvent);
        detonation->setTexture("inputTexture1", texture);
        expectVisible(render(
            detonation,
            {.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .vertexLayout = VertexLayout::DetonationInstances},
            upload(std::span<std::array<float, 4> const>(detonations)),
            detonations.size()));
    }

    TEST_F(GeometryRenderingTests, StripWindingFlatValuesAndRestarts)
    {
        auto vertex = std::string_view(R"(
#version 450
layout(location = 0) in vec2 aPos;
void main()
{
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)");
        auto geometry = std::string_view(R"(
#version 450
layout(points) in;
layout(triangle_strip, max_vertices = 7) out;
out vec2 uv;
flat out int tag;
void main()
{
    vec2 center = gl_in[0].gl_Position.xy;
    tag = 1; uv = vec2(0.0, 0.0); gl_Position = vec4(center + vec2(-0.8, -0.8), 0.0, 1.0); EmitVertex();
    tag = 2; uv = vec2(1.0, 0.0); gl_Position = vec4(center + vec2( 0.8, -0.8), 0.0, 1.0); EmitVertex();
    tag = 3; uv = vec2(0.0, 1.0); gl_Position = vec4(center + vec2(-0.8,  0.8), 0.0, 1.0); EmitVertex();
    tag = 4; uv = vec2(1.0, 1.0); gl_Position = vec4(center + vec2( 0.8,  0.8), 0.0, 1.0); EmitVertex();
    EndPrimitive();
    tag = 5; uv = vec2(0.0); gl_Position = vec4(-0.2, -0.2, 0.0, 1.0); EmitVertex();
    tag = 6; uv = vec2(0.0); gl_Position = vec4( 0.2, -0.2, 0.0, 1.0); EmitVertex();
    tag = 7; uv = vec2(0.0); gl_Position = vec4( 0.0,  0.2, 0.0, 1.0); EmitVertex();
    EndPrimitive();
}
)");
        auto fragment = std::string_view(R"(
#version 450
in vec2 uv;
flat in int tag;
out vec4 color;
void main()
{
    color = vec4(uv, float(tag) / 8.0, gl_FrontFacing ? 1.0 : 0.0);
}
)");
        std::vector<SelectedObjectVertexData> vertices{{{0.0f, 0.0f}}};
        auto buffer = upload(std::span<SelectedObjectVertexData const>(vertices));
        auto sources = ShaderSources::ShaderSource{vertex, fragment, geometry};
        auto state = PipelineState{.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .vertexLayout = VertexLayout::SelectedObjects};
        auto pixels = render(createShader(sources), state, buffer, 1);
        auto pixel = [&](int x, int y, int channel) { return pixels.at((y * SIZE + x) * 4 + channel); };
        EXPECT_NEAR(pixel(64, 64, 0), 48, 1);
        EXPECT_NEAR(pixel(64, 64, 1), 48, 1);
        EXPECT_NEAR(pixel(64, 64, 2), 32, 1);
        EXPECT_NEAR(pixel(192, 192, 0), 208, 1);
        EXPECT_NEAR(pixel(192, 192, 1), 208, 1);
        EXPECT_NEAR(pixel(192, 192, 2), 64, 1);
        EXPECT_EQ(pixel(64, 64, 3), pixel(192, 192, 3));
        EXPECT_NEAR(pixel(128, 120, 2), 159, 1);
        EXPECT_EQ(pixel(5, 5, 3), 0);
        expectMatchesNative(sources, state, buffer, 1);
    }

    TEST_F(GeometryRenderingTests, CompleteRasterGraphAndLabelAtlas)
    {
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto font = ImGui::GetIO().Fonts->AddFontDefault();
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        ImGui::GetIO().Fonts->GetTexDataAsAlpha8(&pixels, &width, &height);
        ASSERT_NE(pixels, nullptr);
        ExitScopeGuard shutdownRenderer([] { SimulationRenderer::get().shutdown(); });
        EXPECT_NO_THROW(SimulationRenderer::get().setup(font));
    }

    TEST_F(GeometryRenderingTests, LiveMetalScenePassesThroughTheCompleteRasterGraph)
    {
        auto facade = std::make_shared<_SimulationFacadeImpl>();
        _SimulationFacadeImpl::set(facade);
        ExitScopeGuard closeSimulation(
            [&]
            {
                facade->closeSimulation();
                _SimulationFacadeImpl::set(nullptr);
            });
        SimulationParameters parameters;
        parameters.friction.baseValue = 0;
        parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        facade->newSimulation(0, {128, 128}, parameters);
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto font = ImGui::GetIO().Fonts->AddFontDefault();
        unsigned char* fontPixels = nullptr;
        int width = 0;
        int height = 0;
        ImGui::GetIO().Fonts->GetTexDataAsAlpha8(&fontPixels, &width, &height);
        ExitScopeGuard shutdownRenderer([] { SimulationRenderer::get().shutdown(); });
        SimulationRenderer::get().setup(font);
        RenderView view{.viewSize = {SIZE, SIZE}, .zoomFactor = 8, .visibleWorldRect = {{0, 0}, {32, 32}}};
        auto background = SimulationRenderer::get().renderPicture(view);
        auto content = ContentDesc().addCreature({
            ObjectDesc().id(101).pos({15, 15}).color(1).type(CellDesc().usableEnergy(180)),
            ObjectDesc().id(102).pos({16, 15}).color(2).type(CellDesc().usableEnergy(180)),
            ObjectDesc().id(103).pos({15.5f, 16}).color(3).type(CellDesc().usableEnergy(180)),
        });
        content.addConnection(101, 102).addConnection(102, 103).addConnection(103, 101);
        content._objects.push_back(ObjectDesc().id(104).pos({7, 8}).vel({0.5f, 0}).color(4).type(SolidDesc().energy(150)));
        content._objects.push_back(ObjectDesc().id(105).pos({23, 22}).color(5).type(FluidDesc().energy(120)));
        facade->setSimulationData(content);
        auto first = SimulationRenderer::get().renderPicture(view);
        EXPECT_EQ(SIZE * SIZE * PictureData::NumChannels, first.pixels.size());
        EXPECT_NE(background.pixels, first.pixels);
        facade->calcTimesteps(5);
        auto second = SimulationRenderer::get().renderPicture(view);
        EXPECT_NE(first.pixels, second.pixels);
        EXPECT_EQ(5, facade->getCurrentTimestep());
        auto data = facade->getSimulationData();
        auto moving = std::ranges::find(data._objects, uint64_t(104), &ObjectDesc::_id);
        ASSERT_NE(moving, data._objects.end());
        EXPECT_GT(moving->_pos.x, 8.0f);
        view.zoomFactor = 64;
        view.visibleWorldRect = {{14, 14}, {18, 18}};
        view.cellDetailOverlay = true;
        auto detail = SimulationRenderer::get().renderPicture(view);
        EXPECT_NE(second.pixels, detail.pixels);
        EXPECT_EQ(5, facade->getCurrentTimestep());
        if (auto directory = std::getenv("ALIEN_RENDER_TEST_OUTPUT_DIR"))
        {
            std::filesystem::create_directories(directory);
            auto save = [&](char const* name, PictureData const& picture)
            {
                auto path = std::filesystem::path(directory) / name;
                EXPECT_NE(
                    0,
                    stbi_write_png(
                        path.string().c_str(),
                        picture.resolution.x,
                        picture.resolution.y,
                        PictureData::NumChannels,
                        picture.pixels.data(),
                        picture.resolution.x * PictureData::NumChannels));
            };
            save("metal-scene-before.png", first);
            save("metal-scene-after.png", second);
            save("metal-scene-detail.png", detail);
        }
    }

    TEST_F(GeometryRenderingTests, RunningFramesConsumeBackgroundGeometryAndDiscardPreviousSessions)
    {
        auto facade = std::make_shared<_SimulationFacadeImpl>();
        _SimulationFacadeImpl::set(facade);
        ExitScopeGuard closeSimulation(
            [&]
            {
                facade->closeSimulation();
                _SimulationFacadeImpl::set(nullptr);
            });
        SimulationParameters parameters;
        parameters.friction.baseValue = 0;
        facade->newSimulation(0, {64, 64}, parameters);
        auto imguiContext = ImGui::CreateContext();
        ExitScopeGuard destroyContext([&] { ImGui::DestroyContext(imguiContext); });
        auto font = ImGui::GetIO().Fonts->AddFontDefault();
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        ImGui::GetIO().Fonts->GetTexDataAsAlpha8(&pixels, &width, &height);
        auto& renderer = SimulationRenderer::get();
        renderer.setup(font);
        ExitScopeGuard shutdownRenderer([&] { renderer.shutdown(); });
        RenderView view{.viewSize = {SIZE, SIZE}, .zoomFactor = 8, .visibleWorldRect = {{0, 0}, {32, 32}}};
        auto background = renderer.renderPicture(view);
        facade->setSimulationData(ContentDesc().objects({ObjectDesc().id(1).pos({16, 16}).type(SolidDesc())}));
        facade->setTpsRestriction(15);
        facade->runSimulation();
        auto& frames = VulkanFrameRenderer::get();
        frames.setup(window);
        ExitScopeGuard shutdownFrames([&] { frames.shutdown(); });
        bool observedObject = false;
        for (int i = 0; i < 12; ++i)
        {
            glfwPollEvents();
            frames.captureScene(0);
            renderer.draw(view);
            frames.render(nullptr);
            if (auto picture = frames.fetchCapturedScene())
            {
                observedObject |= picture->pixels != background.pixels;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        facade->pauseSimulation();
        EXPECT_TRUE(observedObject);
        facade->closeSimulation();
        facade->newSimulation(0, {64, 64}, parameters);
        for (int i = 0; i < 3; ++i)
        {
            frames.captureScene(0);
            renderer.draw(view);
            frames.render(nullptr);
        }
        auto cleared = frames.fetchCapturedScene();
        ASSERT_TRUE(cleared);
        EXPECT_EQ(background.pixels, cleared->pixels);
    }

    TEST(GeometryShaderExpansionTests, RejectsUnsupportedGeometryRatherThanDroppingIt)
    {
        EXPECT_THROW(
            GeometryShaderExpansion::translate(
                Shaders::SelectedObjectVS, "#version 450\nlayout(points) in;\nlayout(line_strip, max_vertices=2) out;\nvoid main(){}"),
            std::invalid_argument);
        EXPECT_THROW(
            GeometryShaderExpansion::translate(
                Shaders::SelectedObjectVS,
                "#version 450\nlayout(points) in;\nlayout(triangle_strip, max_vertices=4) out;\nout vec4 color;\nvoid main(){gl_Layer=1;}"),
            std::invalid_argument);
    }
}
