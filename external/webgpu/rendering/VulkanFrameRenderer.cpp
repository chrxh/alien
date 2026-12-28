#include <Rendering/Impl/VulkanFrameRenderer.h>

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <utility>
#include <span>

#include <GLFW/glfw3.h>
#include <emscripten.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <Rendering/Impl/Shader.h>

#include <WebGpuContext.h>
#include <platform/Threads.h>

#include "VulkanCommands.h"

struct VkSwapchainKHR_T
{
    wgpu::Surface surface;
};

namespace
{
    auto constexpr CanvasSelector = "#canvas";

    // Browsers stop the animation frames of hidden pages, the simulation continues there with a lower rate
    // clang-format off
    EM_ASYNC_JS(void, waitForAnimationFrame, (), {
        await new Promise((resolve) => {
            const timer = setTimeout(resolve, 250);
            requestAnimationFrame(() => {
                clearTimeout(timer);
                resolve();
            });
        });
    });

    // The recording of a video keeps its speed in hidden pages
    EM_JS(int, isRecordingInHiddenPage, (), {
        return document.hidden && globalThis.alienVideos?.size > 0 ? 1 : 0;
    });
    // clang-format on
}

/************************************************************************/
/* WebGPU version of source/Rendering/Impl/VulkanFrameRenderer.cpp      */
/************************************************************************/
void VulkanFrameRenderer::setup(GLFWwindow* window)
{
    _window = window;

    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvas;
    canvas.selector = CanvasSelector;
    wgpu::SurfaceDescriptor descriptor;
    descriptor.nextInChain = &canvas;
    _swapchain = new VkSwapchainKHR_T{WebGpuContext::get().getInstance().CreateSurface(&descriptor)};
    _surfaceFormat = {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};

    if (!ImGui_ImplVulkan_Init(_surfaceFormat.format)) {
        throw std::runtime_error("The user interface could not be initialized.");
    }

    // The pipeline of the user interface is compiled first since the loading screen is shown during the compilation of the kernels
    webgpu::startKernelCompilation();

    // The canvas follows the size of the page
    ImGui_ImplGlfw_InstallEmscriptenCallbacks(window, CanvasSelector);
}

void VulkanFrameRenderer::shutdown()
{
    if (_window == nullptr) {
        return;
    }
    webgpu::stopKernelCompilation();
    ImGui_ImplVulkan_Shutdown();
    _scene.reset();
    VulkanContext::get().destroyBuffer(_captureBuffer);
    delete _swapchain;
    _swapchain = VK_NULL_HANDLE;
}

void VulkanFrameRenderer::newFrame()
{
    _preparingFrame = true;
    _clearColor = {0, 0, 0};
    _scene.reset();
    ImGui_ImplVulkan_NewFrame();
}

bool VulkanFrameRenderer::isPreparingFrame() const
{
    return _preparingFrame;
}

void VulkanFrameRenderer::clearScreen(FloatColorRGB const& color)
{
    _clearColor = color;
    _scene.reset();
}

void VulkanFrameRenderer::drawScene(SceneUpdateFunc const& updateFunc, SceneRenderFunc const& renderFunc)
{
    _scene = Scene{.updateFunc = updateFunc, .renderFunc = renderFunc};
}

void VulkanFrameRenderer::captureScene(int numPrecedingRenderings)
{
    _numRenderingsBeforeCapture = numPrecedingRenderings;
}

std::optional<PictureData> VulkanFrameRenderer::fetchCapturedScene()
{
    return std::exchange(_capturedScene, std::nullopt);
}

void VulkanFrameRenderer::render(ImDrawData* drawData)
{
    auto& context = VulkanContext::get();
    _preparingFrame = false;
    _capturedScene.reset();
    if (context.getFrameNumber() > 0) {
        context.onFrameCompleted(context.getFrameNumber() - 1);
    }

    VkCommandBuffer_T commandBuffer;
    _commandBuffer = &commandBuffer;
    VulkanImage* sceneImage = nullptr;
    auto sceneCopied = false;
    if (_scene) {
        _scene->updateFunc();
        sceneImage = _scene->renderFunc(_commandBuffer);
        sceneCopied = sceneImage != nullptr && copySceneIfCaptureDue(*sceneImage);
    }

    auto framebufferSize = getFramebufferSize();
    if (framebufferSize.x > 0 && framebufferSize.y > 0) {
        if (static_cast<uint32_t>(framebufferSize.x) != _extent.width || static_cast<uint32_t>(framebufferSize.y) != _extent.height) {
            createSwapchain();
        }

        // The texture of the canvas is only valid until the control returns to the browser
        wgpu::SurfaceTexture surfaceTexture;
        _swapchain->surface.GetCurrentTexture(&surfaceTexture);
        if (surfaceTexture.texture) {
            wgpu::RenderPassColorAttachment colorAttachment;
            colorAttachment.view = surfaceTexture.texture.CreateView();
            colorAttachment.loadOp = wgpu::LoadOp::Clear;
            colorAttachment.storeOp = wgpu::StoreOp::Store;
            colorAttachment.clearValue = {_clearColor.r, _clearColor.g, _clearColor.b, 1.0};
            wgpu::RenderPassDescriptor descriptor;
            descriptor.colorAttachmentCount = 1;
            descriptor.colorAttachments = &colorAttachment;

            commandBuffer.renderExtent = {surfaceTexture.texture.GetWidth(), surfaceTexture.texture.GetHeight()};
            commandBuffer.beginRendering(descriptor);
            if (sceneImage != nullptr) {
                webgpu::drawTexture(commandBuffer.renderPass, webgpu::toTextureFormat(_surfaceFormat.format), sceneImage->view->view, true);
            }
            if (drawData != nullptr) {
                ImGui_ImplVulkan_RenderDrawData(drawData, _commandBuffer);
            }
            commandBuffer.endRendering();
        }
    }
    commandBuffer.submit();
    commandBuffer.finishReadbacks();
    _commandBuffer = VK_NULL_HANDLE;
    if (sceneCopied) {
        _capturedScene = readCaptureBuffer();
    }
    if (context.getFrameNumber() == 0) {
        // clang-format off
        EM_ASM({ Module["onFirstFrame"]?.(); });
        // clang-format on
    }
    context.advanceFrameNumber();
    if (sceneImage != nullptr && isRecordingInHiddenPage()) {
        std::this_thread::yield();
    } else {
        webgpu::suspend([] { waitForAnimationFrame(); });
    }
}

VkFormat VulkanFrameRenderer::getScreenFormat() const
{
    return _surfaceFormat.format;
}

bool VulkanFrameRenderer::copySceneIfCaptureDue(VulkanImage& sceneImage)
{
    if (!_numRenderingsBeforeCapture) {
        return false;
    }
    if (_numRenderingsBeforeCapture.value() > 0) {
        --_numRenderingsBeforeCapture.value();
        return false;
    }
    _numRenderingsBeforeCapture.reset();
    copySceneToCaptureBuffer(sceneImage);
    return true;
}

void VulkanFrameRenderer::copySceneToCaptureBuffer(VulkanImage& sceneImage)
{
    auto& context = VulkanContext::get();
    auto size = static_cast<VkDeviceSize>(sceneImage.size.x) * sceneImage.size.y * 4;
    if (_captureBuffer.size != size) {
        context.destroyBuffer(_captureBuffer);
        _captureBuffer = context.createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostReadback);
    }
    _captureSize = sceneImage.size;
    _captureFormat = sceneImage.format;

    VkBufferImageCopy region{.imageExtent = {toUInt32(sceneImage.size.x), toUInt32(sceneImage.size.y), 1}};
    vkCmdCopyImageToBuffer(_commandBuffer, sceneImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, _captureBuffer.buffer, 1, &region);
}

PictureData VulkanFrameRenderer::readCaptureBuffer() const
{
    auto width = static_cast<size_t>(_captureSize.x);
    auto height = static_cast<size_t>(_captureSize.y);
    auto source = std::span(static_cast<uint8_t const*>(_captureBuffer.mapped), width * height * 4);

    // The rows of the scene are ordered from bottom to top
    PictureData result{.resolution = _captureSize, .pixels = std::vector<uint8_t>(width * height * PictureData::NumChannels)};
    for (size_t row = 0; row < height; ++row) {
        for (size_t column = 0; column < width; ++column) {
            auto sourcePixel = source.subspan(((height - 1 - row) * width + column) * 4, PictureData::NumChannels);
            std::ranges::copy(sourcePixel, result.pixels.begin() + (row * width + column) * PictureData::NumChannels);
        }
    }
    return result;
}

void VulkanFrameRenderer::createSwapchain()
{
    auto framebufferSize = getFramebufferSize();
    _extent = {static_cast<uint32_t>(framebufferSize.x), static_cast<uint32_t>(framebufferSize.y)};

    wgpu::SurfaceConfiguration configuration;
    configuration.device = WebGpuContext::get().getDevice();
    configuration.format = webgpu::toTextureFormat(_surfaceFormat.format);
    configuration.width = _extent.width;
    configuration.height = _extent.height;
    configuration.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    _swapchain->surface.Configure(&configuration);
}

IntVector2D VulkanFrameRenderer::getFramebufferSize() const
{
    IntVector2D result;
    glfwGetFramebufferSize(_window, &result.x, &result.y);
    return result;
}
