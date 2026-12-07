#pragma once

#include <functional>
#include <optional>
#include <vector>

#include <volk.h>

#include <Base/Definitions.h>
#include <Base/Singleton.h>

#include <Rendering/Interface/PictureData.h>

#include "Definitions.h"
#include "VulkanContext.h"

struct ImDrawData;

// Presents the frames on the window: the scene of the simulation as background and the user interface on top
class VulkanFrameRenderer
{
    MAKE_SINGLETON(VulkanFrameRenderer);

public:
    void setup(GLFWwindow* window);
    void shutdown();

    void newFrame();

    // Fills the screen of the current frame with a color
    void clearScreen(FloatColorRGB const& color);

    // The update function writes the data of the scene into resources that the GPU no longer uses at this point. It is also called for frames
    // that are not shown, e.g. while the window is minimized. The render function records the scene into its own image, which then fills
    // the screen of the current frame. Its rows are ordered from bottom to top as in OpenGL.
    using SceneUpdateFunc = std::function<void()>;
    using SceneRenderFunc = std::function<VulkanImage&(VkCommandBuffer)>;
    using SceneQualityFunc = std::function<bool()>;
    void drawScene(SceneUpdateFunc const& updateFunc, SceneRenderFunc const& renderFunc, SceneQualityFunc const& qualityFunc = {});

    // The scene is rendered the given number of times before it is copied without the user interface, also in frames that are not shown, e.g.
    // while the window is minimized. Rendering the frame of the copy then waits for the GPU, so that the copy can be fetched right afterwards.
    void captureScene(int numPrecedingRenderings);
    std::optional<PictureData> fetchCapturedScene();

    // A live frame is deferred while the GPU or presentation image is busy. Its resources and pending capture remain untouched.
    void render(ImDrawData* drawData);

    VkFormat getScreenFormat() const;

private:
    void createSwapchain();
    void destroySwapchainImageResources();
    void createPresentationShader();

    void renderFrameWithoutScreen();
    bool copySceneIfCaptureDue(VulkanImage& sceneImage);
    void copySceneToCaptureBuffer(VulkanImage& sceneImage);
    PictureData readCaptureBuffer() const;

    IntVector2D getFramebufferSize() const;

    GLFWwindow* _window = nullptr;
    VkSwapchainKHR _swapchain = VK_NULL_HANDLE;
    VkSurfaceFormatKHR _surfaceFormat = {};
    VkExtent2D _extent = {};
    uint32_t _minImageCount = 2;
    std::vector<VkImage> _swapchainImages;
    std::vector<VkImageView> _swapchainImageViews;
    std::vector<VkSemaphore> _renderFinishedSemaphores;
    bool _swapchainOutdated = false;

    VkCommandPool _commandPool = VK_NULL_HANDLE;
    VkCommandBuffer _commandBuffer = VK_NULL_HANDLE;
    VkSemaphore _imageAcquiredSemaphore = VK_NULL_HANDLE;
    VkFence _frameFence = VK_NULL_HANDLE;
    bool _frameSubmitted = false;

    Shader _presentationShader;

    FloatColorRGB _clearColor = {0, 0, 0};

    struct Scene
    {
        SceneUpdateFunc updateFunc;
        SceneRenderFunc renderFunc;
        SceneQualityFunc qualityFunc;
    };
    std::optional<Scene> _scene;

    std::optional<int> _numRenderingsBeforeCapture;
    VulkanBuffer _captureBuffer;
    IntVector2D _captureSize;
    VkFormat _captureFormat = VK_FORMAT_UNDEFINED;
    std::optional<PictureData> _capturedScene;
    bool _captureQualityComplete = true;
};
