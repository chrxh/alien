#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <Base/Resources.h>
#include <Engine/Interface/SimulationFacade.h>
#include <Persister/Interface/SerializerService.h>
#include <Rendering/Interface/RenderingFacade.h>
#include <Rendering/Impl/SimulationRenderer.h>
#include <Video/VideoWriter.h>

void runMacosPackageSmoke()
{
    if (!std::filesystem::exists(Const::CaBundleFilename) || !std::filesystem::exists(Const::DocsPath))
    {
        throw std::runtime_error("Packaged resources are missing");
    }
    glfwInitHint(GLFW_COCOA_CHDIR_RESOURCES, GLFW_FALSE);
    if (!glfwInit())
    {
        throw std::runtime_error("Packaged GLFW initialization failed");
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    auto window = glfwCreateWindow(256, 256, "ALIEN package validation", nullptr, nullptr);
    if (window == nullptr)
    {
        glfwTerminate();
        throw std::runtime_error("Packaged window creation failed");
    }
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {256, 256};
    auto font = io.Fonts->AddFontDefault();
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsAlpha8(&pixels, &width, &height);
    auto facade = _SimulationFacade::get();
    auto renderer = _RenderingFacade::get();
    SimulationParameters parameters;
    parameters.hardwareRayTracing.value = true;
    parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
    facade->newSimulation(0, {32, 32}, parameters);
    ContentDesc content;
    content._objects = {ObjectDesc().pos({12, 12}).type(SolidDesc().energy(100)),
        ObjectDesc().pos({16, 16}).type(FluidDesc().energy(100).glow(0.8f))};
    facade->setSimulationData(content);
    facade->calcTimesteps(2);
    renderer->setup(window);
    renderer->setupSimulationRendering(font);
    auto texture = renderer->loadTexture(Const::LogoCoreFilename.string());
    renderer->deleteTexture(texture);
    auto picture = renderer->renderSimulationPicture({.viewSize = {256, 256}, .zoomFactor = 8,
        .visibleWorldRect = {{0, 0}, {32, 32}}});
    if (!SimulationRenderer::get().isQualityComplete() || picture.pixels.size() != 256 * 256 * 3)
    {
        throw std::runtime_error("Packaged rendering quality is incomplete");
    }
    auto output = std::filesystem::path("package-smoke");
    std::filesystem::create_directory(output);
    SimulationDesc saved;
    saved._timestep = facade->getCurrentTimestep();
    saved._worldSize = {32, 32};
    saved._simulationParameters = facade->getSimulationParameters();
    saved._mainData = facade->getSimulationData();
    if (!SerializerService::get().serializeSimulationToFiles(output / "checkpoint.sim", saved))
    {
        throw std::runtime_error("Packaged checkpoint save failed");
    }
    SimulationDesc reloaded;
    if (!SerializerService::get().deserializeSimulationFromFiles(reloaded, output / "checkpoint.sim")
        || reloaded._mainData != saved._mainData || reloaded._timestep != 2)
    {
        throw std::runtime_error("Packaged checkpoint restore failed");
    }
    _VideoWriter video(output / "preview.mp4", {256, 256}, 30, 1000000);
    for (int frame = 0; frame < 3; ++frame)
    {
        video.addFrame({256, 256, picture.pixels});
    }
    video.finish();
    facade->closeSimulation();
    renderer->shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    std::cout << "Package smoke passed: Metal steps, lighting, assets, checkpoint roundtrip, and video encoding\n";
}
