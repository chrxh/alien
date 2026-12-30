#include "MainLoopController.h"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <thread>
#include <numbers>

#include <imgui.h>
#include <imgui_impl_glfw.h>

#include <Fonts/IconsFontAwesome5.h>

#include <Base/AlienExceptions.h>
#include <Base/Definitions.h>
#include <Base/ExceptionHelper.h>
#include <Base/GlobalSettings.h>
#include <Base/LoggingService.h>
#include <Base/Resources.h>
#include <Base/WebLinkHelper.h>

#include <Engine/Interface/SimulationFacade.h>
#include <Engine/Interface/TemporalControlService.h>

#include <Persister/Interface/PersisterFacade.h>
#include <Persister/Interface/SerializerService.h>
#include <Persister/Interface/TaskProcessor.h>

#include <Rendering/Interface/RenderingFacade.h>

#include "AboutDialog.h"
#include "AlienGui.h"
#include "BrowserWindow.h"
#include "ConsoleModeController.h"
#include "DeleteUserDialog.h"
#include "DisplaySettingsDialog.h"
#include "DocumentationWindow.h"
#include "EditorController.h"
#include "ExitDialog.h"
#include "FileTransferController.h"
#include "FpsController.h"
#include "GenericMessageDialog.h"
#include "GenomeEditorWindow.h"
#include "ImageToPatternDialog.h"
#include "InspectionController.h"
#include "LocalLibraryController.h"
#include "LogWindow.h"
#include "LoginDialog.h"
#include "MassEditDialog.h"
#include "McpWindow.h"
#include "MenuBarInfoWidget.h"
#include "NetworkSettingsDialog.h"
#include "NewSimulationDialog.h"
#include "OverlayController.h"
#include "RecorderController.h"
#include "RecorderWindow.h"
#include "SavePictureDialog.h"
#include "SaveSimulationDialog.h"
#include "SimulationInteractionController.h"
#include "SimulationParametersMainWindow.h"
#include "SimulationSessionGuiService.h"
#include "SimulationView.h"
#include "SpatialControlWindow.h"
#include "StatisticsWindow.h"
#include "StyleService.h"
#include "TemporalControlWindow.h"
#include "UiController.h"
#include "Viewport.h"

#include <Engine/Interface/SimulationFacade.h>
#include <Persister/Interface/PersisterFacade.h>
#include <GLFW/glfw3.h>

namespace
{
    std::chrono::milliseconds::rep const FadeOutDuration = 500;
    std::chrono::milliseconds::rep const FadeInDuration = 500;
    float constexpr LogoScale = 0.6f;
    float constexpr LogoRelativeDownShift = 0.09f;
    double constexpr LogoGlowPeriodInSeconds = 4.0;
    float constexpr LogoGlowMinAlpha = 0.35f;
    float constexpr LogoGlowMaxEnlargement = 1.06f;

    auto const StartupSenderId = "Startup";
}

void MainLoopController::setup()
{
    GlobalSettings::get().loadImGuiSettings();

    _logoCore = _RenderingFacade::get()->loadTexture(Const::LogoCoreFilename);
    _logoGlow = _RenderingFacade::get()->loadTexture(Const::LogoGlowFilename);
    _saveOnExit = GlobalSettings::get().getValue("controllers.main loop.save on exit", _saveOnExit);

    _autosaveProcessor = _TaskProcessor::createTaskProcessor(_PersisterFacade::get());
    _searchProcessor = _TaskProcessor::createTaskProcessor(_PersisterFacade::get());
    _downloadProcessor = _TaskProcessor::createTaskProcessor(_PersisterFacade::get());

    _menuBarInfoWidget = _MenuBarInfoWidget::create();
}

void MainLoopController::process()
{
    glfwPollEvents();
    try {
        _SimulationFacade::get()->checkAndThrowException();
    } catch (MemoryAllocationException const& exception) {
        showMessage("Error", exception.what());
        ConsoleModeController::get().onError(exception.what());
    }

    if (ConsoleModeController::get().isActive()) {
        ConsoleModeController::get().process();
        return;
    }

    StyleService::get().process();

    _RenderingFacade::get()->newFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    //   ImGui::ShowDemoWindow(NULL);

    if (_programState == ProgramState::FirstTick) {
        processFirstTick();
    } else if (_programState == ProgramState::LoadingScreen) {
        processLoadingScreen();
    } else if (_programState == ProgramState::FadeOutLoadingScreen) {
        processFadeOutLoadingScreen();
    } else if (_programState == ProgramState::FadeInUI) {
        processFadeInUI();
    } else if (_programState == ProgramState::OperatingMode) {
        processOperatingMode();
    } else if (_programState == ProgramState::ScheduleExit) {
        processScheduleExit();
    } else if (_programState == ProgramState::Exiting) {
        processExiting();
    }

    ImGui::Render();
    _RenderingFacade::get()->render(ImGui::GetDrawData());

    GlobalSettings::get().saveImGuiSettingsIfDirty();
}

void MainLoopController::shutdown()
{
    GlobalSettings::get().setValue("controllers.main loop.save on exit", _saveOnExit);
    GlobalSettings::get().saveImGuiSettings();
}

void MainLoopController::scheduleClosing()
{
    _programState = ProgramState::ScheduleExit;
}

bool MainLoopController::shouldClose() const
{
    return _programState == ProgramState::Finished;
}

bool MainLoopController::isSaveOnExit() const
{
    return _saveOnExit;
}

bool MainLoopController::isOperatingMode() const
{
    return _programState == ProgramState::OperatingMode;
}

void MainLoopController::processFirstTick()
{
    drawLoadingScreen();

    if (std::filesystem::exists(Const::AutosaveFile)) {
        scheduleReadingAutosave();
    } else {
        scheduleSearchingStartupSimulation();
    }
    _programState = ProgramState::LoadingScreen;

    OverlayController::get().process();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void MainLoopController::processLoadingScreen()
{
    drawLoadingScreen();

    // The loading screen would freeze if it waited for the kernels
    if (_SimulationFacade::get()->areDisplayKernelsCompiled()) {
        _autosaveProcessor->process();
        _searchProcessor->process();
        _downloadProcessor->process();
    }

    if (_simulationLoaded && _SimulationFacade::get()->getKernelCompilationProgress() == 1.0f) {
        _loadingFinishedTimepoint = std::chrono::steady_clock::now();
        _programState = ProgramState::FadeOutLoadingScreen;
    }

    OverlayController::get().process();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

void MainLoopController::scheduleReadingAutosave()
{
    _autosaveProcessor->executeTask(
        [](auto const& senderId) {
            return _PersisterFacade::get()->scheduleReadSimulation(
                SenderInfo{.senderId = senderId, .wishResultData = true, .wishErrorInfo = true},
                ReadSimulationRequestData{.filename = Const::AutosaveFile, .initSimulation = true});
        },
        [this](auto const& requestId) {
            auto const& data = _PersisterFacade::get()->fetchReadSimulationData(requestId);
            _loadedSimulationName = Const::AutosaveFileWithoutPath.string();
            SimulationSessionGuiService::get().restoreAutosaveOrigin();
            finishSimulationLoading(data.simulationDesc);
        },
        [this](std::vector<PersisterErrorInfo> const& errors) {
            _loadingErrorMessage = "The last simulation could not be loaded";

            // Saving on exit would replace the file
            if (auto name = LocalLibraryController::get().onAdopt(Const::AutosaveFile, "Last simulation")) {
                _loadingErrorMessage += " and has been moved to My simulations as \"" + *name + "\"";
            }
            _loadingErrorMessage += ".\n" + errors.front().message + "\n";
            GenericMessageDialog::get().information("Error", _loadingErrorMessage);
            scheduleSearchingStartupSimulation();
        });
}

void MainLoopController::scheduleSearchingStartupSimulation()
{
    _searchProcessor->executeTask(
        [](auto const& senderId) {
            return _PersisterFacade::get()->scheduleGetNetworkResources(
                SenderInfo{.senderId = senderId, .wishResultData = true, .wishErrorInfo = true}, GetNetworkResourcesRequestData());
        },
        [this](auto const& requestId) {
            auto const& data = _PersisterFacade::get()->fetchGetNetworkResourcesData(requestId);
            auto findSimulation = [&](std::string const& name) {
                return std::ranges::find_if(data.resourceTOs, [&](auto const& resourceTO) {
                    return resourceTO->resourceType == NetworkResourceType_Simulation && resourceTO->resourceName == name;
                });
            };
            auto startupSimulation = findSimulation(Const::SmallStartupSimulationResourceName);
            if (startupSimulation == data.resourceTOs.end() || !_SimulationFacade::get()->isGpuSlow()) {
                startupSimulation = findSimulation(Const::StartupSimulationResourceName);
            }
            if (startupSimulation != data.resourceTOs.end()) {
                scheduleDownloadingStartupSimulation(*startupSimulation);
            } else {
                setupEmptySimulation();
            }
        },
        [this](auto const&) { setupEmptySimulation(); });
}

void MainLoopController::scheduleDownloadingStartupSimulation(NetworkResourceRawTO const& resourceTO)
{
    _downloadProcessor->executeTask(
        [&](auto const& senderId) {
            return _PersisterFacade::get()->scheduleDownloadNetworkResource(
                SenderInfo{.senderId = senderId, .wishResultData = true, .wishErrorInfo = true},
                DownloadNetworkResourceRequestData{
                    .resourceId = resourceTO->id,
                    .resourceName = resourceTO->resourceName,
                    .resourceVersion = resourceTO->version,
                    .resourceType = NetworkResourceType_Simulation,
                    .downloadCache = BrowserWindow::get().getSimulationCache(),
                    .initSimulation = true});
        },
        [this](auto const& requestId) {
            auto const& data = _PersisterFacade::get()->fetchDownloadNetworkResourcesData(requestId);
            auto const& deserializedSim = std::get<SimulationDesc>(data.resourceData);
            _loadedSimulationName = data.resourceName;
            SimulationSessionGuiService::get().setOriginResourceId(data.resourceId);
            finishSimulationLoading(deserializedSim);
        },
        [this](auto const&) { setupEmptySimulation(); });
}

void MainLoopController::setupSimulation(SimulationDesc const& simulationDesc)
{
    _SimulationFacade::get()->closeSimulation();
    _SimulationFacade::get()->newSimulation(simulationDesc._timestep, simulationDesc._worldSize, simulationDesc._simulationParameters);
    _SimulationFacade::get()->setSimulationData(simulationDesc._mainData);
    _SimulationFacade::get()->setStatisticsHistory(simulationDesc._statistics);
    _SimulationFacade::get()->setRealTime(simulationDesc._realTime);
}

void MainLoopController::setupEmptySimulation()
{
    GenericMessageDialog::get().information(
        "Error", _loadingErrorMessage + "The startup simulation could not be loaded.\nAn empty simulation will be created.");

    SimulationDesc emptySim;
    emptySim.worldSize({1000, 500}).timestep(0).zoom(12.0f).center({500.0f, 250.0f}).realTime(std::chrono::milliseconds(0));

    setupSimulation(emptySim);
    finishSimulationLoading(emptySim);
}

void MainLoopController::finishSimulationLoading(SimulationDesc const& simulationDesc)
{
    Viewport::get().setCenterInWorldPos(simulationDesc._center);
    Viewport::get().setZoomFactor(simulationDesc._zoom);
    if (ExceptionHelper::catchMemoryError([&] { TemporalControlService::get().createFlashback(ContentDesc(simulationDesc._mainData)); })) {
        log(Priority::Important, "The main memory does not suffice for a flashback of the loaded simulation.");
    }

    _simulationLoaded = true;
}

void MainLoopController::processFadeOutLoadingScreen()
{
    drawLoadingScreen();

    SimulationView::get().draw();
    OverlayController::get().process();

    decreaseAlphaForFadeOutLoadingScreen();
    if (ImGui::GetStyle().Alpha == 0.0f) {
        _programState = ProgramState::FadeInUI;
        _fadedOutTimepoint = std::chrono::steady_clock::now();
    }
}

void MainLoopController::processFadeInUI()
{
    SimulationView::get().draw();

    pushGlobalStyle();
    processMenubar();
    MainLoopEntityController::get().process();
    OverlayController::get().process();
    SimulationView::get().processSimulationScrollbars();
    popGlobalStyle();

    increaseAlphaForFadeInUI();
    if (ImGui::GetStyle().Alpha == 1.0f) {
        if (!_loadedSimulationName.empty()) {
            printOverlayMessage(_loadedSimulationName);
        }
        _programState = ProgramState::OperatingMode;
    }
}

void MainLoopController::processOperatingMode()
{
    GenericMessageDialog::get().informationOnMemoryError(&RecorderController::get(), [] { RecorderController::get().processCamera(); });
    SimulationView::get().draw();

    pushGlobalStyle();
    processMenubar();
    MainLoopEntityController::get().process();
    OverlayController::get().process();
    SimulationView::get().processSimulationScrollbars();
    popGlobalStyle();

    FpsController::get().processForceFps(WindowController::get().getFps());

    auto parameters = _SimulationFacade::get()->getSimulationParameters();
    WindowController::get().updateWindowTitle(parameters.projectName.value);

    if (glfwWindowShouldClose(WindowController::get().getWindowData().window)) {
        scheduleClosing();
    }
}

void MainLoopController::processScheduleExit()
{
    _saveSimRequestId.reset();
    if (_saveOnExit) {
        printOverlayMessage("Saving on exit ...");
        SimulationSessionGuiService::get().storeAutosaveOrigin();

        auto senderInfo = SenderInfo{.senderId = SenderId{StartupSenderId}, .wishResultData = true, .wishErrorInfo = true};
        auto saveData = SaveSimulationRequestData{Const::AutosaveFile, Viewport::get().getZoomFactor(), Viewport::get().getCenterInWorldPos()};
        _saveSimRequestId = _PersisterFacade::get()->scheduleSaveSimulation(senderInfo, saveData);
    }
    _programState = ProgramState::Exiting;
    processExiting();
}

void MainLoopController::processExiting()
{
    SimulationView::get().draw();

    pushGlobalStyle();
    processMenubar();
    MainLoopEntityController::get().process();
    OverlayController::get().process();
    SimulationView::get().processSimulationScrollbars();
    popGlobalStyle();

    FpsController::get().processForceFps(WindowController::get().getFps());

    if (_saveSimRequestId.has_value()) {
        if (auto requestedSimState = _PersisterFacade::get()->getRequestState(*_saveSimRequestId)) {
            if (requestedSimState.value() == PersisterRequestState::Finished) {
                _PersisterFacade::get()->fetchSaveSimulationData(*_saveSimRequestId);
                _saveSimRequestId.reset();
            } else if (requestedSimState.value() == PersisterRequestState::Error) {
                auto error = _PersisterFacade::get()->fetchError(*_saveSimRequestId);
                _saveSimRequestId.reset();
                askForExitingWithoutSaving(error.message);
                return;
            }
        }
    }

    // Simulations that are still being saved get their pictures afterwards
    if (!_saveSimRequestId.has_value() && !LocalLibraryController::get().isSaving()) {
        _programState = ProgramState::Finished;
    }
}

void MainLoopController::askForExitingWithoutSaving(std::string const& errorMessage)
{
    auto window = WindowController::get().getWindowData().window;
    glfwSetWindowShouldClose(window, GLFW_FALSE);
    if (glfwGetWindowAttrib(window, GLFW_VISIBLE) == 0) {
        WindowController::get().showWindow();  // It has been hidden by the console mode
    }
    GenericMessageDialog::get().yesNo("Exit", errorMessage + "\nDo you want to exit without saving?", [this] { _programState = ProgramState::Exiting; });
    _programState = ProgramState::OperatingMode;
}

namespace
{
    void drawCenteredImage(ImDrawList* drawList, TextureData const& texture, ImVec2 const& center, float imageScale, float alpha)
    {
        auto halfWidth = toFloat(texture.width) * imageScale / 2;
        auto halfHeight = toFloat(texture.height) * imageScale / 2;
        drawList->AddImage(
            texture.textureId,
            {center.x - halfWidth, center.y - halfHeight},
            {center.x + halfWidth, center.y + halfHeight},
            {0.0f, 0.0f},
            {1.0f, 1.0f},
            ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, alpha)));
    }
}

void MainLoopController::drawLoadingScreen()
{
    // Background color
    _RenderingFacade::get()->clearScreen({0, 0, 0.1f});

    auto& styleRep = StyleService::get();
    auto viewport = ImGui::GetMainViewport();
    auto center = viewport->GetCenter();
    auto bottom = viewport->Pos.y + viewport->Size.y;
    auto titleTop = bottom - scale(200);
    ImDrawList* drawList = ImGui::GetBackgroundDrawList();

    auto logoWidth = toFloat(_logoCore.width);
    auto logoHeight = toFloat(_logoCore.height);
    auto logoScale = std::min({scale(LogoScale), viewport->Size.x / logoWidth, std::max(0.0f, titleTop - viewport->Pos.y) / logoHeight});
    ImVec2 logoCenter(center.x, std::min(center.y + viewport->Size.y * LogoRelativeDownShift, titleTop - logoHeight * logoScale / 2));

    auto glowPulse = 0.5f + 0.5f * toFloat(std::sin(2.0 * std::numbers::pi * ImGui::GetTime() / LogoGlowPeriodInSeconds));
    drawCenteredImage(
        drawList, _logoGlow, logoCenter, logoScale * std::lerp(1.0f, LogoGlowMaxEnlargement, glowPulse), std::lerp(LogoGlowMinAlpha, 1.0f, glowPulse));
    drawCenteredImage(drawList, _logoCore, logoCenter, logoScale, 1.0f);

    ImColor textColor = Const::ProgramVersionTextColor;
    textColor.Value.w *= ImGui::GetStyle().Alpha;

    drawList->AddText(styleRep.getReefLargeFont(), scale(48.0f), {center.x - scale(175), titleTop}, textColor, "Artificial Life Environment");

    auto versionString = "Version " + Const::ProgramVersion;
    drawList->AddText(
        styleRep.getReefMediumFont(),
        scale(24.0f),
        {center.x - scale(toFloat(versionString.size()) * 3.4f), bottom - scale(140)},
        textColor,
        versionString.c_str());

    if (GlobalSettings::get().isDebugMode()) {
        drawList->AddText(styleRep.getReefMediumFont(), scale(24.0f), {center.x - scale(24.0f), bottom - scale(100)}, textColor, "DEBUG");
    }
}

void MainLoopController::decreaseAlphaForFadeOutLoadingScreen()
{
    auto now = std::chrono::steady_clock::now();
    auto millisecSinceActivation = std::chrono::duration_cast<std::chrono::milliseconds>(now - *_loadingFinishedTimepoint).count();
    millisecSinceActivation = std::min(FadeOutDuration, millisecSinceActivation);
    auto alphaFactor = 1.0f - toFloat(millisecSinceActivation) / FadeOutDuration;
    ImGui::GetStyle().Alpha = alphaFactor;
}

void MainLoopController::increaseAlphaForFadeInUI()
{
    auto now = std::chrono::steady_clock::now();
    auto millisecSinceActivation = std::chrono::duration_cast<std::chrono::milliseconds>(now - *_fadedOutTimepoint).count();
    millisecSinceActivation = std::min(FadeInDuration, millisecSinceActivation);
    auto alphaFactor = toFloat(millisecSinceActivation) / FadeInDuration;
    ImGui::GetStyle().Alpha = alphaFactor;
}

void MainLoopController::processMenubar()
{
    GenericMessageDialog::get().informationOnMemoryError(this, [this] { processMenubarIntern(); });
}

void MainLoopController::processMenubarIntern()
{
    auto& io = ImGui::GetIO();

    AlienGui::BeginMenuBar();
    AlienGui::MenuShutdownButton([&] { ExitDialog::get().open(); });
    ImGui::Dummy(ImVec2(scale(10.0f), 0.0f));

    AlienGui::BeginMenu(" " ICON_FA_GAMEPAD "  Simulation ", _simulationMenuOpened);
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("New").keyCtrl(true).key(ImGuiKey_N), [&] { NewSimulationDialog::get().open(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Open").keyCtrl(true).key(ImGuiKey_O), [&] { FileTransferController::get().onOpenSimulationDialog(); });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Save").keyCtrl(true).key(ImGuiKey_S), [&] { BrowserWindow::get().onSaveSimulation(); });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Save picture"), [&] { SavePictureDialog::get().open(); });
    AlienGui::MenuSeparator();
    auto running = _SimulationFacade::get()->isSimulationRunning();
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Run").key(ImGuiKey_Space).disabled(running).closeMenuWhenItemClicked(false), [&] {
        _SimulationFacade::get()->runSimulation();
        printOverlayMessage("Run");
    });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Pause").key(ImGuiKey_Space).disabled(!running).closeMenuWhenItemClicked(false), [&] {
        _SimulationFacade::get()->pauseSimulation();
        printOverlayMessage("Pause");
    });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_GLOBE "  Network ", _networkMenuOpened);
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Browser").keyAlt(true).key(ImGuiKey_B).closeMenuWhenItemClicked(false).selected(BrowserWindow::get().isOn()),
        [&] { BrowserWindow::get().setOn(!BrowserWindow::get().isOn()); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Login").keyAlt(true).key(ImGuiKey_L).disabled(NetworkService::get().isLoggedIn()), [&] {
        LoginDialog::get().open();
    });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Logout").closeMenuWhenItemClicked(false).disabled(!NetworkService::get().isLoggedIn()), [&] {
        NetworkService::get().logout();
        BrowserWindow::get().onRefresh();
    });
    // Uploading a simulation or a genome is saving it with the community as its target, which keeps its shortcut
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Upload simulation").keyAlt(true).key(ImGuiKey_D).disabled(!NetworkService::get().isLoggedIn()).shortcutOnly(true),
        [&] { SaveSimulationDialog::get().open(NetworkResourceType_Simulation, SaveTarget::Community); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Upload genome").keyAlt(true).key(ImGuiKey_Q).disabled(!NetworkService::get().isLoggedIn()).shortcutOnly(true),
        [&] { SaveSimulationDialog::get().open(NetworkResourceType_Genome, SaveTarget::Community); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Delete user").disabled(!NetworkService::get().isLoggedIn()), [&] { DeleteUserDialog::get().open(); });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_WINDOW_RESTORE "  Windows ", _windowMenuOpened);
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Temporal control")
            .keyAlt(true)
            .key(ImGuiKey_1)
            .selected(TemporalControlWindow::get().isOn())
            .closeMenuWhenItemClicked(false),
        [&] { TemporalControlWindow::get().setOn(!TemporalControlWindow::get().isOn()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Spatial control")
            .keyAlt(true)
            .key(ImGuiKey_2)
            .selected(SpatialControlWindow::get().isOn())
            .closeMenuWhenItemClicked(false),
        [&] { SpatialControlWindow::get().setOn(!SpatialControlWindow::get().isOn()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Statistics").keyAlt(true).key(ImGuiKey_3).selected(StatisticsWindow::get().isOn()).closeMenuWhenItemClicked(false),
        [&] { StatisticsWindow::get().setOn(!StatisticsWindow::get().isOn()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Simulation parameters")
            .keyAlt(true)
            .key(ImGuiKey_4)
            .selected(SimulationParametersMainWindow::get().isOn())
            .closeMenuWhenItemClicked(false),
        [&] { SimulationParametersMainWindow::get().setOn(!SimulationParametersMainWindow::get().isOn()); });
    if constexpr (!Const::IsWebApplication) {
        AlienGui::MenuItem(
            AlienGui::MenuItemParameters().name("MCP server").keyAlt(true).key(ImGuiKey_5).selected(McpWindow::get().isOn()).closeMenuWhenItemClicked(false),
            [&] { McpWindow::get().setOn(!McpWindow::get().isOn()); });
    }
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Log").keyAlt(true).key(ImGuiKey_6).selected(LogWindow::get().isOn()).closeMenuWhenItemClicked(false),
        [&] { LogWindow::get().setOn(!LogWindow::get().isOn()); });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_PEN_ALT "  Editor ", _editorMenuOpened);
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Genome editor")
            .keyAlt(true)
            .key(ImGuiKey_W)
            .selected(GenomeEditorWindow::get().isOn())
            .closeMenuWhenItemClicked(false),
        [&] { GenomeEditorWindow::get().setOn(!GenomeEditorWindow::get().isOn()); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Allow object editing")
            .keyAlt(true)
            .key(ImGuiKey_E)
            .selected(SimulationInteractionController::get().isEditMode())
            .closeMenuWhenItemClicked(false),
        [&] { SimulationInteractionController::get().setEditMode(!SimulationInteractionController::get().isEditMode()); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Inspect objects")
            .keyAlt(true)
            .key(ImGuiKey_N)
            .disabled(!SimulationInteractionController::get().isEditMode() || !InspectionController::get().isObjectInspectionPossible()),
        [&] { InspectionController::get().onInspectSelectedObjects(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Inspect genomes")
            .keyAlt(true)
            .key(ImGuiKey_F)
            .disabled(!SimulationInteractionController::get().isEditMode() || !InspectionController::get().isGenomeInspectionPossible()),
        [&] { InspectionController::get().onInspectSelectedGenomes(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Inspect creatures")
            .keyAlt(true)
            .key(ImGuiKey_P)
            .disabled(!SimulationInteractionController::get().isEditMode() || !InspectionController::get().isCreatureInspectionPossible()),
        [&] { InspectionController::get().onInspectSelectedCreatures(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Inspect spawning points")
            .keyAlt(true)
            .key(ImGuiKey_S)
            .disabled(!SimulationInteractionController::get().isEditMode() || !InspectionController::get().isSpawningPointInspectionPossible()),
        [&] { InspectionController::get().onInspectSelectedSpawningPoints(); });
    auto inspectionWindowsActive = InspectionController::get().areInspectionWindowsActive();
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Close inspections")
            .key(ImGuiKey_Escape)
            .disabled(!SimulationInteractionController::get().isEditMode() || !inspectionWindowsActive),
        [&] { InspectionController::get().onCloseAllInspectorWindows(); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Deselect")
            .key(ImGuiKey_Escape)
            .disabled(!SimulationInteractionController::get().isEditMode() || !EditorController::get().isDeselectingPossible() || inspectionWindowsActive),
        [&] { EditorController::get().onDeselect(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Copy")
            .keyCtrl(true)
            .key(ImGuiKey_C)
            .disabled(!SimulationInteractionController::get().isEditMode() || !EditorController::get().isCopyingPossible()),
        [&] { EditorController::get().onCopy(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Paste")
            .keyCtrl(true)
            .key(ImGuiKey_V)
            .disabled(!SimulationInteractionController::get().isEditMode() || !EditorController::get().isPastingPossible()),
        [&] { EditorController::get().onPaste(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Delete")
            .key(ImGuiKey_Delete)
            .disabled(!SimulationInteractionController::get().isEditMode() || !EditorController::get().isCopyingPossible()),
        [&] { EditorController::get().onDelete(); });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_EYE "  View ", _viewMenuOpened);
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Cell info overlay")
            .keyAlt(true)
            .key(ImGuiKey_O)
            .selected(SimulationView::get().isOverlayActive())
            .closeMenuWhenItemClicked(false),
        [&] { SimulationView::get().setOverlayActive(!SimulationView::get().isOverlayActive()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Message overlay")
            .keyAlt(true)
            .key(ImGuiKey_X)
            .selected(OverlayController::get().isOn())
            .closeMenuWhenItemClicked(false),
        [&] { OverlayController::get().setOn(!OverlayController::get().isOn()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Render UI").keyAlt(true).key(ImGuiKey_U).selected(UiController::get().isOn()).closeMenuWhenItemClicked(false),
        [&] { UiController::get().setOn(!UiController::get().isOn()); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters()
            .name("Render simulation")
            .keyAlt(true)
            .key(ImGuiKey_I)
            .selected(SimulationView::get().isRenderSimulation())
            .closeMenuWhenItemClicked(false),
        [&] { SimulationView::get().setRenderSimulation(!SimulationView::get().isRenderSimulation()); });
    if constexpr (!Const::IsWebApplication) {
        AlienGui::MenuSeparator();
        AlienGui::MenuItem(
            AlienGui::MenuItemParameters()
                .name("Console mode")
                .keyAlt(true)
                .key(ImGuiKey_C)
                .disabled(_programState != ProgramState::OperatingMode || RecorderController::get().isRecording()),
            [&] { ConsoleModeController::get().activate(); });
    }
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_TOOLS "  Tools ", _toolsMenuOpened);
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Mass operations").keyAlt(true).key(ImGuiKey_H), [&] { MassEditDialog::get().open(); });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Image converter").keyAlt(true).key(ImGuiKey_Y), [&] { ImageToPatternDialog::get().show(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Recorder").keyAlt(true).key(ImGuiKey_V).selected(RecorderWindow::get().isOn()).closeMenuWhenItemClicked(false),
        [&] { RecorderWindow::get().setOn(!RecorderWindow::get().isOn()); });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_COG "  Settings ", _settingsMenuOpened, false);
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Save on exit").selected(_saveOnExit).closeMenuWhenItemClicked(false), [&] { _saveOnExit = !_saveOnExit; });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Dark mode").selected(StyleService::get().isDarkMode()).closeMenuWhenItemClicked(false), [&] {
        StyleService::get().setDarkMode(!StyleService::get().isDarkMode());
    });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Display settings"), [&] { DisplaySettingsDialog::get().open(); });
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Network settings"), [&] { NetworkSettingsDialog::get().open(); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Debug mode").selected(GlobalSettings::get().isDebugMode()).closeMenuWhenItemClicked(false), [&] {
        _SimulationFacade::get()->setDebugMode(!GlobalSettings::get().isDebugMode());
    });
    AlienGui::EndMenu();

    AlienGui::BeginMenu(" " ICON_FA_LIFE_RING "  Help ", _helpMenuOpened);
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("About"), [&] { AboutDialog::get().open(); });
    AlienGui::MenuItem(
        AlienGui::MenuItemParameters().name("Documentation").key(ImGuiKey_F1).selected(DocumentationWindow::get().isOn()).closeMenuWhenItemClicked(false),
        [&] { DocumentationWindow::get().setOn(!DocumentationWindow::get().isOn()); });
    AlienGui::MenuSeparator();
    AlienGui::MenuItem(AlienGui::MenuItemParameters().name("Privacy policy"), [&] { WebLinkHelper::openInBrowser(Const::PrivacyPolicyURL); });
    AlienGui::EndMenu();
    _menuBarInfoWidget->process();
    AlienGui::EndMenuBar();

    // Further hotkeys
    if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_F7)) {
            if (WindowController::get().isDesktopMode()) {
                WindowController::get().setWindowedMode();
            } else {
                WindowController::get().setDesktopMode();
            }
        }
    }
}

void MainLoopController::pushGlobalStyle()
{
    ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, Const::SliderBarWidth);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, Const::WindowsRounding);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, (ImVec4)Const::HeaderHoveredColor);
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, (ImVec4)Const::HeaderActiveColor);
    ImGui::PushStyleColor(ImGuiCol_Header, (ImVec4)Const::HeaderColor);
}

void MainLoopController::popGlobalStyle()
{
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(2);
}
