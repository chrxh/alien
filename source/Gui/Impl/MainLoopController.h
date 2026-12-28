#pragma once

#include <chrono>
#include <optional>

#include <Base/Singleton.h>

#include <Data/Descs.h>

#include <Engine/Interface/Definitions.h>

#include <Network/NetworkResourceRawTO.h>

#include <Persister/Interface/Definitions.h>
#include <Persister/Interface/PersisterRequestId.h>

#include <Rendering/Interface/TextureData.h>

#include "Definitions.h"

class MainLoopController
{
    MAKE_SINGLETON(MainLoopController);

public:
    void setup();
    void process();
    void shutdown();

    void scheduleClosing();
    bool shouldClose() const;
    bool isSaveOnExit() const;
    bool isOperatingMode() const;

private:
    void processFirstTick();
    void processLoadingScreen();
    void processFadeOutLoadingScreen();
    void processFadeInUI();
    void processOperatingMode();
    void processScheduleExit();
    void processExiting();
    void askForExitingWithoutSaving(std::string const& errorMessage);

    void scheduleReadingAutosave();
    void scheduleSearchingStartupSimulation();
    void scheduleDownloadingStartupSimulation(NetworkResourceRawTO const& resourceTO);
    void setupSimulation(SimulationDesc const& simulationDesc);
    void setupEmptySimulation();
    void finishSimulationLoading(SimulationDesc const& simulationDesc);

    void drawLoadingScreen();
    void decreaseAlphaForFadeOutLoadingScreen();
    void increaseAlphaForFadeInUI();
    void processMenubar();
    void processMenubarIntern();

    void pushGlobalStyle();
    void popGlobalStyle();

    enum class ProgramState
    {
        FirstTick,
        LoadingScreen,
        FadeOutLoadingScreen,
        FadeInUI,
        OperatingMode,
        ScheduleExit,
        Exiting,
        Finished
    };
    ProgramState _programState = ProgramState::FirstTick;
    bool _saveOnExit = true;

    TaskProcessor _autosaveProcessor;
    TaskProcessor _searchProcessor;
    TaskProcessor _downloadProcessor;
    std::optional<PersisterRequestId> _saveSimRequestId;
    bool _simulationLoaded = false;
    std::string _loadedSimulationName;
    std::string _loadingErrorMessage;

    MenuBarInfoWidget _menuBarInfoWidget;

    TextureData _logoCore;
    TextureData _logoGlow;
    std::optional<std::chrono::steady_clock::time_point> _loadingFinishedTimepoint;
    std::optional<std::chrono::steady_clock::time_point> _fadedOutTimepoint;

    bool _simulationMenuOpened = false;
    bool _networkMenuOpened = false;
    bool _windowMenuOpened = false;
    bool _settingsMenuOpened = false;
    bool _viewMenuOpened = false;
    bool _editorMenuOpened = false;
    bool _toolsMenuOpened = false;
    bool _helpMenuOpened = false;
};
