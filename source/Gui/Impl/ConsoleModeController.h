#pragma once

#include <chrono>
#include <optional>
#include <string>

#include <Base/Singleton.h>

#include <ConsoleUi/ConsoleLiveOutput.h>
#include <ConsoleUi/ConsoleSimulationPanel.h>

#include <McpTools/Interface/McpCommandLogEntry.h>

#include "Definitions.h"

class ConsoleModeController
{
    MAKE_SINGLETON(ConsoleModeController);

public:
    void activate();
    bool isActive() const;

    void process();  // Must not be called within an ImGui frame.

    void onSpeedLimitChanged();
    void onSimulationSaved(std::string const& filename);
    void onError(std::string const& message);
    void onMcpCommandExecuted(McpCommandLogEntry const& entry);

private:
    void quit();
    void leaveConsoleMode();
    void deactivate();
    void printStatusLine();

    struct StateBeforeActivation
    {
        bool syncSimulationWithRendering = false;
        std::optional<int> tpsRestriction;
    };

    bool _active = false;
    StateBeforeActivation _stateBeforeActivation;
    std::optional<std::chrono::steady_clock::time_point> _lastPrintTimepoint;
    ConsoleLiveOutput _liveOutput;
    ConsoleSimulationStatus _status;
};
