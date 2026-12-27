#pragma once

#include <functional>
#include <optional>
#include <string>

#include <Base/Definitions.h>
#include <Base/Macros.h>
#include <Base/Singleton.h>

#include <Data/Descs.h>

class SimulationSessionService
{
    MAKE_SINGLETON(SimulationSessionService);

public:
    struct NewSimulationParameters
    {
        MEMBER(NewSimulationParameters, std::string, projectName, "");
        MEMBER(NewSimulationParameters, IntVector2D, worldSize, IntVector2D());
        MEMBER(NewSimulationParameters, float, externalEnergy, 0.0f);
        MEMBER(NewSimulationParameters, bool, adoptSimulationParameters, true);
    };
    void createSimulation(NewSimulationParameters const& parameters);
    std::optional<std::string> loadSimulation(SimulationDesc simulation);
    void resizeWorld(IntVector2D const& worldSize, bool scaleContent);

private:
    // If the setup fails, the original simulation is restored
    void replaceSimulation(SimulationDesc const& origSimulation, std::function<void()> const& setupFunc);

    void replaceSimulationIntern(std::function<void()> const& setupFunc);
};
