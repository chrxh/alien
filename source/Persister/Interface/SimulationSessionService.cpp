#include "SimulationSessionService.h"

#include <Base/AlienExceptions.h>
#include <Base/ExceptionHelper.h>
#include <Base/ExitScopeGuard.h>
#include <Base/LoggingService.h>
#include <Base/StringHelper.h>

#include <Data/DescEditService.h>
#include <Data/SimulationParameters.h>

#include <Engine/Interface/SimulationFacade.h>
#include <Engine/Interface/TemporalControlService.h>

#include "PersisterFacade.h"

namespace
{
    auto constexpr ProjectNameSize = sizeof(Char64) / sizeof(char);

    SimulationDesc getCurrentSimulationWithoutContent()
    {
        return SimulationDesc()
            .timestep(_SimulationFacade::get()->getCurrentTimestep())
            .realTime(_SimulationFacade::get()->getRealTime())
            .worldSize(_SimulationFacade::get()->getWorldSize())
            .simulationParameters(_SimulationFacade::get()->getSimulationParameters())
            .statistics(_SimulationFacade::get()->getStatisticsHistory().getCopiedData());
    }

    void setupSimulation(SimulationDesc const& simulation)
    {
        _SimulationFacade::get()->newSimulation(simulation._timestep, simulation._worldSize, simulation._simulationParameters);
        _SimulationFacade::get()->setRealTime(simulation._realTime);
        _SimulationFacade::get()->setSimulationData(simulation._mainData);
        _SimulationFacade::get()->setStatisticsHistory(simulation._statistics);
    }

    // ALIEN cannot continue without any simulation, which is why a lack of memory is fatal here
    void setupFallback(std::function<void()> const& setupFunc)
    {
        _SimulationFacade::get()->closeSimulation();
        if (auto memoryError = ExceptionHelper::catchMemoryError(setupFunc)) {
            throw AlienException(*memoryError);
        }
    }
}

void SimulationSessionService::createSimulation(NewSimulationParameters const& parameters)
{
    SimulationParameters simulationParameters;
    if (parameters._adoptSimulationParameters) {
        simulationParameters = _SimulationFacade::get()->getSimulationParameters();
    }
    StringHelper::copy(simulationParameters.projectName.value, ProjectNameSize, parameters._projectName);
    simulationParameters.externalEnergy.value = parameters._externalEnergy;

    // The memory that suffices for the current world also suffices for a new one that is not larger
    auto origSimulation = getCurrentSimulationWithoutContent();
    if (toDouble(parameters._worldSize.x) * parameters._worldSize.y > toDouble(origSimulation._worldSize.x) * origSimulation._worldSize.y) {
        if (ExceptionHelper::catchMemoryError([&] { origSimulation.mainData(_SimulationFacade::get()->getSimulationData()); })) {
            log(Priority::Important, "The content of the current simulation cannot be backed up.");
        }
    }

    replaceSimulation(origSimulation, [&] { _SimulationFacade::get()->newSimulation(0, parameters._worldSize, simulationParameters); });
    TemporalControlService::get().createFlashback();
}

std::optional<std::string> SimulationSessionService::loadSimulation(SimulationDesc simulation)
{
    auto origWorldSize = _SimulationFacade::get()->getWorldSize();
    std::optional<std::string> errorMessage;
    replaceSimulationIntern([&] {
        try {
            errorMessage = ExceptionHelper::catchMemoryError([&] { setupSimulation(simulation); });
        } catch (std::exception const& exception) {
            errorMessage = exception.what();
        } catch (...) {
            errorMessage = "Failed to load simulation.";
        }

        if (errorMessage) {
            errorMessage = "The simulation could not be loaded.\nAn empty simulation has been created.\n" + *errorMessage;

            // The memory may not suffice for the size of the new world
            setupFallback([&] { _SimulationFacade::get()->newSimulation(simulation._timestep, origWorldSize, simulation._simulationParameters); });
        }
    });

    if (errorMessage) {
        TemporalControlService::get().createFlashback();
    } else {
        TemporalControlService::get().createFlashback(std::move(simulation._mainData));
    }
    return errorMessage;
}

void SimulationSessionService::resizeWorld(IntVector2D const& worldSize, bool scaleContent)
{
    auto origSimulation = getCurrentSimulationWithoutContent();
    origSimulation.mainData(_SimulationFacade::get()->getSimulationData());

    std::optional<ContentDesc> scaledContent;
    if (scaleContent) {
        scaledContent = origSimulation._mainData;
        DescEditService::get().scaleContent(*scaledContent, origSimulation._worldSize, worldSize);
    }
    auto& newContent = scaledContent ? *scaledContent : origSimulation._mainData;

    replaceSimulation(origSimulation, [&] {
        _SimulationFacade::get()->newSimulation(origSimulation._timestep, worldSize, origSimulation._simulationParameters);
        _SimulationFacade::get()->setRealTime(origSimulation._realTime);
        _SimulationFacade::get()->setSimulationData(newContent);
        _SimulationFacade::get()->setStatisticsHistory(origSimulation._statistics);
    });
    TemporalControlService::get().createFlashback(std::move(newContent));
}

void SimulationSessionService::replaceSimulation(SimulationDesc const& origSimulation, std::function<void()> const& setupFunc)
{
    replaceSimulationIntern([&] {
        try {
            setupFunc();
        } catch (...) {
            setupFallback([&] { setupSimulation(origSimulation); });
            throw;
        }
    });
}

void SimulationSessionService::replaceSimulationIntern(std::function<void()> const& setupFunc)
{
    _PersisterFacade::get()->shutdown();
    ExitScopeGuard restartPersister([] { _PersisterFacade::get()->restart(); });

    _SimulationFacade::get()->closeSimulation();
    setupFunc();
}
