#include "SimulationParametersUpdateService.cuh"

#include <vector>

#include <Data/SimulationParameters.h>
#include <Data/SpaceCalculator.h>

#include <Engine/Interface/SimulationParameterChanges.h>

#include <Engine/Impl/Kernels/Base.cuh>
#include <Engine/Impl/Kernels/SimulationData.cuh>

SimulationParameters SimulationParametersUpdateService::integrateChanges(
    SimulationParameters const& currentParameters,
    SimulationParameters const& changedParameters,
    SimulationParametersUpdateConfig const& updateConfig) const
{
    return SimulationParameterChanges::integrate(currentParameters, changedParameters, updateConfig);
}

bool SimulationParametersUpdateService::updateSimulationParametersAfterTimestep(
    SettingsForSimulation& settings,
    SimulationData const& simulationData,
    uint64_t timestep)
{
    auto result = false;

    auto const& worldSizeX = settings.worldSizeX;
    auto const& worldSizeY = settings.worldSizeY;
    SpaceCalculator space({worldSizeX, worldSizeY});
    for (int i = 0; i < settings.simulationParameters.numSources; ++i) {
        auto& sourcePos = settings.simulationParameters.sourcePosition.sourceValues[i];
        auto& sourceVel = settings.simulationParameters.sourceVelocity.sourceValues[i];
        if (abs(sourceVel.x) > NEAR_ZERO) {
            sourcePos.x += sourceVel.x * settings.simulationParameters.timestepSize.value;
            result = true;
        }
        if (abs(sourceVel.y) > NEAR_ZERO) {
            sourcePos.y += sourceVel.y * settings.simulationParameters.timestepSize.value;
            result = true;
        }
        auto correctedPosition = space.getCorrectedPosition(sourcePos);
        sourcePos = correctedPosition;
    }
    for (int i = 0; i < settings.simulationParameters.numLayers; ++i) {
        auto& layerPosition = settings.simulationParameters.layerPosition.layerValues[i];
        auto& layerVelocity = settings.simulationParameters.layerVelocity.layerValues[i];
        if (abs(layerVelocity.x) > NEAR_ZERO) {
            layerPosition.x += layerVelocity.x * settings.simulationParameters.timestepSize.value;
            result = true;
        }
        if (abs(layerVelocity.y) > NEAR_ZERO) {
            layerPosition.y += layerVelocity.y * settings.simulationParameters.timestepSize.value;
            result = true;
        }
        layerPosition = space.getCorrectedPosition(layerPosition);
    }

    auto externalEnergyPresent = settings.simulationParameters.externalEnergy.value > 0;
    for (int i = 0; i < MAX_COLORS; ++i) {
        externalEnergyPresent |= settings.simulationParameters.externalEnergyBackflowFactor.value[i] > 0;
    }
    if (externalEnergyPresent) {
        double temp;
        CHECK_FOR_DEVICE_ERRORS(cudaMemcpy(&temp, simulationData.externalEnergy, sizeof(double), cudaMemcpyDeviceToHost));
        settings.simulationParameters.externalEnergy.value = toFloat(temp);
        result = true;
    }

    return result;
}
