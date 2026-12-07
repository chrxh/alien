#include "SimulationParameterChanges.h"

#include <algorithm>
#include <stdexcept>

SimulationParameters SimulationParameterChanges::integrate(
    SimulationParameters const& currentParameters,
    SimulationParameters const& changedParameters,
    SimulationParametersUpdateConfig updateConfig)
{
    for (auto parameters : {&currentParameters, &changedParameters})
    {
        if (parameters->numLayers < 0 || parameters->numLayers > MAX_LAYERS || parameters->numSources < 0 || parameters->numSources > MAX_SOURCES)
        {
            throw std::invalid_argument("Invalid simulation parameter layer/source count");
        }
    }
    auto result = changedParameters;
    if (updateConfig == SimulationParametersUpdateConfig::AllExceptChangingPositions)
    {
        for (int i = 0; i < std::min(currentParameters.numLayers, changedParameters.numLayers); ++i)
        {
            if (currentParameters.layerVelocity.layerValues[i].x != 0)
            {
                result.layerPosition.layerValues[i].x = currentParameters.layerPosition.layerValues[i].x;
            }
            if (currentParameters.layerVelocity.layerValues[i].y != 0)
            {
                result.layerPosition.layerValues[i].y = currentParameters.layerPosition.layerValues[i].y;
            }
        }
        for (int i = 0; i < std::min(currentParameters.numSources, changedParameters.numSources); ++i)
        {
            if (currentParameters.sourceVelocity.sourceValues[i].x != 0)
            {
                result.sourcePosition.sourceValues[i].x = currentParameters.sourcePosition.sourceValues[i].x;
            }
            if (currentParameters.sourceVelocity.sourceValues[i].y != 0)
            {
                result.sourcePosition.sourceValues[i].y = currentParameters.sourcePosition.sourceValues[i].y;
            }
        }
    }
    return result;
}
