#pragma once

#include <Data/SimulationParameters.h>

#include "SimulationParametersUpdateConfig.h"

class SimulationParameterChanges
{
public:
    static SimulationParameters
    integrate(SimulationParameters const& currentParameters, SimulationParameters const& changedParameters, SimulationParametersUpdateConfig updateConfig);
};
