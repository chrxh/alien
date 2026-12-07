#include "PreviewSimulationSettings.h"

#include <Data/EngineConstants.h>

SettingsForSimulation createPreviewSimulationSettings()
{
    SettingsForSimulation result{};
    result.worldSizeX = PREVIEW_WIDTH;
    result.worldSizeY = PREVIEW_HEIGHT;
    result.kernelLaunchSettings.numBlocks = 16;
    result.simulationParameters.friction.baseValue = 0.01f;
    result.simulationParameters.maxVelocity.value = 0.02f;
    for (int i = 0; i < MAX_COLORS; ++i)
    {
        result.simulationParameters.radiationType1_strength.baseValue[i] = 0;
        result.simulationParameters.radiationType2_strength.value[i] = 0;
    }
    return result;
}
