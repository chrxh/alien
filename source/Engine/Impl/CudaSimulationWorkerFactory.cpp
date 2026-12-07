#include <memory>

#include <Engine/Interface/SimulationWorker.h>

#include "EngineWorker.h"

std::unique_ptr<SimulationWorker> createSimulationWorker()
{
    return std::make_unique<EngineWorker>();
}
