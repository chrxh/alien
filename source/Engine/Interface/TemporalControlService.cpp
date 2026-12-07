#include "TemporalControlService.h"

#include <Data/ContentSource.h>

#include <cmath>
#include <ranges>

#include <Base/Definitions.h>

#include "SimulationFacade.h"

void TemporalControlService::calcSingleTimestep()
{
    clearPreviousTimestepsOfOtherSessions();
    _previousTimesteps.emplace_back(createSnapshot());
    std::uint64_t bytes = 0;
    for (auto const& snapshot : _previousTimesteps)
    {
        bytes += snapshot.data->getSize();
    }
    while (_previousTimesteps.size() > MaxNumPreviousTimesteps || bytes > MAX_UNDO_DISK_BYTES)
    {
        bytes -= _previousTimesteps.front().data->getSize();
        _previousTimesteps.pop_front();
    }
    _SimulationFacade::get()->calcTimesteps(1);
}

bool TemporalControlService::hasPreviousTimestep()
{
    clearPreviousTimestepsOfOtherSessions();
    return !_previousTimesteps.empty();
}

void TemporalControlService::restorePreviousTimestep()
{
    if (!hasPreviousTimestep()) {
        return;
    }
    applySnapshot(_previousTimesteps.back());
    _previousTimesteps.pop_back();
}

int TemporalControlService::getNumPreviousTimesteps()
{
    clearPreviousTimestepsOfOtherSessions();
    return toInt(_previousTimesteps.size());
}

void TemporalControlService::clearPreviousTimesteps()
{
    _previousTimesteps.clear();
}

void TemporalControlService::createFlashback()
{
    _flashback = createSnapshot();
}

void TemporalControlService::createFlashback(ContentDesc const& simulationData)
{
    _flashback = createSnapshot(simulationData);
}

void TemporalControlService::clearSnapshots()
{
    _flashback.reset();
    _previousTimesteps.clear();
}

bool TemporalControlService::hasFlashback() const
{
    return _flashback.has_value();
}

void TemporalControlService::restoreFlashback()
{
    if (!_flashback) {
        return;
    }
    applySnapshot(*_flashback);
    _SimulationFacade::get()->removeSelection();
    _previousTimesteps.clear();
}

TemporalControlService::Snapshot TemporalControlService::createSnapshot() const
{
    auto facade = _SimulationFacade::get();
    Snapshot result;
    auto running = facade->isSimulationRunning();
    if (running)
    {
        facade->pauseSimulation();
    }
    try
    {
        result.timestep = facade->getCurrentTimestep();
        result.realTime = facade->getRealTime();
        result.parameters = facade->getSimulationParameters();
        facade->readContentSource([&](ContentSource const& data)
        {
            result.data = ContentSnapshot::create(data);
        });
    }
    catch (...)
    {
        if (running)
        {
            facade->runSimulation();
        }
        throw;
    }
    if (running)
    {
        facade->runSimulation();
    }
    return result;
}

TemporalControlService::Snapshot TemporalControlService::createSnapshot(ContentDesc const& simulationData) const
{
    Snapshot result;
    result.timestep = _SimulationFacade::get()->getCurrentTimestep();
    result.realTime = _SimulationFacade::get()->getRealTime();
    result.data = ContentSnapshot::create(simulationData);
    result.parameters = _SimulationFacade::get()->getSimulationParameters();
    return result;
}

void TemporalControlService::applySnapshot(Snapshot const& snapshot) const
{
    auto facade = _SimulationFacade::get();
    auto simRunning = facade->isSimulationRunning();
    if (simRunning)
    {
        facade->pauseSimulation();
    }
    std::shared_ptr<ContentSource> content;
    try
    {
        content = snapshot.data->readSource();
    }
    catch (...)
    {
        if (simRunning)
        {
            facade->runSimulation();
        }
        throw;
    }
    auto parameters = facade->getSimulationParameters();
    auto const& origParameters = snapshot.parameters;

    if (origParameters.numLayers == parameters.numLayers) {
        for (auto i : std::views::iota(0, parameters.numLayers)) {
            restorePosition(
                parameters.layerPosition.layerValues[i],
                parameters.layerVelocity.layerValues[i],
                origParameters.layerPosition.layerValues[i],
                origParameters.layerVelocity.layerValues[i]);
        }
    }

    if (origParameters.numSources == parameters.numSources) {
        for (auto i : std::views::iota(0, parameters.numSources)) {
            restorePosition(
                parameters.sourcePosition.sourceValues[i],
                parameters.sourceVelocity.sourceValues[i],
                origParameters.sourcePosition.sourceValues[i],
                origParameters.sourceVelocity.sourceValues[i]);
        }
    }

    parameters.externalEnergy = origParameters.externalEnergy;
    try
    {
        facade->setContentSource(*content);
        facade->setSimulationParameters(parameters);
        facade->setCurrentTimestep(snapshot.timestep);
        facade->setRealTime(snapshot.realTime);
    }
    catch (...)
    {
        if (simRunning)
        {
            facade->runSimulation();
        }
        throw;
    }
    if (simRunning) {
        _SimulationFacade::get()->runSimulation();
    }
}

void TemporalControlService::restorePosition(
    RealVector2D& position,
    RealVector2D const& velocity,
    RealVector2D const& origPosition,
    RealVector2D const& origVelocity) const
{
    if (std::abs(velocity.x) > NEAR_ZERO || std::abs(velocity.y) > NEAR_ZERO || std::abs(origVelocity.x) > NEAR_ZERO || std::abs(origVelocity.y) > NEAR_ZERO) {
        position = origPosition;
    }
}

void TemporalControlService::clearPreviousTimestepsOfOtherSessions()
{
    auto sessionId = _SimulationFacade::get()->getSessionId();
    if (_sessionId != sessionId) {
        _previousTimesteps.clear();
    }
    _sessionId = sessionId;
}
