#include "EngineWorker.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <thread>
#include <utility>

#include <Base/ExitScopeGuard.h>
#include <Base/GlobalSettings.h>
#include <Base/KernelProfiler.h>
#include <Base/KernelTracer.h>
#include <Base/Resources.h>

#include <Base/Ids.h>
#include <Base/NumberGenerator.h>

#include <Data/DescEditService.h>

#include <Engine/Interface/GeometryBuffers.h>

#include <Engine/Impl/Kernels/TOProvider.cuh>
#include <Engine/Impl/Kernels/TOs.cuh>

#include "DescConverterService.h"
#include "KernelCompilationHelper.h"

#include "SimulationCudaFacade.cuh"

namespace
{
    std::chrono::milliseconds const FrameTimeout(500);
    std::chrono::milliseconds const MaxDurationForNewTimesteps(12);
}

void EngineWorker::newSimulation(uint64_t timestep, SettingsForSimulation const& settings)
{
    _accessState = 0;
    _settings = settings;
    _exceptionData.memoryException.reset();
    _collectionTOProvider = std::make_shared<_TOProvider>();
    _simulationCudaFacade = std::make_shared<_SimulationCudaFacade>(timestep, settings);
}

void EngineWorker::clear()
{
    EngineWorkerGuard access(this);
    return _simulationCudaFacade->clear();
}

std::string EngineWorker::getGpuName() const
{
    return _SimulationCudaFacade::checkAndReturnGpuInfo().gpuModelName;
}

GpuUuid EngineWorker::getGpuUuid() const
{
    return _SimulationCudaFacade::checkAndReturnGpuInfo().gpuUuid;
}

bool EngineWorker::isGpuSlow() const
{
    return _SimulationCudaFacade::isGpuSlow();
}

bool EngineWorker::isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const
{
    return _SimulationCudaFacade::isRenderingInteropWorking(geometryBuffers);
}

void EngineWorker::tryCopyBuffersFromCudaToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request)
{
    if (areFramesDelayedByTimesteps()) {
        waitForNewTimesteps();
    }
    auto access = std::make_optional<EngineWorkerGuard>(this, FrameTimeout);
    if (access->isTimeout()) {
        return;
    }
    pauseIfMemoryIsExhausted([&] { _simulationCudaFacade->checkAndProcessSimulationParameterChanges(); });
    auto pendingGeometry = _simulationCudaFacade->startGeometryExtraction(geometryBuffers, request);
    syncSimulationWithRenderingIfDesired();

    // The simulation continues while the numbers of the extracted objects are on their way
    if (geometryBuffers->isMemoryShareable() && !areFramesDelayedByTimesteps()) {
        access.reset();
    }
    while (!_simulationCudaFacade->finishGeometryExtraction(geometryBuffers, request, *pendingGeometry)) {
        if (!access) {
            access.emplace(this);
        }
        pendingGeometry = _simulationCudaFacade->startGeometryExtraction(geometryBuffers, request);
    }
}

bool EngineWorker::isSyncSimulationWithRendering() const
{
    return _syncSimulationWithRendering;
}

void EngineWorker::setSyncSimulationWithRendering(bool value)
{
    _syncSimulationWithRendering = value;
}

int EngineWorker::getSyncSimulationWithRenderingRatio() const
{
    return _syncSimulationWithRenderingRatio;
}

void EngineWorker::setSyncSimulationWithRenderingRatio(int value)
{
    _syncSimulationWithRenderingRatio = value;
}

ContentDesc EngineWorker::getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight)
{
    TOs dataTO;
    {
        EngineWorkerGuard access(this);

        dataTO = _simulationCudaFacade->getSimulationData({rectUpperLeft.x, rectUpperLeft.y}, int2{rectLowerRight.x, rectLowerRight.y});
    }
    ExitScopeGuard guard([&dataTO]() { _TOProvider::destroyUnmanagedDataTO(dataTO); });

    return DescConverterService::get().convertTOtoDescription(dataTO);
}

ContentDesc EngineWorker::getSelectedSimulationData(bool includeClusters)
{
    EngineWorkerGuard access(this);

    auto dataTO = _simulationCudaFacade->getSelectedSimulationData(includeClusters);

    return DescConverterService::get().convertTOtoDescription(dataTO);
}

ContentDesc EngineWorker::getInspectedSimulationData(std::vector<uint64_t> objectsIds)
{
    EngineWorkerGuard access(this);

    auto dataTO = _simulationCudaFacade->getInspectedSimulationData(objectsIds);

    return DescConverterService::get().convertTOtoDescription(dataTO);
}

StatisticsHistory const& EngineWorker::getStatisticsHistory() const
{
    return _simulationCudaFacade->getStatisticsHistory();
}

void EngineWorker::setStatisticsHistory(StatisticsHistoryData const& data)
{
    _simulationCudaFacade->setStatisticsHistory(data);
}

StatisticsEntry EngineWorker::getStatisticsEntry() const
{
    return _simulationCudaFacade->getStatisticsEntry();
}

void EngineWorker::addAndSelectSimulationData(ContentDesc&& dataToUpdate)
{
    EngineWorkerGuard access(this);

    auto maxIds = _simulationCudaFacade->getMaxIds();
    NumberGenerator::get().adaptMaxIds(maxIds);

    dataToUpdate.assignNewEntityIds();

    auto dataTO = DescConverterService::get().convertDescriptionToTO(dataToUpdate);

    _simulationCudaFacade->addAndSelectSimulationData(dataTO);
}

void EngineWorker::replaceSelectedObjects(ContentDesc&& newData)
{
    EngineWorkerGuard access(this);

    auto maxIds = _simulationCudaFacade->getMaxIds();
    NumberGenerator::get().adaptMaxIds(maxIds);

    newData.assignNewEntityIds();

    auto dataTO = DescConverterService::get().convertDescriptionToTO(newData);

    _simulationCudaFacade->replaceSelectedObjects(dataTO);
}

void EngineWorker::setSimulationData(ContentDesc const& dataToUpdate)
{
    if (!dataToUpdate.hasUniqueIds()) {
        throw AlienException("Object ids are not unique.");
    }

    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(dataToUpdate);

    _simulationCudaFacade->setSimulationData(dataTO);
}

void EngineWorker::removeSelectedObjects(bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->removeSelectedObjects(includeClusters);
}

void EngineWorker::relaxSelectedObjects(bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->relaxSelectedObjects(includeClusters);
}

void EngineWorker::uniformVelocitiesForSelectedObjects(bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->uniformVelocitiesForSelectedObjects(includeClusters);
}

void EngineWorker::makeSticky(bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->makeSticky(includeClusters);
}

void EngineWorker::removeStickiness(bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->removeStickiness(includeClusters);
}

void EngineWorker::setStatic(bool value, bool includeClusters)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->setStatic(value, includeClusters);
}

void EngineWorker::changeCell(ExtendedObjectDesc const& changedCell)
{
    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(changedCell);

    _simulationCudaFacade->changeInspectedSimulationData(dataTO);
}

void EngineWorker::changeParticle(EnergyDesc const& changedParticle)
{
    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(changedParticle);

    _simulationCudaFacade->changeInspectedSimulationData(dataTO);
}

void EngineWorker::changeSpawningPoint(SpawningPointDesc const& changedSpawningPoint)
{
    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(changedSpawningPoint);

    _simulationCudaFacade->changeInspectedSimulationData(dataTO);
}

int EngineWorker::injectGenomeToSelectedCreatures(GenomeDesc const& genome)
{
    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(genome);

    return _simulationCudaFacade->injectGenomeToSelectedCreatures(dataTO);
}

void EngineWorker::calcTimesteps(uint64_t timesteps)
{
    if (!isReadyForTimesteps()) {
        return;
    }
    EngineWorkerGuard access(this);

    pauseIfMemoryIsExhausted([&] { _simulationCudaFacade->calcTimesteps(timesteps, true); });
    measureTPS(timesteps);
}

void EngineWorker::applyCataclysm(int power)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->applyCataclysm(power);
}

void EngineWorker::beginShutdown()
{
    _isShutdown.store(true);
}

void EngineWorker::endShutdown()
{
    _isSimulationRunning = false;
    _isShutdown = false;
    _simulationCudaFacade.reset();
}

int EngineWorker::getTpsRestriction() const
{
    auto result = _tpsRestriction.load();
    return result;
}

void EngineWorker::setTpsRestriction(int value)
{
    _tpsRestriction.store(value);
}

float EngineWorker::getTps() const
{
    return _tps.load();
}

uint64_t EngineWorker::getCurrentTimestep() const
{
    if (_simulationCudaFacade == nullptr) {
        return 0ull;
    }
    return _simulationCudaFacade->getCurrentTimestep();
}

void EngineWorker::setCurrentTimestep(uint64_t value)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->setCurrentTimestep(value);
}

SimulationParameters EngineWorker::getSimulationParameters() const
{
    return _simulationCudaFacade->getSimulationParameters();
}

void EngineWorker::setSimulationParameters(SimulationParameters const& parameters, SimulationParametersUpdateConfig const& updateConfig)
{
    _simulationCudaFacade->setSimulationParameters(parameters, updateConfig);
}

void EngineWorker::setDebugMode(bool value)
{
    EngineWorkerGuard access(this);

    GlobalSettings::get().setDebugMode(value);
    if (value) {
        KernelProfiler::get().init(Const::ProfileFilename);
        KernelTracer::get().init(Const::TraceFilename);
    } else {
        KernelProfiler::get().close();
        KernelTracer::get().close();
    }
}

void EngineWorker::applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius)
{
    std::unique_lock<std::mutex> uniqueLock(_mutexForAsyncJobs);
    _applyForceJobs.emplace_back(ApplyForceJob{start, end, force, radius});
}

void EngineWorker::switchSelection(RealVector2D const& pos, float radius)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->switchSelection(PointSelectionData{{pos.x, pos.y}, radius});
}

void EngineWorker::swapSelection(RealVector2D const& pos, float radius)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->swapSelection(PointSelectionData{{pos.x, pos.y}, radius});
}

SelectionShallowData EngineWorker::getSelectionShallowData()
{
    EngineWorkerGuard access(this);
    return _simulationCudaFacade->getSelectionShallowData();
}

void EngineWorker::setSelection(RealVector2D const& startPos, RealVector2D const& endPos)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->setSelection(AreaSelectionData{{startPos.x, startPos.y}, {endPos.x, endPos.y}});
}

void EngineWorker::removeSelection()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->removeSelection();
}

void EngineWorker::updateSelection()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->updateSelection();
}

void EngineWorker::shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->shallowUpdateSelectedObjects(updateData);
}

void EngineWorker::colorSelectedObjects(unsigned char color, bool includeClusters)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->colorSelectedObjects(color, includeClusters);
}

void EngineWorker::reconnectSelectedObjects()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->reconnectSelectedObjects();
}

void EngineWorker::glueSelectedObjects(bool includeClusters)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->glueSelectedObjects(includeClusters);
}

void EngineWorker::cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->cutConnections({start.x, start.y}, {end.x, end.y}, onlySelected, includeClusters);
}

void EngineWorker::setDetached(bool value)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->setDetached(value);
}

void EngineWorker::runThreadLoop()
{
    try {
        _SimulationCudaFacade::selectDeviceForCurrentThread();

        std::mutex mutexForLoop;
        std::unique_lock<std::mutex> lockForLoop(mutexForLoop);

        while (!_isShutdown.load()) {

            auto isWaitingForTimesteps = false;
            if (!_syncSimulationWithRendering && _accessState == 0) {
                _calculatingTimesteps = true;
                auto numTimesteps = 0;
                if (_isSimulationRunning.load() && isReadyForTimesteps()) {
                    auto maxTimesteps = _tpsRestriction.load() > 0 ? uint64_t(1) : std::numeric_limits<uint64_t>::max();
                    pauseIfMemoryIsExhausted([&] { numTimesteps = _simulationCudaFacade->calcTimestepBatch(maxTimesteps); });
                    isWaitingForTimesteps = numTimesteps == 0;
                } else {
                    pauseIfMemoryIsExhausted([&] { _simulationCudaFacade->finishPendingTimesteps(); });
                }
                measureTPS(numTimesteps);
                if (!isWaitingForTimesteps) {
                    slowdownTPS();
                }
                _calculatingTimesteps = false;
            }

            processJobs();

            if (_accessState == 1) {
                _accessState = 2;
            }

            // The threads take turns in a browser
            if (Const::IsWebApplication) {
                auto isAccessGranted = _accessState == 2;
                if (isWaitingForTimesteps || (isAccessGranted && areFramesDelayedByTimesteps())) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                } else if ((_isSimulationRunning && isReadyForTimesteps()) || _accessState != 0) {
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
        }
    } catch (AlienException const& e) {
        std::unique_lock<std::mutex> uniqueLock(_exceptionData.mutex);
        _exceptionData.errorMessage = std::string(e.what()) + "\nCallstack:\n" + e.getCallstack();
    } catch (std::exception const& e) {
        std::unique_lock<std::mutex> uniqueLock(_exceptionData.mutex);
        _exceptionData.errorMessage = e.what();
    } catch (...) {
        std::unique_lock<std::mutex> uniqueLock(_exceptionData.mutex);
        _exceptionData.errorMessage = "An unknown exception occurred in the GPU worker thread.";
    }
}

void EngineWorker::checkAndThrowException()
{
    std::unique_lock<std::mutex> uniqueLock(_exceptionData.mutex);
    if (_exceptionData.errorMessage) {
        throw std::runtime_error(*_exceptionData.errorMessage);
    }
    if (_exceptionData.memoryException) {
        throw *std::exchange(_exceptionData.memoryException, std::nullopt);
    }
}

void EngineWorker::runSimulation()
{
    _isSimulationRunning.store(true);
}

void EngineWorker::pauseSimulation()
{
    EngineWorkerGuard access(this);
    _isSimulationRunning.store(false);
}

bool EngineWorker::isSimulationRunning() const
{
    return _isSimulationRunning.load();
}

ContentDesc EngineWorker::getPreviewData()
{
    EngineWorkerGuard access(this);

    auto preview = _simulationCudaFacade->getPreviewData();
    ExitScopeGuard guard([&preview]() { _TOProvider::destroyUnmanagedDataTO(preview); });

    return DescConverterService::get().convertTOtoDescription(preview);
}

void EngineWorker::setPreviewData(ContentDesc const& description)
{
    if (!description.hasUniqueIds()) {
        throw std::runtime_error("Cell ids are not unique.");
    }

    EngineWorkerGuard access(this);

    auto dataTO = DescConverterService::get().convertDescriptionToTO(description);

    auto numObjects = *dataTO.numObjects;
    for (uint64_t i = 0; i < numObjects; ++i) {
        if (dataTO.objects[i].type == ObjectType_Cell) {
            dataTO.objects[i].typeData.cell.lastUpdate = 0;
        }
    }

    _simulationCudaFacade->newPreview(dataTO);
}

void EngineWorker::calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation)
{
    if (!isReadyForTimesteps()) {
        return;
    }
    EngineWorkerGuard access(this);

    _simulationCudaFacade->calcTimestepsForPreview(duration, detailSimulation);
}

void EngineWorker::calcTimestepsForPreview(int numSteps, bool detailSimulation)
{
    EngineWorkerGuard access(this);

    _simulationCudaFacade->calcTimestepsForPreview(numSteps, detailSimulation);
}

uint64_t EngineWorker::getCurrentTimestepForPreview()
{
    return _simulationCudaFacade->getCurrentTimestepForPreview();
}

void EngineWorker::setCurrentTimestepForPreview(uint64_t timestep)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->setCurrentTimestepForPreview(timestep);
}

void EngineWorker::testOnly_mutate(uint64_t objectId)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_mutate(objectId);
}

void EngineWorker::testOnly_voidUnreachableNodes(uint64_t objectId)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_voidUnreachableNodes(objectId);
}

void EngineWorker::testOnly_removeUnusedGenes(uint64_t objectId)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_removeUnusedGenes(objectId);
}

void EngineWorker::testOnly_removeGeneCycles(uint64_t objectId)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_removeGeneCycles(objectId);
}

void EngineWorker::testOnly_limitGenesWithSeparation(uint64_t objectId)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_limitGenesWithSeparation(objectId);
}

void EngineWorker::testOnly_createConnection(uint64_t objectId1, uint64_t objectId2)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_createConnection(objectId1, objectId2);
}

void EngineWorker::testOnly_createConnectionWithAbsAngle(
    uint64_t objectId1,
    uint64_t objectId2,
    float desiredDistance,
    float desiredAbsAngle1,
    float desiredAbsAngle2)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_createConnectionWithAbsAngle(objectId1, objectId2, desiredDistance, desiredAbsAngle1, desiredAbsAngle2);
}

void EngineWorker::testOnly_cleanupAfterTimestep()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_cleanupAfterTimestep();
}

void EngineWorker::testOnly_cleanupAfterDataManipulation()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_cleanupAfterDataManipulation();
}

void EngineWorker::testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_resizeArrays(sizeDelta);
}

void EngineWorker::testOnly_setAvailableMemory(uint64_t bytes)
{
    _SimulationCudaFacade::testOnly_setAvailableMemory(bytes);
}

bool EngineWorker::testOnly_isDataValid()
{
    EngineWorkerGuard access(this);
    return _simulationCudaFacade->testOnly_isDataValid();
}

void EngineWorker::testOnly_calcTimestepWithCellFunctions()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_calcTimestepWithCellTypeFunctions();
}

void EngineWorker::testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation)
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_calcTimestepWithCellTypeFunctionsForPreview(detailSimulation);
}

void EngineWorker::testOnly_zeroTransferData()
{
    EngineWorkerGuard access(this);
    _simulationCudaFacade->testOnly_zeroTransferData();
}

void EngineWorker::testOnly_syncNumberGenerator()
{
    EngineWorkerGuard access(this);
    auto maxIds = _simulationCudaFacade->getMaxIds();
    NumberGenerator::get().adaptMaxIds(maxIds);
}


void EngineWorker::processJobs()
{
    std::unique_lock<std::mutex> asyncJobsLock(_mutexForAsyncJobs);
    if (!_applyForceJobs.empty()) {
        for (auto const& applyForceJob : _applyForceJobs) {
            _simulationCudaFacade->applyForce(
                {{applyForceJob.start.x, applyForceJob.start.y},
                 {applyForceJob.end.x, applyForceJob.end.y},
                 {applyForceJob.force.x, applyForceJob.force.y},
                 applyForceJob.radius,
                 false});
        }
        _applyForceJobs.clear();
    }
}

bool EngineWorker::isReadyForTimesteps() const
{
    return KernelCompilationHelper::isFinishedForSimulation();
}

void EngineWorker::pauseIfMemoryIsExhausted(std::function<void()> const& timestepFunc)
{
    try {
        timestepFunc();
    } catch (MemoryAllocationException const&) {
        _isSimulationRunning = false;
        std::unique_lock<std::mutex> uniqueLock(_exceptionData.mutex);
        _exceptionData.memoryException = MemoryAllocationException(
            "The simulation has been paused because it has become too large for the available GPU memory. It can continue after objects have been removed.");
    }
}

void EngineWorker::syncSimulationWithRenderingIfDesired()
{
    if (_syncSimulationWithRendering && _isSimulationRunning && isReadyForTimesteps()) {
        for (int i = 0; i < _syncSimulationWithRenderingRatio && _isSimulationRunning; ++i) {
            calcTimesteps(1);
            slowdownTPS();
        }
    }
}

bool EngineWorker::areFramesDelayedByTimesteps() const
{
    return Const::IsWebApplication && _simulationCudaFacade && _simulationCudaFacade->areTimestepsLong();
}

void EngineWorker::waitForNewTimesteps() const
{
    if (_syncSimulationWithRendering || _tpsRestriction > 0) {
        return;
    }
    auto startTimepoint = std::chrono::steady_clock::now();
    while (_isSimulationRunning && _simulationCudaFacade->isFrameSinceLastBatch()
           && std::chrono::steady_clock::now() - startTimepoint < MaxDurationForNewTimesteps) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void EngineWorker::waitAndAllowAccess(std::chrono::microseconds const& duration)
{
    auto startTimepoint = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - startTimepoint) < duration) {
        if (_accessState == 1) {
            _accessState = 2;
        }
        std::this_thread::yield();
    }
}

void EngineWorker::measureTPS(uint64_t numTimesteps)
{
    if (_isSimulationRunning.load()) {
        auto timepoint = std::chrono::steady_clock::now();
        if (!_measureTimepoint) {
            _measureTimepoint = timepoint;
        } else {
            int duration = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(timepoint - *_measureTimepoint).count());
            if (duration > 199) {
                _measureTimepoint = timepoint;
                _tps.store(toFloat(_timestepsSinceMeasurement) * 1000 / toFloat(duration));
                _timestepsSinceMeasurement = 0;
            }
        }
        _timestepsSinceMeasurement += numTimesteps;
    } else {
        _tps.store(0);
    }
}

void EngineWorker::slowdownTPS()
{
    if (_slowDownTimepoint) {
        auto timestepDuration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - *_slowDownTimepoint);
        if (_slowDownOvershot) {
            timestepDuration += *_slowDownOvershot;
        }
        auto tpsRestriction = _tpsRestriction.load();
        if (_isSimulationRunning.load() && tpsRestriction > 0) {
            auto desiredDuration = std::chrono::microseconds(1000000 / tpsRestriction);
            if (desiredDuration > timestepDuration) {
                waitAndAllowAccess(desiredDuration - timestepDuration);
            } else {
            }
            _slowDownOvershot = std::min(std::max(timestepDuration - desiredDuration, std::chrono::microseconds(0)), desiredDuration);
        }
    }
    _slowDownTimepoint = std::chrono::steady_clock::now();
}

EngineWorkerGuard::EngineWorkerGuard(EngineWorker* worker, std::optional<std::chrono::milliseconds> const& maxDuration)
    : _worker(worker)
{
    _SimulationCudaFacade::selectDeviceForCurrentThread();

    _worker->_mutexForEngineWorkerGuard.lock();
    checkForException(worker->_exceptionData);

    worker->_accessState = 1;

    // The threads take turns in a browser, so that a worker thread between two time steps does not need to grant the access
    if (Const::IsWebApplication && !worker->_calculatingTimesteps) {
        worker->_accessState = 2;
    }

    auto startTimepoint = std::chrono::steady_clock::now();
    while (worker->_accessState == 1) {
        auto timePassed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - startTimepoint);
        if (maxDuration) {
            if (timePassed > *maxDuration) {
                _isTimeout = true;
                break;
            }
        } else {
            if (timePassed > std::chrono::seconds(7)) {
                _isTimeout = true;
                throw std::runtime_error("GPU worker thread is not reachable.");
            }
        }
        std::this_thread::yield();
    }

    // The renderer only needs the content of the GPU memory, which is up-to-date in any case
    auto isRenderer = maxDuration.has_value();
    if (!isRenderer && worker->_simulationCudaFacade) {
        try {
            worker->pauseIfMemoryIsExhausted([&] { worker->_simulationCudaFacade->finishPendingTimesteps(); });
        } catch (...) {
            worker->_accessState = 0;
            worker->_mutexForEngineWorkerGuard.unlock();
            throw;
        }
    }
}

EngineWorkerGuard::~EngineWorkerGuard()
{
    _worker->_accessState = 0;
    _worker->_mutexForEngineWorkerGuard.unlock();
}

bool EngineWorkerGuard::isTimeout() const
{
    return _isTimeout;
}

void EngineWorkerGuard::checkForException(ExceptionData const& exceptionData)
{
    std::unique_lock<std::mutex> uniqueLock(exceptionData.mutex);
    if (exceptionData.errorMessage) {
        throw std::runtime_error(*exceptionData.errorMessage);
    }
}
