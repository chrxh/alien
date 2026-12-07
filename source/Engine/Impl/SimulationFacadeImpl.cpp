#include "SimulationFacadeImpl.h"

#include <stdexcept>
#include <utility>

#include <Base/NumberGenerator.h>

#include <Data/Descs.h>

#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/InspectedEntityIds.h>

_SimulationFacadeImpl::_SimulationFacadeImpl(std::unique_ptr<SimulationWorker> worker)
    : _worker(std::move(worker))
{
    if (!_worker)
    {
        throw std::invalid_argument("A simulation facade requires a GPU worker");
    }
}

void _SimulationFacadeImpl::set(SimulationFacade const& instance)
{
    _instance = instance;
}

_SimulationFacadeImpl::~_SimulationFacadeImpl()
{
    // The worker thread accesses members of this object, so it must be terminated before they are destroyed
    try {
        closeSimulation();
    } catch (...) {

        // A destructor must not throw
    }
}

void _SimulationFacadeImpl::newSimulation(uint64_t timestep, IntVector2D const& worldSize, SimulationParameters const& parameters)
{
    _worldSize = worldSize;
    _origSettings.worldSizeX = worldSize.x;
    _origSettings.worldSizeY = worldSize.y;
    _origSettings.simulationParameters = parameters;

    NumberGenerator::get().setIds(Ids());

    _worker->newSimulation(timestep, _origSettings);

    _thread = new std::thread([this] { _worker->runThreadLoop(); });

    _selectionNeedsUpdate = true;
    _realTime = std::chrono::milliseconds(0);
    _simRunTimePoint.reset();

    ++_sessionId;
}

int _SimulationFacadeImpl::getSessionId() const
{
    return _sessionId;
}

void _SimulationFacadeImpl::clear()
{
    _worker->clear();

    _selectionNeedsUpdate = true;
}

std::string _SimulationFacadeImpl::getGpuName() const
{
    return _worker->getGpuName();
}

GpuUuid _SimulationFacadeImpl::getGpuUuid() const
{
    return _worker->getGpuUuid();
}

bool _SimulationFacadeImpl::isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const
{
    return _worker->isRenderingInteropWorking(geometryBuffers);
}

void _SimulationFacadeImpl::tryCopyBuffersFromCudaToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request)
{
    _worker->tryCopyBuffersToRenderer(geometryBuffers, request);
}

bool _SimulationFacadeImpl::isSyncSimulationWithRendering() const
{
    return _worker->isSyncSimulationWithRendering();
}

void _SimulationFacadeImpl::setSyncSimulationWithRendering(bool value)
{
    _worker->setSyncSimulationWithRendering(value);
}

int _SimulationFacadeImpl::getSyncSimulationWithRenderingRatio() const
{
    return _worker->getSyncSimulationWithRenderingRatio();
}

void _SimulationFacadeImpl::setSyncSimulationWithRenderingRatio(int value)
{
    _worker->setSyncSimulationWithRenderingRatio(value);
}

ContentDesc _SimulationFacadeImpl::getSimulationData()
{
    auto size = getWorldSize();
    return _worker->getSimulationData({-10, -10}, {size.x + 10, size.y + 10});
}

void _SimulationFacadeImpl::readSimulationData(std::function<void(ContentDesc const&)> const& reader)
{
    if (!_worker->tryReadSimulationData(reader))
    {
        _SimulationFacade::readSimulationData(reader);
    }
}

ContentDesc _SimulationFacadeImpl::getSelectedSimulationData(bool includeClusters)
{
    _worker->updateSelection();
    return _worker->getSelectedSimulationData(includeClusters);
}

ContentDesc _SimulationFacadeImpl::getInspectedSimulationData(std::vector<uint64_t> objectIds)
{
    if (objectIds.size() > Const::MaxInspectedObjects)
    {
        return {};
    }
    return _worker->getInspectedSimulationData(objectIds);
}

void _SimulationFacadeImpl::addAndSelectSimulationData(ContentDesc&& dataToAdd)
{
    _worker->addAndSelectSimulationData(std::move(dataToAdd));
}

void _SimulationFacadeImpl::setSimulationData(ContentDesc const& dataToUpdate)
{
    _worker->setSimulationData(dataToUpdate);
    _selectionNeedsUpdate = true;
}

void _SimulationFacadeImpl::setSimulationDataOwned(ContentDesc dataToUpdate)
{
    _worker->setSimulationDataOwned(std::move(dataToUpdate));
    _selectionNeedsUpdate = true;
}

void _SimulationFacadeImpl::removeSelectedObjects(bool includeClusters)
{
    _worker->removeSelectedObjects(includeClusters);
    _selectionNeedsUpdate = true;
}

void _SimulationFacadeImpl::relaxSelectedObjects(bool includeClusters)
{
    _worker->relaxSelectedObjects(includeClusters);
}

void _SimulationFacadeImpl::uniformVelocitiesForSelectedObjects(bool includeClusters)
{
    _worker->uniformVelocitiesForSelectedObjects(includeClusters);
}

void _SimulationFacadeImpl::makeSticky(bool includeClusters)
{
    _worker->makeSticky(includeClusters);
}

void _SimulationFacadeImpl::removeStickiness(bool includeClusters)
{
    _worker->removeStickiness(includeClusters);
}

void _SimulationFacadeImpl::setStatic(bool value, bool includeClusters)
{
    _worker->setStatic(value, includeClusters);
}

void _SimulationFacadeImpl::colorSelectedObjects(unsigned char color, bool includeClusters)
{
    _worker->colorSelectedObjects(color, includeClusters);
}

void _SimulationFacadeImpl::reconnectSelectedObjects()
{
    _worker->reconnectSelectedObjects();
}

void _SimulationFacadeImpl::glueSelectedObjects(bool includeClusters)
{
    _worker->glueSelectedObjects(includeClusters);
}

void _SimulationFacadeImpl::cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters)
{
    _worker->cutConnections(start, end, onlySelected, includeClusters);
}

void _SimulationFacadeImpl::setDetached(bool value)
{
    _worker->setDetached(value);
}

void _SimulationFacadeImpl::changeCell(ExtendedObjectDesc const& changedCell)
{
    _worker->changeCell(changedCell);
}

void _SimulationFacadeImpl::changeParticle(EnergyDesc const& changedParticle)
{
    _worker->changeParticle(changedParticle);
}

int _SimulationFacadeImpl::injectGenomeToSelectedCreatures(GenomeDesc const& genome)
{
    return _worker->injectGenomeToSelectedCreatures(genome);
}

void _SimulationFacadeImpl::calcTimesteps(uint64_t timesteps)
{
    _worker->calcTimesteps(timesteps);
    _selectionNeedsUpdate = true;
}

void _SimulationFacadeImpl::runSimulation()
{
    _simRunTimePoint = std::chrono::system_clock::now();
    _worker->runSimulation();
}

void _SimulationFacadeImpl::pauseSimulation()
{
    _worker->pauseSimulation();
    _selectionNeedsUpdate = true;

    _realTime = getRealTime();
    _simRunTimePoint.reset();
}

void _SimulationFacadeImpl::applyCataclysm(int power)
{
    _worker->applyCataclysm(power);
}

bool _SimulationFacadeImpl::isSimulationRunning() const
{
    return _worker->isSimulationRunning();
}

void _SimulationFacadeImpl::checkAndThrowException() const
{
    _worker->checkAndThrowException();
}

void _SimulationFacadeImpl::closeSimulation()
{
    if (_thread) {
        _worker->beginShutdown();
        _thread->join();
        delete _thread;
        _thread = nullptr;
        _worker->endShutdown();
        _selectionNeedsUpdate = true;
    }
}

uint64_t _SimulationFacadeImpl::getCurrentTimestep() const
{
    return _worker->getCurrentTimestep();
}

void _SimulationFacadeImpl::setCurrentTimestep(uint64_t value)
{
    _worker->setCurrentTimestep(value);
}

std::chrono::milliseconds _SimulationFacadeImpl::getRealTime() const
{
    if (_simRunTimePoint) {
        return _realTime + std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - *_simRunTimePoint);
    } else {
        return _realTime;
    }
}

void _SimulationFacadeImpl::setRealTime(std::chrono::milliseconds const& value)
{
    _realTime = value;
    if (_simRunTimePoint) {
        _simRunTimePoint = std::chrono::system_clock::now();
    }
}

SimulationParameters _SimulationFacadeImpl::getSimulationParameters() const
{
    return _worker->getSimulationParameters();
}

SimulationParameters const& _SimulationFacadeImpl::getOriginalSimulationParameters() const
{
    return _origSettings.simulationParameters;
}

void _SimulationFacadeImpl::setSimulationParameters(SimulationParameters const& parameters, SimulationParametersUpdateConfig const& updateConfig)
{
    _worker->setSimulationParameters(parameters, updateConfig);
}

void _SimulationFacadeImpl::setOriginalSimulationParameters(SimulationParameters const& parameters)
{
    _origSettings.simulationParameters = parameters;
}

void _SimulationFacadeImpl::setDebugMode(bool value)
{
    _worker->setDebugMode(value);
}

void _SimulationFacadeImpl::applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius)
{
    _worker->applyForce_async(start, end, force, radius);
}

void _SimulationFacadeImpl::switchSelection(RealVector2D const& pos, float radius)
{
    _worker->switchSelection(pos, radius);
}

void _SimulationFacadeImpl::swapSelection(RealVector2D const& pos, float radius)
{
    _worker->swapSelection(pos, radius);
}

SelectionShallowData _SimulationFacadeImpl::getSelectionShallowData()
{
    return _worker->getSelectionShallowData();
}

void _SimulationFacadeImpl::shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData)
{
    _worker->shallowUpdateSelectedObjects(updateData);
}

void _SimulationFacadeImpl::setSelection(RealVector2D const& startPos, RealVector2D const& endPos)
{
    _worker->setSelection(startPos, endPos);
}

void _SimulationFacadeImpl::removeSelection()
{
    _worker->removeSelection();
}

void _SimulationFacadeImpl::updateSelection()
{
    _worker->updateSelection();
}

bool _SimulationFacadeImpl::updateSelectionIfNecessary()
{
    auto result = _selectionNeedsUpdate;
    _selectionNeedsUpdate = false;
    if (result) {
        _worker->updateSelection();
    }
    return result;
}

IntVector2D _SimulationFacadeImpl::getWorldSize() const
{
    return _worldSize;
}

StatisticsHistory const& _SimulationFacadeImpl::getStatisticsHistory() const
{
    return _worker->getStatisticsHistory();
}

void _SimulationFacadeImpl::setStatisticsHistory(StatisticsHistoryData const& data)
{
    _worker->setStatisticsHistory(data);
}

StatisticsEntry _SimulationFacadeImpl::getStatisticsEntry() const
{
    return _worker->getStatisticsEntry();
}

std::optional<int> _SimulationFacadeImpl::getTpsRestriction() const
{
    auto result = _worker->getTpsRestriction();
    return 0 != result ? std::optional<int>(result) : std::optional<int>();
}

void _SimulationFacadeImpl::setTpsRestriction(std::optional<int> const& value)
{
    _worker->setTpsRestriction(value ? *value : 0);
}

float _SimulationFacadeImpl::getTps() const
{
    return _worker->getTps();
}

ContentDesc _SimulationFacadeImpl::getPreviewData()
{
    return _worker->getPreviewData();
}

void _SimulationFacadeImpl::setPreviewData(ContentDesc const& description)
{
    _worker->setPreviewData(description);
}

void _SimulationFacadeImpl::calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation)
{
    _worker->calcTimestepsForPreview(duration, detailSimulation);
}

void _SimulationFacadeImpl::calcTimestepsForPreview(int numSteps, bool detailSimulation)
{
    _worker->calcTimestepsForPreview(numSteps, detailSimulation);
}

uint64_t _SimulationFacadeImpl::getCurrentTimestepForPreview()
{
    return _worker->getCurrentTimestepForPreview();
}

void _SimulationFacadeImpl::setCurrentTimestepForPreview(uint64_t timestep)
{
    _worker->setCurrentTimestepForPreview(timestep);
}

void _SimulationFacadeImpl::testOnly_mutate(uint64_t objectId)
{
    _worker->testOnly_mutate(objectId);
}

void _SimulationFacadeImpl::testOnly_voidUnreachableNodes(uint64_t objectId)
{
    _worker->testOnly_voidUnreachableNodes(objectId);
}

void _SimulationFacadeImpl::testOnly_removeUnusedGenes(uint64_t objectId)
{
    _worker->testOnly_removeUnusedGenes(objectId);
}

void _SimulationFacadeImpl::testOnly_removeGeneCycles(uint64_t objectId)
{
    _worker->testOnly_removeGeneCycles(objectId);
}

void _SimulationFacadeImpl::testOnly_limitGenesWithSeparation(uint64_t objectId)
{
    _worker->testOnly_limitGenesWithSeparation(objectId);
}

void _SimulationFacadeImpl::testOnly_createConnection(uint64_t objectId1, uint64_t objectId2)
{
    _worker->testOnly_createConnection(objectId1, objectId2);
}

void _SimulationFacadeImpl::testOnly_createConnectionWithAbsAngle(
    uint64_t objectId1,
    uint64_t objectId2,
    float desiredDistance,
    float desiredAbsAngle1,
    float desiredAbsAngle2)
{
    _worker->testOnly_createConnectionWithAbsAngle(objectId1, objectId2, desiredDistance, desiredAbsAngle1, desiredAbsAngle2);
}

void _SimulationFacadeImpl::testOnly_cleanupAfterTimestep()
{
    _worker->testOnly_cleanupAfterTimestep();
}

void _SimulationFacadeImpl::testOnly_cleanupAfterDataManipulation()
{
    _worker->testOnly_cleanupAfterDataManipulation();
}

void _SimulationFacadeImpl::testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta)
{
    _worker->testOnly_resizeArrays(sizeDelta);
}

bool _SimulationFacadeImpl::testOnly_isDataValid()
{
    return _worker->testOnly_isDataValid();
}

void _SimulationFacadeImpl::testOnly_calcTimestepWithCellFunctions()
{
    _worker->testOnly_calcTimestepWithCellFunctions();
    _selectionNeedsUpdate = true;
}

void _SimulationFacadeImpl::testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation)
{
    _worker->testOnly_calcTimestepWithCellFunctionsForPreview(detailSimulation);
}

void _SimulationFacadeImpl::testOnly_zeroTransferData()
{
    _worker->testOnly_zeroTransferData();
}

void _SimulationFacadeImpl::testOnly_syncNumberGenerator()
{
    _worker->testOnly_syncNumberGenerator();
}

void _SimulationFacadeImpl::readContentSource(std::function<void(ContentSource const&)> const& reader)
{
    if (!_worker->tryReadContentSource(reader))
    {
        _SimulationFacade::readContentSource(reader);
    }
}

void _SimulationFacadeImpl::setContentSource(ContentSource const& source)
{
    if (!_worker->trySetContentSource(source))
    {
        _SimulationFacade::setContentSource(source);
    }
    _selectionNeedsUpdate = true;
}

bool _SimulationFacadeImpl::supportsStreamedContent() const
{
    return _worker->supportsStreamedContent();
}
