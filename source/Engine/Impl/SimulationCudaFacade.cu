#include "SimulationCudaFacade.cuh"

#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <tuple>

#include <cuda/helper_cuda.h>
#include <cuda_runtime.h>

#include <Base/AlienExceptions.h>
#include <Base/GlobalSettings.h>
#include <Base/KernelProfiler.h>
#include <Base/LoggingService.h>
#include <Base/Macros.h>
#include <Base/StringHelper.h>

#include <Base/Ids.h>

#include <Data/SimulationParameters.h>
#include <Data/SpaceCalculator.h>

#include <Engine/Interface/InspectedEntityIds.h>
#include <Engine/Interface/KernelLaunchSettings.h>

#include <iomanip>
#include <sstream>
#include <Engine/Impl/Kernels/Base.cuh>
#include <Engine/Impl/Kernels/ConstantMemory.cuh>
#include <Engine/Impl/Kernels/CudaGeometryBuffers.cuh>

#include <Engine/Impl/Kernels/CudaMemoryManager.cuh>
#include <Engine/Impl/Kernels/CudaTOProvider.cuh>
#include <Engine/Impl/Kernels/DataAccessKernels.cuh>
#include <Engine/Impl/Kernels/EditKernels.cuh>
#include <Engine/Impl/Kernels/Entities.cuh>
#include <Engine/Impl/Kernels/GarbageCollectorKernels.cuh>
#include <Engine/Impl/Kernels/GeometryKernels.cuh>
#include <Engine/Impl/Kernels/ObjectGrid.cuh>
#include <Engine/Impl/Kernels/SelectionResult.cuh>
#include <Engine/Impl/Kernels/SimulationData.cuh>
#include <Engine/Impl/Kernels/SimulationKernels.cuh>
#include <Engine/Impl/Kernels/SimulationStatistics.cuh>
#include <Engine/Impl/Kernels/StatisticsKernels.cuh>
#include <Engine/Impl/Kernels/TOProvider.cuh>
#include <Engine/Impl/Kernels/TOs.cuh>

#include "DataAccessKernelsService.cuh"
#include "EditKernelsService.cuh"
#include "GarbageCollectorKernelsService.cuh"
#include "GeometryKernelsService.cuh"
#include "KernelLaunchSettingsService.cuh"
#include "SelectionKernelsService.cuh"
#include "SimulationKernelsService.cuh"
#include "SimulationParametersUpdateService.cuh"
#include "StatisticsKernelsService.cuh"
#include "StatisticsService.cuh"
#include "TestKernelsService.cuh"

namespace
{
    auto constexpr EvolutionStatisticsUpdateInterval = 10;
    auto constexpr MaxBatchDurationInMs = 4.0;
    auto constexpr MaxTimestepsWithFullArrays = 2;  // With little memory, the arrays are filled further than usual and have to be checked more often
#ifdef USE_WEBGPU
    // Browsers need several milliseconds to deliver the result of a batch, the GPU calculates further batches in the meantime
    auto constexpr MaxPendingDurationInMs = 6.0;
    auto constexpr MinPendingBatches = 2;  // Otherwise the GPU would wait after each batch if a timestep takes long
    auto constexpr MinExpectedLineageEntries = 256u;
#endif
    auto constexpr TimestepsForDurationAverage = 30.0;
    ArraySizesForGpuEntities const PreviewCapacityGpu{10000, 10000, 10000000, 100};
    ArraySizesForTOs const PreviewCapacityTO{1000, 1000, 1000, 10000, 10000, 10000, 10000000};
}

_SimulationCudaFacade::_SimulationCudaFacade(uint64_t timestep, SettingsForSimulation const& settings)
{
    // The kernels number the positions of the world with int
    if (toUInt64(settings.worldSizeX) * toUInt64(settings.worldSizeY) > toUInt64(std::numeric_limits<int>::max())) {
        throw MemoryAllocationException();
    }

    initCuda();
    CudaMemoryManager::getInstance().reset();

    initSettingsPreviewData();

    _settings = settings;
    setSimulationParameters(settings.simulationParameters);
    setKernelLaunchSettings(KernelLaunchSettingsService::get().deriveFromDevice(_gpuInfo.deviceNumber));

    log(Priority::Important, "initialize simulation");

    _cudaSimulationData = std::make_shared<SimulationData>();
    _cudaPreviewData = std::make_shared<SimulationData>();
    _cudaGeometryBuffers = std::make_shared<CudaGeometryBuffers>();
    _cudaSelectionResult = std::make_shared<SelectionResult>();
    _collectionTOProvider = std::make_shared<_TOProvider>();
    _cudaTOProvider = std::make_shared<_CudaTOProvider>();
    _cudaSimulationStatistics = std::make_shared<SimulationStatistics>();
    _cudaPreviewStatistics = std::make_shared<SimulationStatistics>();

    _simulationTimestep = timestep;
    _cudaSimulationData->init({_settings.worldSizeX, _settings.worldSizeY}, timestep);
    setValueToDevice(_cudaSimulationData->externalEnergyParameter, _settings.simulationParameters.externalEnergy.value);
    _cudaPreviewData->init({_settingsForPreview.worldSizeX, _settingsForPreview.worldSizeY}, 0);
    _cudaSimulationStatistics->init();
    _cudaPreviewStatistics->init();
    _cudaSelectionResult->init();

    GarbageCollectorKernelsService::get().init();
    SelectionKernelsService::get().init();
    StatisticsKernelsService::get().init();
    TestKernelsService::get().init();
    GeometryKernelsService::get().init();
    EditKernelsService::get().init();
    DataAccessKernelsService::get().init();
    SimulationKernelsService::get().init();

    // Default array sizes for empty simulation (will be resized later if not sufficient)
    _cudaSimulationData->resizeObjectsAndTempObjects({100000, 100000, 10000000, 1000});
    _cudaPreviewData->resizeObjectsAndTempObjects(PreviewCapacityGpu);

    auto memory = CudaMemoryManager::getInstance().getSizeOfAcquiredMemory();
    log(Priority::Important, std::to_string(memory / (1024 * 1024)) + " MB GPU memory used");
}

_SimulationCudaFacade::~_SimulationCudaFacade() noexcept
{
    auto cudaContextWasInvalid = CudaContextState::get().isInvalid();
    if (cudaContextWasInvalid) {
        log(Priority::Unimportant, "skip CUDA shutdown because the CUDA context is invalid");
    } else {
        try {
            selectDeviceForCurrentThread();
            _cudaGeometryBuffers->release();
            _cudaSimulationData->free();
            _cudaPreviewData->free();
            _cudaSimulationStatistics->free();
            _cudaPreviewStatistics->free();
            _cudaSelectionResult->free();

            SimulationKernelsService::get().shutdown();
            DataAccessKernelsService::get().shutdown();
            EditKernelsService::get().shutdown();
            GeometryKernelsService::get().shutdown();
            TestKernelsService::get().shutdown();
            StatisticsKernelsService::get().shutdown();
            SelectionKernelsService::get().shutdown();
            GarbageCollectorKernelsService::get().shutdown();

            auto const resetResult = cudaDeviceReset();
            if (resetResult != cudaSuccess) {
                log(Priority::Important, std::string("skip CUDA device reset cleanup: ") + cudaGetErrorString(resetResult));
            }
        } catch (std::exception const& e) {
            log(Priority::Important, "skip CUDA shutdown: " + std::string(e.what()));
        } catch (...) {
            log(Priority::Important, "skip CUDA shutdown");
        }
    }
    CudaMemoryManager::getInstance().reset();
    log(Priority::Important, "simulation closed");
}

void _SimulationCudaFacade::copyBuffersFromCudaToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request)
{
    KernelProfiler::CategoryScope profilerScope(KernelCategory::Rendering);
    auto simulationData = getSimulationDataPtrCopy();

    GeometryKernelsService::get().correctPositionsForRendering(_settings, simulationData, request.visibleWorldRect);
    try {
        auto numRenderObjects = GeometryKernelsService::get().getNumRenderObjects(_settings, simulationData, request.visibleWorldRect);
        geometryBuffers->updateNumObjects(numRenderObjects, request.shadowGrid);

        if (geometryBuffers->isMemoryShareable()) {
            CHECK_FOR_ALLOCATION_ERRORS(_cudaGeometryBuffers->importSharedMemory(geometryBuffers));
            GeometryKernelsService::get().extractObjectData(_settings, simulationData, *_cudaGeometryBuffers, request);
            syncAndCheck();
        } else {
            _cudaGeometryBuffers->allocateDeviceBuffers(geometryBuffers);
            GeometryKernelsService::get().extractObjectData(_settings, simulationData, *_cudaGeometryBuffers, request);
            syncAndCheck();
            _cudaGeometryBuffers->copyDeviceBuffersTo(geometryBuffers, geometryBuffers->getNumObjects());
        }
    } catch (...) {
        GeometryKernelsService::get().restorePositions(_settings, simulationData);
        throw;
    }

    GeometryKernelsService::get().restorePositions(_settings, simulationData);
    syncAndCheck();
}

void _SimulationCudaFacade::calcTimesteps(uint64_t timesteps, bool forceUpdateStatistics)
{
    calcTimestepsInternal(timesteps, forceUpdateStatistics, false);
}

void _SimulationCudaFacade::applyCataclysm(int power)
{
    for (int i = 0; i < power; ++i) {
        EditKernelsService::get().applyCataclysm(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
        syncAndCheck();
        resizeArraysIfNecessary();
    }
}

TOs _SimulationCudaFacade::getSimulationData(int2 const& rectUpperLeft, int2 const& rectLowerRight)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    DataAccessKernelsService::get().getData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), rectUpperLeft, rectLowerRight, cudaTO);
    syncAndCheck();

    return downloadToUnmanagedData(cudaTO);
}

TOs _SimulationCudaFacade::getSelectedSimulationData(bool includeClusters)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    DataAccessKernelsService::get().getSelectedData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters, cudaTO);
    syncAndCheck();

    auto to = _collectionTOProvider->provideDataTO(cudaTO.capacities);
    copyDataTOtoHost(to, cudaTO);

    return to;
}

TOs _SimulationCudaFacade::getInspectedSimulationData(std::vector<uint64_t> entityIds)
{
    InspectedEntityIds ids;
    if (entityIds.size() > Const::MaxInspectedObjects) {
        return TOs{};
    }
    for (int i = 0; i < entityIds.size(); ++i) {
        ids.values[i] = entityIds.at(i);
    }
    if (entityIds.size() < Const::MaxInspectedObjects) {
        ids.values[entityIds.size()] = Const::MaxInspectedObjects_Break;
    }

    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    DataAccessKernelsService::get().getInspectedData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), ids, cudaTO);
    syncAndCheck();

    auto to = _collectionTOProvider->provideDataTO(cudaTO.capacities);
    copyDataTOtoHost(to, cudaTO);

    return to;
}

TOs _SimulationCudaFacade::getOverlayData(int2 const& rectUpperLeft, int2 const& rectLowerRight)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    DataAccessKernelsService::get().getOverlayData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), rectUpperLeft, rectLowerRight, cudaTO);
    syncAndCheck();

    auto to = _collectionTOProvider->provideDataTO(cudaTO.capacities);
    copyDataTOtoHost(to, cudaTO);

    return to;
}

void _SimulationCudaFacade::addAndSelectSimulationData(TOs const& to)
{
    auto cudaTO = uploadData(to);

    SelectionKernelsService::get().removeSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    DataAccessKernelsService::get().addData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), cudaTO, true);
    syncAndCheck();
    updateStatistics();
}

void _SimulationCudaFacade::replaceSelectedObjects(TOs const& to)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    DataAccessKernelsService::get().getSelectedData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), true, cudaTO);

    // Creatures and genomes may also be used by objects that are not selected
    setValueToDevice(cudaTO.numCreatures, static_cast<uint64_t>(0));
    setValueToDevice(cudaTO.numGenomes, static_cast<uint64_t>(0));
    setValueToDevice(cudaTO.numGenes, static_cast<uint64_t>(0));
    setValueToDevice(cudaTO.numNodes, static_cast<uint64_t>(0));

    auto replacedSizes = DataAccessKernelsService::get().estimateCapacityNeededForGpu(_settings.kernelLaunchSettings, cudaTO);
    cudaTO = uploadData(to, replacedSizes);

    EditKernelsService::get().removeSelectedObjects(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), true);
    SelectionKernelsService::get().removeSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    DataAccessKernelsService::get().addData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), cudaTO, true);
    syncAndCheck();
    updateStatistics();
}

void _SimulationCudaFacade::setSimulationData(TOs const& to)
{
    auto cudaTO = uploadData(to, _cudaSimulationData->getNumEntries());

    DataAccessKernelsService::get().clearData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    DataAccessKernelsService::get().addData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), cudaTO, false);
    syncAndCheck();
#ifdef USE_WEBGPU
    _cudaTOProvider->release();
#endif

    updateStatistics();
}

void _SimulationCudaFacade::removeSelectedObjects(bool includeClusters)
{
    EditKernelsService::get().removeSelectedObjects(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();

    updateStatistics();
}

void _SimulationCudaFacade::relaxSelectedObjects(bool includeClusters)
{
    EditKernelsService::get().relaxSelectedObjects(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();
}

Ids _SimulationCudaFacade::getMaxIds() const
{
    return _cudaSimulationData->primaryNumberGen.getIds_host();
}

void _SimulationCudaFacade::uniformVelocitiesForSelectedObjects(bool includeClusters)
{
    EditKernelsService::get().uniformVelocities(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::makeSticky(bool includeClusters)
{
    EditKernelsService::get().makeSticky(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::removeStickiness(bool includeClusters)
{
    EditKernelsService::get().removeStickiness(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::setStatic(bool value, bool includeClusters)
{
    EditKernelsService::get().setStatic(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), value, includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::changeInspectedSimulationData(TOs const& changeTO)
{
    auto cudaTO = uploadData(changeTO);

    EditKernelsService::get().changeSimulationData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), cudaTO);
    syncAndCheck();

    updateStatistics();

    resizeArraysIfNecessary();
}

int _SimulationCudaFacade::injectGenomeToSelectedCreatures(TOs const& to)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(to.capacities);
    copyDataTOtoGpu(cudaTO, to);

    auto result = EditKernelsService::get().injectGenomeToSelectedCreatures(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), cudaTO);
    syncAndCheck();

    updateStatistics();

    resizeArraysIfNecessary();

    return result;
}

void _SimulationCudaFacade::applyForce(ApplyForceData const& applyData)
{
    EditKernelsService::get().applyForce(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), applyData);
    syncAndCheck();
}

void _SimulationCudaFacade::switchSelection(PointSelectionData const& pointData)
{
    SelectionKernelsService::get().switchSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), pointData);
    syncAndCheck();
}

void _SimulationCudaFacade::swapSelection(PointSelectionData const& pointData)
{
    SelectionKernelsService::get().swapSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), pointData);
    syncAndCheck();
}

void _SimulationCudaFacade::setSelection(AreaSelectionData const& selectionData)
{
    SelectionKernelsService::get().setSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), selectionData);
    syncAndCheck();
}

SelectionShallowData _SimulationCudaFacade::getSelectionShallowData()
{
    EditKernelsService::get().getSelectionShallowData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), *_cudaSelectionResult);
    syncAndCheck();
    return _cudaSelectionResult->getSelectionShallowData();
}

void _SimulationCudaFacade::shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& shallowUpdateData)
{
    EditKernelsService::get().shallowUpdateSelectedObjects(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), shallowUpdateData);
    syncAndCheck();

    updateStatistics();
}

void _SimulationCudaFacade::removeSelection()
{
    SelectionKernelsService::get().removeSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();

    updateStatistics();
}

void _SimulationCudaFacade::updateSelection()
{
    SelectionKernelsService::get().updateSelection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
}

void _SimulationCudaFacade::colorSelectedObjects(unsigned char color, bool includeClusters)
{
    EditKernelsService::get().colorSelectedCells(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), color, includeClusters);
    syncAndCheck();

    updateStatistics();
}

void _SimulationCudaFacade::reconnectSelectedObjects()
{
    EditKernelsService::get().reconnect(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
}

void _SimulationCudaFacade::glueSelectedObjects(bool includeClusters)
{
    EditKernelsService::get().glueSelectedObjects(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::cutConnections(float2 const& start, float2 const& end, bool onlySelected, bool includeClusters)
{
    EditKernelsService::get().cutConnections(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), start, end, onlySelected, includeClusters);
    syncAndCheck();
}

void _SimulationCudaFacade::setDetached(bool value)
{
    EditKernelsService::get().setDetached(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), value);
    syncAndCheck();
}

void _SimulationCudaFacade::setKernelLaunchSettings(KernelLaunchSettings const& launchSettings)
{
    _settings.kernelLaunchSettings = launchSettings;
}

SimulationParameters _SimulationCudaFacade::getSimulationParameters() const
{
    std::lock_guard lock(_mutexForSimulationParameters);
    return _newSimulationParameters ? *_newSimulationParameters : _settings.simulationParameters;
}

void _SimulationCudaFacade::setSimulationParameters(SimulationParameters const& parameters, SimulationParametersUpdateConfig const& updateConfig)
{
    std::lock_guard lock(_mutexForSimulationParameters);
    _newSimulationParameters = parameters;
    _simulationParametersUpdateConfig = updateConfig;
}

ArraySizesForTOs _SimulationCudaFacade::estimateCapacityNeededForTO() const
{
    return DataAccessKernelsService::get().estimateCapacityNeededForTO(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
}

void _SimulationCudaFacade::updateStatistics()
{
    StatisticsKernelsService::get().updateStatistics(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), *_cudaSimulationStatistics);
    syncAndCheck();

    auto statisticsEntry = _cudaSimulationStatistics->getStatisticsEntry();
    {
        std::lock_guard lock(_mutexForStatistics);
        _statisticsEntry = statisticsEntry;
    }
    StatisticsService::get().addDataPoint(_statisticsHistory, statisticsEntry, getCurrentTimestep());
}

void _SimulationCudaFacade::takeUpGenomesBySpawningPointsIfDue()
{
    auto interval = _settings.simulationParameters.spawningPointGenomeUptakeInterval.value;
    if (interval <= 0 || interval == Infinity<int>::value || getCurrentTimestep() % interval >= EvolutionStatisticsUpdateInterval) {
        return;
    }
#ifdef USE_WEBGPU
    finishPendingTimesteps();
#endif
    SimulationKernelsService::get().takeUpGenomesBySpawningPoints(_settings, getSimulationDataPtrCopy());
    syncAndCheck();
    resizeArraysIfNecessary();
}

StatisticsHistory const& _SimulationCudaFacade::getStatisticsHistory() const
{
    return _statisticsHistory;
}

StatisticsEntry _SimulationCudaFacade::getStatisticsEntry()
{
    std::lock_guard lock(_mutexForStatistics);
    if (_statisticsEntry) {
        return *_statisticsEntry;
    } else {
        return StatisticsEntry();
    }
}

void _SimulationCudaFacade::setStatisticsHistory(StatisticsHistoryData const& data)
{
    StatisticsService::get().setStatisticsHistory(_statisticsHistory, data, getCurrentTimestep());
}

uint64_t _SimulationCudaFacade::getCurrentTimestep() const
{
    std::lock_guard lock(_mutexForSimulationData);
    return _simulationTimestep;
}

void _SimulationCudaFacade::setCurrentTimestep(uint64_t timestep)
{
    {
        std::lock_guard lock(_mutexForSimulationData);
        copyToDevice(_cudaSimulationData->timestep, &timestep);  // Update GPU timestep
        _simulationTimestep = timestep;
    }
    StatisticsService::get().resetTime(_statisticsHistory, timestep);
}

void _SimulationCudaFacade::clear()
{
    DataAccessKernelsService::get().clearData(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
}

void _SimulationCudaFacade::resizeArraysIfNecessary(ArraySizesForGpuEntities const& sizeDelta)
{
    // Data may have been added since the last timestep
    _timestepResult.reset();

    // A larger heap needs to be cleaned up less often
    auto sizeDeltaWithReserve = sizeDelta;
    sizeDeltaWithReserve.heap += sizeDelta.objectArray * (sizeof(Object) + GpuMemoryAlignmentBytes);

    if (!_cudaSimulationData->shouldResize(_memoryExhausted ? sizeDelta : sizeDeltaWithReserve, _memoryExhausted)) {
        return;
    }
    try {
        resizeArrays(sizeDeltaWithReserve);
        _memoryExhausted = false;
        return;
    } catch (MemoryAllocationException const&) {
        _memoryExhausted = true;
    }
    if (!_cudaSimulationData->shouldResize(sizeDelta, _memoryExhausted)) {
        return;
    }

    // With little memory, the arrays grow in smaller steps
    auto numEntries = _cudaSimulationData->getNumEntries();
    for (auto const& reserve : {0.25, 0.1, 0.05}) {
        auto addReserve = [&](uint64_t delta, uint64_t numEntries) { return delta + toUInt64(toDouble(numEntries + delta) * reserve); };
        ArraySizesForGpuEntities sizeDeltaWithSmallReserve{
            .objectArray = addReserve(sizeDelta.objectArray, numEntries.objectArray),
            .energyArray = addReserve(sizeDelta.energyArray, numEntries.energyArray),
            .heap = addReserve(sizeDelta.heap, numEntries.heap),
            .spawningPointArray = sizeDelta.spawningPointArray};
        try {
            resizeArrays(sizeDeltaWithSmallReserve, _memoryExhausted);
            return;
        } catch (MemoryAllocationException const&) {
        }
    }
    if (sizeDelta == ArraySizesForGpuEntities()) {
        throw MemoryAllocationException();  // A growing simulation would exceed the smallest possible capacities immediately
    }
    resizeArrays(sizeDelta, _memoryExhausted);
}

void _SimulationCudaFacade::initSettingsPreviewData()
{
    _settingsForPreview.simulationParameters.friction.baseValue = 0.01f;
    _settingsForPreview.simulationParameters.maxVelocity.value = 0.02f;
    for (int i = 0; i < MAX_COLORS; ++i) {
        _settingsForPreview.simulationParameters.radiationType1_strength.baseValue[i] = 0.0f;
        _settingsForPreview.simulationParameters.radiationType2_strength.value[i] = 0.0f;
    }
    _settingsForPreview.worldSizeX = PREVIEW_WIDTH;
    _settingsForPreview.worldSizeY = PREVIEW_HEIGHT;
    _settingsForPreview.kernelLaunchSettings.numBlocks = 16;
}

void _SimulationCudaFacade::newPreview(TOs const& to)
{
    auto cudaTO = _cudaTOProvider->provideDataTO(to.capacities);
    copyDataTOtoGpu(cudaTO, to);

    DataAccessKernelsService::get().clearData(_settings.kernelLaunchSettings, *_cudaPreviewData);
    DataAccessKernelsService::get().addData(_settings.kernelLaunchSettings, *_cudaPreviewData, cudaTO, false);
    syncAndCheck();
}

void _SimulationCudaFacade::calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation)
{
    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settingsForPreview.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));

    auto startTimepoint = std::chrono::steady_clock::now();
    do {

        SimulationKernelsService::get().calcTimestepForPreview(
            _settingsForPreview, *_cudaPreviewData, *_cudaPreviewStatistics, _previewTimestep, false, detailSimulation);
        syncAndCheck();

        ++_previewTimestep;  // SimulationData::timestep is already updated in the kernels
    } while (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - startTimepoint) < duration);

    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
}

void _SimulationCudaFacade::calcTimestepsForPreview(int numSteps, bool detailSimulation)
{
    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settingsForPreview.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));

    for (int i = 0; i < numSteps; ++i) {
        SimulationKernelsService::get().calcTimestepForPreview(
            _settingsForPreview, *_cudaPreviewData, *_cudaPreviewStatistics, _previewTimestep, false, detailSimulation);
        syncAndCheck();

        ++_previewTimestep;  // SimulationData::timestep is already updated in the kernels
    }

    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
}

uint64_t _SimulationCudaFacade::getCurrentTimestepForPreview()
{
    return _previewTimestep;
}

void _SimulationCudaFacade::setCurrentTimestepForPreview(uint64_t timestep)
{
    _previewTimestep = timestep;
    copyToDevice(_cudaPreviewData->timestep, &timestep);  // Update GPU timestep
}

TOs _SimulationCudaFacade::getPreviewData()
{
    auto cudaTO = _cudaTOProvider->provideDataTO(PreviewCapacityTO);
    DataAccessKernelsService::get().getData(
        _settings.kernelLaunchSettings, *_cudaPreviewData, {-10, -10}, {_settingsForPreview.worldSizeX + 10, _settingsForPreview.worldSizeY + 10}, cudaTO);
    syncAndCheck();

    return downloadToUnmanagedData(cudaTO);
}

void _SimulationCudaFacade::testOnly_mutate(uint64_t objectId)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_mutate(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), *_cudaSimulationStatistics, objectId);
    syncAndCheck();

    resizeArraysIfNecessary();
}

void _SimulationCudaFacade::testOnly_voidUnreachableNodes(uint64_t objectId)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_voidUnreachableNodes(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_removeUnusedGenes(uint64_t objectId)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_removeUnusedGenes(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_removeGeneCycles(uint64_t objectId)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_removeGeneCycles(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_limitGenesWithSeparation(uint64_t objectId)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_limitGenesWithSeparation(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_createConnection(uint64_t objectId1, uint64_t objectId2)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_createConnection(_settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId1, objectId2);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_createConnectionWithAbsAngle(
    uint64_t objectId1,
    uint64_t objectId2,
    float desiredDistance,
    float desiredAbsAngle1,
    float desiredAbsAngle2)
{
    checkAndProcessSimulationParameterChanges();
    TestKernelsService::get().testOnly_createConnectionWithAbsAngle(
        _settings.kernelLaunchSettings, getSimulationDataPtrCopy(), objectId1, objectId2, desiredDistance, desiredAbsAngle1, desiredAbsAngle2);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_cleanupAfterTimestep()
{
    checkAndProcessSimulationParameterChanges();
    GarbageCollectorKernelsService::get().cleanupAfterTimestep(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_cleanupAfterDataManipulation()
{
    checkAndProcessSimulationParameterChanges();
    GarbageCollectorKernelsService::get().cleanupAfterDataManipulation(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta)
{
    checkAndProcessSimulationParameterChanges();
    resizeArrays(sizeDelta);
    syncAndCheck();
}

void _SimulationCudaFacade::testOnly_setAvailableMemory(uint64_t bytes)
{
    CudaMemoryManager::getInstance().testOnly_setAvailableMemory(bytes);
}

bool _SimulationCudaFacade::testOnly_isDataValid()
{
    checkAndProcessSimulationParameterChanges();
    auto result = TestKernelsService::get().testOnly_isDataValid(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
    syncAndCheck();
    return result;
}

void _SimulationCudaFacade::testOnly_calcTimestepWithCellTypeFunctions()
{
    calcTimestepsInternal(1, true, true);

    CHECK(testOnly_isDataValid());
}

void _SimulationCudaFacade::testOnly_calcTimestepWithCellTypeFunctionsForPreview(bool detailSimulation)
{
    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settingsForPreview.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));

    SimulationKernelsService::get().calcTimestepForPreview(
        _settingsForPreview, *_cudaPreviewData, *_cudaPreviewStatistics, _previewTimestep, true, detailSimulation);
    syncAndCheck();

    ++_previewTimestep;  // SimulationData::timestep is already updated in the kernels

    CHECK_FOR_DEVICE_ERRORS(
        cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
}

void _SimulationCudaFacade::initCuda()
{
    log(Priority::Important, "initialize CUDA");
    _gpuInfo = checkAndReturnGpuInfo();

    auto result = cudaSetDevice(_gpuInfo.deviceNumber);
    if (result != cudaSuccess) {
        throw std::runtime_error("CUDA device could not be initialized.");
    }

    cudaGetLastError();  // Reset error code
    if (CudaContextState::get().isInvalid() || CudaMemoryManager::getInstance().getSizeOfAcquiredMemory() > 0) {
        cudaDeviceReset();  // Releases the memory of the failed simulation
    }
    CudaContextState::get().reset();

    log(Priority::Important, "device " + std::to_string(_gpuInfo.deviceNumber) + " selected");
}

namespace
{
    std::string getArchitectureDescription(cudaDeviceProp const& prop)
    {
#if defined(USE_WEBGPU)
        return "WebGPU";
#else
        return "compute capability " + std::to_string(prop.major) + "." + std::to_string(prop.minor);
#endif
    }
}

auto _SimulationCudaFacade::checkAndReturnGpuInfo() -> GpuInfo
{
    static std::mutex mutex;
    static std::optional<GpuInfo> cachedResult;

    std::lock_guard lock(mutex);
    if (cachedResult) {
        return *cachedResult;
    }
    GpuInfo result;

    int numberOfDevices;
    CHECK_FOR_DEVICE_ERRORS(cudaGetDeviceCount(&numberOfDevices));
    if (numberOfDevices < 1) {
        throw std::runtime_error("No CUDA device found.");
    }
    {
        std::stringstream stream;
        if (1 == numberOfDevices) {
            stream << "1 CUDA device found";
        } else {
            stream << numberOfDevices << " CUDA devices found";
        }
        log(Priority::Important, stream.str());
    }

    std::optional<std::tuple<bool, int, size_t, int>> selectedRank;
    int selectedComputeCapability = 0;
    for (int deviceNumber = 0; deviceNumber < numberOfDevices; ++deviceNumber) {
        cudaDeviceProp prop;
        CHECK_FOR_DEVICE_ERRORS(cudaGetDeviceProperties(&prop, deviceNumber));

        auto discrete = prop.integrated == 0;
        std::stringstream stream;
        stream << "device " << deviceNumber << ": " << prop.name << " with " << getArchitectureDescription(prop) << ", "
               << (discrete ? "discrete" : "integrated") << ", " << prop.totalGlobalMem / (1024 * 1024) << " MB";
        log(Priority::Important, stream.str());

        auto computeCapability = prop.major * 100 + prop.minor;
        auto rank = std::make_tuple(discrete, computeCapability, prop.totalGlobalMem, prop.multiProcessorCount);
        if (!selectedRank || rank > *selectedRank) {
            selectedRank = rank;
            selectedComputeCapability = computeCapability;
            result.deviceNumber = deviceNumber;
            result.gpuModelName = prop.name;
            std::memcpy(result.gpuUuid.data(), &prop.uuid, result.gpuUuid.size());
        }
    }
#if !defined(USE_WEBGPU)
    if (selectedComputeCapability < 705) {
        throw std::runtime_error("No CUDA device with compute capability of 7.5 or higher found.");
    }
#endif

    // Only a successful check is cached, so that each call reports a failure
    cachedResult = result;
    return result;
}

void _SimulationCudaFacade::selectDeviceForCurrentThread()
{
    auto result = cudaSetDevice(checkAndReturnGpuInfo().deviceNumber);
    if (result != cudaSuccess) {
        cudaGetLastError();
        auto text = "CUDA device could not be selected. Error code: " + std::to_string(result);
        log(Priority::Important, text);
        throw AlienException(text);
    }
}

bool _SimulationCudaFacade::isRenderingInteropWorking(GeometryBuffers const& geometryBuffers)
{
    // No simulation might exist yet, which would have selected the device
    if (cudaSetDevice(checkAndReturnGpuInfo().deviceNumber) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return GeometryKernelsService::get().isSharedMemoryWorking(geometryBuffers);
}

void _SimulationCudaFacade::syncAndCheck()
{
    cudaDeviceSynchronize();
    CHECK_FOR_DEVICE_ERRORS(cudaGetLastError());
}

TOs _SimulationCudaFacade::uploadData(TOs const& to, ArraySizesForGpuEntities const& replacedSizes)
{
    try {
        auto cudaTO = _cudaTOProvider->provideDataTO(to.capacities);
        copyDataTOtoGpu(cudaTO, to);

        auto sizes = DataAccessKernelsService::get().estimateCapacityNeededForGpu(_settings.kernelLaunchSettings, cudaTO);
        auto calcDelta = [](uint64_t size, uint64_t replacedSize) { return size > replacedSize ? size - replacedSize : 0; };
        ArraySizesForGpuEntities sizeDelta{
            .objectArray = calcDelta(sizes.objectArray, replacedSizes.objectArray),
            .energyArray = calcDelta(sizes.energyArray, replacedSizes.energyArray),
            .heap = calcDelta(sizes.heap, replacedSizes.heap),
            .spawningPointArray = calcDelta(sizes.spawningPointArray, replacedSizes.spawningPointArray)};
        if (sizeDelta != ArraySizesForGpuEntities()) {
            resizeArraysIfNecessary(sizeDelta);
        } else {
            _timestepResult.reset();
        }
        return cudaTO;
    } catch (MemoryAllocationException const&) {
        _cudaTOProvider->release();
        throw;
    }
}

TOs _SimulationCudaFacade::downloadToUnmanagedData(TOs const& cudaTO)
{
    auto result = _collectionTOProvider->provideNewUnmanagedDataTO(cudaTO.capacities);
    try {
        copyDataTOtoHost(result, cudaTO);
    } catch (...) {
        _TOProvider::destroyUnmanagedDataTO(result);
        throw;
    }
    return result;
}

void _SimulationCudaFacade::copyDataTOtoGpu(TOs const& cudaTO, TOs const& to)
{
    copyToDevice(cudaTO.numObjects, to.numObjects);
    copyToDevice(cudaTO.numEnergyParticles, to.numEnergyParticles);
    copyToDevice(cudaTO.numSpawningPoints, to.numSpawningPoints);
    copyToDevice(cudaTO.numGenomes, to.numGenomes);
    copyToDevice(cudaTO.numCreatures, to.numCreatures);
    copyToDevice(cudaTO.numGenes, to.numGenes);
    copyToDevice(cudaTO.numNodes, to.numNodes);
    copyToDevice(cudaTO.heapSize, to.heapSize);

    copyToDevice(cudaTO.objects, to.objects, *to.numObjects);
    copyToDevice(cudaTO.energyParticles, to.energyParticles, *to.numEnergyParticles);
    copyToDevice(cudaTO.spawningPoints, to.spawningPoints, *to.numSpawningPoints);
    copyToDevice(cudaTO.genomes, to.genomes, *to.numGenomes);
    copyToDevice(cudaTO.creatures, to.creatures, *to.numCreatures);
    copyToDevice(cudaTO.genes, to.genes, *to.numGenes);
    copyToDevice(cudaTO.nodes, to.nodes, *to.numNodes);
    copyToDevice(cudaTO.heap, to.heap, *to.heapSize);
}

void _SimulationCudaFacade::copyDataTOtoHost(TOs const& to, TOs const& cudaTO)
{
    copyToHost(to.numObjects, cudaTO.numObjects);
    copyToHost(to.numEnergyParticles, cudaTO.numEnergyParticles);
    copyToHost(to.numSpawningPoints, cudaTO.numSpawningPoints);
    copyToHost(to.numGenomes, cudaTO.numGenomes);
    copyToHost(to.numCreatures, cudaTO.numCreatures);
    copyToHost(to.numGenes, cudaTO.numGenes);
    copyToHost(to.numNodes, cudaTO.numNodes);
    copyToHost(to.heapSize, cudaTO.heapSize);

    copyToHost(to.objects, cudaTO.objects, *to.numObjects);
    copyToHost(to.energyParticles, cudaTO.energyParticles, *to.numEnergyParticles);
    copyToHost(to.spawningPoints, cudaTO.spawningPoints, *to.numSpawningPoints);
    copyToHost(to.genomes, cudaTO.genomes, *to.numGenomes);
    copyToHost(to.creatures, cudaTO.creatures, *to.numCreatures);
    copyToHost(to.genes, cudaTO.genes, *to.numGenes);
    copyToHost(to.nodes, cudaTO.nodes, *to.numNodes);
    copyToHost(to.heap, cudaTO.heap, *to.heapSize);
}

void _SimulationCudaFacade::testOnly_zeroTransferData()
{
    auto cudaTO = _cudaTOProvider->provideDataTO(estimateCapacityNeededForTO());
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.objects, 0, sizeof(ObjectTO) * cudaTO.capacities.objects));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.energyParticles, 0, sizeof(EnergyTO) * cudaTO.capacities.energyParticles));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.spawningPoints, 0, sizeof(SpawningPointTO) * cudaTO.capacities.spawningPoints));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.creatures, 0, sizeof(CreatureTO) * cudaTO.capacities.creatures));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.genomes, 0, sizeof(GenomeTO) * cudaTO.capacities.genomes));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.genes, 0, sizeof(GeneTO) * cudaTO.capacities.genes));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.nodes, 0, sizeof(NodeTO) * cudaTO.capacities.nodes));
    CHECK_FOR_DEVICE_ERRORS(cudaMemset(cudaTO.heap, 0, sizeof(uint8_t) * cudaTO.capacities.heap));
}

void _SimulationCudaFacade::calcTimestepsInternal(uint64_t timesteps, bool forceUpdateStatistics, bool forceCellFunctionExecution)
{
    auto remainingTimesteps = timesteps;
    while (remainingTimesteps > 0) {
        remainingTimesteps -= calcTimestepBatch(remainingTimesteps, forceCellFunctionExecution);
    }
#ifdef USE_WEBGPU
    finishPendingTimesteps();
#endif
    if (forceUpdateStatistics) {
        updateStatistics();
    }
}

namespace
{
    bool isHeapCleanupNecessary(TimestepResult const& result, bool memoryExhausted)
    {
        return result.heapSize > ArrayCapacityHelper::calcMaxEntries<uint8_t>(result.heapCapacity, memoryExhausted);
    }

    bool isArrayCheckNecessary(TimestepResult const& result, bool memoryExhausted)
    {
        return isHeapCleanupNecessary(result, memoryExhausted) || result.numObjects > ArrayCapacityHelper::calcMaxEntries<Object*>(result.objectCapacity, memoryExhausted)
            || result.numEnergyParticles > ArrayCapacityHelper::calcMaxEntries<Energy*>(result.energyParticleCapacity, memoryExhausted);
    }
}

void _SimulationCudaFacade::cleanupArraysIfNecessary(TimestepResult const& result)
{
    if (isHeapCleanupNecessary(result, _memoryExhausted)) {
        GarbageCollectorKernelsService::get().cleanupHeap(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
        syncAndCheck();
    }
    if (isArrayCheckNecessary(result, _memoryExhausted)) {
        resizeArraysIfNecessary();
    }
}

#ifdef USE_WEBGPU
struct _SimulationCudaFacade::PendingBatch
{
    int numTimesteps = 0;
    int numCellFunctionExecutions = 0;
    std::chrono::steady_clock::time_point launchTimepoint;
    webgpu::Download result;
};

struct _SimulationCudaFacade::PendingStatistics
{
    uint64_t timestep = 0;
    SimulationStatistics::Download download;
};

int _SimulationCudaFacade::calcTimestepBatch(uint64_t maxTimesteps, bool forceCellFunctionExecution)
{
    KernelProfiler::CategoryScope profilerScope(KernelCategory::Simulation);

    checkAndProcessSimulationParameterChanges();

    while (!_pendingBatches.empty() && _pendingBatches.front()->result.isFinished()) {
        finishOldestBatch();
    }
    while (!_pendingStatistics.empty() && _pendingStatistics.front()->download.content.isFinished()) {
        finishOldestStatistics();
    }
    if (_memoryExhausted && !_timestepResult.has_value() && _pendingBatches.empty()) {
        resizeArraysIfNecessary();  // The arrays may already be filled up to their limit
    }

    auto timestep = getCurrentTimestep();
    auto batchSize = calcBatchSize(maxTimesteps, timestep, forceCellFunctionExecution);
    while (batchSize == 0) {
        finishOldestBatch();
        batchSize = calcBatchSize(maxTimesteps, timestep, forceCellFunctionExecution);
    }

    auto simulationData = getSimulationDataPtrCopy();
    auto numBlocks = calcNumBlocksForTimesteps();
    auto batch = std::make_shared<PendingBatch>();
    batch->numTimesteps = batchSize;
    batch->launchTimepoint = std::chrono::steady_clock::now();
    for (int i = 0; i < batchSize; ++i) {
        SimulationKernelsService::get().launchTimestep(
            _settings, numBlocks, simulationData, *_cudaSimulationStatistics, timestep + i, forceCellFunctionExecution);
        batch->numCellFunctionExecutions += (timestep + i) % TIMESTEPS_PER_CELL_FUNCTION == 0 ? 1 : 0;

        // The new parameters apply to the timesteps launched afterwards
        std::lock_guard lock(_mutexForSimulationParameters);
        if (SimulationParametersUpdateService::get().updateSimulationParametersAfterTimestep(_settings)) {
            CHECK_FOR_DEVICE_ERRORS(
                cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
        }
    }
    batch->result = SimulationKernelsService::get().startResultDownload();
    _pendingBatches.emplace_back(batch);
    CHECK_FOR_DEVICE_ERRORS(cudaGetLastError());
    {
        std::lock_guard lock(_mutexForSimulationData);
        _simulationTimestep += batchSize;  // SimulationData::timestep is already updated in the kernels
    }

    if (getCurrentTimestep() % EvolutionStatisticsUpdateInterval == 0) {
        StatisticsKernelsService::get().updateStatistics(
            _settings.kernelLaunchSettings, simulationData, *_cudaSimulationStatistics, _lineageAccumulatorGCNeeded);
        auto statistics = std::make_shared<PendingStatistics>();
        statistics->timestep = getCurrentTimestep();
        statistics->download = _cudaSimulationStatistics->startDownload(std::max(MinExpectedLineageEntries, _numExpectedLineageEntries));
        _pendingStatistics.emplace_back(statistics);
        takeUpGenomesBySpawningPointsIfDue();
    }
    return batchSize;
}

int _SimulationCudaFacade::calcBatchSize(uint64_t maxTimesteps, uint64_t timestep, bool forceCellFunctionExecution) const
{
    if (GlobalSettings::get().isDebugMode() || forceCellFunctionExecution || !_timestepResult.has_value() || !_timestepDurationInMs.has_value()) {
        return _pendingBatches.empty() ? 1 : 0;
    }

    auto numPendingTimesteps = 0;
    auto numCellFunctionExecutions = 0;
    for (auto const& batch : _pendingBatches) {
        numPendingTimesteps += batch->numTimesteps;
        numCellFunctionExecutions += batch->numCellFunctionExecutions;
    }
    if (toInt(_pendingBatches.size()) >= MinPendingBatches && numPendingTimesteps * *_timestepDurationInMs > MaxPendingDurationInMs) {
        return 0;
    }
    if (_memoryExhausted && isArrayCheckNecessary(*_timestepResult, false)) {
        if (numPendingTimesteps >= MaxTimestepsWithFullArrays) {
            return 0;
        }
        maxTimesteps = std::min(maxTimesteps, toUInt64(MaxTimestepsWithFullArrays - numPendingTimesteps));
    }

    // Statistics are taken at fixed timesteps
    auto result = EvolutionStatisticsUpdateInterval - toInt(timestep % EvolutionStatisticsUpdateInterval);
    result = std::min(result, toInt(MaxBatchDurationInMs / *_timestepDurationInMs));
    result = std::max(1, toInt(std::min(toUInt64(result), maxTimesteps)));

    // The heap is only cleaned up after the result of a batch has arrived. The number of timesteps with cell functions until then is limited,
    // so that the content of the heap may grow by at least the same factor in each of them as without batches.
    auto maxHeapFill = ArrayCapacityHelper::getFillPercentage<uint8_t>(_timestepResult->heapCapacity);
    auto heapFill = toDouble(_timestepResult->heapSize) / toDouble(std::max(_timestepResult->heapCapacity, uint64_t(1)));
    auto maxCellFunctionExecutions = heapFill > maxHeapFill / 2 ? 1 : 2;
    for (int i = 0; i < result; ++i) {
        if ((timestep + i) % TIMESTEPS_PER_CELL_FUNCTION != 0) {
            continue;
        }
        if (numCellFunctionExecutions >= maxCellFunctionExecutions) {
            return i;
        }
        if (++numCellFunctionExecutions == maxCellFunctionExecutions) {
            return i + 1;
        }
    }
    return result;
}

void _SimulationCudaFacade::finishOldestBatch()
{
    auto batch = _pendingBatches.front();
    _pendingBatches.pop_front();
    CHECK_FOR_DEVICE_ERRORS(batch->result.wait());
    CHECK_FOR_DEVICE_ERRORS(cudaGetLastError());
    auto result = *static_cast<TimestepResult const*>(batch->result.getContent(0));

    // The GPU calculates the batches one after another
    auto finishTimepoint = std::chrono::steady_clock::now();
    auto startTimepoint = std::max(batch->launchTimepoint, _lastBatchTimepoint);
    _lastBatchTimepoint = finishTimepoint;
    updateBatchEstimates(result, std::chrono::duration<double, std::milli>(finishTimepoint - startTimepoint).count(), batch->numTimesteps);
    {
        std::lock_guard lock(_mutexForSimulationParameters);
        _settings.simulationParameters.externalEnergy.value = result.externalEnergy;
    }
    if (isArrayCheckNecessary(result, _memoryExhausted)) {
        if (!_pendingBatches.empty()) {
            finishOldestBatch();  // Its result is more recent
            return;
        }
        cleanupArraysIfNecessary(result);

        // The result overestimates the heap usage and underestimates the capacities after a cleanup or resize, which is safe
        _timestepResult = result;
    }
}

void _SimulationCudaFacade::finishOldestStatistics()
{
    auto statistics = _pendingStatistics.front();
    _pendingStatistics.pop_front();

    auto statisticsEntry = _cudaSimulationStatistics->getStatisticsEntry(statistics->download);
    _lineageAccumulatorGCNeeded = SimulationStatistics::isLineageAccumulatorGCNeeded(statistics->download);
    _numExpectedLineageEntries = static_cast<uint32_t>(statisticsEntry.colorGroupEntries.size() * 2);
    {
        std::lock_guard lock(_mutexForStatistics);
        _statisticsEntry = statisticsEntry;
    }
    StatisticsService::get().addDataPoint(_statisticsHistory, statisticsEntry, statistics->timestep);
}

void _SimulationCudaFacade::finishPendingTimesteps()
{
    // The arrays are enlarged after the last batch, which may fail
    while (!_pendingStatistics.empty()) {
        finishOldestStatistics();
    }
    while (!_pendingBatches.empty()) {
        finishOldestBatch();
    }
}
#else
int _SimulationCudaFacade::calcTimestepBatch(uint64_t maxTimesteps, bool forceCellFunctionExecution)
{
    KernelProfiler::CategoryScope profilerScope(KernelCategory::Simulation);

    checkAndProcessSimulationParameterChanges();
    if (_memoryExhausted && !_timestepResult.has_value()) {
        resizeArraysIfNecessary();  // The arrays may already be filled up to their limit
    }

    auto simulationData = getSimulationDataPtrCopy();
    auto timestep = getCurrentTimestep();
    auto batchSize = calcBatchSize(maxTimesteps, timestep, forceCellFunctionExecution);
    auto numBlocks = calcNumBlocksForTimesteps();
    reportProfilingContext();

    auto startTimepoint = std::chrono::steady_clock::now();
    for (int i = 0; i < batchSize; ++i) {
        SimulationKernelsService::get().launchTimestep(
            _settings, numBlocks, simulationData, *_cudaSimulationStatistics, timestep + i, forceCellFunctionExecution);
    }
    auto result = SimulationKernelsService::get().finishTimesteps();
    CHECK_FOR_DEVICE_ERRORS(cudaGetLastError());
    {
        std::lock_guard lock(_mutexForSimulationData);
        _simulationTimestep += batchSize;  // SimulationData::timestep is already updated in the kernels
    }
    auto durationInMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTimepoint).count();
    {
        std::lock_guard lock(_mutexForSimulationParameters);
        _settings.simulationParameters.externalEnergy.value = result.externalEnergy;
        if (SimulationParametersUpdateService::get().updateSimulationParametersAfterTimestep(_settings)) {
            CHECK_FOR_DEVICE_ERRORS(
                cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
        }
    }

    cleanupArraysIfNecessary(result);

    // The result overestimates the heap usage and underestimates the capacities after a cleanup or resize, which is safe
    updateBatchEstimates(result, durationInMs, batchSize);

    if (getCurrentTimestep() % EvolutionStatisticsUpdateInterval == 0) {
        updateStatistics();
        takeUpGenomesBySpawningPointsIfDue();
    }
    return batchSize;
}

int _SimulationCudaFacade::calcBatchSize(uint64_t maxTimesteps, uint64_t timestep, bool forceCellFunctionExecution) const
{
    if (GlobalSettings::get().isDebugMode() || forceCellFunctionExecution || !_timestepResult.has_value() || !_timestepDurationInMs.has_value()
        || SimulationParametersUpdateService::get().isUpdateAfterEachTimestepNecessary(_settings.simulationParameters)) {
        return 1;
    }
    if (_memoryExhausted && isArrayCheckNecessary(*_timestepResult, false)) {
        maxTimesteps = std::min(maxTimesteps, toUInt64(MaxTimestepsWithFullArrays));
    }

    // Statistics are taken at fixed timesteps
    auto result = EvolutionStatisticsUpdateInterval - toInt(timestep % EvolutionStatisticsUpdateInterval);

    // Other threads wait for the batch before they get access
    result = std::min(result, toInt(MaxBatchDurationInMs / *_timestepDurationInMs));

    // The heap is only cleaned up between the batches and the cell functions may double its content in one timestep.
    // A timestep with cell functions therefore ends the batch unless the heap is filled so little that it stays below
    // the fill percentage of the array, and it starts a batch if the heap may already be filled up to this percentage.
    auto maxHeapFill = ArrayCapacityHelper::getFillPercentage<uint8_t>(_timestepResult->heapCapacity);
    auto heapFill = toDouble(_timestepResult->heapSize) / toDouble(std::max(_timestepResult->heapCapacity, uint64_t(1)));
    auto timestepsUntilCellFunctions = (TIMESTEPS_PER_CELL_FUNCTION - toInt(timestep % TIMESTEPS_PER_CELL_FUNCTION)) % TIMESTEPS_PER_CELL_FUNCTION;
    if (heapFill > maxHeapFill / 2) {
        result = std::min(result, std::max(1, timestepsUntilCellFunctions));
    } else if (heapFill > maxHeapFill / 4) {
        result = std::min(result, timestepsUntilCellFunctions + 1);
    }

    return std::max(1, toInt(std::min(toUInt64(result), maxTimesteps)));
}
#endif

int _SimulationCudaFacade::calcNumBlocksForTimesteps() const
{
    auto const& launchSettings = _settings.kernelLaunchSettings;
    if (!_timestepResult.has_value()) {
        return launchSettings.numBlocks;
    }
    auto numEntities = std::max(_timestepResult->numObjects, _timestepResult->numEnergyParticles);
    return KernelLaunchSettingsService::get().calcNumBlocksForEntities(launchSettings, numEntities);
}

void _SimulationCudaFacade::updateBatchEstimates(TimestepResult const& result, double durationInMs, int numTimesteps)
{
    _timestepResult = result;

    // Timesteps with cell functions take longer, so the duration is averaged over several of them
    auto durationPerTimestep = durationInMs / numTimesteps;
    auto weight = std::min(1.0, toDouble(numTimesteps) / TimestepsForDurationAverage);
    _timestepDurationInMs = _timestepDurationInMs.has_value() ? *_timestepDurationInMs * (1.0 - weight) + durationPerTimestep * weight : durationPerTimestep;
}

void _SimulationCudaFacade::resizeArrays(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted)
{
    log(Priority::Important, "resize arrays");

    auto origCapacities = _cudaSimulationData->getCapacities();
    auto hasData = !_cudaSimulationData->isEmpty();
    auto isDataInTempArrays = false;

    auto adoptTempCapacities = [&] {
        if (hasData) {
            GarbageCollectorKernelsService::get().copyArrays(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
            isDataInTempArrays = true;
            syncAndCheck();
        }
        _cudaSimulationData->resizeObjectsByMatchingTempObjects();
        if (hasData) {
            GarbageCollectorKernelsService::get().swapArrays(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
            isDataInTempArrays = false;
            syncAndCheck();
        }
    };

    try {
        _cudaSimulationData->resizeTempObjects(sizeDelta, memoryExhausted);
        adoptTempCapacities();
        checkMemoryForTransfer();
    } catch (MemoryAllocationException const&) {

        // The simulation continues with the previous capacities
        if (isDataInTempArrays) {
            GarbageCollectorKernelsService::get().swapArrays(_settings.kernelLaunchSettings, getSimulationDataPtrCopy());
        }
        try {
            _cudaSimulationData->setTempCapacities(origCapacities);
            adoptTempCapacities();
        } catch (MemoryAllocationException const& exception) {
            throw AlienException(exception.what());  // The simulation has lost its memory
        }
        throw;
    }

    auto cellArraySize = _cudaSimulationData->entities.objects.getCapacity_host();
    auto particleArraySize = _cudaSimulationData->entities.energies.getCapacity_host();
    auto auxiliaryDataSize = _cudaSimulationData->entities.heap.getCapacity_host();

    CHECK_FOR_DEVICE_ERRORS(cudaGetLastError());

    log(Priority::Unimportant, "cell array capacity: " + StringHelper::format(cellArraySize));
    log(Priority::Unimportant, "particle array capacity: " + StringHelper::format(particleArraySize));
    log(Priority::Unimportant, "heap capacity: " + StringHelper::format(auxiliaryDataSize));

    auto const memorySizeAfter = CudaMemoryManager::getInstance().getSizeOfAcquiredMemory();
    log(Priority::Important, std::to_string(memorySizeAfter / (1024 * 1024)) + " MB GPU memory used");
}

void _SimulationCudaFacade::checkMemoryForTransfer() const
{
    // It has to be possible to save the simulation and to load it again. The transfer needs at most as much memory as the content of the heap.
    auto requiredSize = ArrayCapacityHelper::calcMaxEntries<uint8_t>(_cudaSimulationData->entities.heap.getCapacity_host(), true);
    auto providedSize = _cudaTOProvider->getSizeOfMemory();
    if (requiredSize > providedSize) {
        uint8_t* memory = nullptr;
        CudaMemoryManager::getInstance().acquireMemory(requiredSize - providedSize, memory);
        CudaMemoryManager::getInstance().freeMemory(memory);
    }
}

void _SimulationCudaFacade::reportProfilingContext()
{
    if (!KernelProfiler::get().isEnabled()) {
        return;
    }

    auto& profiler = KernelProfiler::get();
    profiler.setReportEntry("gpu", _gpuInfo.gpuModelName);

    cudaDeviceProp prop;
    auto const hasDeviceProperties = cudaGetDeviceProperties(&prop, _gpuInfo.deviceNumber) == cudaSuccess;
    if (hasDeviceProperties) {
        profiler.setReportEntry(
            "compute capability / SMs", std::to_string(prop.major) + "." + std::to_string(prop.minor) + " / " + std::to_string(prop.multiProcessorCount));
        profiler.setReportEntry("total GPU memory [MB]", std::to_string(prop.totalGlobalMem / (1024 * 1024)));
    }
    size_t freeMemory = 0;
    size_t totalMemory = 0;
    if (cudaMemGetInfo(&freeMemory, &totalMemory) == cudaSuccess) {
        profiler.setReportEntry("free GPU memory [MB]", std::to_string(freeMemory / (1024 * 1024)));
    }
    profiler.setReportEntry("acquired GPU memory [MB]", std::to_string(CudaMemoryManager::getInstance().getSizeOfAcquiredMemory() / (1024 * 1024)));

    profiler.setReportEntry("numBlocks", std::to_string(_settings.kernelLaunchSettings.numBlocks));
    profiler.setReportEntry("world size", std::to_string(_settings.worldSizeX) + " x " + std::to_string(_settings.worldSizeY));
    profiler.setReportEntry("smoothing length", std::to_string(_settings.simulationParameters.smoothingLength.value));

    auto const& entities = _cudaSimulationData->entities;
    profiler.setReportEntry(
        "objects (used / capacity)", std::to_string(entities.objects.getNumEntries_host()) + " / " + std::to_string(entities.objects.getCapacity_host()));
    profiler.setReportEntry(
        "energy particles", std::to_string(entities.energies.getNumEntries_host()) + " / " + std::to_string(entities.energies.getCapacity_host()));
    profiler.setReportEntry(
        "heap (used / capacity)", std::to_string(entities.heap.getNumEntries_host()) + " / " + std::to_string(entities.heap.getCapacity_host()));

    // Objects per block is what the block-partitioned kernels actually loop over, so it decides their cost.
    auto const numBlocks = std::max(1, _settings.kernelLaunchSettings.numBlocks);
    profiler.setReportEntry("objects per block", std::to_string(entities.objects.getNumEntries_host() / static_cast<uint64_t>(numBlocks)));

#if !defined(USE_WEBGPU)
    // Blackwell keeps a single block resident per SM for the fluid kernels even though the budgets below allow far
    // more, which is what made them collapse there. The table shows what each block size buys on the machine at
    // hand and therefore why KernelLaunchSettingsService picked the entry reported as "fluid warps per block".
    if (hasDeviceProperties) {
        std::string residentWarpsByWarpsPerBlock;
        auto warpsPerBlock = 0;
        for (auto const& residentWarps : KernelLaunchSettingsService::get().calcFluidResidentWarps()) {
            ++warpsPerBlock;
            residentWarpsByWarpsPerBlock += std::to_string(warpsPerBlock) + ":" + std::to_string(residentWarps) + " ";
        }
        profiler.setReportEntry("fluid resident warps/SM", residentWarpsByWarpsPerBlock);

        cudaFuncAttributes attributes;
        if (cudaFuncGetAttributes(&attributes, cudaNextTimestep_physics_calcFluidForces) == cudaSuccess) {
            profiler.setReportEntry("fluid kernel registers", std::to_string(attributes.numRegs));
            profiler.setReportEntry("fluid kernel shared [B]", std::to_string(attributes.sharedSizeBytes));
            profiler.setReportEntry("fluid kernel local [B]", std::to_string(attributes.localSizeBytes));
            profiler.setReportEntry("fluid kernel binary / ptx", std::to_string(attributes.binaryVersion) + " / " + std::to_string(attributes.ptxVersion));
            profiler.setReportEntry("fluid warps per block", std::to_string(_settings.kernelLaunchSettings.fluidWarpsPerBlock));
        }

        profiler.setReportEntry("SM budget: threads", std::to_string(prop.maxThreadsPerMultiProcessor));
        profiler.setReportEntry("SM budget: blocks", std::to_string(prop.maxBlocksPerMultiProcessor));
        profiler.setReportEntry("SM budget: registers", std::to_string(prop.regsPerMultiprocessor));
        profiler.setReportEntry("SM budget: shared [B]", std::to_string(prop.sharedMemPerMultiprocessor));
        profiler.setReportEntry("SM budget: reserved shared [B]", std::to_string(prop.reservedSharedMemPerBlock));
    }
#endif
}

void _SimulationCudaFacade::checkAndProcessSimulationParameterChanges()
{
#ifdef USE_WEBGPU
    if (_newSimulationParameters) {
        finishPendingTimesteps();  // Their results contain the previous external energy
    }
#endif
    std::lock_guard lock(_mutexForSimulationParameters);
    if (_newSimulationParameters) {
        _settings.simulationParameters = SimulationParametersUpdateService::get().integrateChanges(
            _settings.simulationParameters, *_newSimulationParameters, _simulationParametersUpdateConfig);
        CHECK_FOR_DEVICE_ERRORS(
            cudaMemcpyToSymbol(cudaSimulationParameters, &_settings.simulationParameters, sizeof(SimulationParameters), 0, cudaMemcpyHostToDevice));
        _newSimulationParameters.reset();

        if (_cudaSimulationData) {
            setValueToDevice(_cudaSimulationData->externalEnergyParameter, _settings.simulationParameters.externalEnergy.value);
            SimulationKernelsService::get().prepareForSimulationParametersChanges(_settings, getSimulationDataPtrCopy());
        }
    }
}

SimulationData _SimulationCudaFacade::getSimulationDataPtrCopy() const
{
    std::lock_guard lock(_mutexForSimulationData);
    return *_cudaSimulationData;
}
