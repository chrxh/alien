#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <Base/Ids.h>

#include <Data/StatisticsHistory.h>

#include <Engine/Interface/ArraySizesForGpuEntities.h>
#include <Engine/Interface/ArraySizesForTOs.h>
#include <Engine/Interface/Definitions.h>
#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/StatisticsEntry.h>
#include <Engine/Interface/SelectionShallowData.h>
#include <Engine/Interface/SettingsForSimulation.h>
#include <Engine/Interface/ShallowUpdateSelectionData.h>
#include <Engine/Interface/SimulationParametersUpdateConfig.h>

#include <Engine/Impl/Kernels/Definitions.cuh>
#include <Engine/Impl/Kernels/TimestepResult.cuh>
#include <Engine/Impl/Kernels/TOs.cuh>

#include <vector_types.h>

class _SimulationCudaFacade
{
public:
    struct GpuInfo
    {
        int deviceNumber = 0;
        std::string gpuModelName;
        GpuUuid gpuUuid = {};
    };
    static GpuInfo checkAndReturnGpuInfo();
    static void selectDeviceForCurrentThread();
    static bool isRenderingInteropWorking(GeometryBuffers const& geometryBuffers);

    _SimulationCudaFacade(uint64_t timestep, SettingsForSimulation const& settings);
    ~_SimulationCudaFacade() noexcept;

    void calcTimesteps(uint64_t timesteps, bool forceUpdateStatistics);

    // Returns the number of launched timesteps, the GPU may still calculate them. It is 0 if long timesteps are still pending.
    int calcTimestepBatch(uint64_t maxTimesteps, bool forceCellFunctionExecution = false);
    void finishPendingTimesteps();

    // The GPU should then calculate at most one timestep between two frames
    bool areTimestepsLong() const;
    bool isFrameSinceLastBatch() const;
    void applyCataclysm(int power);

    Ids getMaxIds() const;

    struct PendingGeometry;
    std::shared_ptr<PendingGeometry> startGeometryExtraction(GeometryBuffers const& geometryBuffers, GeometryRequest const& request);

    // Returns false if the buffers were too small. They are then larger but empty, and the extraction has to be repeated.
    bool finishGeometryExtraction(GeometryBuffers const& geometryBuffers, GeometryRequest const& request, PendingGeometry const& pendingGeometry);
    TOs getSimulationData(int2 const& rectUpperLeft, int2 const& rectLowerRight);  // DataTO is unmanaged (i.e. must be deleted by the caller)
    TOs getSelectedSimulationData(bool includeClusters);
    TOs getInspectedSimulationData(std::vector<uint64_t> entityIds);
    TOs getOverlayData(int2 const& rectUpperLeft, int2 const& rectLowerRight);
    void addAndSelectSimulationData(TOs const& to);
    void replaceSelectedObjects(TOs const& to);
    void setSimulationData(TOs const& to);
    void removeSelectedObjects(bool includeClusters);
    void relaxSelectedObjects(bool includeClusters);
    void uniformVelocitiesForSelectedObjects(bool includeClusters);
    void makeSticky(bool includeClusters);
    void removeStickiness(bool includeClusters);
    void setStatic(bool value, bool includeClusters);
    void changeInspectedSimulationData(TOs const& changeTO);
    int injectGenomeToSelectedCreatures(TOs const& to);  // to only contains 1 genome

    void applyForce(ApplyForceData const& applyData);
    void switchSelection(PointSelectionData const& switchData);
    void swapSelection(PointSelectionData const& selectionData);
    void setSelection(AreaSelectionData const& selectionData);
    SelectionShallowData getSelectionShallowData();
    void shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& shallowUpdateData);
    void removeSelection();
    void updateSelection();
    void colorSelectedObjects(unsigned char color, bool includeClusters);
    void reconnectSelectedObjects();
    void glueSelectedObjects(bool includeClusters);
    void cutConnections(float2 const& start, float2 const& end, bool onlySelected, bool includeClusters);
    void setDetached(bool value);

    void setKernelLaunchSettings(KernelLaunchSettings const& launchSettings);

    SimulationParameters getSimulationParameters() const;
    void setSimulationParameters(
        SimulationParameters const& parameters,
        SimulationParametersUpdateConfig const& updateConfig = SimulationParametersUpdateConfig::All);
    void checkAndProcessSimulationParameterChanges();

    ArraySizesForTOs estimateCapacityNeededForTO() const;

    void updateStatistics();
    void takeUpGenomesBySpawningPointsIfDue();
    StatisticsHistory const& getStatisticsHistory() const;
    void setStatisticsHistory(StatisticsHistoryData const& data);
    StatisticsEntry getStatisticsEntry();

    uint64_t getCurrentTimestep() const;
    void setCurrentTimestep(uint64_t timestep);

    void clear();

    void resizeArraysIfNecessary(ArraySizesForGpuEntities const& sizeDelta = ArraySizesForGpuEntities());

    // Simulated preview
    void initSettingsPreviewData();
    void newPreview(TOs const& to);
    void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation);
    void calcTimestepsForPreview(int numSteps, bool detailSimulation);
    uint64_t getCurrentTimestepForPreview();
    void setCurrentTimestepForPreview(uint64_t timestep);
    TOs getPreviewData();

    // Only for tests
    void testOnly_mutate(uint64_t objectId);
    void testOnly_voidUnreachableNodes(uint64_t objectId);
    void testOnly_removeUnusedGenes(uint64_t objectId);
    void testOnly_removeGeneCycles(uint64_t objectId);
    void testOnly_limitGenesWithSeparation(uint64_t objectId);
    void testOnly_createConnection(uint64_t objectId1, uint64_t objectId2);
    void testOnly_createConnectionWithAbsAngle(uint64_t objectId1, uint64_t objectId2, float desiredDistance, float desiredAbsAngle1, float desiredAbsAngle2);
    void testOnly_cleanupAfterTimestep();
    void testOnly_cleanupAfterDataManipulation();
    void testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta);
    static void testOnly_setAvailableMemory(uint64_t bytes);
    bool testOnly_isDataValid();
    void testOnly_calcTimestepWithCellTypeFunctions();
    void testOnly_calcTimestepWithCellTypeFunctionsForPreview(bool detailSimulation);
    void testOnly_zeroTransferData();

private:
    void initCuda();

    void syncAndCheck();
    TOs uploadData(TOs const& to, ArraySizesForGpuEntities const& replacedSizes = ArraySizesForGpuEntities());  // Also provides the space for adding it
    TOs downloadToUnmanagedData(TOs const& cudaTO);
    void copyDataTOtoGpu(TOs const& cudaTO, TOs const& to);
    void copyDataTOtoHost(TOs const& to, TOs const& cudaTO);
    void calcTimestepsInternal(uint64_t timesteps, bool forceUpdateStatistics, bool forceCellFunctionExecution);
    void finishAvailableResults();
    void finishOldestBatch();
    void startStatisticsUpdate();
    void finishOldestStatistics();
    int calcBatchSize(uint64_t maxTimesteps, uint64_t timestep, bool forceCellFunctionExecution) const;
    int calcNumBlocksForTimesteps() const;
    struct PendingBatch;
    void updateBatchEstimates(PendingBatch const& batch, double durationInMs);
    void cleanupArraysIfNecessary(TimestepResult const& result);
    void resizeArrays(ArraySizesForGpuEntities const& sizeDelta, bool memoryExhausted = false);
    void checkMemoryForTransfer() const;

    // Adds the launch configuration, the entity counts and the occupancy of the fluid kernel to the profiling
    // report; no-op outside debug mode
    void reportProfilingContext();

    SimulationData getSimulationDataPtrCopy() const;

    GpuInfo _gpuInfo;

    mutable std::mutex _mutexForSimulationParameters;
    std::optional<SimulationParameters> _newSimulationParameters;
    SimulationParametersUpdateConfig _simulationParametersUpdateConfig = SimulationParametersUpdateConfig::All;

    SettingsForSimulation _settings;
    SettingsForSimulation _settingsForPreview;

    mutable std::mutex _mutexForSimulationData;
    uint64_t _simulationTimestep = 0;
    std::shared_ptr<SimulationData> _cudaSimulationData;  // std::shared_ptr to prevent include in header

    // State after the last batch of timesteps
    std::optional<TimestepResult> _timestepResult;
    std::optional<double> _timestepDurationInMs;

    // Only measured for batches that directly follow another one
    std::optional<double> _timestepDurationWithoutFramesInMs;
    int _numBatchesSinceDurationMeasurement = 0;
    std::atomic<bool> _frameSinceLastBatch = false;

    bool _memoryExhausted = false;  // The arrays could not be enlarged
    bool _hasRigidSolids = false;   // Rigid solids are only created by uploads, stays set until the simulation is replaced

    std::deque<std::shared_ptr<PendingBatch>> _pendingBatches;
    std::chrono::steady_clock::time_point _lastBatchTimepoint;

    struct PendingStatistics;
    std::deque<std::shared_ptr<PendingStatistics>> _pendingStatistics;
    bool _lineageAccumulatorGCNeeded = false;
    uint32_t _numExpectedLineageEntries = 0;

    uint64_t _previewTimestep = 0;
    std::shared_ptr<SimulationData> _cudaPreviewData;

    std::shared_ptr<CudaGeometryBuffers> _cudaGeometryBuffers;
    std::shared_ptr<SelectionResult> _cudaSelectionResult;
    CudaTOProvider _cudaTOProvider;
    TOProvider _collectionTOProvider;

    mutable std::mutex _mutexForStatistics;
    StatisticsHistory _statisticsHistory;
    std::optional<StatisticsEntry> _statisticsEntry;
    std::shared_ptr<SimulationStatistics> _cudaSimulationStatistics;
    std::shared_ptr<SimulationStatistics> _cudaPreviewStatistics;
};
