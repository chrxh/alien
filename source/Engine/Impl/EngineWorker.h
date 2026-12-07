#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <Base/Definitions.h>

#include <Data/PreviewDesc.h>
#include <Data/SimulationParameters.h>
#include <Data/StatisticsHistory.h>

#include <Engine/Interface/ArraySizesForGpuEntities.h>
#include <Engine/Interface/Definitions.h>
#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/StatisticsEntry.h>
#include <Engine/Interface/SimulationWorker.h>
#include <Engine/Interface/SelectionShallowData.h>
#include <Engine/Interface/SettingsForSimulation.h>
#include <Engine/Interface/ShallowUpdateSelectionData.h>
#include <Engine/Interface/SimulationParametersUpdateConfig.h>

#include <Engine/Impl/Kernels/Definitions.h>

#include "Definitions.h"

struct ExceptionData
{
    mutable std::mutex mutex;
    std::optional<std::string> errorMessage;
};

struct TOs;

class EngineWorker : public SimulationWorker
{
    friend class EngineWorkerGuard;

public:
    void newSimulation(uint64_t timestep, SettingsForSimulation const& _settings) override;
    void clear() override;

    std::string getGpuName() const override;
    GpuUuid getGpuUuid() const override;

    bool isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const override;
    void tryCopyBuffersToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request) override;

    bool isSyncSimulationWithRendering() const override;
    void setSyncSimulationWithRendering(bool value) override;
    int getSyncSimulationWithRenderingRatio() const override;
    void setSyncSimulationWithRenderingRatio(int value) override;

    ContentDesc getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight) override;
    ContentDesc getSelectedSimulationData(bool includeClusters) override;
    ContentDesc getInspectedSimulationData(std::vector<uint64_t> objectsIds) override;
    StatisticsHistory const& getStatisticsHistory() const override;
    void setStatisticsHistory(StatisticsHistoryData const& data) override;
    StatisticsEntry getStatisticsEntry() const override;

    void addAndSelectSimulationData(ContentDesc&& dataToUpdate) override;
    void setSimulationData(ContentDesc const& dataToUpdate) override;
    void removeSelectedObjects(bool includeClusters) override;
    void relaxSelectedObjects(bool includeClusters) override;
    void uniformVelocitiesForSelectedObjects(bool includeClusters) override;
    void makeSticky(bool includeClusters) override;
    void removeStickiness(bool includeClusters) override;
    void setStatic(bool value, bool includeClusters) override;
    void changeCell(ExtendedObjectDesc const& changedCell) override;
    void changeParticle(EnergyDesc const& changedParticle) override;
    int injectGenomeToSelectedCreatures(GenomeDesc const& genome) override;

    void calcTimesteps(uint64_t timesteps) override;
    void applyCataclysm(int power) override;

    void beginShutdown() override;  // Caller should wait for termination of thread
    void endShutdown() override;

    int getTpsRestriction() const override;
    void setTpsRestriction(int value) override;

    float getTps() const override;
    uint64_t getCurrentTimestep() const override;
    void setCurrentTimestep(uint64_t value) override;

    SimulationParameters getSimulationParameters() const override;
    void setSimulationParameters(
        SimulationParameters const& parameters,
        SimulationParametersUpdateConfig const& updateConfig = SimulationParametersUpdateConfig::All) override;
    void setDebugMode(bool value) override;

    void applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius) override;

    void switchSelection(RealVector2D const& pos, float radius) override;
    void swapSelection(RealVector2D const& pos, float radius) override;
    SelectionShallowData getSelectionShallowData() override;
    void setSelection(RealVector2D const& startPos, RealVector2D const& endPos) override;
    void removeSelection() override;
    void updateSelection() override;
    void shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData) override;
    void colorSelectedObjects(unsigned char color, bool includeClusters) override;
    void reconnectSelectedObjects() override;
    void glueSelectedObjects(bool includeClusters) override;
    void cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters) override;
    void setDetached(bool value) override;

    void runThreadLoop() override;
    void checkAndThrowException() const override;
    void runSimulation() override;
    void pauseSimulation() override;
    bool isSimulationRunning() const override;

    // Simulated preview
    ContentDesc getPreviewData() override;
    void setPreviewData(ContentDesc const& description) override;
    void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation) override;
    void calcTimestepsForPreview(int numSteps, bool detailSimulation) override;
    uint64_t getCurrentTimestepForPreview() override;
    void setCurrentTimestepForPreview(uint64_t timestep) override;

    // Only for tests
    void testOnly_mutate(uint64_t objectId) override;
    void testOnly_voidUnreachableNodes(uint64_t objectId) override;
    void testOnly_removeUnusedGenes(uint64_t objectId) override;
    void testOnly_removeGeneCycles(uint64_t objectId) override;
    void testOnly_limitGenesWithSeparation(uint64_t objectId) override;
    void testOnly_createConnection(uint64_t objectId1, uint64_t objectId2) override;
    void testOnly_createConnectionWithAbsAngle(uint64_t objectId1, uint64_t objectId2, float desiredDistance, float desiredAbsAngle1, float desiredAbsAngle2) override;
    void testOnly_cleanupAfterTimestep() override;
    void testOnly_cleanupAfterDataManipulation() override;
    void testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta) override;
    bool testOnly_isDataValid() override;
    void testOnly_calcTimestepWithCellFunctions() override;
    void testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation) override;
    void testOnly_zeroTransferData() override;
    void testOnly_syncNumberGenerator() override;

private:
    void processJobs();

    void syncSimulationWithRenderingIfDesired();
    void waitAndAllowAccess(std::chrono::microseconds const& duration);
    void measureTPS(uint64_t numTimesteps = 1);
    void slowdownTPS();

    CudaSimulationFacade _simulationCudaFacade;

    // Settings
    SettingsForSimulation _settings;

    // Sync
    std::atomic<bool> _syncSimulationWithRendering{false};
    std::atomic<int> _syncSimulationWithRenderingRatio{2};
    std::atomic<int> _accessState{0};  // 0 = worker thread has access, 1 = require access from other thread, 2 = access granted to other thread
    std::atomic<bool> _isSimulationRunning{false};
    std::atomic<bool> _isPreviewRunning{false};
    std::atomic<bool> _isShutdown{false};
    ExceptionData _exceptionData;

    // Async jobs
    std::recursive_mutex _mutexForEngineWorkerGuard;
    mutable std::mutex _mutexForAsyncJobs;

    struct ApplyForceJob
    {
        RealVector2D start;
        RealVector2D end;
        RealVector2D force;
        float radius;
    };
    std::vector<ApplyForceJob> _applyForceJobs;

    // Time step measurements
    std::atomic<int> _tpsRestriction{0};  // 0 = no restriction
    std::atomic<float> _tps;
    uint64_t _timestepsSinceMeasurement = 0;
    std::optional<std::chrono::steady_clock::time_point> _measureTimepoint;
    std::optional<std::chrono::steady_clock::time_point> _slowDownTimepoint;
    std::optional<std::chrono::microseconds> _slowDownOvershot;

    // Internals
    TOProvider _collectionTOProvider;
};

class EngineWorkerGuard
{
public:
    EngineWorkerGuard(EngineWorker* worker, std::optional<std::chrono::milliseconds> const& maxDuration = std::nullopt);
    ~EngineWorkerGuard();

    bool isTimeout() const;

private:
    void checkForException(ExceptionData const& exceptionData);

    EngineWorker* _worker;

    bool _isTimeout = false;
};
