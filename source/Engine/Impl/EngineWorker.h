#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <Base/AlienExceptions.h>
#include <Base/Definitions.h>

#include <Data/PreviewDesc.h>
#include <Data/SimulationParameters.h>
#include <Data/StatisticsHistory.h>

#include <Engine/Interface/ArraySizesForGpuEntities.h>
#include <Engine/Interface/Definitions.h>
#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/StatisticsEntry.h>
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
    std::optional<MemoryAllocationException> memoryException;  // The simulation is only paused
};

struct TOs;

class EngineWorker
{
    friend class EngineWorkerGuard;

public:
    void newSimulation(uint64_t timestep, SettingsForSimulation const& _settings);
    void clear();

    std::string getGpuName() const;
    GpuUuid getGpuUuid() const;
    bool isGpuSlow() const;

    bool isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const;
    void tryCopyBuffersFromCudaToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request);

    bool isSyncSimulationWithRendering() const;
    void setSyncSimulationWithRendering(bool value);
    int getSyncSimulationWithRenderingRatio() const;
    void setSyncSimulationWithRenderingRatio(int value);

    ContentDesc getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight);
    ContentDesc getSelectedSimulationData(bool includeClusters);
    ContentDesc getInspectedSimulationData(std::vector<uint64_t> objectsIds);
    StatisticsHistory const& getStatisticsHistory() const;
    void setStatisticsHistory(StatisticsHistoryData const& data);
    StatisticsEntry getStatisticsEntry() const;

    void addAndSelectSimulationData(ContentDesc&& dataToUpdate);
    void replaceSelectedObjects(ContentDesc&& newData);
    void setSimulationData(ContentDesc const& dataToUpdate);
    void removeSelectedObjects(bool includeClusters);
    void relaxSelectedObjects(bool includeClusters);
    void uniformVelocitiesForSelectedObjects(bool includeClusters);
    void makeSticky(bool includeClusters);
    void removeStickiness(bool includeClusters);
    void setStatic(bool value, bool includeClusters);
    void changeCell(ExtendedObjectDesc const& changedCell);
    void changeParticle(EnergyDesc const& changedParticle);
    void changeSpawningPoint(SpawningPointDesc const& changedSpawningPoint);
    int injectGenomeToSelectedCreatures(GenomeDesc const& genome);

    void calcTimesteps(uint64_t timesteps);
    void applyCataclysm(int power);

    void beginShutdown();  // Caller should wait for termination of thread
    void endShutdown();

    int getTpsRestriction() const;
    void setTpsRestriction(int value);

    float getTps() const;
    uint64_t getCurrentTimestep() const;
    void setCurrentTimestep(uint64_t value);

    SimulationParameters getSimulationParameters() const;
    void setSimulationParameters(
        SimulationParameters const& parameters,
        SimulationParametersUpdateConfig const& updateConfig = SimulationParametersUpdateConfig::All);
    void setDebugMode(bool value);

    void applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius);

    void switchSelection(RealVector2D const& pos, float radius);
    void swapSelection(RealVector2D const& pos, float radius);
    SelectionShallowData getSelectionShallowData();
    void setSelection(RealVector2D const& startPos, RealVector2D const& endPos);
    void removeSelection();
    void updateSelection();
    void shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData);
    void colorSelectedObjects(unsigned char color, bool includeClusters);
    void reconnectSelectedObjects();
    void glueSelectedObjects(bool includeClusters);
    void cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters);
    void setDetached(bool value);

    void runThreadLoop();
    void checkAndThrowException();
    void runSimulation();
    void pauseSimulation();
    bool isSimulationRunning() const;

    // Simulated preview
    ContentDesc getPreviewData();
    void setPreviewData(ContentDesc const& description);
    void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation);
    void calcTimestepsForPreview(int numSteps, bool detailSimulation);
    uint64_t getCurrentTimestepForPreview();
    void setCurrentTimestepForPreview(uint64_t timestep);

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
    void testOnly_setAvailableMemory(uint64_t bytes);
    bool testOnly_isDataValid();
    void testOnly_calcTimestepWithCellFunctions();
    void testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation);
    void testOnly_zeroTransferData();
    void testOnly_syncNumberGenerator();

private:
    void processJobs();

    bool isReadyForTimesteps() const;  // The user interface would freeze if it waited for kernels that are still being compiled
    void pauseIfMemoryIsExhausted(std::function<void()> const& timestepFunc);
    void syncSimulationWithRenderingIfDesired();

    // Browsers execute all commands of the GPU one after another. If the timesteps take long, the simulation and the rendering take turns, so
    // that each frame shows a new timestep and waits for one at most.
    bool areFramesDelayedByTimesteps() const;
    void waitForNewTimesteps() const;

    void waitAndAllowAccess(std::chrono::microseconds const& duration);
    void measureTPS(uint64_t numTimesteps = 1);
    void slowdownTPS();

    CudaSimulationFacade _simulationCudaFacade;

    // Settings
    SettingsForSimulation _settings;

    // Sync
    std::atomic<bool> _syncSimulationWithRendering{false};
    std::atomic<int> _syncSimulationWithRenderingRatio{2};
    std::atomic<bool> _calculatingTimesteps{false};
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
