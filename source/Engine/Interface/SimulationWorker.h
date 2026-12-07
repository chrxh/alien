#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Data/Descs.h>
#include <Data/StatisticsHistory.h>

#include "ArraySizesForGpuEntities.h"
#include "Definitions.h"
#include "GeometryBuffers.h"
#include "SelectionShallowData.h"
#include "SettingsForSimulation.h"
#include "ShallowUpdateSelectionData.h"
#include "SimulationParametersUpdateConfig.h"
#include "StatisticsEntry.h"

class ContentSource;

class SimulationWorker
{
public:
    virtual ~SimulationWorker() = default;

    virtual void newSimulation(uint64_t timestep, SettingsForSimulation const& _settings) = 0;
    virtual void clear() = 0;
    virtual std::string getGpuName() const = 0;
    virtual GpuUuid getGpuUuid() const = 0;
    virtual bool isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const = 0;
    virtual void tryCopyBuffersToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request) = 0;
    virtual bool isSyncSimulationWithRendering() const = 0;
    virtual void setSyncSimulationWithRendering(bool value) = 0;
    virtual int getSyncSimulationWithRenderingRatio() const = 0;
    virtual void setSyncSimulationWithRenderingRatio(int value) = 0;
    virtual ContentDesc getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight) = 0;
    virtual bool tryReadSimulationData(std::function<void(ContentDesc const&)> const&) { return false; }
    virtual bool supportsStreamedContent() const
    {
        return false;
    }
    virtual bool trySetContentSource(ContentSource const&)
    {
        return false;
    }
    virtual bool tryReadContentSource(std::function<void(ContentSource const&)> const&)
    {
        return false;
    }
    virtual ContentDesc getSelectedSimulationData(bool includeClusters) = 0;
    virtual ContentDesc getInspectedSimulationData(std::vector<uint64_t> objectsIds) = 0;
    virtual StatisticsHistory const& getStatisticsHistory() const = 0;
    virtual void setStatisticsHistory(StatisticsHistoryData const& data) = 0;
    virtual StatisticsEntry getStatisticsEntry() const = 0;
    virtual void addAndSelectSimulationData(ContentDesc&& dataToUpdate) = 0;
    virtual void setSimulationData(ContentDesc const& dataToUpdate) = 0;
    virtual void setSimulationDataOwned(ContentDesc dataToUpdate) { setSimulationData(dataToUpdate); }
    virtual void removeSelectedObjects(bool includeClusters) = 0;
    virtual void relaxSelectedObjects(bool includeClusters) = 0;
    virtual void uniformVelocitiesForSelectedObjects(bool includeClusters) = 0;
    virtual void makeSticky(bool includeClusters) = 0;
    virtual void removeStickiness(bool includeClusters) = 0;
    virtual void setStatic(bool value, bool includeClusters) = 0;
    virtual void changeCell(ExtendedObjectDesc const& changedCell) = 0;
    virtual void changeParticle(EnergyDesc const& changedParticle) = 0;
    virtual int injectGenomeToSelectedCreatures(GenomeDesc const& genome) = 0;
    virtual void calcTimesteps(uint64_t timesteps) = 0;
    virtual void applyCataclysm(int power) = 0;
    virtual void beginShutdown() = 0;
    virtual void endShutdown() = 0;
    virtual int getTpsRestriction() const = 0;
    virtual void setTpsRestriction(int value) = 0;
    virtual float getTps() const = 0;
    virtual uint64_t getCurrentTimestep() const = 0;
    virtual void setCurrentTimestep(uint64_t value) = 0;
    virtual SimulationParameters getSimulationParameters() const = 0;
    virtual void setSimulationParameters(
        SimulationParameters const& parameters,
        SimulationParametersUpdateConfig const& updateConfig = SimulationParametersUpdateConfig::All) = 0;
    virtual void setDebugMode(bool value) = 0;
    virtual void applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius) = 0;
    virtual void switchSelection(RealVector2D const& pos, float radius) = 0;
    virtual void swapSelection(RealVector2D const& pos, float radius) = 0;
    virtual SelectionShallowData getSelectionShallowData() = 0;
    virtual void setSelection(RealVector2D const& startPos, RealVector2D const& endPos) = 0;
    virtual void removeSelection() = 0;
    virtual void updateSelection() = 0;
    virtual void shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData) = 0;
    virtual void colorSelectedObjects(unsigned char color, bool includeClusters) = 0;
    virtual void reconnectSelectedObjects() = 0;
    virtual void glueSelectedObjects(bool includeClusters) = 0;
    virtual void cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters) = 0;
    virtual void setDetached(bool value) = 0;
    virtual void runThreadLoop() = 0;
    virtual void checkAndThrowException() const = 0;
    virtual void runSimulation() = 0;
    virtual void pauseSimulation() = 0;
    virtual bool isSimulationRunning() const = 0;
    virtual ContentDesc getPreviewData() = 0;
    virtual void setPreviewData(ContentDesc const& description) = 0;
    virtual void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation) = 0;
    virtual void calcTimestepsForPreview(int numSteps, bool detailSimulation) = 0;
    virtual uint64_t getCurrentTimestepForPreview() = 0;
    virtual void setCurrentTimestepForPreview(uint64_t timestep) = 0;
    virtual void testOnly_mutate(uint64_t objectId) = 0;
    virtual void testOnly_voidUnreachableNodes(uint64_t objectId) = 0;
    virtual void testOnly_removeUnusedGenes(uint64_t objectId) = 0;
    virtual void testOnly_removeGeneCycles(uint64_t objectId) = 0;
    virtual void testOnly_limitGenesWithSeparation(uint64_t objectId) = 0;
    virtual void testOnly_createConnection(uint64_t objectId1, uint64_t objectId2) = 0;
    virtual void
    testOnly_createConnectionWithAbsAngle(uint64_t objectId1, uint64_t objectId2, float desiredDistance, float desiredAbsAngle1, float desiredAbsAngle2) = 0;
    virtual void testOnly_cleanupAfterTimestep() = 0;
    virtual void testOnly_cleanupAfterDataManipulation() = 0;
    virtual void testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta) = 0;
    virtual bool testOnly_isDataValid() = 0;
    virtual void testOnly_calcTimestepWithCellFunctions() = 0;
    virtual void testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation) = 0;
    virtual void testOnly_zeroTransferData() = 0;
    virtual void testOnly_syncNumberGenerator() = 0;
};

std::unique_ptr<SimulationWorker> createSimulationWorker();
