#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>

#include <gtest/gtest.h>

#include <Engine/Impl/SimulationFacadeImpl.h>
#include <Engine/Interface/InspectedEntityIds.h>

namespace
{
    struct WorkerState
    {
        std::mutex mutex;
        std::condition_variable condition;
        bool started = false;
        bool shutdown = false;
        bool exited = false;
        bool ended = false;
        bool destroyed = false;
        bool running = false;
        int restriction = 0;
        uint64_t timestep = 0;
        uint64_t calculated = 0;
        SettingsForSimulation settings{};
        ContentDesc content;
        IntVector2D upperLeft{};
        IntVector2D lowerRight{};
        std::vector<uint64_t> inspectedIds;
        StatisticsHistory history;
    };

    class TestWorker : public SimulationWorker
    {
    public:
        explicit TestWorker(std::shared_ptr<WorkerState> state)
            : state(std::move(state))
        {}

        ~TestWorker() override { state->destroyed = true; }

        void newSimulation(uint64_t timestep, SettingsForSimulation const& _settings) override
        {
            state->timestep = timestep;
            state->settings = _settings;
        }

        void clear() override { state->content = ContentDesc(); }

        std::string getGpuName() const override { return "Test GPU"; }

        GpuUuid getGpuUuid() const override { return {}; }

        bool isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const override
        {
            throw std::logic_error("Unexpected worker call: isRenderingInteropWorking");
        }

        void tryCopyBuffersToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request) override
        {
            throw std::logic_error("Unexpected worker call: tryCopyBuffersToRenderer");
        }

        bool isSyncSimulationWithRendering() const override { throw std::logic_error("Unexpected worker call: isSyncSimulationWithRendering"); }

        void setSyncSimulationWithRendering(bool value) override { throw std::logic_error("Unexpected worker call: setSyncSimulationWithRendering"); }

        int getSyncSimulationWithRenderingRatio() const override { throw std::logic_error("Unexpected worker call: getSyncSimulationWithRenderingRatio"); }

        void setSyncSimulationWithRenderingRatio(int value) override { throw std::logic_error("Unexpected worker call: setSyncSimulationWithRenderingRatio"); }

        ContentDesc getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight) override
        {
            state->upperLeft = rectUpperLeft;
            state->lowerRight = rectLowerRight;
            return state->content;
        }

        ContentDesc getSelectedSimulationData(bool includeClusters) override { throw std::logic_error("Unexpected worker call: getSelectedSimulationData"); }

        ContentDesc getInspectedSimulationData(std::vector<uint64_t> objectsIds) override
        {
            state->inspectedIds = std::move(objectsIds);
            return state->content;
        }

        StatisticsHistory const& getStatisticsHistory() const override { return state->history; }

        void setStatisticsHistory(StatisticsHistoryData const& data) override
        {
            std::lock_guard lock(state->history.getMutex());
            state->history.getDataRef() = data;
        }

        StatisticsEntry getStatisticsEntry() const override { return {}; }

        void addAndSelectSimulationData(ContentDesc&& dataToUpdate) override { throw std::logic_error("Unexpected worker call: addAndSelectSimulationData"); }

        void setSimulationData(ContentDesc const& dataToUpdate) override { state->content = dataToUpdate; }

        void removeSelectedObjects(bool includeClusters) override { throw std::logic_error("Unexpected worker call: removeSelectedObjects"); }

        void relaxSelectedObjects(bool includeClusters) override { throw std::logic_error("Unexpected worker call: relaxSelectedObjects"); }

        void uniformVelocitiesForSelectedObjects(bool includeClusters) override
        {
            throw std::logic_error("Unexpected worker call: uniformVelocitiesForSelectedObjects");
        }

        void makeSticky(bool includeClusters) override { throw std::logic_error("Unexpected worker call: makeSticky"); }

        void removeStickiness(bool includeClusters) override { throw std::logic_error("Unexpected worker call: removeStickiness"); }

        void setStatic(bool value, bool includeClusters) override { throw std::logic_error("Unexpected worker call: setStatic"); }

        void changeCell(ExtendedObjectDesc const& changedCell) override { throw std::logic_error("Unexpected worker call: changeCell"); }

        void changeParticle(EnergyDesc const& changedParticle) override { throw std::logic_error("Unexpected worker call: changeParticle"); }

        int injectGenomeToSelectedCreatures(GenomeDesc const& genome) override
        {
            throw std::logic_error("Unexpected worker call: injectGenomeToSelectedCreatures");
        }

        void calcTimesteps(uint64_t timesteps) override
        {
            state->timestep += timesteps;
            state->calculated += timesteps;
        }

        void applyCataclysm(int power) override { throw std::logic_error("Unexpected worker call: applyCataclysm"); }

        void beginShutdown() override
        {
            std::lock_guard lock(state->mutex);
            state->shutdown = true;
            state->condition.notify_all();
        }

        void endShutdown() override { state->ended = state->exited; }

        int getTpsRestriction() const override { return state->restriction; }

        void setTpsRestriction(int value) override { state->restriction = value; }

        float getTps() const override { return 123; }

        uint64_t getCurrentTimestep() const override { return state->timestep; }

        void setCurrentTimestep(uint64_t value) override { state->timestep = value; }

        SimulationParameters getSimulationParameters() const override { return state->settings.simulationParameters; }

        void setSimulationParameters(
            SimulationParameters const& parameters,
            SimulationParametersUpdateConfig const& updateConfig = SimulationParametersUpdateConfig::All) override
        {
            state->settings.simulationParameters = parameters;
        }

        void setDebugMode(bool value) override { throw std::logic_error("Unexpected worker call: setDebugMode"); }

        void applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius) override
        {
            throw std::logic_error("Unexpected worker call: applyForce_async");
        }

        void switchSelection(RealVector2D const& pos, float radius) override { throw std::logic_error("Unexpected worker call: switchSelection"); }

        void swapSelection(RealVector2D const& pos, float radius) override { throw std::logic_error("Unexpected worker call: swapSelection"); }

        SelectionShallowData getSelectionShallowData() override { throw std::logic_error("Unexpected worker call: getSelectionShallowData"); }

        void setSelection(RealVector2D const& startPos, RealVector2D const& endPos) override { throw std::logic_error("Unexpected worker call: setSelection"); }

        void removeSelection() override { throw std::logic_error("Unexpected worker call: removeSelection"); }

        void updateSelection() override { throw std::logic_error("Unexpected worker call: updateSelection"); }

        void shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData) override
        {
            throw std::logic_error("Unexpected worker call: shallowUpdateSelectedObjects");
        }

        void colorSelectedObjects(unsigned char color, bool includeClusters) override
        {
            throw std::logic_error("Unexpected worker call: colorSelectedObjects");
        }

        void reconnectSelectedObjects() override { throw std::logic_error("Unexpected worker call: reconnectSelectedObjects"); }

        void glueSelectedObjects(bool includeClusters) override { throw std::logic_error("Unexpected worker call: glueSelectedObjects"); }

        void cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters) override
        {
            throw std::logic_error("Unexpected worker call: cutConnections");
        }

        void setDetached(bool value) override { throw std::logic_error("Unexpected worker call: setDetached"); }

        void runThreadLoop() override
        {
            std::unique_lock lock(state->mutex);
            state->started = true;
            state->condition.notify_all();
            state->condition.wait(lock, [&] { return state->shutdown; });
            state->exited = true;
        }

        void checkAndThrowException() const override {}

        void runSimulation() override { state->running = true; }

        void pauseSimulation() override { state->running = false; }

        bool isSimulationRunning() const override { return state->running; }

        ContentDesc getPreviewData() override { throw std::logic_error("Unexpected worker call: getPreviewData"); }

        void setPreviewData(ContentDesc const& description) override { throw std::logic_error("Unexpected worker call: setPreviewData"); }

        void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation) override
        {
            throw std::logic_error("Unexpected worker call: calcTimestepsForPreview");
        }

        void calcTimestepsForPreview(int numSteps, bool detailSimulation) override
        {
            throw std::logic_error("Unexpected worker call: calcTimestepsForPreview");
        }

        uint64_t getCurrentTimestepForPreview() override { throw std::logic_error("Unexpected worker call: getCurrentTimestepForPreview"); }

        void setCurrentTimestepForPreview(uint64_t timestep) override { throw std::logic_error("Unexpected worker call: setCurrentTimestepForPreview"); }

        void testOnly_mutate(uint64_t objectId) override { throw std::logic_error("Unexpected worker call: testOnly_mutate"); }

        void testOnly_voidUnreachableNodes(uint64_t objectId) override { throw std::logic_error("Unexpected worker call: testOnly_voidUnreachableNodes"); }

        void testOnly_removeUnusedGenes(uint64_t objectId) override { throw std::logic_error("Unexpected worker call: testOnly_removeUnusedGenes"); }

        void testOnly_removeGeneCycles(uint64_t objectId) override { throw std::logic_error("Unexpected worker call: testOnly_removeGeneCycles"); }

        void testOnly_limitGenesWithSeparation(uint64_t objectId) override
        {
            throw std::logic_error("Unexpected worker call: testOnly_limitGenesWithSeparation");
        }

        void testOnly_createConnection(uint64_t objectId1, uint64_t objectId2) override
        {
            throw std::logic_error("Unexpected worker call: testOnly_createConnection");
        }

        void testOnly_createConnectionWithAbsAngle(
            uint64_t objectId1,
            uint64_t objectId2,
            float desiredDistance,
            float desiredAbsAngle1,
            float desiredAbsAngle2) override
        {
            throw std::logic_error("Unexpected worker call: testOnly_createConnectionWithAbsAngle");
        }

        void testOnly_cleanupAfterTimestep() override { throw std::logic_error("Unexpected worker call: testOnly_cleanupAfterTimestep"); }

        void testOnly_cleanupAfterDataManipulation() override { throw std::logic_error("Unexpected worker call: testOnly_cleanupAfterDataManipulation"); }

        void testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta) override
        {
            throw std::logic_error("Unexpected worker call: testOnly_resizeArrays");
        }

        bool testOnly_isDataValid() override { throw std::logic_error("Unexpected worker call: testOnly_isDataValid"); }

        void testOnly_calcTimestepWithCellFunctions() override { throw std::logic_error("Unexpected worker call: testOnly_calcTimestepWithCellFunctions"); }

        void testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation) override
        {
            throw std::logic_error("Unexpected worker call: testOnly_calcTimestepWithCellFunctionsForPreview");
        }

        void testOnly_zeroTransferData() override { throw std::logic_error("Unexpected worker call: testOnly_zeroTransferData"); }

        void testOnly_syncNumberGenerator() override { throw std::logic_error("Unexpected worker call: testOnly_syncNumberGenerator"); }

    private:
        std::shared_ptr<WorkerState> state;
    };
}

TEST(SimulationFacadeTests, rejectsMissingWorker)
{
    EXPECT_THROW(_SimulationFacadeImpl(std::unique_ptr<SimulationWorker>()), std::invalid_argument);
}

TEST(SimulationFacadeTests, inspectionLimitIsCheckedBeforeTheBackendIsCalled)
{
    auto state = std::make_shared<WorkerState>();
    state->content._objects.push_back(ObjectDesc().id(10).type(SolidDesc()));
    _SimulationFacadeImpl facade(std::make_unique<TestWorker>(state));
    auto valid = std::vector<uint64_t>(Const::MaxInspectedObjects, 10);
    EXPECT_EQ(state->content, facade.getInspectedSimulationData(valid));
    EXPECT_EQ(valid, state->inspectedIds);
    EXPECT_EQ(ContentDesc{}, facade.getInspectedSimulationData(std::vector<uint64_t>(Const::MaxInspectedObjects + 1, 20)));
    EXPECT_EQ(valid, state->inspectedIds);
}

TEST(SimulationFacadeTests, workerLifecycleJoinsBeforeResourceDestruction)
{
    auto state = std::make_shared<WorkerState>();
    {
        _SimulationFacadeImpl facade(std::make_unique<TestWorker>(state));
        SimulationParameters parameters;
        parameters.pressureStrength.value = 0.3f;
        facade.newSimulation(42, {80, 120}, parameters);
        {
            std::unique_lock lock(state->mutex);
            ASSERT_TRUE(state->condition.wait_for(lock, std::chrono::seconds(2), [&] { return state->started; }));
        }
        EXPECT_EQ(1, facade.getSessionId());
        EXPECT_EQ(42, facade.getCurrentTimestep());
        EXPECT_EQ(80, facade.getWorldSize().x);
        EXPECT_EQ(120, facade.getWorldSize().y);
        EXPECT_FLOAT_EQ(0.3f, facade.getOriginalSimulationParameters().pressureStrength.value);
        facade.runSimulation();
        EXPECT_TRUE(facade.isSimulationRunning());
        facade.pauseSimulation();
        EXPECT_FALSE(facade.isSimulationRunning());
        facade.setRealTime(std::chrono::milliseconds(500));
        EXPECT_EQ(std::chrono::milliseconds(500), facade.getRealTime());
        facade.closeSimulation();
        EXPECT_TRUE(state->shutdown);
        EXPECT_TRUE(state->exited);
        EXPECT_TRUE(state->ended);
        EXPECT_FALSE(state->destroyed);
    }
    EXPECT_TRUE(state->destroyed);
}

TEST(SimulationFacadeTests, synchronousDataReadersUseTheSnapshotFallbackAndPropagateExceptions)
{
    auto state = std::make_shared<WorkerState>();
    _SimulationFacadeImpl facade(std::make_unique<TestWorker>(state));
    facade.newSimulation(42, {80, 120}, SimulationParameters{});
    auto content = ContentDesc().objects({ObjectDesc().id(7).pos({20, 30})});
    facade.setSimulationData(content);
    int calls = 0;
    facade.readSimulationData([&](ContentDesc const& data)
    {
        ++calls;
        EXPECT_EQ(content, data);
    });
    EXPECT_EQ(1, calls);
    EXPECT_EQ(-10, state->upperLeft.x);
    EXPECT_EQ(90, state->lowerRight.x);
    EXPECT_EQ(130, state->lowerRight.y);
    EXPECT_THROW(facade.readSimulationData([](ContentDesc const&) { throw std::runtime_error("reader failure"); }), std::runtime_error);
    facade.calcTimesteps(1);
    EXPECT_EQ(43, facade.getCurrentTimestep());
    EXPECT_EQ(content, facade.getSimulationData());
}

TEST(SimulationFacadeTests, forwardsDataSettingsTimeAndStatisticsThroughWorkerInterface)
{
    auto state = std::make_shared<WorkerState>();
    _SimulationFacadeImpl facade(std::make_unique<TestWorker>(state));
    SimulationParameters parameters;
    parameters.pressureStrength.value = 0.3f;
    facade.newSimulation(42, {80, 120}, parameters);
    auto content = ContentDesc().objects({ObjectDesc().id(7).pos({20, 30})});
    facade.setSimulationData(content);
    EXPECT_EQ(content, facade.getSimulationData());
    EXPECT_EQ(-10, state->upperLeft.x);
    EXPECT_EQ(90, state->lowerRight.x);
    EXPECT_EQ(130, state->lowerRight.y);
    facade.calcTimesteps(5);
    EXPECT_EQ(47, facade.getCurrentTimestep());
    EXPECT_EQ(5, state->calculated);
    facade.setCurrentTimestep(13);
    EXPECT_EQ(13, facade.getCurrentTimestep());
    EXPECT_FALSE(facade.getTpsRestriction().has_value());
    facade.setTpsRestriction(100);
    EXPECT_EQ(100, facade.getTpsRestriction());
    facade.setTpsRestriction(std::nullopt);
    EXPECT_EQ(0, state->restriction);
    parameters.pressureStrength.value = 0.7f;
    facade.setSimulationParameters(parameters);
    EXPECT_FLOAT_EQ(0.7f, facade.getSimulationParameters().pressureStrength.value);
    EXPECT_FLOAT_EQ(0.3f, facade.getOriginalSimulationParameters().pressureStrength.value);
    StatisticsHistoryData history;
    history.colors.push_back(ColorSamples{.timestep = 12});
    facade.setStatisticsHistory(history);
    EXPECT_EQ(12, facade.getStatisticsHistory().getCopiedData().colors.at(0).timestep);
    facade.clear();
    EXPECT_TRUE(facade.getSimulationData().isEmpty());
    EXPECT_NO_THROW(facade.checkAndThrowException());
}

TEST(SimulationFacadeTests, ownedDataUsesTheLegacyWorkerFallbackWithoutLosingContent)
{
    auto state = std::make_shared<WorkerState>();
    _SimulationFacadeImpl facade(std::make_unique<TestWorker>(state));
    facade.newSimulation(42, {80, 120}, SimulationParameters{});
    auto content = ContentDesc().objects({ObjectDesc().id(7).pos({20, 30}).type(SolidDesc().energy(123))});
    content._energies.push_back(EnergyDesc().id(8).pos({40, 50}).energy(37));
    auto expected = content;
    facade.setSimulationDataOwned(std::move(content));
    EXPECT_EQ(expected, state->content);
    EXPECT_EQ(expected, facade.getSimulationData());
    facade.clear();
    facade._SimulationFacade::setSimulationDataOwned(std::move(expected));
    EXPECT_EQ(state->content, facade.getSimulationData());
    ASSERT_EQ(1u, state->content._objects.size());
    ASSERT_EQ(1u, state->content._energies.size());
    EXPECT_EQ(7u, state->content._objects.at(0)._id);
    EXPECT_FLOAT_EQ(37, state->content._energies.at(0)._energy);
    EXPECT_EQ(42u, facade.getCurrentTimestep());
}
