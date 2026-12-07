#include <Engine/Interface/SimulationWorker.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <unordered_map>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include <Base/GlobalSettings.h>
#include <Base/NumberGenerator.h>
#include <Base/Math.h>
#include <Base/ExitScopeGuard.h>
#include <Engine/Interface/PreviewSimulationSettings.h>
#include <Engine/Interface/InspectedEntityIds.h>
#include <Engine/Interface/SimulationGeometryExtractor.h>
#include <Engine/Interface/SimulationParameterChanges.h>
#include <Engine/Interface/SimulationSelection.h>
#include <Engine/Interface/StatisticsHistoryService.h>

#include "MetalGeometrySource.h"
#include "MetalContentSource.h"
#include "MetalSceneImport.h"
#include <Persister/Interface/ContentSnapshot.h>
#include "MetalEditData.h"
#include "MetalSelectionSource.h"
#include "MetalPhysics.h"
#include "MetalPhysicsSettingsConverter.h"
#include "MetalSceneConverter.h"
#include "MetalStatisticsCollector.h"

namespace AlienMetal
{
    namespace
    {
        auto constexpr MAX_HOST_REFRESH_STEPS = UInt(4);
        auto constexpr HOST_REFRESH_BUDGET = std::chrono::milliseconds(40);

        [[noreturn]] void unsupported(char const* operation)
        {
            throw std::runtime_error(std::string("The Metal backend does not yet implement ") + operation);
        }
    }

    class MetalSimulationWorker : public SimulationWorker
    {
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
        bool tryReadSimulationData(std::function<void(ContentDesc const&)> const& reader) override;
        bool supportsStreamedContent() const override
        {
            return true;
        }
        bool trySetContentSource(ContentSource const& source) override;
        bool tryReadContentSource(std::function<void(ContentSource const&)> const& reader) override;
        ContentDesc getSelectedSimulationData(bool includeClusters) override;
        ContentDesc getInspectedSimulationData(std::vector<uint64_t> objectsIds) override;
        StatisticsHistory const& getStatisticsHistory() const override;
        void setStatisticsHistory(StatisticsHistoryData const& data) override;
        StatisticsEntry getStatisticsEntry() const override;
        void addAndSelectSimulationData(ContentDesc&& dataToUpdate) override;
        void setSimulationData(ContentDesc const& dataToUpdate) override;
        void setSimulationDataOwned(ContentDesc dataToUpdate) override;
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
        void beginShutdown() override;
        void endShutdown() override;
        int getTpsRestriction() const override;
        void setTpsRestriction(int value) override;
        float getTps() const override;
        uint64_t getCurrentTimestep() const override;
        void setCurrentTimestep(uint64_t value) override;
        SimulationParameters getSimulationParameters() const override;
        void setSimulationParameters(SimulationParameters const& parameters, SimulationParametersUpdateConfig const& updateConfig) override;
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
        ContentDesc getPreviewData() override;
        void setPreviewData(ContentDesc const& description) override;
        void calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation) override;
        void calcTimestepsForPreview(int numSteps, bool detailSimulation) override;
        uint64_t getCurrentTimestepForPreview() override;
        void setCurrentTimestepForPreview(uint64_t timestep) override;
        void testOnly_mutate(uint64_t objectId) override;
        void testOnly_voidUnreachableNodes(uint64_t objectId) override;
        void testOnly_removeUnusedGenes(uint64_t objectId) override;
        void testOnly_removeGeneCycles(uint64_t objectId) override;
        void testOnly_limitGenesWithSeparation(uint64_t objectId) override;
        void testOnly_createConnection(uint64_t objectId1, uint64_t objectId2) override;
        void testOnly_createConnectionWithAbsAngle(
            uint64_t objectId1,
            uint64_t objectId2,
            float desiredDistance,
            float desiredAbsAngle1,
            float desiredAbsAngle2) override;
        void testOnly_cleanupAfterTimestep() override;
        void testOnly_cleanupAfterDataManipulation() override;
        void testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta) override;
        bool testOnly_isDataValid() override;
        void testOnly_calcTimestepWithCellFunctions() override;
        void testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation) override;
        void testOnly_zeroTransferData() override;
        void testOnly_syncNumberGenerator() override;

    private:
        void readContentSourceLocked(std::function<void(ContentSource const&)> const& reader);

        struct ReadState
        {
            uint64_t generation = 0;
            bool open = false;
            bool running = false;
            bool syncRendering = false;
            int renderRatio = 1;
            int tpsRestriction = 0;
            float tps = 0;
            uint64_t timestep = 0;
            SimulationParameters parameters;
            StatisticsEntry statistics;
            SelectionShallowData selection;
            std::exception_ptr exception;
        };

        void publishReadState()
        {
            auto state = std::make_shared<ReadState>();
            state->generation = _forceGeneration.load();
            state->running = _running;
            state->syncRendering = _syncRendering;
            state->renderRatio = _renderRatio;
            state->tpsRestriction = _tpsRestriction;
            state->tps = _tps;
            state->exception = _exception;
            state->open = _physics && !_shutdown;
            if (state->open && !state->exception)
            {
                state->timestep = _physics->getTimestep();
                state->parameters = currentParameters();
                state->statistics = _statistics;
                state->selection = _selectionShallowData;
            }
            std::lock_guard lock(_readMutex);
            _readState = std::move(state);
        }

        std::shared_ptr<ReadState const> readState() const
        {
            std::lock_guard lock(_readMutex);
            return _readState;
        }

        std::shared_ptr<ReadState const> readSimulationState() const
        {
            auto state = readState();
            if (state->exception)
            {
                std::rethrow_exception(state->exception);
            }
            if (!state->open)
            {
                throw std::logic_error("No Metal simulation is open");
            }
            return state;
        }

        void resetTpsMeasurement()
        {
            _tps = 0;
            _measureTimepoint.reset();
            _timestepsSinceMeasurement = 0;
        }

        void measureTps(uint64_t timesteps)
        {
            auto now = std::chrono::steady_clock::now();
            if (!_measureTimepoint)
            {
                _measureTimepoint = now;
                return;
            }
            _timestepsSinceMeasurement += timesteps;
            auto seconds = std::chrono::duration<double>(now - *_measureTimepoint).count();
            if (seconds >= 0.2)
            {
                _tps = static_cast<float>(_timestepsSinceMeasurement / seconds);
                _timestepsSinceMeasurement = 0;
                _measureTimepoint = now;
            }
        }

        void refreshSelection()
        {
            MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
            _selection.retainLiveEntities(source);
            _selectionShallowData = _selection.getShallowData(
                source,
                {_settingsForSimulation.worldSizeX, _settingsForSimulation.worldSizeY},
                _settingsForSimulation.simulationParameters.borderlessRendering.value);
        }

        static PhysicsSettings makeSettings(SettingsForSimulation const& settings, uint64_t timestep)
        {
            auto result = MetalPhysicsSettingsConverter::convert({settings.worldSizeX, settings.worldSizeY}, settings.simulationParameters, timestep);
            result.enableGenomeMutation = true;
            result.collectStatistics = true;
            return result;
        }

        static PhysicsSettings makePreviewSettings(uint64_t timestep, bool detail, bool force)
        {
            auto settings = createPreviewSimulationSettings();
            auto result = MetalPhysicsSettingsConverter::convert({settings.worldSizeX, settings.worldSizeY}, settings.simulationParameters, timestep);
            result.enableGenomeMutation = true;
            result.previewConstructorPreparation = true;
            result.previewSimulation = true;
            result.detailedPreviewSimulation = detail;
            result.forceCellFunctionExecution = force;
            result.previewCellDecay = true;
            result.enableSensors = false;
            result.enableAttackers = false;
            result.enableInjectors = false;
            result.enableDepots = false;
            result.enableCommunication = false;
            result.enableReconnectors = false;
            result.enableDetonators = false;
            result.enableDigestorConversion = false;
            return result;
        }

        static void uploadScene(MetalPhysics& physics, SceneBuffers buffers)
        {
            physics.setScene(std::move(buffers));
        }

        static ContentDesc readScene(
            MetalPhysics const& physics,
            ContentDesc description,
            MetalSceneConverter::ObjectMetadata const* objectMetadata = nullptr)
        {
            auto view = physics.getSceneView();
            return MetalSceneConverter::updateOwnedScene(std::move(description), view, physics.getEnergyIds(), true, objectMetadata);
        }

        void preparePreview(bool detail, bool force)
        {
            requireSimulation();
            if (_previewException)
            {
                std::rethrow_exception(_previewException);
            }
            if (!_previewPhysics)
            {
                _previewPhysics = std::make_unique<MetalPhysics>(makePreviewSettings(_previewTimestep, detail, force));
                _previewDetailed = detail;
                _previewForced = force;
            }
            else if (_previewDetailed != detail || _previewForced != force)
            {
                _previewPhysics->updateSettings(makePreviewSettings(_previewTimestep, detail, force));
                _previewDetailed = detail;
                _previewForced = force;
            }
        }

        void stepPreview()
        {
            if (_previewTimestep == std::numeric_limits<uint64_t>::max())
            {
                throw std::overflow_error("The Metal preview timestep is exhausted");
            }
            try
            {
                _previewPhysics->step();
                _previewTimestep = _previewPhysics->getTimestep();
            }
            catch (...)
            {
                _previewException = std::current_exception();
                throw;
            }
        }

        void refreshPreview()
        {
            try
            {
                _previewDescription = readScene(*_previewPhysics, std::move(_previewDescription));
            }
            catch (...)
            {
                _previewException = std::current_exception();
                throw;
            }
        }

        void requireSimulation() const
        {
            if (_exception)
            {
                std::rethrow_exception(_exception);
            }
            if (!_physics || _shutdown)
            {
                throw std::logic_error("No Metal simulation is open");
            }
        }

        SimulationParameters currentParameters() const
        {
            auto result = _settingsForSimulation.simulationParameters;
            result.externalEnergy.value = _physics->getExternalEnergy();
            auto layers = _physics->getLayerPositions();
            for (size_t i = 0; i < layers.size(); ++i)
            {
                auto position = layers.at(i);
                result.layerPosition.layerValues[i] = {position.x, position.y};
            }
            auto sources = _physics->getSourcePositions();
            for (size_t i = 0; i < sources.size(); ++i)
            {
                auto position = sources.at(i);
                result.sourcePosition.sourceValues[i] = {position.x, position.y};
            }
            return result;
        }

        std::vector<LineageEventTotals> eventTotals() const
        {
            auto result = _eventOffsets;
            auto current = _physics->getLineageEventTotals();
            result.insert(result.end(), current.begin(), current.end());
            return result;
        }

        void replaceData(ContentDesc const& content, ContentDesc* owned = nullptr, bool preserveRuntime = false)
        {
            auto settings = _settingsForSimulation;
            settings.simulationParameters = currentParameters();
            auto physics = std::make_unique<MetalPhysics>(makeSettings(settings, _physics->getTimestep()));
            {
                auto buffers = MetalSceneConverter::toBuffers(content);
                uploadScene(*physics, std::move(buffers));
            }
            if (preserveRuntime)
            {
                physics->preserveEditRuntime(*_physics);
            }
            auto count = content._objects.size();
            ContentDesc description;
            if (owned != nullptr)
            {
                description = std::move(*owned);
            }
            constexpr std::size_t MAX_INITIAL_GROWTH_SPARE = 65536;
            auto spare = std::min(count / 4, MAX_INITIAL_GROWTH_SPARE);
            description._objects.reserve(std::min(std::size_t(INVALID_INDEX), count + spare));
            if (owned == nullptr)
            {
                description._objects = content._objects;
                description._energies = content._energies;
                description._creatures = content._creatures;
                description._genomes = content._genomes;
            }
            description = readScene(*physics, std::move(description));
            auto objectMetadata = MetalSceneConverter::captureObjectMetadata(description);
            auto totals = eventTotals();
            if (!preserveRuntime)
            {
                invalidateForceJobs();
            }
            _objectMetadata = std::move(objectMetadata);
            _physics = std::move(physics);
            _description = std::move(description);
            _sceneObjectsDiscarded = false;
            _sceneDirty = false;
            _eventOffsets = std::move(totals);
            _settingsForSimulation = settings;
            _selection.clear();
            updateHostServices();
            _geometryExtractor.reset(_description);
            publishReadState();
        }

        void discardSceneObjects()
        {
            if (!_sceneObjectsDiscarded)
            {
                _objectMetadata = MetalSceneConverter::captureObjectMetadata(_description);
                std::vector<ObjectDesc>().swap(_description._objects);
                _sceneObjectsDiscarded = true;
            }
            _sceneDirty = true;
        }

        void finishIncrementalEdit()
        {
            _sceneDirty = true;
            _geometryDirty = true;
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
            publishReadState();
        }

        void editTopology(TopologyEdit const& edit)
        {
            auto view = _physics->getSceneView();
            std::vector<UInt> selected;
            selected.reserve(view.particles.size());
            for (auto const& object : view.objectEnergies)
            {
                selected.push_back(_selection.getObjectSelection(object.id));
            }
            _physics->editTopology(selected, edit);
            MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
            _selection.update(source);
            _sceneDirty = true;
            _geometryDirty = true;
            refreshSelection();
            publishReadState();
        }

        void invalidateForceJobs()
        {
            std::lock_guard lock(_forceMutex);
            _forceJobs.clear();
            _forceJobCount.store(0);
            _forceGeneration.fetch_add(1);
        }

        void processForceJobs()
        {
            std::vector<DragForce> jobs;
            {
                std::lock_guard lock(_forceMutex);
                jobs.swap(_forceJobs);
                _forceJobCount.store(0);
            }
            for (auto const& job : jobs)
            {
                _physics->applyForce(job);
            }
            if (!jobs.empty())
            {
                _sceneDirty = true;
                _geometryDirty = true;
                refreshSelection();
                publishReadState();
            }
        }

        void refreshScene()
        {
            if (!_sceneDirty)
            {
                return;
            }
            auto start = _profileSteps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            try
            {
                auto metadata = _sceneObjectsDiscarded ? &_objectMetadata : nullptr;
                _description = readScene(*_physics, std::move(_description), metadata);
                _sceneObjectsDiscarded = false;
                _sceneDirty = false;
                auto converted = _profileSteps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                updateHostServices();
                if (_profileSteps)
                {
                    std::clog << "metal_scene_profile conversion_ms=" << std::chrono::duration<double, std::milli>(converted - start).count()
                              << " host_services_ms=" << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - converted).count()
                              << " object_capacity=" << _description._objects.capacity() << '\n';
                }
            }
            catch (...)
            {
                _exception = std::current_exception();
                _running = false;
                resetTpsMeasurement();
                publishReadState();
                throw;
            }
        }

        void updateHostServices()
        {
            _geometryDirty = true;
            _geometryEnergyOrder.clear();
            _geometryEnergyOrder.reserve(_description._energies.size());
            for (auto const& energy : _description._energies)
            {
                _geometryEnergyOrder.push_back(energy._id);
            }
            _geometryExtractor.updateScene(_description);
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
        }

        std::pair<std::vector<UInt>, std::vector<UInt>> selectedIndices(bool includeClusters) const
        {
            auto view = _physics->getSceneView();
            std::vector<UInt> objects;
            std::vector<UInt> energies;
            for (std::size_t i = 0; i < view.particles.size(); ++i)
            {
                auto selected = _selection.getObjectSelection(view.objectEnergies[i].id);
                if (selected == 1 || (includeClusters && selected == 2))
                {
                    objects.push_back(UInt(i));
                }
            }
            auto ids = _physics->getEnergyIds();
            for (std::size_t i = 0; i < ids.size(); ++i)
            {
                if (_selection.getEnergySelection(ids.at(i)))
                {
                    energies.push_back(UInt(i));
                }
            }
            return {std::move(objects), std::move(energies)};
        }

        void editSelection(SelectionEditOperation operation, UInt value, bool includeClusters, RealVector2D velocity = {})
        {
            auto [objects, energies] = selectedIndices(includeClusters);
            _physics->editSelectedEntities(objects, energies,
                {.operation = operation, .value = value, .velocity = {velocity.x, velocity.y}});
            _sceneDirty = true;
            _geometryDirty = true;
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
            publishReadState();
        }

        UInt step(UInt maxSteps = 1, bool allowPause = false)
        {
            processForceJobs();
            if (_physics->getTimestep() == std::numeric_limits<uint64_t>::max())
            {
                throw std::overflow_error("The Metal simulation timestep is exhausted");
            }
            auto start = std::chrono::steady_clock::now();
            if (!_sceneObjectsDiscarded && !_description._objects.empty())
            {
                if (_profileSteps)
                {
                    std::clog << "metal_cpu_scene_eviction_profile objects=" << _description._objects.size()
                              << " object_storage_bytes=" << _description._objects.capacity() * sizeof(ObjectDesc) << '\n';
                }
                _objectMetadata = MetalSceneConverter::captureObjectMetadata(_description);
                std::vector<ObjectDesc>().swap(_description._objects);
                _sceneObjectsDiscarded = true;
                _sceneDirty = true;
            }
            auto remaining = std::numeric_limits<uint64_t>::max() - _physics->getTimestep();
            auto historyBoundary = 10 - _physics->getTimestep() % 10;
            auto limit = std::min({uint64_t(maxSteps), uint64_t(MAX_HOST_REFRESH_STEPS), remaining, historyBoundary});
            UInt steps = 0;
            do
            {
                _physics->step();
                _sceneDirty = true;
                _geometryDirty = true;
                ++steps;
            } while (steps < limit && (!allowPause || !_pauseRequested.load()) && std::chrono::steady_clock::now() - start < HOST_REFRESH_BUDGET);
            auto physicsComplete = _profileSteps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
            if (_physics->getTimestep() % 10 == 0)
            {
                _historyService.addDataPoint(_history, _statistics, _physics->getTimestep());
            }
            publishReadState();
            if (_profileSteps)
            {
                auto complete = std::chrono::steady_clock::now();
                std::clog << "metal_worker_profile timestep=" << _physics->getTimestep() << " steps=" << steps
                          << " total_ms=" << std::chrono::duration<double, std::milli>(complete - start).count()
                          << " readback_ms=" << std::chrono::duration<double, std::milli>(complete - physicsComplete).count() << '\n';
            }
            return steps;
        }

        std::mutex _forceMutex;
        std::vector<DragForce> _forceJobs;
        std::atomic<UInt> _forceJobCount = 0;
        std::atomic<uint64_t> _forceGeneration = 0;
        mutable std::mutex _readMutex;
        std::shared_ptr<ReadState const> _readState = std::make_shared<ReadState>();
        mutable std::timed_mutex _mutex;
        std::condition_variable_any _condition;
        std::unique_ptr<MetalPhysics> _physics;
        std::unique_ptr<MetalPhysics> _previewPhysics;
        ContentDesc _previewDescription;
        std::exception_ptr _previewException;
        uint64_t _previewTimestep = 0;
        bool _previewDetailed = false;
        bool _previewForced = false;
        SettingsForSimulation _settingsForSimulation{};
        ContentDesc _description;
        bool _sceneObjectsDiscarded = false;
        MetalSceneConverter::ObjectMetadata _objectMetadata;
        std::vector<uint64_t> _geometryEnergyOrder;
        bool _sceneDirty = false;
        SimulationGeometryExtractor _geometryExtractor;
        SimulationSelection _selection;
        SelectionShallowData _selectionShallowData;
        bool _geometryDirty = true;
        std::weak_ptr<_GeometryBuffers> _renderedBuffers;
        GeometryRequest _renderedRequest{};
        StatisticsEntry _statistics;
        StatisticsHistory _history;
        StatisticsHistoryService _historyService;
        std::vector<LineageEventTotals> _eventOffsets;
        std::exception_ptr _exception;
        bool _shutdown = false;
        bool _running = false;
        std::atomic<bool> _pauseRequested = false;
        std::atomic<unsigned int> _stateReadRequests = 0;
        bool _syncRendering = false;
        int _tpsRestriction = 0;
        int _renderRatio = 1;
        float _tps = 0;
        std::optional<std::chrono::steady_clock::time_point> _measureTimepoint;
        uint64_t _timestepsSinceMeasurement = 0;
        bool _profileSteps = []
        {
            auto value = std::getenv("ALIEN_METAL_PROFILE");
            return value && std::string_view(value) == "1";
        }();
    };

    void MetalSimulationWorker::newSimulation(uint64_t timestep, SettingsForSimulation const& _settings)
    {
        std::lock_guard lock(_mutex);
        if (_physics)
        {
            throw std::logic_error("Close the Metal simulation before starting a new one");
        }
        auto config = makeSettings(_settings, timestep);
        auto physics = std::make_unique<MetalPhysics>(config);
        invalidateForceJobs();
        _settingsForSimulation = _settings;
        _physics = std::move(physics);
        _description = {};
        _sceneObjectsDiscarded = false;
        _objectMetadata = {};
        _geometryEnergyOrder.clear();
        _sceneDirty = false;
        _geometryExtractor.reset();
        _geometryDirty = true;
        _renderedBuffers.reset();
        _selection.clear();
        _selectionShallowData = {};
        _previewPhysics.reset();
        _previewDescription = {};
        _previewException = {};
        _previewTimestep = 0;
        _previewDetailed = false;
        _previewForced = false;
        _eventOffsets.clear();
        _statistics = {};
        _historyService.setStatisticsHistory(_history, {}, timestep);
        _shutdown = false;
        _pauseRequested.store(false);
        _running = false;
        _exception = {};
        resetTpsMeasurement();
        publishReadState();
    }

    void MetalSimulationWorker::clear()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        replaceData({});
    }

    std::string MetalSimulationWorker::getGpuName() const
    {
        return MetalPhysics::getDefaultDeviceName();
    }

    GpuUuid MetalSimulationWorker::getGpuUuid() const
    {
        unsupported("getGpuUuid");
    }

    bool MetalSimulationWorker::isRenderingInteropWorking(GeometryBuffers const& geometryBuffers) const
    {
        return false;
    }

    void MetalSimulationWorker::tryCopyBuffersToRenderer(GeometryBuffers const& geometryBuffers, GeometryRequest const& request)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::unique_lock lock(_mutex, std::defer_lock);
        if (!lock.try_lock_for(std::chrono::milliseconds(500)))
        {
            return;
        }
        requireSimulation();
        if (!geometryBuffers || geometryBuffers->isMemoryShareable())
        {
            throw std::invalid_argument("Host geometry extraction requires non-shared geometry buffers");
        }
        auto const& previous = _renderedRequest;
        auto sameRequest = previous.visibleWorldRect.topLeft == request.visibleWorldRect.topLeft
            && previous.visibleWorldRect.bottomRight == request.visibleWorldRect.bottomRight && previous.shadowGrid.origin == request.shadowGrid.origin
            && previous.shadowGrid.nodeDistance == request.shadowGrid.nodeDistance && previous.shadowGrid.size == request.shadowGrid.size;
        if (_geometryDirty || _renderedBuffers.lock() != geometryBuffers || !sameRequest)
        {
            auto view = _physics->getSceneView();
            auto energyIds = _physics->getEnergyIds();
            MetalGeometrySource source(view, energyIds, _selection, _objectMetadata.fluidGlow, _geometryEnergyOrder);
            auto settings = _settingsForSimulation;
            settings.simulationParameters = currentParameters();
            _geometryExtractor.copySource(geometryBuffers, source, settings, _physics->getTimestep(), request);
            _renderedBuffers = geometryBuffers;
            _renderedRequest = request;
            _geometryDirty = false;
        }
        if (_running && _syncRendering)
        {
            auto ratio = _renderRatio;
            uint64_t steps = 0;
            try
            {
                while (steps < uint64_t(ratio) && _running && _syncRendering && !_shutdown && !_pauseRequested.load())
                {
                    auto stepStart = std::chrono::steady_clock::now();
                    auto limit = _tpsRestriction > 0 ? UInt(1) : UInt(std::min<uint64_t>(MAX_HOST_REFRESH_STEPS, ratio - steps));
                    steps += step(limit, true);
                    if (_tpsRestriction > 0)
                    {
                        auto restriction = _tpsRestriction;
                        _condition.wait_until(
                            lock,
                            stepStart + std::chrono::duration<double>(1.0 / restriction),
                            [&] { return _shutdown || !_running || !_syncRendering || _pauseRequested.load() || _tpsRestriction != restriction; });
                    }
                }
            }
            catch (...)
            {
                _exception = std::current_exception();
                _running = false;
                resetTpsMeasurement();
                publishReadState();
                throw;
            }
            measureTps(steps);
            publishReadState();
        }
    }

    bool MetalSimulationWorker::isSyncSimulationWithRendering() const
    {
        return readState()->syncRendering;
    }

    void MetalSimulationWorker::setSyncSimulationWithRendering(bool value)
    {
        std::lock_guard lock(_mutex);
        _syncRendering = value;
        publishReadState();
        _condition.notify_all();
    }

    int MetalSimulationWorker::getSyncSimulationWithRenderingRatio() const
    {
        return readState()->renderRatio;
    }

    void MetalSimulationWorker::setSyncSimulationWithRenderingRatio(int value)
    {
        if (value < 0)
        {
            throw std::invalid_argument("The rendering synchronization ratio must be nonnegative");
        }
        std::lock_guard lock(_mutex);
        _renderRatio = value;
        publishReadState();
    }

    bool MetalSimulationWorker::tryReadContentSource(std::function<void(ContentSource const&)> const& reader)
    {
        std::lock_guard lock(_mutex);
        readContentSourceLocked(reader);
        return true;
    }

    void MetalSimulationWorker::readContentSourceLocked(std::function<void(ContentSource const&)> const& reader)
    {
        requireSimulation();
        processForceJobs();
        discardSceneObjects();
        auto view = _physics->getSceneView();
        SceneView metadata;
        metadata.creatureStates = view.creatureStates;
        metadata.genomeStates = view.genomeStates;
        metadata.genomeNodes = view.genomeNodes;
        metadata.genomeGenes = view.genomeGenes;
        metadata.genomeEntries = view.genomeEntries;
        metadata.genomeConstructors = view.genomeConstructors;
        _description._energies.clear();
        try
        {
            _description = MetalSceneConverter::updateOwnedScene(std::move(_description), metadata, {}, true);
        }
        catch (...)
        {
            _exception = std::current_exception();
            _running = false;
            resetTpsMeasurement();
            publishReadState();
            throw;
        }
        MetalContentSource source(_description, _objectMetadata, view, _physics->getEnergyIds(), _geometryEnergyOrder);
        if (_profileSteps)
        {
            std::clog << "metal_streamed_read objects=" << source.getNumObjects() << " batch_size=" << MetalContentSource::OBJECT_BATCH_SIZE
                      << " full_scene_rebuild=0\n";
        }
        reader(source);
    }

    bool MetalSimulationWorker::tryReadSimulationData(std::function<void(ContentDesc const&)> const& reader)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        refreshScene();
        auto selection = MetalSceneConverter::selectLiveMetadata(_description);
        ContentDesc live;
        live._creatures.reserve(selection.creatures.size());
        live._genomes.reserve(selection.genomes.size());
        static_assert(std::is_nothrow_move_constructible_v<CreatureDesc> && std::is_nothrow_move_assignable_v<CreatureDesc>);
        static_assert(std::is_nothrow_move_constructible_v<GenomeDesc> && std::is_nothrow_move_assignable_v<GenomeDesc>);
        for (auto index : selection.creatures)
        {
            live._creatures.push_back(std::move(_description._creatures.at(index)));
        }
        for (auto index : selection.genomes)
        {
            live._genomes.push_back(std::move(_description._genomes.at(index)));
        }
        live._objects.swap(_description._objects);
        live._energies.swap(_description._energies);
        struct RestoreScene
        {
            ContentDesc& owner;
            ContentDesc& live;
            LiveSceneMetadata const& selection;

            ~RestoreScene() noexcept
            {
                for (std::size_t i = 0; i < selection.creatures.size(); ++i)
                {
                    owner._creatures.at(selection.creatures.at(i)) = std::move(live._creatures.at(i));
                }
                for (std::size_t i = 0; i < selection.genomes.size(); ++i)
                {
                    owner._genomes.at(selection.genomes.at(i)) = std::move(live._genomes.at(i));
                }
                live._objects.swap(owner._objects);
                live._energies.swap(owner._energies);
            }
        } restore{_description, live, selection};
        reader(live);
        return true;
    }

    ContentDesc MetalSimulationWorker::getSimulationData(IntVector2D const& rectUpperLeft, IntVector2D const& rectLowerRight)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        refreshScene();
        auto result = _description;
        auto outside = [&](RealVector2D const& pos)
        {
            auto wrap = [](float value, int size)
            {
                auto wrapped = std::fmod(value, static_cast<float>(size));
                return wrapped < 0 ? wrapped + size : wrapped;
            };
            auto x = wrap(pos.x, _settingsForSimulation.worldSizeX);
            auto y = wrap(pos.y, _settingsForSimulation.worldSizeY);
            return x < rectUpperLeft.x || y < rectUpperLeft.y || x > rectLowerRight.x || y > rectLowerRight.y;
        };
        std::erase_if(result._objects, [&](auto const& object) { return outside(object._pos); });
        std::erase_if(result._energies, [&](auto const& energy) { return outside(energy._pos); });
        std::unordered_set<uint64_t> ids;
        for (auto const& object : result._objects)
        {
            ids.insert(object._id);
        }
        for (auto& object : result._objects)
        {
            std::vector<ConnectionDesc> connections;
            float droppedAngle = 0;
            for (auto connection : object._connections)
            {
                if (!ids.contains(connection._objectId))
                {
                    droppedAngle += connection._angleFromPrevious;
                    continue;
                }
                connection._angleFromPrevious += droppedAngle;
                connections.push_back(connection);
                droppedAngle = 0;
            }
            if (!connections.empty())
            {
                connections.front()._angleFromPrevious += droppedAngle;
            }
            object._connections = std::move(connections);
        }
        return MetalSceneConverter::getLiveScene(std::move(result));
    }

    ContentDesc MetalSimulationWorker::getSelectedSimulationData(bool includeClusters)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (_selectionShallowData.numClusterCells == 0 && _selectionShallowData.numEnergyParticles == 0)
        {
            return {};
        }
        if (!_sceneDirty && !_sceneObjectsDiscarded)
        {
            return _selection.getSelectedData(_description, includeClusters);
        }
        auto view = _physics->getSceneView();
        std::vector<UInt> objects;
        std::vector<uint64_t> energies;
        for (size_t i = 0; i < view.particles.size(); ++i)
        {
            auto state = _selection.getObjectSelection(view.objectEnergies[i].id);
            if (state == 1 || (includeClusters && state == 2))
            {
                objects.push_back(UInt(i));
            }
        }
        for (auto id : _physics->getEnergyIds())
        {
            if (_selection.getEnergySelection(id))
            {
                energies.push_back(id);
            }
        }
        if (objects.empty() && energies.empty())
        {
            return {};
        }
        return MetalSceneConverter::getSubsetScene(_description, _objectMetadata, view, _physics->getEnergyIds(), objects, energies);
    }

    ContentDesc MetalSimulationWorker::getInspectedSimulationData(std::vector<uint64_t> objectsIds)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (_sceneObjectsDiscarded || (_sceneDirty && _description._objects.empty()))
        {
            if (objectsIds.size() > Const::MaxInspectedObjects)
            {
                return {};
            }
            auto end = std::ranges::find(objectsIds, Const::MaxInspectedObjects_Break);
            auto requested = std::span<uint64_t const>(objectsIds.begin(), end);
            if (requested.empty())
            {
                return {};
            }
            auto indices = _physics->getInspectionObjectIndices(requested);
            return MetalSceneConverter::getInspectedScene(_description, _objectMetadata, _physics->getSceneView(), _physics->getEnergyIds(), objectsIds,
                std::span<UInt const>(indices));
        }
        refreshScene();
        return SimulationSelection::getInspectedData(_description, objectsIds);
    }

    StatisticsHistory const& MetalSimulationWorker::getStatisticsHistory() const
    {
        return _history;
    }

    void MetalSimulationWorker::setStatisticsHistory(StatisticsHistoryData const& data)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        _historyService.setStatisticsHistory(_history, data, _physics->getTimestep());
    }

    StatisticsEntry MetalSimulationWorker::getStatisticsEntry() const
    {
        return readSimulationState()->statistics;
    }

    void MetalSimulationWorker::addAndSelectSimulationData(ContentDesc&& dataToUpdate)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (dataToUpdate.isEmpty())
        {
            return;
        }
        auto nextId = _physics->getNextEntityId();
        if (nextId == 0)
        {
            throw std::overflow_error("Metal entity IDs are exhausted");
        }
        NumberGenerator::get().adaptMaxEntityId(nextId - 1);
        dataToUpdate.assignNewEntityIds();
        std::vector<uint64_t> objects;
        std::vector<uint64_t> energies;
        for (auto const& object : dataToUpdate._objects)
        {
            objects.push_back(object._id);
        }
        for (auto const& energy : dataToUpdate._energies)
        {
            energies.push_back(energy._id);
        }
        processForceJobs();
        auto buffers = MetalSceneConverter::toBuffers(dataToUpdate);
        auto metadata = MetalSceneConverter::captureObjectMetadata(dataToUpdate);
        discardSceneObjects();
        _objectMetadata.cells.reserve(_objectMetadata.cells.size() + metadata.cells.size());
        _objectMetadata.fluidGlow.reserve(_objectMetadata.fluidGlow.size() + metadata.fluidGlow.size());
        _description._creatures.reserve(_description._creatures.size() + dataToUpdate._creatures.size());
        _description._genomes.reserve(_description._genomes.size() + dataToUpdate._genomes.size());
        _physics->appendScene(std::move(buffers));
        _objectMetadata.cells.merge(metadata.cells);
        _objectMetadata.fluidGlow.merge(metadata.fluidGlow);
        for (auto& creature : dataToUpdate._creatures)
        {
            _description._creatures.push_back(std::move(creature));
        }
        for (auto& genome : dataToUpdate._genomes)
        {
            _description._genomes.push_back(std::move(genome));
        }
        _geometryDirty = true;
        _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
        MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
        _selection.selectIds(source, objects, energies);
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::setSimulationData(ContentDesc const& dataToUpdate)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        replaceData(dataToUpdate);
    }

    void MetalSimulationWorker::setSimulationDataOwned(ContentDesc dataToUpdate)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        replaceData(dataToUpdate, &dataToUpdate);
    }

    bool MetalSimulationWorker::trySetContentSource(ContentSource const& source)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        processForceJobs();
        discardSceneObjects();
        auto settings = _settingsForSimulation;
        settings.simulationParameters = currentParameters();
        auto timestep = _physics->getTimestep();
        auto configuration = makeSettings(settings, timestep);
        MetalSceneImport prepared(source, configuration);
        std::shared_ptr<ContentSnapshot> backup;
        auto view = _physics->getSceneView();
        if (!view.particles.empty() || !view.energies.empty() || !view.creatureStates.empty() || !view.genomeStates.empty())
        {
            readContentSourceLocked([&](ContentSource const& old) { backup = ContentSnapshot::create(old); });
        }
        auto totals = eventTotals();
        auto install = [&](MetalSceneImport& input)
        {
            _physics.reset();
            _description = {};
            _objectMetadata = {};
            _geometryExtractor.reset({});
            _physics = std::make_unique<MetalPhysics>(configuration);
            input.upload(*_physics);
            _description = input.takeMetadata();
            _objectMetadata = input.takeObjectMetadata();
            _sceneObjectsDiscarded = true;
            _sceneDirty = true;
            _geometryDirty = true;
            _settingsForSimulation = settings;
            _eventOffsets = totals;
            _selection.clear();
            invalidateForceJobs();
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
            publishReadState();
        };
        try
        {
            install(prepared);
        }
        catch (...)
        {
            auto failure = std::current_exception();
            try
            {
                _physics.reset();
                if (backup)
                {
                    auto previous = backup->readSource();
                    MetalSceneImport recovery(*previous, configuration);
                    install(recovery);
                }
                else
                {
                    _physics = std::make_unique<MetalPhysics>(configuration);
                    publishReadState();
                }
            }
            catch (...)
            {
                _exception = std::current_exception();
                _running = false;
                resetTpsMeasurement();
                publishReadState();
            }
            std::rethrow_exception(failure);
        }
        if (_profileSteps)
        {
            std::clog << "metal_streamed_restore objects=" << source.getNumObjects() << " batch_size=" << MetalSceneImport::BATCH_SIZE
                      << " full_scene_rebuild=0 old_world_released=1\n";
        }
        return true;
    }

    void MetalSimulationWorker::removeSelectedObjects(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        auto [objects, energies] = selectedIndices(includeClusters);
        if (objects.empty() && energies.empty())
        {
            return;
        }
        if (!_sceneObjectsDiscarded && !_description._objects.empty())
        {
            _objectMetadata = MetalSceneConverter::captureObjectMetadata(_description);
            std::vector<ObjectDesc>().swap(_description._objects);
            _sceneObjectsDiscarded = true;
            _sceneDirty = true;
        }
        try
        {
            _physics->removeEntities(objects, energies);
            _sceneDirty = true;
            _geometryDirty = true;
            refreshSelection();
            _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
            publishReadState();
        }
        catch (...)
        {
            _exception = std::current_exception();
            _running = false;
            resetTpsMeasurement();
            publishReadState();
            throw;
        }
    }

    void MetalSimulationWorker::relaxSelectedObjects(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editTopology({.operation = TopologyOperation::Relax, .includeClusters = includeClusters});
    }

    void MetalSimulationWorker::uniformVelocitiesForSelectedObjects(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        refreshSelection();
        auto velocity = includeClusters
            ? RealVector2D{_selectionShallowData.clusterCenterVelX, _selectionShallowData.clusterCenterVelY}
            : RealVector2D{_selectionShallowData.centerVelX, _selectionShallowData.centerVelY};
        editSelection(SELECTION_EDIT_VELOCITY, 0, includeClusters, velocity);
    }

    void MetalSimulationWorker::makeSticky(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editSelection(SELECTION_EDIT_STICKY, 1, includeClusters);
    }

    void MetalSimulationWorker::removeStickiness(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editSelection(SELECTION_EDIT_STICKY, 0, includeClusters);
    }

    void MetalSimulationWorker::setStatic(bool value, bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editSelection(SELECTION_EDIT_STATIC, UInt(value), includeClusters);
    }

    void MetalSimulationWorker::changeCell(ExtendedObjectDesc const& changedCell)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        processForceJobs();
        auto view = _physics->getSceneView();
        auto found = std::ranges::find(view.objectEnergies, changedCell.object._id, &ObjectEnergy::id);
        if (found == view.objectEnergies.end())
        {
            return;
        }
        auto index = UInt(found - view.objectEnergies.begin());
        auto incoming = changedCell.object;
        incoming._connections.clear();
        ContentDesc payload;
        bool newCreature = false;
        if (incoming.getObjectType() == ObjectType_Cell)
        {
            if (view.properties[index].type == CELL_PARTICLE)
            {
                auto const& state = view.creatureStates[view.cellStates[index].creatureIndex];
                incoming.getCellRef()._creatureId = state.id;
            }
            auto id = incoming.getCellRef()._creatureId;
            auto representative = index;
            auto currentCreature = std::ranges::find(view.creatureStates, id, &CreatureStateData::id);
            newCreature = currentCreature == view.creatureStates.end();
            if (!newCreature)
            {
                auto creatureIndex = UInt(currentCreature - view.creatureStates.begin());
                bool represented = false;
                for (UInt i = 0; i < view.particles.size(); ++i)
                {
                    if (view.properties[i].type == CELL_PARTICLE && view.cellStates[i].creatureIndex == creatureIndex)
                    {
                        representative = i;
                        represented = true;
                        break;
                    }
                }
                if (represented)
                {
                    auto context = MetalSceneConverter::getSubsetScene(_description, _objectMetadata, view, _physics->getEnergyIds(),
                        std::array<UInt, 1>{representative}, {});
                    auto creature = context.getCreatureRef(id);
                    auto genome = std::ranges::find(context._genomes, creature._genomeId, &GenomeDesc::_id);
                    if (genome != context._genomes.end())
                    {
                        payload._genomes.push_back(*genome);
                    }
                    if (changedCell.creature)
                    {
                        auto genomeId = creature._genomeId;
                        creature = *changedCell.creature;
                        creature._id = id;
                        creature._genomeId = genomeId;
                    }
                    payload._creatures.push_back(std::move(creature));

                }
                else
                {
                    if (!changedCell.creature || !changedCell.genome || changedCell.genome->_id != currentCreature->genomeId)
                    {
                        throw std::invalid_argument("Editing an inactive creature requires its current genome metadata");
                    }
                    payload._creatures.push_back(*changedCell.creature);
                    payload._creatures.back()._id = id;
                    payload._creatures.back()._genomeId = currentCreature->genomeId;
                    payload._genomes.push_back(*changedCell.genome);
                }
            }
            else
            {
                if (!changedCell.creature || !changedCell.genome || changedCell.creature->_id != id
                    || changedCell.creature->_genomeId != changedCell.genome->_id)
                {
                    throw std::invalid_argument("A new cell type requires its creature and genome");
                }
                payload._creatures.push_back(*changedCell.creature);
                payload._genomes.push_back(*changedCell.genome);
            }
        }
        payload._objects.push_back(std::move(incoming));
        auto buffers = MetalSceneConverter::toBuffers(payload);
        auto metadata = MetalSceneConverter::captureObjectMetadata(payload);
        discardSceneObjects();
        _objectMetadata.cells.reserve(_objectMetadata.cells.size() + metadata.cells.size());
        _objectMetadata.fluidGlow.reserve(_objectMetadata.fluidGlow.size() + metadata.fluidGlow.size());
        _description._creatures.reserve(_description._creatures.size() + payload._creatures.size());
        _description._genomes.reserve(_description._genomes.size() + payload._genomes.size());
        _physics->patchObject(changedCell.object._id, std::move(buffers), changedCell.creature.has_value());
        _objectMetadata.cells.erase(changedCell.object._id);
        _objectMetadata.fluidGlow.erase(changedCell.object._id);
        _objectMetadata.cells.merge(metadata.cells);
        _objectMetadata.fluidGlow.merge(metadata.fluidGlow);
        for (auto& genome : payload._genomes)
        {
            if (std::ranges::find(_description._genomes, genome._id, &GenomeDesc::_id) == _description._genomes.end())
            {
                _description._genomes.push_back(std::move(genome));
            }
        }
        for (auto& creature : payload._creatures)
        {
            auto existing = std::ranges::find(_description._creatures, creature._id, &CreatureDesc::_id);
            if (existing == _description._creatures.end())
            {
                _description._creatures.push_back(std::move(creature));
            }
            else if (changedCell.creature || newCreature)
            {
                *existing = std::move(creature);
            }
        }
        finishIncrementalEdit();
    }

    void MetalSimulationWorker::changeParticle(EnergyDesc const& changedParticle)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        _physics->changeEnergy(changedParticle._id,
            {{changedParticle._pos.x, changedParticle._pos.y}, {}, changedParticle._energy, UInt(changedParticle._color)});
        _sceneDirty = true;
        _geometryDirty = true;
        refreshSelection();
        _statistics = MetalStatisticsCollector::collect(*_physics, eventTotals());
        publishReadState();
    }

    int MetalSimulationWorker::injectGenomeToSelectedCreatures(GenomeDesc const& genome)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        processForceJobs();
        auto view = _physics->getSceneView();
        std::vector<UInt> creatures;
        std::vector<bool> seen(view.creatureStates.size());
        for (std::size_t i = 0; i < view.particles.size(); ++i)
        {
            if (view.properties[i].type == CELL_PARTICLE && _selection.getObjectSelection(view.objectEnergies[i].id) == 1)
            {
                auto index = view.cellStates[i].creatureIndex;
                if (!seen.at(index))
                {
                    seen.at(index) = true;
                    creatures.push_back(index);
                }
            }
        }
        std::ranges::sort(creatures);
        if (creatures.empty())
        {
            return 0;
        }
        auto nextId = _physics->getNextEntityId();
        if (nextId == 0)
        {
            throw std::overflow_error("Metal entity IDs are exhausted");
        }
        NumberGenerator::get().adaptMaxEntityId(nextId - 1);
        ContentDesc payload;
        payload._genomes.push_back(genome);
        payload._genomes.back()._id = NumberGenerator::get().createEntityId();
        auto genomeId = payload._genomes.back()._id;
        auto buffers = MetalSceneConverter::toBuffers(payload);
        std::unordered_set<uint64_t> selected;
        for (auto index : creatures)
        {
            selected.insert(view.creatureStates[index].id);
        }
        _description._genomes.reserve(_description._genomes.size() + 1);
        discardSceneObjects();
        _physics->injectGenome(std::move(buffers), creatures);
        _description._genomes.push_back(std::move(payload._genomes.back()));
        for (auto& creature : _description._creatures)
        {
            if (selected.contains(creature._id))
            {
                creature._genomeId = genomeId;
            }
        }
        finishIncrementalEdit();
        return int(creatures.size());
    }

    void MetalSimulationWorker::calcTimesteps(uint64_t timesteps)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (timesteps > std::numeric_limits<uint64_t>::max() - _physics->getTimestep())
        {
            throw std::overflow_error("The Metal simulation timestep would overflow");
        }
        try
        {
            auto remaining = timesteps;
            while (remaining > 0)
            {
                remaining -= step(UInt(std::min<uint64_t>(remaining, MAX_HOST_REFRESH_STEPS)));
            }
        }
        catch (...)
        {
            _exception = std::current_exception();
            _running = false;
            resetTpsMeasurement();
            publishReadState();
            throw;
        }
        if (_running)
        {
            measureTps(timesteps);
        }
        else
        {
            resetTpsMeasurement();
        }
        _historyService.addDataPoint(_history, _statistics, _physics->getTimestep());
        publishReadState();
    }

    void MetalSimulationWorker::applyCataclysm(int power)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        // The upstream CUDA cataclysm kernel currently has no active operations.
    }

    void MetalSimulationWorker::beginShutdown()
    {
        _pauseRequested.store(true);
        _condition.notify_all();
        std::lock_guard lock(_mutex);
        _shutdown = true;
        _running = false;
        resetTpsMeasurement();
        publishReadState();
        _condition.notify_all();
    }

    void MetalSimulationWorker::endShutdown()
    {
        std::lock_guard lock(_mutex);
        invalidateForceJobs();
        _physics.reset();
        _description = {};
        _sceneObjectsDiscarded = false;
        _objectMetadata = {};
        _selection.clear();
        _selectionShallowData = {};
        _geometryExtractor.reset();
        _geometryDirty = true;
        _renderedBuffers.reset();
        _previewPhysics.reset();
        _previewDescription = {};
        _previewException = {};
        _previewTimestep = 0;
        _previewDetailed = false;
        _previewForced = false;
        _statistics = {};
        _eventOffsets.clear();
        _running = false;
        resetTpsMeasurement();
        publishReadState();
    }

    int MetalSimulationWorker::getTpsRestriction() const
    {
        return readState()->tpsRestriction;
    }

    void MetalSimulationWorker::setTpsRestriction(int value)
    {
        if (value < 0)
        {
            throw std::invalid_argument("The TPS restriction must be nonnegative");
        }
        std::lock_guard lock(_mutex);
        _tpsRestriction = value;
        resetTpsMeasurement();
        publishReadState();
        _condition.notify_all();
    }

    float MetalSimulationWorker::getTps() const
    {
        return readState()->tps;
    }

    uint64_t MetalSimulationWorker::getCurrentTimestep() const
    {
        return readSimulationState()->timestep;
    }

    void MetalSimulationWorker::setCurrentTimestep(uint64_t value)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        _historyService.resetTime(_history, value);
        _physics->setTimestep(value);
        _geometryDirty = true;
        publishReadState();
    }

    SimulationParameters MetalSimulationWorker::getSimulationParameters() const
    {
        return readSimulationState()->parameters;
    }

    void MetalSimulationWorker::setSimulationParameters(SimulationParameters const& parameters, SimulationParametersUpdateConfig const& updateConfig)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        auto current = currentParameters();
        auto integrated = SimulationParameterChanges::integrate(current, parameters, updateConfig);
        if (integrated == current)
        {
            return;
        }
        auto settings = _settingsForSimulation;
        settings.simulationParameters = integrated;
        _physics->updateSettings(makeSettings(settings, _physics->getTimestep()));
        _settingsForSimulation = settings;
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::setDebugMode(bool value)
    {
        if (value)
        {
            unsupported("GPU debug profiling");
        }
    }

    void MetalSimulationWorker::applyForce_async(RealVector2D const& start, RealVector2D const& end, RealVector2D const& force, float radius)
    {
        auto finite = [](RealVector2D v) { return std::isfinite(v.x) && std::isfinite(v.y); };
        if (!finite(start) || !finite(end) || !finite(force) || !std::isfinite(radius) || radius < 0)
        {
            throw std::invalid_argument("Dragging requires finite coordinates, force, and a nonnegative radius");
        }
        auto state = readSimulationState();
        {
            std::lock_guard lock(_forceMutex);
            if (state->generation != _forceGeneration.load())
            {
                return;
            }
            if (_forceJobs.size() == 256)
            {
                throw std::runtime_error("The Metal drag queue is full");
            }
            _forceJobs.push_back({{start.x, start.y}, {end.x, end.y}, {force.x, force.y}, {}, radius, 0, 0});
            _forceJobCount.store(UInt(_forceJobs.size()));
        }
        _condition.notify_all();
    }

    void MetalSimulationWorker::switchSelection(RealVector2D const& pos, float radius)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
        _selection.switchSelection(source, {_settingsForSimulation.worldSizeX, _settingsForSimulation.worldSizeY}, pos, radius);
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::swapSelection(RealVector2D const& pos, float radius)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
        _selection.swapSelection(source, {_settingsForSimulation.worldSizeX, _settingsForSimulation.worldSizeY}, pos, radius);
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    SelectionShallowData MetalSimulationWorker::getSelectionShallowData()
    {
        return readSimulationState()->selection;
    }

    void MetalSimulationWorker::setSelection(RealVector2D const& startPos, RealVector2D const& endPos)
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
        _selection.setSelection(source, {_settingsForSimulation.worldSizeX, _settingsForSimulation.worldSizeY}, startPos, endPos);
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::removeSelection()
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        _selection.clear();
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::updateSelection()
    {
        ExitScopeGuard requestComplete([this]
        {
            _stateReadRequests.fetch_sub(1);
            _stateReadRequests.notify_all();
        });
        _stateReadRequests.fetch_add(1);
        std::lock_guard lock(_mutex);
        requireSimulation();
        MetalSelectionSource source(_physics->getSceneView(), _physics->getEnergyIds(), _geometryEnergyOrder);
        _selection.update(source);
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::shallowUpdateSelectedObjects(ShallowUpdateSelectionData const& updateData)
    {
        auto finite = [](float value) { return std::isfinite(value); };
        if (!finite(updateData.posDeltaX) || !finite(updateData.posDeltaY) || !finite(updateData.angleDelta)
            || (updateData.velocity && (!finite(updateData.velocity->x) || !finite(updateData.velocity->y)))
            || (updateData.angularVel && !finite(*updateData.angularVel)))
        {
            throw std::invalid_argument("Selection transformation values must be finite");
        }
        std::lock_guard lock(_mutex);
        requireSimulation();
        processForceJobs();
        auto view = _physics->getSceneView();
        auto ids = _physics->getEnergyIds();
        MetalSelectionSource source(view, ids, _geometryEnergyOrder);
        std::vector<SelectionPosition> objects;
        std::vector<SelectionPosition> energies;
        SelectionTransform transform;
        if (updateData.angleDelta != 0 || updateData.angularVel)
        {
            auto positions = _selection.getTransformData(source, {_settingsForSimulation.worldSizeX, _settingsForSimulation.worldSizeY});
            auto center = updateData.considerClusters
                ? RealVector2D{positions.shallow.clusterCenterPosX, positions.shallow.clusterCenterPosY}
                : RealVector2D{positions.shallow.centerPosX, positions.shallow.centerPosY};
            transform.center = {center.x, center.y};
            std::unordered_map<uint64_t, RealVector2D> flattened;
            for (auto const& entry : positions.objects)
            {
                flattened.emplace(entry.id, entry.position);
            }
            for (std::size_t i = 0; i < view.particles.size(); ++i)
            {
                auto id = view.objectEnergies[i].id;
                if (auto selected = _selection.getObjectSelection(id); selected == 1 || (updateData.considerClusters && selected != 0))
                {
                    auto position = flattened.at(id);
                    objects.push_back({UInt(i), 0, {position.x, position.y}});
                }
            }
            flattened.clear();
            for (auto const& entry : positions.energies)
            {
                flattened.emplace(entry.id, entry.position);
            }
            for (std::size_t i = 0; i < ids.size(); ++i)
            {
                if (auto found = flattened.find(ids[i]); found != flattened.end())
                {
                    energies.push_back({UInt(i), 0, {found->second.x, found->second.y}});
                }
            }
        }
        else
        {
            auto [selectedObjects, selectedEnergies] = selectedIndices(updateData.considerClusters);
            for (auto index : selectedObjects)
            {
                objects.push_back({index, 0, view.particles[index].position});
            }
            for (auto index : selectedEnergies)
            {
                energies.push_back({index, 0, view.energies[index].position});
            }
        }
        transform.translation = {std::remainder(updateData.posDeltaX, float(_settingsForSimulation.worldSizeX)),
            std::remainder(updateData.posDeltaY, float(_settingsForSimulation.worldSizeY))};
        transform.angle = std::remainder(updateData.angleDelta, 360.0f) * Const::DegToRad;
        transform.setVelocity = updateData.velocity.has_value();
        transform.setAngularVelocity = updateData.angularVel.has_value();
        if (updateData.velocity)
        {
            transform.velocity = {updateData.velocity->x, updateData.velocity->y};
        }
        transform.angularVelocity = updateData.angularVel.value_or(0) * Const::DegToRad;
        _physics->transformEntities(objects, energies, transform);
        auto positionsChanged = updateData.posDeltaX != 0 || updateData.posDeltaY != 0 || updateData.angleDelta != 0;
        if (positionsChanged && !updateData.considerClusters)
        {
            editTopology({.operation = TopologyOperation::Tear});
        }
        if (positionsChanged && updateData.glueOnContact)
        {
            editTopology({.operation = TopologyOperation::GlueExternal, .includeClusters = updateData.considerClusters});
        }
        _sceneDirty = true;
        _geometryDirty = true;
        refreshSelection();
        publishReadState();
    }

    void MetalSimulationWorker::colorSelectedObjects(unsigned char color, bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editSelection(SELECTION_EDIT_COLOR, color, includeClusters);
    }

    void MetalSimulationWorker::reconnectSelectedObjects()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editTopology({.operation = TopologyOperation::Reconnect});
    }

    void MetalSimulationWorker::glueSelectedObjects(bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editTopology({.operation = TopologyOperation::Glue, .includeClusters = includeClusters});
    }

    void MetalSimulationWorker::cutConnections(RealVector2D const& start, RealVector2D const& end, bool onlySelected, bool includeClusters)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editTopology({.operation = TopologyOperation::Cut, .includeClusters = includeClusters, .onlySelected = onlySelected,
            .start = {start.x, start.y}, .end = {end.x, end.y}});
    }

    void MetalSimulationWorker::setDetached(bool value)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        editSelection(SELECTION_EDIT_DETACHED, UInt(value), true);
    }

    void MetalSimulationWorker::runThreadLoop()
    {
        std::unique_lock lock(_mutex);
        while (!_shutdown)
        {
            _condition.wait(lock, [&] { return _shutdown || _forceJobCount.load() != 0 || (_running && !_syncRendering && !_pauseRequested.load()); });
            if (_shutdown)
            {
                break;
            }
            auto start = std::chrono::steady_clock::now();
            UInt steps = 0;
            try
            {
                requireSimulation();
                processForceJobs();
                if (!_running || _syncRendering || _pauseRequested.load())
                {
                    continue;
                }
                steps = step(_tpsRestriction > 0 ? 1 : MAX_HOST_REFRESH_STEPS, true);
            }
            catch (...)
            {
                _exception = std::current_exception();
                _running = false;
                resetTpsMeasurement();
                publishReadState();
                continue;
            }
            measureTps(steps);
            publishReadState();
            auto pendingReads = _stateReadRequests.load();
            if (pendingReads != 0)
            {
                lock.unlock();
                do
                {
                    _stateReadRequests.wait(pendingReads);
                    pendingReads = _stateReadRequests.load();
                } while (pendingReads != 0);
                lock.lock();
            }
            if (_tpsRestriction > 0)
            {
                auto restriction = _tpsRestriction;
                auto next = start + std::chrono::duration<double>(1.0 / restriction);
                _condition.wait_until(
                    lock, next, [&] { return _shutdown || !_running || _syncRendering || _pauseRequested.load() || _tpsRestriction != restriction; });
            }
            else
            {
                lock.unlock();
                std::this_thread::yield();
                lock.lock();
            }
        }
    }

    void MetalSimulationWorker::checkAndThrowException() const
    {
        auto exception = readState()->exception;
        if (exception)
        {
            std::rethrow_exception(exception);
        }
    }

    void MetalSimulationWorker::runSimulation()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        _pauseRequested.store(false);
        _running = true;
        resetTpsMeasurement();
        publishReadState();
        _condition.notify_all();
    }

    void MetalSimulationWorker::pauseSimulation()
    {
        _pauseRequested.store(true);
        _condition.notify_all();
        std::lock_guard lock(_mutex);
        _running = false;
        resetTpsMeasurement();
        publishReadState();
        _condition.notify_all();
    }

    bool MetalSimulationWorker::isSimulationRunning() const
    {
        return readState()->running;
    }

    ContentDesc MetalSimulationWorker::getPreviewData()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (_previewException)
        {
            std::rethrow_exception(_previewException);
        }
        return MetalSceneConverter::getLiveScene(_previewDescription);
    }

    void MetalSimulationWorker::setPreviewData(ContentDesc const& description)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        if (!description.hasUniqueIds())
        {
            throw std::invalid_argument("Preview entity IDs must be unique");
        }
        auto content = description;
        for (auto& object : content._objects)
        {
            if (object.getObjectType() == ObjectType_Cell)
            {
                object.getCellRef()._lastUpdate = 0;
            }
        }
        auto buffers = MetalSceneConverter::toBuffers(content);
        auto physics = std::make_unique<MetalPhysics>(makePreviewSettings(_previewTimestep, _previewDetailed, false));
        uploadScene(*physics, std::move(buffers));
        content = readScene(*physics, std::move(content));
        _previewPhysics = std::move(physics);
        _previewDescription = std::move(content);
        _previewException = {};
        _previewForced = false;
    }

    void MetalSimulationWorker::calcTimestepsForPreview(std::chrono::milliseconds const& duration, bool detailSimulation)
    {
        std::lock_guard lock(_mutex);
        preparePreview(detailSimulation, false);
        auto start = std::chrono::steady_clock::now();
        do
        {
            stepPreview();
        } while (std::chrono::steady_clock::now() - start < duration);
        refreshPreview();
    }

    void MetalSimulationWorker::calcTimestepsForPreview(int numSteps, bool detailSimulation)
    {
        std::lock_guard lock(_mutex);
        preparePreview(detailSimulation, false);
        if (numSteps > 0 && static_cast<uint64_t>(numSteps) > std::numeric_limits<uint64_t>::max() - _previewTimestep)
        {
            throw std::overflow_error("The Metal preview timestep would overflow");
        }
        for (int i = 0; i < numSteps; ++i)
        {
            stepPreview();
        }
        refreshPreview();
    }

    uint64_t MetalSimulationWorker::getCurrentTimestepForPreview()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        return _previewTimestep;
    }

    void MetalSimulationWorker::setCurrentTimestepForPreview(uint64_t timestep)
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        _previewTimestep = timestep;
        if (_previewPhysics)
        {
            _previewPhysics->setTimestep(timestep);
        }
    }

    void MetalSimulationWorker::testOnly_mutate(uint64_t objectId)
    {
        unsupported("testOnly_mutate");
    }

    void MetalSimulationWorker::testOnly_voidUnreachableNodes(uint64_t objectId)
    {
        unsupported("testOnly_voidUnreachableNodes");
    }

    void MetalSimulationWorker::testOnly_removeUnusedGenes(uint64_t objectId)
    {
        unsupported("testOnly_removeUnusedGenes");
    }

    void MetalSimulationWorker::testOnly_removeGeneCycles(uint64_t objectId)
    {
        unsupported("testOnly_removeGeneCycles");
    }

    void MetalSimulationWorker::testOnly_limitGenesWithSeparation(uint64_t objectId)
    {
        unsupported("testOnly_limitGenesWithSeparation");
    }

    void MetalSimulationWorker::testOnly_createConnection(uint64_t objectId1, uint64_t objectId2)
    {
        unsupported("testOnly_createConnection");
    }

    void MetalSimulationWorker::testOnly_createConnectionWithAbsAngle(
        uint64_t objectId1,
        uint64_t objectId2,
        float desiredDistance,
        float desiredAbsAngle1,
        float desiredAbsAngle2)
    {
        unsupported("testOnly_createConnectionWithAbsAngle");
    }

    void MetalSimulationWorker::testOnly_cleanupAfterTimestep()
    {
        unsupported("testOnly_cleanupAfterTimestep");
    }

    void MetalSimulationWorker::testOnly_cleanupAfterDataManipulation()
    {
        unsupported("testOnly_cleanupAfterDataManipulation");
    }

    void MetalSimulationWorker::testOnly_resizeArrays(ArraySizesForGpuEntities const& sizeDelta)
    {
        unsupported("testOnly_resizeArrays");
    }

    bool MetalSimulationWorker::testOnly_isDataValid()
    {
        unsupported("testOnly_isDataValid");
    }

    void MetalSimulationWorker::testOnly_calcTimestepWithCellFunctions()
    {
        unsupported("testOnly_calcTimestepWithCellFunctions");
    }

    void MetalSimulationWorker::testOnly_calcTimestepWithCellFunctionsForPreview(bool detailSimulation)
    {
        std::lock_guard lock(_mutex);
        preparePreview(detailSimulation, true);
        stepPreview();
        refreshPreview();
    }

    void MetalSimulationWorker::testOnly_zeroTransferData()
    {
        std::lock_guard lock(_mutex);
        requireSimulation();
        // Metal readback constructs fresh descriptors rather than reusing transfer scratch buffers.
    }

    void MetalSimulationWorker::testOnly_syncNumberGenerator()
    {
        unsupported("testOnly_syncNumberGenerator");
    }

}

std::unique_ptr<SimulationWorker> createSimulationWorker()
{
    auto worker = std::make_unique<AlienMetal::MetalSimulationWorker>();
    worker->setDebugMode(GlobalSettings::get().isDebugMode());
    return worker;
}
