#include "MetalSceneConverter.h"
#include "MetalBiologyValidation.h"
#include "MetalCellFunctionConverter.h"
#include "MetalConstructorGenome.h"
#include "MetalGenomeConverter.h"
#include "MetalGenomeStateConverter.h"
#include "MetalGenomeValidation.h"
#include "MetalNeuralValidation.h"
#include "MetalSensorValidation.h"
#include "MetalSignalCellValidation.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

namespace AlienMetal
{
    static_assert(ObjectType_Solid == UInt(SOLID_PARTICLE) && ObjectType_Fluid == UInt(FLUID_PARTICLE));
    static_assert(ObjectType_FreeCell == UInt(FREE_CELL_PARTICLE) && ObjectType_Cell == UInt(CELL_PARTICLE));
    static_assert(MAX_COLORS == UInt(COLOR_COUNT));
    static_assert(Channels::ConstructorSuccess == CONSTRUCTOR_SUCCESS_CHANNEL);
    static_assert(UInt(CellType_Void) == SIGNAL_VOID_CELL);
    static_assert(UInt(CellType_Detonator) == SIGNAL_DETONATOR_CELL && UInt(CellEvent_Detonation) == CELL_EVENT_DETONATION);
    static_assert(UInt(CellType_Reconnector) == SIGNAL_RECONNECTOR_CELL && Channels::ReconnectorSuccess == RECONNECTOR_SUCCESS_CHANNEL);
    static_assert(
        UInt(ReconnectorMode_Solid) == RECONNECT_SOLID && UInt(ReconnectorMode_FreeCell) == RECONNECT_FREE_CELL
        && UInt(ReconnectorMode_Creature) == RECONNECT_CREATURE);
    static_assert(
        UInt(DetonatorState_Ready) == DETONATOR_READY && UInt(DetonatorState_Activated) == DETONATOR_ACTIVATED
        && UInt(DetonatorState_Exploded) == DETONATOR_EXPLODED);
    static_assert(BIOLOGY_READY == UInt(CellState_Ready) && BIOLOGY_UNDER_CONSTRUCTION == UInt(CellState_UnderConstruction));
    static_assert(BIOLOGY_BEING_ACTIVATED == UInt(CellState_BeingActivated) && BIOLOGY_DYING == UInt(CellState_Dying));
    static_assert(BIOLOGY_INSTANT_DYING == UInt(CellState_InstantDying) && BIOLOGY_UPDATE_INTERVAL == UInt(CELL_UPDATE_INTERVAL));
    static_assert(BIOLOGY_UNSET_FRONT_ANGLE == VALUE_NOT_SET_FLOAT && BIOLOGY_NO_CONSTRUCTED_CELL == UInt64(VALUE_NOT_SET_UINT64));
    static_assert(NEURAL_SIGNAL_COUNT == STANDARD_NEURONS_PER_CELL && NEURAL_MEMORY_COUNT == MEMORY_NEURONS_PER_CELL);
    static_assert(NEURAL_INPUT_COUNT == NEURAL_NET_INPUTS && NEURAL_OUTPUT_COUNT == NEURAL_NET_OUTPUTS);
    static_assert(CELL_FUNCTION_INTERVAL == TIMESTEPS_PER_CELL_FUNCTION && NeuralNetWeight::NeuralNetWeightScale == 32.0f);
    static_assert(NEURAL_TANH == UInt(ActivationFunction_Tanh) && NEURAL_BINARY_STEP == UInt(ActivationFunction_BinaryStep));
    static_assert(NEURAL_IDENTITY == UInt(ActivationFunction_Identity) && NEURAL_ABS == UInt(ActivationFunction_Abs));
    static_assert(NEURAL_GAUSSIAN == UInt(ActivationFunction_Gaussian) && NEURAL_MOD == UInt(ActivationFunction_Mod));
    static_assert(CELL_EVENT_ATTACKED == UInt(CellEvent_Attacked) && CELL_EVENT_COUNT == UInt(CellEvent_Detonation) + 1);
    static_assert(SIGNAL_GENERATOR_CELL == UInt(CellType_Generator) && SIGNAL_MEMORY_CELL == UInt(CellType_Memory));
    static_assert(SIGNAL_DEPOT_CELL == UInt(CellType_Depot) && SIGNAL_COMMUNICATOR_CELL == UInt(CellType_Communicator));
    static_assert(SIGNAL_SENSOR_CELL == UInt(CellType_Sensor) && SENSOR_ENERGY == UInt(SensorMode_DetectEnergy));
    static_assert(SIGNAL_INJECTOR_CELL == UInt(CellType_Injector) && INJECTOR_SUCCESS_CHANNEL == Channels::InjectorSuccess);
    static_assert(BIOLOGY_NOT_MUTATED == UInt(MutationState_NotMutated) && BIOLOGY_MUTATION_IN_PROGRESS == UInt(MutationState_MutationInProgress));
    static_assert(BIOLOGY_MUTATED == UInt(MutationState_Mutated));
    static_assert(SIGNAL_ATTACKER_CELL == UInt(CellType_Attacker) && SIGNAL_DEFENDER_CELL == UInt(CellType_Defender));
    static_assert(ATTACK_FREE_CELL == UInt(AttackerMode_FreeCell) && ATTACK_CREATURE == UInt(AttackerMode_Creature));
    static_assert(DEFEND_AGAINST_ATTACKER == UInt(DefenderMode_DefendAgainstAttacker) && DEFEND_AGAINST_INJECTOR == UInt(DefenderMode_DefendAgainstInjector));
    static_assert(SimulationParameters::attackerMaxRawEnergyThreshold == 2.0f && Channels::AttackerSuccess == ATTACKER_SUCCESS_CHANNEL);
    static_assert(
        SENSOR_SOLID == UInt(SensorMode_DetectSolid) && SENSOR_FREE_CELL == UInt(SensorMode_DetectFreeCell)
        && SENSOR_CREATURE == UInt(SensorMode_DetectCreature));
    static_assert(COMMUNICATOR_SENDER == UInt(CommunicatorMode_Sender) && COMMUNICATOR_RECEIVER == UInt(CommunicatorMode_Receiver));
    static_assert(SimulationParameters::depotEnergyTransferUnit == 2.0f && SimulationParameters::depotStorageLimit == 500.0f);
    static_assert(Channels::CommunicatorAngle == 1 && Channels::CommunicatorDistance == 3 && Const::DistanceAtHalfSignal == 128.0f);
    static_assert(SIGNAL_CELL_TYPE_COUNT == UInt(CellType_Count) && MEMORY_ENTRY_LIMIT == UInt(MAX_CELL_MEMORY_ENTRIES));
    static_assert(GENERATOR_SQUARE == UInt(GeneratorMode_SquareSignal) && GENERATOR_SAWTOOTH == UInt(GeneratorMode_SawtoothSignal));
    static_assert(MEMORY_DELAY == UInt(MemoryMode_SignalDelay) && MEMORY_RECORDER == UInt(MemoryMode_SignalRecorder));
    static_assert(MEMORY_STORAGE == UInt(MemoryMode_SignalStorage) && MEMORY_INTEGRATOR == UInt(MemoryMode_SignalIntegrator));

    namespace
    {
        void validateObjectEnergy(ObjectEnergy const& energy)
        {
            if (!std::isfinite(energy.energy) || energy.energy < 0 || !std::isfinite(energy.usableEnergy) || energy.usableEnergy < 0
                || (energy.flags & ~(ENERGY_DIGESTOR | ENERGY_UNDER_CONSTRUCTION)) != 0)
            {
                throw std::invalid_argument("Invalid Metal object energy readback or unknown object ID");
            }
        }

        void updateObjectEnergy(ObjectDesc& object, ObjectEnergy const& energy)
        {
            switch (object.getObjectType())
            {
            case ObjectType_Solid:
                object.getSolidRef()._energy = energy.energy;
                break;
            case ObjectType_Fluid:
                object.getFluidRef()._energy = energy.energy;
                break;
            case ObjectType_FreeCell:
                object.getFreeCellRef()._energy = energy.energy;
                object.getFreeCellRef()._age = std::bit_cast<int>(energy.age);
                break;
            case ObjectType_Cell:
                object.getCellRef()._rawEnergy = energy.energy;
                object.getCellRef()._usableEnergy = energy.usableEnergy;
                object.getCellRef()._age = std::bit_cast<int>(energy.age);
                break;
            }
        }

        boost::unordered_flat_map<std::uint64_t, UInt> indexObjects(ContentDesc const& description)
        {
            if (description._objects.size() >= INVALID_INDEX)
            {
                throw std::length_error("Too many ALIEN objects for Metal indices");
            }
            boost::unordered_flat_map<std::uint64_t, UInt> result;
            result.reserve(description._objects.size());
            for (std::size_t i = 0; i < description._objects.size(); ++i)
            {
                if (!result.emplace(description._objects.at(i)._id, UInt(i)).second)
                {
                    throw std::invalid_argument("Duplicate object ID in the ALIEN scene");
                }
            }
            return result;
        }

        void updateEnergiesAtObjectIndices(
            ContentDesc& description,
            std::span<EnergyParticle const> energies,
            std::span<std::uint64_t const> energyIds,
            bool allowNewParticles,
            boost::unordered_flat_map<std::uint64_t, UInt> const& objectIndices);

        std::vector<UInt> destinationIndices(ContentDesc const& description, std::span<Particle const> particles, std::span<std::uint64_t const> objectIds)
        {
            if (particles.size() != objectIds.size() || particles.size() != description._objects.size())
            {
                throw std::invalid_argument("Metal particle IDs and ALIEN object counts must match");
            }
            auto indices = indexObjects(description);
            std::vector<UInt> destinations;
            destinations.reserve(objectIds.size());
            for (std::size_t i = 0; i < particles.size(); ++i)
            {
                auto found = indices.find(objectIds[i]);
                if (found == indices.end())
                {
                    throw std::invalid_argument("Metal state contains an unknown or duplicate ALIEN object ID");
                }
                auto const& particle = particles[i];
                if (!std::isfinite(particle.position.x) || !std::isfinite(particle.position.y) || !std::isfinite(particle.velocity.x)
                    || !std::isfinite(particle.velocity.y))
                {
                    throw std::invalid_argument("Metal state contains a non-finite position or velocity");
                }
                destinations.push_back(found->second);
                indices.erase(found);
            }
            return destinations;
        }
    }

    SceneBuffers MetalSceneConverter::toBuffers(ContentDesc const& description)
    {
        auto indices = indexObjects(description);
        SceneBuffers result;
        std::uint64_t geneCount = 0;
        std::uint64_t nodeCount = 0;
        for (auto const& genome : description._genomes)
        {
            geneCount += genome._genes.size();
            for (auto const& gene : genome._genes)
            {
                nodeCount += gene._nodes.size();
            }
            if (geneCount >= INVALID_INDEX || nodeCount >= INVALID_INDEX)
            {
                throw std::length_error("Too many ALIEN genome records for Metal indices");
            }
        }
        result.geneNodeCounts.reserve(geneCount);
        result.constructorGenes.reserve(geneCount);
        result.genomeGenes.reserve(geneCount);
        result.constructorNodes.reserve(nodeCount);
        result.genomeNodes.reserve(nodeCount);
        result.genomeStates.reserve(description._genomes.size());
        result.creatureStates.reserve(description._creatures.size());
        std::unordered_map<std::uint64_t, float> genomeAngles;
        std::unordered_map<std::uint64_t, GenomeDesc const*> genomes;
        std::unordered_map<std::uint64_t, IndexRange> geneRanges;
        std::unordered_map<std::uint64_t, GenomeDesc const*> creatureGenomes;
        for (auto const& genome : description._genomes)
        {
            if (!genomeAngles.emplace(genome._id, genome._frontAngle).second || !std::isfinite(genome._frontAngle))
            {
                throw std::invalid_argument("Invalid or duplicate ALIEN genome metadata");
            }
            genomes.emplace(genome._id, &genome);
            if (genome._genes.size() >= INVALID_INDEX || result.geneNodeCounts.size() >= INVALID_INDEX - genome._genes.size())
            {
                throw std::length_error("Too many ALIEN genes for Metal indices");
            }
            geneRanges.emplace(genome._id, IndexRange{UInt(result.geneNodeCounts.size()), UInt(genome._genes.size())});
            auto geneStart = UInt(result.genomeGenes.size());
            auto nodeStart = UInt(result.genomeNodes.size());
            auto entryStart = UInt(result.genomeEntries.size());
            appendConstructorGenome(genome, result.constructorGenes, result.constructorNodes);
            appendGenomeTemplates(genome, result.genomeGenes, result.genomeNodes, result.genomeEntries);
            auto rates = toMutationRatesData(genome._mutationRates);
            result.genomeStates.push_back(
                {genome._id,
                 BIOLOGY_NO_CONSTRUCTED_CELL,
                 geneStart,
                 UInt(genome._genes.size()),
                 nodeStart,
                 UInt(result.genomeNodes.size()) - nodeStart,
                 entryStart,
                 UInt(result.genomeEntries.size()) - entryStart,
                 genome._applyMetaMutations ? 1u : 0u,
                 genome._resistanceToInjection ? 1u : 0u,
                 genome._frontAngle,
                 activeMutationRates(rates),
                 rates});
            for (auto const& gene : genome._genes)
            {
                if (gene._nodes.size() >= INVALID_INDEX)
                {
                    throw std::length_error("Too many ALIEN gene nodes for Metal indices");
                }
                result.geneNodeCounts.push_back(UInt(gene._nodes.size()));
            }
        }
        std::unordered_map<std::uint64_t, UInt> creatureIndices;
        for (auto const& creature : description._creatures)
        {
            if (!creatureIndices.emplace(creature._id, UInt(result.creatureStates.size())).second)
            {
                throw std::invalid_argument("Duplicate ALIEN creature metadata");
            }
            auto angle = genomeAngles.find(creature._genomeId);
            auto genome = genomes.find(creature._genomeId);
            creatureGenomes.emplace(creature._id, genome == genomes.end() ? nullptr : genome->second);
            result.creatureStates.push_back(
                {creature._id,
                 UInt(creature._headUpdateId),
                 1,
                 angle == genomeAngles.end() ? 0.0f : angle->second,
                 0,
                 UInt(creature._lineageId),
                 UInt(creature._numCells),
                 creature._ancestorId.value_or(BIOLOGY_NO_CONSTRUCTED_CELL),
                 creature._genomeId,
                 UInt(creature._generation),
                 UInt(creature._mutationState),
                 creature._accumulatedMutations,
                 creature._accumulatedMutationsInLineage,
                 creature._nextConstructionId,
                 genome != genomes.end() && genome->second->_resistanceToInjection ? 1u : 0u,
                 genome != genomes.end() ? geneRanges.at(creature._genomeId).start : 0u,
                 genome != genomes.end() ? geneRanges.at(creature._genomeId).count : 0u});
            if (!isValidCreatureState(result.creatureStates.back()))
            {
                throw std::invalid_argument("Invalid ALIEN creature metadata");
            }
        }
        auto objectCount = description._objects.size();
        std::uint64_t connectionCount = 0;
        for (auto const& object : description._objects)
        {
            connectionCount += object._connections.size();
            if (connectionCount >= INVALID_INDEX)
            {
                throw std::length_error("Too many ALIEN connections for Metal indices");
            }
        }
        result.connections.reserve(connectionCount);
        result.particles.reserve(objectCount);
        result.objectIds.reserve(objectCount);
        result.properties.reserve(objectCount);
        result.objectEnergies.reserve(objectCount);
        result.cellStates.reserve(objectCount);
        result.neuralNetworks.reserve(objectCount);
        result.neuralStates.reserve(objectCount);
        result.signalCells.reserve(objectCount);
        result.sensorCells.reserve(objectCount);
        result.muscleCells.reserve(objectCount);
        for (auto const& object : description._objects)
        {
            if (object._color < 0 || object._color >= int(COLOR_COUNT))
            {
                throw std::invalid_argument("ALIEN object color is outside the supported range");
            }
            if (object._connections.size() >= INVALID_INDEX || result.connections.size() >= INVALID_INDEX - object._connections.size())
            {
                throw std::length_error("Too many ALIEN connections for Metal indices");
            }
            Particle particle{
                {object._pos.x, object._pos.y},
                {object._vel.x, object._vel.y},
                object._stiffness,
                (object._isStatic ? UInt(STATIC_PARTICLE) : 0u) | (object._sticky ? UInt(STICKY_PARTICLE) : 0u),
                UInt(result.connections.size()),
                UInt(object._connections.size())};
            for (auto const& connection : object._connections)
            {
                auto other = indices.find(connection._objectId);
                if (other == indices.end())
                {
                    throw std::invalid_argument("ALIEN connection refers to an object missing from the scene");
                }
                result.connections.push_back({other->second, connection._distance, connection._angleFromPrevious});
            }
            result.particles.push_back(particle);
            ParticleProperties properties{UInt(object.getObjectType()), 0, 0, 0};
            properties.color = UInt(object._color);
            if (object.getObjectType() == ObjectType_Cell)
            {
                auto const& cell = object.getCellRef();
                properties.creatureIdLow = UInt(cell._creatureId);
                properties.creatureIdHigh = UInt(cell._creatureId >> 32);
                properties.constructionId = UInt(cell._constructionId);
            }
            result.properties.push_back(properties);
            result.objectIds.push_back(object._id);
            ObjectEnergy energy{};
            CellStateData state;
            energy.id = object._id;
            switch (object.getObjectType())
            {
            case ObjectType_Solid:
                energy.energy = object.getSolidRef()._energy;
                break;
            case ObjectType_Fluid:
                energy.energy = object.getFluidRef()._energy;
                break;
            case ObjectType_FreeCell:
                energy.energy = object.getFreeCellRef()._energy;
                energy.age = UInt(object.getFreeCellRef()._age);
                break;
            case ObjectType_Cell: {
                auto const& cell = object.getCellRef();
                energy.energy = cell._rawEnergy;
                energy.usableEnergy = cell._usableEnergy;
                energy.age = UInt(cell._age);
                energy.flags = (cell.getCellType() == CellType_Digestor ? UInt(ENERGY_DIGESTOR) : 0u)
                    | (cell._cellState == CellState_UnderConstruction ? UInt(ENERGY_UNDER_CONSTRUCTION) : 0u);
                state.state = UInt(cell._cellState);
                state.activationTime = UInt(cell._activationTime);
                state.lastUpdate = UInt(std::uint8_t(cell._lastUpdate));
                state.headUpdateId = UInt(cell._headUpdateId);
                state.frontAngle = cell._frontAngle.value_or(BIOLOGY_UNSET_FRONT_ANGLE);
                state.flags = (cell._headCell ? UInt(BIOLOGY_HEAD_CELL) : 0u) | (cell._constructor.has_value() ? UInt(BIOLOGY_CONSTRUCTOR) : 0u);
                auto genome = creatureGenomes.find(cell._creatureId);
                state.nodeIndex = std::uint16_t(cell._nodeIndex);
                state.geneIndex = std::uint16_t(cell._geneIndex);
                state.concatenationIndex = UInt(cell._concatenationIndex);
                state.branchIndex = std::uint8_t(cell._branchIndex);
                if (cell._constructor)
                {
                    auto const& constructor = *cell._constructor;
                    state.constructorReservedEnergy = constructor._reservedEnergy;
                    state.constructorAutoTriggerInterval = UInt(constructor._autoTriggerInterval.value_or(0));
                    state.constructorAngle = constructor._constructionAngle;
                    state.constructorProvideEnergy = UInt(constructor._provideEnergy);
                    state.constructorSeparation = constructor._separation ? 1u : 0u;
                    if (!std::isfinite(state.constructorReservedEnergy) || state.constructorReservedEnergy < 0 || !std::isfinite(state.constructorAngle)
                        || state.constructorProvideEnergy > 2)
                    {
                        throw std::invalid_argument("Invalid ALIEN constructor configuration or reserved energy");
                    }
                    state.constructorNumConcatenations = UInt(constructor._numConcatenations);
                    state.constructorBranchLimit = constructor._separation ? INVALID_INDEX : UInt(std::uint8_t(constructor._numBranches));
                    state.constructorNumBranches = UInt(std::uint8_t(constructor._numBranches));
                    state.constructorGeneIndex = std::uint16_t(constructor._geneIndex);
                    state.constructorCurrentOffspring = std::uint16_t(constructor._currentOffspring);
                    auto geneIndex = state.constructorGeneIndex;
                    auto genomeDescription = genome == creatureGenomes.end() ? nullptr : genome->second;
                    if (genomeDescription != nullptr && geneIndex < genomeDescription->_genes.size())
                    {
                        state.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
                        state.constructorNodeCount = UInt(genomeDescription->_genes.at(geneIndex)._nodes.size());
                    }
                }
                if (cell.getCellType() == CellType_Digestor)
                {
                    state.rawEnergyConductivity = std::get<DigestorDesc>(cell._cellType)._rawEnergyConductivity;
                }
                state.lastConstructedCellId = cell._constructor.has_value() ? cell._constructor->_lastConstructedCellId.value_or(BIOLOGY_NO_CONSTRUCTED_CELL)
                                                                            : BIOLOGY_NO_CONSTRUCTED_CELL;
                auto found = creatureIndices.find(cell._creatureId);
                if (found == creatureIndices.end())
                {
                    state.creatureIndex = UInt(result.creatureStates.size());
                    creatureIndices.emplace(cell._creatureId, state.creatureIndex);
                    result.creatureStates.push_back({cell._creatureId, 0, 1, 0, 0});
                }
                else
                {
                    state.creatureIndex = found->second;
                }
                break;
            }
            }
            result.objectEnergies.push_back(energy);
            result.cellStates.push_back(state);
            NeuralNetworkData network;
            NeuralStateData neural;
            if (object.getObjectType() == ObjectType_Cell)
            {
                auto const& cell = object.getCellRef();
                auto const& sourceNetwork = cell._neuralNetwork;
                if (sourceNetwork._weights.size() != NEURAL_INPUT_COUNT * NEURAL_OUTPUT_COUNT || sourceNetwork._biases.size() != NEURAL_OUTPUT_COUNT
                    || sourceNetwork._activationFunctions.size() != NEURAL_OUTPUT_COUNT || sourceNetwork._connectionWeights.size() != CONNECTION_LIMIT
                    || cell._neuralActivity._signals.size() != NEURAL_SIGNAL_COUNT || cell._neuralActivity._memory.size() != NEURAL_MEMORY_COUNT)
                {
                    throw std::invalid_argument("Invalid ALIEN neural network dimensions");
                }
                network = toNeuralNetworkData(sourceNetwork);
                std::ranges::copy(cell._neuralActivity._signals, neural.activity.signals);
                std::ranges::copy(cell._neuralActivity._memory, neural.activity.memory);
                neural.eventPosition = {cell._eventPos.x, cell._eventPos.y};
                neural.event = UInt(cell._event);
                neural.eventCounter = std::uint8_t(cell._eventCounter);
                neural.highlightIntensity = cell._highlightIntensity;
            }
            result.neuralNetworks.push_back(network);
            result.neuralStates.push_back(neural);
            SignalCellData signal;
            SensorCellData sensor;
            MuscleCellData muscle;
            if (object.getObjectType() == ObjectType_Cell)
            {
                auto const& cell = object.getCellRef();
                encodeCellFunctions(cell, signal, sensor, muscle, result.signalEntries);
            }
            result.signalCells.push_back(signal);
            result.sensorCells.push_back(sensor);
            result.muscleCells.push_back(muscle);
        }
        std::unordered_map<std::uint64_t, bool> energyIds;
        result.energies.reserve(description._energies.size());
        result.energyIds.reserve(description._energies.size());
        for (auto const& energy : description._energies)
        {
            if (!energyIds.emplace(energy._id, true).second || indices.contains(energy._id) || energy._color < 0 || energy._color >= int(COLOR_COUNT)
                || !std::isfinite(energy._energy) || energy._energy < 0 || !std::isfinite(energy._pos.x) || !std::isfinite(energy._pos.y)
                || !std::isfinite(energy._vel.x) || !std::isfinite(energy._vel.y))
            {
                throw std::invalid_argument("Invalid or duplicate ALIEN energy particle");
            }
            result.energies.push_back({{energy._pos.x, energy._pos.y}, {energy._vel.x, energy._vel.y}, energy._energy, UInt(energy._color)});
            result.energyIds.push_back(energy._id);
        }
        std::uint64_t maximumId = 0;
        for (auto id : result.objectIds)
        {
            maximumId = std::max(maximumId, id);
        }
        for (auto id : result.energyIds)
        {
            maximumId = std::max(maximumId, id);
        }
        for (auto const& creature : result.creatureStates)
        {
            maximumId = std::max(maximumId, creature.id);
        }
        for (auto const& genome : description._genomes)
        {
            maximumId = std::max(maximumId, genome._id);
        }
        result.nextEntityId = maximumId == std::numeric_limits<std::uint64_t>::max() ? 0 : maximumId + 1;
        validateSignalCells(result.signalCells, result.signalEntries);
        validateSensorCells(result.sensorCells);
        validateMuscleCells(result.muscleCells);
        validateGenomeTemplates(result.constructorGenes, result.constructorNodes, result.genomeGenes, result.genomeNodes, result.genomeEntries);
        return result;
    }

    MetalSceneConverter::ObjectMetadata MetalSceneConverter::captureObjectMetadata(ContentDesc const& description)
    {
        ObjectMetadata result;
        for (auto const& object : description._objects)
        {
            if (object.getObjectType() == ObjectType_Fluid)
            {
                auto glow = object.getFluidRef()._glow;
                if (std::bit_cast<uint32_t>(glow) != 0)
                {
                    result.fluidGlow.emplace(object._id, glow);
                }
            }
            else if (object.getObjectType() == ObjectType_Cell)
            {
                auto const& cell = object.getCellRef();
                ObjectMetadata::CellFields fields;
                fields.type = cell.getCellType();
                if (auto sensor = std::get_if<SensorDesc>(&cell._cellType))
                {
                    if (auto mode = std::get_if<DetectCreatureDesc>(&sensor->_mode))
                    {
                        fields.hasBounds = true;
                        fields.minNumCells = mode->_minNumCells;
                        fields.maxNumCells = mode->_maxNumCells;
                    }
                }
                else if (auto reconnector = std::get_if<ReconnectorDesc>(&cell._cellType))
                {
                    if (auto mode = std::get_if<ReconnectCreatureDesc>(&reconnector->_mode))
                    {
                        fields.hasBounds = true;
                        fields.minNumCells = mode->_minNumCells;
                        fields.maxNumCells = mode->_maxNumCells;
                    }
                }
                if (cell._constructor)
                {
                    fields.hasConstructor = true;
                    fields.autoTriggerInterval = cell._constructor->_autoTriggerInterval;
                }
                if (fields.hasBounds || fields.hasConstructor)
                {
                    result.cells.emplace(object._id, fields);
                }
            }
        }
        return result;
    }

    LiveSceneMetadata MetalSceneConverter::selectLiveMetadata(ContentDesc const& description)
    {
        LiveSceneMetadata result;
        indexObjects(description);
        std::unordered_set<std::uint64_t> neededCreatures;
        for (auto const& object : description._objects)
        {
            if (object.getObjectType() == ObjectType_Cell)
            {
                neededCreatures.insert(object.getCellRef()._creatureId);
            }
        }
        std::unordered_set<std::uint64_t> creatureIds;
        std::unordered_set<std::uint64_t> neededGenomes;
        for (std::size_t index = 0; index < description._creatures.size(); ++index)
        {
            auto const& creature = description._creatures.at(index);
            if (!creatureIds.insert(creature._id).second)
            {
                throw std::invalid_argument("Duplicate creature metadata during Metal scene export");
            }
            if (neededCreatures.contains(creature._id))
            {
                neededGenomes.insert(creature._genomeId);
                result.creatures.push_back(index);
            }
        }
        for (auto id : neededCreatures)
        {
            if (!creatureIds.contains(id))
            {
                throw std::invalid_argument("A live Metal cell refers to missing creature metadata");
            }
        }
        std::unordered_set<std::uint64_t> genomeIds;
        for (std::size_t index = 0; index < description._genomes.size(); ++index)
        {
            auto const& genome = description._genomes.at(index);
            if (!genomeIds.insert(genome._id).second)
            {
                throw std::invalid_argument("Duplicate genome metadata during Metal scene export");
            }
            if (neededGenomes.contains(genome._id))
            {
                result.genomes.push_back(index);
            }
        }
        for (auto id : neededGenomes)
        {
            if (!genomeIds.contains(id))
            {
                throw std::invalid_argument("A live Metal creature refers to missing genome metadata");
            }
        }
        return result;
    }

    ContentDesc MetalSceneConverter::getLiveScene(ContentDesc description)
    {
        auto selection = selectLiveMetadata(description);
        std::vector<CreatureDesc> creatures;
        std::vector<GenomeDesc> genomes;
        creatures.reserve(selection.creatures.size());
        genomes.reserve(selection.genomes.size());
        for (auto index : selection.creatures)
        {
            creatures.push_back(std::move(description._creatures.at(index)));
        }
        for (auto index : selection.genomes)
        {
            genomes.push_back(std::move(description._genomes.at(index)));
        }
        description._creatures = std::move(creatures);
        description._genomes = std::move(genomes);
        return description;
    }

    void MetalSceneConverter::updateScene(
        ContentDesc& description,
        std::span<Particle const> particles,
        std::span<Connection const> connections,
        std::span<ParticleProperties const> properties,
        std::span<ObjectEnergy const> objectEnergies,
        std::span<EnergyParticle const> energies,
        std::span<std::uint64_t const> energyIds,
        std::span<CellStateData const> cellStates,
        std::span<CreatureStateData const> creatureStates,
        std::span<NeuralStateData const> neuralStates,
        std::span<SignalCellData const> signalCells,
        std::span<SignalEntryData const> signalEntries,
        std::span<SensorCellData const> sensorCells,
        std::span<MuscleCellData const> muscleCells,
        bool allowObjectRemoval,
        std::span<GenomeStateData const> genomeStates,
        std::span<GenomeNodeTemplate const> genomeNodes,
        std::span<NeuralNetworkData const> neuralNetworks,
        std::span<GenomeGeneData const> genomeGenes,
        std::span<SignalEntryData const> genomeEntries,
        std::span<ConstructorNodeData const> genomeConstructors)
    {
        SceneView view{
            .particles = particles,
            .connections = connections,
            .properties = properties,
            .objectEnergies = objectEnergies,
            .energies = energies,
            .cellStates = cellStates,
            .creatureStates = creatureStates,
            .neuralStates = neuralStates,
            .signalCells = signalCells,
            .signalEntries = signalEntries,
            .sensorCells = sensorCells,
            .muscleCells = muscleCells,
            .genomeStates = genomeStates,
            .genomeNodes = genomeNodes,
            .neuralNetworks = neuralNetworks,
            .genomeGenes = genomeGenes,
            .genomeEntries = genomeEntries,
            .genomeConstructors = genomeConstructors};
        description = updateOwnedScene(description, view, energyIds, allowObjectRemoval);
    }

    ContentDesc
    MetalSceneConverter::updateOwnedScene(
        ContentDesc updated,
        SceneView const& view,
        std::span<std::uint64_t const> energyIds,
        bool allowObjectRemoval,
        ObjectMetadata const* objectMetadata)
    {
        auto particles = view.particles;
        auto connections = view.connections;
        auto properties = view.properties;
        auto objectEnergies = view.objectEnergies;
        auto energies = view.energies;
        auto cellStates = view.cellStates;
        auto creatureStates = view.creatureStates;
        auto neuralStates = view.neuralStates;
        auto signalCells = view.signalCells;
        auto signalEntries = view.signalEntries;
        auto sensorCells = view.sensorCells;
        auto muscleCells = view.muscleCells;
        auto genomeStates = view.genomeStates;
        auto genomeNodes = view.genomeNodes;
        auto neuralNetworks = view.neuralNetworks;
        auto genomeGenes = view.genomeGenes;
        auto genomeEntries = view.genomeEntries;
        auto reconstructObjects = objectMetadata != nullptr;
        if (reconstructObjects && (!updated._objects.empty() || cellStates.size() != particles.size()
            || neuralStates.size() != particles.size() || !view.hasCompleteNeuralNetworks() || signalCells.size() != particles.size()
            || !view.hasCompleteSensorCells() || muscleCells.size() != particles.size()))
        {
            throw std::invalid_argument("Metal object reconstruction requires an empty object cache and complete live planes");
        }
        if (!genomeStates.empty())
        {
            std::unordered_set<uint64_t> existingGenomes;
            existingGenomes.reserve(updated._genomes.size());
            for (auto const& genome : updated._genomes)
            {
                existingGenomes.insert(genome._id);
            }
            for (auto const& genome : genomeStates)
            {
                if (!existingGenomes.contains(genome.id)
                    && (std::ranges::any_of(objectEnergies, [&](auto const& energy) { return energy.id == genome.id; })
                        || std::ranges::find(energyIds, genome.id) != energyIds.end()
                        || std::ranges::any_of(creatureStates, [&](auto const& creature) { return creature.id == genome.id; })))
                {
                    throw std::invalid_argument("Metal genome ID collides with a live entity");
                }
            }
            appendGenomeReadback(updated, genomeStates, genomeNodes, genomeGenes, genomeEntries, view.genomeConstructors);
        }
        std::unordered_map<UInt64, GenomeStateData const*> genomeStatesById;
        genomeStatesById.reserve(genomeStates.size());
        for (auto const& state : genomeStates)
        {
            genomeStatesById.emplace(state.id, &state);
        }
        auto foundingGenome = [&](UInt64 id)
        {
            std::unordered_set<UInt64> visited;
            while (visited.insert(id).second)
            {
                auto found = genomeStatesById.find(id);
                if (found == genomeStatesById.end() || found->second->ancestorId == BIOLOGY_NO_CONSTRUCTED_CELL)
                {
                    return id;
                }
                id = found->second->ancestorId;
            }
            return UInt64(BIOLOGY_NO_CONSTRUCTED_CELL);
        };
        if (particles.size() != properties.size() || particles.size() != objectEnergies.size() || (!cellStates.empty() && cellStates.size() != particles.size())
            || (!neuralStates.empty() && neuralStates.size() != particles.size()) || (!signalCells.empty() && signalCells.size() != particles.size())
            || ((!sensorCells.empty() || !view.sensorCellIndices.empty()) && !view.hasCompleteSensorCells()) || (!muscleCells.empty() && muscleCells.size() != particles.size())
            || ((!neuralNetworks.empty() || !view.neuralNetworkIndices.empty()) && !view.hasCompleteNeuralNetworks()))
        {
            throw std::invalid_argument("Metal scene planes must contain the same number of objects");
        }
        if (particles.size() >= INVALID_INDEX)
        {
            throw std::length_error("Too many ALIEN objects for Metal indices");
        }
        auto const indices = indexObjects(updated);
        auto originalObjectCount = updated._objects.size();
        std::vector<bool> survivingObjects(originalObjectCount);
        std::size_t matchedObjects = 0;
        std::unordered_map<std::uint64_t, GenomeDesc const*> sourceGenomes;
        sourceGenomes.reserve(updated._genomes.size());
        for (auto const& genome : updated._genomes)
        {
            if (!sourceGenomes.emplace(genome._id, &genome).second)
            {
                throw std::invalid_argument("Duplicate ALIEN genome metadata during Metal readback");
            }
        }
        boost::unordered_flat_set<std::uint64_t> readbackIds;
        readbackIds.reserve(particles.size());
        std::unordered_set<std::uint64_t> originalEnergyIds;
        originalEnergyIds.reserve(updated._energies.size());
        for (auto const& energy : updated._energies)
        {
            originalEnergyIds.insert(energy._id);
        }
        std::vector<std::uint64_t> objectIds;
        objectIds.reserve(particles.size());
        std::vector<UInt> destinations;
        destinations.reserve(particles.size());
        updateEnergiesAtObjectIndices(updated, energies, energyIds, true, indices);
        std::unordered_set<std::uint64_t> liveEnergyIds(energyIds.begin(), energyIds.end());
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto id = objectEnergies[i].id;
            auto const& particle = particles[i];
            auto const& property = properties[i];
            if (!readbackIds.insert(id).second || liveEnergyIds.contains(id) || originalEnergyIds.contains(id) || property.type > CELL_PARTICLE
                || property.color >= COLOR_COUNT || !std::isfinite(particle.stiffness) || particle.stiffness < 0 || !std::isfinite(particle.position.x)
                || !std::isfinite(particle.position.y) || !std::isfinite(particle.velocity.x) || !std::isfinite(particle.velocity.y)
                || (particle.flags & ~(STATIC_PARTICLE | DETACHED_PARTICLE | STICKY_PARTICLE)) != 0)
            {
                throw std::invalid_argument("Invalid Metal scene object or colliding entity ID");
            }
            auto found = indices.find(id);
            if (found == indices.end())
            {
                ObjectTypeDesc type = FreeCellDesc();
                if (property.type == CELL_PARTICLE)
                {
                    if (cellStates.empty() || cellStates[i].creatureIndex >= creatureStates.size())
                    {
                        throw std::invalid_argument("New Metal cells require valid creature and cell-state metadata");
                    }
                    auto const& state = cellStates[i];
                    auto const& creature = creatureStates[state.creatureIndex];
                    auto genome = sourceGenomes.find(creature.genomeId);
                    if (genome == sourceGenomes.end())
                    {
                        throw std::invalid_argument("New Metal cells require a known genome and gene");
                    }
                    CellDesc cell;
                    if (!signalCells.empty() && !sensorCells.empty() && !muscleCells.empty() && !neuralNetworks.empty())
                    {
                        GenomeNodeTemplate live{};
                        live.cell = state;
                        live.signal = signalCells[i];
                        live.sensor = view.getSensorCell(i);
                        live.muscle = muscleCells[i];
                        auto type = defaultGenomeCellType(live.signal.type);
                        applyGenomeCellMode(type, live, true);
                        applyGenomeCellProperties(type, live, signalEntries);
                        cell._cellType = genomeCellTypeToDescription(type);
                        if ((state.flags & BIOLOGY_CONSTRUCTOR) != 0)
                        {
                            cell._constructor = ConstructorDesc()
                                                    .autoTriggerInterval(
                                                        state.constructorAutoTriggerInterval == 0
                                                            ? std::nullopt
                                                            : std::optional<int>(std::bit_cast<int>(state.constructorAutoTriggerInterval)))
                                                    .constructionAngle(state.constructorAngle)
                                                    .provideEnergy(ProvideEnergy(state.constructorProvideEnergy))
                                                    .separation(state.constructorSeparation != 0)
                                                    .numBranches(int(state.constructorNumBranches))
                                                    .numConcatenations(std::bit_cast<int>(state.constructorNumConcatenations))
                                                    .geneIndex(int(state.constructorGeneIndex));
                        }
                    }
                    else
                    {
                        if (state.geneIndex >= genome->second->_genes.size())
                        {
                            throw std::invalid_argument("New Metal cells require a known genome gene");
                        }
                        auto const& gene = genome->second->_genes.at(state.geneIndex);
                        if (state.nodeIndex >= gene._nodes.size())
                        {
                            throw std::invalid_argument("New Metal cell node exceeds its genome gene");
                        }
                        auto const& node = gene._nodes.at(state.nodeIndex);
                        auto const& typeNode = gene._homogeneousCellType ? gene._nodes.at(0) : node;
                        auto const& network = node._neuralNetwork;
                        cell = CellDesc()
                                        .creatureId(creature.id)
                                        .constructionId(int(property.constructionId))
                                        .cellType(genomeCellTypeToDescription(typeNode._cellType))
                                        .neuralNetwork(NeuralNetDesc()
                                                           .weights(network._weights)
                                                           .biases(network._biases)
                                                           .activationFunctions(network._activationFunctions)
                                                           .connectionWeights(network._connectionWeights));
                        if (node._constructor)
                        {
                            auto const& constructor = *node._constructor;
                            cell._constructor = ConstructorDesc()
                                                    .autoTriggerInterval(constructor._autoTriggerInterval)
                                                    .constructionAngle(constructor._constructionAngle)
                                                    .provideEnergy(ProvideEnergy(state.constructorProvideEnergy))
                                                    .separation(constructor._separation)
                                                    .numBranches(int(std::uint8_t(constructor._numBranches)))
                                                    .numConcatenations(constructor._numConcatenations)
                                                    .geneIndex(int(std::uint16_t(constructor._geneIndex)));
                        }
                    }
                    cell._creatureId = creature.id;
                    cell._constructionId = int(property.constructionId);
                    if (objectMetadata)
                    {
                        auto foundMetadata = objectMetadata->cells.find(id);
                        if (foundMetadata != objectMetadata->cells.end())
                        {
                            auto const& fields = foundMetadata->second;
                            if (fields.type != cell.getCellType() || fields.hasConstructor != cell._constructor.has_value())
                            {
                                throw std::invalid_argument("Metal object reconstruction changed cached cell metadata");
                            }
                            if (fields.hasConstructor)
                            {
                                cell._constructor->_autoTriggerInterval = fields.autoTriggerInterval;
                            }
                            if (fields.hasBounds && fields.type == CellType_Sensor)
                            {
                                auto& mode = std::get<DetectCreatureDesc>(std::get<SensorDesc>(cell._cellType)._mode);
                                mode._minNumCells = fields.minNumCells;
                                mode._maxNumCells = fields.maxNumCells;
                            }
                            else if (fields.hasBounds && fields.type == CellType_Reconnector)
                            {
                                auto& mode = std::get<ReconnectCreatureDesc>(std::get<ReconnectorDesc>(cell._cellType)._mode);
                                mode._minNumCells = fields.minNumCells;
                                mode._maxNumCells = fields.maxNumCells;
                            }
                        }
                    }
                    type = cell;
                }
                else if (reconstructObjects && property.type == SOLID_PARTICLE)
                {
                    type = SolidDesc();
                }
                else if (reconstructObjects && property.type == FLUID_PARTICLE)
                {
                    auto foundGlow = objectMetadata->fluidGlow.find(id);
                    type = FluidDesc().glow(foundGlow == objectMetadata->fluidGlow.end() ? 0.0f : foundGlow->second);
                }
                else if (property.type != FREE_CELL_PARTICLE)
                {
                    throw std::invalid_argument("New Metal scene objects must be free cells or genome-backed cells");
                }
                if (updated._objects.size() >= INVALID_INDEX)
                {
                    throw std::length_error("Too many ALIEN objects for Metal indices");
                }
                if (updated._objects.size() == updated._objects.capacity())
                {
                    constexpr std::size_t MAX_READBACK_GROWTH_SPARE = 65536;
                    auto spare = std::max(std::size_t(1), std::min(updated._objects.size() / 4, MAX_READBACK_GROWTH_SPARE));
                    updated._objects.reserve(std::min(std::size_t(INVALID_INDEX), updated._objects.size() + spare));
                }
                destinations.push_back(UInt(updated._objects.size()));
                updated._objects.push_back(ObjectDesc(!reconstructObjects)
                                               .id(id)
                                               .stiffness(particle.stiffness)
                                               .color(int(property.color))
                                               .isStatic((particle.flags & STATIC_PARTICLE) != 0)
                                               .sticky((particle.flags & STICKY_PARTICLE) != 0)
                                               .type(type));
            }
            else
            {
                auto& object = updated._objects.at(found->second);
                if (UInt(object.getObjectType()) != property.type)
                {
                    throw std::invalid_argument("Metal scene readback changed an existing object type");
                }
                object._color = int(property.color);
                object._isStatic = (particle.flags & STATIC_PARTICLE) != 0;
                object._sticky = (particle.flags & STICKY_PARTICLE) != 0;
                survivingObjects.at(found->second) = true;
                ++matchedObjects;
                destinations.push_back(found->second);
            }
            objectIds.push_back(id);
        }
        if (matchedObjects != originalObjectCount)
        {
            if (!allowObjectRemoval)
            {
                throw std::invalid_argument("Metal scene readback is missing an existing object");
            }
            for (std::size_t i = 0; i < originalObjectCount; ++i)
            {
                if (!survivingObjects.at(i) && updated._objects.at(i)._isStatic)
                {
                    throw std::invalid_argument("Metal scene readback removed a static object");
                }
            }
            std::vector<UInt> compactedIndices(updated._objects.size());
            UInt count = 0;
            for (std::size_t i = 0; i < updated._objects.size(); ++i)
            {
                if (i < originalObjectCount && !survivingObjects.at(i))
                {
                    continue;
                }
                compactedIndices.at(i) = count;
                if (i != count)
                {
                    updated._objects.at(count) = std::move(updated._objects.at(i));
                }
                ++count;
            }
            updated._objects.resize(count);
            for (auto& destination : destinations)
            {
                destination = compactedIndices.at(destination);
            }
        }
        updateDescriptionAtIndices(updated, particles, connections, objectIds, destinations, true);
        std::unordered_set<std::uint64_t> newCreatures;
        if (!cellStates.empty() || (!creatureStates.empty() && particles.empty()))
        {
            std::unordered_map<std::uint64_t, std::size_t> creatureIndices;
            creatureIndices.reserve(creatureStates.size());
            for (std::size_t i = 0; i < creatureStates.size(); ++i)
            {
                auto const& creature = creatureStates[i];
                if (!creatureIndices.emplace(creature.id, i).second || !isValidCreatureState(creature))
                {
                    throw std::invalid_argument("Invalid Metal creature-state readback");
                }
            }
            std::unordered_map<std::uint64_t, GenomeDesc const*> genomes;
            genomes.reserve(updated._genomes.size());
            for (auto const& genome : updated._genomes)
            {
                if (!genomes.emplace(genome._id, &genome).second)
                {
                    throw std::invalid_argument("Duplicate ALIEN genome metadata during Metal readback");
                }
            }
            std::unordered_set<std::uint64_t> existingCreatures;
            existingCreatures.reserve(updated._creatures.size());
            std::unordered_set<std::uint64_t> implicitCreatures;
            for (auto const& creature : updated._creatures)
            {
                if (!existingCreatures.insert(creature._id).second || !creatureIndices.contains(creature._id))
                {
                    throw std::invalid_argument("Metal readback is missing an existing creature or contains duplicate metadata");
                }
                if (foundingGenome(creatureStates[creatureIndices.at(creature._id)].genomeId) != foundingGenome(creature._genomeId))
                {
                    throw std::invalid_argument("Metal readback changed an existing creature's genome reference");
                }
            }
            for (auto const& object : updated._objects)
            {
                if (indices.contains(object._id) && object.getObjectType() == ObjectType_Cell && !existingCreatures.contains(object.getCellRef()._creatureId))
                {
                    implicitCreatures.insert(object.getCellRef()._creatureId);
                }
            }
            auto anchoredCreatures = existingCreatures;
            for (auto const& state : creatureStates)
            {
                auto genome = genomes.find(state.genomeId);
                if (genome != genomes.end() && state.resistanceToInjection != UInt(genome->second->_resistanceToInjection))
                {
                    throw std::invalid_argument("Metal creature resistance does not match its shared genome");
                }
                if (existingCreatures.contains(state.id) || implicitCreatures.contains(state.id))
                {
                    continue;
                }
                if (state.id == 0 || state.id == BIOLOGY_NO_CONSTRUCTED_CELL || readbackIds.contains(state.id) || originalEnergyIds.contains(state.id)
                    || liveEnergyIds.contains(state.id) || genomes.contains(state.id) || genome == genomes.end())
                {
                    throw std::invalid_argument("New Metal creature has a colliding ID or unknown genome");
                }
                auto ancestor = state.ancestorId;
                std::unordered_set<std::uint64_t> visited{state.id};
                while (!anchoredCreatures.contains(ancestor))
                {
                    auto parent = creatureIndices.find(ancestor);
                    if (parent == creatureIndices.end() || !visited.insert(ancestor).second)
                    {
                        throw std::invalid_argument("New Metal creature has missing or cyclic ancestry");
                    }
                    ancestor = creatureStates[parent->second].ancestorId;
                }
                auto parent = creatureIndices.find(state.ancestorId);
                if (parent == creatureIndices.end() || foundingGenome(creatureStates[parent->second].genomeId) != foundingGenome(state.genomeId))
                {
                    throw std::invalid_argument("New Metal creature does not share its ancestor's genome");
                }
                anchoredCreatures.insert(visited.begin(), visited.end());
                newCreatures.insert(state.id);
                updated._creatures.push_back(CreatureDesc().id(state.id).genomeId(state.genomeId));
            }
            for (auto& creature : updated._creatures)
            {
                auto found = creatureIndices.find(creature._id);
                if (found == creatureIndices.end())
                {
                    throw std::invalid_argument("Metal creature-state readback is missing an existing creature");
                }
                creature._headUpdateId = std::bit_cast<int>(creatureStates[found->second].headUpdateId);
                creature._lineageId = std::bit_cast<int>(creatureStates[found->second].lineageId);
                creature._numCells = std::bit_cast<int>(creatureStates[found->second].numCells);
                auto const& state = creatureStates[found->second];
                creature._genomeId = state.genomeId;
                creature._generation = std::bit_cast<int>(state.generation);
                creature._mutationState = MutationState(state.mutationState);
                creature._accumulatedMutations = state.accumulatedMutations;
                creature._accumulatedMutationsInLineage = state.accumulatedMutationsInLineage;
                creature._nextConstructionId = state.nextConstructionId;
                auto ancestor = state.ancestorId;
                creature._ancestorId = ancestor == BIOLOGY_NO_CONSTRUCTED_CELL ? std::nullopt : std::optional<std::uint64_t>(ancestor);
            }
        }
        if (!muscleCells.empty())
        {
            validateMuscleCells(muscleCells);
        }
        if (!sensorCells.empty())
        {
            for (std::size_t i = 0; i < particles.size(); ++i)
            {
                validateSensorCell(view.getSensorCell(i));
            }
        }
        if (!signalCells.empty())
        {
            validateSignalCells(signalCells, signalEntries);
        }
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& object = updated._objects.at(destinations.at(i));
            validateObjectEnergy(objectEnergies[i]);
            updateObjectEnergy(object, objectEnergies[i]);
            if (!cellStates.empty() && !isValidCellState(cellStates[i]))
            {
                throw std::invalid_argument("Invalid Metal cell-state readback");
            }
            if (!neuralStates.empty() && !isValidNeuralState(neuralStates[i]))
            {
                throw std::invalid_argument("Invalid Metal neural-state readback");
            }
            if (object.getObjectType() != ObjectType_Cell)
            {
                continue;
            }
            auto& cell = object.getCellRef();
            auto cellType = cell.getCellType();
            if (!cellStates.empty())
            {
                auto const& state = cellStates[i];
                if (state.creatureIndex >= creatureStates.size()
                    || creatureStates[state.creatureIndex].id != (UInt64(properties[i].creatureIdLow) | (UInt64(properties[i].creatureIdHigh) << 32))
                    || ((state.flags & BIOLOGY_CONSTRUCTOR) != 0) != cell._constructor.has_value())
                {
                    throw std::invalid_argument("Metal cell-state readback changed creature or constructor metadata");
                }
                auto const& creature = creatureStates[state.creatureIndex];
                if (creature.id != cell._creatureId)
                {
                    if (!cell._constructor || !newCreatures.contains(creature.id))
                    {
                        throw std::invalid_argument("Only constructor cells can move into a newly cloned Metal creature");
                    }
                    cell._creatureId = creature.id;
                }
                cell._nodeIndex = int(state.nodeIndex);
                cell._geneIndex = int(state.geneIndex);
                cell._concatenationIndex = std::bit_cast<int>(state.concatenationIndex);
                cell._branchIndex = int(state.branchIndex);
                cell._cellState = int(state.state);
                cell._activationTime = std::bit_cast<int>(state.activationTime);
                cell._lastUpdate = int(state.lastUpdate);
                cell._headUpdateId = std::bit_cast<int>(state.headUpdateId);
                cell._frontAngle = state.frontAngle == BIOLOGY_UNSET_FRONT_ANGLE ? std::nullopt : std::optional<float>(state.frontAngle);
                cell._headCell = (state.flags & BIOLOGY_HEAD_CELL) != 0;
                if (cellType == CellType_Digestor)
                {
                    std::get<DigestorDesc>(cell._cellType)._rawEnergyConductivity = state.rawEnergyConductivity;
                }
                if (cell._constructor)
                {
                    if (state.constructorAutoTriggerInterval != UInt(cell._constructor->_autoTriggerInterval.value_or(0))
                        || state.constructorAngle != cell._constructor->_constructionAngle
                        || state.constructorSeparation != (cell._constructor->_separation ? 1u : 0u))
                    {
                        throw std::invalid_argument("Metal readback changed immutable constructor configuration");
                    }
                    cell._constructor->_provideEnergy = ProvideEnergy(state.constructorProvideEnergy);
                    cell._constructor->_reservedEnergy = state.constructorReservedEnergy;
                    cell._constructor->_geneIndex = int(state.constructorGeneIndex);
                    cell._constructor->_currentOffspring = int(state.constructorCurrentOffspring);
                    cell._constructor->_lastConstructedCellId =
                        state.lastConstructedCellId == BIOLOGY_NO_CONSTRUCTED_CELL ? std::nullopt : std::optional<std::uint64_t>(state.lastConstructedCellId);
                }
            }
            if (!neuralNetworks.empty())
            {
                applyNeuralNetworkData(cell._neuralNetwork, view.getNeuralNetwork(i));
            }
            if (!neuralStates.empty())
            {
                auto const& state = neuralStates[i];
                if (cell._neuralActivity._signals.size() != NEURAL_SIGNAL_COUNT || cell._neuralActivity._memory.size() != NEURAL_MEMORY_COUNT)
                {
                    throw std::invalid_argument("Invalid ALIEN neural activity dimensions during readback");
                }
                std::ranges::copy(state.activity.signals, cell._neuralActivity._signals.begin());
                std::ranges::copy(state.activity.memory, cell._neuralActivity._memory.begin());
                cell._event = CellEvent(state.event);
                cell._eventCounter = int(state.eventCounter);
                cell._highlightIntensity = std::uint8_t(state.highlightIntensity);
                cell._eventPos = {state.eventPosition.x, state.eventPosition.y};
            }
            if (!muscleCells.empty() && cellType == CellType_Muscle)
            {
                updateMuscleDescription(std::get<MuscleDesc>(cell._cellType), muscleCells[i]);
            }
            if (!sensorCells.empty() && cellType == CellType_Sensor)
            {
                auto& description = std::get<SensorDesc>(cell._cellType);
                auto const& sensor = view.getSensorCell(i);
                if (sensor.mode != UInt(description.getMode()))
                {
                    throw std::invalid_argument("Metal sensor readback changed the mode");
                }
                description._lastMatch = sensor.lastMatchAvailable == 0
                    ? std::nullopt
                    : std::optional<SensorLastMatchDesc>(SensorLastMatchDesc()
                                                             .creatureIdPart(std::uint16_t(sensor.lastMatchCreatureIdPart))
                                                             .pos({sensor.lastMatchPosition.x, sensor.lastMatchPosition.y}));
            }
            if (!signalCells.empty())
            {
                auto const& signal = signalCells[i];
                if (signal.type != UInt(cellType))
                {
                    throw std::invalid_argument("Metal signal-cell readback changed the cell type");
                }
                if (cellType == CellType_Reconnector)
                {
                    auto const& reconnector = std::get<ReconnectorDesc>(cell._cellType);
                    bool valid = signal.mode == UInt(reconnector.getMode());
                    if (valid && signal.mode == RECONNECT_FREE_CELL)
                    {
                        valid = signal.reconnectorColors == std::uint16_t(std::get<ReconnectFreeCellDesc>(reconnector._mode)._restrictToColors);
                    }
                    else if (valid && signal.mode == RECONNECT_CREATURE)
                    {
                        auto const& mode = std::get<ReconnectCreatureDesc>(reconnector._mode);
                        valid = signal.reconnectorColors == std::uint16_t(mode._restrictToColors)
                            && signal.reconnectorMinCells == UInt(mode._minNumCells.value_or(0))
                            && signal.reconnectorMaxCells == UInt(mode._maxNumCells.value_or(0)) && signal.lineageRestriction == UInt(mode._restrictToLineage);
                    }
                    if (!valid)
                    {
                        throw std::invalid_argument("Metal reconnector readback changed its restrictions");
                    }
                }
                else if (cellType == CellType_Detonator)
                {
                    auto& detonator = std::get<DetonatorDesc>(cell._cellType);
                    detonator._state = DetonatorState(signal.detonatorState);
                    detonator._countdown = signal.detonatorCountdown;
                }
                else if (cellType == CellType_Depot)
                {
                    std::get<DepotDesc>(cell._cellType)._storedUsableEnergy = signal.depotStored;
                }
                else if (cellType == CellType_Attacker || cellType == CellType_Defender)
                {
                    auto mode = cellType == CellType_Attacker ? UInt(std::get<AttackerDesc>(cell._cellType).getMode())
                                                                        : UInt(std::get<DefenderDesc>(cell._cellType)._mode);
                    if (signal.mode != mode)
                    {
                        throw std::invalid_argument("Metal attacker or defender readback changed the mode");
                    }
                }
                else if (cellType == CellType_Injector)
                {
                    if (signal.injectorGeneIndex != std::uint16_t(std::get<InjectorDesc>(cell._cellType)._geneIndex))
                    {
                        throw std::invalid_argument("Metal injector readback changed its gene index");
                    }
                }
                else if (cellType == CellType_Communicator)
                {
                    if (signal.mode != UInt(std::get<CommunicatorDesc>(cell._cellType).getMode()))
                    {
                        throw std::invalid_argument("Metal communicator readback changed the mode");
                    }
                }
                else if (cellType == CellType_Generator)
                {
                    auto& generator = std::get<GeneratorDesc>(cell._cellType);
                    if (signal.mode != UInt(generator.getMode()))
                    {
                        throw std::invalid_argument("Metal generator readback changed the mode");
                    }
                    generator._numPulses = std::bit_cast<int>(signal.numPulses);
                }
                else if (cellType == CellType_Memory)
                {
                    auto& memory = std::get<MemoryDesc>(cell._cellType);
                    if (signal.mode != UInt(memory.getMode()))
                    {
                        throw std::invalid_argument("Metal memory readback changed the mode");
                    }
                    memory._signalEntries.resize(signal.entryCount);
                    for (UInt j = 0; j < signal.entryCount; ++j)
                    {
                        auto& channels = memory._signalEntries.at(j)._channels;
                        channels.assign(signalEntries[signal.entryStart + j].channels, signalEntries[signal.entryStart + j].channels + NEURAL_SIGNAL_COUNT);
                    }
                    if (signal.mode == MEMORY_DELAY)
                    {
                        auto& delay = std::get<SignalDelayDesc>(memory._mode);
                        delay._numSignalEntriesInitialized = int(signal.initialized);
                        delay._ringBufferIndex = int(signal.ringIndex);
                    }
                    else if (signal.mode == MEMORY_RECORDER)
                    {
                        auto& recorder = std::get<SignalRecorderDesc>(memory._mode);
                        recorder._state = SignalRecorderState(signal.recorderState);
                        recorder._numWrittenSignalEntries = int(signal.written);
                        recorder._numReadSignalEntries = int(signal.read);
                    }
                }
            }
        }
        return updated;
    }

    void MetalSceneConverter::updateEnergies(
        ContentDesc& description,
        std::span<EnergyParticle const> energies,
        std::span<std::uint64_t const> energyIds,
        bool allowNewParticles)
    {
        updateEnergiesAtObjectIndices(description, energies, energyIds, allowNewParticles, indexObjects(description));
    }

    namespace
    {
        void updateEnergiesAtObjectIndices(
            ContentDesc& description,
            std::span<EnergyParticle const> energies,
            std::span<std::uint64_t const> energyIds,
            bool allowNewParticles,
            boost::unordered_flat_map<std::uint64_t, UInt> const& objectIndices)
        {
            if ((!allowNewParticles && energies.size() > description._energies.size()) || energies.size() != energyIds.size())
            {
                throw std::invalid_argument("Metal energy IDs and ALIEN energy counts must match");
            }
            std::unordered_map<std::uint64_t, std::size_t> indices;
            for (std::size_t i = 0; i < description._energies.size(); ++i)
            {
                if (!indices.emplace(description._energies.at(i)._id, i).second)
                {
                    throw std::invalid_argument("Duplicate energy ID in the ALIEN scene");
                }
            }
            std::vector<std::size_t> destinations;
            boost::unordered_flat_set<std::uint64_t> readbackIds;
            for (std::size_t i = 0; i < energies.size(); ++i)
            {
                auto found = indices.find(energyIds[i]);
                auto const& energy = energies[i];
                if ((!allowNewParticles && found == indices.end()) || !readbackIds.insert(energyIds[i]).second || objectIndices.contains(energyIds[i])
                    || !std::isfinite(energy.position.x) || !std::isfinite(energy.position.y) || !std::isfinite(energy.velocity.x)
                    || !std::isfinite(energy.velocity.y) || !std::isfinite(energy.energy) || energy.energy < 0 || energy.color >= COLOR_COUNT)
                {
                    throw std::invalid_argument("Invalid Metal energy readback or unknown energy ID");
                }
                destinations.push_back(found == indices.end() ? std::numeric_limits<std::size_t>::max() : found->second);
                if (found != indices.end())
                {
                    indices.erase(found);
                }
            }
            auto updated = description._energies;
            for (std::size_t i = 0; i < energies.size(); ++i)
            {
                if (destinations.at(i) == std::numeric_limits<std::size_t>::max())
                {
                    continue;
                }
                auto& energy = updated.at(destinations.at(i));
                energy._pos = {energies[i].position.x, energies[i].position.y};
                energy._vel = {energies[i].velocity.x, energies[i].velocity.y};
                energy._energy = energies[i].energy;
                energy._color = int(energies[i].color);
            }
            std::erase_if(updated, [&](auto const& energy) { return indices.contains(energy._id); });
            for (std::size_t i = 0; i < energies.size(); ++i)
            {
                if (destinations.at(i) == std::numeric_limits<std::size_t>::max())
                {
                    updated.push_back(EnergyDesc()
                                          .id(energyIds[i])
                                          .pos({energies[i].position.x, energies[i].position.y})
                                          .vel({energies[i].velocity.x, energies[i].velocity.y})
                                          .energy(energies[i].energy)
                                          .color(int(energies[i].color)));
                }
            }
            description._energies = std::move(updated);
        }
    }

    void MetalSceneConverter::updateObjectEnergies(ContentDesc& description, std::span<ObjectEnergy const> energies, std::span<std::uint64_t const> objectIds)
    {
        if (energies.size() != description._objects.size() || energies.size() != objectIds.size())
        {
            throw std::invalid_argument("Metal object energy IDs and ALIEN object counts must match");
        }
        auto indices = indexObjects(description);
        std::vector<UInt> destinations;
        destinations.reserve(objectIds.size());
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            auto found = indices.find(objectIds[i]);
            if (found == indices.end())
            {
                throw std::invalid_argument("Invalid Metal object energy readback or unknown object ID");
            }
            destinations.push_back(found->second);
            indices.erase(found);
        }
        updateObjectEnergiesAtIndices(description, energies, destinations);
    }

    void
    MetalSceneConverter::updateObjectEnergiesAtIndices(ContentDesc& description, std::span<ObjectEnergy const> energies, std::span<UInt const> destinations)
    {
        for (auto const& energy : energies)
        {
            validateObjectEnergy(energy);
        }
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            updateObjectEnergy(description._objects.at(destinations[i]), energies[i]);
        }
    }

    void MetalSceneConverter::updateDescription(ContentDesc& description, std::span<Particle const> particles, std::span<std::uint64_t const> objectIds)
    {
        auto destinations = destinationIndices(description, particles, objectIds);
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& object = description._objects.at(destinations.at(i));
            object._pos = {particles[i].position.x, particles[i].position.y};
            object._vel = {particles[i].velocity.x, particles[i].velocity.y};
        }
    }

    void MetalSceneConverter::updateDescription(
        ContentDesc& description,
        std::span<Particle const> particles,
        std::span<Connection const> connections,
        std::span<std::uint64_t const> objectIds)
    {
        auto destinations = destinationIndices(description, particles, objectIds);
        updateDescriptionAtIndices(description, particles, connections, objectIds, destinations);
    }

    void MetalSceneConverter::updateDescriptionAtIndices(
        ContentDesc& description,
        std::span<Particle const> particles,
        std::span<Connection const> connections,
        std::span<std::uint64_t const> objectIds,
        std::span<UInt const> destinations,
        bool reuseConnectionStorage)
    {
        std::vector<std::vector<ConnectionDesc>> updatedConnections;
        if (!reuseConnectionStorage)
        {
            updatedConnections.resize(particles.size());
        }
        std::vector<bool> usedConnections(connections.size());
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto const& particle = particles[i];
            if (particle.connectionStart > connections.size() || particle.connectionCount > connections.size() - particle.connectionStart)
            {
                throw std::invalid_argument("Metal connection range lies outside the readback buffer");
            }
            auto& output = reuseConnectionStorage ? description._objects.at(destinations[i])._connections : updatedConnections.at(i);
            output.clear();
            output.reserve(particle.connectionCount);
            for (UInt j = 0; j < particle.connectionCount; ++j)
            {
                auto connectionIndex = particle.connectionStart + j;
                auto const& connection = connections[connectionIndex];
                if (usedConnections.at(connectionIndex) || connection.particleIndex >= particles.size() || !std::isfinite(connection.distance)
                    || connection.distance < 0 || !std::isfinite(connection.angleFromPrevious) || connection.angleFromPrevious < 0)
                {
                    throw std::invalid_argument("Invalid Metal connection in graph readback");
                }
                usedConnections.at(connectionIndex) = true;
                auto targetId = objectIds[connection.particleIndex];
                if (std::ranges::any_of(output, [&](auto const& previous) { return previous._objectId == targetId; }))
                {
                    throw std::invalid_argument("Duplicate target in Metal graph readback");
                }
                output.push_back(ConnectionDesc().objectId(targetId).distance(connection.distance).angleFromPrevious(connection.angleFromPrevious));
            }
        }
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& object = description._objects.at(destinations[i]);
            object._pos = {particles[i].position.x, particles[i].position.y};
            object._vel = {particles[i].velocity.x, particles[i].velocity.y};
            if (!reuseConnectionStorage)
            {
                object._connections = std::move(updatedConnections.at(i));
            }
        }
    }
}
