#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cooperative_groups.h>

#include <Data/CellTypeConstants.h>
#include <Data/EngineConstants.h>
#include <Data/NeuralNetWeight.h>
#include <Data/SimulationParameters.h>

#include "ConstructorHelper.cuh"
#include "EntityFactory.cuh"
#include "SimulationStatistics.cuh"

namespace cg_mutation = cooperative_groups;

class MutationProcessor
{
public:
    __inline__ __device__ static void applyMutations(SimulationData& data, SimulationStatistics& statistics, Creature* creature, Genome* genome);

    // Consecutive parts of applyMutations
    __inline__ __device__ static void applyNodeMutations(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyNumNodesMutations(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyNodeSectionMutations(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyRepetitionMutations(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyGeneMutations(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void updateAccumulatedMutationsAndLineageId(
        SimulationData& data,
        SimulationStatistics& statistics,
        Creature* creature,
        Genome* genome,
        float& accumulatedMutations);

private:
    // Upper bounds to avoid heap exhaustion.
    static auto constexpr MaxNodesPerGene = 2000;
    static auto constexpr MaxGenes = 1000;
    static auto constexpr MaxMutatedConcatenations = 100;

    // Probability that the cells after a new node get a random connection weight for it, so that its signals reach them.
    static auto constexpr WeightsForNewNodeProbability = 0.5f;

    static auto constexpr PredecessorConnectionIndex = 1;

    // Largest connection index at which a constructor cell usually holds the branch it builds. The index depends on the angles during
    // construction, the connections before it are its neighbors in its own gene.
    static auto constexpr MaxBranchConnectionIndex = 2;

    __inline__ __device__ static void applyMutations_neurons(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_connections(SimulationData& data, Genome* genome, float& accumulatedMutations);
    template <typename NumberOp, typename BoolOp, typename BitsetOp, typename EnumOp, typename SignalEntriesOp>
    __inline__ __device__ static void
    forEachCellTypeProperty(Genome* genome, Node& node, NumberOp numberOp, BoolOp boolOp, BitsetOp bitsetOp, EnumOp enumOp, SignalEntriesOp signalEntriesOp);
    __inline__ __device__ static void applyMutations_cellTypeProperties(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_geometry(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_cellTypeMode(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_cellType(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_customization(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_nodeCustomization(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_void(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void
    applyMutations_extendGene(SimulationData& data, Genome* genome, bool* newLastNodeNeedsWeights, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_addNode(SimulationData& data, Genome* genome, bool* newLastNodeNeedsWeights, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_trimGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_deleteNode(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_addGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_duplicateGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_deleteGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_swapGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_copyNodeSection(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_moveNodeSection(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static int getNumGeneReferences(Genome* genome, int geneIndex);
    __inline__ __device__ static Node* findNthGeneReference(Genome* genome, int geneIndex, int referenceIndex, bool& isInjector);
    __inline__ __device__ static void applyMutations_rollOutGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_compactGene(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static bool* selectGenes(SimulationData& data, Genome* genome, float geneProbability);
    __inline__ __device__ static int calcNumCopiesForRollOut(Genome* genome, int geneIndex);
    __inline__ __device__ static int calcNumNodesForCompaction(Genome* genome, int geneIndex);
    __inline__ __device__ static bool isReferencedByInjector(Genome* genome, int geneIndex);
    template <typename Func>
    __inline__ __device__ static void forEachConstructorBuildingGene(Genome* genome, int geneIndex, Func func);
    __inline__ __device__ static void repeatNodes(SimulationData& data, Gene& gene, int numNewNodes, bool restartConstructionAtCopies);
    __inline__ __device__ static void applyMutations_constructor(SimulationData& data, Genome* genome, float& accumulatedMutations);
    __inline__ __device__ static void applyMutations_meta(SimulationData& data, Genome* genome);

    __inline__ __device__ static void resetCellTypeModeToDefault(Node& node);
    __inline__ __device__ static void resetCellTypeToDefault(Node& node);
    __inline__ __device__ static CellType chooseRandomCellTypeExceptVoid(SimulationData& data);
    __inline__ __device__ static int chooseRandomTargetColor(SimulationData& data, int sourceColor);
    __inline__ __device__ static bool setRandomCellTypeMode(SimulationData& data, Node& node, bool excludeCurrentMode);
    __inline__ __device__ static void setRandomCellTypeProperties(SimulationData& data, Genome* genome, Node& node);
    __inline__ __device__ static void setRandomNeuralNetwork(SimulationData& data, Node& node);
    __inline__ __device__ static void initNewNode(SimulationData& data, Genome* genome, Node& node, int color);
    __inline__ __device__ static void initNewGene(Gene& gene);
    __inline__ __device__ static int parseMutationGeneNumber(Char64 const& name);
    __inline__ __device__ static void setDefaultGeneName(Gene& gene, int number);
    __inline__ __device__ static void assignDefaultGeneNames(Gene* genes, int oldNumGenes, int numAddedGenes);
    __inline__ __device__ static int findNodeForNewConstructor(SimulationData& data, Gene const& gene);
    __inline__ __device__ static bool insertNode(SimulationData& data, Genome* genome, Gene& gene, int position);
    __inline__ __device__ static void setRandomConnectionWeight(SimulationData& data, Node& node, int connectionIndex);
    __inline__ __device__ static void setWeightsForBuiltGene(SimulationData& data, Node& constructorNode);
    __inline__ __device__ static void setWeightsForNewLastNodes(SimulationData& data, Genome* genome, bool const* newLastNodeNeedsWeights);
    __inline__ __device__ static void removeNode(SimulationData& data, Gene& gene, int position);
    __inline__ __device__ static void correctGenome(SimulationData& data, Genome* genome);

    __inline__ __device__ static float generateGaussian(SimulationData& data);
    __inline__ __device__ static bool isRandomEvent(SimulationData& data, float probability);

    __inline__ __device__ static int getNumberOfNodes(Genome* genome);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/
__inline__ __device__ void MutationProcessor::applyMutations(SimulationData& data, SimulationStatistics& statistics, Creature* creature, Genome* genome)
{
    __shared__ float accumulatedMutations;
    auto block = cg_mutation::this_thread_block();

    if (block.thread_rank() == 0) {
        accumulatedMutations = 0.0f;
    }
    block.sync();

    applyNodeMutations(data, genome, accumulatedMutations);

    // Sync since following mutations may change entire genes
    block.sync();
    applyNumNodesMutations(data, genome, accumulatedMutations);

    // Sync since the copy-node-section mutation reads whole genes and rebuilds target genes (changing gene->nodes and numNodes)
    block.sync();
    applyNodeSectionMutations(data, genome, accumulatedMutations);

    // Sync since the roll out and compact gene mutations rebuild genes and change the constructors in other genes
    block.sync();
    applyRepetitionMutations(data, genome, accumulatedMutations);

    // Sync since the following mutations may add or remove whole genes (changing genome->genes and numGenes)
    block.sync();
    applyGeneMutations(data, genome, accumulatedMutations);

    block.sync();
    updateAccumulatedMutationsAndLineageId(data, statistics, creature, genome, accumulatedMutations);
}

__inline__ __device__ void MutationProcessor::applyNodeMutations(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    if (genome->applyMetaMutations) {
        applyMutations_meta(data, genome);
    }
    applyMutations_neurons(data, genome, accumulatedMutations);
    applyMutations_connections(data, genome, accumulatedMutations);
    applyMutations_cellTypeProperties(data, genome, accumulatedMutations);
    applyMutations_geometry(data, genome, accumulatedMutations);
    applyMutations_cellTypeMode(data, genome, accumulatedMutations);
    applyMutations_cellType(data, genome, accumulatedMutations);
    applyMutations_customization(data, genome, accumulatedMutations);
    applyMutations_nodeCustomization(data, genome, accumulatedMutations);
    applyMutations_void(data, genome, accumulatedMutations);
    applyMutations_constructor(data, genome, accumulatedMutations);
}

__inline__ __device__ void MutationProcessor::applyNumNodesMutations(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& nodeRates = genome->mutationRates;
    bool anyNodeMutation = nodeRates.extendGeneMutation.geneProbability > 0 || nodeRates.addNodeMutation.nodeProbability > 0
        || nodeRates.trimGeneMutation.geneProbability > 0 || nodeRates.deleteNodeMutation.nodeProbability > 0;
    if (anyNodeMutation) {
        __shared__ bool* newLastNodeNeedsWeights;
        if (laneId == 0) {
            newLastNodeNeedsWeights = genome->numGenes > 0 ? data.entities.heap.getTypedSubArray<bool>(genome->numGenes) : nullptr;
        }
        block.sync();
        for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
            newLastNodeNeedsWeights[geneIndex] = false;
        }
        applyMutations_extendGene(data, genome, newLastNodeNeedsWeights, accumulatedMutations);
        applyMutations_addNode(data, genome, newLastNodeNeedsWeights, accumulatedMutations);

        // Sync since the nodes that get weights for a new last node may lie in genes that other threads have just changed
        block.sync();
        setWeightsForNewLastNodes(data, genome, newLastNodeNeedsWeights);
        block.sync();

        applyMutations_trimGene(data, genome, accumulatedMutations);
        applyMutations_deleteNode(data, genome, accumulatedMutations);
        block.sync();
        correctGenome(data, genome);
    }
}

__inline__ __device__ void MutationProcessor::applyNodeSectionMutations(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto const& nodeRates = genome->mutationRates;
    if (nodeRates.copyNodeSectionMutation.geneProbability > 0) {
        applyMutations_copyNodeSection(data, genome, accumulatedMutations);
        block.sync();
        correctGenome(data, genome);
    }

    // Sync since the move-node-section mutation reads whole genes and rebuilds them (changing gene->nodes and numNodes)
    block.sync();
    if (nodeRates.moveNodeSectionMutation.geneProbability > 0) {
        applyMutations_moveNodeSection(data, genome, accumulatedMutations);
        block.sync();
        correctGenome(data, genome);
    }
}

__inline__ __device__ void MutationProcessor::applyRepetitionMutations(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto const& nodeRates = genome->mutationRates;
    if (nodeRates.rollOutGeneMutation.geneProbability > 0 || nodeRates.compactGeneMutation.geneProbability > 0) {
        applyMutations_rollOutGene(data, genome, accumulatedMutations);
        applyMutations_compactGene(data, genome, accumulatedMutations);
        block.sync();
        correctGenome(data, genome);
    }
}

__inline__ __device__ void MutationProcessor::applyGeneMutations(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto const& nodeRates = genome->mutationRates;
    bool anyGeneMutation = nodeRates.addGeneMutation.geneProbability > 0 || nodeRates.duplicateGeneMutation.geneProbability > 0
        || nodeRates.deleteGeneMutation.geneProbability > 0 || nodeRates.swapGeneMutation.geneProbability > 0;
    if (anyGeneMutation) {
        applyMutations_addGene(data, genome, accumulatedMutations);
        applyMutations_duplicateGene(data, genome, accumulatedMutations);
        applyMutations_deleteGene(data, genome, accumulatedMutations);
        applyMutations_swapGene(data, genome, accumulatedMutations);
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_neurons(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();

    NeuronMutation rates[2] = {genome->mutationRates.neuronMutations[0], genome->mutationRates.neuronMutations[1]};

    for (int rateIndex = 0; rateIndex < 2; ++rateIndex) {
        auto const& rate = rates[rateIndex];
        if (rate.nodeProbability <= 0 || (rate.weightChangeSigma <= 0 && rate.biasChangeSigma <= 0 && rate.actfnChangeProbability <= 0)) {
            continue;
        }
        for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
            auto& gene = genome->genes[geneIndex];
            for (int nodeIndex = 0; nodeIndex < gene.numNodes; ++nodeIndex) {
                auto& node = gene.nodes[nodeIndex];
                for (int neuronIndex = laneId; neuronIndex < NEURAL_NET_OUTPUTS; neuronIndex += blockDim.x) {
                    if (data.primaryNumberGen.random() < rate.nodeProbability) {
                        if (rate.weightChangeSigma > 0) {
                            auto accumulatedWeightLocal = 0.0f;
                            for (int weightIndex = 0; weightIndex < NEURAL_NET_INPUTS; ++weightIndex) {
                                auto& weight = node.neuralNetwork.weights[neuronIndex * NEURAL_NET_INPUTS + weightIndex];
                                auto delta = generateGaussian(data) * rate.weightChangeSigma;
                                float newValue = weight.getValue() + delta;
                                newValue = max(-2.0f, min(2.0f, newValue));
                                weight = NeuralNetWeight(newValue);
                                accumulatedWeightLocal += abs(delta);
                            }
                            atomicAdd_block(&accumulatedMutations, accumulatedWeightLocal / (NEURAL_NET_OUTPUTS * NEURAL_NET_INPUTS));
                        }
                        if (rate.biasChangeSigma > 0) {
                            auto& bias = node.neuralNetwork.biases[neuronIndex];
                            auto delta = generateGaussian(data) * rate.biasChangeSigma;
                            float newBias = bias + delta;
                            newBias = max(-2.0f, min(2.0f, newBias));
                            bias = newBias;
                            atomicAdd_block(&accumulatedMutations, abs(delta) / NEURAL_NET_OUTPUTS);
                        }
                        if (rate.actfnChangeProbability > 0 && data.primaryNumberGen.random() < rate.actfnChangeProbability) {
                            node.neuralNetwork.activationFunctions[neuronIndex] =
                                static_cast<ActivationFunction>(data.primaryNumberGen.random(ActivationFunction_Count - 1));
                            atomicAdd_block(&accumulatedMutations, 1.0f / NEURAL_NET_OUTPUTS);
                        }
                    }
                }
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_connections(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();

    ConnectionMutation rates[2] = {genome->mutationRates.connectionMutations[0], genome->mutationRates.connectionMutations[1]};

    for (int rateIndex = 0; rateIndex < 2; ++rateIndex) {
        auto const& rate = rates[rateIndex];
        if (rate.nodeProbability <= 0 || rate.valueChangeSigma <= 0) {
            continue;
        }
        for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
            auto& gene = genome->genes[geneIndex];
            for (int nodeIndex = 0; nodeIndex < gene.numNodes; ++nodeIndex) {
                auto& node = gene.nodes[nodeIndex];
                for (int connectionIndex = laneId; connectionIndex < MAX_OBJECT_CONNECTIONS; connectionIndex += blockDim.x) {
                    if (data.primaryNumberGen.random() < rate.nodeProbability) {
                        auto& weight = node.neuralNetwork.connectionWeights[connectionIndex];
                        auto delta = generateGaussian(data) * rate.valueChangeSigma;
                        float newValue = weight + delta;
                        newValue = max(Const::ConnectionWeight_Min, min(Const::ConnectionWeight_Max, newValue));
                        weight = newValue;
                        atomicAdd_block(&accumulatedMutations, abs(delta) / MAX_OBJECT_CONNECTIONS);
                    }
                }
            }
        }
    }
}

template <typename NumberOp, typename BoolOp, typename BitsetOp, typename EnumOp, typename SignalEntriesOp>
__inline__ __device__ void MutationProcessor::forEachCellTypeProperty(
    Genome* genome,
    Node& node,
    NumberOp numberOp,
    BoolOp boolOp,
    BitsetOp bitsetOp,
    EnumOp enumOp,
    SignalEntriesOp signalEntriesOp)
{
    // Passes each attribute of the node's cell type and mode to the operation for its kind, numbers together with their value range.
    // The cell type and the mode themselves are not visited.
    auto constexpr MaxOfOpenRanges = 100;
    auto muscleRatioOp = [&](auto& value) { numberOp(value, Const::MuscleModeRatio_Min, Const::MuscleModeRatio_Max); };
    auto creatureFilterOp = [&](auto& filter) {
        numberOp(filter.minNumCells, Const::CreatureNumCells_Min, MaxOfOpenRanges);
        numberOp(filter.maxNumCells, Const::CreatureNumCells_Min, MaxOfOpenRanges);
        bitsetOp(filter.restrictToColors, Const::RestrictToColors_Max);
        enumOp(filter.restrictToLineage, LineageRestriction_Count);
    };

    auto& cellTypeData = node.cellTypeData;
    switch (node.cellType) {
    case CellType_Base:
        break;
    case CellType_Depot:
        numberOp(cellTypeData.depot.storageLimit, Const::DepotStorageLimit_Min, Const::DepotStorageLimit_Max);
        break;
    case CellType_Sensor: {
        auto& sensor = cellTypeData.sensor;
        boolOp(sensor.autoTrigger);
        boolOp(sensor.tagForAttackers);
        numberOp(sensor.minRange, Const::SensorRange_Min, sensor.maxRange);
        numberOp(sensor.maxRange, sensor.minRange, Const::SensorRange_Max);
        switch (sensor.mode) {
        case SensorMode_DetectEnergy:
            numberOp(sensor.modeData.detectEnergy.minDensity, Const::DetectEnergyMinDensity_Min, Const::DetectEnergyMinDensity_Max);
            break;
        case SensorMode_DetectSolid:
            break;
        case SensorMode_DetectFreeCell:
            numberOp(sensor.modeData.detectFreeCell.minDensity, Const::DetectFreeCellMinDensity_Min, Const::DetectFreeCellMinDensity_Max);
            bitsetOp(sensor.modeData.detectFreeCell.restrictToColors, Const::RestrictToColors_Max);
            break;
        case SensorMode_DetectCreature:
            creatureFilterOp(sensor.modeData.detectCreature);
            break;
        }
    } break;
    case CellType_Generator: {
        auto& generator = cellTypeData.generator;
        boolOp(generator.additive);
        numberOp(generator.minValue, Const::GeneratorValue_Min, Const::GeneratorValue_Max);
        numberOp(generator.maxValue, Const::GeneratorValue_Min, Const::GeneratorValue_Max);
        numberOp(generator.timeOffset, Const::GeneratorTimeOffset_Min, MaxOfOpenRanges);
        switch (generator.mode) {
        case GeneratorMode_SquareSignal:
            numberOp(generator.modeData.squareSignal.period, Const::GeneratorPeriod_Min, MaxOfOpenRanges);
            break;
        case GeneratorMode_SawtoothSignal:
            numberOp(generator.modeData.sawtoothSignal.period, Const::GeneratorPeriod_Min, MaxOfOpenRanges);
            break;
        }
        if (generator.minValue > generator.maxValue) {
            auto temp = generator.minValue;
            generator.minValue = generator.maxValue;
            generator.maxValue = temp;
        }
    } break;
    case CellType_Attacker:
        switch (cellTypeData.attacker.mode) {
        case AttackerMode_FreeCell:
            bitsetOp(cellTypeData.attacker.modeData.attackFreeCell.restrictToColors, Const::RestrictToColors_Max);
            break;
        case AttackerMode_Creature:
            break;
        }
        break;
    case CellType_Injector:
        numberOp(cellTypeData.injector.geneIndex, 0, max(0, genome->numGenes - 1));
        break;
    case CellType_Muscle: {
        auto& modeData = cellTypeData.muscle.modeData;
        switch (cellTypeData.muscle.mode) {
        case MuscleMode_AutoBending:
            muscleRatioOp(modeData.autoBending.maxAngleDeviation);
            muscleRatioOp(modeData.autoBending.forwardBackwardRatio);
            break;
        case MuscleMode_ManualBending:
            muscleRatioOp(modeData.manualBending.maxAngleDeviation);
            muscleRatioOp(modeData.manualBending.forwardBackwardRatio);
            break;
        case MuscleMode_AngleBending:
            muscleRatioOp(modeData.angleBending.maxAngleDeviation);
            muscleRatioOp(modeData.angleBending.attractionRepulsionRatio);
            break;
        case MuscleMode_AutoCrawling:
            muscleRatioOp(modeData.autoCrawling.maxDistanceDeviation);
            muscleRatioOp(modeData.autoCrawling.forwardBackwardRatio);
            break;
        case MuscleMode_ManualCrawling:
            muscleRatioOp(modeData.manualCrawling.maxDistanceDeviation);
            muscleRatioOp(modeData.manualCrawling.forwardBackwardRatio);
            break;
        case MuscleMode_DirectMovement:
            break;
        }
    } break;
    case CellType_Defender:
        break;
    case CellType_Reconnector: {
        auto& reconnector = cellTypeData.reconnector;
        switch (reconnector.mode) {
        case ReconnectorMode_Solid:
            break;
        case ReconnectorMode_FreeCell:
            bitsetOp(reconnector.modeData.reconnectFreeCell.restrictToColors, Const::RestrictToColors_Max);
            break;
        case ReconnectorMode_Creature:
            creatureFilterOp(reconnector.modeData.reconnectCreature);
            break;
        }
    } break;
    case CellType_Detonator:
        numberOp(cellTypeData.detonator.countdown, Const::DetonatorCountdown_Min, MaxOfOpenRanges);
        break;
    case CellType_Digestor:
        numberOp(cellTypeData.digestor.rawEnergyConductivity, Const::DigestorRawEnergyConductivity_Min, Const::DigestorRawEnergyConductivity_Max);
        break;
    case CellType_Memory: {
        auto& memory = cellTypeData.memory;
        bitsetOp(memory.channelBitMask, Const::MemoryChannelBitMask_Max);
        signalEntriesOp(memory);
        switch (memory.mode) {
        case MemoryMode_SignalDelay:
            numberOp(memory.modeData.signalDelay.delay, Const::SignalDelay_Min, Const::SignalDelay_Max);
            break;
        case MemoryMode_SignalRecorder:
            boolOp(memory.modeData.signalRecorder.readOnly);
            numberOp(memory.modeData.signalRecorder.numWrittenSignalEntries, 0, static_cast<int>(memory.numSignalEntries));
            break;
        case MemoryMode_SignalStorage:
            boolOp(memory.modeData.signalStorage.readOnly);
            break;
        case MemoryMode_SignalIntegrator:
            numberOp(memory.modeData.signalIntegrator.newSignalWeight, Const::SignalIntegratorNewSignalWeight_Min, Const::SignalIntegratorNewSignalWeight_Max);
            break;
        }
    } break;
    case CellType_Communicator: {
        auto& communicator = cellTypeData.communicator;
        switch (communicator.mode) {
        case CommunicatorMode_Sender:
            numberOp(communicator.modeData.sender.range, Const::CommunicatorRange_Min, Const::CommunicatorRange_Max);
            boolOp(communicator.modeData.sender.oneway);
            break;
        case CommunicatorMode_Receiver:
            bitsetOp(communicator.modeData.receiver.restrictToColors, Const::RestrictToColors_Max);
            enumOp(communicator.modeData.receiver.restrictToLineage, LineageRestriction_Count);
            break;
        }
    } break;
    case CellType_Void:
        break;
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_cellTypeProperties(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    CellTypePropertiesMutation rates[2] = {genome->mutationRates.cellTypePropertiesMutations[0], genome->mutationRates.cellTypePropertiesMutations[1]};

    for (int rateIndex = 0; rateIndex < 2; ++rateIndex) {
        auto const& rate = rates[rateIndex];
        if (rate.nodeProbability <= 0 || (rate.valueChangeSigma <= 0 && rate.enumChangeProbability <= 0)) {
            continue;
        }

        for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
            auto& gene = genome->genes[geneIndex];
            for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
                if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                    continue;
                }
                auto& node = gene.nodes[nodeIndex];

                auto mutateNumber = [&](auto& value, auto minValue, auto maxValue) {
                    using ValueType = std::decay_t<decltype(value)>;
                    if (rate.valueChangeSigma <= 0) {
                        return;
                    }
                    auto relDelta = generateGaussian(data) * rate.valueChangeSigma;
                    auto delta = relDelta * (maxValue - minValue);
                    if constexpr (std::is_integral_v<ValueType>) {
                        auto roundedDelta = static_cast<int>(std::round(delta));
                        auto newValue = max(static_cast<int>(minValue), min(static_cast<int>(maxValue), static_cast<int>(value) + roundedDelta));
                        value = static_cast<ValueType>(newValue);
                    } else {
                        value = max(static_cast<ValueType>(minValue), min(static_cast<ValueType>(maxValue), value + delta));
                    }
                    atomicAdd_block(&accumulatedMutations, std::abs(relDelta) * 4);
                };

                auto mutateBoolField = [&](bool& value) {
                    if (data.primaryNumberGen.random() < rate.enumChangeProbability) {
                        value = !value;
                        atomicAdd_block(&accumulatedMutations, 1.0f);
                    }
                };

                auto mutateBitset = [&](auto& value, auto mask) {
                    using ValueType = std::decay_t<decltype(value)>;
                    using UnsignedType = std::make_unsigned_t<ValueType>;
                    auto newValue = static_cast<UnsignedType>(value);
                    auto const maskValue = static_cast<UnsignedType>(mask);
                    for (int bitIndex = 0; bitIndex < sizeof(UnsignedType) * 8; ++bitIndex) {
                        auto const bit = UnsignedType{1} << bitIndex;
                        if ((maskValue & bit) != 0 && data.primaryNumberGen.random() < rate.enumChangeProbability) {
                            newValue ^= bit;
                        }
                    }
                    if (newValue != static_cast<UnsignedType>(value)) {
                        value = static_cast<ValueType>(newValue);
                        atomicAdd_block(&accumulatedMutations, 1.0f);
                    }
                };

                auto mutateEnumField = [&](auto& value, int count) {
                    using ValueType = std::decay_t<decltype(value)>;
                    if (count > 1 && data.primaryNumberGen.random() < rate.enumChangeProbability) {
                        auto currentValue = static_cast<int>(value);
                        auto newValue = data.primaryNumberGen.random(count - 2);
                        if (newValue >= currentValue) {
                            ++newValue;
                        }
                        value = static_cast<ValueType>(newValue);
                        atomicAdd_block(&accumulatedMutations, 1.0f);
                    }
                };

                auto mutateSignalEntries = [&](auto& memory) {
                    if (rate.valueChangeSigma > 0) {
                        auto oldNumSignalEntries = toInt(memory.numSignalEntries);
                        auto roundedDelta = toInt(std::round(generateGaussian(data) * rate.valueChangeSigma));
                        auto newNumSignalEntries =
                            max(Const::MemoryNumSignalEntries_Min, min(Const::MemoryNumSignalEntries_Max, oldNumSignalEntries + roundedDelta));
                        if (newNumSignalEntries > oldNumSignalEntries) {
                            auto newSignalEntries = data.entities.heap.getTypedSubArray<SignalEntryGenome>(newNumSignalEntries);
                            for (int entryIndex = 0; entryIndex < newNumSignalEntries; ++entryIndex) {
                                for (int channelIndex = 0; channelIndex < STANDARD_NEURONS_PER_CELL; ++channelIndex) {
                                    newSignalEntries[entryIndex].channels[channelIndex] =
                                        entryIndex < oldNumSignalEntries ? memory.signalEntries[entryIndex].channels[channelIndex] : 0.0f;
                                }
                            }
                            memory.signalEntries = newSignalEntries;
                        }
                        memory.numSignalEntries = static_cast<uint8_t>(newNumSignalEntries);
                        atomicAdd_block(&accumulatedMutations, toFloat(std::abs(roundedDelta)));

                        if (newNumSignalEntries > 0) {
                            float signalMutations = 0.0f;
                            for (int entryIndex = 0; entryIndex < newNumSignalEntries; ++entryIndex) {
                                auto& entry = memory.signalEntries[entryIndex];
                                for (int channelIndex = 0; channelIndex < STANDARD_NEURONS_PER_CELL; ++channelIndex) {
                                    auto delta = generateGaussian(data) * rate.valueChangeSigma;
                                    auto newValue = max(-2.0f, min(2.0f, entry.channels[channelIndex] + delta));
                                    signalMutations += abs(newValue - entry.channels[channelIndex]);
                                    entry.channels[channelIndex] = newValue;
                                }
                            }
                            atomicAdd_block(&accumulatedMutations, signalMutations / newNumSignalEntries);
                        }
                    }
                };

                forEachCellTypeProperty(genome, node, mutateNumber, mutateBoolField, mutateBitset, mutateEnumField, mutateSignalEntries);
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_geometry(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    GeometryMutation rates[2] = {genome->mutationRates.geometryMutations[0], genome->mutationRates.geometryMutations[1]};

    for (int rateIndex = 0; rateIndex < 2; ++rateIndex) {
        auto const& rate = rates[rateIndex];
        if (rate.geneProbability <= 0 || (rate.valueChangeSigma <= 0 && rate.enumChangeProbability <= 0)) {
            continue;
        }

        // Genes are independent, so each thread mutates whole genes on its own.
        for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
            if (data.primaryNumberGen.random() >= rate.geneProbability) {
                continue;
            }
            auto& gene = genome->genes[geneIndex];

            auto mutateNumber = [&](auto& value, auto minValue, auto maxValue) {
                using ValueType = std::decay_t<decltype(value)>;
                if (rate.valueChangeSigma <= 0) {
                    return;
                }
                auto relDelta = generateGaussian(data) * rate.valueChangeSigma;
                auto delta = relDelta * (maxValue - minValue);
                value = max(static_cast<ValueType>(minValue), min(static_cast<ValueType>(maxValue), value + delta));
                atomicAdd_block(&accumulatedMutations, std::abs(relDelta) * 4);
            };

            if (rate.enumChangeProbability > 0 && data.primaryNumberGen.random() < rate.enumChangeProbability) {
                auto currentValue = gene.shape;
                auto newValue = data.primaryNumberGen.random(ConstructorShape_Count - 2);
                if (newValue >= currentValue) {
                    ++newValue;
                }
                gene.shape = newValue;
                atomicAdd_block(&accumulatedMutations, toFloat(gene.numNodes));
            }

            // The first node is left out since the construction starts there anyway
            if (rate.enumChangeProbability > 0 && gene.numNodes > 1 && data.primaryNumberGen.random() < rate.enumChangeProbability) {
                auto& node = gene.nodes[data.primaryNumberGen.random(gene.numNodes - 2) + 1];
                node.restartConstruction = !node.restartConstruction;
                atomicAdd_block(&accumulatedMutations, 1.0f);
            }

            mutateNumber(gene.stiffness, Const::GeneStiffness_Min, Const::GeneStiffness_Max);
            // Do not mutate connectionDistance
            //mutateNumber(gene.connectionDistance, Const::GeneConnectionDistance_Min, Const::GeneConnectionDistance_Max);
        }
    }
}

__inline__ __device__ void MutationProcessor::resetCellTypeModeToDefault(Node& node)
{
    // Initializes the data of the currently selected mode with the shared default attribute values
    // (see the *_Default constants in CellTypeConstants.h and the host-side defaults in GenomeDesc.h).
    switch (node.cellType) {
    case CellType_Sensor: {
        auto& sensor = node.cellTypeData.sensor;
        switch (sensor.mode) {
        case SensorMode_DetectEnergy:
            sensor.modeData.detectEnergy = {Const::DetectEnergyMinDensity_Default};
            break;
        case SensorMode_DetectSolid:
            sensor.modeData.detectSolid = {};
            break;
        case SensorMode_DetectFreeCell:
            sensor.modeData.detectFreeCell = {Const::DetectFreeCellMinDensity_Default, Const::RestrictToColors_Default};
            break;
        case SensorMode_DetectCreature:
            sensor.modeData.detectCreature = {0, 0, Const::RestrictToColors_Default, LineageRestriction_No};
            break;
        }
    } break;
    case CellType_Generator: {
        auto& generator = node.cellTypeData.generator;
        switch (generator.mode) {
        case GeneratorMode_SquareSignal:
            generator.modeData.squareSignal = {Const::GeneratorPeriod_Default};
            break;
        case GeneratorMode_SawtoothSignal:
            generator.modeData.sawtoothSignal = {Const::GeneratorPeriod_Default};
            break;
        }
    } break;
    case CellType_Attacker: {
        auto& attacker = node.cellTypeData.attacker;
        switch (attacker.mode) {
        case AttackerMode_FreeCell:
            attacker.modeData.attackFreeCell = {Const::RestrictToColors_Default};
            break;
        case AttackerMode_Creature:
            attacker.modeData.attackCreature = {};
            break;
        }
    } break;
    case CellType_Muscle: {
        auto& muscle = node.cellTypeData.muscle;
        switch (muscle.mode) {
        case MuscleMode_AutoBending:
            muscle.modeData.autoBending = {Const::MuscleMaxAngleDeviation_Default, Const::MuscleForwardBackwardRatio_Default};
            break;
        case MuscleMode_ManualBending:
            muscle.modeData.manualBending = {Const::MuscleMaxAngleDeviation_Default, Const::MuscleForwardBackwardRatio_Default};
            break;
        case MuscleMode_AngleBending:
            muscle.modeData.angleBending = {Const::MuscleMaxAngleDeviation_Default, Const::MuscleAttractionRepulsionRatio_Default};
            break;
        case MuscleMode_AutoCrawling:
            muscle.modeData.autoCrawling = {Const::MuscleMaxDistanceDeviation_Default, Const::MuscleForwardBackwardRatio_Default};
            break;
        case MuscleMode_ManualCrawling:
            muscle.modeData.manualCrawling = {Const::MuscleMaxDistanceDeviation_Default, Const::MuscleForwardBackwardRatio_Default};
            break;
        case MuscleMode_DirectMovement:
            muscle.modeData.directMovement = {};
            break;
        }
    } break;
    case CellType_Reconnector: {
        auto& reconnector = node.cellTypeData.reconnector;
        switch (reconnector.mode) {
        case ReconnectorMode_Solid:
            reconnector.modeData.reconnectSolid = {};
            break;
        case ReconnectorMode_FreeCell:
            reconnector.modeData.reconnectFreeCell = {Const::RestrictToColors_Default};
            break;
        case ReconnectorMode_Creature:
            reconnector.modeData.reconnectCreature = {0, 0, Const::RestrictToColors_Default, LineageRestriction_No};
            break;
        }
    } break;
    case CellType_Memory: {
        auto& memory = node.cellTypeData.memory;
        switch (memory.mode) {
        case MemoryMode_SignalDelay:
            memory.modeData.signalDelay = {Const::SignalDelay_Default};
            break;
        case MemoryMode_SignalRecorder:
            memory.modeData.signalRecorder = {true, 0};
            break;
        case MemoryMode_SignalStorage:
            memory.modeData.signalStorage = {true};
            break;
        case MemoryMode_SignalIntegrator:
            memory.modeData.signalIntegrator = {Const::SignalIntegratorNewSignalWeight_Default};
            break;
        }
    } break;
    case CellType_Communicator: {
        auto& communicator = node.cellTypeData.communicator;
        switch (communicator.mode) {
        case CommunicatorMode_Sender:
            communicator.modeData.sender = {Const::CommunicatorRange_Default, Const::CommunicatorOneway_Default};
            break;
        case CommunicatorMode_Receiver:
            communicator.modeData.receiver = {Const::RestrictToColors_Default, LineageRestriction_No};
            break;
        }
    } break;
    default:
        // Cell types without mode-specific data (or without a mode) need no reset.
        break;
    }
}

__inline__ __device__ void MutationProcessor::resetCellTypeToDefault(Node& node)
{
    // Initializes all attributes of the node's current cell type with their shared default values
    // (see the *_Default constants in CellTypeConstants.h and the host-side defaults in GenomeDesc.h).
    auto& cellTypeData = node.cellTypeData;
    switch (node.cellType) {
    case CellType_Base:
        cellTypeData.base = {};
        break;
    case CellType_Depot:
        cellTypeData.depot = {Const::DepotStorageLimit_Default};
        break;
    case CellType_Sensor: {
        auto& sensor = cellTypeData.sensor;
        sensor.autoTrigger = Const::SensorAutoTrigger_Default;
        sensor.tagForAttackers = Const::SensorTagForAttackers_Default;
        sensor.mode = SensorMode_DetectCreature;
        sensor.minRange = Const::SensorMinRange_Default;
        sensor.maxRange = Const::SensorMaxRange_Default;
    } break;
    case CellType_Generator: {
        auto& generator = cellTypeData.generator;
        generator.additive = Const::GeneratorAdditive_Default;
        generator.minValue = Const::GeneratorMinValue_Default;
        generator.maxValue = Const::GeneratorMaxValue_Default;
        generator.timeOffset = Const::GeneratorTimeOffset_Default;
        generator.mode = GeneratorMode_SquareSignal;
    } break;
    case CellType_Attacker:
        cellTypeData.attacker.mode = AttackerMode_Creature;
        break;
    case CellType_Injector:
        cellTypeData.injector = {Const::InjectorGeneIndex_Default};
        break;
    case CellType_Muscle:
        cellTypeData.muscle.mode = MuscleMode_AutoBending;
        break;
    case CellType_Defender:
        cellTypeData.defender = {DefenderMode_DefendAgainstAttacker};
        break;
    case CellType_Reconnector:
        cellTypeData.reconnector.mode = ReconnectorMode_Creature;
        break;
    case CellType_Detonator:
        cellTypeData.detonator = {Const::DetonatorCountdown_Default};
        break;
    case CellType_Digestor:
        cellTypeData.digestor = {Const::DigestorRawEnergyConductivity_Default};
        break;
    case CellType_Memory: {
        auto& memory = cellTypeData.memory;
        memory.mode = MemoryMode_SignalDelay;
        memory.numSignalEntries = 0;
        memory.channelBitMask = Const::MemoryChannelBitMask_Max;
        memory.signalEntries = nullptr;
    } break;
    case CellType_Communicator:
        cellTypeData.communicator.mode = CommunicatorMode_Sender;
        break;
    case CellType_Void:
        cellTypeData.voidCell = {};
        break;
    }

    resetCellTypeModeToDefault(node);
}

__inline__ __device__ void MutationProcessor::applyMutations_cellTypeMode(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.cellTypeModeMutation;

    if (rate.nodeProbability <= 0) {
        return;
    }

    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        auto& gene = genome->genes[geneIndex];
        for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
            if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                continue;
            }
            // Switch the node to a different random mode (its data is reset to defaults); cell types without a mode are unaffected.
            if (setRandomCellTypeMode(data, gene.nodes[nodeIndex], true)) {
                atomicAdd_block(&accumulatedMutations, 1.0f);
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_cellType(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.cellTypeMutation;

    if (rate.nodeProbability <= 0) {
        return;
    }

    // Pick a new non-void cell type that differs from the current one; void nodes keep their type
    auto pickNewCellType = [&](int currentCellType) {
        auto newCellType = data.primaryNumberGen.random(CellType_Count - 3);
        if (newCellType >= currentCellType) {
            ++newCellType;
        }
        if (newCellType >= CellType_Void) {
            ++newCellType;
        }
        return newCellType;
    };

    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        auto& gene = genome->genes[geneIndex];

        if (laneId == 0 && data.primaryNumberGen.random() < rate.nodeProbability) {
            gene.homogeneousCellType = !gene.homogeneousCellType;
            atomicAdd_block(&accumulatedMutations, toFloat(gene.numNodes));
        }

        for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
            auto& node = gene.nodes[nodeIndex];

            if (node.cellType == CellType_Void) {
                continue;
            }
            if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                continue;
            }

            node.cellType = pickNewCellType(node.cellType);
            resetCellTypeToDefault(node);
            atomicAdd_block(&accumulatedMutations, 1.0f);
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_customization(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    __shared__ int sourceColor;
    __shared__ int targetColor;
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();

    if (laneId == 0) {
        sourceColor = -1;
        targetColor = -1;

        auto const& rate = genome->mutationRates.customizationMutation;
        if (rate.genomeProbability > 0 && data.primaryNumberGen.random() < rate.genomeProbability) {

            // The mutation is genome-wide: one used customization is chosen as source and replaced everywhere by one target customization.
            uint32_t usedColorMask = 0;
            for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
                auto const& gene = genome->genes[geneIndex];
                for (int nodeIndex = 0; nodeIndex < gene.numNodes; ++nodeIndex) {
                    usedColorMask |= 1 << gene.nodes[nodeIndex].color;
                }
            }
            int usedColors[MAX_COLORS];
            int numUsedColors = 0;
            for (int color = 0; color < MAX_COLORS; ++color) {
                if ((usedColorMask & (1 << color)) != 0) {
                    usedColors[numUsedColors++] = color;
                }
            }

            if (numUsedColors > 0) {
                auto candidateSourceColor = usedColors[data.primaryNumberGen.random(numUsedColors - 1)];
                auto candidateTargetColor = chooseRandomTargetColor(data, candidateSourceColor);
                if (candidateTargetColor != -1) {
                    sourceColor = candidateSourceColor;
                    targetColor = candidateTargetColor;
                }
            }
        }
    }
    block.sync();

    if (sourceColor == -1) {
        return;
    }

    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        auto& gene = genome->genes[geneIndex];
        for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
            auto& node = gene.nodes[nodeIndex];
            if (node.color == sourceColor) {
                node.color = targetColor;
            }
        }
    }
    if (laneId == 0) {
        atomicAdd_block(&accumulatedMutations, 1.0f);
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_nodeCustomization(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.customizationMutation;

    if (rate.nodeProbability <= 0) {
        return;
    }

    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        auto& gene = genome->genes[geneIndex];
        for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
            if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                continue;
            }
            auto& node = gene.nodes[nodeIndex];
            auto targetColor = chooseRandomTargetColor(data, node.color);
            if (targetColor != -1) {
                node.color = targetColor;
                atomicAdd_block(&accumulatedMutations, 1.0f);
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_void(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.voidMutation;

    if (rate.nodeProbability <= 0) {
        return;
    }

    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        auto& gene = genome->genes[geneIndex];
        for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
            // The first and last node of a gene must not be void, so they are never mutated.
            if (nodeIndex == 0 || nodeIndex == gene.numNodes - 1) {
                continue;
            }
            if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                continue;
            }
            auto& node = gene.nodes[nodeIndex];

            // Toggle the node between void and non-void; the new cell type is reset to its default attribute values.
            node.cellType = node.cellType == CellType_Void ? chooseRandomCellTypeExceptVoid(data) : CellType_Void;
            resetCellTypeToDefault(node);
            // With homogeneous cell type the effective cell type is taken from the gene's first node, so a non-first
            // node toggled to void here is not actually void and may keep its constructor (see EntityFactory::createCellFromNode).
            if (!gene.homogeneousCellType && node.cellType == CellType_Void) {
                node.constructorAvailable = false;
            }
            atomicAdd_block(&accumulatedMutations, 1.0f);
        }
    }
}

__inline__ __device__ CellType MutationProcessor::chooseRandomCellTypeExceptVoid(SimulationData& data)
{
    // Pick a uniformly random non-void cell type without assuming the position of CellType_Void within the enum.
    auto cellType = data.primaryNumberGen.random(CellType_Count - 2);
    if (cellType >= CellType_Void) {
        ++cellType;
    }
    return static_cast<CellType>(cellType);
}

__inline__ __device__ int MutationProcessor::chooseRandomTargetColor(SimulationData& data, int sourceColor)
{
    int allowedColors[MAX_COLORS];
    int numAllowedColors = 0;
    for (int color = 0; color < MAX_COLORS; ++color) {
        if (color != sourceColor && cudaSimulationParameters.customizationTransitionMatrix.value[sourceColor][color]) {
            allowedColors[numAllowedColors++] = color;
        }
    }
    return numAllowedColors > 0 ? allowedColors[data.primaryNumberGen.random(numAllowedColors - 1)] : -1;
}

__inline__ __device__ bool MutationProcessor::setRandomCellTypeMode(SimulationData& data, Node& node, bool excludeCurrentMode)
{
    // Pick a random mode for the node's cell type and reset that mode's data to its defaults.
    // With excludeCurrentMode the new mode differs from the node's current one. Returns whether the cell type has a mode at all.
    auto pickNewMode = [&](int currentMode, int count) {
        if (!excludeCurrentMode) {
            return data.primaryNumberGen.random(count - 1);
        }
        auto newMode = data.primaryNumberGen.random(count - 2);
        if (newMode >= currentMode) {
            ++newMode;
        }
        return newMode;
    };
    bool changed = true;
    switch (node.cellType) {
    case CellType_Sensor:
        node.cellTypeData.sensor.mode = static_cast<SensorMode>(pickNewMode(node.cellTypeData.sensor.mode, SensorMode_Count));
        break;
    case CellType_Generator:
        node.cellTypeData.generator.mode = static_cast<GeneratorMode>(pickNewMode(node.cellTypeData.generator.mode, GeneratorMode_Count));
        break;
    case CellType_Attacker:
        node.cellTypeData.attacker.mode = static_cast<AttackerMode>(pickNewMode(node.cellTypeData.attacker.mode, AttackerMode_Count));
        break;
    case CellType_Muscle:
        node.cellTypeData.muscle.mode = static_cast<MuscleMode>(pickNewMode(node.cellTypeData.muscle.mode, MuscleMode_Count));
        break;
    case CellType_Defender:
        node.cellTypeData.defender.mode = static_cast<DefenderMode>(pickNewMode(node.cellTypeData.defender.mode, DefenderMode_Count));
        break;
    case CellType_Reconnector:
        node.cellTypeData.reconnector.mode = static_cast<ReconnectorMode>(pickNewMode(node.cellTypeData.reconnector.mode, ReconnectorMode_Count));
        break;
    case CellType_Memory:
        node.cellTypeData.memory.mode = static_cast<MemoryMode>(pickNewMode(node.cellTypeData.memory.mode, MemoryMode_Count));
        break;
    case CellType_Communicator:
        node.cellTypeData.communicator.mode = static_cast<CommunicatorMode>(pickNewMode(node.cellTypeData.communicator.mode, CommunicatorMode_Count));
        break;
    default:
        // Cell types without a mode field are not affected.
        changed = false;
        break;
    }
    if (changed) {
        resetCellTypeModeToDefault(node);
    }
    return changed;
}

__inline__ __device__ void MutationProcessor::setRandomCellTypeProperties(SimulationData& data, Genome* genome, Node& node)
{
    // Draws every attribute of the node's cell type and mode at random within its value range.
    auto drawNumber = [&](auto& value, auto minValue, auto maxValue) {
        using ValueType = std::decay_t<decltype(value)>;
        if constexpr (std::is_integral_v<ValueType>) {
            auto intMinValue = static_cast<int>(minValue);
            value = static_cast<ValueType>(intMinValue + data.primaryNumberGen.random(static_cast<int>(maxValue) - intMinValue));
        } else {
            value = data.primaryNumberGen.random(static_cast<ValueType>(minValue), static_cast<ValueType>(maxValue));
        }
    };
    auto drawBool = [&](bool& value) { value = data.primaryNumberGen.randomBool(); };
    auto drawBitset = [&](auto& value, auto mask) {
        auto randomBits = data.primaryNumberGen.randomByte() | data.primaryNumberGen.randomByte() << 8;
        value = static_cast<std::decay_t<decltype(value)>>(randomBits & mask);
    };
    auto drawEnum = [&](auto& value, int count) { value = static_cast<std::decay_t<decltype(value)>>(data.primaryNumberGen.random(count - 1)); };
    auto drawSignalEntries = [&](auto& memory) {
        drawNumber(memory.numSignalEntries, Const::MemoryNumSignalEntries_Min, Const::MemoryNumSignalEntries_Max);
        if (memory.numSignalEntries > 0) {
            memory.signalEntries = data.entities.heap.getTypedSubArray<SignalEntryGenome>(memory.numSignalEntries);
            for (int entryIndex = 0; entryIndex < memory.numSignalEntries; ++entryIndex) {
                for (int channelIndex = 0; channelIndex < STANDARD_NEURONS_PER_CELL; ++channelIndex) {
                    drawNumber(memory.signalEntries[entryIndex].channels[channelIndex], -2.0f, 2.0f);
                }
            }
        }
    };
    forEachCellTypeProperty(genome, node, drawNumber, drawBool, drawBitset, drawEnum, drawSignalEntries);

    // Independently drawn size limits of a creature filter could exclude every creature.
    auto orderCreatureSizes = [](auto& filter) {
        if (filter.maxNumCells > 0 && filter.minNumCells > filter.maxNumCells) {
            auto temp = filter.minNumCells;
            filter.minNumCells = filter.maxNumCells;
            filter.maxNumCells = temp;
        }
    };
    if (node.cellType == CellType_Sensor && node.cellTypeData.sensor.mode == SensorMode_DetectCreature) {
        orderCreatureSizes(node.cellTypeData.sensor.modeData.detectCreature);
    }
    if (node.cellType == CellType_Reconnector && node.cellTypeData.reconnector.mode == ReconnectorMode_Creature) {
        orderCreatureSizes(node.cellTypeData.reconnector.modeData.reconnectCreature);
    }
}

__inline__ __device__ void MutationProcessor::setRandomNeuralNetwork(SimulationData& data, Node& node)
{
    // The network is sparse: each weight, bias and activation function is random only with the probability Density and 0 or Identity otherwise.
    // On average it has as many weights as the default network. A dense random network would emit signals nearly always, even without any input.
    auto constexpr Density = 1.0f / NEURAL_NET_INPUTS;
    auto isRandom = [&] { return data.primaryNumberGen.random() < Density; };
    auto randomValue = [&] { return data.primaryNumberGen.random(-2.0f, 2.0f); };

    auto& neuralNetwork = node.neuralNetwork;
    for (int i = 0; i < NEURAL_NET_OUTPUTS * NEURAL_NET_INPUTS; ++i) {
        neuralNetwork.weights[i] = NeuralNetWeight(isRandom() ? randomValue() : 0.0f);
    }
    for (int i = 0; i < NEURAL_NET_OUTPUTS; ++i) {
        neuralNetwork.biases[i] = isRandom() ? randomValue() : 0.0f;
        neuralNetwork.activationFunctions[i] = ActivationFunction_Identity;
        if (isRandom()) {
            neuralNetwork.activationFunctions[i] = static_cast<ActivationFunction>(data.primaryNumberGen.random(ActivationFunction_Count - 1));
        }
    }
    for (int i = 0; i < MAX_OBJECT_CONNECTIONS; ++i) {
        neuralNetwork.connectionWeights[i] = data.primaryNumberGen.random(Const::ConnectionWeight_Min, Const::ConnectionWeight_Max);
    }
}

__inline__ __device__ void MutationProcessor::initNewNode(SimulationData& data, Genome* genome, Node& node, int color)
{
    // A freshly created node starts with the shared default attribute values (mirrors NodeDesc / NeuralNetGenomeDesc defaults).
    node.referenceAngle = 0.0f;
    node.color = color;
    node.restartConstruction = false;
    for (int i = 0; i < NEURAL_NET_OUTPUTS * NEURAL_NET_INPUTS; ++i) {
        node.neuralNetwork.weights[i] = NeuralNetWeight(0.0f);
    }
    for (int i = 0; i < NEURAL_NET_OUTPUTS; ++i) {
        node.neuralNetwork.weights[i * NEURAL_NET_INPUTS + i] = NeuralNetWeight(1.0f);
        node.neuralNetwork.biases[i] = 0.0f;
        node.neuralNetwork.activationFunctions[i] = ActivationFunction_Identity;
    }
    for (int i = 0; i < MAX_OBJECT_CONNECTIONS; ++i) {
        node.neuralNetwork.connectionWeights[i] = 0.0f;
    }
    node.neuralNetwork.connectionWeights[0] = 1.0f;
    node.constructorAvailable = false;

    // Random non-void cell type with a random mode and default cell-type attributes.
    node.cellType = chooseRandomCellTypeExceptVoid(data);
    resetCellTypeToDefault(node);
    setRandomCellTypeMode(data, node, false);

    // With probability 1/2 the new node gets a sparse random neural network and random cell-type attributes instead of the defaults.
    if (data.primaryNumberGen.random() < 0.5f) {
        setRandomNeuralNetwork(data, node);
        setRandomCellTypeProperties(data, genome, node);
    }
}

__inline__ __device__ void MutationProcessor::initNewGene(Gene& gene)
{
    for (int i = 0; i < sizeof(Char64); ++i) {
        gene.name[i] = 0;
    }
    gene.shape = ConstructorShape_Segment;
    gene.stiffness = 1.0f;
    gene.connectionDistance = 1.0f;
    gene.homogeneousCellType = false;
    gene.numNodes = 0;
    gene.nodes = nullptr;
    gene.transitiveNumCells = 0;
}

__inline__ __device__ int MutationProcessor::parseMutationGeneNumber(Char64 const& name)
{
    char const* prefix = "Mutation_";
    int pos = 0;
    while (prefix[pos] != 0) {
        if (name[pos] != prefix[pos]) {
            return -1;
        }
        ++pos;
    }
    if (name[pos] == 0) {
        return -1;
    }
    int value = 0;
    while (name[pos] != 0) {
        char c = name[pos];
        if (c < '0' || c > '9') {
            return -1;
        }
        value = value * 10 + (c - '0');
        ++pos;
    }
    return value;
}

__inline__ __device__ void MutationProcessor::setDefaultGeneName(Gene& gene, int number)
{
    char const* prefix = "Mutation_";
    int pos = 0;
    while (prefix[pos] != 0) {
        gene.name[pos] = prefix[pos];
        ++pos;
    }

    char digits[16];
    int numDigits = 0;
    for (int n = number; n > 0; n /= 10) {
        digits[numDigits++] = static_cast<char>('0' + (n % 10));
    }
    if (numDigits == 0) {
        digits[numDigits++] = '0';
    }
    for (int i = numDigits - 1; i >= 0; --i) {
        gene.name[pos++] = digits[i];
    }
    gene.name[pos] = 0;
}

__inline__ __device__ void MutationProcessor::assignDefaultGeneNames(Gene* genes, int oldNumGenes, int numAddedGenes)
{
    // Every gene created here starts unnamed, so it gets the lowest "Mutation_<x>" number not already used in the genome.
    int nextNumber = 1;
    for (int slot = 0; slot < numAddedGenes; ++slot) {
        auto newIndex = oldNumGenes + slot;
        int candidate = nextNumber;
        for (bool retry = true; retry;) {
            retry = false;
            for (int i = 0; i < newIndex; ++i) {
                if (parseMutationGeneNumber(genes[i].name) == candidate) {
                    ++candidate;
                    retry = true;
                    break;
                }
            }
        }
        setDefaultGeneName(genes[newIndex], candidate);
        nextNumber = candidate + 1;
    }
}

__inline__ __device__ int MutationProcessor::findNodeForNewConstructor(SimulationData& data, Gene const& gene)
{
    if (gene.numNodes == 0) {
        return -1;
    }
    if (gene.homogeneousCellType) {
        return gene.nodes[0].cellType != CellType_Void ? data.primaryNumberGen.random(gene.numNodes - 1) : -1;
    }
    auto startIndex = data.primaryNumberGen.random(gene.numNodes - 1);
    for (int offset = 0; offset < gene.numNodes; ++offset) {
        auto nodeIndex = (startIndex + offset) % gene.numNodes;
        if (gene.nodes[nodeIndex].cellType != CellType_Void) {
            return nodeIndex;
        }
    }
    return -1;
}

__inline__ __device__ bool MutationProcessor::insertNode(SimulationData& data, Genome* genome, Gene& gene, int position)
{
    // Returns whether the nodes that get a weight for the new node lie outside the gene, so that the weights still have to be set.
    // The new node inherits the color of its previous neighbor, otherwise its next neighbor, otherwise the genome's first
    // node, otherwise a random color.
    auto const oldNumNodes = gene.numNodes;
    int color;
    if (position > 0) {
        color = gene.nodes[position - 1].color;
    } else if (oldNumNodes > 0) {
        color = gene.nodes[0].color;
    } else {
        color = data.primaryNumberGen.random(MAX_COLORS - 1);
        for (int otherGeneIndex = 0; otherGeneIndex < genome->numGenes; ++otherGeneIndex) {
            if (genome->genes[otherGeneIndex].numNodes > 0) {
                color = genome->genes[otherGeneIndex].nodes[0].color;
                break;
            }
        }
    }

    // Reallocate the gene's node array with one extra slot at the given position holding the new node.
    auto const newNumNodes = oldNumNodes + 1;
    auto newNodes = data.entities.heap.getTypedSubArray<Node>(newNumNodes);
    for (int i = 0; i < position; ++i) {
        newNodes[i] = gene.nodes[i];
    }
    initNewNode(data, genome, newNodes[position], color);
    for (int i = position; i < oldNumNodes; ++i) {
        newNodes[i + 1] = gene.nodes[i];
    }
    gene.nodes = newNodes;
    gene.numNodes = newNumNodes;

    if (data.primaryNumberGen.random() >= WeightsForNewNodeProbability) {
        return false;
    }
    auto isLastNode = position == oldNumNodes;
    if (!isLastNode) {
        setRandomConnectionWeight(data, newNodes[position + 1], PredecessorConnectionIndex);
    }
    return isLastNode;
}

__inline__ __device__ void MutationProcessor::setRandomConnectionWeight(SimulationData& data, Node& node, int connectionIndex)
{
    node.neuralNetwork.connectionWeights[connectionIndex] = data.primaryNumberGen.random(Const::ConnectionWeight_Min, Const::ConnectionWeight_Max);
}

__inline__ __device__ void MutationProcessor::setWeightsForBuiltGene(SimulationData& data, Node& constructorNode)
{
    for (int connectionIndex = PredecessorConnectionIndex; connectionIndex <= MaxBranchConnectionIndex; ++connectionIndex) {
        setRandomConnectionWeight(data, constructorNode, connectionIndex);
    }
}

__inline__ __device__ void MutationProcessor::setWeightsForNewLastNodes(SimulationData& data, Genome* genome, bool const* newLastNodeNeedsWeights)
{
    // The last node of a gene sends to the constructor cells that build the gene without separation and, with several concatenations,
    // to the first node of the next copy. Two threads may set the same weight, since a constructor node can be the first node of
    // another gene with a new last node. Either random value is fine.
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        if (!newLastNodeNeedsWeights[geneIndex]) {
            continue;
        }
        auto isConcatenated = false;
        for (int otherGeneIndex = 0; otherGeneIndex < genome->numGenes; ++otherGeneIndex) {
            auto& otherGene = genome->genes[otherGeneIndex];
            for (int nodeIndex = 0; nodeIndex < otherGene.numNodes; ++nodeIndex) {
                auto& node = otherGene.nodes[nodeIndex];
                if (!node.constructorAvailable || node.constructor.geneIndex != geneIndex) {
                    continue;
                }
                if (node.constructor.numConcatenations > 1) {
                    isConcatenated = true;
                }
                if (!node.constructor.separation) {
                    setWeightsForBuiltGene(data, node);
                }
            }
        }
        if (isConcatenated) {
            setRandomConnectionWeight(data, genome->genes[geneIndex].nodes[0], PredecessorConnectionIndex);
        }
    }
}

__inline__ __device__ void MutationProcessor::removeNode(SimulationData& data, Gene& gene, int position)
{
    // Reallocate the gene's node array without the node at the given position.
    auto const oldNumNodes = gene.numNodes;
    auto const newNumNodes = oldNumNodes - 1;
    auto newNodes = data.entities.heap.getTypedSubArray<Node>(newNumNodes);
    for (int i = 0; i < position; ++i) {
        newNodes[i] = gene.nodes[i];
    }
    for (int i = position + 1; i < oldNumNodes; ++i) {
        newNodes[i - 1] = gene.nodes[i];
    }
    gene.nodes = newNodes;
    gene.numNodes = newNumNodes;
}

__inline__ __device__ void
MutationProcessor::applyMutations_extendGene(SimulationData& data, Genome* genome, bool* newLastNodeNeedsWeights, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.extendGeneMutation;
    if (rate.geneProbability <= 0) {
        return;
    }

    // Genes are independent, so each thread mutates whole genes on its own.
    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        if (gene.numNodes >= MaxNodesPerGene || data.primaryNumberGen.random() >= rate.geneProbability) {
            continue;
        }
        auto position = data.primaryNumberGen.random() < 0.5f ? 0 : gene.numNodes;  // Start or end
        if (insertNode(data, genome, gene, position)) {
            newLastNodeNeedsWeights[geneIndex] = true;
        }
        atomicAdd_block(&accumulatedMutations, 1.0f);
    }
}

__inline__ __device__ void
MutationProcessor::applyMutations_addNode(SimulationData& data, Genome* genome, bool* newLastNodeNeedsWeights, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.addNodeMutation;
    if (rate.nodeProbability <= 0) {
        return;
    }

    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];

        // Decide independently for each of the numNodes + 1 insertion slots [0, numNodes] whether to insert a new node before
        // that slot (position == numNodes appends at the end). Iterate from high to low so an insertion does not shift slots
        // that have not been visited yet.
        auto const oldNumNodes = gene.numNodes;
        for (int position = oldNumNodes; position >= 0; --position) {
            if (gene.numNodes >= MaxNodesPerGene || data.primaryNumberGen.random() >= rate.nodeProbability) {
                continue;
            }
            if (insertNode(data, genome, gene, position)) {
                newLastNodeNeedsWeights[geneIndex] = true;
            }
            atomicAdd_block(&accumulatedMutations, 1.0f);
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_trimGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.trimGeneMutation;
    if (rate.geneProbability <= 0) {
        return;
    }

    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        if (gene.numNodes <= 1 || data.primaryNumberGen.random() >= rate.geneProbability) {  // Keep at least one node
            continue;
        }
        auto position = data.primaryNumberGen.random() < 0.5f ? 0 : gene.numNodes - 1;  // Start or end
        removeNode(data, gene, position);
        atomicAdd_block(&accumulatedMutations, 1.0f);
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_deleteNode(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    auto const& rate = genome->mutationRates.deleteNodeMutation;
    if (rate.nodeProbability <= 0) {
        return;
    }

    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];

        // Decide independently for each node whether to delete it, but keep at least one node in the gene. Iterate from high to
        // low so a deletion does not shift nodes that have not been visited yet.
        auto const oldNumNodes = gene.numNodes;
        for (int position = oldNumNodes - 1; position >= 0; --position) {
            if (gene.numNodes <= 1 || data.primaryNumberGen.random() >= rate.nodeProbability) {  // Keep at least one node
                continue;
            }
            removeNode(data, gene, position);
            atomicAdd_block(&accumulatedMutations, 1.0f);
        }
    }
}

__inline__ __device__ void MutationProcessor::correctGenome(SimulationData& data, Genome* genome)
{
    // Structural node mutations may have left the first or last node of a gene void, which is not allowed.
    // Turn such boundary nodes into a random non-void cell type with default attributes (mirrors applyMutations_void).
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        if (gene.numNodes == 0) {
            continue;
        }
        auto fixBoundaryNode = [&](int nodeIndex) {
            auto& node = gene.nodes[nodeIndex];
            if (node.cellType == CellType_Void) {
                node.cellType = chooseRandomCellTypeExceptVoid(data);
                resetCellTypeToDefault(node);
            }
        };
        fixBoundaryNode(0);
        fixBoundaryNode(gene.numNodes - 1);
    }
}

__inline__ __device__ int MutationProcessor::getNumGeneReferences(Genome* genome, int geneIndex)
{
    // A reference is a constructor or an injector node whose geneIndex points to the given gene.
    int result = 0;
    for (int gi = 0; gi < genome->numGenes; ++gi) {
        auto& gene = genome->genes[gi];
        for (int ni = 0; ni < gene.numNodes; ++ni) {
            auto& node = gene.nodes[ni];
            if (node.constructorAvailable && node.constructor.geneIndex == geneIndex) {
                ++result;
            }
            if (node.cellType == CellType_Injector && node.cellTypeData.injector.geneIndex == geneIndex) {
                ++result;
            }
        }
    }
    return result;
}

__inline__ __device__ Node* MutationProcessor::findNthGeneReference(Genome* genome, int geneIndex, int referenceIndex, bool& isInjector)
{
    // Returns the node holding the referenceIndex-th reference to the gene (counted in the same order as getNumGeneReferences).
    int current = 0;
    for (int gi = 0; gi < genome->numGenes; ++gi) {
        auto& gene = genome->genes[gi];
        for (int ni = 0; ni < gene.numNodes; ++ni) {
            auto& node = gene.nodes[ni];
            if (node.constructorAvailable && node.constructor.geneIndex == geneIndex) {
                if (current == referenceIndex) {
                    isInjector = false;
                    return &node;
                }
                ++current;
            }
            if (node.cellType == CellType_Injector && node.cellTypeData.injector.geneIndex == geneIndex) {
                if (current == referenceIndex) {
                    isInjector = true;
                    return &node;
                }
                ++current;
            }
        }
    }
    return nullptr;
}

__inline__ __device__ void MutationProcessor::applyMutations_addGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.addGeneMutation;
    if (rate.geneProbability <= 0) {
        return;
    }

    __shared__ int oldNumGenes;
    __shared__ int numAddedGenes;
    __shared__ Node** chosenNodes;
    __shared__ Gene* newGenes;

    if (laneId == 0) {
        oldNumGenes = genome->numGenes;
        numAddedGenes = 0;
        chosenNodes = oldNumGenes > 0 ? data.entities.heap.getTypedSubArray<Node*>(oldNumGenes) : nullptr;
    }
    block.sync();

    for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
        if (data.primaryNumberGen.random() >= rate.geneProbability) {
            continue;
        }
        auto& gene = genome->genes[geneIndex];
        auto nodeIndex = findNodeForNewConstructor(data, gene);
        if (nodeIndex == -1) {
            continue;
        }
        auto slot = atomicAdd_block(&numAddedGenes, 1);
        chosenNodes[slot] = &gene.nodes[nodeIndex];
    }
    block.sync();

    if (laneId == 0) {
        numAddedGenes = min(numAddedGenes, MaxGenes - oldNumGenes);
        if (numAddedGenes > 0) {
            newGenes = data.entities.heap.getTypedSubArray<Gene>(oldNumGenes + numAddedGenes);
        }
    }
    block.sync();

    if (numAddedGenes > 0) {
        for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
            newGenes[geneIndex] = genome->genes[geneIndex];
        }
        for (int slot = laneId; slot < numAddedGenes; slot += blockDim.x) {
            auto newIndex = oldNumGenes + slot;
            auto& chosenNode = *chosenNodes[slot];

            auto& newGene = newGenes[newIndex];
            initNewGene(newGene);
            newGene.nodes = data.entities.heap.getTypedSubArray<Node>(1);
            newGene.numNodes = 1;
            initNewNode(data, genome, newGene.nodes[0], chosenNode.color);

            chosenNode.constructorAvailable = true;
            chosenNode.constructor = {};
            chosenNode.constructor.autoTriggerInterval = Const::ConstructorAutoTriggerInterval_Default;
            chosenNode.constructor.numBranches = 1;
            chosenNode.constructor.numConcatenations = 1;
            chosenNode.constructor.geneIndex = newIndex;
            if (data.primaryNumberGen.random() < WeightsForNewNodeProbability) {
                setWeightsForBuiltGene(data, chosenNode);
            }

            atomicAdd_block(&accumulatedMutations, 2.0f);
        }
        block.sync();

        if (laneId == 0) {
            assignDefaultGeneNames(newGenes, oldNumGenes, numAddedGenes);
            genome->genes = newGenes;
            genome->numGenes = oldNumGenes + numAddedGenes;
        }
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_duplicateGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // Each gene is independently a candidate for duplication with probability geneProbability, so several genes can be duplicated
    // in one pass. A candidate that is referenced at least twice (by constructors or injectors) is duplicated: an independent copy
    // is appended as a new last gene and one randomly chosen reference is repointed to the copy. Appending at the end keeps all
    // existing gene indices valid.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.duplicateGeneMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int oldNumGenes;
    __shared__ int numDuplicates;
    __shared__ int* sourceGenes;
    __shared__ Node** chosenNodes;
    __shared__ bool* chosenIsInjector;
    __shared__ Gene* newGenes;

    if (laneId == 0) {
        oldNumGenes = genome->numGenes;
        numDuplicates = 0;
        sourceGenes = oldNumGenes > 0 ? data.entities.heap.getTypedSubArray<int>(oldNumGenes) : nullptr;
        chosenNodes = oldNumGenes > 0 ? data.entities.heap.getTypedSubArray<Node*>(oldNumGenes) : nullptr;
        chosenIsInjector = oldNumGenes > 0 ? data.entities.heap.getTypedSubArray<bool>(oldNumGenes) : nullptr;
    }
    block.sync();

    // Decide per gene (in parallel) which genes are duplicated and which of their references is repointed to the copy.
    for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
        if (data.primaryNumberGen.random() >= rate.geneProbability) {
            continue;
        }
        int numReferences = getNumGeneReferences(genome, geneIndex);
        if (numReferences < 2) {
            continue;
        }
        int referenceIndex = data.primaryNumberGen.random(numReferences - 1);  // [0, numReferences - 1]
        bool isInjector = false;
        Node* chosen = findNthGeneReference(genome, geneIndex, referenceIndex, isInjector);
        int slot = atomicAdd_block(&numDuplicates, 1);
        sourceGenes[slot] = geneIndex;
        chosenNodes[slot] = chosen;
        chosenIsInjector[slot] = isInjector;
    }
    block.sync();

    if (numDuplicates > 0) {
        if (laneId == 0) {
            newGenes = data.entities.heap.getTypedSubArray<Gene>(oldNumGenes + numDuplicates);
        }
        block.sync();

        // Shallow-copy the existing genes (their node arrays are kept).
        for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
            newGenes[geneIndex] = genome->genes[geneIndex];
        }
        // Append an independent deep copy of each duplicated gene in parallel.
        for (int slot = laneId; slot < numDuplicates; slot += blockDim.x) {
            int newIndex = oldNumGenes + slot;
            auto& source = genome->genes[sourceGenes[slot]];
            Node* newNodes = source.numNodes > 0 ? data.entities.heap.getTypedSubArray<Node>(source.numNodes) : nullptr;
            for (int nodeIndex = 0; nodeIndex < source.numNodes; ++nodeIndex) {
                newNodes[nodeIndex] = source.nodes[nodeIndex];
            }
            newGenes[newIndex] = source;  // Shallow copy of the gene-level attributes
            newGenes[newIndex].nodes = newNodes;
            atomicAdd_block(&accumulatedMutations, toFloat(source.numNodes));
        }
        // Repoint the chosen references only after all copies are taken, so a reference is never modified while another slot is
        // still deep-copying the node that holds it.
        block.sync();
        for (int slot = laneId; slot < numDuplicates; slot += blockDim.x) {
            int newIndex = oldNumGenes + slot;
            if (chosenIsInjector[slot]) {
                chosenNodes[slot]->cellTypeData.injector.geneIndex = newIndex;
            } else {
                chosenNodes[slot]->constructor.geneIndex = newIndex;
            }
        }
        block.sync();

        if (laneId == 0) {
            genome->genes = newGenes;
            genome->numGenes = oldNumGenes + numDuplicates;
        }
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_deleteGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // Each gene (including the root gene) is independently deleted with probability geneProbability, so several genes can be
    // removed in one pass. At least one gene is always kept, so the genome never becomes empty: if every gene is marked for
    // deletion, the root gene survives. Surviving genes are compacted and their references remapped; a reference to a deleted
    // gene turns off a referencing constructor and redirects a referencing injector to the first gene.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.deleteGeneMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int oldNumGenes;
    __shared__ int newNumGenes;
    __shared__ int* newGeneIndices;
    __shared__ Gene* newGenes;

    if (laneId == 0) {
        oldNumGenes = genome->numGenes;
        newGeneIndices = oldNumGenes > 0 ? data.entities.heap.getTypedSubArray<int>(oldNumGenes) : nullptr;
    }
    block.sync();

    // Mark genes for deletion in parallel (-1 = deleted, 0 = survivor placeholder).
    for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
        newGeneIndices[geneIndex] = data.primaryNumberGen.random() < rate.geneProbability ? -1 : 0;
    }
    block.sync();

    if (laneId == 0) {
        // Keep at least one gene: if every gene is marked for deletion, let the root gene survive so the genome stays non-empty.
        bool anySurvivor = false;
        for (int geneIndex = 0; geneIndex < oldNumGenes; ++geneIndex) {
            if (newGeneIndices[geneIndex] >= 0) {
                anySurvivor = true;
                break;
            }
        }
        if (!anySurvivor && oldNumGenes > 0) {
            newGeneIndices[0] = 0;
        }

        // Assign compacted indices to the survivors and account for the deleted genes.
        int nextIndex = 0;
        for (int geneIndex = 0; geneIndex < oldNumGenes; ++geneIndex) {
            if (newGeneIndices[geneIndex] >= 0) {
                newGeneIndices[geneIndex] = nextIndex++;
            } else {
                atomicAdd_block(&accumulatedMutations, toFloat(genome->genes[geneIndex].numNodes));
            }
        }
        newNumGenes = nextIndex;
        newGenes = newNumGenes != oldNumGenes && newNumGenes > 0 ? data.entities.heap.getTypedSubArray<Gene>(newNumGenes) : nullptr;
    }
    block.sync();

    if (newNumGenes != oldNumGenes) {
        // Compact the survivors (shallow copy keeping their node arrays) and remap their references in parallel.
        for (int geneIndex = laneId; geneIndex < oldNumGenes; geneIndex += blockDim.x) {
            int targetIndex = newGeneIndices[geneIndex];
            if (targetIndex < 0) {
                continue;
            }
            newGenes[targetIndex] = genome->genes[geneIndex];

            auto& gene = newGenes[targetIndex];
            for (int nodeIndex = 0; nodeIndex < gene.numNodes; ++nodeIndex) {
                auto& node = gene.nodes[nodeIndex];
                if (node.constructorAvailable) {
                    int mapped = newGeneIndices[node.constructor.geneIndex];
                    if (mapped < 0) {
                        node.constructorAvailable = false;
                    } else {
                        node.constructor.geneIndex = mapped;
                    }
                }
                if (node.cellType == CellType_Injector) {
                    int mapped = newGeneIndices[node.cellTypeData.injector.geneIndex];
                    node.cellTypeData.injector.geneIndex = mapped < 0 ? 0 : mapped;
                }
            }
        }
        block.sync();

        if (laneId == 0) {
            genome->genes = newGenes;
            genome->numGenes = newNumGenes;
        }
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_swapGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // Each gene is independently a swap candidate with probability geneProbability, so several exchanges can happen in one pass.
    // A candidate is exchanged with another randomly chosen gene: the gene indices stay valid, but every reference to one of the
    // two indices now addresses the content of the respective other gene. A gene takes part in at most one exchange per pass, so a
    // candidate whose partner is already exchanged is skipped.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.swapGeneMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int numGenes;
    __shared__ int numSwaps;
    __shared__ int* partners;  // Partner chosen by a gene, or -1 if the gene is not a candidate
    __shared__ bool* exchanged;
    __shared__ int* swapFirst;
    __shared__ int* swapSecond;

    if (laneId == 0) {
        numGenes = genome->numGenes;
        numSwaps = 0;
        if (numGenes > 1) {
            partners = data.entities.heap.getTypedSubArray<int>(numGenes);
            exchanged = data.entities.heap.getTypedSubArray<bool>(numGenes);
            swapFirst = data.entities.heap.getTypedSubArray<int>(numGenes / 2);
            swapSecond = data.entities.heap.getTypedSubArray<int>(numGenes / 2);
        }
    }
    block.sync();

    if (numGenes > 1) {  // Uniform across the block
        // Phase 1 (parallel per gene): choose the candidates and their partners. Only reads happen here, so the genome is not
        // modified yet.
        for (int geneIndex = laneId; geneIndex < numGenes; geneIndex += blockDim.x) {
            exchanged[geneIndex] = false;
            if (data.primaryNumberGen.random() >= rate.geneProbability) {
                partners[geneIndex] = -1;
                continue;
            }
            auto partner = data.primaryNumberGen.random(numGenes - 2);           // [0, numGenes - 2]
            partners[geneIndex] = partner >= geneIndex ? partner + 1 : partner;  // Skip the candidate itself
        }
        block.sync();

        // Phase 2: collect the disjoint exchanges in gene order, so the result does not depend on the thread scheduling.
        if (laneId == 0) {
            for (int geneIndex = 0; geneIndex < numGenes; ++geneIndex) {
                auto partner = partners[geneIndex];
                if (partner == -1 || exchanged[geneIndex] || exchanged[partner]) {
                    continue;
                }
                exchanged[geneIndex] = true;
                exchanged[partner] = true;
                swapFirst[numSwaps] = geneIndex;
                swapSecond[numSwaps] = partner;
                ++numSwaps;
            }
        }
        block.sync();

        // Phase 3 (parallel per exchange): every gene belongs to at most one exchange, so the swaps do not overlap.
        for (int slot = laneId; slot < numSwaps; slot += blockDim.x) {
            auto& first = genome->genes[swapFirst[slot]];
            auto& second = genome->genes[swapSecond[slot]];
            auto temp = first;
            first = second;
            second = temp;
            atomicAdd_block(&accumulatedMutations, toFloat(first.numNodes + second.numNodes));
        }
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_copyNodeSection(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // Each gene is independently a source candidate with probability geneProbability, so several genes can copy a section in one
    // pass. A triggered gene picks a contiguous section of its nodes (length in [1, numNodes]) and a random insertion slot of a
    // random target gene (possibly itself, possibly another gene); the section is spliced in there. Multiple sections may target
    // the same gene, so each target gene is rebuilt exactly once. Void nodes that end up at a gene boundary are turned into a
    // non-void type by the correctGenome() call that follows this mutation.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.copyNodeSectionMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int numGenes;
    __shared__ int numOps;
    __shared__ Node** opSourceNodes;  // Captured pre-mutation node array of the source gene (never overwritten in place)
    __shared__ int* opSectionStart;
    __shared__ int* opSectionLength;
    __shared__ int* opTargetGene;
    __shared__ int* opTargetPos;
    __shared__ bool* opAccepted;

    if (laneId == 0) {
        numGenes = genome->numGenes;
        numOps = 0;
        // At most one section per gene, so numGenes slots are always sufficient.
        opSourceNodes = numGenes > 0 ? data.entities.heap.getTypedSubArray<Node*>(numGenes) : nullptr;
        opSectionStart = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opSectionLength = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opTargetGene = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opTargetPos = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opAccepted = numGenes > 0 ? data.entities.heap.getTypedSubArray<bool>(numGenes) : nullptr;
    }
    block.sync();

    // Phase 1 (parallel per source gene): decide which genes copy a section and where it is inserted. Only reads happen here, so
    // the genome is not modified yet and every target gene still has its original node count.
    for (int geneIndex = laneId; geneIndex < numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        if (gene.numNodes <= 0 || data.primaryNumberGen.random() >= rate.geneProbability) {
            continue;
        }
        int sectionLength = data.primaryNumberGen.random(gene.numNodes - 1) + 1;           // [1, numNodes]
        int sectionStart = data.primaryNumberGen.random(gene.numNodes - sectionLength);    // [0, numNodes - sectionLength]
        int targetGene = data.primaryNumberGen.random(numGenes - 1);                       // [0, numGenes - 1]
        int targetPos = data.primaryNumberGen.random(genome->genes[targetGene].numNodes);  // [0, numNodes] => any insertion slot

        int slot = atomicAdd_block(&numOps, 1);
        opSourceNodes[slot] = gene.nodes;
        opSectionStart[slot] = sectionStart;
        opSectionLength[slot] = sectionLength;
        opTargetGene[slot] = targetGene;
        opTargetPos[slot] = targetPos;
    }
    block.sync();

    // Phase 2 (parallel per target gene): rebuild each target gene once, splicing in all sections destined for it. Sections are
    // read from the captured pre-mutation source pointers, so a gene that is both a source and a target still contributes its
    // original nodes. Only the thread owning a gene swaps that gene's node pointer, and the old arrays are never overwritten, so
    // no thread reads an array that another thread is replacing.
    for (int targetIndex = laneId; targetIndex < numGenes; targetIndex += blockDim.x) {
        auto& gene = genome->genes[targetIndex];
        auto const oldNumNodes = gene.numNodes;

        // Sizing pass (op order): accept sections while the per-gene cap allows and record the decision so the emit pass matches.
        int addedNodes = 0;
        for (int op = 0; op < numOps; ++op) {
            if (opTargetGene[op] != targetIndex) {
                continue;
            }
            bool fits = oldNumNodes + addedNodes + opSectionLength[op] <= MaxNodesPerGene;
            opAccepted[op] = fits;
            if (fits) {
                addedNodes += opSectionLength[op];
            }
        }
        if (addedNodes == 0) {
            continue;
        }

        auto const newNumNodes = oldNumNodes + addedNodes;
        auto newNodes = data.entities.heap.getTypedSubArray<Node>(newNumNodes);

        // Emit pass: walk the insertion slots [0, oldNumNodes]; at each slot emit the accepted sections targeting it, then the
        // original node. Ordering by slot keeps the target gene's node order intact.
        int writeIndex = 0;
        for (int slot = 0; slot <= oldNumNodes; ++slot) {
            for (int op = 0; op < numOps; ++op) {
                if (opTargetGene[op] != targetIndex || opTargetPos[op] != slot || !opAccepted[op]) {
                    continue;
                }
                for (int k = 0; k < opSectionLength[op]; ++k) {
                    newNodes[writeIndex++] = opSourceNodes[op][opSectionStart[op] + k];
                }
            }
            if (slot < oldNumNodes) {
                newNodes[writeIndex++] = gene.nodes[slot];
            }
        }

        gene.nodes = newNodes;
        gene.numNodes = newNumNodes;
        atomicAdd_block(&accumulatedMutations, toFloat(addedNodes));
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_moveNodeSection(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // Each gene is independently a source candidate with probability geneProbability, so several genes can move a section in one
    // pass. A triggered gene picks a contiguous section of its nodes (length in [1, numNodes - 1], so at least one node is left
    // behind) and a random insertion slot of a random target gene (possibly itself, possibly another gene); the section is spliced
    // out of the source and into the target. Multiple sections may target the same gene, and every gene can also lose its own
    // section, so each gene is rebuilt exactly once. Void nodes that end up at a gene boundary are turned into a non-void type by
    // the correctGenome() call that follows this mutation.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.moveNodeSectionMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int numGenes;
    __shared__ int numOps;
    __shared__ int* opSourceGene;
    __shared__ Node** opSourceNodes;  // Captured pre-mutation node array of the source gene (never overwritten in place)
    __shared__ int* opSectionStart;
    __shared__ int* opSectionLength;
    __shared__ int* opTargetGene;
    __shared__ int* opTargetPos;
    __shared__ bool* opAccepted;

    if (laneId == 0) {
        numGenes = genome->numGenes;
        numOps = 0;
        // At most one section per gene, so numGenes slots are always sufficient.
        opSourceGene = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opSourceNodes = numGenes > 0 ? data.entities.heap.getTypedSubArray<Node*>(numGenes) : nullptr;
        opSectionStart = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opSectionLength = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opTargetGene = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opTargetPos = numGenes > 0 ? data.entities.heap.getTypedSubArray<int>(numGenes) : nullptr;
        opAccepted = numGenes > 0 ? data.entities.heap.getTypedSubArray<bool>(numGenes) : nullptr;
    }
    block.sync();

    // Phase 1 (parallel per source gene): decide which genes move a section and where it is inserted. Only reads happen here, so
    // the genome is not modified yet and every gene still has its original node count.
    for (int geneIndex = laneId; geneIndex < numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        if (gene.numNodes <= 1 || data.primaryNumberGen.random() >= rate.geneProbability) {  // Need >= 2 nodes to keep one behind
            continue;
        }
        int sectionLength = data.primaryNumberGen.random(gene.numNodes - 2) + 1;           // [1, numNodes - 1]
        int sectionStart = data.primaryNumberGen.random(gene.numNodes - sectionLength);    // [0, numNodes - sectionLength]
        int targetGene = data.primaryNumberGen.random(numGenes - 1);                       // [0, numGenes - 1]
        int targetPos = data.primaryNumberGen.random(genome->genes[targetGene].numNodes);  // [0, numNodes] => any insertion slot

        int slot = atomicAdd_block(&numOps, 1);
        opSourceGene[slot] = geneIndex;
        opSourceNodes[slot] = gene.nodes;
        opSectionStart[slot] = sectionStart;
        opSectionLength[slot] = sectionLength;
        opTargetGene[slot] = targetGene;
        opTargetPos[slot] = targetPos;
    }
    block.sync();

    // Phase 2 (parallel per target gene): decide which incoming sections fit the per-gene cap. Acceptance governs both the removal
    // at the source and the insertion at the target, so it must be settled before any gene is rebuilt. The cap is checked against
    // the target's original size only (any nodes the target itself loses as a source can only free up room), so an accepted op can
    // never overflow MaxNodesPerGene. Each op has exactly one target gene, so opAccepted[op] is written by a single thread.
    for (int targetIndex = laneId; targetIndex < numGenes; targetIndex += blockDim.x) {
        auto const oldNumNodes = genome->genes[targetIndex].numNodes;
        int addedNodes = 0;
        for (int op = 0; op < numOps; ++op) {
            if (opTargetGene[op] != targetIndex) {
                continue;
            }
            bool fits = oldNumNodes + addedNodes + opSectionLength[op] <= MaxNodesPerGene;
            opAccepted[op] = fits;
            if (fits) {
                addedNodes += opSectionLength[op];
                atomicAdd_block(&accumulatedMutations, toFloat(opSectionLength[op]));
            }
        }
    }
    block.sync();

    // Phase 3 (parallel per gene): rebuild each gene once, removing its own moved-out section (if accepted) and splicing in all
    // accepted sections destined for it. Incoming sections are read from the captured pre-mutation source pointers, so a gene that
    // is both a source and a target still contributes its original nodes. Only the thread owning a gene swaps that gene's node
    // pointer, and the old arrays are never overwritten, so no thread reads an array that another thread is replacing.
    for (int geneIndex = laneId; geneIndex < numGenes; geneIndex += blockDim.x) {
        auto& gene = genome->genes[geneIndex];
        auto const oldNumNodes = gene.numNodes;

        // The accepted op (if any) that moves a section out of this gene; length stays <= oldNumNodes - 1, so a node is kept.
        int removeStart = -1;
        int removeLength = 0;
        for (int op = 0; op < numOps; ++op) {
            if (opSourceGene[op] == geneIndex && opAccepted[op]) {
                removeStart = opSectionStart[op];
                removeLength = opSectionLength[op];
                break;  // At most one op per source gene
            }
        }

        int addedNodes = 0;
        for (int op = 0; op < numOps; ++op) {
            if (opTargetGene[op] == geneIndex && opAccepted[op]) {
                addedNodes += opSectionLength[op];
            }
        }

        if (removeLength == 0 && addedNodes == 0) {
            continue;
        }

        auto const newNumNodes = oldNumNodes - removeLength + addedNodes;
        auto newNodes = data.entities.heap.getTypedSubArray<Node>(newNumNodes);

        // Emit pass: walk the insertion slots [0, oldNumNodes]; at each slot emit the accepted incoming sections targeting it, then
        // the original node unless it belongs to the removed section. Ordering by slot keeps the node order intact.
        int writeIndex = 0;
        for (int slot = 0; slot <= oldNumNodes; ++slot) {
            for (int op = 0; op < numOps; ++op) {
                if (opTargetGene[op] != geneIndex || opTargetPos[op] != slot || !opAccepted[op]) {
                    continue;
                }
                for (int k = 0; k < opSectionLength[op]; ++k) {
                    newNodes[writeIndex++] = opSourceNodes[op][opSectionStart[op] + k];
                }
            }
            if (slot < oldNumNodes) {
                bool removed = removeLength > 0 && slot >= removeStart && slot < removeStart + removeLength;
                if (!removed) {
                    newNodes[writeIndex++] = gene.nodes[slot];
                }
            }
        }

        gene.nodes = newNodes;
        gene.numNodes = newNumNodes;
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_constructor(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    ConstructorMutation rates[2] = {genome->mutationRates.constructorMutations[0], genome->mutationRates.constructorMutations[1]};

    for (int rateIndex = 0; rateIndex < 2; ++rateIndex) {
        auto const& rate = rates[rateIndex];
        if (rate.nodeProbability <= 0 || (rate.valueChangeSigma <= 0 && rate.enumChangeProbability <= 0 && rate.constructorToggleProbability <= 0)) {
            continue;
        }

        for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
            auto& gene = genome->genes[geneIndex];
            for (int nodeIndex = laneId; nodeIndex < gene.numNodes; nodeIndex += blockDim.x) {
                if (data.primaryNumberGen.random() >= rate.nodeProbability) {
                    continue;
                }
                auto& node = gene.nodes[nodeIndex];
                auto& constructor = node.constructor;

                // Mutate real and integer attributes by a Gaussian step scaled by the value range; the clamping mirrors DescValidationService.
                auto mutateNumber = [&](auto& value, auto minValue, auto maxValue) {
                    using ValueType = std::decay_t<decltype(value)>;
                    if (rate.valueChangeSigma <= 0) {
                        return;
                    }
                    auto relDelta = generateGaussian(data) * rate.valueChangeSigma;
                    auto delta = relDelta * (maxValue - minValue);
                    if constexpr (std::is_integral_v<ValueType>) {
                        auto roundedDelta = static_cast<int>(std::round(delta));
                        auto newValue = max(static_cast<int>(minValue), min(static_cast<int>(maxValue), static_cast<int>(value) + roundedDelta));
                        value = static_cast<ValueType>(newValue);
                    } else {
                        value = max(static_cast<ValueType>(minValue), min(static_cast<ValueType>(maxValue), value + delta));
                    }
                    atomicAdd_block(&accumulatedMutations, std::abs(relDelta) * 4);
                };

                auto mutateBoolField = [&](bool& value) {
                    if (data.primaryNumberGen.random() < rate.enumChangeProbability) {
                        value = !value;
                        atomicAdd_block(&accumulatedMutations, 1.0f);
                    }
                };

                auto mutateEnumField = [&](auto& value, int count) {
                    using ValueType = std::decay_t<decltype(value)>;
                    if (count > 1 && data.primaryNumberGen.random() < rate.enumChangeProbability) {
                        auto currentValue = static_cast<int>(value);
                        auto newValue = data.primaryNumberGen.random(count - 2);
                        if (newValue >= currentValue) {
                            ++newValue;
                        }
                        value = static_cast<ValueType>(newValue);
                        atomicAdd_block(&accumulatedMutations, 1.0f);
                    }
                };

                // Mutate the attributes of an existing constructor (real/integer via valueChangeSigma, gene index and bool via enumChangeProbability).
                if (node.constructorAvailable) {
                    if (constructor.autoTriggerInterval == 0 || constructor.autoTriggerInterval == Const::ConstructorAutoTriggerInterval_Default) {
                        if (data.primaryNumberGen.random() < rate.enumChangeProbability) {
                            constructor.autoTriggerInterval = constructor.autoTriggerInterval == 0 ? Const::ConstructorAutoTriggerInterval_Default : 0;
                            atomicAdd_block(&accumulatedMutations, 1.0f);
                        }
                    }
                    if (constructor.autoTriggerInterval > 0) {
                        // Positive intervals are still mutated numerically after the zero/default switch.
                        mutateNumber(
                            constructor.autoTriggerInterval, Const::ConstructorAutoTriggerInterval_Min, Const::ConstructorAutoTriggerInterval_Min + 100);
                    }
                    mutateEnumField(constructor.geneIndex, genome->numGenes);
                    mutateNumber(constructor.constructionAngle, Const::ConstructorConstructionAngle_Min, Const::ConstructorConstructionAngle_Max);
                    mutateEnumField(constructor.provideEnergy, ProvideEnergyGenome_Count);
                    // Disabled: mutation of the number of branches
                    // mutateNumber(constructor.numBranches, 1, 6);
                    // Disabled: mutation of the number of concatenations
                    // if (!ConstructorHelper::hasInfiniteConcatenations(constructor)) {
                    //     mutateNumber(constructor.numConcatenations, 1, MaxMutatedConcatenations);
                    // }
                    mutateBoolField(constructor.separation);
                }

                // Mutate whether the node has a constructor at all; enabling one initializes it with default values.
                // Void cells cannot have a constructor, so the toggle is skipped for them. With homogeneous cell type
                // the effective cell type is taken from the gene's first node (see EntityFactory::createCellFromNode).
                auto const& cellTypeNode = gene.homogeneousCellType ? gene.nodes[0] : node;
                if (cellTypeNode.cellType != CellType_Void && data.primaryNumberGen.random() < rate.constructorToggleProbability) {
                    node.constructorAvailable = !node.constructorAvailable;
                    if (node.constructorAvailable) {
                        constructor = {};
                        constructor.autoTriggerInterval = Const::ConstructorAutoTriggerInterval_Default;
                        constructor.numBranches = 1;
                        constructor.numConcatenations = 1;
                    }
                    atomicAdd_block(&accumulatedMutations, 1.0f);
                }
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_rollOutGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // A selected gene is repeated as often as the concatenations of all its constructors allow, and the first node of each copy restarts the
    // construction. The concatenations are divided by the number of copies, so the constructors build the same structure as before.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.rollOutGeneMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int numCopies;
    auto isSelected = selectGenes(data, genome, rate.geneProbability);
    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        if (!isSelected[geneIndex]) {
            continue;
        }
        if (laneId == 0) {
            numCopies = calcNumCopiesForRollOut(genome, geneIndex);
            if (numCopies > 1) {
                forEachConstructorBuildingGene(genome, geneIndex, [&](ConstructorGenome& constructor) {
                    if (!ConstructorHelper::hasInfiniteConcatenations(constructor)) {
                        constructor.numConcatenations /= numCopies;
                    }
                });
            }
        }
        block.sync();

        if (numCopies > 1) {
            auto& gene = genome->genes[geneIndex];
            auto numNodes = gene.numNodes;
            repeatNodes(data, gene, numCopies * numNodes, true);
            if (laneId == 0) {
                atomicAdd_block(&accumulatedMutations, toFloat((numCopies - 1) * numNodes));
            }
        }
        block.sync();
    }
}

__inline__ __device__ void MutationProcessor::applyMutations_compactGene(SimulationData& data, Genome* genome, float& accumulatedMutations)
{
    // A selected gene is cut back to the nodes before its first restart of the construction if they fit into the gene a whole number of times,
    // and the concatenations of its constructors are multiplied by this number. The constructors then build the first copy repeatedly.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();
    auto const& rate = genome->mutationRates.compactGeneMutation;
    if (rate.geneProbability <= 0) {  // Uniform across the block, so the early return does not desync the cooperative group
        return;
    }

    __shared__ int numRemainingNodes;
    auto isSelected = selectGenes(data, genome, rate.geneProbability);
    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        if (!isSelected[geneIndex]) {
            continue;
        }
        if (laneId == 0) {
            numRemainingNodes = calcNumNodesForCompaction(genome, geneIndex);
            if (numRemainingNodes > 0) {
                auto numCopies = genome->genes[geneIndex].numNodes / numRemainingNodes;
                forEachConstructorBuildingGene(genome, geneIndex, [&](ConstructorGenome& constructor) {
                    if (!ConstructorHelper::hasInfiniteConcatenations(constructor)) {
                        constructor.numConcatenations *= numCopies;
                    }
                });
            }
        }
        block.sync();

        if (numRemainingNodes > 0) {
            auto& gene = genome->genes[geneIndex];
            auto numRemovedNodes = gene.numNodes - numRemainingNodes;
            repeatNodes(data, gene, numRemainingNodes, false);
            if (laneId == 0) {
                atomicAdd_block(&accumulatedMutations, toFloat(numRemovedNodes));
            }
        }
        block.sync();
    }
}

__inline__ __device__ bool* MutationProcessor::selectGenes(SimulationData& data, Genome* genome, float geneProbability)
{
    // Called by the whole block. Returns for each gene whether it is selected.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();

    __shared__ bool* result;
    block.sync();
    if (laneId == 0) {
        result = data.entities.heap.getTypedSubArray<bool>(genome->numGenes);
    }
    block.sync();
    for (int geneIndex = laneId; geneIndex < genome->numGenes; geneIndex += blockDim.x) {
        result[geneIndex] = data.primaryNumberGen.random() < geneProbability;
    }
    block.sync();
    return result;
}

__inline__ __device__ int MutationProcessor::calcNumCopiesForRollOut(Genome* genome, int geneIndex)
{
    // Greatest common divisor of the finite concatenations of the constructors that build the gene. Injected constructors keep their
    // concatenations, so genes that injectors refer to are not rolled out.
    if (genome->genes[geneIndex].numNodes == 0 || isReferencedByInjector(genome, geneIndex)) {
        return 0;
    }
    int result = 0;
    forEachConstructorBuildingGene(genome, geneIndex, [&](ConstructorGenome const& constructor) {
        if (ConstructorHelper::hasInfiniteConcatenations(constructor)) {
            return;
        }
        for (auto remainder = constructor.numConcatenations; remainder > 0;) {
            auto nextRemainder = result % remainder;
            result = remainder;
            remainder = nextRemainder;
        }
    });
    if (static_cast<int64_t>(result) * genome->genes[geneIndex].numNodes > MaxNodesPerGene) {
        return 0;
    }
    return result;
}

__inline__ __device__ int MutationProcessor::calcNumNodesForCompaction(Genome* genome, int geneIndex)
{
    // Number of nodes before the first restart of the construction, provided that they fit into the gene a whole number of times
    auto const& gene = genome->genes[geneIndex];
    int result = 0;
    for (int nodeIndex = 1; nodeIndex < gene.numNodes; ++nodeIndex) {
        if (gene.nodes[nodeIndex].restartConstruction) {
            result = nodeIndex;
            break;
        }
    }
    if (result == 0 || gene.numNodes % result != 0 || isReferencedByInjector(genome, geneIndex)) {
        return 0;
    }
    // Concatenations beyond the range of the constructor mutation would jump back at its next change
    auto numCopies = gene.numNodes / result;
    auto exceedsMutatedConcatenations = false;
    forEachConstructorBuildingGene(genome, geneIndex, [&](ConstructorGenome const& constructor) {
        if (!ConstructorHelper::hasInfiniteConcatenations(constructor)
            && static_cast<int64_t>(constructor.numConcatenations) * numCopies > MaxMutatedConcatenations) {
            exceedsMutatedConcatenations = true;
        }
    });
    return exceedsMutatedConcatenations ? 0 : result;
}

__inline__ __device__ bool MutationProcessor::isReferencedByInjector(Genome* genome, int geneIndex)
{
    for (int otherGeneIndex = 0; otherGeneIndex < genome->numGenes; ++otherGeneIndex) {
        auto const& otherGene = genome->genes[otherGeneIndex];
        for (int nodeIndex = 0; nodeIndex < otherGene.numNodes; ++nodeIndex) {
            auto const& node = otherGene.nodes[nodeIndex];
            if (node.cellType == CellType_Injector && node.cellTypeData.injector.geneIndex == geneIndex) {
                return true;
            }
        }
    }
    return false;
}

template <typename Func>
__inline__ __device__ void MutationProcessor::forEachConstructorBuildingGene(Genome* genome, int geneIndex, Func func)
{
    for (int otherGeneIndex = 0; otherGeneIndex < genome->numGenes; ++otherGeneIndex) {
        auto& otherGene = genome->genes[otherGeneIndex];
        for (int nodeIndex = 0; nodeIndex < otherGene.numNodes; ++nodeIndex) {
            auto& node = otherGene.nodes[nodeIndex];
            if (node.constructorAvailable && node.constructor.geneIndex == geneIndex) {
                func(node.constructor);
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::repeatNodes(SimulationData& data, Gene& gene, int numNewNodes, bool restartConstructionAtCopies)
{
    // Called by the whole block. The new nodes repeat the current ones, so that fewer new nodes keep only the first ones.
    auto block = cg_mutation::this_thread_block();
    auto laneId = block.thread_rank();

    __shared__ Node* newNodes;
    if (laneId == 0) {
        newNodes = data.entities.heap.getTypedSubArray<Node>(numNewNodes);
    }
    block.sync();

    auto numNodes = gene.numNodes;
    for (int index = laneId; index < numNewNodes; index += blockDim.x) {
        newNodes[index] = gene.nodes[index % numNodes];
        if (restartConstructionAtCopies && index % numNodes == 0) {
            newNodes[index].restartConstruction = true;
        }
    }
    block.sync();

    if (laneId == 0) {
        gene.nodes = newNodes;
        gene.numNodes = numNewNodes;
    }
    block.sync();
}

__inline__ __device__ void MutationProcessor::applyMutations_meta(SimulationData& data, Genome* genome)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();

    if (laneId == 0) {
        // Meta-mutate neuron mutation rates
        float neuronSigma = cudaSimulationParameters.neuronsMetaMutationsSigma.value;
        if (neuronSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * neuronSigma)); };
            for (int i = 0; i < 2; ++i) {
                mutateFloat(genome->mutationRates.neuronMutations[i].nodeProbability);
            }
        }

        // Meta-mutate connection mutation rates
        float connSigma = cudaSimulationParameters.connectionsMetaMutationsSigma.value;
        if (connSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * connSigma)); };
            for (int i = 0; i < 2; ++i) {
                mutateFloat(genome->mutationRates.connectionMutations[i].nodeProbability);
            }
        }

        float cellTypeSigma = cudaSimulationParameters.cellTypePropertiesMetaMutationsSigma.value;
        if (cellTypeSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * cellTypeSigma)); };
            for (int i = 0; i < 2; ++i) {
                mutateFloat(genome->mutationRates.cellTypePropertiesMutations[i].nodeProbability);
            }
        }

        float geometrySigma = cudaSimulationParameters.geometryMetaMutationsSigma.value;
        if (geometrySigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * geometrySigma)); };
            for (int i = 0; i < 2; ++i) {
                mutateFloat(genome->mutationRates.geometryMutations[i].geneProbability);
            }
        }

        float cellTypeModeSigma = cudaSimulationParameters.cellTypeModeMetaMutationsSigma.value;
        if (cellTypeModeSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * cellTypeModeSigma)); };
            mutateFloat(genome->mutationRates.cellTypeModeMutation.nodeProbability);
        }

        float cellTypeMutationSigma = cudaSimulationParameters.cellTypeMetaMutationsSigma.value;
        if (cellTypeMutationSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * cellTypeMutationSigma)); };
            mutateFloat(genome->mutationRates.cellTypeMutation.nodeProbability);
        }

        float customizationSigma = cudaSimulationParameters.customizationMetaMutationsSigma.value;
        if (customizationSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * customizationSigma)); };
            mutateFloat(genome->mutationRates.customizationMutation.genomeProbability);
            mutateFloat(genome->mutationRates.customizationMutation.nodeProbability);
        }

        float voidMutationSigma = cudaSimulationParameters.voidMetaMutationsSigma.value;
        if (voidMutationSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * voidMutationSigma)); };
            mutateFloat(genome->mutationRates.voidMutation.nodeProbability);
        }

        float extendGeneSigma = cudaSimulationParameters.extendGeneMetaMutationsSigma.value;
        if (extendGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * extendGeneSigma)); };
            mutateFloat(genome->mutationRates.extendGeneMutation.geneProbability);
        }

        float addNodeSigma = cudaSimulationParameters.addNodeMetaMutationsSigma.value;
        if (addNodeSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * addNodeSigma)); };
            mutateFloat(genome->mutationRates.addNodeMutation.nodeProbability);
        }

        float trimGeneSigma = cudaSimulationParameters.trimGeneMetaMutationsSigma.value;
        if (trimGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * trimGeneSigma)); };
            mutateFloat(genome->mutationRates.trimGeneMutation.geneProbability);
        }

        float deleteNodeSigma = cudaSimulationParameters.deleteNodeMetaMutationsSigma.value;
        if (deleteNodeSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * deleteNodeSigma)); };
            mutateFloat(genome->mutationRates.deleteNodeMutation.nodeProbability);
        }

        float addGeneSigma = cudaSimulationParameters.addGeneMetaMutationsSigma.value;
        if (addGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * addGeneSigma)); };
            mutateFloat(genome->mutationRates.addGeneMutation.geneProbability);
        }

        float duplicateGeneSigma = cudaSimulationParameters.duplicateGeneMetaMutationsSigma.value;
        if (duplicateGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * duplicateGeneSigma)); };
            mutateFloat(genome->mutationRates.duplicateGeneMutation.geneProbability);
        }

        float deleteGeneSigma = cudaSimulationParameters.deleteGeneMetaMutationsSigma.value;
        if (deleteGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * deleteGeneSigma)); };
            mutateFloat(genome->mutationRates.deleteGeneMutation.geneProbability);
        }

        float swapGeneSigma = cudaSimulationParameters.swapGeneMetaMutationsSigma.value;
        if (swapGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * swapGeneSigma)); };
            mutateFloat(genome->mutationRates.swapGeneMutation.geneProbability);
        }

        float copyNodeSectionSigma = cudaSimulationParameters.copyNodeSectionMetaMutationsSigma.value;
        if (copyNodeSectionSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * copyNodeSectionSigma)); };
            mutateFloat(genome->mutationRates.copyNodeSectionMutation.geneProbability);
        }

        float moveNodeSectionSigma = cudaSimulationParameters.moveNodeSectionMetaMutationsSigma.value;
        if (moveNodeSectionSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * moveNodeSectionSigma)); };
            mutateFloat(genome->mutationRates.moveNodeSectionMutation.geneProbability);
        }

        float rollOutGeneSigma = cudaSimulationParameters.rollOutGeneMetaMutationsSigma.value;
        if (rollOutGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * rollOutGeneSigma)); };
            mutateFloat(genome->mutationRates.rollOutGeneMutation.geneProbability);
        }

        float compactGeneSigma = cudaSimulationParameters.compactGeneMetaMutationsSigma.value;
        if (compactGeneSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * compactGeneSigma)); };
            mutateFloat(genome->mutationRates.compactGeneMutation.geneProbability);
        }

        float constructorSigma = cudaSimulationParameters.constructorMetaMutationsSigma.value;
        if (constructorSigma > 0) {
            auto mutateFloat = [&](float& val) { val = min(1.0f, max(0.0f, val + generateGaussian(data) * constructorSigma)); };
            for (int i = 0; i < 2; ++i) {
                mutateFloat(genome->mutationRates.constructorMutations[i].nodeProbability);
            }
        }
    }
}

__inline__ __device__ void MutationProcessor::updateAccumulatedMutationsAndLineageId(
    SimulationData& data,
    SimulationStatistics& statistics,
    Creature* creature,
    Genome* genome,
    float& accumulatedMutations)
{
    auto laneId = cg_mutation::this_thread_block().thread_rank();
    if (laneId == 0) {
        auto numberOfNodes = getNumberOfNodes(genome);
        auto denominator = numberOfNodes > 0 ? toFloat(numberOfNodes) : 1.0f;

        auto delta = accumulatedMutations / denominator;
        creature->accumulatedMutations += delta;
        creature->accumulatedMutationsInLineage += delta;
        if (delta > 0) {
            statistics.addMutations(creature->lineageId, creature->genomeColorBitset, delta);
        }
        if (creature->accumulatedMutationsInLineage > cudaSimulationParameters.newLineageThreshold.value) {
            creature->lineageId = data.primaryNumberGen.createLineageId();
            creature->accumulatedMutationsInLineage = 0;
        }
    }
}

__inline__ __device__ float MutationProcessor::generateGaussian(SimulationData& data)
{
    // Box-Muller transform for Gaussian random
    float u1 = max(1.0e-7f, data.primaryNumberGen.random());
    float u2 = data.primaryNumberGen.random();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * Const::PI * u2);
}

__inline__ __device__ bool MutationProcessor::isRandomEvent(SimulationData& data, float probability)
{
    if (probability > 0.001f) {
        return data.primaryNumberGen.random() < probability;
    } else {
        return data.primaryNumberGen.random() < probability * 1000 && data.secondaryNumberGen.random() < 0.001f;
    }
}

__inline__ __device__ int MutationProcessor::getNumberOfNodes(Genome* genome)
{
    auto totalNodes = 0;
    for (int geneIndex = 0; geneIndex < genome->numGenes; ++geneIndex) {
        totalNodes += genome->genes[geneIndex].numNodes;
    }
    return totalNodes;
}
