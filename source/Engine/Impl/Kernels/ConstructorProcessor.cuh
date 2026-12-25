#pragma once

#include <Data/CellTypeConstants.h>
#include <Data/ShapeGenerator.h>

#include "CellProcessor.cuh"
#include "GeneGraphProcessor.cuh"
#include "MutationProcessor.cuh"
#include "RawEnergyHelper.cuh"
#include "SpawningPointProcessor.cuh"

class ConstructorProcessor
{
public:
    // The steps are distributed among two kernels in browsers because they need long to compile them in a single one
    enum class ConstructionStep
    {
        All,
        StartBranches,
        ContinueBranches
    };

    __inline__ __device__ static void processSpawnedSeeds(SimulationData& data);
    __inline__ __device__ static void checkReadyAndMutate(SimulationData& data, SimulationStatistics& statistics, bool isPreview);
    __inline__ __device__ static void adoptMutatedGenome(SimulationData& data, Creature* creature, Genome* mutatedGenome);
    template <ConstructionStep Step = ConstructionStep::All>
    __inline__ __device__ static void construct(SimulationData& data, SimulationStatistics& statistics, bool isPreview);
    __inline__ __device__ static void countConstructorsNeedingEnergy(SimulationData& data);
    __inline__ __device__ static void provideExternalEnergy(SimulationData& data);

private:
    struct ConstructionData
    {
        // Creature and genome data
        Creature* creature;
        Gene* gene;
        Node* node;
        bool isSeparation;

        // Construction position
        uint16_t currentNodeIndex;
        uint32_t currentConcatenation;
        uint8_t currentBranch;
        bool isFirstNode;  // Also true for a node that restarts the construction
        bool isFirstNodeOfFirstConcatenation;
        bool isLastNode;  // Also true for the node before a restart of the construction
        bool isLastNodeOfConcatenation;
        bool isLastNodeOfLastConcatenation;
        bool hasInfiniteConcatenations;

        // Construction data
        Object* lastConstructionObject;
        ShapeGeneratorResult shapeResult;
        float neededUsableEnergy;
        float neededReservedEnergy;
    };
    __inline__ __device__ static void mutateCell(SimulationData& data, SimulationStatistics& statistics, Object* object, bool isPreview);
    template <ConstructionStep Step>
    __inline__ __device__ static void constructCell(SimulationData& data, SimulationStatistics& statistics, Object* object, bool isPreview);
    __inline__ __device__ static void mutateGenome(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static Creature* findOrCreateNewCreature(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static ConstructionData createConstructionData(Object* object);

    template <ConstructionStep Step>
    __inline__ __device__ static Object*
    tryConstructCell(SimulationData& data, SimulationStatistics& statistics, Object* hostObject, ConstructionData const& constructionData);

    __inline__ __device__ static Object*
    startConstructionOnNewBranch(SimulationData& data, SimulationStatistics& statistics, Object* hostObject, ConstructionData const& constructionData);
    __inline__ __device__ static Object*
    continueConstructionOnBranch(SimulationData& data, SimulationStatistics& statistics, Object* hostObject, ConstructionData const& constructionData);

    __inline__ __device__ static void getObjectsToConnect(
        Object* result[],
        int& numResultCells,
        SimulationData& data,
        Object* hostObject,
        float2 const& newObjectPos,
        ConstructionData const& constructionData);

    __inline__ __device__ static Object* constructCellIntern(
        SimulationData& data,
        SimulationStatistics& statistics,
        uint64_t& objectIndex,
        Object* hostObject,
        float2 newObjectPos,
        uint16_t constructionId,
        ConstructionData const& constructionData);

    __inline__ __device__ static float calcReservedEnergyToProvide(Constructor const& hostConstructor, Genome const& genome, Node const& node, int color);
    __inline__ __device__ static bool checkHostEnergyAndRequestExternalEnergyIfNeeded(SimulationData& data, Object* hostObject);
    __inline__ __device__ static bool checkAndReduceHostEnergy(SimulationData& data, Object* hostObject, ConstructionData const& constructionData);
    __inline__ __device__ static bool hasEnergyForConstructionOrRequestExternalEnergy(SimulationData& data, Object* hostObject, float requiredEnergy);
    __inline__ __device__ static float calcAvailableEnergyForConstruction(Object* hostObject);
    __inline__ __device__ static bool isExternalEnergyInflowAllowed(Object* hostObject);
    __inline__ __device__ static bool isSpawnedSeedWaitingForEnergy(Object* object);
    __inline__ __device__ static void requestExternalEnergyForSpawnedSeed(SimulationData& data, Object* seed);
    __inline__ __device__ static void
    activateNewObjectOnLastNodeOfConcatenation(Object* newObject, Object* hostObject, ConstructionData const& constructionData);
    __inline__ __device__ static void setHeadCellOnFirstNode(Object* newObject, Object* hostObject, ConstructionData const& constructionData);
    __inline__ __device__ static bool hasSpawnedSeedFailed(SimulationData& data, Object* object);
    __inline__ __device__ static void processSeparatingSeed(SimulationData& data, Object* object);
    __inline__ __device__ static void processBoundConstructor(SimulationData& data, Object* object);
    __inline__ __device__ static void returnEnergyToExternalPoolAndDie(SimulationData& data, Object* object);

    static auto constexpr SpawnedSeedMaxAgeFactor = 4;
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/
__inline__ __device__ void ConstructorProcessor::processSpawnedSeeds(SimulationData& data)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumOrigEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto object = data.entities.objects.at(i);
        if (object->type != ObjectType_Cell || !object->typeData.cell.constructorAvailable) {
            continue;
        }
        auto const& constructor = object->typeData.cell.constructor;
        if (constructor.diesAfterOffspring()) {
            processSeparatingSeed(data, object);
        }

        // processSeparatingSeed may have turned the seed into a bound constructor
        if (constructor.diesAfterOffspring() && hasSpawnedSeedFailed(data, object)) {
            returnEnergyToExternalPoolAndDie(data, object);
        } else if (constructor.isBoundToSpawningPoint()) {
            processBoundConstructor(data, object);
        }
    }
}

__inline__ __device__ void ConstructorProcessor::checkReadyAndMutate(SimulationData& data, SimulationStatistics& statistics, bool isPreview)
{
    // One thread block per constructor cell so that the whole block is available for genome mutation (see mutateCell).
    // The mutation requires NEURAL_NET_INPUTS threads, so the kernel is always launched with that block size.
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto const partition = calcBlockPartition(data.entities.objects.getNumOrigEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        auto object = data.entities.objects.at(i);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        if (!object->typeData.cell.constructorAvailable) {
            continue;
        }
        if (threadIdx.x == 0) {
            object->typeData.cell.constructor.energyNeeded = false;
            object->typeData.cell.constructor.readyToConstruct = false;
        }
        if (object->typeData.cell.cellState == CellState_InstantDying && object->typeData.cell.constructor.isSpawnedSeed()) {
            continue;
        }
        if (!CellProcessor::isCellReady(data, object)) {
            continue;
        }
        if (isSpawnedSeedWaitingForEnergy(object)) {
            if (threadIdx.x == 0) {
                requestExternalEnergyForSpawnedSeed(data, object);
            }
            continue;
        }
        mutateCell(data, statistics, object, isPreview);
    }
}

template <ConstructorProcessor::ConstructionStep Step>
__inline__ __device__ void ConstructorProcessor::construct(SimulationData& data, SimulationStatistics& statistics, bool isPreview)
{
    if (threadIdx.x != 0) {
        return;
    }

    auto const partition = calcBlockPartition(data.entities.objects.getNumOrigEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        auto object = data.entities.objects.at(i);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto const& cell = object->typeData.cell;
        if (!cell.constructorAvailable || !cell.constructor.readyToConstruct) {
            continue;
        }
        constructCell<Step>(data, statistics, object, isPreview);
    }
}

__inline__ __device__ void ConstructorProcessor::countConstructorsNeedingEnergy(SimulationData& data)
{
    __shared__ uint32_t sharedNumConstructorsNeedingEnergyByColor[MAX_COLORS];
    __shared__ uint32_t sharedNumSpawnedSeedsNeedingEnergyByColor[MAX_COLORS];
    for (int color = threadIdx.x; color < MAX_COLORS; color += blockDim.x) {
        sharedNumConstructorsNeedingEnergyByColor[color] = 0;
        sharedNumSpawnedSeedsNeedingEnergyByColor[color] = 0;
    }
    __syncthreads();

    uint32_t numConstructorsNeedingEnergyByColor[MAX_COLORS];
    uint32_t numSpawnedSeedsNeedingEnergyByColor[MAX_COLORS];
    for (int color = 0; color < MAX_COLORS; ++color) {
        numConstructorsNeedingEnergyByColor[color] = 0;
        numSpawnedSeedsNeedingEnergyByColor[color] = 0;
    }

    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumOrigEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto object = data.entities.objects.at(i);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto const& cell = object->typeData.cell;
        if (cell.constructorAvailable && cell.constructor.energyNeeded) {
            if (cell.constructor.isSpawnedSeed()) {
                ++numSpawnedSeedsNeedingEnergyByColor[SpawningPointProcessor::getInflowColor(data, object)];
            } else {
                ++numConstructorsNeedingEnergyByColor[object->color];
            }
        }
    }

    for (int color = 0; color < MAX_COLORS; ++color) {
        if (numConstructorsNeedingEnergyByColor[color] > 0) {
            atomicAdd_block(&sharedNumConstructorsNeedingEnergyByColor[color], numConstructorsNeedingEnergyByColor[color]);
        }
        if (numSpawnedSeedsNeedingEnergyByColor[color] > 0) {
            atomicAdd_block(&sharedNumSpawnedSeedsNeedingEnergyByColor[color], numSpawnedSeedsNeedingEnergyByColor[color]);
        }
    }
    __syncthreads();

    for (int color = threadIdx.x; color < MAX_COLORS; color += blockDim.x) {
        if (sharedNumConstructorsNeedingEnergyByColor[color] > 0) {
            atomicAdd(&data.numConstructorsNeedingEnergyByColor[color], sharedNumConstructorsNeedingEnergyByColor[color]);
        }
        if (sharedNumSpawnedSeedsNeedingEnergyByColor[color] > 0) {
            atomicAdd(&data.numSpawnedSeedsNeedingEnergyByColor[color], sharedNumSpawnedSeedsNeedingEnergyByColor[color]);
        }
    }
}

__inline__ __device__ void ConstructorProcessor::provideExternalEnergy(SimulationData& data)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumOrigEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto object = data.entities.objects.at(i);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto& cell = object->typeData.cell;
        if (cell.constructorAvailable && cell.constructor.energyNeeded) {
            cell.constructor.reservedEnergy += cell.constructor.isSpawnedSeed()
                ? data.externalEnergyInflowPerSpawnedSeedByColor[SpawningPointProcessor::getInflowColor(data, object)]
                : data.externalEnergyInflowPerConstructorByColor[object->color];
        }
    }
}

__inline__ __device__ void ConstructorProcessor::mutateCell(SimulationData& data, SimulationStatistics& statistics, Object* object, bool isPreview)
{
    auto& constructor = object->typeData.cell.constructor;

    __syncthreads();

    __shared__ bool readyToConstruct;
    if (threadIdx.x == 0) {
        auto* genome = constructor.offspring != nullptr ? constructor.offspring->genome : object->typeData.cell.creature->genome;
        readyToConstruct = NeuronProcessor::isAutoOrManuallyTriggered(data, object, constructor.autoTriggerInterval, isPreview);
        if (readyToConstruct) {
            readyToConstruct = !ConstructorHelper::isFinished(object, *genome);
        }
        if (readyToConstruct) {
            readyToConstruct = checkHostEnergyAndRequestExternalEnergyIfNeeded(data, object);
        }
        constructor.readyToConstruct = readyToConstruct;
    }
    __syncthreads();
    if (!readyToConstruct) {
        return;
    }

    // Important: mutate the host genome before it is cloned for the offspring.
    mutateGenome(data, statistics, object);
}

template <ConstructorProcessor::ConstructionStep Step>
__inline__ __device__ void ConstructorProcessor::constructCell(SimulationData& data, SimulationStatistics& statistics, Object* object, bool isPreview)
{
    auto& constructor = object->typeData.cell.constructor;

    if constexpr (Step != ConstructionStep::ContinueBranches) {
        constructor.offspring = findOrCreateNewCreature(data, statistics, object);
    }

    // Check again after cloning the creature, because the offspring genome may diverge from the host genome.
    if (ConstructorHelper::isFinished(object, *constructor.offspring->genome)) {
        return;
    }

    auto constructionData = createConstructionData(object);
    if constexpr (Step == ConstructionStep::StartBranches) {
        if (!constructionData.isFirstNodeOfFirstConcatenation) {
            return;
        }
        constructor.readyToConstruct = false;
    }
    if (tryConstructCell<Step>(data, statistics, object, constructionData)) {
        object->typeData.cell.neuralActivity.signals[Channels::ConstructorSuccess] = 1;  // Successful

        alienAtomicAdd32(&constructionData.creature->numCells, static_cast<uint32_t>(1));
        if (ConstructorHelper::createsNewCreature(constructor)) {
            constructionData.creature->creatureState = CreatureState_HostConfirmed;
        }
        if (constructionData.isLastNodeOfLastConcatenation) {
            if (ConstructorHelper::createsNewCreature(constructor)) {
                ++constructor.currentOffspring;
                if (constructor.provideEnergy == ProvideEnergy_Free) {
                    constructor.provideEnergy = ProvideEnergy_CellOnly;
                }
                constructor.offspring = nullptr;
                if (constructor.diesAfterOffspring()) {
                    returnEnergyToExternalPoolAndDie(data, object);
                }

                // HACK for preview mode: Do not construct more than one offspring + move seed away
                if (isPreview) {
                    object->pos.y += toFloat(PREVIEW_HEIGHT / 3);
                }
            }
        }
    } else {
        object->typeData.cell.neuralActivity.signals[Channels::ConstructorSuccess] = 0;  // Failed
    }
}

__inline__ __device__ void ConstructorProcessor::mutateGenome(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& cell = object->typeData.cell;
    auto& constructor = cell.constructor;

    __shared__ Genome* clonedGenome;
    if (threadIdx.x == 0) {
        clonedGenome = nullptr;
        if (ConstructorHelper::createsNewCreature(constructor)) {
            auto& creature = cell.creature;
            int origMutationState = atomicExch(&creature->mutationState, MutationState_Mutated);
            if (origMutationState == MutationState_NotMutated) {
                EntityFactory factory;
                factory.init(&data);
                clonedGenome = factory.cloneGenome(creature->genome);
            }
        }
    }
    __syncthreads();

    if (clonedGenome != nullptr) {
#ifdef USE_WEBGPU
        data.genomeMutations.tryAddEntry({cell.creature, clonedGenome, 0.0f});
#else
        MutationProcessor::applyMutations(data, statistics, cell.creature, clonedGenome);
        if (threadIdx.x == 0) {
            adoptMutatedGenome(data, cell.creature, clonedGenome);
        }
#endif
    }
    __syncthreads();
}

__inline__ __device__ void ConstructorProcessor::adoptMutatedGenome(SimulationData& data, Creature* creature, Genome* mutatedGenome)
{
    creature->genome = mutatedGenome;
    creature->updateGenomeColorBitset();
    data.mutatedGenomes.tryAddEntry(mutatedGenome);
}

__inline__ __device__ Creature* ConstructorProcessor::findOrCreateNewCreature(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& constructor = object->typeData.cell.constructor;

    auto lastConstructionCell = ConstructorHelper::getLastConstructedCell(object);

    if (constructor.offspring != nullptr && (lastConstructionCell || constructor.offspring->numCells == 0)) {
        return constructor.offspring;
    }

    // No separation for non-root genes => same creature
    auto& genome = object->typeData.cell.creature->genome;
    if (constructor.geneIndex < genome->numGenes) {
        if (!ConstructorHelper::createsNewCreature(constructor)) {
            return object->typeData.cell.creature;
        }
    }

    // Current branch under construction => use creature reference from there
    if (lastConstructionCell) {
        return lastConstructionCell->typeData.cell.creature;
    }

    // Nothing found => clone creature
    EntityFactory factory;
    factory.init(&data);
    auto result = factory.cloneCreature(object->typeData.cell.creature);
    result->numCells = 0;
    statistics.incCreatedCreature(result->lineageId, result->genomeColorBitset);

    return result;
}

__inline__ __device__ ConstructorProcessor::ConstructionData ConstructorProcessor::createConstructionData(Object* object)
{
    auto& constructor = object->typeData.cell.constructor;
    auto& genome = constructor.offspring->genome;

    ConstructionData result;
    ConstructorHelper::getConstructorIndices(result.currentNodeIndex, result.currentConcatenation, result.currentBranch, object, *genome);
    result.creature = constructor.offspring;
    result.gene = ConstructorHelper::getCurrentGene(constructor, *genome);
    result.node = &result.gene->nodes[result.currentNodeIndex];
    result.isSeparation = constructor.separation;

    // A node that restarts the construction is built like the first node of a further concatenation and the node before it like a last node
    // except for the activation, which waits until the concatenation is finished
    auto isFirstNodeOfGene = result.currentNodeIndex == 0;
    auto isLastNodeOfGene = result.currentNodeIndex == result.gene->numNodes - 1;
    result.isFirstNode = isFirstNodeOfGene || result.node->restartConstruction;
    result.isLastNode = isLastNodeOfGene || result.gene->nodes[result.currentNodeIndex + 1].restartConstruction;
    result.isLastNodeOfConcatenation = isLastNodeOfGene;
    result.isFirstNodeOfFirstConcatenation = isFirstNodeOfGene && result.currentConcatenation == 0;
    result.isLastNodeOfLastConcatenation = isLastNodeOfGene && result.currentConcatenation == constructor.numConcatenations - 1;
    result.hasInfiniteConcatenations = ConstructorHelper::hasInfiniteConcatenations(constructor);
    result.lastConstructionObject = ConstructorHelper::getLastConstructedCell(object);
    result.neededUsableEnergy = cudaSimulationParameters.normalCellEnergy.value[object->color];
    result.neededReservedEnergy = calcReservedEnergyToProvide(constructor, *genome, *result.node, object->color);

    auto restartNodeIndex = result.currentNodeIndex;
    while (restartNodeIndex > 0 && !result.gene->nodes[restartNodeIndex].restartConstruction) {
        --restartNodeIndex;
    }
    ShapeGenerator shapeGenerator(restartNodeIndex);
    auto shape = result.gene->shape;
    for (int i = restartNodeIndex; i <= result.currentNodeIndex; ++i) {
        auto generationResult = shapeGenerator.generateNextConstructionData(shape, result.gene->nodes[i].restartConstruction);
        if (i == result.currentNodeIndex) {
            result.shapeResult = generationResult;
        }
    }

    if (result.isFirstNodeOfFirstConcatenation) {
        result.shapeResult.angle = result.currentBranch == 0 ? constructor.constructionAngle : 0;
    } else if (result.isFirstNode || result.isLastNode) {
        result.shapeResult.angle = result.node->referenceAngle;
    }

    if (result.isFirstNode && result.isLastNode) {
        result.shapeResult.numAdditionalConnections = 0;
    }

    return result;
}

template <ConstructorProcessor::ConstructionStep Step>
__inline__ __device__ Object*
ConstructorProcessor::tryConstructCell(SimulationData& data, SimulationStatistics& statistics, Object* hostObject, ConstructionData const& constructionData)
{
    if (!hostObject->tryLock()) {
        return nullptr;
    }
    if (Step == ConstructionStep::StartBranches || (Step == ConstructionStep::All && constructionData.isFirstNodeOfFirstConcatenation)) {
        auto newObject = startConstructionOnNewBranch(data, statistics, hostObject, constructionData);

        hostObject->releaseLock();
        return newObject;
    } else {
        if (!constructionData.lastConstructionObject->tryLock()) {
            hostObject->releaseLock();
            return nullptr;
        }
        auto newObject = continueConstructionOnBranch(data, statistics, hostObject, constructionData);

        constructionData.lastConstructionObject->releaseLock();
        hostObject->releaseLock();
        return newObject;
    }
}

__inline__ __device__ Object* ConstructorProcessor::startConstructionOnNewBranch(
    SimulationData& data,
    SimulationStatistics& statistics,
    Object* hostObject,
    ConstructionData const& constructionData)
{
    if (hostObject->numConnections == MAX_OBJECT_CONNECTIONS) {
        return nullptr;
    }
    auto anglesForNewConnection = ObjectConnectionProcessor::calcLargestGapReferenceAndActualAngle(data, hostObject, constructionData.shapeResult.angle);

    // Only the repulsion keeps a separated cell apart from its host, so it starts where the repulsion is weak
    auto separation = constructionData.isSeparation && constructionData.isLastNodeOfLastConcatenation;
    auto newObjectDistance = separation ? cudaSimulationParameters.smoothingLength.value * Const::SeparatedCellDistance : 0.5f;

    auto newObjectDirection = Math::unitVectorOfAngle(anglesForNewConnection.actualAngle);
    float2 newObjectPos = hostObject->pos + newObjectDirection * newObjectDistance;

    if (ObjectConnectionProcessor::existCrossingConnections(
            data, hostObject->pos, newObjectPos, cudaSimulationParameters.constructorConnectingCellDistance.value[hostObject->color], hostObject->detached())) {
        return nullptr;
    }

    if (!checkAndReduceHostEnergy(data, hostObject, constructionData)) {
        return nullptr;
    }

    // For bending muscle cells: Reset front angle and restore initial angle
    for (int i = 0; i < hostObject->numConnections; ++i) {
        auto const& connectedObject = hostObject->connections[i].object;
        if (connectedObject->type != ObjectType_Cell) {
            continue;
        }
        if (connectedObject->typeData.cell.cellType == CellType_Muscle && connectedObject->typeData.cell.cellTypeData.muscle.isBendingMuscle()) {
            connectedObject->typeData.cell.frontAngle = VALUE_NOT_SET_FLOAT;

            // Only muscle cells pivoting on hostObject distort its angles
            if (connectedObject->connections[0].object == hostObject) {
                MuscleProcessor::restoreInitialAngleFromPrevious(connectedObject);

                // Update newObject position and direction for corrected angle
                anglesForNewConnection = ObjectConnectionProcessor::calcLargestGapReferenceAndActualAngle(data, hostObject, constructionData.shapeResult.angle);
                newObjectDirection = Math::unitVectorOfAngle(anglesForNewConnection.actualAngle);
                newObjectPos = hostObject->pos + newObjectDirection * newObjectDistance;
            }
        }
    }

    auto constructionId = static_cast<uint16_t>(alienAtomicAdd32(&constructionData.creature->nextConstructionId, static_cast<uint32_t>(1)));

    uint64_t cellPointerIndex;
    Object* newObject = constructCellIntern(data, statistics, cellPointerIndex, hostObject, newObjectPos, constructionId, constructionData);

    if (!newObject->tryLock()) {
        return nullptr;
    }

    if (!separation) {
        auto distance = constructionData.gene->connectionDistance;
        if (!ObjectConnectionProcessor::tryAddConnectionWithRelAngle(data, hostObject, newObject, distance, anglesForNewConnection.referenceAngle)) {
            ObjectConnectionProcessor::scheduleDeleteObject(data, cellPointerIndex);
        }
    }

    setHeadCellOnFirstNode(newObject, hostObject, constructionData);
    activateNewObjectOnLastNodeOfConcatenation(newObject, hostObject, constructionData);

    newObject->releaseLock();
    return newObject;
}

__inline__ __device__ Object* ConstructorProcessor::continueConstructionOnBranch(
    SimulationData& data,
    SimulationStatistics& statistics,
    Object* hostObject,
    ConstructionData const& constructionData)
{
    auto const& lastObject = constructionData.lastConstructionObject;
    auto posDelta = data.world.getCorrectedDirection(lastObject->pos - hostObject->pos) / 2;

    auto desiredDistance = constructionData.gene->connectionDistance;
    //if (Math::length(posDelta) <= cudaSimulationParameters.minObjectDistance.value
    //    || desiredDistance < cudaSimulationParameters.minObjectDistance.value) {
    //    return nullptr;
    //}

    auto newObjectPos = hostObject->pos + posDelta;

    Object* objectsToConnect[3] = {};
    int numObjectsToConnect;
    getObjectsToConnect(objectsToConnect, numObjectsToConnect, data, hostObject, newObjectPos, constructionData);

    if (numObjectsToConnect < constructionData.shapeResult.numAdditionalConnections) {
        return nullptr;
    }

    if (!checkAndReduceHostEnergy(data, hostObject, constructionData)) {
        return nullptr;
    }

    // For bending muscle cells: Reset front angle and restore initial angle
    if (lastObject->typeData.cell.cellType == CellType_Muscle && lastObject->typeData.cell.cellTypeData.muscle.isBendingMuscle()) {
        lastObject->typeData.cell.frontAngle = VALUE_NOT_SET_FLOAT;
        // If hostObject is the pivot object of lastObject => restore initial angle on lastObject
        if (lastObject->connections[0].object == hostObject) {
            MuscleProcessor::restoreInitialAngleFromPrevious(lastObject);
        }
    }
    if (hostObject->typeData.cell.cellType == CellType_Muscle && hostObject->typeData.cell.cellTypeData.muscle.isBendingMuscle()) {
        hostObject->typeData.cell.frontAngle = VALUE_NOT_SET_FLOAT;
        // If lastObject is also pivot object of hostObject => also restore initial angle on hostObject
        if (hostObject->connections[0].object == lastObject) {
            MuscleProcessor::restoreInitialAngleFromPrevious(hostObject);
        }
    }

    uint64_t cellPointerIndex;
    Object* newObject =
        constructCellIntern(data, statistics, cellPointerIndex, hostObject, newObjectPos, lastObject->typeData.cell.constructionId, constructionData);

    if (!newObject->tryLock()) {
        return nullptr;
    }
    if (constructionData.lastConstructionObject->typeData.cell.cellState == CellState_Dying) {
        newObject->typeData.cell.cellState = CellState_Dying;
    }

    auto lastToHostConnectionIndex = constructionData.lastConstructionObject->getConnectionIndex(
        hostObject);  // lastToHostConnectionIndex is usually 0 if construction has proceeded as planned so far
    auto origAngleFromPreviousOnLastConstructedCell = constructionData.lastConstructionObject->connections[lastToHostConnectionIndex].angleFromPrevious;

    // Move connection between lastConstructionCell and hostObject to a connection between lastConstructionCell and newObject
    auto separation = constructionData.isSeparation && constructionData.isLastNodeOfLastConcatenation;
    if (!separation) {
        newObject->numConnections = 2;

        // Connection between lastObject and newObject
        {
            auto& connection = lastObject->connections[lastToHostConnectionIndex];
            connection.object = newObject;
            connection.distance = desiredDistance;
        }
        {
            auto& connection = newObject->connections[1];
            connection.object = lastObject;
            connection.distance = desiredDistance;
            connection.angleFromPrevious = 180.0f - constructionData.shapeResult.angle;
        }

        // Connection between newObject and hostObject
        {
            auto& connection = newObject->connections[0];
            connection.object = hostObject;
            connection.distance = min(1.0f, desiredDistance);
            connection.angleFromPrevious = 180.0f + constructionData.shapeResult.angle;
        }
        {
            auto index = hostObject->getConnectionIndex(lastObject);
            auto& connection = hostObject->connections[index];
            connection.object = newObject;
            connection.distance = min(1.0f, desiredDistance);
        }
    } else {
        newObject->numConnections = 1;

        // Connection between lastObject and newObject
        {
            auto& connection = lastObject->connections[lastToHostConnectionIndex];
            connection.object = newObject;
            connection.distance = desiredDistance;
            connection.angleFromPrevious = origAngleFromPreviousOnLastConstructedCell;
        }
        {
            auto& connection = newObject->connections[0];
            connection.object = lastObject;
            connection.distance = desiredDistance;
            connection.angleFromPrevious = 360.0f;
            ObjectConnectionProcessor::deleteConnectionOneWay(hostObject, lastObject);
        }
    }

    // Connect to surrounding cells if possible
    int numConnectedObjects = 0;
    for (int i = 0; i < numObjectsToConnect; ++i) {
        Object* otherObject = objectsToConnect[i];

        if (otherObject->tryLock()) {
            if (newObject->numConnections < MAX_OBJECT_CONNECTIONS && otherObject->numConnections < MAX_OBJECT_CONNECTIONS) {
                auto requiredAngle1 = constructionData.shapeResult.requiredNodeAngle1[i] - constructionData.shapeResult.angle;
                // requiredAngle is given from connection to hostCell
                // in the separating case, this connection is lost
                if (separation) {
                    requiredAngle1 += 180.0f + constructionData.shapeResult.angle;
                }
                auto requiredAngle2 = constructionData.shapeResult.requiredNodeAngle2[i];
                if (ObjectConnectionProcessor::tryAddConnectionWithAbsAngle(data, newObject, otherObject, desiredDistance, requiredAngle1, requiredAngle2)) {
                    ++numConnectedObjects;
                }
            }
            otherObject->releaseLock();
        }
        if (numConnectedObjects == constructionData.shapeResult.numAdditionalConnections) {
            break;
        }
    }

    setHeadCellOnFirstNode(newObject, hostObject, constructionData);
    activateNewObjectOnLastNodeOfConcatenation(newObject, hostObject, constructionData);

    newObject->releaseLock();
    return newObject;
}

__inline__ __device__ void ConstructorProcessor::getObjectsToConnect(
    Object* result[],
    int& numResultCells,
    SimulationData& data,
    Object* hostObject,
    float2 const& newObjectPos,
    ConstructionData const& constructionData)
{
    numResultCells = 0;
    if (constructionData.shapeResult.numAdditionalConnections == 0) {
        return;
    }

    for (int i = 0; i < constructionData.shapeResult.numAdditionalConnections; ++i) {
        result[i] = nullptr;
    }

    auto constructionId = constructionData.lastConstructionObject->typeData.cell.constructionId;
    data.objectGrid.executeForEach(newObjectPos, SimulationParameters::attackerCreatureSensorRange, hostObject->detached(), [&](auto const& otherObject) {
        if (numResultCells == constructionData.shapeResult.numAdditionalConnections) {
            return;
        }
        if (otherObject->type != ObjectType_Cell) {
            return;
        }
        if (otherObject == hostObject || (otherObject->typeData.cell.cellState != CellState_UnderConstruction && otherObject->typeData.cell.activationTime == 0)
            || otherObject->typeData.cell.creature != constructionData.creature || otherObject->typeData.cell.constructionId != constructionId) {
            return;
        }
        for (int i = 0; i < constructionData.shapeResult.numAdditionalConnections; ++i) {
            if (result[i] == nullptr && otherObject->typeData.cell.nodeIndex == constructionData.shapeResult.requiredNodeId[i]
                && otherObject->typeData.cell.concatenationIndex == constructionData.currentConcatenation) {
                result[i] = otherObject;
                ++numResultCells;
                return;
            }
        }
    });
}

__inline__ __device__ Object* ConstructorProcessor::constructCellIntern(
    SimulationData& data,
    SimulationStatistics& statistics,
    uint64_t& objectIndex,
    Object* hostObject,
    float2 posOfNewObject,
    uint16_t constructionId,
    ConstructionData const& constructionData)
{
    auto& constructor = hostObject->typeData.cell.constructor;

    data.world.correctPosition(posOfNewObject);

    EntityFactory factory;
    factory.init(&data);
    Object* result = factory.createCellFromNode(
        objectIndex,
        constructionData.creature,
        constructor.geneIndex,
        constructionData.currentNodeIndex,
        constructionData.gene->homogeneousCellType,
        constructionData.currentConcatenation,
        constructionData.currentBranch,
        constructionId,
        posOfNewObject,
        hostObject->vel,
        constructionData.neededUsableEnergy,
        constructionData.neededReservedEnergy);
    result->typeData.cell.headUpdateId = constructionData.creature->headUpdateId;

    constructor.lastConstructedCellId = result->id;

    // Inherit free energy provision from parent in case that offspring constructs a non-separating gene or provides energy transitively.
    // Constructors of the root gene are excluded, otherwise free energy would propagate endlessly through replication.
    if (constructor.provideEnergy == ProvideEnergy_Free && result->typeData.cell.constructorAvailable) {
        auto const& offspringConstructor = result->typeData.cell.constructor;
        auto const& offspringGenome = constructionData.creature->genome;
        if (offspringConstructor.geneIndex != 0 && offspringConstructor.geneIndex < offspringGenome->numGenes) {
            if (!offspringConstructor.separation || offspringConstructor.provideEnergy == ProvideEnergy_TransitiveCells) {
                result->typeData.cell.constructor.provideEnergy = ProvideEnergy_Free;
            }
        }
    }

    return result;
}

__inline__ __device__ float
ConstructorProcessor::calcReservedEnergyToProvide(Constructor const& hostConstructor, Genome const& genome, Node const& node, int color)
{
    if (hostConstructor.provideEnergy != ProvideEnergy_TransitiveCells || !node.constructorAvailable) {
        return 0.0f;
    }
    auto const& nodeConstructor = node.constructor;
    if (nodeConstructor.geneIndex == 0 || nodeConstructor.geneIndex >= genome.numGenes) {
        return 0.0f;
    }
    auto numCells = ConstructorHelper::calcNumCellsToSupply(nodeConstructor, genome.genes[nodeConstructor.geneIndex]);
    return static_cast<float>(numCells) * cudaSimulationParameters.normalCellEnergy.value[color];
}

__inline__ __device__ bool ConstructorProcessor::checkHostEnergyAndRequestExternalEnergyIfNeeded(SimulationData& data, Object* hostObject)
{
    auto& hostCell = hostObject->typeData.cell;
    auto& constructor = hostCell.constructor;
    if (constructor.provideEnergy == ProvideEnergy_Free) {
        return true;
    }

    // Energy required to construct the next cell, derived from the host's own genome (mutation happens afterwards)
    auto const& genome = hostCell.creature->genome;

    auto requiredEnergy = cudaSimulationParameters.normalCellEnergy.value[hostObject->color];
    if (constructor.geneIndex < genome->numGenes) {
        uint16_t currentNodeIndex;
        uint32_t currentConcatenation;
        uint8_t currentBranch;
        ConstructorHelper::getConstructorIndices(currentNodeIndex, currentConcatenation, currentBranch, hostObject, *genome);
        auto gene = ConstructorHelper::getCurrentGene(constructor, *genome);
        if (currentNodeIndex < gene->numNodes) {
            auto node = &gene->nodes[currentNodeIndex];
            requiredEnergy += calcReservedEnergyToProvide(constructor, *genome, *node, hostObject->color);
        }
    }

    return hasEnergyForConstructionOrRequestExternalEnergy(data, hostObject, requiredEnergy);
}

__inline__ __device__ bool ConstructorProcessor::checkAndReduceHostEnergy(SimulationData& data, Object* hostObject, ConstructionData const& constructionData)
{
    auto& hostCell = hostObject->typeData.cell;
    auto& constructor = hostCell.constructor;
    if (constructor.provideEnergy == ProvideEnergy_Free) {
        return true;
    }

    // Energy actually required for the node being constructed (derived from the offspring genome via constructionData). The early gate only
    // estimates this from the host genome, which may diverge from the offspring genome during ongoing construction, so re-check here.
    auto requiredEnergy = constructionData.neededUsableEnergy + constructionData.neededReservedEnergy;
    if (!hasEnergyForConstructionOrRequestExternalEnergy(data, hostObject, requiredEnergy)) {
        return false;
    }

    // Reduce reserved energy
    auto energyNeededFromReserved = min(constructor.reservedEnergy, requiredEnergy);
    constructor.reservedEnergy -= energyNeededFromReserved;
    requiredEnergy -= energyNeededFromReserved;

    // Reduce usable energy
    hostCell.usableEnergy -= requiredEnergy;
    DEVICE_CHECK(hostCell.usableEnergy >= 0.0f);
    return true;
}

__inline__ __device__ bool ConstructorProcessor::hasEnergyForConstructionOrRequestExternalEnergy(SimulationData& data, Object* hostObject, float requiredEnergy)
{
    auto& constructor = hostObject->typeData.cell.constructor;
    auto availableEnergyForConstruction = calcAvailableEnergyForConstruction(hostObject);
    if (availableEnergyForConstruction < requiredEnergy) {
        if (constructor.isSpawnedSeed()) {
            requestExternalEnergyForSpawnedSeed(data, hostObject);
            return false;
        }

        // ... if not = > requesting external energy if possible
        if (isExternalEnergyInflowAllowed(hostObject)) {
            auto thresholdEnergy = requiredEnergy * cudaSimulationParameters.externalEnergyInflowThresholdFactor.value[hostObject->color];
            if (availableEnergyForConstruction >= thresholdEnergy) {
                constructor.energyNeeded = true;
            }
        }
        return false;
    }
    return true;
}

__inline__ __device__ float ConstructorProcessor::calcAvailableEnergyForConstruction(Object* hostObject)
{
    auto const& hostCell = hostObject->typeData.cell;
    auto normalCellEnergy = cudaSimulationParameters.normalCellEnergy.value[hostObject->color];

    // The reserve is earmarked for the construction, so a host slightly below normal energy must not block it
    return hostCell.constructor.reservedEnergy + max(0.0f, hostCell.usableEnergy - normalCellEnergy);
}

__inline__ __device__ bool ConstructorProcessor::isExternalEnergyInflowAllowed(Object* hostObject)
{
    auto& hostCell = hostObject->typeData.cell;
    auto& constructor = hostCell.constructor;
    if (cudaSimulationParameters.externalEnergyInflowForConstructor.value[hostObject->color] <= 0) {
        return false;
    }
    if (cudaSimulationParameters.externalEnergyInflowOnlyForFirstOffspring.value[hostObject->color] && ConstructorHelper::createsNewCreature(constructor)) {
        if (constructor.currentOffspring > 0) {
            return false;
        }

        // A creature may build several offspring at the same time, so the inflow is claimed by whichever constructor requests it first.
        auto claimingCellId = alienAtomicCAS64(&hostCell.creature->externalEnergyInflowCellId, static_cast<uint64_t>(VALUE_NOT_SET_UINT64), hostObject->id);
        if (claimingCellId != VALUE_NOT_SET_UINT64 && claimingCellId != hostObject->id) {
            return false;
        }
    }
    return true;
}

// A separating seed starts building only when it holds the energy for its whole creature, so that the creature is always completed
__inline__ __device__ bool ConstructorProcessor::isSpawnedSeedWaitingForEnergy(Object* object)
{
    auto const& constructor = object->typeData.cell.constructor;
    if (!constructor.diesAfterOffspring() || constructor.lastConstructedCellId != VALUE_NOT_SET_UINT64) {
        return false;
    }
    return calcAvailableEnergyForConstruction(object) < SpawningPointProcessor::calcEnergyForSpawnedCreature(object);
}

__inline__ __device__ void ConstructorProcessor::requestExternalEnergyForSpawnedSeed(SimulationData& data, Object* seed)
{
    if (cudaSimulationParameters.externalEnergyInflowForSpawningPoints.value[SpawningPointProcessor::getInflowColor(data, seed)] > 0) {
        seed->typeData.cell.constructor.energyNeeded = true;
    }
}

__inline__ __device__ void
ConstructorProcessor::activateNewObjectOnLastNodeOfConcatenation(Object* newObject, Object* hostObject, ConstructionData const& constructionData)
{
    if (constructionData.isLastNodeOfConcatenation) {
        newObject->typeData.cell.cellState = CellState_BeingActivated;
    }
}

__inline__ __device__ void ConstructorProcessor::setHeadCellOnFirstNode(Object* newObject, Object* hostObject, ConstructionData const& constructionData)
{
    auto const& constructor = hostObject->typeData.cell.constructor;

    // Head cell should be first (=> connections[0] points to nodeIndex=1 in each concatenation)
    if (constructionData.isFirstNode && ConstructorHelper::createsNewCreature(constructor)) {
        newObject->typeData.cell.headCell = true;
    }
}

__inline__ __device__ bool ConstructorProcessor::hasSpawnedSeedFailed(SimulationData& data, Object* object)
{
    auto& cell = object->typeData.cell;
    auto const& constructor = cell.constructor;
    if (ConstructorHelper::hasLostConstruction(object)) {
        return true;
    }

    // A seed that waits for the energy of its creature does not age, but gives up when its spawning point was removed
    if (isSpawnedSeedWaitingForEnergy(object)) {
        return SpawningPointProcessor::getSpawningPoint(data, object) == nullptr;
    }
    cell.age += TIMESTEPS_PER_CELL_FUNCTION;

    // With infinite concatenations, the seed builds until its creature gets separated
    if (ConstructorHelper::hasInfiniteConcatenations(constructor)) {
        return false;
    }
    auto const& genome = *cell.creature->genome;
    uint64_t numNodes = genome.numGenes > 0 ? genome.genes[0].numNodes : 0;
    uint64_t numConcatenations = max(1, constructor.numConcatenations);
    auto triggerInterval = max(constructor.autoTriggerInterval, static_cast<uint32_t>(TIMESTEPS_PER_CELL_FUNCTION));
    auto maxAge = (numNodes * numConcatenations + 1) * triggerInterval * SpawnedSeedMaxAgeFactor;
    return cell.age > maxAge;
}

__inline__ __device__ void ConstructorProcessor::processSeparatingSeed(SimulationData& data, Object* object)
{
    auto spawningPoint = SpawningPointProcessor::getSpawningPoint(data, object);
    if (spawningPoint == nullptr) {
        return;
    }

    // After separation was switched off, the seed continues as the bound constructor of its spawning point
    if (!spawningPoint->separation) {
        object->typeData.cell.constructor.separation = false;
        return;
    }
    SpawningPointProcessor::reportSeparatingSeed(spawningPoint);
    if (SpawningPointProcessor::isSeedAtSpawningPoint(data, spawningPoint, object)) {
        SpawningPointProcessor::moveSeedWithSpawningPoint(spawningPoint, object);
    }
}

__inline__ __device__ void ConstructorProcessor::processBoundConstructor(SimulationData& data, Object* object)
{
    auto spawningPoint = SpawningPointProcessor::tryClaimSpawningPoint(data, object);
    if (spawningPoint == nullptr) {
        returnEnergyToExternalPoolAndDie(data, object);
        return;
    }
    SpawningPointProcessor::moveSeedWithSpawningPoint(spawningPoint, object);
    auto& constructor = object->typeData.cell.constructor;
    constructor.autoTriggerInterval = spawningPoint->autoTriggerInterval;
    constructor.numConcatenations = spawningPoint->numConcatenations;
    if (ConstructorHelper::hasLostConstruction(object)) {
        SpawningPointProcessor::exchangeGenome(data, spawningPoint, object);
    }
}

__inline__ __device__ void ConstructorProcessor::returnEnergyToExternalPoolAndDie(SimulationData& data, Object* object)
{
    auto& cell = object->typeData.cell;
    if (*data.externalEnergy != Infinity<float>::value) {
        atomicAdd(data.externalEnergy, toDouble(cell.usableEnergy + cell.getRawEnergy() + cell.constructor.reservedEnergy));
    }
    cell.usableEnergy = 0;
    RawEnergyHelper::clear(cell);
    cell.constructor.reservedEnergy = 0;
    object->setStatic(false);
    cell.cellState = CellState_InstantDying;
}
