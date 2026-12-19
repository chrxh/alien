#pragma once

#include "ConstantMemory.cuh"
#include "Entities.cuh"

class ConstructorHelper
{
public:
    static uint64_t constexpr MaxNumCellsToSupply = 1000000;

    __inline__ __device__ static bool isFinished(Object* constructorCell, Genome const& genome);
    __inline__ __device__ static bool createsNewCreature(Constructor const& constructor);
    __inline__ __device__ static uint64_t calcNumCellsToSupply(ConstructorGenome const& constructor, Gene const& reachedGene);
    __inline__ __device__ static Gene* getCurrentGene(Constructor const& constructor, Genome const& genome);
    template <typename ConstructorType>
    __inline__ __device__ static bool hasInfiniteConcatenations(ConstructorType const& constructor);
    template <typename ConstructorType>
    __inline__ __device__ static uint64_t calcNumConcatenationsToSupply(ConstructorType const& constructor);
    __inline__ __device__ static void
    getConstructorIndices(uint16_t& currentNodeIndex, uint32_t& currentConcatenation, uint8_t& currentBranch, Object* constructorCell, Genome const& genome);
    __inline__ __device__ static Object* getLastConstructedCell(Object* constructorCell);
    __inline__ __device__ static bool hasLostConstruction(Object* constructorCell);
    __inline__ __device__ static void confirmOffspring(Object* constructorCell);
    __inline__ __device__ static void updateFullyGrown(Creature* creature);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/
__inline__ __device__ bool ConstructorHelper::isFinished(Object* constructorCell, Genome const& genome)
{
    if (genome.numGenes == 0) {
        return true;
    }

    auto& constructor = constructorCell->typeData.cell.constructor;
    if (constructor.geneIndex >= genome.numGenes) {
        return true;
    }

    uint16_t currentNodeIndex;
    uint32_t currentConcatenation;
    uint8_t currentBranch;
    ConstructorHelper::getConstructorIndices(currentNodeIndex, currentConcatenation, currentBranch, constructorCell, genome);

    auto const& gene = getCurrentGene(constructor, genome);
    if (currentNodeIndex >= gene->numNodes) {
        return true;
    }
    if (currentConcatenation >= constructor.numConcatenations) {
        return true;
    }
    if (constructor.separation) {
        return false;
    }
    return currentBranch >= constructor.numBranches;
}

__inline__ __device__ bool ConstructorHelper::createsNewCreature(Constructor const& constructor)
{
    return constructor.separation || constructor.geneIndex == 0;
}

// The flag stays set if the creature loses cells later
__inline__ __device__ void ConstructorHelper::updateFullyGrown(Creature* creature)
{
    auto const& genome = *creature->genome;
    if (!creature->fullyGrown && (genome.numGenes == 0 || creature->numCells >= genome.genes[0].bodyNumCells)) {
        creature->fullyGrown = true;
    }
}

__inline__ __device__ uint64_t ConstructorHelper::calcNumCellsToSupply(ConstructorGenome const& constructor, Gene const& reachedGene)
{
    uint64_t numCells =
        constructor.provideEnergy == ProvideEnergyGenome_TransitiveCells ? reachedGene.transitiveNumCells : static_cast<uint32_t>(reachedGene.numNodes);
    uint64_t numBranches = constructor.separation ? 1 : constructor.numBranches;
    return min(numCells * numBranches * calcNumConcatenationsToSupply(constructor), MaxNumCellsToSupply);
}

__inline__ __device__ Gene* ConstructorHelper::getCurrentGene(Constructor const& constructor, Genome const& genome)
{
    DEVICE_CHECK(constructor.geneIndex < genome.numGenes);
    return &genome.genes[constructor.geneIndex];
}

template <typename ConstructorType>
__inline__ __device__ bool ConstructorHelper::hasInfiniteConcatenations(ConstructorType const& constructor)
{
    return constructor.numConcatenations == 0x7fffffff;
}

template <typename ConstructorType>
__inline__ __device__ uint64_t ConstructorHelper::calcNumConcatenationsToSupply(ConstructorType const& constructor)
{
    return hasInfiniteConcatenations(constructor) ? 1 : max(1, constructor.numConcatenations);
}

__inline__ __device__ void ConstructorHelper::getConstructorIndices(
    uint16_t& currentNodeIndex,
    uint32_t& currentConcatenation,
    uint8_t& currentBranch,
    Object* constructorCell,
    Genome const& genome)
{
    auto lastConstructedCell = ConstructorHelper::getLastConstructedCell(constructorCell);
    if (lastConstructedCell) {
        currentNodeIndex = lastConstructedCell->typeData.cell.nodeIndex;
        currentConcatenation = lastConstructedCell->typeData.cell.concatenationIndex;
        currentBranch = lastConstructedCell->typeData.cell.branchIndex;

        auto& constructor = constructorCell->typeData.cell.constructor;
        auto const& gene = getCurrentGene(constructor, genome);
        ++currentNodeIndex;
        if (currentNodeIndex >= gene->numNodes) {
            currentNodeIndex = 0;
            currentConcatenation++;
            if (currentConcatenation >= constructor.numConcatenations) {
                currentConcatenation = 0;
                currentBranch++;
            }
        }
    } else {
        currentNodeIndex = 0;
        currentConcatenation = 0;
        currentBranch = 0;
    }
}

__inline__ __device__ Object* ConstructorHelper::getLastConstructedCell(Object* constructorCell)
{
    auto const& constructor = constructorCell->typeData.cell.constructor;
    if (constructor.lastConstructedCellId != VALUE_NOT_SET_UINT64) {
        for (int i = 0; i < constructorCell->numConnections; ++i) {
            auto const& connectedObject = constructorCell->connections[i].object;
            if (connectedObject->id == constructor.lastConstructedCellId) {
                return connectedObject;
            }
        }
    }
    return nullptr;
}

__inline__ __device__ bool ConstructorHelper::hasLostConstruction(Object* constructorCell)
{
    return constructorCell->typeData.cell.constructor.lastConstructedCellId != VALUE_NOT_SET_UINT64 && getLastConstructedCell(constructorCell) == nullptr;
}

__inline__ __device__ void ConstructorHelper::confirmOffspring(Object* constructorCell)
{
    auto lastConstructedCell = getLastConstructedCell(constructorCell);
    if (!lastConstructedCell) {
        return;
    }
    auto const& offspring = lastConstructedCell->typeData.cell.creature;
    if (offspring != constructorCell->typeData.cell.creature) {
        offspring->creatureState = CreatureState_HostConfirmed;
    }
}
