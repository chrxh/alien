#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "StatisticsKernels.cuh"

namespace cg = cooperative_groups;

namespace
{
    // The divisor is counted along so that it cannot drift when a mutation type is added.
    __device__ float calcMeanMutationRate(MutationRates const& rates)
    {
        auto sum = 0.0f;
        auto numRates = 0;
        auto addRate = [&](float probability) {
            sum += probability;
            ++numRates;
        };
        for (int i = 0; i < 2; ++i) {
            addRate(rates.neuronMutations[i].nodeProbability);
            addRate(rates.connectionMutations[i].nodeProbability);
            addRate(rates.cellTypePropertiesMutations[i].nodeProbability);
            addRate(rates.geometryMutations[i].geneProbability);
            addRate(rates.constructorMutations[i].nodeProbability);
        }
        addRate(rates.cellTypeModeMutation.nodeProbability);
        addRate(rates.cellTypeMutation.nodeProbability);
        addRate(rates.customizationMutation.genomeProbability);
        addRate(rates.customizationMutation.nodeProbability);
        addRate(rates.voidMutation.nodeProbability);
        addRate(rates.extendGeneMutation.geneProbability);
        addRate(rates.addNodeMutation.nodeProbability);
        addRate(rates.trimGeneMutation.geneProbability);
        addRate(rates.deleteNodeMutation.nodeProbability);
        addRate(rates.copyNodeSectionMutation.geneProbability);
        addRate(rates.moveNodeSectionMutation.geneProbability);
        addRate(rates.rollOutGeneMutation.geneProbability);
        addRate(rates.compactGeneMutation.geneProbability);
        addRate(rates.addGeneMutation.geneProbability);
        addRate(rates.duplicateGeneMutation.geneProbability);
        addRate(rates.deleteGeneMutation.geneProbability);
        addRate(rates.swapGeneMutation.geneProbability);
        return sum / static_cast<float>(numRates);
    }

    // The lineage slot of a creature is determined once per statistics timestep and cached in Creature::creatureIndex,
    // a scratch member that other kernels use for different purposes (see DataAccessKernels and EditKernels).
    // It is stored as slot index + 1, so that the sentinels 0 (currently initialized) and VALUE_NOT_SET_UINT64 keep their meaning.
    __device__ void cacheLineageSlot(Creature* creature, int slotIndex)
    {
        alienAtomicExch64(&creature->creatureIndex, static_cast<uint64_t>(slotIndex) + 1);
    }

    __device__ int getCachedLineageSlot(Creature* creature)
    {
        auto slotIndexPlusOne = creature->creatureIndex;
        if (slotIndexPlusOne >= 1 && slotIndexPlusOne <= static_cast<uint64_t>(SimulationStatistics::LineageMapCapacity)) {
            return toInt(slotIndexPlusOne) - 1;
        }
        return SimulationStatistics::NoLineageSlot;
    }
}

__global__ void cudaResetStatistics(SimulationData data, SimulationStatistics statistics, BodyFormMap bodyFormMap)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        statistics.resetObjectStatistics();
        statistics.resetLineageMapCounters();
        bodyFormMap.resetCounters();
    }
    {
        auto const partition = calcSystemThreadPartition(statistics.getNumLineageSlotsToReset());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            statistics.resetLineageSlot(index);
        }
    }
    {
        auto const partition = calcSystemThreadPartition(bodyFormMap.getNumSlotsToReset());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            bodyFormMap.resetSlot(index);
        }
    }
    {
        auto& objects = data.entities.objects;
        auto const partition = calcSystemThreadPartition(objects.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto& object = objects.at(index);
            if (object->type != ObjectType_Cell) {
                continue;
            }
            auto creature = object->typeData.cell.creature;
            if (!creature) {
                continue;
            }
            creature->creatureIndex = VALUE_NOT_SET_UINT64;
            creature->genome->genomeIndex = VALUE_NOT_SET_UINT64;
        }
    }
}

namespace
{
    __inline__ __device__ void addObjectToStatistics(SimulationStatistics& statistics, ObjectType type, float energy)
    {
        auto warp = cg::coalesced_threads();
        auto numSolidObjects = __popc(warp.ballot(type == ObjectType_Solid));
        auto numFluidObjects = __popc(warp.ballot(type == ObjectType_Fluid));
        auto numFreeCellObjects = __popc(warp.ballot(type == ObjectType_FreeCell));
        auto numCellObjects = __popc(warp.ballot(type == ObjectType_Cell));
        auto energySum = cg::reduce(warp, energy, cg::plus<float>());

        if (warp.thread_rank() == 0) {
            statistics.addNumSolidObjects(numSolidObjects);
            statistics.addNumFluidObjects(numFluidObjects);
            statistics.addNumFreeCellObjects(numFreeCellObjects);
            statistics.addNumCellObjects(numCellObjects);
            statistics.addInternalEnergy(energySum);
        }
    }
}

__global__ void cudaCollectObjectAndCreatureStatistics(SimulationData data, SimulationStatistics statistics, BodyFormMap bodyFormMap)
{
    {
        auto& particles = data.entities.energies;
        auto const partition = calcSystemThreadPartition(particles.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            if (auto& particle = particles.at(index)) {
                auto warp = cg::coalesced_threads();
                auto energySum = cg::reduce(warp, particle->energy, cg::plus<float>());
                if (warp.thread_rank() == 0) {
                    statistics.addNumEnergyParticles(warp.size());
                    statistics.addInternalEnergy(energySum);
                }
            }
        }
    }
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        addObjectToStatistics(statistics, object->type, object->getEnergy());

        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto creature = object->typeData.cell.creature;
        if (!creature || creature->creatureIndex != VALUE_NOT_SET_UINT64) {
            continue;
        }
        auto origCreatureIndex = alienAtomicExch64(&creature->creatureIndex, static_cast<uint64_t>(0));  // 0 = member is currently initialized
        if (origCreatureIndex == VALUE_NOT_SET_UINT64) {
            auto slotIndex = statistics.insertOrFindLineageSlot(creature->lineageId, creature->genomeColorBitset);
            if (slotIndex != SimulationStatistics::NoLineageSlot) {
                statistics.addLineageCreatureData(slotIndex, creature->numCells, creature->generation);
                statistics.addCreatureToBodyForm(slotIndex, creature->genome->bodyForm, bodyFormMap);
                cacheLineageSlot(creature, slotIndex);
            }
        } else if (origCreatureIndex != 0) {
            // Another thread already finished the initialization; restore its value (see DataAccessKernels)
            alienAtomicExch64(&creature->creatureIndex, origCreatureIndex);
        }
    }
}

__global__ void cudaCollectGenomeAndEnergyStatistics(SimulationData data, SimulationStatistics statistics)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto creature = object->typeData.cell.creature;
        if (!creature) {
            continue;
        }
        auto slotIndex = getCachedLineageSlot(creature);

        auto genome = creature->genome;
        auto origGenomeIndex = alienAtomicExch64(&genome->genomeIndex, static_cast<uint64_t>(0));
        if (origGenomeIndex == VALUE_NOT_SET_UINT64 && slotIndex != SimulationStatistics::NoLineageSlot) {
            auto numNodes = 0u;
            for (int i = 0; i < genome->numGenes; ++i) {
                numNodes += genome->genes[i].numNodes;
            }
            statistics.addLineageGenomeData(slotIndex, numNodes, calcMeanMutationRate(genome->mutationRates));
        }

        if (slotIndex != SimulationStatistics::NoLineageSlot) {
            statistics.addLineageEnergy(slotIndex, object->getEnergy());
            statistics.updateLineageRepresentativeCell(slotIndex, creature->generation, object->id);
        }
    }
}

__global__ void cudaCompactLineageStatistics(SimulationStatistics statistics, BodyFormMap bodyFormMap)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        statistics.finishObjectStatistics();
        statistics.saveNumUsedLineageSlots();
        bodyFormMap.saveNumUsedSlots();
    }
    {
        auto const partition = calcSystemThreadPartition(statistics.getNumUsedLineageSlots());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            statistics.compactLineageSlot(index);
        }
    }
    {
        auto const partition = calcSystemThreadPartition(statistics.getNumUsedAccumulatorSlots());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            statistics.compactAccumulatorSlotWithoutCreatures(index);
        }
    }
}

__global__ void cudaPrepareLineageAccumulatorGC(SimulationStatistics statistics)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        statistics.resetInactiveAccumulatorMapCounters();
    }
    auto const partition = calcSystemThreadPartition(SimulationStatistics::LineageMapCapacity);
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        statistics.resetInactiveAccumulatorSlot(index);
    }
}

__global__ void cudaLineageAccumulatorGC(SimulationStatistics statistics)
{
    auto const partition = calcSystemThreadPartition(statistics.getNumUsedAccumulatorSlots());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        statistics.migrateActiveAccumulatorSlot(index);
    }
}

__global__ void cudaFinishLineageAccumulatorGC(SimulationStatistics statistics)
{
    statistics.flipAccumulatorMaps();
}
