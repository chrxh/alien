#pragma once

#include "EntityFactory.cuh"
#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

class SpawningPointProcessor
{
public:
    __inline__ __device__ static void move(SimulationData& data);
    __inline__ __device__ static void countTimestepsSinceSpawn(SimulationData& data);
    __inline__ __device__ static void createMissingSeeds(SimulationData& data);
    __inline__ __device__ static void selectGenomesForUptake(SimulationData& data, SimulationStatistics& statistics);
    __inline__ __device__ static void takeUpGenomes(SimulationData& data);

    __inline__ __device__ static SpawningPoint* getSpawningPoint(SimulationData& data, Object* seed);
    __inline__ __device__ static void reportSeparatingSeed(SpawningPoint* spawningPoint);
    __inline__ __device__ static bool isSeedAtSpawningPoint(SimulationData& data, SpawningPoint const* spawningPoint, Object const* seed);
    __inline__ __device__ static void moveSeedWithSpawningPoint(SpawningPoint const* spawningPoint, Object* seed);
    __inline__ __device__ static SpawningPoint* tryClaimSpawningPoint(SimulationData& data, Object* boundConstructor);
    __inline__ __device__ static void exchangeGenome(SimulationData& data, SpawningPoint* spawningPoint, Object* boundConstructor);
    __inline__ __device__ static bool tryProvideEnergy(SimulationData& data, Object* seed, float missingEnergy);

private:
    __inline__ __device__ static void trySpawnSeparatingSeed(SimulationData& data, uint32_t spawningPointIndex);
    __inline__ __device__ static void createBoundConstructor(SimulationData& data, uint32_t spawningPointIndex);
    __inline__ __device__ static bool tryTakeExternalEnergy(SimulationData& data, float energy);
    __inline__ __device__ static bool hasNodes(Genome const* genome);
    __inline__ __device__ static int getGenomeColor(Genome const* genome);
    __inline__ __device__ static bool containsLineage(SpawningPoint const* spawningPoint, uint32_t lineageId);
    __inline__ __device__ static void addGenome(SimulationData& data, SpawningPoint* spawningPoint, Genome* genome, uint32_t lineageId);

    static auto constexpr RoundingErrorMargin = 0.001f;
    static auto constexpr SeedMaxDistance = 0.5f;
    static auto constexpr MinGenomesCapacity = 4;
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__inline__ __device__ void SpawningPointProcessor::move(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto const partition = calcSystemThreadPartition(spawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto spawningPoint = spawningPoints.at(index);
        spawningPoint->pos += spawningPoint->vel * cudaSimulationParameters.timestepSize.value;
        data.world.correctPosition(spawningPoint->pos);
    }
}

__inline__ __device__ void SpawningPointProcessor::countTimestepsSinceSpawn(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto const partition = calcSystemThreadPartition(spawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto spawningPoint = spawningPoints.at(index);
        if (spawningPoint->separation && spawningPoint->timestepsSinceSpawn < spawningPoint->interval) {
            ++spawningPoint->timestepsSinceSpawn;
        }
    }
}

__inline__ __device__ void SpawningPointProcessor::createMissingSeeds(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto const partition = calcSystemThreadPartition(spawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto spawningPoint = spawningPoints.at(index);
        if (spawningPoint->hasSeed == 0) {
            if (spawningPoint->separation) {
                trySpawnSeparatingSeed(data, static_cast<uint32_t>(index));
            } else {
                createBoundConstructor(data, static_cast<uint32_t>(index));
            }
        }
        spawningPoint->hasSeed = 0;
    }
}

__inline__ __device__ void SpawningPointProcessor::selectGenomesForUptake(SimulationData& data, SimulationStatistics& statistics)
{
    __shared__ unsigned long long bestCandidate;

    auto& spawningPoints = data.entities.spawningPoints;
    auto numSpawningPoints = toInt(spawningPoints.getNumEntries());
    auto numLineages = statistics.getNumLineageStatisticsEntries();

    for (int spawningPointIndex = blockIdx.x; spawningPointIndex < numSpawningPoints; spawningPointIndex += gridDim.x) {
        auto spawningPoint = spawningPoints.at(spawningPointIndex);
        if (threadIdx.x == 0) {
            bestCandidate = 0;
            spawningPoint->uptakeCellId = VALUE_NOT_SET_UINT64;
        }
        __syncthreads();

        if (spawningPoint->mode == SpawningPointMode_Collecting) {
            for (int lineageIndex = threadIdx.x; lineageIndex < numLineages; lineageIndex += blockDim.x) {
                auto const& lineage = statistics.getLineageStatisticsEntry(lineageIndex);
                if (lineage.numCreatures == 0 || lineage.representativeCellId == 0) {
                    continue;
                }
                if ((lineage.colorBitset & spawningPoint->restrictToColors) == 0) {
                    continue;
                }
                if (containsLineage(spawningPoint, lineage.lineageId)) {
                    continue;
                }
                auto candidate = (static_cast<unsigned long long>(lineage.numCreatures) << 32) | static_cast<unsigned long long>(lineageIndex);
                atomicMax(&bestCandidate, candidate);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0 && bestCandidate != 0) {
            auto const& lineage = statistics.getLineageStatisticsEntry(toInt(bestCandidate & 0xffffffffull));
            spawningPoint->uptakeCellId = lineage.representativeCellId;
            spawningPoint->uptakeLineageId = lineage.lineageId;
        }
        __syncthreads();
    }
}

__inline__ __device__ void SpawningPointProcessor::takeUpGenomes(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto numSpawningPoints = toInt(spawningPoints.getNumEntries());

    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        for (int i = 0; i < numSpawningPoints; ++i) {
            auto spawningPoint = spawningPoints.at(i);
            if (spawningPoint->uptakeCellId == object->id) {
                addGenome(data, spawningPoint, object->typeData.cell.creature->genome, spawningPoint->uptakeLineageId);
                spawningPoint->uptakeCellId = VALUE_NOT_SET_UINT64;
            }
        }
    }
}

__inline__ __device__ SpawningPoint* SpawningPointProcessor::getSpawningPoint(SimulationData& data, Object* seed)
{
    auto const& constructor = seed->typeData.cell.constructor;
    if (!constructor.hasSpawningPoint() || constructor.spawningPointIndex >= data.entities.spawningPoints.getNumEntries()) {
        return nullptr;
    }
    return data.entities.spawningPoints.at(constructor.spawningPointIndex);
}

__inline__ __device__ void SpawningPointProcessor::reportSeparatingSeed(SpawningPoint* spawningPoint)
{
    atomicExch(&spawningPoint->hasSeed, 1);
}

__inline__ __device__ bool SpawningPointProcessor::isSeedAtSpawningPoint(SimulationData& data, SpawningPoint const* spawningPoint, Object const* seed)
{
    // A changed velocity of the spawning point reaches the seed only in the next cell function step
    auto maxDrift = Math::length(spawningPoint->vel - seed->vel) * cudaSimulationParameters.timestepSize.value * TIMESTEPS_PER_CELL_FUNCTION;
    return data.world.getDistance(spawningPoint->pos, seed->pos) <= SeedMaxDistance + maxDrift;
}

__inline__ __device__ void SpawningPointProcessor::moveSeedWithSpawningPoint(SpawningPoint const* spawningPoint, Object* seed)
{
    seed->pos = spawningPoint->pos;
    seed->vel = spawningPoint->vel;
}

__inline__ __device__ SpawningPoint* SpawningPointProcessor::tryClaimSpawningPoint(SimulationData& data, Object* boundConstructor)
{
    auto spawningPoint = getSpawningPoint(data, boundConstructor);
    if (spawningPoint == nullptr || spawningPoint->separation || !isSeedAtSpawningPoint(data, spawningPoint, boundConstructor)) {
        return nullptr;
    }
    if (atomicCAS(&spawningPoint->hasSeed, 0, 1) != 0) {
        return nullptr;
    }
    return spawningPoint;
}

__inline__ __device__ void SpawningPointProcessor::exchangeGenome(SimulationData& data, SpawningPoint* spawningPoint, Object* boundConstructor)
{
    auto& cell = boundConstructor->typeData.cell;
    cell.constructor.lastConstructedCellId = VALUE_NOT_SET_UINT64;
    cell.constructor.offspring = nullptr;
    if (spawningPoint->numGenomes == 0) {
        return;
    }
    auto const& entry = spawningPoint->genomes[data.primaryNumberGen.random(toInt(spawningPoint->numGenomes) - 1)];
    if (!hasNodes(entry.genome)) {
        return;
    }
    EntityFactory factory;
    factory.init(&data);
    cell.creature->genome = factory.cloneGenome(entry.genome);
    cell.creature->lineageId = entry.lineageId;
    boundConstructor->color = getGenomeColor(entry.genome);
}

__inline__ __device__ bool SpawningPointProcessor::tryProvideEnergy(SimulationData& data, Object* seed, float missingEnergy)
{
    auto energy = missingEnergy * (1.0f + RoundingErrorMargin);
    if (!tryTakeExternalEnergy(data, energy)) {
        return false;
    }
    seed->typeData.cell.constructor.reservedEnergy += energy;
    return true;
}

__inline__ __device__ void SpawningPointProcessor::trySpawnSeparatingSeed(SimulationData& data, uint32_t spawningPointIndex)
{
    auto spawningPoint = data.entities.spawningPoints.at(spawningPointIndex);
    if (spawningPoint->timestepsSinceSpawn < spawningPoint->interval || spawningPoint->numGenomes == 0) {
        return;
    }

    if (!spawningPoint->hasPendingGenome()) {
        spawningPoint->pendingGenomeIndex = data.primaryNumberGen.random(toInt(spawningPoint->numGenomes) - 1);
    }
    auto const& entry = spawningPoint->genomes[spawningPoint->pendingGenomeIndex];
    auto genome = entry.genome;
    if (!hasNodes(genome)) {
        spawningPoint->timestepsSinceSpawn = 0;
        spawningPoint->pendingGenomeIndex = -1;
        return;
    }

    auto color = getGenomeColor(genome);
    auto numCells =
        min(static_cast<uint64_t>(genome->genes[0].transitiveNumCells) * ConstructorHelper::calcNumConcatenationsToSupply(*spawningPoint),
            ConstructorHelper::MaxNumCellsToSupply);
    auto energy = toFloat(numCells) * cudaSimulationParameters.normalCellEnergy.value[color] * (1.0f + RoundingErrorMargin);
    if (!tryTakeExternalEnergy(data, energy)) {
        return;
    }

    EntityFactory factory;
    factory.init(&data);
    factory.createSpawnedSeed(spawningPointIndex, factory.cloneGenome(genome), entry.lineageId, color, energy);

    spawningPoint->timestepsSinceSpawn = 0;
    spawningPoint->pendingGenomeIndex = -1;
}

__inline__ __device__ void SpawningPointProcessor::createBoundConstructor(SimulationData& data, uint32_t spawningPointIndex)
{
    auto spawningPoint = data.entities.spawningPoints.at(spawningPointIndex);
    if (spawningPoint->numGenomes == 0) {
        return;
    }
    auto const& entry = spawningPoint->genomes[data.primaryNumberGen.random(toInt(spawningPoint->numGenomes) - 1)];
    if (!hasNodes(entry.genome)) {
        return;
    }
    EntityFactory factory;
    factory.init(&data);
    factory.createSpawnedSeed(spawningPointIndex, factory.cloneGenome(entry.genome), entry.lineageId, getGenomeColor(entry.genome), 0.0f);
}

__inline__ __device__ bool SpawningPointProcessor::tryTakeExternalEnergy(SimulationData& data, float energy)
{
    if (*data.externalEnergy == Infinity<float>::value) {
        return true;
    }
    auto requestedEnergy = toDouble(energy);
    auto availableEnergy = atomicAdd(data.externalEnergy, -requestedEnergy);
    if (availableEnergy >= requestedEnergy) {
        return true;
    }
    atomicAdd(data.externalEnergy, requestedEnergy);
    return false;
}

__inline__ __device__ bool SpawningPointProcessor::hasNodes(Genome const* genome)
{
    return genome->numGenes > 0 && genome->genes[0].numNodes > 0;
}

__inline__ __device__ int SpawningPointProcessor::getGenomeColor(Genome const* genome)
{
    return calcMod(genome->genes[0].nodes[0].color, MAX_COLORS);
}

__inline__ __device__ bool SpawningPointProcessor::containsLineage(SpawningPoint const* spawningPoint, uint32_t lineageId)
{
    for (int i = 0; i < toInt(spawningPoint->numGenomes); ++i) {
        if (spawningPoint->genomes[i].lineageId == lineageId) {
            return true;
        }
    }
    return false;
}

__inline__ __device__ void SpawningPointProcessor::addGenome(SimulationData& data, SpawningPoint* spawningPoint, Genome* genome, uint32_t lineageId)
{
    EntityFactory factory;
    factory.init(&data);
    auto clonedGenome = factory.cloneGenome(genome);

    auto numGenomes = toInt(spawningPoint->numGenomes);
    auto maxNumGenomes = toInt(spawningPoint->maxNumGenomes);
    if (numGenomes >= maxNumGenomes) {
        auto numRemovedGenomes = numGenomes - maxNumGenomes + 1;
        for (int i = numRemovedGenomes; i < numGenomes; ++i) {
            spawningPoint->genomes[i - numRemovedGenomes] = spawningPoint->genomes[i];
        }
        numGenomes -= numRemovedGenomes;
    }
    if (numGenomes == toInt(spawningPoint->genomesCapacity)) {
        auto newCapacity = max(MinGenomesCapacity, 2 * numGenomes);
        auto newGenomes = data.entities.heap.getTypedSubArray<SpawningPointGenome>(newCapacity);
        for (int i = 0; i < numGenomes; ++i) {
            newGenomes[i] = spawningPoint->genomes[i];
        }
        spawningPoint->genomes = newGenomes;
        spawningPoint->genomesCapacity = static_cast<uint32_t>(newCapacity);
    }
    spawningPoint->genomes[numGenomes] = SpawningPointGenome{clonedGenome, lineageId};
    spawningPoint->numGenomes = static_cast<uint32_t>(numGenomes + 1);
    spawningPoint->pendingGenomeIndex = -1;
}
