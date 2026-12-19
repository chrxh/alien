#pragma once

#include "CreatureHelper.cuh"
#include "EntityFactory.cuh"
#include "SimulationData.cuh"

class SpawningPointProcessor
{
public:
    __inline__ __device__ static void move(SimulationData& data);
    __inline__ __device__ static void countTimestepsSinceSpawn(SimulationData& data);
    __inline__ __device__ static void createMissingSeeds(SimulationData& data);
    __inline__ __device__ static void selectGenomesForUptake(SimulationData& data);
    __inline__ __device__ static void takeUpGenomes(SimulationData& data);

    __inline__ __device__ static SpawningPoint* getSpawningPoint(SimulationData& data, Object* seed);
    __inline__ __device__ static void reportSeparatingSeed(SpawningPoint* spawningPoint);
    __inline__ __device__ static bool isSeedAtSpawningPoint(SimulationData& data, SpawningPoint const* spawningPoint, Object const* seed);
    __inline__ __device__ static void moveSeedWithSpawningPoint(SpawningPoint const* spawningPoint, Object* seed);
    __inline__ __device__ static SpawningPoint* tryClaimSpawningPoint(SimulationData& data, Object* boundConstructor);
    __inline__ __device__ static void exchangeGenome(SimulationData& data, SpawningPoint* spawningPoint, Object* boundConstructor);
    __inline__ __device__ static float calcEnergyForSpawnedCreature(Object* seed);
    __inline__ __device__ static int getInflowColor(SimulationData& data, Object* seed);

private:
    __inline__ __device__ static void tryCreateSeed(SimulationData& data, uint32_t spawningPointIndex);
    __inline__ __device__ static bool hasNodes(Genome const* genome);
    __inline__ __device__ static int getGenomeColor(Genome const* genome);
    __inline__ __device__ static bool isUptakeCandidate(SpawningPoint const* spawningPoint, Creature const* creature);
    __inline__ __device__ static uint32_t calcUptakeKey(uint64_t creatureId, uint64_t timestep, int spawningPointIndex);
    __inline__ __device__ static void addGenome(SimulationData& data, SpawningPoint* spawningPoint, Genome* genome, uint32_t lineageId, uint32_t generation);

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
            tryCreateSeed(data, static_cast<uint32_t>(index));
        }
        spawningPoint->hasSeed = 0;
    }
}

// All cells of a creature get the same random key, so the cell with the highest key belongs to a randomly chosen creature
__inline__ __device__ void SpawningPointProcessor::selectGenomesForUptake(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto numSpawningPoints = toInt(spawningPoints.getNumEntries());
    auto timestep = *data.timestep;

    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto creature = object->typeData.cell.creature;
        if (creature == nullptr) {
            continue;
        }
        for (int i = 0; i < numSpawningPoints; ++i) {
            auto spawningPoint = spawningPoints.at(i);
            if (spawningPoint->mode == SpawningPointMode_Collecting && isUptakeCandidate(spawningPoint, creature)) {
                auto candidate = (static_cast<unsigned long long>(calcUptakeKey(creature->id, timestep, i)) << 32) | static_cast<unsigned long long>(index);
                atomicMax(reinterpret_cast<unsigned long long*>(&spawningPoint->uptakeCandidate), candidate);
            }
        }
    }
}

__inline__ __device__ void SpawningPointProcessor::takeUpGenomes(SimulationData& data)
{
    auto& spawningPoints = data.entities.spawningPoints;
    auto const partition = calcSystemThreadPartition(spawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto spawningPoint = spawningPoints.at(index);
        if (spawningPoint->uptakeCandidate == 0) {
            continue;
        }
        auto const& object = data.entities.objects.at(toInt(spawningPoint->uptakeCandidate & 0xffffffffull));
        auto creature = object->typeData.cell.creature;
        addGenome(data, spawningPoint, creature->genome, creature->lineageId, creature->generation);
        spawningPoint->uptakeCandidate = 0;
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
    CreatureHelper::updateGenomeColorBitset(cell.creature);
    cell.creature->lineageId = entry.lineageId;
    cell.creature->generation = entry.generation;
    boundConstructor->color = getGenomeColor(entry.genome);
}

// With infinite concatenations, only the energy of one repetition is needed
__inline__ __device__ float SpawningPointProcessor::calcEnergyForSpawnedCreature(Object* seed)
{
    auto const& cell = seed->typeData.cell;
    auto const& genome = *cell.creature->genome;
    if (genome.numGenes == 0) {
        return 0.0f;
    }
    auto numCells =
        min(static_cast<uint64_t>(genome.genes[0].transitiveNumCells) * ConstructorHelper::calcNumConcatenationsToSupply(cell.constructor),
            ConstructorHelper::MaxNumCellsToSupply);
    return toFloat(numCells) * cudaSimulationParameters.normalCellEnergy.value[seed->color] * (1.0f + RoundingErrorMargin);
}

// The inflow of a seed is set by the color of its spawning point, a seed of a removed spawning point keeps the inflow of its own color
__inline__ __device__ int SpawningPointProcessor::getInflowColor(SimulationData& data, Object* seed)
{
    auto spawningPoint = getSpawningPoint(data, seed);
    return spawningPoint != nullptr ? spawningPoint->color : seed->color;
}

// The seed starts without energy and receives it through the external energy inflow
__inline__ __device__ void SpawningPointProcessor::tryCreateSeed(SimulationData& data, uint32_t spawningPointIndex)
{
    auto spawningPoint = data.entities.spawningPoints.at(spawningPointIndex);
    if (spawningPoint->separation && spawningPoint->timestepsSinceSpawn < spawningPoint->interval) {
        return;
    }
    if (spawningPoint->numGenomes == 0) {
        return;
    }
    if (spawningPoint->separation) {
        spawningPoint->timestepsSinceSpawn = 0;
    }
    auto const& entry = spawningPoint->genomes[data.primaryNumberGen.random(toInt(spawningPoint->numGenomes) - 1)];
    if (!hasNodes(entry.genome)) {
        return;
    }
    EntityFactory factory;
    factory.init(&data);
    factory.createSpawnedSeed(spawningPointIndex, factory.cloneGenome(entry.genome), entry.lineageId, entry.generation, getGenomeColor(entry.genome));
}

__inline__ __device__ bool SpawningPointProcessor::hasNodes(Genome const* genome)
{
    return genome->numGenes > 0 && genome->genes[0].numNodes > 0;
}

__inline__ __device__ int SpawningPointProcessor::getGenomeColor(Genome const* genome)
{
    return calcMod(genome->genes[0].nodes[0].color, MAX_COLORS);
}

// The genome must not have colors outside the color filter
__inline__ __device__ bool SpawningPointProcessor::isUptakeCandidate(SpawningPoint const* spawningPoint, Creature const* creature)
{
    auto genomeColors = creature->genomeColorBitset;
    return genomeColors != 0 && (genomeColors & ~static_cast<uint32_t>(spawningPoint->restrictToColors)) == 0;
}

// The key is never 0 because 0 marks a spawning point without candidate
__inline__ __device__ uint32_t SpawningPointProcessor::calcUptakeKey(uint64_t creatureId, uint64_t timestep, int spawningPointIndex)
{
    auto result = creatureId ^ (timestep * 0x9e3779b97f4a7c15ull) ^ (static_cast<uint64_t>(spawningPointIndex) << 48);
    result = (result ^ (result >> 30)) * 0xbf58476d1ce4e5b9ull;
    result = (result ^ (result >> 27)) * 0x94d049bb133111ebull;
    result ^= result >> 31;
    return static_cast<uint32_t>(result >> 32) | 1u;
}

__inline__ __device__ void
SpawningPointProcessor::addGenome(SimulationData& data, SpawningPoint* spawningPoint, Genome* genome, uint32_t lineageId, uint32_t generation)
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
    spawningPoint->genomes[numGenomes] = SpawningPointGenome{clonedGenome, lineageId, generation};
    spawningPoint->numGenomes = static_cast<uint32_t>(numGenomes + 1);
}
