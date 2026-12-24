#pragma once

#include <Engine/Interface/StatisticsEntry.h>

#include "Base.cuh"
#include "LineageIdMap.cuh"

// Collects statistics of a single timestep (object counters and lineage values) plus accumulated lineage values that
// survive across timesteps. The lineage values are broken down by the genome colors of the creatures, so a lineage whose
// creatures differ in their colors yields several entries. Instances are copied by value into kernels; all state lives
// in device memory.
class SimulationStatistics
{
    struct LineageMapEntry;  // Defined below

public:
    using LineageMap = LineageIdMap<LineageMapEntry>;

    static auto constexpr LineageMapCapacity = LineageMap::Capacity;
    static auto constexpr NoLineageSlot = LineageMap::NoLineageSlot;
    static auto constexpr BodyFormMapIndexBits = 18;
    static auto constexpr BodyFormMapCapacity = 1 << BodyFormMapIndexBits;
    static auto constexpr NumColorBitsets = 1 << MAX_COLORS;

    __host__ void init();
    __host__ void free();
    __host__ StatisticsEntry getStatisticsEntry() const;
    __host__ bool isLineageAccumulatorGCNeeded() const;

    // Object statistics (recalculated in every statistics timestep). Every object of the simulation contributes, so
    // the counters take a whole warp's contribution at once: a single address per counter would otherwise serialize
    // the grid on one atomic.
    __inline__ __device__ void resetObjectStatistics();
    __inline__ __device__ void addNumSolidObjects(uint32_t value);
    __inline__ __device__ void addNumFluidObjects(uint32_t value);
    __inline__ __device__ void addNumFreeCellObjects(uint32_t value);
    __inline__ __device__ void addNumCellObjects(uint32_t value);
    __inline__ __device__ void addNumEnergyParticles(uint32_t value);
    __inline__ __device__ void addInternalEnergy(float value);

    // Lineage statistics (recalculated in every statistics timestep)
    __inline__ __device__ void resetLineageMapSlot(int index);
    __inline__ __device__ void resetLineageMapCounters();
    __inline__ __device__ int insertOrFindLineageSlot(uint32_t lineageId, uint32_t genomeColorBitset);
    __inline__ __device__ void addLineageCreatureData(int slotIndex, uint32_t numCells, uint32_t generation);
    __inline__ __device__ void addLineageGenomeData(int slotIndex, uint32_t numNodes, float meanMutationRate);
    __inline__ __device__ void addLineageEnergy(int slotIndex, float energy);
    __inline__ __device__ void updateLineageRepresentativeCell(int slotIndex, uint32_t generation, uint64_t cellId);

    // Body form statistics (recalculated in every statistics timestep)
    __inline__ __device__ void resetBodyFormMapSlot(int index);
    __inline__ __device__ void resetNumBodyForms(int genomeColorBitset);
    __inline__ __device__ void addCreatureToBodyForm(int lineageSlotIndex, uint32_t bodyForm);

    // Copies the used slots of the lineage map into a dense array which can be read back by the host. The accumulated
    // values of genome colors that no creature of a living lineage has any more are added as well, so that they remain
    // visible until the lineage dies out. Then the host keeps them, and they are reset here so that a lineage id revived
    // later, e.g. by a spawning point, is not counted twice.
    __inline__ __device__ void compactLineageSlot(int index);
    __inline__ __device__ void compactAccumulatorSlotWithoutCreatures(int index);
    __inline__ __device__ int getNumLineageStatisticsEntries() const;
    __inline__ __device__ LineageStatisticsEntry const& getLineageStatisticsEntry(int index) const;

    // Accumulated lineage statistics (kept across timesteps)
    __inline__ __device__ void incCreatedCreature(uint32_t lineageId, uint32_t genomeColorBitset);
    __inline__ __device__ void addMutations(uint32_t lineageId, uint32_t genomeColorBitset, float value);
    __inline__ __device__ void addAttackedEnergy(uint32_t lineageId, uint32_t genomeColorBitset, float value);
    __inline__ __device__ void addMuscleActivity(uint32_t lineageId, uint32_t genomeColorBitset, float value);

    // Garbage collection: the accumulator map fills up over time because extinct lineages are never removed from it.
    // Therefore all lineages that are still alive are rebuilt into the inactive map, which then becomes the active one.
    __inline__ __device__ void resetInactiveAccumulatorMapCounters();
    __inline__ __device__ void resetInactiveAccumulatorSlot(int index);
    __inline__ __device__ void migrateActiveAccumulatorSlot(int index);
    __inline__ __device__ void flipAccumulatorMaps();

private:
    struct LineageMapEntry
    {
        uint64_t key;  // Lineage id and genome colors, EmptyKey = slot is unused
        uint32_t numCreatures;
        uint32_t numGenomes;
        uint64_t sumCreatureCells;
        uint64_t sumCreatureGenerations;
        uint64_t sumGenomeNodes;
        double sumMutationRates;
        double sumCreatureEnergy;
        uint64_t representativeCellId;  // Cell of a creature with the highest generation; 0 = not set
        uint32_t maxCreatureGeneration;
        uint32_t numBodyForms;

        __inline__ __device__ LineageStatisticsEntry toStatisticsEntry() const;
    };
    struct BodyFormMapEntry
    {
        uint64_t key;  // Body form, genome colors and either lineage id or AllLineagesFlag, EmptyKey = slot is unused
        uint32_t numCreatures;
    };
    struct OverallStatistics
    {
        ObjectStatisticsEntry objectStatistics;
        uint32_t numBodyFormsByColorBitset[NumColorBitsets];
    };
    struct TimestepStatistics
    {
        OverallStatistics overall;
        BodyFormMapEntry bodyFormMap[BodyFormMapCapacity];
    };
    struct LineageAccumulatorEntry
    {
        uint64_t key;  // Lineage id and genome colors, EmptyKey = slot is unused
        uint64_t numCreatedCreatures;
        double totalMutations;
        double totalAttackedEnergy;
        double totalMuscleActivity;
    };
    struct StatisticsControl
    {
        uint32_t numCompactedLineageEntries;  // Number of elements added to _lineageStatisticsEntries
        uint32_t activeAccumulatorMapIndex;
    };

    using AccumulatorMap = LineageIdMap<LineageAccumulatorEntry>;

    // Entries of the color groups with creatures plus entries of the color groups that only have accumulated values
    static auto constexpr LineageStatisticsEntriesCapacity = LineageMap::Capacity + AccumulatorMap::Capacity;

    __host__ StatisticsControl readControl() const;

    __inline__ __device__ uint32_t incNumCreaturesOfBodyForm(uint64_t bodyFormMapKey);
    __inline__ __device__ void addCompactedEntry(LineageStatisticsEntry const& entry);
    __inline__ __device__ static void copyAccumulatedValues(LineageAccumulatorEntry const& accumulatorSlot, LineageStatisticsEntry& entry);
    __inline__ __device__ bool isLineageAlive(uint64_t key) const;

    __inline__ __device__ AccumulatorMap& getActiveAccumulatorMap();
    __inline__ __device__ AccumulatorMap const& getActiveAccumulatorMap() const;
    __inline__ __device__ AccumulatorMap& getInactiveAccumulatorMap();

    static auto constexpr AccumulatorGCLoadFactor = 0.5f;

    static auto constexpr MinCreaturesPerBodyForm = 10u;
    static auto constexpr AllLineagesFlag = 1ull << 47;

    StatisticsControl* _control;

    TimestepStatistics* _timestepStatistics;

    // Values of the current timestep and their dense representation for the host
    LineageMap _lineageMap;
    LineageStatisticsEntry* _lineageStatisticsEntries;

    // Accumulated values, double buffered for garbage collection
    AccumulatorMap _accumulatorMaps[2];
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__inline__ __device__ void SimulationStatistics::resetObjectStatistics()
{
    _timestepStatistics->overall.objectStatistics = ObjectStatisticsEntry{};
}

__inline__ __device__ void SimulationStatistics::addNumSolidObjects(uint32_t value)
{
    if (value > 0) {
        atomicAdd(&_timestepStatistics->overall.objectStatistics.numSolidObjects, value);
    }
}

__inline__ __device__ void SimulationStatistics::addNumFluidObjects(uint32_t value)
{
    if (value > 0) {
        atomicAdd(&_timestepStatistics->overall.objectStatistics.numFluidObjects, value);
    }
}

__inline__ __device__ void SimulationStatistics::addNumFreeCellObjects(uint32_t value)
{
    if (value > 0) {
        atomicAdd(&_timestepStatistics->overall.objectStatistics.numFreeCellObjects, value);
    }
}

__inline__ __device__ void SimulationStatistics::addNumCellObjects(uint32_t value)
{
    if (value > 0) {
        atomicAdd(&_timestepStatistics->overall.objectStatistics.numCellObjects, value);
    }
}

__inline__ __device__ void SimulationStatistics::addNumEnergyParticles(uint32_t value)
{
    if (value > 0) {
        atomicAdd(&_timestepStatistics->overall.objectStatistics.numEnergyParticles, value);
    }
}

__inline__ __device__ void SimulationStatistics::addInternalEnergy(float value)
{
    atomicAdd(&_timestepStatistics->overall.objectStatistics.totalInternalEnergy, toDouble(value));
}

__inline__ __device__ void SimulationStatistics::resetLineageMapSlot(int index)
{
    _lineageMap.resetSlot(index);
}

__inline__ __device__ void SimulationStatistics::resetLineageMapCounters()
{
    _lineageMap.resetNumUsedSlots();
    _control->numCompactedLineageEntries = 0;
}

__inline__ __device__ int SimulationStatistics::insertOrFindLineageSlot(uint32_t lineageId, uint32_t genomeColorBitset)
{
    return _lineageMap.insertOrFind(LineageMap::toKey(lineageId, genomeColorBitset));
}

__inline__ __device__ void SimulationStatistics::addLineageCreatureData(int slotIndex, uint32_t numCells, uint32_t generation)
{
    auto& slot = _lineageMap.at(slotIndex);
    atomicAdd(&slot.numCreatures, 1u);
    alienAtomicAdd64(&slot.sumCreatureCells, static_cast<uint64_t>(numCells));
    alienAtomicAdd64(&slot.sumCreatureGenerations, static_cast<uint64_t>(generation));
    atomicMax(&slot.maxCreatureGeneration, generation);
}

__inline__ __device__ void SimulationStatistics::addLineageGenomeData(int slotIndex, uint32_t numNodes, float meanMutationRate)
{
    auto& slot = _lineageMap.at(slotIndex);
    atomicAdd(&slot.numGenomes, 1u);
    alienAtomicAdd64(&slot.sumGenomeNodes, static_cast<uint64_t>(numNodes));
    atomicAdd(&slot.sumMutationRates, toDouble(meanMutationRate));
}

__inline__ __device__ void SimulationStatistics::addLineageEnergy(int slotIndex, float energy)
{
    atomicAdd(&_lineageMap.at(slotIndex).sumCreatureEnergy, toDouble(energy));
}

__inline__ __device__ void SimulationStatistics::updateLineageRepresentativeCell(int slotIndex, uint32_t generation, uint64_t cellId)
{
    auto& slot = _lineageMap.at(slotIndex);
    if (generation == slot.maxCreatureGeneration) {
        atomicCAS(reinterpret_cast<unsigned long long*>(&slot.representativeCellId), 0ull, static_cast<unsigned long long>(cellId));
    }
}

__inline__ __device__ void SimulationStatistics::resetBodyFormMapSlot(int index)
{
    _timestepStatistics->bodyFormMap[index] = {.key = LineageMap::EmptyKey, .numCreatures = 0};
}

__inline__ __device__ void SimulationStatistics::resetNumBodyForms(int genomeColorBitset)
{
    _timestepStatistics->overall.numBodyFormsByColorBitset[genomeColorBitset] = 0;
}

__inline__ __device__ void SimulationStatistics::addCreatureToBodyForm(int lineageSlotIndex, uint32_t bodyForm)
{
    auto& slot = _lineageMap.at(lineageSlotIndex);
    auto genomeColorBitset = LineageMap::toColorBitset(slot.key);
    auto bodyFormBits = static_cast<uint64_t>(bodyForm) << 48;

    if (incNumCreaturesOfBodyForm(bodyFormBits | slot.key) == MinCreaturesPerBodyForm) {
        atomicAdd(&slot.numBodyForms, 1u);
    }
    if (incNumCreaturesOfBodyForm(bodyFormBits | AllLineagesFlag | LineageMap::toKey(0, genomeColorBitset)) == MinCreaturesPerBodyForm) {
        atomicAdd(&_timestepStatistics->overall.numBodyFormsByColorBitset[genomeColorBitset], 1u);
    }
}

__inline__ __device__ void SimulationStatistics::compactLineageSlot(int index)
{
    auto const& slot = _lineageMap.at(index);
    if (slot.key == LineageMap::EmptyKey || slot.numCreatures == 0) {
        return;
    }

    auto entry = slot.toStatisticsEntry();
    auto const& accumulatorMap = getActiveAccumulatorMap();
    auto accumulatorIndex = accumulatorMap.find(slot.key);
    if (accumulatorIndex != NoLineageSlot) {
        copyAccumulatedValues(accumulatorMap.at(accumulatorIndex), entry);
    }
    addCompactedEntry(entry);
}

__inline__ __device__ void SimulationStatistics::compactAccumulatorSlotWithoutCreatures(int index)
{
    auto& accumulatorSlot = getActiveAccumulatorMap().at(index);
    if (accumulatorSlot.key == AccumulatorMap::EmptyKey || _lineageMap.find(accumulatorSlot.key) != NoLineageSlot) {
        return;
    }
    if (!isLineageAlive(accumulatorSlot.key)) {
        accumulatorSlot.numCreatedCreatures = 0;
        accumulatorSlot.totalMutations = 0;
        accumulatorSlot.totalAttackedEnergy = 0;
        accumulatorSlot.totalMuscleActivity = 0;
        return;
    }
    LineageStatisticsEntry entry;
    entry.lineageId = AccumulatorMap::toLineageId(accumulatorSlot.key);
    entry.colorBitset = AccumulatorMap::toColorBitset(accumulatorSlot.key);
    copyAccumulatedValues(accumulatorSlot, entry);
    addCompactedEntry(entry);
}

__inline__ __device__ int SimulationStatistics::getNumLineageStatisticsEntries() const
{
    return min(toInt(_control->numCompactedLineageEntries), LineageStatisticsEntriesCapacity);
}

__inline__ __device__ LineageStatisticsEntry const& SimulationStatistics::getLineageStatisticsEntry(int index) const
{
    return _lineageStatisticsEntries[index];
}

__inline__ __device__ void SimulationStatistics::incCreatedCreature(uint32_t lineageId, uint32_t genomeColorBitset)
{
    auto& map = getActiveAccumulatorMap();
    auto slotIndex = map.insertOrFind(AccumulatorMap::toKey(lineageId, genomeColorBitset));
    if (slotIndex != NoLineageSlot) {
        alienAtomicAdd64(&map.at(slotIndex).numCreatedCreatures, static_cast<uint64_t>(1));
    }
}

__inline__ __device__ void SimulationStatistics::addMutations(uint32_t lineageId, uint32_t genomeColorBitset, float value)
{
    auto& map = getActiveAccumulatorMap();
    auto slotIndex = map.insertOrFind(AccumulatorMap::toKey(lineageId, genomeColorBitset));
    if (slotIndex != NoLineageSlot) {
        atomicAdd(&map.at(slotIndex).totalMutations, value);
    }
}

__inline__ __device__ void SimulationStatistics::addAttackedEnergy(uint32_t lineageId, uint32_t genomeColorBitset, float value)
{
    auto& map = getActiveAccumulatorMap();
    auto slotIndex = map.insertOrFind(AccumulatorMap::toKey(lineageId, genomeColorBitset));
    if (slotIndex != NoLineageSlot) {
        atomicAdd(&map.at(slotIndex).totalAttackedEnergy, toDouble(value));
    }
}

__inline__ __device__ void SimulationStatistics::addMuscleActivity(uint32_t lineageId, uint32_t genomeColorBitset, float value)
{
    auto& map = getActiveAccumulatorMap();
    auto slotIndex = map.insertOrFind(AccumulatorMap::toKey(lineageId, genomeColorBitset));
    if (slotIndex != NoLineageSlot) {
        atomicAdd(&map.at(slotIndex).totalMuscleActivity, toDouble(value));
    }
}

__inline__ __device__ void SimulationStatistics::resetInactiveAccumulatorMapCounters()
{
    getInactiveAccumulatorMap().resetNumUsedSlots();
}

__inline__ __device__ void SimulationStatistics::resetInactiveAccumulatorSlot(int index)
{
    getInactiveAccumulatorMap().resetSlot(index);
}

__inline__ __device__ void SimulationStatistics::migrateActiveAccumulatorSlot(int index)
{
    auto const& slot = getActiveAccumulatorMap().at(index);
    if (slot.key == AccumulatorMap::EmptyKey || !isLineageAlive(slot.key)) {
        return;
    }
    auto& targetMap = getInactiveAccumulatorMap();
    auto targetIndex = targetMap.insertOrFind(slot.key);
    if (targetIndex != NoLineageSlot) {
        auto& targetSlot = targetMap.at(targetIndex);
        targetSlot.numCreatedCreatures = slot.numCreatedCreatures;
        targetSlot.totalMutations = slot.totalMutations;
        targetSlot.totalAttackedEnergy = slot.totalAttackedEnergy;
        targetSlot.totalMuscleActivity = slot.totalMuscleActivity;
    }
}

__inline__ __device__ void SimulationStatistics::flipAccumulatorMaps()
{
    _control->activeAccumulatorMapIndex = 1 - _control->activeAccumulatorMapIndex;
}

__inline__ __device__ uint32_t SimulationStatistics::incNumCreaturesOfBodyForm(uint64_t bodyFormMapKey)
{
    auto constexpr GoldenRatioHashFactor = 0x9e3779b97f4a7c15ull;
    auto constexpr MaxProbes = 1000;

    auto index = toInt((bodyFormMapKey * GoldenRatioHashFactor) >> (64 - BodyFormMapIndexBits));
    for (int i = 0; i < MaxProbes; ++i) {
        auto& entry = _timestepStatistics->bodyFormMap[index];
        auto origKey = atomicCAS(reinterpret_cast<unsigned long long*>(&entry.key), LineageMap::EmptyKey, static_cast<unsigned long long>(bodyFormMapKey));
        if (origKey == LineageMap::EmptyKey || origKey == bodyFormMapKey) {
            return atomicAdd(&entry.numCreatures, 1u) + 1;
        }
        index = (index + 1) % BodyFormMapCapacity;
    }
    return 0;
}

__inline__ __device__ void SimulationStatistics::addCompactedEntry(LineageStatisticsEntry const& entry)
{
    auto entryIndex = atomicAdd(&_control->numCompactedLineageEntries, 1u);
    if (entryIndex < static_cast<uint32_t>(LineageStatisticsEntriesCapacity)) {
        _lineageStatisticsEntries[entryIndex] = entry;
    }
}

__inline__ __device__ void SimulationStatistics::copyAccumulatedValues(LineageAccumulatorEntry const& accumulatorSlot, LineageStatisticsEntry& entry)
{
    entry.numCreatedCreatures = accumulatorSlot.numCreatedCreatures;
    entry.totalMutations = accumulatorSlot.totalMutations;
    entry.totalAttackedEnergy = accumulatorSlot.totalAttackedEnergy;
    entry.totalMuscleActivity = accumulatorSlot.totalMuscleActivity;
}

__inline__ __device__ bool SimulationStatistics::isLineageAlive(uint64_t key) const
{
    return _lineageMap.containsLineage(AccumulatorMap::toLineageId(key));
}

__inline__ __device__ SimulationStatistics::AccumulatorMap& SimulationStatistics::getActiveAccumulatorMap()
{
    return _accumulatorMaps[_control->activeAccumulatorMapIndex];
}

__inline__ __device__ SimulationStatistics::AccumulatorMap const& SimulationStatistics::getActiveAccumulatorMap() const
{
    return _accumulatorMaps[_control->activeAccumulatorMapIndex];
}

__inline__ __device__ SimulationStatistics::AccumulatorMap& SimulationStatistics::getInactiveAccumulatorMap()
{
    return _accumulatorMaps[1 - _control->activeAccumulatorMapIndex];
}

__inline__ __device__ LineageStatisticsEntry SimulationStatistics::LineageMapEntry::toStatisticsEntry() const
{
    LineageStatisticsEntry result;
    result.lineageId = LineageMap::toLineageId(key);
    result.colorBitset = LineageMap::toColorBitset(key);
    result.numCreatures = numCreatures;
    result.numGenomes = numGenomes;
    result.sumCreatureCells = sumCreatureCells;
    result.sumCreatureGenerations = sumCreatureGenerations;
    result.sumGenomeNodes = sumGenomeNodes;
    result.sumMutationRates = sumMutationRates;
    result.sumCreatureEnergy = sumCreatureEnergy;
    result.representativeCellId = representativeCellId;
    result.maxCreatureGeneration = maxCreatureGeneration;
    result.numBodyForms = numBodyForms;
    return result;  // The accumulated members are taken from the accumulator map
}
