#include "GarbageCollectorKernels.cuh"
#include "HeapCompactor.cuh"
#include "PointerArrayCompactor.cuh"

__global__ void cudaPreparePointerArraysForCleanup(SimulationData data)
{
    PointerArrayCompactor::init_oneThread(data);
}

namespace
{
    __device__ __inline__ void cleanupGrids(SimulationData& data)
    {
        data.objectGrid.cleanup_system();
        data.energyParticleGrid.cleanup_system();
        data.solidGrid.cleanup_system();
    }
}

__global__ void cudaCleanupGrids(SimulationData data)
{
    cleanupGrids(data);
}

namespace
{
    __device__ __inline__ void cleanupPointerArrays_block(SimulationData& data)
    {
        PointerArrayCompactor::collectRemainingEntities_block(data.entities.energies, data.remainingEnergies);
        PointerArrayCompactor::collectRemainingEntities_block(data.entities.objects, data.remainingObjects);
    }
}

__global__ void cudaCleanupPointerArrays(SimulationData data)
{
    cleanupPointerArrays_block(data);
}

__global__ void cudaCleanupGridsAndPointerArrays(SimulationData data)
{
    cleanupGrids(data);
    cleanupPointerArrays_block(data);
}

__global__ void cudaAdoptRemainingObjectsAndEnergies(SimulationData data)
{
    PointerArrayCompactor::adoptRemainingEntities(data.entities.energies, data.remainingEnergies);
    PointerArrayCompactor::adoptRemainingEntities(data.entities.objects, data.remainingObjects);
}

__global__ void cudaAdoptNumRemainingObjectsAndEnergies(SimulationData data)
{
    PointerArrayCompactor::adoptNumRemainingEntities_oneThread(data);
}

__global__ void cudaCleanupSpawningPointArray(SimulationData data)
{
    PointerArrayCompactor::collectRemainingEntities_block(data.entities.spawningPoints, data.remainingSpawningPoints);

    auto partition = calcSystemThreadPartition(data.remainingSpawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        data.remainingSpawningPoints.at(index)->newIndex = static_cast<uint32_t>(index);
    }
}

__global__ void cudaRemapSpawningPointIndices(SimulationData data)
{
    auto const& spawningPoints = data.entities.spawningPoints;
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (object->type != ObjectType_Cell || !object->typeData.cell.constructorAvailable) {
            continue;
        }
        auto& constructor = object->typeData.cell.constructor;
        if (!constructor.hasSpawningPoint()) {
            continue;
        }
        auto spawningPoint = constructor.spawningPointIndex < spawningPoints.getNumEntries() ? spawningPoints.at(constructor.spawningPointIndex) : nullptr;
        constructor.spawningPointIndex = spawningPoint != nullptr ? spawningPoint->newIndex : Constructor::SpawningPointIndex_Removed;
    }
}

__global__ void cudaAdoptRemainingSpawningPoints(SimulationData data)
{
    PointerArrayCompactor::adoptRemainingEntities(data.entities.spawningPoints, data.remainingSpawningPoints);
    __syncthreads();

    if (0 == threadIdx.x) {
        data.entities.spawningPoints.setNumEntries(data.remainingSpawningPoints.getNumEntries());
    }
}

__global__ void cudaCheckIfCleanupIsNecessary(SimulationData data, bool* result)
{
    if (data.entities.heap.shouldResize(0)) {
        *result = true;
    } else {
        *result = false;
    }
}

__global__ void cudaClearHeapGranules(SimulationData data)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.clearGranules();
}

__global__ void cudaMarkHeapGranulesOfObjects(SimulationData data)
{
    HeapCompactor compactor;
    compactor.init(data);

    auto partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        compactor.tryMarkAsLive(data.entities.objects.at(index), sizeof(Object));
    }
}

namespace
{
    __device__ __inline__ uint64_t getNumEntriesAfterGrouping(SimulationData const& data)
    {
        return data.entities.heap.getNumEntries() + data.entities.objects.getNumEntries() * sizeof(Object);
    }

    __device__ __inline__ Object* getGroupedObject(HeapCompactor const& compactor, SimulationData const& data, Object* object)
    {
        return reinterpret_cast<Object*>(reinterpret_cast<uint8_t*>(compactor.getNewAddress(object)) + data.entities.heap.getNumEntries());
    }
}

__global__ void cudaGroupObjects(SimulationData data)
{
    if (getNumEntriesAfterGrouping(data) > data.entities.heap.getCapacity()) {
        return;
    }
    HeapCompactor compactor;
    compactor.init(data);

    auto partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = data.entities.objects.at(index);
        auto groupedObject = getGroupedObject(compactor, data, object);
        *groupedObject = *object;
        for (int i = 0, numConnections = object->numConnections; i < numConnections; ++i) {
            groupedObject->connections[i].object = getGroupedObject(compactor, data, object->connections[i].object);
        }
        object = groupedObject;
    }
}

__global__ void cudaAdoptGroupedObjects(SimulationData data)
{
    auto numEntries = getNumEntriesAfterGrouping(data);
    if (numEntries <= data.entities.heap.getCapacity()) {
        data.entities.heap.setNumEntries(numEntries);
    }
}

namespace
{
    class MarkingVisitor
    {
    public:
        __device__ __inline__ void init(SimulationData const& data) { _compactor.init(data); }

        template <typename T>
        __device__ __inline__ T* visit(T*& pointer, uint64_t numElements = 1)
        {
            if (numElements > 0) {
                _compactor.tryMarkAsLive(pointer, numElements * sizeof(T));
            }
            return pointer;
        }

        template <typename T>
        __device__ __inline__ T* visitOnce(T*& pointer)
        {
            return _compactor.tryMarkAsLive(pointer, sizeof(T)) ? pointer : nullptr;
        }

    private:
        HeapCompactor _compactor;
    };

    class CompactionVisitor
    {
    public:
        __device__ __inline__ void init(SimulationData const& data) { _compactor.init(data); }

        template <typename T>
        __device__ __inline__ T* visit(T*& pointer, uint64_t numElements = 1)
        {
            auto origPointer = pointer;
            if (numElements > 0) {
                pointer = _compactor.getNewAddress(origPointer);
            }
            return origPointer;
        }

        template <typename T>
        __device__ __inline__ T* visitOnce(T*& pointer)
        {
            auto origPointer = visit(pointer);
            return _compactor.tryMarkAsVisited(origPointer) ? origPointer : nullptr;
        }

    private:
        HeapCompactor _compactor;
    };

    class RelocationVisitor
    {
    public:
        __device__ __inline__ void init(SimulationData const& data, uint8_t* origHeap)
        {
            _compactor.init(data);
            _heap = data.entities.heap.getArray();
            _origHeap = origHeap;
        }

        template <typename T>
        __device__ __inline__ T* visit(T*& pointer, uint64_t numElements = 1)
        {
            if (numElements > 0) {
                pointer = reinterpret_cast<T*>(_heap + (reinterpret_cast<uint8_t*>(pointer) - _origHeap));
            }
            return pointer;
        }

        template <typename T>
        __device__ __inline__ T* visitOnce(T*& pointer)
        {
            visit(pointer);
            return _compactor.tryMarkAsVisited(pointer) ? pointer : nullptr;
        }

    private:
        HeapCompactor _compactor;
        uint8_t* _heap;
        uint8_t* _origHeap;
    };

    template <typename Visitor>
    __device__ __inline__ void visitGenome(Visitor& visitor, Genome*& genomePointer)
    {
        auto genome = visitor.visitOnce(genomePointer);
        if (!genome) {
            return;
        }
        auto genes = visitor.visit(genome->genes, genome->numGenes);
        for (int i = 0, numGenes = genome->numGenes; i < numGenes; ++i) {
            auto& gene = genes[i];
            auto nodes = visitor.visit(gene.nodes, gene.numNodes);
            for (int j = 0, numNodes = gene.numNodes; j < numNodes; ++j) {
                auto& node = nodes[j];
                if (node.cellType == CellType_Memory) {
                    visitor.visit(node.cellTypeData.memory.signalEntries, node.cellTypeData.memory.numSignalEntries);
                }
            }
        }
    }

    template <typename Visitor>
    __device__ __inline__ void visitCell(Visitor& visitor, Cell& cell)
    {
        visitor.visit(cell.neuralNetwork);
        if (cell.cellType == CellType_Memory) {
            visitor.visit(cell.cellTypeData.memory.signalEntries, cell.cellTypeData.memory.numSignalEntries);
        }
        if (cell.constructorAvailable) {
            cell.constructor.offspring = nullptr;
        }
        if (auto creature = visitor.visitOnce(cell.creature)) {
            visitor.visit(creature->detectedBy, creature->detectedByCapacity);
            visitGenome(visitor, creature->genome);
        }
    }

    template <typename Visitor>
    __device__ __inline__ void visitHeapPointers(Visitor& visitor, SimulationData& data)
    {
        auto energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
        for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
            auto energy = visitor.visit(data.entities.energies.at(index));
            energy->lastAbsorbedObject = nullptr;
        }

        auto spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
        for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
            auto spawningPoint = visitor.visit(data.entities.spawningPoints.at(index));
            auto genomes = visitor.visit(spawningPoint->genomes, spawningPoint->genomesCapacity);
            for (int i = 0, numGenomes = toInt(spawningPoint->numGenomes); i < numGenomes; ++i) {
                visitGenome(visitor, genomes[i].genome);
            }
        }

        auto objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
        for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
            auto object = visitor.visit(data.entities.objects.at(index));
            for (int i = 0, numConnections = object->numConnections; i < numConnections; ++i) {
                visitor.visit(object->connections[i].object);
            }
            if (object->type == ObjectType_Cell) {
                visitCell(visitor, object->typeData.cell);
            }
        }
    }
}

__global__ void cudaMarkLiveHeapGranules(SimulationData data)
{
    MarkingVisitor visitor;
    visitor.init(data);
    visitHeapPointers(visitor, data);
}

__global__ void cudaCountLiveHeapGranules(SimulationData data)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.countLiveGranulesInSections_block();
}

__global__ void cudaCalcHeapSectionOffsets(SimulationData data, int* numWindows)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.calcSectionOffsets_oneThread();
    *numWindows = compactor.getNumWindows();
}

__global__ void cudaCalcHeapWordOffsets(SimulationData data)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.calcWordOffsets();
}

__global__ void cudaUpdateHeapPointers(SimulationData data)
{
    CompactionVisitor visitor;
    visitor.init(data);
    visitHeapPointers(visitor, data);
}

__global__ void cudaCopyLiveHeapGranulesToWindow(SimulationData data, int windowIndex)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.copyLiveGranulesToWindow(windowIndex);
}

__global__ void cudaCopyWindowToHeap(SimulationData data, int windowIndex)
{
    HeapCompactor compactor;
    compactor.init(data);
    compactor.copyWindowToHeap(windowIndex);
}

__global__ void cudaAdoptNumLiveHeapBytes(SimulationData data)
{
    HeapCompactor compactor;
    compactor.init(data);
    data.entities.heap.setNumEntries(compactor.getNumLiveBytes());
}

__global__ void cudaRelocateHeapPointers(SimulationData data, uint8_t* origHeap)
{
    RelocationVisitor visitor;
    visitor.init(data, origHeap);
    visitHeapPointers(visitor, data);
}

__global__ void cudaCopyMemory(uint64_t* target, uint64_t const* source, uint64_t numWords)
{
    auto step = toUInt64(gridDim.x) * blockDim.x;
    for (auto index = toUInt64(blockIdx.x) * blockDim.x + threadIdx.x; index < numWords; index += step) {
        target[index] = source[index];
    }
}
