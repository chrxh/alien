#include <cooperative_groups.h>

#include "GeneGraphProcessor.cuh"
#include "MutationProcessor.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "TestKernels.cuh"

#ifdef USE_WEBGPU
// Followed by the kernels that apply the mutations
__global__ void cudaTestPrepareMutation(SimulationData data, uint64_t objectId)
{
    if (blockIdx.x > 0) {
        return;
    }
    data.processMemory.reset();
    data.genomeMutations.setMemory(data.processMemory.getTypedSubArray<GenomeMutation>(1), 1);
    data.mutatedGenomes.setMemory(data.processMemory.getTypedSubArray<Genome*>(1), 1);

    auto& objects = data.entities.objects;
    for (int index = 0; index < objects.getNumEntries(); ++index) {
        auto object = objects.at(index);
        if (object->id == objectId) {
            auto creature = object->typeData.cell.creature;
            data.genomeMutations.tryAddEntry({creature, creature->genome, 0.0f});
        }
    }
}
#else
__global__ void cudaTestMutate(SimulationData data, SimulationStatistics statistics, uint64_t objectId)
{
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto block = cooperative_groups::this_thread_block();
    auto laneId = block.thread_rank();

    auto& objects = data.entities.objects;
    auto partition = calcBlockPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
        auto& object = objects.at(index);

        __shared__ bool shouldMutate;
        if (laneId == 0) {
            DEVICE_CHECK(object->type == ObjectType_Cell);
            shouldMutate = (object->id == objectId);
        }
        block.sync();

        if (shouldMutate) {
            MutationProcessor::applyMutations(data, statistics, object->typeData.cell.creature, object->typeData.cell.creature->genome);
            if (laneId == 0) {
                object->typeData.cell.creature->updateGenomeColorBitset();
            }
        }
        block.sync();
    }
}
#endif

__global__ void cudaTestVoidUnreachableNodes(SimulationData data, uint64_t objectId)
{
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto block = cooperative_groups::this_thread_block();
    auto laneId = block.thread_rank();

    auto& objects = data.entities.objects;
    auto partition = calcBlockPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
        auto& object = objects.at(index);

        __shared__ bool shouldProcess;
        if (laneId == 0) {
            DEVICE_CHECK(object->type == ObjectType_Cell);
            shouldProcess = (object->id == objectId);
        }
        block.sync();

        if (shouldProcess) {
            GeneGraphProcessor::voidNodesUnreachableFromLastNode(data, object->typeData.cell.creature->genome);
        }
        block.sync();
    }
}

__global__ void cudaTestRemoveUnreachableGenesFromRoot(SimulationData data, uint64_t objectId)
{
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto block = cooperative_groups::this_thread_block();
    auto laneId = block.thread_rank();

    auto& objects = data.entities.objects;
    auto partition = calcBlockPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
        auto& object = objects.at(index);

        __shared__ bool shouldProcess;
        if (laneId == 0) {
            DEVICE_CHECK(object->type == ObjectType_Cell);
            shouldProcess = (object->id == objectId);
        }
        block.sync();

        if (shouldProcess) {
            GeneGraphProcessor::removeUnreachableGenesFromRoot(data, object->typeData.cell.creature->genome);
        }
        block.sync();
    }
}

__global__ void cudaTestRemoveGeneCycles(SimulationData data, uint64_t objectId)
{
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto block = cooperative_groups::this_thread_block();
    auto laneId = block.thread_rank();

    auto& objects = data.entities.objects;
    auto partition = calcBlockPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
        auto& object = objects.at(index);

        __shared__ bool shouldProcess;
        if (laneId == 0) {
            DEVICE_CHECK(object->type == ObjectType_Cell);
            shouldProcess = (object->id == objectId);
        }
        block.sync();

        if (shouldProcess) {
            GeneGraphProcessor::removeCyclesNotThroughRoot(data, object->typeData.cell.creature->genome);
        }
        block.sync();
    }
}

__global__ void cudaTestLimitGenesWithSeparation(SimulationData data, uint64_t objectId)
{
    CHECK_BLOCK_SIZE(NEURAL_NET_INPUTS);

    auto block = cooperative_groups::this_thread_block();
    auto laneId = block.thread_rank();

    auto& objects = data.entities.objects;
    auto partition = calcBlockPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; ++index) {
        auto& object = objects.at(index);

        __shared__ bool shouldProcess;
        if (laneId == 0) {
            DEVICE_CHECK(object->type == ObjectType_Cell);
            shouldProcess = (object->id == objectId);
        }
        block.sync();

        if (shouldProcess) {
            GeneGraphProcessor::limitGenesWithSeparation(data, object->typeData.cell.creature->genome);
        }
        block.sync();
    }
}

__global__ void cudaTestCreateConnection(SimulationData data, uint64_t objectId1, uint64_t objectId2)
{
    DEVICE_CHECK(blockDim.x == 1 && gridDim.x == 1);

    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());
    Object* object1 = nullptr;
    Object* object2 = nullptr;
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->id == objectId1) {
            object1 = object;
        }
        if (object->id == objectId2) {
            object2 = object;
        }
    }

    if (object1 != nullptr && object2 != nullptr) {
        data.objectGrid.reset();
        data.energyParticleGrid.reset();
        data.processMemory.reset();

        // Heuristics
        auto maxStructureOperations = 1000 + data.entities.objects.getNumEntries() / 2;
        auto maxCellTypeOperations = data.entities.objects.getNumEntries();

        data.structuralOperations.setMemory(data.processMemory.getTypedSubArray<StructuralOperation>(maxStructureOperations), maxStructureOperations);
        for (int i = CellType_Base; i < CellType_Count; ++i) {
            data.cellTypeOperations[i].setMemory(data.processMemory.getTypedSubArray<CellTypeOperation>(maxCellTypeOperations), maxCellTypeOperations);
        }
        data.entities.saveNumEntries();

        ObjectConnectionProcessor::scheduleAddConnectionPair(data, object1, object2);
        data.structuralOperations.saveNumEntries();
        ObjectConnectionProcessor::processAddOperations(data);
    }
}

__global__ void cudaTestCreateConnectionWithAbsAngle(
    SimulationData data,
    uint64_t objectId1,
    uint64_t objectId2,
    float desiredDistance,
    float desiredAbsAngle1,
    float desiredAbsAngle2)
{
    DEVICE_CHECK(blockDim.x == 1 && gridDim.x == 1);

    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());
    Object* object1 = nullptr;
    Object* object2 = nullptr;
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->id == objectId1) {
            object1 = object;
        }
        if (object->id == objectId2) {
            object2 = object;
        }
    }

    if (object1 != nullptr && object2 != nullptr) {
        ObjectConnectionProcessor::tryAddConnectionWithAbsAngle(data, object1, object2, desiredDistance, desiredAbsAngle1, desiredAbsAngle2);
    }
}

namespace
{
    __device__ bool isEnergyValid(float energy)
    {
        return energy >= 0.0f && isfinite(energy);
    }

    __device__ bool isGenomeValid(SimulationData const& data, Genome* genome)
    {
        if (genome != nullptr) {
            if (!isPointerValid(genome, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                return false;
            } else {

                // Validate genes pointer
                if (genome->numGenes > 0) {
                    if (!isPointerValid(genome->genes, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                        return false;
                    } else {
                        // Validate each gene's nodes pointer and memory node entries
                        for (int geneIdx = 0; geneIdx < genome->numGenes; ++geneIdx) {
                            auto& gene = genome->genes[geneIdx];
                            if (gene.numNodes > 0) {
                                if (!isPointerValid(gene.nodes, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                                    return false;
                                } else {
                                    // Validate memory entries for memory nodes
                                    for (int nodeIdx = 0; nodeIdx < gene.numNodes; ++nodeIdx) {
                                        auto& node = gene.nodes[nodeIdx];
                                        if (node.cellType == CellType_Memory) {
                                            if (node.cellTypeData.memory.numSignalEntries > 0) {
                                                auto signalEntries = node.cellTypeData.memory.signalEntries;
                                                if (!isPointerValid(signalEntries, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                                                    return false;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return true;
    }
}

__global__ void cudaTestIsDataValid(SimulationData data, bool* result)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        if (auto& object = objects.at(index)) {

            if (isPointerValid(object, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                if (object->numConnections > MAX_OBJECT_CONNECTIONS) {
                    *result = false;
                    continue;
                }

                if (object->type == ObjectType_Cell) {
                    *result &= isEnergyValid(object->typeData.cell.usableEnergy);
                    for (auto const& rawEnergy : object->typeData.cell.rawEnergies) {
                        *result &= isEnergyValid(rawEnergy);
                    }
                    if (object->typeData.cell.constructorAvailable) {
                        *result &= isEnergyValid(object->typeData.cell.constructor.reservedEnergy);
                    }
                    if (object->typeData.cell.cellType == CellType_Depot) {
                        *result &= isEnergyValid(object->typeData.cell.cellTypeData.depot.storedUsableEnergy);
                    }
                    if (object->typeData.cell.cellType == CellType_Digestor) {
                        *result &= isEnergyValid(object->typeData.cell.cellTypeData.digestor.byproductEnergy);
                    }
                    if (object->typeData.cell.cellType == CellType_Memory) {
                        if (object->typeData.cell.cellTypeData.memory.numSignalEntries > 0) {
                            auto signalEntries = object->typeData.cell.cellTypeData.memory.signalEntries;
                            *result &= isPointerValid(signalEntries, data.entities.heap.getArray(), data.entities.heap.getCapacity());
                        }
                    }

                    if (object->typeData.cell.neuralNetwork != nullptr) {
                        *result &= isPointerValid(object->typeData.cell.neuralNetwork, data.entities.heap.getArray(), data.entities.heap.getCapacity());
                    }

                    if (object->typeData.cell.creature != nullptr) {
                        if (!isPointerValid(object->typeData.cell.creature, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
                            *result = false;
                        } else {
                            *result &= isGenomeValid(data, object->typeData.cell.creature->genome);
                        }
                    }
                }
                if (object->type == ObjectType_FreeCell) {
                    *result &= isEnergyValid(object->typeData.freeCell.energy);
                }

                for (int i = 0; i < object->numConnections; ++i) {
                    auto connectedObject = object->connections[i].object;
                    auto connectedObjectValid = isPointerValid(connectedObject, data.entities.heap.getArray(), data.entities.heap.getCapacity());
                    *result &= connectedObjectValid;
                    if (!connectedObjectValid) {
                        continue;
                    }
                    if (connectedObject->numConnections > MAX_OBJECT_CONNECTIONS) {
                        *result = false;
                        continue;
                    }

                    auto displacement = connectedObject->pos - object->pos;
                    data.world.correctDirection(displacement);
                    auto actualDistance = Math::length(displacement);
                    *result &= actualDistance <= 14.0f;

                    auto connectionOnOtherSideFound = false;
                    for (int j = 0; j < connectedObject->numConnections; ++j) {
                        auto connectedConnectedObject = connectedObject->connections[j].object;
                        if (object == connectedConnectedObject) {
                            connectionOnOtherSideFound = true;
                            break;
                        }
                    }
                    *result &= connectionOnOtherSideFound;
                }
            } else {
                *result = false;
            }
        }
    }

    auto& spawningPoints = data.entities.spawningPoints;
    auto spawningPointPartition = calcSystemThreadPartition(spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = spawningPoints.at(index);
        if (!isPointerValid(spawningPoint, data.entities.heap.getArray(), data.entities.heap.getCapacity())) {
            *result = false;
            continue;
        }
        if (spawningPoint->numGenomes > spawningPoint->genomesCapacity
            || (spawningPoint->numGenomes > 0 && !isPointerValid(spawningPoint->genomes, data.entities.heap.getArray(), data.entities.heap.getCapacity()))) {
            *result = false;
            continue;
        }
        for (int i = 0; i < toInt(spawningPoint->numGenomes); ++i) {
            *result &= isGenomeValid(data, spawningPoint->genomes[i].genome);
        }
    }
}
