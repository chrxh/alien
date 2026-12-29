#pragma once

#include <Data/CellTypeConstants.h>
#include <Data/SimulationParameters.h>

#include "NeuronProcessor.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "RawEnergyHelper.cuh"
#include "SensorDetectionHelper.cuh"
#include "SimulationStatistics.cuh"

class AttackerProcessor
{
public:
    // Collect the targets for process. They do not modify the objects, which makes them considerably faster on WebGPU.
    __inline__ __device__ static void findTargets(SimulationData& data);
    __inline__ __device__ static void excludeHiddenTargets(SimulationData& data);  // Keeps only targets in a visible cone with respect to the attacker
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);

private:
    static int constexpr MaxScanParts = 16;

    // The surrounding of an attacker is scanned by several threads, each of them has an own list of targets
    struct ScanPart
    {
        int index;
        int numParts;
    };
    __inline__ __device__ static int calcNumScanParts(SimulationData& data);
    template <typename ExecFunc>
    __inline__ __device__ static void executeForEachScanPart(SimulationData& data, ExecFunc const& execFunc);
    template <typename ExecFunc>
    __inline__ __device__ static void executeForEachTarget(SimulationData& data, int operationIndex, int numParts, ExecFunc const& execFunc);
    __inline__ __device__ static bool hasTargets(SimulationData& data, int operationIndex, int numParts);

    __inline__ __device__ static bool isAttacking(SimulationData& data, Object* object);

    __inline__ __device__ static int findTargets(SimulationData& data, Object* object, ScanPart const& part);
    __inline__ __device__ static void excludeHiddenTargets(SimulationData& data, Object* object, int operationIndex, ScanPart const& part);
    __inline__ __device__ static bool isAttackable(SimulationData& data, Object* object, Object* otherObject);
    __inline__ __device__ static float calcEnergyFraction(SimulationData& data, Object* object, Object* otherObject);

    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object, int operationIndex);
    __inline__ __device__ static float attackFreeCell(Object* object, AttackerTarget const& target);
    __inline__ __device__ static float attackCell(Object* object, AttackerTarget const& target);

    __inline__ __device__ static float calcAttackableEnergy(Cell* cell);
    __inline__ __device__ static float absorbAttackableEnergy(Cell* cell, float energy);
    __inline__ __device__ static float absorbEnergy(float* energy, float maxEnergy);

    __inline__ __device__ static int countDefenderCells(Object* object);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void AttackerProcessor::findTargets(SimulationData& data)
{
    executeForEachScanPart(data, [&](Object* object, int operationIndex, ScanPart const& part) {
        data.firstAttackerTargets.at(operationIndex * part.numParts + part.index) = findTargets(data, object, part);
    });
}

__device__ __inline__ void AttackerProcessor::excludeHiddenTargets(SimulationData& data)
{
    executeForEachScanPart(data, [&](Object* object, int operationIndex, ScanPart const& part) {
        if (isAttacking(data, object) && hasTargets(data, operationIndex, part.numParts)) {
            excludeHiddenTargets(data, object, operationIndex, part);
        }
    });
}

__device__ __inline__ void AttackerProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Attacker];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        processCell(data, result, operations.at(i).object, i);
    }
}

__device__ __inline__ int AttackerProcessor::calcNumScanParts(SimulationData& data)
{
    auto numOperations = max(1, data.cellTypeOperations[CellType_Attacker].getNumEntries());
    return max(1, min(MaxScanParts, data.firstAttackerTargets.getSize() / numOperations));
}

template <typename ExecFunc>
__device__ __inline__ void AttackerProcessor::executeForEachScanPart(SimulationData& data, ExecFunc const& execFunc)
{
    auto& operations = data.cellTypeOperations[CellType_Attacker];
    auto numParts = calcNumScanParts(data);
    auto partition = calcSystemThreadPartition(operations.getNumEntries() * numParts);
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto operationIndex = i / numParts;
        execFunc(operations.at(operationIndex).object, operationIndex, ScanPart{i % numParts, numParts});
    }
}

template <typename ExecFunc>
__device__ __inline__ void AttackerProcessor::executeForEachTarget(SimulationData& data, int operationIndex, int numParts, ExecFunc const& execFunc)
{
    for (int part = 0; part < numParts; ++part) {
        for (int i = data.firstAttackerTargets.at(operationIndex * numParts + part); i != -1;) {
            auto& target = data.attackerTargets.at(i);
            execFunc(target);
            i = target.nextTargetIndex;
        }
    }
}

__device__ __inline__ bool AttackerProcessor::hasTargets(SimulationData& data, int operationIndex, int numParts)
{
    for (int part = 0; part < numParts; ++part) {
        if (data.firstAttackerTargets.at(operationIndex * numParts + part) != -1) {
            return true;
        }
    }
    return false;
}

__device__ __inline__ bool AttackerProcessor::isAttacking(SimulationData& data, Object* object)
{
    return !object->isStatic() && NeuronProcessor::isManuallyTriggered(data, object)
        && object->typeData.cell.getRawEnergy() < SimulationParameters::attackerMaxRawEnergyThreshold;
}

// Returns the index of the first target or -1
__device__ __inline__ int AttackerProcessor::findTargets(SimulationData& data, Object* object, ScanPart const& part)
{
    auto result = -1;
    if (!isAttacking(data, object)) {
        return result;
    }
    auto radius = cudaSimulationParameters.attackerRadius.value[object->color];
    data.objectGrid.executeForEach(object->pos, radius, object->detached(), part.index, part.numParts, [&](auto const& otherObject) {
        if (!isAttackable(data, object, otherObject)) {
            return;
        }
        auto energyFraction = calcEnergyFraction(data, object, otherObject);
        if (energyFraction <= 0) {
            return;
        }
        auto targetIndex = data.attackerTargets.tryAddEntry({otherObject, result, energyFraction});
        if (targetIndex != -1) {
            result = targetIndex;
        }
    });
    return result;
}

__device__ __inline__ void AttackerProcessor::excludeHiddenTargets(SimulationData& data, Object* object, int operationIndex, ScanPart const& part)
{
    auto radius = cudaSimulationParameters.attackerRadius.value[object->color];
    ObjectConnectionProcessor::executeForEachViewBlockingConnection(
        data, object, radius, part.index, part.numParts, [&](Object* nearObject, Object* connectedNearObject) {
            executeForEachTarget(data, operationIndex, part.numParts, [&](AttackerTarget& target) {
                if (nearObject != target.object && Math::crossing(nearObject->pos, connectedNearObject->pos, object->pos, target.object->pos)) {
                    target.energyFraction = 0;
                }
            });
        });
}

__device__ __inline__ bool AttackerProcessor::isAttackable(SimulationData& data, Object* object, Object* otherObject)
{
    if (otherObject->isStatic()) {
        return false;
    }
    auto& cell = object->typeData.cell;
    auto const& attacker = cell.cellTypeData.attacker;
    if (attacker.mode == AttackerMode_FreeCell) {
        if (otherObject->type != ObjectType_FreeCell) {
            return false;
        }

        // Filter by color restriction
        if (!((attacker.modeData.attackFreeCell.restrictToColors >> otherObject->color) & 1)) {
            return false;
        }
    } else if (attacker.mode == AttackerMode_Creature) {
        if (otherObject->type != ObjectType_Cell) {
            return false;
        }
        auto& otherCell = otherObject->typeData.cell;
        if (cell.isSameCreature(&otherCell)) {
            return false;
        }
        if (!SensorDetectionHelper::isDetected(data, otherCell.creature, cell.creature, otherObject->color)) {
            return false;
        }
        // Do not attack offspring
        if (otherCell.creature->ancestorId == cell.creature->id) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

// Fraction of the energy of the other object that is transferred by an attack
__device__ __inline__ float AttackerProcessor::calcEnergyFraction(SimulationData& data, Object* object, Object* otherObject)
{
    auto color = calcMod(object->color, MAX_COLORS);
    auto otherColor = calcMod(otherObject->color, MAX_COLORS);

    auto result = min(1.0f, cudaSimulationParameters.attackerStrength.value * TIMESTEPS_PER_CELL_FUNCTION);

    // Evaluate food chain color matrix
    result *= ParameterCalculator::calcParameter(cudaSimulationParameters.attackerFoodChainColorMatrix, data, object->pos, color, otherColor);

    if (otherObject->type == ObjectType_Cell) {
        auto const& creature = object->typeData.cell.creature;
        auto const& otherCreature = otherObject->typeData.cell.creature;

        // Evaluate defender strength
        auto numDefenderCells = countDefenderCells(otherObject);
        if (numDefenderCells > 0) {
            result /= powf(cudaSimulationParameters.defenderAntiAttackerStrength.value[color] + 1.0f, numDefenderCells);
        }

        // Evaluate lineage
        if (creature->isSameLineage(otherCreature)) {
            result *= 1.0f - cudaSimulationParameters.attackerRelatedLineageProtection.value[object->color];
        }

        // There is a slight systematic disadvantage for smaller creatures. This factor balances that out.
        if (otherCreature->numCells > creature->numCells) {
            result *= 1.0f - ParameterCalculator::calcParameter(cudaSimulationParameters.attackerSizeProtection, data, object->pos, otherColor);
        }
    }
    return result;
}

__device__ __inline__ void AttackerProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object, int operationIndex)
{
    auto const& cell = &object->typeData.cell;
    if (isAttacking(data, object)) {

        auto attackerEnergyCost = ParameterCalculator::calcParameter(cudaSimulationParameters.attackerEnergyCost, data, object->pos, object->color);
        auto cellMinEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, object->color);
        if (cell->usableEnergy - attackerEnergyCost < cellMinEnergy) {
            cell->neuralActivity.signals[Channels::AttackerSuccess] = 0;
            return;
        }

        auto sumEnergyToTransfer = 0.0f;
        executeForEachTarget(data, operationIndex, calcNumScanParts(data), [&](AttackerTarget const& target) {
            if (target.energyFraction <= 0) {
                return;
            }
            auto energyToTransfer = target.object->type == ObjectType_FreeCell ? attackFreeCell(object, target) : attackCell(object, target);
            RawEnergyHelper::add(*cell, target.object->color, energyToTransfer);
            sumEnergyToTransfer += energyToTransfer;
        });

        // Energy gain
        if (sumEnergyToTransfer > NEAR_ZERO) {
            statistics.addAttackedEnergy(cell->creature->lineageId, cell->creature->genomeColorBitset, sumEnergyToTransfer);

            cell->event = CellEvent_Attacking;
            cell->eventCounter = AttackingEventDuration;
        }

        // Radiation
        if (attackerEnergyCost > 0) {
            EnergyProcessor::radiate(data, object, attackerEnergyCost);
        }

        // Output (signal is already present since attacker can only be manually triggered)
        cell->neuralActivity.signals[Channels::AttackerSuccess] = min(1.0f, max(0.0f, sumEnergyToTransfer / 10));
    }
}

__device__ __inline__ float AttackerProcessor::attackFreeCell(Object* object, AttackerTarget const& target)
{
    auto& freeCell = target.object->typeData.freeCell;
    auto energyToTransfer = alienAtomicRead(&freeCell.energy) * target.energyFraction;
    if (energyToTransfer <= NEAR_ZERO) {
        return 0.0f;
    }

    freeCell.event = CellEvent_Attacked;
    freeCell.eventCounter = AttackedEventDuration;
    freeCell.eventPos = object->pos;

    auto origEnergy = atomicAdd(&freeCell.energy, -energyToTransfer);
    if (origEnergy > energyToTransfer) {
        return energyToTransfer;
    }

    // Revert
    atomicAdd(&freeCell.energy, energyToTransfer);
    return 0.0f;
}

__device__ __inline__ float AttackerProcessor::attackCell(Object* object, AttackerTarget const& target)
{
    auto& cell = target.object->typeData.cell;
    auto energyToTransfer = calcAttackableEnergy(&cell) * target.energyFraction;
    if (energyToTransfer <= NEAR_ZERO) {
        return 0.0f;
    }

    cell.event = CellEvent_Attacked;
    cell.eventCounter = AttackedEventDuration;
    cell.eventPos = object->pos;

    return absorbAttackableEnergy(&cell, energyToTransfer);
}

__inline__ __device__ float AttackerProcessor::calcAttackableEnergy(Cell* cell)
{
    auto result = alienAtomicRead(&cell->usableEnergy);
    if (cell->cellType == CellType_Depot) {
        result += alienAtomicRead(&cell->cellTypeData.depot.storedUsableEnergy);
    }
    if (cell->constructorAvailable) {
        result += alienAtomicRead(&cell->constructor.reservedEnergy);
    }
    return result;
}

__inline__ __device__ float AttackerProcessor::absorbAttackableEnergy(Cell* cell, float energy)
{
    auto result = 0.0f;
    if (cell->cellType == CellType_Depot) {
        result += absorbEnergy(&cell->cellTypeData.depot.storedUsableEnergy, energy);
    }
    if (result < energy && cell->constructorAvailable) {
        result += absorbEnergy(&cell->constructor.reservedEnergy, energy - result);
    }
    if (result < energy) {
        result += absorbEnergy(&cell->usableEnergy, energy - result);
    }
    return result;
}

__inline__ __device__ float AttackerProcessor::absorbEnergy(float* energy, float maxEnergy)
{
    auto energyToTransfer = min(alienAtomicRead(energy), maxEnergy);
    if (energyToTransfer <= NEAR_ZERO) {
        return 0.0f;
    }
    auto origEnergy = atomicAdd(energy, -energyToTransfer);
    if (origEnergy > energyToTransfer - NEAR_ZERO) {
        return energyToTransfer;
    }

    atomicAdd(energy, energyToTransfer);
    return 0.0f;
}

__inline__ __device__ int AttackerProcessor::countDefenderCells(Object* object)
{
    int result = 0;
    if (object->typeData.cell.cellType == CellType_Defender && object->typeData.cell.cellTypeData.defender.mode == DefenderMode_DefendAgainstAttacker) {
        ++result;
    }
    for (int i = 0; i < object->numConnections; ++i) {
        auto connectedObject = object->connections[i].object;
        if (connectedObject->type != ObjectType_Cell) {
            continue;
        }
        if (connectedObject->typeData.cell.cellType == CellType_Defender
            && connectedObject->typeData.cell.cellTypeData.defender.mode == DefenderMode_DefendAgainstAttacker) {
            ++result;
        }
    }
    return result;
}
