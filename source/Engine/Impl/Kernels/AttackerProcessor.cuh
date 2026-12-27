#pragma once

#include <Data/CellTypeConstants.h>
#include <Data/SimulationParameters.h>

#include "NeuronProcessor.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "RawEnergyHelper.cuh"
#include "SimulationStatistics.cuh"

class AttackerProcessor
{
public:
#ifdef USE_WEBGPU
    // Collects the targets for process in an own kernel, which is faster because it does not use atomic operations on the entities
    __inline__ __device__ static void findTargets(SimulationData& data);
#endif
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);

private:
    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, CellTypeOperation const& operation);

    __inline__ __device__ static bool isAttacking(SimulationData& data, Object* object);

    template <typename ExecFunc>
    __inline__ __device__ static void executeForEachTarget(SimulationData& data, Object* object, ExecFunc const& execFunc);
    __inline__ __device__ static bool isAttackable(Object* object, Object* otherObject);
    __inline__ __device__ static bool isVisible(SimulationData& data, Object* object, Object* otherObject);

    __inline__ __device__ static float calcAttackableEnergy(Cell* cell);
    __inline__ __device__ static float absorbAttackableEnergy(Cell* cell, float energy);
    __inline__ __device__ static float absorbEnergy(float* energy, float maxEnergy);

    __inline__ __device__ static int countDefenderCells(SimulationStatistics& statistics, Object* object);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

#ifdef USE_WEBGPU
__device__ __inline__ void AttackerProcessor::findTargets(SimulationData& data)
{
    auto& operations = data.cellTypeOperations[CellType_Attacker];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto& operation = operations.at(i);
        auto firstTargetIndex = -1;
        if (isAttacking(data, operation.object)) {
            executeForEachTarget(data, operation.object, [&](Object* otherObject) {
                if (!isVisible(data, operation.object, otherObject)) {
                    return;
                }
                auto targetIndex = data.attackerTargets.tryAddEntry({otherObject, firstTargetIndex});
                if (targetIndex != -1) {
                    firstTargetIndex = targetIndex;
                }
            });
        }
        operation.preparedData = firstTargetIndex;
    }
}
#endif

__device__ __inline__ void AttackerProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Attacker];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        processCell(data, result, operations.at(i));
    }
}

__device__ __inline__ bool AttackerProcessor::isAttacking(SimulationData& data, Object* object)
{
    return !object->isStatic() && NeuronProcessor::isManuallyTriggered(data, object)
        && object->typeData.cell.getRawEnergy() < SimulationParameters::attackerMaxRawEnergyThreshold;
}

template <typename ExecFunc>
__device__ __inline__ void AttackerProcessor::executeForEachTarget(SimulationData& data, Object* object, ExecFunc const& execFunc)
{
    data.objectGrid.executeForEach(object->pos, cudaSimulationParameters.attackerRadius.value[object->color], object->detached(), [&](auto const& otherObject) {
        if (isAttackable(object, otherObject)) {
            execFunc(otherObject);
        }
    });
}

__device__ __inline__ bool AttackerProcessor::isAttackable(Object* object, Object* otherObject)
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
        // Do not attack offspring
        if (otherCell.creature->ancestorId == cell.creature->id) {
            return false;
        }
        if (!otherCell.creature->isDetectedBy(static_cast<uint16_t>(cell.creature->id & 0xffff), otherObject->color)) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

__device__ __inline__ bool AttackerProcessor::isVisible(SimulationData& data, Object* object, Object* otherObject)
{
    return !ObjectConnectionProcessor::existsOwnIntersectingObjectInBetween(data, object, otherObject);
}

__device__ __inline__ void AttackerProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, CellTypeOperation const& operation)
{
    auto object = operation.object;
    auto const& cell = &object->typeData.cell;
    if (isAttacking(data, object)) {

        auto attackerEnergyCost = ParameterCalculator::calcParameter(cudaSimulationParameters.attackerEnergyCost, data, object->pos, object->color);
        auto cellMinEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, object->color);
        if (cell->usableEnergy - attackerEnergyCost < cellMinEnergy) {
            cell->neuralActivity.signals[Channels::AttackerSuccess] = 0;
            return;
        }

        auto const& attackerMode = cell->cellTypeData.attacker.mode;

        auto sumEnergyToTransfer = 0.0f;
        auto gainRawEnergy = [&](float energy, uint8_t preyColor) {
            RawEnergyHelper::add(*cell, preyColor, energy);
            sumEnergyToTransfer += energy;
        };

        // Only attack other cells which are in a visible cone with respect to the attack cell (expensive, should be checked last)
        auto canAttack = [&](Object* otherObject) {
#ifdef USE_WEBGPU
            return true;  // Already checked by findTargets
#else
            return isVisible(data, object, otherObject);
#endif
        };
        auto attack = [&](Object* otherObject) {
            // Attack Free Cell
            if (attackerMode == AttackerMode_FreeCell) {
                auto const& otherFreeCell = &otherObject->typeData.freeCell;

                // Calc base energy for attacking
                auto energyToTransfer =
                    atomicAdd(&otherFreeCell->energy, 0) * min(1.0f, cudaSimulationParameters.attackerStrength.value * TIMESTEPS_PER_CELL_FUNCTION);

                if (energyToTransfer < 0) {
                    return;
                }

                // Evaluate food chain color matrix
                auto color = calcMod(object->color, MAX_COLORS);
                auto otherColor = calcMod(otherObject->color, MAX_COLORS);
                energyToTransfer *=
                    ParameterCalculator::calcParameter(cudaSimulationParameters.attackerFoodChainColorMatrix, data, object->pos, color, otherColor);

                if (energyToTransfer > NEAR_ZERO && canAttack(otherObject)) {
                    otherFreeCell->event = CellEvent_Attacked;
                    otherFreeCell->eventCounter = AttackedEventDuration;
                    otherFreeCell->eventPos = object->pos;

                    // Absorb energy from attacked cell
                    auto origEnergy = atomicAdd(&otherFreeCell->energy, -energyToTransfer);
                    if (origEnergy > energyToTransfer) {
                        gainRawEnergy(energyToTransfer, otherObject->color);
                    }

                    // Revert
                    else {
                        atomicAdd(&otherFreeCell->energy, energyToTransfer);
                    }
                }
            }

            // Attack Cell
            else if (attackerMode == AttackerMode_Creature) {
                auto const& otherCell = &otherObject->typeData.cell;
                // Calculate energy gain
                auto energyToTransfer =
                    calcAttackableEnergy(otherCell) * min(1.0f, cudaSimulationParameters.attackerStrength.value * TIMESTEPS_PER_CELL_FUNCTION);

                auto color = calcMod(object->color, MAX_COLORS);
                auto otherColor = calcMod(otherObject->color, MAX_COLORS);

                // Evaluate defender strength
                auto numDefenderCells = countDefenderCells(statistics, otherObject);
                auto defendStrength =
                    numDefenderCells == 0 ? 1.0f : powf(cudaSimulationParameters.defenderAntiAttackerStrength.value[color] + 1.0f, numDefenderCells);
                energyToTransfer /= defendStrength;

                // Evaluate food chain color matrix
                energyToTransfer *=
                    ParameterCalculator::calcParameter(cudaSimulationParameters.attackerFoodChainColorMatrix, data, object->pos, color, otherColor);

                // Evaluate lineage
                if (cell->creature->isSameLineage(otherCell->creature)) {
                    energyToTransfer *= (1.0f - cudaSimulationParameters.attackerRelatedLineageProtection.value[object->color]);
                }

                // There is a slight systematic disadvantage for smaller creatures. This factor balances that out.
                if (otherCell->creature->numCells > cell->creature->numCells) {
                    energyToTransfer *=
                        1.0f - ParameterCalculator::calcParameter(cudaSimulationParameters.attackerSizeProtection, data, object->pos, otherColor);
                }

                if (energyToTransfer > NEAR_ZERO && canAttack(otherObject)) {

                    // Notify attacked cell
                    otherCell->event = CellEvent_Attacked;
                    otherCell->eventCounter = AttackedEventDuration;
                    otherCell->eventPos = object->pos;

                    // Absorb energy from attacked cell
                    gainRawEnergy(absorbAttackableEnergy(otherCell, energyToTransfer), otherObject->color);
                }
            }
        };
#ifdef USE_WEBGPU
        for (int i = operation.preparedData; i != -1;) {
            auto const& target = data.attackerTargets.at(i);
            attack(target.object);
            i = target.nextTargetIndex;
        }
#else
        executeForEachTarget(data, object, attack);
#endif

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

__inline__ __device__ int AttackerProcessor::countDefenderCells(SimulationStatistics& statistics, Object* object)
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
