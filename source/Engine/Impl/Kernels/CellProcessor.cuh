#pragma once

#include <Data/CellTypeConstants.h>

#include "ConstructorHelper.cuh"
#include "MuscleProcessor.cuh"

class CellProcessor
{
public:
    __inline__ __device__ static void collectCellTypeOperations(SimulationData& data);
    __inline__ __device__ static bool isCellReady(SimulationData& data, Object* object);

    __inline__ __device__ static void updateCellState_substep1(SimulationData& data);
    __inline__ __device__ static void updateCellState_substep2(SimulationData& data);

    __inline__ __device__ static void updateCellEvents(SimulationData& data);

    __inline__ __device__ static void calcEnergyFlow(SimulationData& data);  // Prepares performEnergyFlow without changing the objects
    __inline__ __device__ static void performEnergyFlow(SimulationData& data);

    __inline__ __device__ static void decay(SimulationData& data, bool isPreview);

private:
    __inline__ __device__ static void aging(SimulationData& data, Object* object);

    struct HeadUpdate
    {
        uint32_t id;
        float frontAngle;
    };
    __inline__ __device__ static int getTimestepSinceHeadUpdate(SimulationData& data);
    __inline__ __device__ static CellState cellStateTransition_calcFutureState(Object* object, int timestepSinceHeadUpdate);
    __inline__ __device__ static void cellStateTransition_applyNextState(Object* object);
    __inline__ __device__ static HeadUpdate headUpdate_calcFutureValue(Object* object, int timestepSinceHeadUpdate);
    __inline__ __device__ static void headUpdate_applyFutureValue(Object* object, int timestepSinceHeadUpdate);

    __inline__ __device__ static int calcTimestepForEnergyFlow(SimulationData& data);
    __inline__ __device__ static Object* getConnectedObjectForEnergyFlow(Object* object, int timestep);
    __inline__ __device__ static float calcUsableEnergyFlow(Object* object, Object* connectedObject);
    __inline__ __device__ static bool canRawEnergyFlowIntoDigestor(Object* object, Object* connectedObject);
    __inline__ __device__ static void performRawEnergyFlowIntoDigestor(Object* object, Object* connectedObject);
    __inline__ __device__ static void calcAcceptedRawEnergyColors(Object* digestor, bool* acceptedColors);
    __inline__ __device__ static float getMaxRawEnergyFlow(Object* digestor);
    __inline__ __device__ static float getRetainedRawEnergyFraction(Digestor const& digestor, Digestor const& connectedDigestor);

    __inline__ __device__ static float getInitialAngelSpan(Object* cell, int connectionIndex1, int connectionIndex2);
    __inline__ __device__ static float getInitialAngelSpan(Object* cell, Object* connectedObject1, Object* connectedObject2);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__inline__ __device__ void CellProcessor::collectCellTypeOperations(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);

        if (object->type == ObjectType_Cell && object->typeData.cell.cellType != CellType_Base) {
            if (object->typeData.cell.cellType == CellType_Detonator) {
                auto state = object->typeData.cell.cellTypeData.detonator.state;
                auto isShockWaveRunning = state == DetonatorState_Exploded && object->typeData.cell.eventCounter > 0;
                if (state == DetonatorState_Activated || isShockWaveRunning || (state == DetonatorState_Ready && isCellReady(data, object))) {
                    data.cellTypeOperations[object->typeData.cell.cellType].tryAddEntry(CellTypeOperation{object});
                }
            } else if (isCellReady(data, object)) {
                data.cellTypeOperations[object->typeData.cell.cellType].tryAddEntry(CellTypeOperation{object});
            }
        }
    }
}

__inline__ __device__ bool CellProcessor::isCellReady(SimulationData& data, Object* object)
{
    return object->typeData.cell.cellState != CellState_UnderConstruction && object->typeData.cell.cellState != CellState_BeingActivated
        && object->typeData.cell.activationTime == 0;
}

// Neighbor cells still need the old values, therefore the changes are applied in the next substep. Most cells do not change in a timestep.
__inline__ __device__ void CellProcessor::updateCellState_substep1(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());
    auto timestepSinceHeadUpdate = getTimestepSinceHeadUpdate(data);

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto object = objects.at(index);
        aging(data, object);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        auto& cell = object->typeData.cell;
        auto cellState = cellStateTransition_calcFutureState(object, timestepSinceHeadUpdate);
        auto headUpdate = headUpdate_calcFutureValue(object, timestepSinceHeadUpdate);
        if (!cell.headCell) {
            ++cell.lastUpdate;
        }
        if (cellState != cell.cellState || headUpdate.id != cell.headUpdateId || timestepSinceHeadUpdate == 0
            || (timestepSinceHeadUpdate == 1 && cell.headCell)) {
            object->tempValue1.as_uint32_float.uint32Part = cellState;
            object->tempValue2.as_uint32_float.uint32Part = headUpdate.id;
            object->tempValue2.as_uint32_float.floatPart = headUpdate.frontAngle;
            data.changingCells.tryAddEntry(object);
        }
    }
}

__inline__ __device__ void CellProcessor::updateCellState_substep2(SimulationData& data)
{
    auto const partition = calcSystemThreadPartition(data.changingCells.getNumEntries());
    auto timestepSinceHeadUpdate = getTimestepSinceHeadUpdate(data);

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto object = data.changingCells.at(index);
        cellStateTransition_applyNextState(object);
        headUpdate_applyFutureValue(object, timestepSinceHeadUpdate);
    }
}

__inline__ __device__ void CellProcessor::aging(SimulationData& data, Object* object)
{
    if (object->isStatic() || object->type == ObjectType_Solid || object->type == ObjectType_Fluid) {
        return;
    }
    uint32_t* age = nullptr;
    if (object->type == ObjectType_Cell) {
        age = &object->typeData.cell.age;
    } else if (object->type == ObjectType_FreeCell) {
        age = &object->typeData.freeCell.age;
    }
    ++*age;

    if (cudaSimulationParameters.colorTransitionRulesToggle.value) {
        int transitionDuration;
        int targetColor;
        auto color = calcMod(object->color, MAX_COLORS);
        auto index = ParameterCalculator::getFirstMatchingLayerOrBase(data, object->pos, cudaSimulationParameters.colorTransitionRules);
        if (index == -1) {
            transitionDuration = cudaSimulationParameters.colorTransitionRules.baseValue[color].duration;
            targetColor = cudaSimulationParameters.colorTransitionRules.baseValue[color].targetColor;
        } else {
            transitionDuration = cudaSimulationParameters.colorTransitionRules.layerValues[index].value[color].duration;
            targetColor = cudaSimulationParameters.colorTransitionRules.layerValues[index].value[color].targetColor;
        }
        if (transitionDuration > 0 && *age > transitionDuration) {
            object->color = targetColor;
            *age = 0;
        }
    }
    if (object->type == ObjectType_Cell) {
        if (object->typeData.cell.cellState == CellState_Ready && object->typeData.cell.activationTime > 0) {
            --object->typeData.cell.activationTime;
        }
    }
}

__inline__ __device__ int CellProcessor::getTimestepSinceHeadUpdate(SimulationData& data)
{
    return toInt(data.getTimestep() % CELL_UPDATE_INTERVAL);
}

__inline__ __device__ CellState CellProcessor::cellStateTransition_calcFutureState(Object* object, int timestepSinceHeadUpdate)
{
    auto const& cell = object->typeData.cell;
    if (object->isStatic()) {
        return CellState_Ready;
    }
    if (cell.cellState == CellState_UnderConstruction && cell.headCell && timestepSinceHeadUpdate == 1
        && cell.creature->creatureState == CreatureState_HostUnconfirmed) {
        return CellState_Dying;
    }
    if (cell.lastUpdate >= 2 * CELL_UPDATE_INTERVAL) {
        return CellState_Dying;
    }
    if (cell.cellState == CellState_BeingActivated) {
        return CellState_Ready;
    }
    if (cell.cellState == CellState_UnderConstruction && object->numConnections > 0
        && object->connections[0].object->typeData.cell.cellState == CellState_BeingActivated) {
        return CellState_BeingActivated;
    }
    return cell.cellState;
}

__inline__ __device__ void CellProcessor::cellStateTransition_applyNextState(Object* object)
{
    auto& cell = object->typeData.cell;
    auto nextCellState = object->tempValue1.as_uint32_float.uint32Part;
    if (nextCellState == CellState_BeingActivated) {
        cell.creature->creatureState = CreatureState_HostConfirmed;
    }
    cell.cellState = nextCellState;
}

__inline__ __device__ CellProcessor::HeadUpdate CellProcessor::headUpdate_calcFutureValue(Object* object, int timestepSinceHeadUpdate)
{
    auto& cell = object->typeData.cell;
    if (timestepSinceHeadUpdate == 0) {
        cell.creature->creatureIndex = VALUE_NOT_SET_UINT64;
        if (cell.constructorAvailable) {
            ConstructorHelper::confirmOffspring(object);
        }
    }

    if (!cell.headCell && cell.headUpdateId != cell.creature->headUpdateId) {
        for (int i = 0, j = object->numConnections; i < j; ++i) {
            auto const& otherObject = object->connections[i].object;
            if (otherObject->type != ObjectType_Cell || !cell.isSameCreature(&otherObject->typeData.cell)) {
                continue;
            }
            auto const& otherCell = otherObject->typeData.cell;
            if (otherCell.headUpdateId > cell.headUpdateId) {
                auto frontAngle_otherObject_object =
                    Math::getNormalizedAngle(-getInitialAngelSpan(otherObject, object, otherObject->connections[0].object) - otherCell.frontAngle, -180.0f);

                auto frontAngle_object_otherObject = Math::getNormalizedAngle(180.0f - frontAngle_otherObject_object, -180.0f);
                auto frontAngle_object_connection0 = Math::getNormalizedAngle(frontAngle_object_otherObject + getInitialAngelSpan(object, 0, i), -180.0f);
                return {otherCell.headUpdateId, frontAngle_object_connection0};
            }
        }
    }
    return {cell.headUpdateId, 0.0f};
}

__inline__ __device__ void CellProcessor::headUpdate_applyFutureValue(Object* object, int timestepSinceHeadUpdate)
{
    auto& cell = object->typeData.cell;

    // Regularly update creature's for headUpdateId to trigger head update
    auto const& creature = cell.creature;
    if (timestepSinceHeadUpdate == 0) {
        if (alienAtomicExch64(&creature->creatureIndex, static_cast<uint64_t>(0)) == VALUE_NOT_SET_UINT64) {
            ++creature->headUpdateId;
        }
    }

    if (cell.headCell) {
        if (timestepSinceHeadUpdate == 1) {
            cell.headUpdateId = creature->headUpdateId;
            cell.frontAngle = creature->genome->frontAngle;
            if (cell.cellState == CellState_UnderConstruction) {
                creature->creatureState = CreatureState_HostUnconfirmed;
            }
        }
    } else {
        auto headUpdateId = object->tempValue2.as_uint32_float.uint32Part;
        if (headUpdateId > cell.headUpdateId) {
            cell.headUpdateId = headUpdateId;
            cell.frontAngle = object->tempValue2.as_uint32_float.floatPart;
            cell.lastUpdate = 0;
        }
    }
}

__inline__ __device__ void CellProcessor::updateCellEvents(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());

    // While an attack is shown, the position of the attacker moves with the attacked object, so that it keeps its offset
    auto updateInterval = cudaSimulationParameters.timestepSize.value * TIMESTEPS_PER_CELL_FUNCTION;

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->type == ObjectType_Cell) {
            auto& cell = object->typeData.cell;
            if (cell.eventCounter > 0) {
                --cell.eventCounter;
                if (cell.event == CellEvent_Attacked) {
                    cell.eventPos += object->vel * updateInterval;
                    data.world.correctPosition(cell.eventPos);
                }
            }
        } else if (object->type == ObjectType_FreeCell) {
            auto& freeCell = object->typeData.freeCell;
            if (freeCell.eventCounter > 0) {
                --freeCell.eventCounter;
                if (freeCell.event == CellEvent_Attacked) {
                    freeCell.eventPos += object->vel * updateInterval;
                    data.world.correctPosition(freeCell.eventPos);
                }
            }
        }
    }
}

__inline__ __device__ void CellProcessor::calcEnergyFlow(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());
    auto timestep = calcTimestepForEnergyFlow(data);

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto object = objects.at(index);
        EnergyFlow flow{0.0f, false};
        if (object->type == ObjectType_Cell && object->numConnections > 0) {
            auto connectedObject = getConnectedObjectForEnergyFlow(object, timestep);
            if (connectedObject->type == ObjectType_Cell) {
                flow = {calcUsableEnergyFlow(object, connectedObject), canRawEnergyFlowIntoDigestor(object, connectedObject)};
            }
        }
        data.energyFlows.at(index) = flow;
    }
}

__inline__ __device__ void CellProcessor::performEnergyFlow(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());
    auto const timestep = calcTimestepForEnergyFlow(data);

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto energyFlow = data.energyFlows.at(index);
        if (energyFlow.usableEnergy <= 0 && !energyFlow.withRawEnergy) {
            continue;
        }
        auto object = objects.at(index);
        auto connectedObject = getConnectedObjectForEnergyFlow(object, timestep);

        // Flow of usable energy
        if (energyFlow.usableEnergy > 0) {
            auto cellMinEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, object->color);
            auto flow = min(2.0f, energyFlow.usableEnergy);
            auto orig = atomicAdd(&object->typeData.cell.usableEnergy, -flow);
            if (orig < cellMinEnergy) {
                atomicAdd(&object->typeData.cell.usableEnergy, flow);
            } else {
                atomicAdd(&connectedObject->typeData.cell.usableEnergy, flow);
            }
        }

        // Flow of raw energy
        if (energyFlow.withRawEnergy) {
            performRawEnergyFlowIntoDigestor(object, connectedObject);
        }
    }
}

// Every possible connection count divides 60, so reducing the timestep modulo 60 up front yields the same
// connection index while replacing a 64 bit division per cell by a 32 bit one
__inline__ __device__ int CellProcessor::calcTimestepForEnergyFlow(SimulationData& data)
{
    static_assert(MAX_OBJECT_CONNECTIONS <= 6, "60 must stay a multiple of every possible connection count");
    return toInt(data.getTimestep() % 60);
}

__inline__ __device__ Object* CellProcessor::getConnectedObjectForEnergyFlow(Object* object, int timestep)
{
    return object->connections[timestep % object->numConnections].object;
}

__inline__ __device__ float CellProcessor::calcUsableEnergyFlow(Object* object, Object* connectedObject)
{
    auto cellNormalEnergy = cudaSimulationParameters.normalCellEnergy.value[object->color];
    auto cellEnergy = object->typeData.cell.usableEnergy;
    auto connectedObjectEnergy = connectedObject->typeData.cell.usableEnergy;

    auto needsEnergy = [](Object* obj) {
        return (obj->typeData.cell.cellState == CellState_Ready) && obj->typeData.cell.constructorAvailable && obj->typeData.cell.creature
            && !ConstructorHelper::isFinished(obj, *obj->typeData.cell.creature->genome);
    };

    // The construction state of both cells is only looked up when it can decide a flow
    auto result = 0.0f;
    if (cellEnergy < cellNormalEnergy) {
        if (cellEnergy > connectedObjectEnergy) {
            result = (cellEnergy - connectedObjectEnergy) / 2;
        }
    } else if (cellEnergy > connectedObjectEnergy || cellEnergy > cellNormalEnergy) {
        auto cellNeedsEnergy = needsEnergy(object);
        auto connectedObjectNeedsEnergy = needsEnergy(connectedObject);
        if (cellNeedsEnergy == connectedObjectNeedsEnergy && cellEnergy > connectedObjectEnergy) {
            result = (cellEnergy - connectedObjectEnergy) / 2;
        }
        if (!cellNeedsEnergy && connectedObjectNeedsEnergy && cellEnergy > cellNormalEnergy) {
            result = cellEnergy - cellNormalEnergy;
        }
    }
    return result;
}

__inline__ __device__ bool CellProcessor::canRawEnergyFlowIntoDigestor(Object* object, Object* connectedObject)
{
    return connectedObject->typeData.cell.cellType == CellType_Digestor && connectedObject->typeData.cell.cellState == CellState_Ready
        && object->typeData.cell.cellState == CellState_Ready;
}

__inline__ __device__ void CellProcessor::performRawEnergyFlowIntoDigestor(Object* object, Object* connectedObject)
{
    auto& cell = object->typeData.cell;
    auto& connectedCell = connectedObject->typeData.cell;
    if (cell.getRawEnergy() <= 0) {
        return;
    }
    bool acceptedColors[MAX_COLORS];
    calcAcceptedRawEnergyColors(connectedObject, acceptedColors);

    auto maxFlow = getMaxRawEnergyFlow(connectedObject);
    auto retainedFraction = 0.0f;
    if (cell.cellType == CellType_Digestor) {
        maxFlow += getMaxRawEnergyFlow(object);
        retainedFraction = getRetainedRawEnergyFraction(cell.cellTypeData.digestor, connectedCell.cellTypeData.digestor);
    }

    float flows[MAX_COLORS];
    auto totalFlow = 0.0f;
    for (int color = 0; color < MAX_COLORS; ++color) {
        flows[color] = 0.0f;
        if (!acceptedColors[color]) {
            continue;
        }
        auto retainedEnergy = (cell.rawEnergies[color] + connectedCell.rawEnergies[color]) * retainedFraction;
        flows[color] = max(cell.rawEnergies[color] - retainedEnergy, 0.0f);
        totalFlow += flows[color];
    }
    if (totalFlow <= 0) {
        return;
    }

    auto flowFactor = min(maxFlow / totalFlow, 1.0f);
    for (int color = 0; color < MAX_COLORS; ++color) {
        auto flow = flows[color] * flowFactor;
        if (flow > 0) {
            atomicAdd(&cell.rawEnergies[color], -flow);
            atomicAdd(&connectedCell.rawEnergies[color], flow);
        }
    }
}

__inline__ __device__ void CellProcessor::calcAcceptedRawEnergyColors(Object* digestor, bool* acceptedColors)
{
    auto const& cell = digestor->typeData.cell;
    auto const& digestionRules = cudaSimulationParameters.digestionRules.value;

    float maxInputShares[MAX_COLORS];
    for (int color = 0; color < MAX_COLORS; ++color) {
        maxInputShares[color] = 0.0f;
    }
    auto existsRuleForDigestor = false;
    for (int i = 0; i < digestionRules.numRules; ++i) {
        auto const& rule = digestionRules.rules[i];
        if (rule.digestorColor != digestor->color) {
            continue;
        }
        existsRuleForDigestor = true;
        auto inputColor1 = calcMod(rule.inputColor1, MAX_COLORS);
        maxInputShares[inputColor1] = max(maxInputShares[inputColor1], rule.getInputShare1());
        if (rule.getInputShare2() > 0) {
            auto inputColor2 = calcMod(rule.inputColor2.value, MAX_COLORS);
            maxInputShares[inputColor2] = max(maxInputShares[inputColor2], rule.getInputShare2());
        }
    }

    if (!existsRuleForDigestor) {
        auto accepted = cell.getRawEnergy() < SimulationParameters::maxRawEnergyThresholdForConduction;
        for (int color = 0; color < MAX_COLORS; ++color) {
            acceptedColors[color] = accepted;
        }
        return;
    }
    for (int color = 0; color < MAX_COLORS; ++color) {
        acceptedColors[color] = cell.rawEnergies[color] < maxInputShares[color] * SimulationParameters::maxRawEnergyThresholdForConduction;
    }
}

__inline__ __device__ float CellProcessor::getMaxRawEnergyFlow(Object* digestor)
{
    return digestor->typeData.cell.cellTypeData.digestor.rawEnergyConductivity * cudaSimulationParameters.maxRawEnergyConductivity.value[digestor->color]
        * 3.0f;
}

__inline__ __device__ float CellProcessor::getRetainedRawEnergyFraction(Digestor const& digestor, Digestor const& connectedDigestor)
{
    auto conversionRate = 1.0f - digestor.rawEnergyConductivity;
    auto connectedConversionRate = 1.0f - connectedDigestor.rawEnergyConductivity;
    auto sumConversionRates = conversionRate + connectedConversionRate;
    return sumConversionRates > 0 ? conversionRate / sumConversionRates : 0.5f;
}

__device__ __inline__ float CellProcessor::getInitialAngelSpan(Object* object, int connectionIndex1, int connectionIndex2)
{
    if ((connectionIndex1 - connectionIndex2 + object->numConnections) % object->numConnections == 0) {
        return 0;
    }
    auto result = 0.0f;
    for (int i = connectionIndex1 + 1; i < connectionIndex1 + object->numConnections; i++) {
        auto index = i % object->numConnections;
        result += MuscleProcessor::getInitialAngleFromPrevious(object, index);
        if (index == connectionIndex2) {
            break;
        }
    }
    return Math::getNormalizedAngle(result, -180.0f);
}

__device__ __inline__ float CellProcessor::getInitialAngelSpan(Object* object, Object* connectedObject1, Object* connectedObject2)
{
    auto connectionIndex1 = -1;
    auto connectionIndex2 = -1;
    for (int i = 0; i < object->numConnections; i++) {
        if (object->connections[i].object == connectedObject1) {
            connectionIndex1 = i;
        }
        if (object->connections[i].object == connectedObject2) {
            connectionIndex2 = i;
        }
    }
    if (connectionIndex1 == -1 || connectionIndex2 == -1) {
        return 0;
    }
    return getInitialAngelSpan(object, connectionIndex1, connectionIndex2);
}

__inline__ __device__ void CellProcessor::decay(SimulationData& data, bool isPreview)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->isStatic()) {
            continue;
        }

        if (object->type == ObjectType_Cell) {
            if (object->typeData.cell.cellState == CellState_InstantDying) {
                ObjectConnectionProcessor::scheduleDeleteObject(data, index);
            } else {
                auto minCellEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, object->color);

                if (object->typeData.cell.cellState == CellState_Dying) {
                    auto cellDeathProbability =
                        ParameterCalculator::calcParameter(cudaSimulationParameters.cellDeathProbability, data, object->pos, object->color);
                    if (data.primaryNumberGen.random() <= cellDeathProbability || isPreview) {
                        ObjectConnectionProcessor::scheduleDeleteObject(data, index);
                    }
                }

                bool cellDestruction = false;
                if (object->typeData.cell.usableEnergy < minCellEnergy) {
                    cellDestruction = true;
                }

                // Cell age radiation
                auto cellMaxAge = cudaSimulationParameters.maxCellAge.value[object->color];
                if (cellMaxAge > 0 && object->typeData.cell.age > cellMaxAge) {
                    cellDestruction = true;
                }

                if (cellDestruction) {
                    object->typeData.cell.cellState = CellState_Dying;
                }
            }
        }
        if (object->type == ObjectType_FreeCell) {
            auto minCellEnergy = ParameterCalculator::calcParameter(cudaSimulationParameters.minCellEnergy, data, object->pos, object->color);

            bool objectDestruction = false;
            if (object->typeData.freeCell.energy < minCellEnergy) {
                auto cellDeathProbability = ParameterCalculator::calcParameter(cudaSimulationParameters.cellDeathProbability, data, object->pos, object->color);
                if (data.primaryNumberGen.random() <= cellDeathProbability) {
                    objectDestruction = true;
                }
            }

            // Free cell age radiation
            auto cellMaxAge = cudaSimulationParameters.freeCellMaxAge.value[object->color];
            if (cellMaxAge > 0 && object->typeData.freeCell.age > cellMaxAge) {
                objectDestruction = true;
            }

            if (objectDestruction) {
                ObjectConnectionProcessor::scheduleDeleteObject(data, index);
            }
        }
    }
}
