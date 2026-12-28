#pragma once

#include <Data/CellTypeConstants.h>

#include "ConstantMemory.cuh"
#include "LaneHelper.cuh"
#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

class DetonatorProcessor
{
public:
    __inline__ __device__ static void updateStates(SimulationData& data);
    __inline__ __device__ static void propagateExplosions(SimulationData& data);

private:
    static auto constexpr DetonationEventDuration = 30;  // In cell function cycles
    static auto constexpr ShockWaveDuration = 8;         // In cell function cycles
    static auto constexpr ShockWaveReach = 8.0f;         // In detonator radii
    static auto constexpr ShockWaveStrength = 1.2f;

    __inline__ __device__ static void updateState(SimulationData& data, Object* object);

    // The scan of the surroundings is distributed among numLanes threads
    __inline__ __device__ static void propagateExplosion(SimulationData& data, Object* object, int lane, int numLanes);
    __inline__ __device__ static void detonate(SimulationData& data, Object* object, int lane, int numLanes);
    __inline__ __device__ static void propagateShockWave(SimulationData& data, Object* object, int step, int lane, int numLanes);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void DetonatorProcessor::updateStates(SimulationData& data)
{
    auto& operations = data.cellTypeOperations[CellType_Detonator];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        updateState(data, operations.at(i).object);
    }
}

__device__ __inline__ void DetonatorProcessor::propagateExplosions(SimulationData& data)
{
    auto& operations = data.cellTypeOperations[CellType_Detonator];
    LaneHelper::executeForEachEntity<64>(
        operations.getNumEntries(), [&](int index, int lane, int numLanes) { propagateExplosion(data, operations.at(index).object, lane, numLanes); });
}

__device__ __inline__ void DetonatorProcessor::propagateExplosion(SimulationData& data, Object* object, int lane, int numLanes)
{
    auto const& cell = object->typeData.cell;
    if (cell.cellTypeData.detonator.state != DetonatorState_Exploded || cell.event != CellEvent_Detonation) {
        return;
    }
    auto step = DetonationEventDuration - cell.eventCounter;
    if (step == 0) {
        detonate(data, object, lane, numLanes);
    } else if (step <= ShockWaveDuration) {
        propagateShockWave(data, object, step, lane, numLanes);
    }
}

__device__ __inline__ void DetonatorProcessor::updateState(SimulationData& data, Object* object)
{
    auto& detonator = object->typeData.cell.cellTypeData.detonator;
    if (NeuronProcessor::isManuallyTriggered(data, object) && detonator.state == DetonatorState_Ready) {
        detonator.state = DetonatorState_Activated;
    }
    if (detonator.state == DetonatorState_Activated) {
        if (detonator.countdown >= 0) {
            --detonator.countdown;
        }
        if (detonator.countdown == -1) {
            object->typeData.cell.event = CellEvent_Detonation;
            object->typeData.cell.eventCounter = DetonationEventDuration;
            detonator.countdown = 0;
            detonator.state = DetonatorState_Exploded;
        }
    }
}

__device__ __inline__ void DetonatorProcessor::detonate(SimulationData& data, Object* object, int lane, int numLanes)
{
    auto radius = cudaSimulationParameters.detonatorRadius.value[object->color];
    auto chainExplosionProbability = cudaSimulationParameters.detonatorChainExplosionProbability.value[object->color];
    data.objectGrid.executeForEach(object->pos, radius, object->detached(), lane, numLanes, [&](Object* const& otherObject) {
        if (otherObject == object) {
            return;
        }
        if (otherObject->isStatic()) {
            return;
        }
        auto delta = data.world.getCorrectedDirection(otherObject->pos - object->pos);
        auto lengthSquared = Math::lengthSquared(delta);
        if (lengthSquared > NEAR_ZERO) {
            auto force = delta / lengthSquared * radius * 2;
            otherObject->vel += force;
        }
        if (otherObject->typeData.cell.cellType == CellType_Detonator && otherObject->typeData.cell.cellTypeData.detonator.state != DetonatorState_Exploded) {
            if (data.primaryNumberGen.random() < chainExplosionProbability) {
                otherObject->typeData.cell.cellTypeData.detonator.state = DetonatorState_Activated;
                otherObject->typeData.cell.cellTypeData.detonator.countdown = 1;
            }
        }
    });
}

__device__ __inline__ void DetonatorProcessor::propagateShockWave(SimulationData& data, Object* object, int step, int lane, int numLanes)
{
    auto radius = cudaSimulationParameters.detonatorRadius.value[object->color];
    auto calcFrontRadius = [&](int step) { return radius * (1.0f + (ShockWaveReach - 1.0f) * toFloat(step) / toFloat(ShockWaveDuration)); };

    // The front sweeps a new ring in each cell function cycle and accelerates matter up to the flow velocity behind it
    data.objectGrid.executeForEachInRing(
        object->pos, calcFrontRadius(step - 1), calcFrontRadius(step), object->detached(), lane, numLanes, [&](Object* const& otherObject) {
            if (otherObject->isStatic()) {
                return;
            }
            auto delta = data.world.getCorrectedDirection(otherObject->pos - object->pos);
            auto distance = Math::length(delta);
            auto direction = delta / distance;
            auto flowVelocity = ShockWaveStrength * sqrtf(radius / distance);
            auto radialVelocity = Math::dot(otherObject->vel, direction);
            if (radialVelocity < flowVelocity) {
                otherObject->vel += direction * (flowVelocity - radialVelocity);
            }
        });
}
