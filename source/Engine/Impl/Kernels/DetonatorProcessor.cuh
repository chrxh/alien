#pragma once

#include <Data/CellTypeConstants.h>

#include "ConstantMemory.cuh"
#include "SimulationData.cuh"
#include "SimulationStatistics.cuh"

class DetonatorProcessor
{
public:
#ifdef USE_WEBGPU
    // The threads of a CUDA block that scan the surroundings of a detonator are separate invocations
    __inline__ __device__ static void updateStates(SimulationData& data);
    __inline__ __device__ static void executeActions(SimulationData& data);
#else
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);
#endif

private:
    static auto constexpr DetonationEventDuration = 30;  // In cell function cycles
    static auto constexpr ShockWaveDuration = 8;         // In cell function cycles
    static auto constexpr ShockWaveReach = 8.0f;         // In detonator radii
    static auto constexpr ShockWaveStrength = 1.2f;

    enum class Action
    {
        None,
        Detonate,
        PropagateShockWave
    };

    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static Action updateState(SimulationData& data, Object* object);

    // The scan of the surroundings is distributed among numLanes threads
    __inline__ __device__ static void executeAction(SimulationData& data, Object* object, Action action, int lane, int numLanes);
    __inline__ __device__ static void detonate(SimulationData& data, Object* object, int lane, int numLanes);
    __inline__ __device__ static void propagateShockWave(SimulationData& data, Object* object, int lane, int numLanes);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

#ifdef USE_WEBGPU
__device__ __inline__ void DetonatorProcessor::updateStates(SimulationData& data)
{
    auto& operations = data.cellTypeOperations[CellType_Detonator];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto& operation = operations.at(i);
        operation.preparedData = static_cast<int>(updateState(data, operation.object));
    }
}

__device__ __inline__ void DetonatorProcessor::executeActions(SimulationData& data)
{
    auto constexpr NumLanes = 64;
    auto const& operations = data.cellTypeOperations[CellType_Detonator];
    auto partition = calcSystemThreadPartition(operations.getNumEntries() * NumLanes);
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto const& operation = operations.at(i / NumLanes);
        executeAction(data, operation.object, static_cast<Action>(operation.preparedData), i % NumLanes, NumLanes);
    }
}
#else
__device__ __inline__ void DetonatorProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Detonator];
    auto partition = calcBlockPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        processCell(data, result, operations.at(i).object);
    }
}

__device__ __inline__ void DetonatorProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    __shared__ Action action;
    if (threadIdx.x == 0) {
        action = updateState(data, object);
    }
    __syncthreads();

    executeAction(data, object, action, toInt(threadIdx.x), toInt(blockDim.x));
    __syncthreads();
}
#endif

__device__ __inline__ void DetonatorProcessor::executeAction(SimulationData& data, Object* object, Action action, int lane, int numLanes)
{
    if (action == Action::Detonate) {
        detonate(data, object, lane, numLanes);
    } else if (action == Action::PropagateShockWave) {
        propagateShockWave(data, object, lane, numLanes);
    }
}

__device__ __inline__ DetonatorProcessor::Action DetonatorProcessor::updateState(SimulationData& data, Object* object)
{
    auto& detonator = object->typeData.cell.cellTypeData.detonator;
    if (detonator.state == DetonatorState_Exploded) {
        return Action::PropagateShockWave;
    }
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
            return Action::Detonate;
        }
    }
    return Action::None;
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

__device__ __inline__ void DetonatorProcessor::propagateShockWave(SimulationData& data, Object* object, int lane, int numLanes)
{
    auto const& cell = object->typeData.cell;
    auto step = DetonationEventDuration - cell.eventCounter;
    if (cell.event != CellEvent_Detonation || step < 1 || step > ShockWaveDuration) {
        return;
    }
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
