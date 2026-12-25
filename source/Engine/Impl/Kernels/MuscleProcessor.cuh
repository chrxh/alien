#pragma once

#include <Data/CellTypeConstants.h>

#include "ObjectConnectionProcessor.cuh"
#include "SimulationStatistics.cuh"

class MuscleProcessor
{
public:
    // The modes are distributed among two kernels in browsers because they need long to compile them in a single one
    template <bool WithBending = true, bool WithMovement = true>
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& statistics);

    __inline__ __device__ static float getInitialAngleFromPrevious(
        Object* object,
        int connectionIndex);  // Return the angleFromPrevious without muscle distortions
    __inline__ __device__ static void restoreInitialAngleFromPrevious(Object* muscleObject);

private:
    __inline__ __device__ static bool isBending(Object* object);
    template <bool WithBending, bool WithMovement>
    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object);

    __inline__ __device__ static void autoBending(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void manualBending(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void angleBending(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void autoCrawling(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void manualCrawling(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void directMovement(SimulationData& data, SimulationStatistics& statistics, Object* object);
    __inline__ __device__ static void restoreInitialAngleFromPreviousIntern(float& initialAngle, Object* muscleObject, Object* pivotObject);

    __inline__ __device__ static float calcExecutedFraction(float requestedDelta, float executedDelta);
    __inline__ __device__ static void radiate(SimulationData& data, Object* object, float executedActivation);

    __inline__ __device__ static bool tryChangeConnectionDistance(Object* object, float distanceDelta);

    __inline__ __device__ static void getChain(Object** chain, int& chainLength, Object* startCell);
    __inline__ __device__ static float2 calcAverageDirection(SimulationData& data, Object* object);
    __inline__ __device__ static void applyAcceleration(SimulationStatistics& statistics, Object* object, float2 const& acceleration);

    struct BendingInfo
    {
        Object* pivotCell;
        ObjectConnection* connection;
        ObjectConnection* connectionPrev;
        ObjectConnection* connectionNext;
    };
    __inline__ __device__ static BendingInfo getBendingInfo(Object* object);
    __inline__ __device__ static bool hasValidBendingConnections(Object* object);

    __inline__ __device__ static bool isLeftSide(Object* object);

    static auto constexpr AccelerationLimit = 0.3f;
    static auto constexpr MinAngle = 30.0f;
    static auto constexpr MinDistance = 0.4f;
    static auto constexpr MaxChainLength = 5;
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/
template <bool WithBending, bool WithMovement>
__device__ __inline__ void MuscleProcessor::process(SimulationData& data, SimulationStatistics& statistics)
{
    auto& operations = data.cellTypeOperations[CellType_Muscle];
    auto partition = calcSystemThreadPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        auto object = operations.at(i).object;
        if ((WithBending && WithMovement) || isBending(object) == WithBending) {
            processCell<WithBending, WithMovement>(data, statistics, object);
        }
    }
}

__device__ __inline__ bool MuscleProcessor::isBending(Object* object)
{
    auto mode = object->typeData.cell.cellTypeData.muscle.mode % MuscleMode_Count;
    return mode == MuscleMode_AutoBending || mode == MuscleMode_ManualBending || mode == MuscleMode_AngleBending;
}

__device__ __inline__ float MuscleProcessor::getInitialAngleFromPrevious(Object* object, int connectionIndex)
{
    DEVICE_CHECK(connectionIndex < object->numConnections);
    for (int i = 0, j = object->numConnections; i < j; ++i) {
        auto connectedObject = object->connections[i].object;
        if (connectedObject->typeData.cell.cellType == CellType_Muscle
            && (connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                || connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_ManualBending)) {

            auto const& initialAngle = connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                ? connectedObject->typeData.cell.cellTypeData.muscle.modeData.autoBending.initialAngle
                : connectedObject->typeData.cell.cellTypeData.muscle.modeData.manualBending.initialAngle;
            if (initialAngle != VALUE_NOT_SET_FLOAT) {
                auto bendingInfo = MuscleProcessor::getBendingInfo(connectedObject);
                if (bendingInfo.connection == &object->connections[connectionIndex]) {
                    return initialAngle;
                }
                if (bendingInfo.connectionNext == &object->connections[connectionIndex]) {
                    return bendingInfo.connectionNext->angleFromPrevious - (initialAngle - bendingInfo.connection->angleFromPrevious);
                }
            }
        }
    }
    return object->connections[connectionIndex].angleFromPrevious;
}

__device__ __inline__ void MuscleProcessor::restoreInitialAngleFromPrevious(Object* muscleObject)
{
    auto pivotObject = muscleObject->connections[0].object;
    auto& muscle = muscleObject->typeData.cell.cellTypeData.muscle;
    if (muscle.mode == MuscleMode_AutoBending) {
        restoreInitialAngleFromPreviousIntern(muscle.modeData.autoBending.initialAngle, muscleObject, pivotObject);
    } else if (muscle.mode == MuscleMode_ManualBending) {
        restoreInitialAngleFromPreviousIntern(muscle.modeData.manualBending.initialAngle, muscleObject, pivotObject);
    } else if (muscle.mode == MuscleMode_AngleBending) {
        restoreInitialAngleFromPreviousIntern(muscle.modeData.angleBending.initialAngle, muscleObject, pivotObject);
    }
}

template <bool WithBending, bool WithMovement>
__device__ __inline__ void MuscleProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    if (object->isStatic()) {
        return;
    }
    object->typeData.cell.cellTypeData.muscle.lastMovementX = 0;
    object->typeData.cell.cellTypeData.muscle.lastMovementY = 0;

    switch (object->typeData.cell.cellTypeData.muscle.mode % MuscleMode_Count) {
    case MuscleMode_AutoBending: {
        if constexpr (WithBending) {
            autoBending(data, statistics, object);
        }
    } break;
    case MuscleMode_ManualBending: {
        if constexpr (WithBending) {
            manualBending(data, statistics, object);
        }
    } break;
    case MuscleMode_AngleBending: {
        if constexpr (WithBending) {
            angleBending(data, statistics, object);
        }
    } break;
    case MuscleMode_AutoCrawling: {
        if constexpr (WithMovement) {
            autoCrawling(data, statistics, object);
        }
    } break;
    case MuscleMode_ManualCrawling: {
        if constexpr (WithMovement) {
            manualCrawling(data, statistics, object);
        }
    } break;
    case MuscleMode_DirectMovement: {
        if constexpr (WithMovement) {
            directMovement(data, statistics, object);
        }
    } break;
    }
}

__inline__ __device__ void MuscleProcessor::autoBending(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& muscle = object->typeData.cell.cellTypeData.muscle;
    auto& bending = muscle.modeData.autoBending;

    if (!hasValidBendingConnections(object)) {
        return;
    }
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    // Initialization
    if (bending.initialAngle == VALUE_NOT_SET_FLOAT) {
        auto bendingInfo = getBendingInfo(object);

        bending.initialAngle = bendingInfo.connection->angleFromPrevious;
        auto pivotCell = bendingInfo.pivotCell;
        for (int k = 0, l = pivotCell->numConnections; k < l; ++k) {
            auto connectedObject = pivotCell->connections[k].object;
            if (connectedObject->typeData.cell.cellType == CellType_Muscle
                && (connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                    || connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_ManualBending)) {
                auto const& initialAngle = connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                    ? connectedObject->typeData.cell.cellTypeData.muscle.modeData.autoBending.initialAngle
                    : connectedObject->typeData.cell.cellTypeData.muscle.modeData.manualBending.initialAngle;
                if (initialAngle != VALUE_NOT_SET_FLOAT) {
                    auto connectedBendingInfo = MuscleProcessor::getBendingInfo(connectedObject);
                    if (connectedBendingInfo.connection == bendingInfo.connection) {
                        bending.initialAngle = initialAngle;
                        break;
                    }
                }
            }
        }

        bending.forward = !isLeftSide(object);
    }

    // Process auto bending
    auto forwardBackwardRatio = isLeftSide(object) ? bending.forwardBackwardRatio : 1.0f - bending.forwardBackwardRatio;

    auto bendingInfo = getBendingInfo(object);

    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));
    auto targetAngle = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::MuscleAngle])) * 180.f;
    auto targetAngleRelToConnection0 = Math::getNormalizedAngle(targetAngle + object->typeData.cell.frontAngle, -180.0f);

    auto angleFactor = [&]() -> float {
        if (isLeftSide(object)) {
            targetAngleRelToConnection0 = -targetAngleRelToConnection0;
        }
        targetAngleRelToConnection0 = Math::getNormalizedAngle(targetAngleRelToConnection0 + 180.0f, -180.0f);
        if (targetAngleRelToConnection0 >= 0 && targetAngleRelToConnection0 < 90.0f) {
            return 0.0f;
        }
        if (targetAngleRelToConnection0 >= 90) {
            return 1.0f;
        }
        return min(1.0f, max(-1.0f, -targetAngleRelToConnection0 / 90.0f));
    }();
    activation *= angleFactor * angleFactor * angleFactor;

    // Change bending direction
    auto angleFromPrevious = alienAtomicRead(&bendingInfo.connection->angleFromPrevious);
    auto angleFromPrevious2 = alienAtomicRead(&bendingInfo.connectionNext->angleFromPrevious);
    auto sumAngle = angleFromPrevious + angleFromPrevious2;  // Sum will not change

    auto maxAngleDeviation = min(bending.initialAngle, sumAngle - bending.initialAngle) * bending.maxAngleDeviation / 2;
    auto maxAngle = min(max(bending.initialAngle + maxAngleDeviation, MinAngle), sumAngle - MinAngle);
    auto minAngle = min(max(bending.initialAngle - maxAngleDeviation, MinAngle), sumAngle - MinAngle);

    if (angleFromPrevious > maxAngle - NEAR_ZERO) {
        bending.forward = activation >= 0;
    }
    if (angleFromPrevious < minAngle + NEAR_ZERO) {
        bending.forward = activation < 0;
    }

    // Modify angle
    auto angleDelta = bending.forward ? -(0.05f + forwardBackwardRatio) : 1.05f - forwardBackwardRatio;
    angleDelta *= 0.5f * activation * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    auto requestedAngleDelta = angleDelta;

    if (angleFromPrevious + angleDelta > maxAngle) {
        angleDelta = maxAngle - angleFromPrevious;
    }
    if (angleFromPrevious + angleDelta < minAngle) {
        angleDelta = minAngle - angleFromPrevious;
    }
    auto executedFraction = calcExecutedFraction(requestedAngleDelta, angleDelta);
    atomicAdd(&bendingInfo.connection->angleFromPrevious, angleDelta);
    atomicAdd(&bendingInfo.connectionNext->angleFromPrevious, -angleDelta);

    // Apply impulse
    auto direction = calcAverageDirection(data, object);

    if (angleDelta < 0) {
        Math::rotateQuarterClockwise(direction);
    } else {
        Math::rotateQuarterCounterClockwise(direction);
    }
    angleDelta = min(5.0f, abs(angleDelta));
    if (bending.forward) {
        angleDelta *= powf(forwardBackwardRatio, 4.0f);
    } else {
        angleDelta *= powf(1.0f - forwardBackwardRatio, 4.0f);
    }
    auto acceleration =
        direction * angleDelta * cudaSimulationParameters.muscleBendingAcceleration.value[object->color] / 10.0f;
    applyAcceleration(statistics, object, acceleration);

    radiate(data, object, activation * executedFraction);
}

__inline__ __device__ void MuscleProcessor::manualBending(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& muscle = object->typeData.cell.cellTypeData.muscle;
    auto& bending = muscle.modeData.manualBending;

    if (!hasValidBendingConnections(object)) {
        return;
    }
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    // Initialization
    if (bending.initialAngle == VALUE_NOT_SET_FLOAT) {
        auto bendingInfo = getBendingInfo(object);
        bending.initialAngle = bendingInfo.connection->angleFromPrevious;
        auto pivotCell = bendingInfo.pivotCell;
        for (int k = 0, l = pivotCell->numConnections; k < l; ++k) {
            auto connectedObject = pivotCell->connections[k].object;
            if (connectedObject->typeData.cell.cellType == CellType_Muscle
                && (connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                    || connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_ManualBending)) {
                auto const& initialAngle = connectedObject->typeData.cell.cellTypeData.muscle.mode == MuscleMode_AutoBending
                    ? connectedObject->typeData.cell.cellTypeData.muscle.modeData.autoBending.initialAngle
                    : connectedObject->typeData.cell.cellTypeData.muscle.modeData.manualBending.initialAngle;
                if (initialAngle != VALUE_NOT_SET_FLOAT) {
                    auto connectedBendingInfo = MuscleProcessor::getBendingInfo(connectedObject);
                    if (connectedBendingInfo.connection == bendingInfo.connection) {
                        bending.initialAngle = initialAngle;
                        break;
                    }
                }
            }
        }

        bending.lastAngleDelta = 0;
    }

    // Process manual bending
    auto bendingInfo = getBendingInfo(object);
    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));

    // Change bending direction
    auto angleFromPrevious = alienAtomicRead(&bendingInfo.connection->angleFromPrevious);
    auto angleFromPrevious2 = alienAtomicRead(&bendingInfo.connectionNext->angleFromPrevious);
    auto sumAngle = angleFromPrevious + angleFromPrevious2;  // Sum will not change

    auto maxAngleDeviation = min(bending.initialAngle, sumAngle - bending.initialAngle) * bending.maxAngleDeviation / 2;
    auto maxAngle = min(max(bending.initialAngle + maxAngleDeviation, MinAngle), sumAngle - MinAngle);
    auto minAngle = min(max(bending.initialAngle - maxAngleDeviation, MinAngle), sumAngle - MinAngle);

    // Modify angle
    auto angleDelta = activation > 0 ? -1.05f + bending.forwardBackwardRatio : -0.05f - bending.forwardBackwardRatio;
    angleDelta *= 0.5f * activation * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    if (isLeftSide(object)) {
        angleDelta = -angleDelta;
    }
    auto requestedAngleDelta = angleDelta;

    if (angleFromPrevious + angleDelta > maxAngle) {
        angleDelta = maxAngle - angleFromPrevious;
    }
    if (angleFromPrevious + angleDelta < minAngle) {
        angleDelta = minAngle - angleFromPrevious;
    }
    auto executedFraction = calcExecutedFraction(requestedAngleDelta, angleDelta);
    atomicAdd(&bendingInfo.connection->angleFromPrevious, angleDelta);
    atomicAdd(&bendingInfo.connectionNext->angleFromPrevious, -angleDelta);

    if ((angleDelta > 0 && bending.lastAngleDelta <= 0) || (angleDelta < 0 && bending.lastAngleDelta >= 0)) {
    }
    bending.lastAngleDelta = angleDelta;

    // Apply impulse
    auto direction = calcAverageDirection(data, object);

    if (angleDelta < 0) {
        Math::rotateQuarterClockwise(direction);
    } else {
        Math::rotateQuarterCounterClockwise(direction);
    }
    angleDelta = min(5.0f, abs(angleDelta));
    if (activation > 0) {
        angleDelta *= powf(1.0f - bending.forwardBackwardRatio, 4.0f);
    } else {
        angleDelta *= powf(bending.forwardBackwardRatio, 4.0f);
    }
    auto acceleration =
        direction * angleDelta * cudaSimulationParameters.muscleBendingAcceleration.value[object->color] / 10.0f;
    applyAcceleration(statistics, object, acceleration);

    radiate(data, object, activation * executedFraction);
}

__inline__ __device__ void MuscleProcessor::angleBending(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& muscle = object->typeData.cell.cellTypeData.muscle;
    auto& bending = muscle.modeData.angleBending;

    if (!hasValidBendingConnections(object)) {
        return;
    }
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    // Initialization
    if (bending.initialAngle == VALUE_NOT_SET_FLOAT) {
        auto bendingInfo = getBendingInfo(object);
        bending.initialAngle = bendingInfo.connection->angleFromPrevious;
    }

    // Process angle bending
    auto bendingInfo = getBendingInfo(object);
    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));
    auto targetAngle = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::MuscleAngle])) * 180.f;
    auto targetAngleRelToConnection0 = Math::getNormalizedAngle(object->typeData.cell.frontAngle + 180.0f + targetAngle, -180.0f);

    // Change bending direction
    auto angleFromPrevious = alienAtomicRead(&bendingInfo.connection->angleFromPrevious);
    auto angleFromPrevious2 = alienAtomicRead(&bendingInfo.connectionNext->angleFromPrevious);
    auto sumAngle = angleFromPrevious + angleFromPrevious2;  // Sum will not change
    auto maxAngleDeviation = min(bending.initialAngle, sumAngle - bending.initialAngle) * bending.maxAngleDeviation / 2;
    auto maxAngle = min(max(bending.initialAngle + maxAngleDeviation, MinAngle), sumAngle - MinAngle);
    auto minAngle = min(max(bending.initialAngle - maxAngleDeviation, MinAngle), sumAngle - MinAngle);

    // Modify angle
    auto angleDelta = activation > 0 ? (1.05f - bending.attractionRepulsionRatio) : (0.05f + bending.attractionRepulsionRatio);
    angleDelta *= 0.5f * activation * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    if (targetAngleRelToConnection0 < 0) {
        angleDelta = -angleDelta;
    }
    auto requestedAngleDelta = angleDelta;

    if (angleFromPrevious + angleDelta > maxAngle) {
        angleDelta = maxAngle - angleFromPrevious;
    }
    if (angleFromPrevious + angleDelta < minAngle) {
        angleDelta = minAngle - angleFromPrevious;
    }
    auto executedFraction = calcExecutedFraction(requestedAngleDelta, angleDelta);
    atomicAdd(&bendingInfo.connection->angleFromPrevious, angleDelta);
    atomicAdd(&bendingInfo.connectionNext->angleFromPrevious, -angleDelta);
    object->typeData.cell.frontAngle -= angleDelta;

    radiate(data, object, activation * executedFraction);
}

__inline__ __device__ void MuscleProcessor::autoCrawling(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& muscle = object->typeData.cell.cellTypeData.muscle;
    auto& crawling = muscle.modeData.autoCrawling;

    if (object->numConnections != 1 && object->numConnections != 2) {
        return;
    }
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    auto connectionDistance = alienAtomicRead(&object->connections[0].distance);

    // Initialization
    if (crawling.initialDistance == VALUE_NOT_SET_FLOAT) {
        crawling.initialDistance = connectionDistance;
        crawling.forward = true;
        crawling.lastActualDistance = data.world.getDistance(object->connections[0].object->pos, object->pos);
    }

    // Process auto crawling
    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));
    auto actualDistance = data.world.getDistance(object->connections[0].object->pos, object->pos);

    // Change crawling direction
    auto maxDistanceDeviation = max(0.0f, min(1.0f, crawling.maxDistanceDeviation));
    auto maxDistance = max(crawling.initialDistance * (1.0f + maxDistanceDeviation), MinDistance);
    auto minDistance = min(max(crawling.initialDistance * (1.0f - maxDistanceDeviation), MinDistance), crawling.initialDistance);

    if (connectionDistance > maxDistance - NEAR_ZERO) {
        crawling.forward = activation >= 0;
    }
    if (connectionDistance < minDistance + NEAR_ZERO) {
        crawling.forward = activation < 0;
    }

    // Calc and apply distance delta
    auto distanceDelta = crawling.forward ? -1.05f + crawling.forwardBackwardRatio : 0.05f + crawling.forwardBackwardRatio;
    distanceDelta *= 0.025f * activation * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    auto requestedDistanceDelta = distanceDelta;
    if (connectionDistance + distanceDelta > maxDistance) {
        distanceDelta = maxDistance - connectionDistance;
    }
    if (connectionDistance + distanceDelta < minDistance) {
        distanceDelta = minDistance - connectionDistance;
    }
    auto executedFraction = calcExecutedFraction(requestedDistanceDelta, distanceDelta);
    if (!tryChangeConnectionDistance(object, distanceDelta)) {
        return;
    }

    // Apply impulse
    auto power = min(1.0f, abs(distanceDelta));
    if (crawling.forward) {
        power *= powf(1.0f - crawling.forwardBackwardRatio, 4.0f);
    } else {
        power *= powf(crawling.forwardBackwardRatio, 4.0f);
    }
    auto direction = calcAverageDirection(data, object);

    auto front = Math::rotateClockwise(data.world.getCorrectedDirection(object->connections[0].object->pos - object->pos), object->typeData.cell.frontAngle);
    if (Math::dot(front, direction) > 0) {
        direction *= -1.0f;
    }
    if (!crawling.forward) {
        direction *= -1.0f;
    }

    auto acceleration = direction * power * cudaSimulationParameters.muscleCrawlingAcceleration.value[object->color] / 7 * 3.0f;
    applyAcceleration(statistics, object, acceleration);

    crawling.lastActualDistance = actualDistance;
    radiate(data, object, activation * executedFraction);
}

__inline__ __device__ void MuscleProcessor::manualCrawling(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    auto& muscle = object->typeData.cell.cellTypeData.muscle;
    auto& crawling = muscle.modeData.manualCrawling;

    if (object->numConnections != 1 && object->numConnections != 2) {
        return;
    }
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    auto connectionDistance = alienAtomicRead(&object->connections[0].distance);

    // Initialization
    if (crawling.initialDistance == VALUE_NOT_SET_FLOAT) {
        crawling.initialDistance = connectionDistance;
        crawling.lastActualDistance = data.world.getDistance(object->connections[0].object->pos, object->pos);
        crawling.lastDistanceDelta = 0;
    }

    // Process manual crawling
    auto actualDistance = data.world.getDistance(object->connections[0].object->pos, object->pos);
    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));

    // Calc min and max distance
    auto maxDistanceDeviation = max(0.0f, min(1.0f, crawling.maxDistanceDeviation));
    auto maxDistance = max(crawling.initialDistance * (1.0f + maxDistanceDeviation), MinDistance);
    auto minDistance = min(max(crawling.initialDistance * (1.0f - maxDistanceDeviation), MinDistance), crawling.initialDistance);

    // Calc and apply distance delta
    auto distanceDelta = activation > 0 ? 1.05f - crawling.forwardBackwardRatio : 0.05f + crawling.forwardBackwardRatio;
    distanceDelta *= 0.025f * activation * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    auto requestedDistanceDelta = distanceDelta;
    if (connectionDistance + distanceDelta > maxDistance) {
        distanceDelta = maxDistance - connectionDistance;
    }
    if (connectionDistance + distanceDelta < minDistance) {
        distanceDelta = minDistance - connectionDistance;
    }
    auto executedFraction = calcExecutedFraction(requestedDistanceDelta, distanceDelta);
    if (!tryChangeConnectionDistance(object, distanceDelta)) {
        return;
    }

    crawling.lastDistanceDelta = distanceDelta;

    // Apply impulse
    auto power = min(1.0f, abs(distanceDelta));
    if (activation > 0) {
        power *= powf(1.0f - crawling.forwardBackwardRatio, 4.0f);
    } else {
        power *= powf(crawling.forwardBackwardRatio, 4.0f);
    }
    auto direction = calcAverageDirection(data, object);

    auto front = Math::rotateClockwise(data.world.getCorrectedDirection(object->connections[0].object->pos - object->pos), object->typeData.cell.frontAngle);
    if (Math::dot(front, direction) > 0) {
        direction *= -1.0f;
    }
    if (activation < 0) {
        direction *= -1.0f;
    }

    auto acceleration = direction * power * cudaSimulationParameters.muscleCrawlingAcceleration.value[object->color] / 7.0f * 3.0f;
    applyAcceleration(statistics, object, acceleration);

    crawling.lastActualDistance = actualDistance;
    radiate(data, object, activation * executedFraction);
}

__inline__ __device__ void MuscleProcessor::directMovement(SimulationData& data, SimulationStatistics& statistics, Object* object)
{
    if (object->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }
    auto angleSignal = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::MuscleAngle]));
    auto direction = ObjectConnectionProcessor::convertAngleSignalToAbsoluteDirection(data, object, angleSignal);

    auto activation = max(-1.0f, min(1.0f, object->typeData.cell.neuralActivity.signals[Channels::CellTypeActivation]));
    direction = direction * cudaSimulationParameters.muscleMovementAcceleration.value[object->color] * activation * 0.0001f * TIMESTEPS_PER_CELL_FUNCTION;
    object->vel += direction;
    auto velocityChange = Math::length(direction);
    if (velocityChange > NEAR_ZERO) {
        auto const& creature = *object->typeData.cell.creature;
        statistics.addMuscleActivity(creature.lineageId, creature.genomeColorBitset, velocityChange);
    }
    object->typeData.cell.cellTypeData.muscle.lastMovementX = direction.x;
    object->typeData.cell.cellTypeData.muscle.lastMovementY = direction.y;
    radiate(data, object, activation);
}

__inline__ __device__ void MuscleProcessor::restoreInitialAngleFromPreviousIntern(float& initialAngle, Object* muscleObject, Object* pivotObject)
{
    if (initialAngle == VALUE_NOT_SET_FLOAT) {
        return;
    }

    auto connectionIndex = pivotObject->getConnectionIndex(muscleObject);
    auto& angle = pivotObject->connections[connectionIndex].angleFromPrevious;
    auto& nextAngle = pivotObject->connections[(connectionIndex + 1) % pivotObject->numConnections].angleFromPrevious;
    auto diff = initialAngle - angle;

    // The correction is taken from the following connection, so it is clamped to the angle space that this connection can give up.
    // Dropping it instead would leave the muscle distortion in the geometry, where the next construction step bakes it into the reference angles.
    auto availableAngle = max(0.0f, nextAngle - NEAR_ZERO);
    if (diff > availableAngle) {
        angle += availableAngle;
        nextAngle -= availableAngle;
    } else {
        angle = initialAngle;
        nextAngle -= diff;
    }
    initialAngle = VALUE_NOT_SET_FLOAT;
}

__inline__ __device__ float MuscleProcessor::calcExecutedFraction(float requestedDelta, float executedDelta)
{
    if (requestedDelta == 0) {
        return 0.0f;
    }
    return min(1.0f, abs(executedDelta / requestedDelta));
}

__inline__ __device__ void MuscleProcessor::radiate(SimulationData& data, Object* object, float executedActivation)
{
    auto cellTypeMuscleEnergyCost =
        cudaSimulationParameters.muscleEnergyCost.value[object->color] * abs(executedActivation) * TIMESTEPS_PER_CELL_FUNCTION / 3.0f;
    if (cellTypeMuscleEnergyCost > 0) {
        EnergyProcessor::radiate(data, object, cellTypeMuscleEnergyCost);
    }
}

__inline__ __device__ bool MuscleProcessor::tryChangeConnectionDistance(Object* object, float distanceDelta)
{
    auto connectedObject = object->connections[0].object;
    for (int i = 0; i < connectedObject->numConnections; ++i) {
        if (connectedObject->connections[i].object == object) {
            atomicAdd(&object->connections[0].distance, distanceDelta);
            atomicAdd(&connectedObject->connections[i].distance, distanceDelta);
            return true;
        }
    }
    return false;
}

__inline__ __device__ void MuscleProcessor::getChain(Object** chain, int& chainLength, Object* startCell)
{
    chain[0] = startCell;

    //if (startCell->numConnections == 1) {
    chain[1] = startCell->connections[0].object;
    //} else if (startCell->numConnections == 2) {
    //    chain[1] = startCell->connections[1].object;
    //} else {
    //    CUDA_CHECK(false);
    //}
    chainLength = 2;

    for (int i = 1; i < MaxChainLength - 1; ++i) {
        auto const& currentObject = chain[i];
        if (currentObject->numConnections != 2) {
            break;
        }
        auto foundNextCell = false;
        for (int j = 0; j < currentObject->numConnections; ++j) {
            auto const& connectedObject = currentObject->connections[j].object;
            if (connectedObject != chain[i - 1]) {
                chain[i + 1] = connectedObject;
                foundNextCell = true;
                break;
            }
        }
        if (!foundNextCell) {
            break;
        }
    }
}

__inline__ __device__ float2 MuscleProcessor::calcAverageDirection(SimulationData& data, Object* object)
{
    Object* chain[MaxChainLength];
    int chainLength;
    getChain(chain, chainLength, object);

    float2 result{0, 0};
    for (int i = 0; i < chainLength - 1; ++i) {
        result += Math::getNormalized(data.world.getCorrectedDirection(chain[i]->pos - chain[i + 1]->pos));
    }
    result /= toFloat(chainLength);
    return result;
}

__inline__ __device__ void MuscleProcessor::applyAcceleration(SimulationStatistics& statistics, Object* object, float2 const& acceleration)
{
    Object* chain[MaxChainLength];
    int chainLength;
    getChain(chain, chainLength, object);
    float2 accPerCell{
        min(AccelerationLimit, max(-AccelerationLimit, acceleration.x / chainLength)),
        min(AccelerationLimit, max(-AccelerationLimit, acceleration.y / chainLength))};
    for (int i = 0; i < chainLength; ++i) {
        atomicAdd(&chain[i]->vel.x, accPerCell.x);
        atomicAdd(&chain[i]->vel.y, accPerCell.y);
    }
    auto sumVelocityChanges = Math::length(accPerCell) * toFloat(chainLength);
    if (sumVelocityChanges > NEAR_ZERO) {
        auto const& creature = *object->typeData.cell.creature;
        statistics.addMuscleActivity(creature.lineageId, creature.genomeColorBitset, sumVelocityChanges);
    }
}

__inline__ __device__ MuscleProcessor::BendingInfo MuscleProcessor::getBendingInfo(Object* object)
{
    BendingInfo result;
    auto privotCell = object->connections[0].object;
    result.pivotCell = privotCell;
    for (int i = 0; i < privotCell->numConnections; ++i) {
        if (privotCell->connections[i].object == object) {
            result.connection = &privotCell->connections[i];
            result.connectionPrev = &privotCell->connections[(i + privotCell->numConnections - 1) % privotCell->numConnections];
            result.connectionNext = &privotCell->connections[(i + 1) % privotCell->numConnections];
            break;
        }
    }
    return result;
}

__inline__ __device__ bool MuscleProcessor::hasValidBendingConnections(Object* object)
{
    if (object->numConnections == 1) {
        return true;
    }
    if (object->numConnections != 2) {
        return false;
    }

    // Reject triangular connections: the two connected cells must not be connected to each other
    auto connectedObject = object->connections[0].object;
    auto otherConnectedObject = object->connections[1].object;
    for (int i = 0; i < connectedObject->numConnections; ++i) {
        if (connectedObject->connections[i].object == otherConnectedObject) {
            return false;
        }
    }
    return true;
}

__inline__ __device__ bool MuscleProcessor::isLeftSide(Object* object)
{
    return object->typeData.cell.frontAngle < -NEAR_ZERO;
}
