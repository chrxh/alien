#pragma once

#include <Data/CellTypeConstants.h>
#include <Data/DistanceSignal.h>

#include "LockHelper.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "SimulationStatistics.cuh"

class CommunicatorProcessor
{
public:
    __inline__ __device__ static void process(SimulationData& data, SimulationStatistics& result);

private:
    // The scan for receivers is distributed among numLanes threads
    __inline__ __device__ static void processCell(SimulationData& data, SimulationStatistics& statistics, Object* object, int lane, int numLanes);
    __inline__ __device__ static void processSender(SimulationData& data, SimulationStatistics& statistics, Object* object, int lane, int numLanes);

    struct InformationSource
    {
        float2 direction;
        bool infinitelyFar;
        float distance;
    };
    __inline__ __device__ static bool tryTransmitSignal(SimulationData& data, Object* senderObject, Object* receiverObject, InformationSource const& source);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__device__ __inline__ void CommunicatorProcessor::process(SimulationData& data, SimulationStatistics& result)
{
    auto& operations = data.cellTypeOperations[CellType_Communicator];
#ifdef USE_WEBGPU
    // The threads of a CUDA block are separate invocations
    auto constexpr NumLanes = 64;
    auto partition = calcSystemThreadPartition(operations.getNumEntries() * NumLanes);
    for (int i = partition.startIndex; i <= partition.endIndex; i += partition.step) {
        processCell(data, result, operations.at(i / NumLanes).object, i % NumLanes, NumLanes);
    }
#else
    auto partition = calcBlockPartition(operations.getNumEntries());
    for (int i = partition.startIndex; i <= partition.endIndex; ++i) {
        processCell(data, result, operations.at(i).object, toInt(threadIdx.x), toInt(blockDim.x));
    }
#endif
}

__device__ __inline__ void CommunicatorProcessor::processCell(SimulationData& data, SimulationStatistics& statistics, Object* object, int lane, int numLanes)
{
    __shared__ bool shouldProcess;
    if (threadIdx.x == 0) {
        shouldProcess = NeuronProcessor::isManuallyTriggered(data, object);
    }
    __syncthreads();

    if (shouldProcess) {
        auto const& mode = object->typeData.cell.cellTypeData.communicator.mode;
        if (mode == CommunicatorMode_Sender) {
            processSender(data, statistics, object, lane, numLanes);
        }
        // Receiver mode: signals are set by senders, no additional processing needed
    }

    // Thread 0 must not overwrite the shared data for the next cell before every thread has finished this one, otherwise warps run out of step
    __syncthreads();
}

__device__ __inline__ void CommunicatorProcessor::processSender(SimulationData& data, SimulationStatistics& statistics, Object* object, int lane, int numLanes)
{
    __shared__ int range;
    __shared__ float2 senderPos;
    __shared__ bool senderFrontValid;
    __shared__ InformationSource source;

    if (threadIdx.x == 0) {
        auto& cell = object->typeData.cell;
        auto& sender = cell.cellTypeData.communicator.modeData.sender;
        range = sender.range;
        senderPos = object->pos;
        senderFrontValid = cell.frontAngle != VALUE_NOT_SET_FLOAT;
        if (senderFrontValid) {
            auto const& signals = cell.neuralActivity.signals;
            source.direction = ObjectConnectionProcessor::convertAngleSignalToAbsoluteDirection(data, object, signals[Channels::CommunicatorAngle]);
            source.infinitelyFar = DistanceSignal::isInfinite(signals[Channels::CommunicatorDistance]);
            source.distance = source.infinitelyFar ? 0.0f : DistanceSignal::decode(signals[Channels::CommunicatorDistance]);
        }
    }
    __syncthreads();

    // The sender must have an initialized front direction
    if (!senderFrontValid) {
        return;
    }

    // Matching lambda to check if a cell is a valid receiver
    auto isMatch = [&object](Object* otherObject) {
        // Must be a communicator in receiver mode
        if (otherObject->type != ObjectType_Cell) {
            return false;
        }
        if (otherObject->typeData.cell.cellType != CellType_Communicator
            || otherObject->typeData.cell.cellTypeData.communicator.mode != CommunicatorMode_Receiver) {
            return false;
        }

        // Must be from a different creature
        if (object->typeData.cell.isSameCreature(&otherObject->typeData.cell)) {
            return false;
        }

        auto const& receiver = otherObject->typeData.cell.cellTypeData.communicator.modeData.receiver;

        // Check color restriction
        if (!((receiver.restrictToColors >> object->color) & 1)) {
            return false;
        }

        // Check lineage restriction
        if (receiver.restrictToLineage != LineageRestriction_No) {
            if (receiver.restrictToLineage == LineageRestriction_RelatedLineage) {
                if (!object->typeData.cell.creature->isSameLineage(otherObject->typeData.cell.creature)) {
                    return false;
                }
            } else if (receiver.restrictToLineage == LineageRestriction_UnrelatedLineage) {
                if (object->typeData.cell.creature->isSameLineage(otherObject->typeData.cell.creature)) {
                    return false;
                }
            }
        }

        return true;
    };

    // Calculate the total number of scan positions in the [-range, range] x [-range, range] region
    int diameter = 2 * range + 1;
    int totalPositions = diameter * diameter;

    // Each thread scans different positions in parallel
    for (int idx = lane; idx < totalPositions; idx += numLanes) {
        int dx = (idx % diameter) - range;
        int dy = (idx / diameter) - range;

        // Check if within circular range
        float distSquared = static_cast<float>(dx * dx + dy * dy);
        if (distSquared > range * range) {
            continue;
        }

        float2 scanPos = {senderPos.x + static_cast<float>(dx), senderPos.y + static_cast<float>(dy)};
        data.world.correctPosition(scanPos);

        // Check all cells at this position (including overlapping cells)
        auto records = data.objectGrid.getRecords();
        int otherIndex = data.objectGrid.getFirstIndex(scanPos);
        while (otherIndex >= 0) {
            auto const& otherRecord = records[otherIndex];
            auto otherObject = otherRecord.self;
            if (isMatch(otherObject)) {
                tryTransmitSignal(data, object, otherObject, source);
            }
            otherIndex = otherRecord.nextObjectIndex;
        }
    }
}

__inline__ __device__ bool
CommunicatorProcessor::tryTransmitSignal(SimulationData& data, Object* senderObject, Object* receiverObject, InformationSource const& source)
{
    auto toReceiver = data.world.getCorrectedDirection(receiverObject->pos - senderObject->pos);

    auto const& sender = senderObject->typeData.cell.cellTypeData.communicator.modeData.sender;
    if (sender.oneway) {
        // Direction gating: only send if the receiver deviates by more than the one-way angle from the encoded facing direction
        auto maxCosine = cosf(Const::CommunicatorOnewayMinAngle * Const::DEG_TO_RAD);
        if (Math::dot(toReceiver, source.direction) >= maxCosine * Math::length(toReceiver)) {
            return false;
        }
    }

    // The receiver must have an initialized front direction
    if (receiverObject->typeData.cell.frontAngle == VALUE_NOT_SET_FLOAT) {
        return false;
    }

    auto sourceDirectionFromReceiver = source.direction;
    auto sourceDistanceSignalOfReceiver = 0.0f;
    if (!source.infinitelyFar) {
        auto receiverToSource = source.direction * source.distance - toReceiver;
        auto receiverToSourceLength = Math::length(receiverToSource);
        if (receiverToSourceLength > NEAR_ZERO) {
            sourceDirectionFromReceiver = receiverToSource / receiverToSourceLength;
        }
        auto pathLength = source.distance + Math::length(toReceiver);
        sourceDistanceSignalOfReceiver = DistanceSignal::encode(pathLength);
    }

    auto isAccepted = false;
    LockHelper::executeLocked(*receiverObject, [&] {
        auto& receiverSignals = receiverObject->typeData.cell.neuralActivity.signals;
        isAccepted = DistanceSignal::isAtLeastAsClose(sourceDistanceSignalOfReceiver, receiverSignals[Channels::CommunicatorDistance]);
        if (isAccepted) {
            copyChannels(receiverSignals, senderObject->typeData.cell.neuralActivity.signals);
            receiverSignals[Channels::CommunicatorAngle] =
                ObjectConnectionProcessor::convertAbsoluteDirectionToAngleSignal(data, receiverObject, sourceDirectionFromReceiver);
            receiverSignals[Channels::CommunicatorDistance] = sourceDistanceSignalOfReceiver;
        }
    });
    return isAccepted;
}
