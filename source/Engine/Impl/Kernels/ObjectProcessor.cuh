#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <Data/CellTypeConstants.h>

#include "cuda_runtime_api.h"
#include "sm_60_atomic_functions.h"

#include "ConstructorHelper.cuh"
#include "ObjectConnectionProcessor.cuh"
#include "RawEnergyHelper.cuh"

namespace cg = cooperative_groups;

class ObjectProcessor
{
public:
    __inline__ __device__ static void clearDensityGrid(SimulationData& data);
    __inline__ __device__ static void fillGrids(SimulationData& data);

    __inline__ __device__ static void calcFluidForces_reconnectCells_correctOverlap(SimulationData& data);
    __inline__ __device__ static void checkAndApplyForces(SimulationData& data);  // Prerequisite: data from calcFluidForces_reconnectCells_correctOverlap

    template <bool CalcAngularForces>
    __inline__ __device__ static void calcConnectionForces(SimulationData& data, bool tearOverstretchedConnections);
    __inline__ __device__ static void verletPositionUpdate(SimulationData& data);
    __inline__ __device__ static void verletVelocityUpdate(SimulationData& data);

    __inline__ __device__ static void applyInnerFriction(SimulationData& data);
    __inline__ __device__ static void applyFriction(SimulationData& data);

    __inline__ __device__ static void radiation(SimulationData& data);

    __inline__ __device__ static void resetDensity(SimulationData& data);

private:
    static auto constexpr MaxObjectsPerGridPosition = 10;
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

__inline__ __device__ void ObjectProcessor::clearDensityGrid(SimulationData& data)
{
    data.preprocessedSimulationData.densityGrid.clear();
}

__inline__ __device__ void ObjectProcessor::fillGrids(SimulationData& data)
{
    auto numObjects = data.entities.objects.getNumEntries();
    auto const partition = calcSystemThreadPartition(numObjects);
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto object = data.entities.objects.at(index);
        data.objectGrid.set(index, object);
        if (object->isSolid()) {
            data.solidGrid.set(object);
        }
        if (object->type == ObjectType_FreeCell) {
            data.preprocessedSimulationData.densityGrid.addFreeCell(object);
        }

        data.forces.at(index) = {0, 0};

        // Index for the forces, only cells lose it during a timestep
        if (object->tempValue1.as_uint32_float.uint32Part != index) {
            object->tempValue1.as_uint32_float.uint32Part = index;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        data.objectGrid.setNumObjects(numObjects);
    }
}

namespace
{
    __inline__ __device__ float calcKernel(float q)
    {
        float result;
        if (q < 1) {
            result = 2.0f / 3.0f - q * q + 0.5f * q * q * q;
        } else if (q < 2) {
            result = 2.0f - q;
            result = result * result * result / 6;
        } else {
            result = 0;
        }
        result *= 3.0f / (2.0f * Const::PI);
        return result;
    }

    __inline__ __device__ float calcKernel_d(float q)
    {
        float result;
        if (q < 1) {
            result = -2 * q + 3.0f / 2.0f * q * q;
        } else if (q < 2) {
            result = -0.5f * (2.0f - q) * (2.0f - q);
        } else {
            result = 0;
        }
        result *= 3.0f / (2.0f * Const::PI);
        return result;
    }

    // An object is registered in the map cell that contains its position, so all objects of a cell lie within
    // its unit square. If that square is entirely farther away than the interaction cutoff, the cell cannot
    // contribute and neither its map lookup nor its object chain has to be touched. The scan rectangle is a
    // square around a circular interaction range, so this skips its corners.
    __inline__ __device__ bool isCellInRange(float2 const& pos, int cellPosX, int cellPosY, float cutoffSquared)
    {
        auto deltaX = fmaxf(fmaxf(toFloat(cellPosX) - pos.x, pos.x - toFloat(cellPosX + 1)), 0.0f);
        auto deltaY = fmaxf(fmaxf(toFloat(cellPosY) - pos.y, pos.y - toFloat(cellPosY + 1)), 0.0f);
        return deltaX * deltaX + deltaY * deltaY <= cutoffSquared;
    }

    // Splits the linear scan index into a row and a column without an integer division, which the GPU
    // emulates in software. The rounding of the float division is corrected by the following comparisons.
    __inline__ __device__ int2 calcScanPos(int2 const& scanOrigin, int scanIndex, int scanLength, float invScanLength)
    {
        auto row = toInt(toFloat(scanIndex) * invScanLength);
        auto column = scanIndex - row * scanLength;
        if (column < 0) {
            --row;
            column += scanLength;
        } else if (column >= scanLength) {
            ++row;
            column -= scanLength;
        }
        return {scanOrigin.x + column, scanOrigin.y + row};
    }
}

__inline__ __device__ void ObjectProcessor::calcFluidForces_reconnectCells_correctOverlap(SimulationData& data)
{
    auto const warp = cg::tiled_partition<WARP_SIZE>(cg::this_thread_block());
    __shared__ uint64_t closestFixedObjects[MAX_FLUID_WARPS_PER_BLOCK];  // Distance in the upper half and index in the lower one
    auto& closestFixedObject_shared = closestFixedObjects[toInt(threadIdx.x) / WARP_SIZE];

    auto& objects = data.entities.objects;
    auto const partition = calcWarpPartition(objects.getNumEntries());
    auto const& smoothingLength_base = cudaSimulationParameters.smoothingLength.value;
    auto forces = data.forces.getArray();

    for (int objectIndex = partition.startIndex; objectIndex <= partition.endIndex; ++objectIndex) {
        auto object = objects.at(objectIndex);

        // Own fields in registers: the writes inside the scan would force a reload from the full Object per neighbor
        auto objectPos = object->pos;
        auto objectVel = object->vel;
        auto objectDensity = object->density;
        auto objectType = object->type;
        auto objectNumConnections = toInt(object->numConnections);
        auto objectIsStatic = object->isStatic();
        auto objectDetached = object->detached();
        auto objectIsSticky = object->isSticky();

        auto isObjectFluid = objectType == ObjectType_Fluid;

        // Bitsets: a fluid calculates the forces for both objects, the contacts of rigid bodies are resolved in RigidBodyProcessor
        auto ignoredTypes = isObjectFluid ? 0 : 1 << ObjectType_Fluid;
        auto typesWithoutForces = 1 << ObjectType_RigidSolid;
        if (objectType == ObjectType_RigidSolid) {
            ignoredTypes |= 1 << ObjectType_RigidSolid;
            typesWithoutForces = ~0;
        }

        auto smoothingLength = isObjectFluid ? smoothingLength_base * 2.0f : smoothingLength_base;  // Use larger smoothing length for fluids

        auto cellFusionVelocity =
            warp.thread_rank() == 0 ? ParameterCalculator::calcParameter(cudaSimulationParameters.objectFusionVelocity, data, objectPos) : 0.0f;
        cellFusionVelocity = warp.shfl(cellFusionVelocity, 0);

        if (warp.thread_rank() == 0) {
            closestFixedObject_shared = VALUE_NOT_SET_UINT64;
        }
        warp.sync();

        // Per-thread accumulators, factors that are the same for all neighbors are applied after the scan
        float2 localF_pressure = {0, 0};
        float2 localF_other = {0, 0};
        float2 localCellPosDelta = {0, 0};
        float localDensity = 0;

        auto radiusInt = toInt(ceilf(smoothingLength * 2));
        auto scanLength = radiusInt * 2 + 1;
        auto scanOrigin = int2{floorInt(objectPos.x) - radiusInt, floorInt(objectPos.y) - radiusInt};
        auto cutoffSquared = smoothingLength * smoothingLength * 4;
        auto invScanLength = 1.0f / toFloat(scanLength);

        auto localClosestFixedObjectIndex = -1;
        auto localClosestFixedObjectDistance = smoothingLength * 4;  // Larger than the distances of all found objects

        auto invSmoothingLength = 1.0f / smoothingLength;
        auto invSmoothingLengthCubed = invSmoothingLength * invSmoothingLength * invSmoothingLength;
        auto pressureFactor = cudaSimulationParameters.pressureStrength.value * 2.0f * invSmoothingLengthCubed;
        auto viscosityFactor = cudaSimulationParameters.viscosityStrength.value * 2.0f * invSmoothingLengthCubed;
        auto boundaryFactor = pressureFactor * 0.3f / max(NEAR_ZERO, objectDensity);

        // For simplicity pressure = density, optimization: using the density from last time step
        auto pressurePerSquaredDensity = objectDensity / max(NEAR_ZERO, objectDensity * objectDensity);

        auto canFuse = [&](LightObject const& other) {
            return Math::length(objectVel - other.vel) >= cellFusionVelocity && objectNumConnections < MAX_OBJECT_CONNECTIONS
                && other.numConnections < MAX_OBJECT_CONNECTIONS && (objectIsSticky || other.isSticky()) && !objectIsStatic;
        };

        auto records = data.objectGrid.getRecords();
        for (int scanIndex = toInt(warp.thread_rank()); scanIndex < scanLength * scanLength; scanIndex += warp.size()) {
            int2 scanPos = calcScanPos(scanOrigin, scanIndex, scanLength, invScanLength);
            if (!isCellInRange(objectPos, scanPos.x, scanPos.y, cutoffSquared)) {
                continue;
            }
            data.world.correctPosition(scanPos);
            int otherIndex = data.objectGrid.getFirstIndex(scanPos);
            for (int level = 0; level < MaxObjectsPerGridPosition; ++level) {
                if (otherIndex < 0) {
                    break;
                }
                auto otherObjectIndex = otherIndex;
                auto other = records[otherObjectIndex];  // One vectorized load instead of a global access per field
                otherIndex = other.nextObjectIndex;
                auto isOtherFluid = other.type == ObjectType_Fluid;
                if ((ignoredTypes >> other.type) & 1) {
                    continue;
                }
                auto posDelta = objectPos - other.pos;

                data.world.correctDirection(posDelta);
                auto adaptedDistance = Math::length(posDelta);
                if (adaptedDistance * invSmoothingLength > 2.0f) {
                    continue;
                }
                auto origDistance = adaptedDistance;
                if ((objectNumConnections < 3 || other.numConnections < 3) && objectType == ObjectType_Cell && other.type == ObjectType_Cell
                    && object->typeData.cell.isSameCreature(&other.self->typeData.cell)
                    && object->typeData.cell.constructionId != other.self->typeData.cell.constructionId) {
                    adaptedDistance *= 2.0f;  // Reduce range of cell repulsion within creature by scaling distance
                }
                auto normalizedDistance = adaptedDistance * invSmoothingLength;
                if (normalizedDistance > 2.0f || objectDetached + other.detached() == 1) {
                    continue;
                }

                // Forces between a fluid and another object: a heavier object repels more strongly
                if (isObjectFluid && !isOtherFluid) {
                    if (adaptedDistance > NEAR_ZERO) {
                        auto F_boundary = posDelta / (-adaptedDistance) * calcKernel_d(normalizedDistance) * getMassForSPH(&other) * boundaryFactor;
                        localF_other += F_boundary;
                        if (!other.isStatic()) {
                            atomicAdd(&forces[otherObjectIndex].x, -F_boundary.x);
                            atomicAdd(&forces[otherObjectIndex].y, -F_boundary.y);
                        }
                    }
                    continue;
                }

                if ((typesWithoutForces >> other.type) & 1) {
                    if (!other.isStatic() && canFuse(other)) {
                        ObjectConnectionProcessor::scheduleAddConnectionPair(data, object, other.self);
                    }
                    continue;
                }

                if (other.isStatic()) {
                    if (origDistance < localClosestFixedObjectDistance) {
                        localClosestFixedObjectIndex = otherObjectIndex;
                        localClosestFixedObjectDistance = origDistance;
                    }
                } else {

                    // Calc density
                    auto otherMass = getMassForSPH(&other);
                    localDensity += otherMass * calcKernel(normalizedDistance);

                    if (object != other.self) {

                        // Overlap correction
                        if (!objectIsStatic && origDistance < cudaSimulationParameters.minObjectDistance.value) {
                            localCellPosDelta.x += posDelta.x * cudaSimulationParameters.minObjectDistance.value / 5;
                            localCellPosDelta.y += posDelta.y * cudaSimulationParameters.minObjectDistance.value / 5;
                        }

                        auto velDelta = objectVel - other.vel;
                        bool isConnected = false;
                        for (int i = 0; i < objectNumConnections; ++i) {
                            auto const& connectedObject = object->connections[i].object;
                            if (connectedObject == other.self) {
                                isConnected = true;
                            }
                        }
                        if (!isConnected) {

                            // Calc forces
                            if (adaptedDistance > NEAR_ZERO) {
                                auto kernel_d = calcKernel_d(normalizedDistance);

                                auto F_pressureDelta =
                                    posDelta / (-adaptedDistance) * (pressurePerSquaredDensity + 1.0f / other.density) * kernel_d * otherMass;
                                localF_pressure.x += F_pressureDelta.x;
                                localF_pressure.y += F_pressureDelta.y;

                                auto F_viscosityDelta =
                                    velDelta / other.density * adaptedDistance * kernel_d / (adaptedDistance * adaptedDistance + 0.25f) * otherMass;
                                localF_other.x += F_viscosityDelta.x * viscosityFactor;
                                localF_other.y += F_viscosityDelta.y * viscosityFactor;
                            }
                        }

                        // Fusion
                        if (canFuse(other)) {
                            ObjectConnectionProcessor::scheduleAddConnectionPair(data, object, other.self);
                        }
                    }
                }
            }
        }

        // Warp-level reduction: the leader ends up with this object's totals in registers
        float2 F_pressure = {cg::reduce(warp, localF_pressure.x, cg::plus<float>()), cg::reduce(warp, localF_pressure.y, cg::plus<float>())};
        float2 F_other = {cg::reduce(warp, localF_other.x, cg::plus<float>()), cg::reduce(warp, localF_other.y, cg::plus<float>())};
        float2 cellPosDelta = {cg::reduce(warp, localCellPosDelta.x, cg::plus<float>()), cg::reduce(warp, localCellPosDelta.y, cg::plus<float>())};

        // The scan may not reach the object itself at crowded grid positions, but its density must not be zero
        auto minDensity = getMassForSPH(object) * calcKernel(0);
        float density = max(minDensity, cg::reduce(warp, localDensity, cg::plus<float>())) * invSmoothingLength * invSmoothingLength;

        if (localClosestFixedObjectIndex >= 0) {
            alienAtomicMin64(
                &closestFixedObject_shared,
                static_cast<uint64_t>(__float_as_uint(localClosestFixedObjectDistance)) << 32 | static_cast<uint32_t>(localClosestFixedObjectIndex));
        }
        warp.sync();

        if (warp.thread_rank() == 0) {
            float2 force = F_pressure * pressureFactor * density + F_other;

            // Calc forces only to the closest fixed object
            if (closestFixedObject_shared != VALUE_NOT_SET_UINT64) {
                auto closestFixedObject = objects.at(static_cast<uint32_t>(closestFixedObject_shared));
                auto closestFixedObjectDistance = __uint_as_float(static_cast<uint32_t>(closestFixedObject_shared >> 32));
                auto connectedToObject = false;
                auto numConnections = closestFixedObject->numConnections;
                for (int i = 0; i < numConnections; ++i) {
                    if (closestFixedObject->connections[i].object == object) {
                        connectedToObject = true;
                        break;
                    }
                }

                if (!connectedToObject) {
                    float2 r{0, 0};
                    if (closestFixedObject->numConnections <= 1) {
                        r = data.world.getCorrectedDirection(objectPos - closestFixedObject->pos);
                    } else {
                        auto angleToObject = Math::angleOfVector(data.world.getCorrectedDirection(objectPos - closestFixedObject->pos));
                        for (int i = 0; i < numConnections; ++i) {
                            auto otherObject1 = closestFixedObject->connections[i].object;
                            auto otherObject2 = closestFixedObject->connections[(i + 1) % numConnections].object;
                            auto angleToOtherObject1 = Math::angleOfVector(data.world.getCorrectedDirection(otherObject1->pos - closestFixedObject->pos));
                            auto angleToOtherObject2 = Math::angleOfVector(data.world.getCorrectedDirection(otherObject2->pos - closestFixedObject->pos));
                            if (Math::isAngleInBetween(angleToOtherObject1, angleToOtherObject2, angleToObject)) {
                                r = otherObject2->pos - otherObject1->pos;
                                Math::rotateQuarterCounterClockwise(r);
                                break;
                            }
                        }
                    }
                    auto vr = objectVel - closestFixedObject->vel;
                    auto dot_vr_r = Math::dot(vr, r);

                    if (dot_vr_r < 0) {
                        auto truncated_r_squared = max(0.05f, Math::lengthSquared(r));
                        auto truncated_distance = max(0.05f, closestFixedObjectDistance);
                        force += (vr - r * 2 * dot_vr_r / truncated_r_squared + closestFixedObject->vel - objectVel) / truncated_distance;
                    }
                }
            }

            object->pos = objectPos + cellPosDelta;
            object->density = density;
            atomicAdd(&forces[objectIndex].x, force.x);  // Fluids may change the forces on other objects at the same time
            atomicAdd(&forces[objectIndex].y, force.y);
        }
        warp.sync();
    }
}

__inline__ __device__ void ObjectProcessor::checkAndApplyForces(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto forces = data.forces.getArray();
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->isStatic()) {
            continue;
        }

        auto force = forces[index];
        if (object->type != ObjectType_RigidSolid
            && Math::length(force) > ParameterCalculator::calcParameter(cudaSimulationParameters.maxForce, data, object->pos, object->color)) {
            if (data.primaryNumberGen.random() < cudaSimulationParameters.maxForceDecayProbability) {
                ObjectConnectionProcessor::scheduleDeleteAllConnections(data, object);
            }
        }

        auto acceleration = force / max(0.05f, object->density) * 0.5f;
        if (Math::length(acceleration) > cudaSimulationParameters.maxAcceleration) {
            acceleration = Math::getNormalized(acceleration) * cudaSimulationParameters.maxAcceleration;
        }
        object->vel += acceleration;
        if (Math::length(object->vel) > cudaSimulationParameters.maxVelocity.value) {
            object->vel = Math::getNormalized(object->vel) * cudaSimulationParameters.maxVelocity.value;
        }
        forces[index] = {0, 0};
    }
}

template <bool CalcAngularForces>
__inline__ __device__ void ObjectProcessor::calcConnectionForces(SimulationData& data, bool tearOverstretchedConnections)
{
    auto& objects = data.entities.objects;
    auto forces = data.forces.getArray();
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (0 == object->numConnections /* || object->isStatic()*/) {
            continue;
        }
        float2 force{0, 0};
        auto prevConnectedObject = object->connections[object->numConnections - 1].object;
        float2 prevDisplacement = prevConnectedObject->pos - object->pos;
        data.world.correctDirection(prevDisplacement);
        auto cellStiffnessSquared = object->stiffness * object->stiffness;

        // Rigid bodies keep their shape without forces
        auto isRigid = object->type == ObjectType_RigidSolid;
        auto isPrevConnectionRigid = isRigid && prevConnectedObject->type == ObjectType_RigidSolid;

        auto numConnections = object->numConnections;
        auto prevAngle = CalcAngularForces ? Math::angleOfVector(prevDisplacement) : 0.0f;
        auto prevForceIndex = CalcAngularForces ? prevConnectedObject->tempValue1.as_uint32_float.uint32Part : 0u;
        for (int i = 0; i < numConnections; ++i) {
            auto connectedObject = object->connections[i].object;
            auto connectedObjectStiffnessSquared = connectedObject->stiffness * connectedObject->stiffness;

            auto displacement = connectedObject->pos - object->pos;
            data.world.correctDirection(displacement);

            auto isConnectionRigid = isRigid && connectedObject->type == ObjectType_RigidSolid;

            auto actualDistance = Math::length(displacement);
            if (tearOverstretchedConnections && connectedObject > object && !isConnectionRigid) {
                auto maxDistance =
                    min(cudaSimulationParameters.maxBindingDistance.value[object->color],
                        cudaSimulationParameters.maxBindingDistance.value[connectedObject->color]);
                if (actualDistance > maxDistance) {
                    ObjectConnectionProcessor::scheduleDeleteConnectionPair(data, object, connectedObject);
                }
            }
            auto bondDistance = object->connections[i].distance;
            auto deviation = actualDistance - bondDistance;
            auto direction = actualDistance > NEAR_ZERO ? displacement / actualDistance : float2{1.0f, 0.0f};
            if (!isConnectionRigid) {
                force = force + direction * deviation * (cellStiffnessSquared + connectedObjectStiffnessSquared) / 6;
            }
            if constexpr (CalcAngularForces) {
                auto referenceAngleFromPrevious = object->connections[i].angleFromPrevious;

                auto r1 = prevDisplacement;
                auto r2 = displacement;
                Math::rotateQuarterClockwise(r1);
                Math::rotateQuarterCounterClockwise(r2);

                auto angle = Math::angleOfVector(displacement);
                auto theta = Math::getNormalizedAngle(angle - prevAngle, 0.0f);
                prevAngle = angle;

                if (theta < referenceAngleFromPrevious) {
                    r1 *= -1.0f;
                    r2 *= -1.0f;
                }
                auto g = isConnectionRigid && isPrevConnectionRigid
                    ? 0.0f
                    : 5e-4f * abs(Math::getNormalizedAngle(theta - referenceAngleFromPrevious, -180.0f)) * cellStiffnessSquared;
                auto strength1 = g / max(Math::lengthSquared(r1), 0.1f);
                auto strength2 = g / max(Math::lengthSquared(r2), 0.1f);
                auto force2 = r1 * strength1;
                auto force1 = r2 * strength2;

                auto forceIndex = connectedObject->tempValue1.as_uint32_float.uint32Part;
                atomicAdd(&forces[forceIndex].x, force1.x);
                atomicAdd(&forces[forceIndex].y, force1.y);
                atomicAdd(&forces[prevForceIndex].x, force2.x);
                atomicAdd(&forces[prevForceIndex].y, force2.y);
                prevForceIndex = forceIndex;
                force -= force1 + force2;
            }

            prevDisplacement = displacement;
            isPrevConnectionRigid = isConnectionRigid;
        }
        if constexpr (CalcAngularForces) {
            atomicAdd(&forces[index].x, force.x);
            atomicAdd(&forces[index].y, force.y);
        } else {
            forces[index] += force;  // No other thread changes the value
        }
    }
}

__inline__ __device__ void ObjectProcessor::verletPositionUpdate(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto forces = data.forces.getArray();
    auto previousForces = data.previousForces.getArray();
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->type == ObjectType_RigidSolid) {
            previousForces[index] = forces[index];
            forces[index] = {0, 0};
            continue;  // Is moved with its body in RigidBodyProcessor
        }
        if (object->isStatic()) {
            object->pos += object->vel * cudaSimulationParameters.timestepSize.value;
            data.world.correctPosition(object->pos);
        } else {
            auto force = forces[index];
            object->pos += object->vel * cudaSimulationParameters.timestepSize.value
                + force * cudaSimulationParameters.timestepSize.value * cudaSimulationParameters.timestepSize.value / 2;
            data.world.correctPosition(object->pos);
            previousForces[index] = force;  // Save forces from first step for averaging
            forces[index] = {0, 0};
        }
    }
}

__inline__ __device__ void ObjectProcessor::verletVelocityUpdate(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto forces = data.forces.getArray();
    auto previousForces = data.previousForces.getArray();
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto acceleration = (forces[index] + previousForces[index]) / 2;
        if (acceleration.x == 0 && acceleration.y == 0) {
            continue;  // Objects without connections
        }
        auto& object = objects.at(index);
        if (!object->isStatic()) {
            object->vel += acceleration * cudaSimulationParameters.timestepSize.value;
        }
    }
}

__inline__ __device__ void ObjectProcessor::applyInnerFriction(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    auto const innerFriction = cudaSimulationParameters.innerFriction.value;
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->isStatic()) {
            continue;
        }
        for (int index = 0; index < object->numConnections; ++index) {
            auto connectedObject = object->connections[index].object;
            if (connectedObject->isStatic()) {
                continue;
            }
            auto posDelta = object->pos - connectedObject->pos;
            auto distance = Math::length(posDelta);
            if (distance > NEAR_ZERO) {
                auto direction = posDelta / distance;
                auto velDelta = object->vel - connectedObject->vel;
                auto velDelta_part = Math::dot(velDelta, direction);

                auto delta = direction * innerFriction * velDelta_part;
                atomicAdd(&object->vel.x, -delta.x * 0.5f);
                atomicAdd(&object->vel.y, -delta.y * 0.5f);
                atomicAdd(&connectedObject->vel.x, delta.x * 0.5f);
                atomicAdd(&connectedObject->vel.y, delta.y * 0.5f);
            }
        }
    }
}

__inline__ __device__ void ObjectProcessor::applyFriction(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->isStatic()) {
            continue;
        }

        auto friction = ParameterCalculator::calcParameter(cudaSimulationParameters.friction, data, object->pos);
        object->vel = object->vel * (1.0f - friction);
    }
}

__inline__ __device__ void ObjectProcessor::radiation(SimulationData& data)
{
    auto& objects = data.entities.objects;

    auto partition = calcSystemThreadPartition(objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);
        if (object->isStatic()) {
            continue;
        }
        if (object->isSolid() || object->type == ObjectType_Fluid) {
            continue;
        }
        if (data.primaryNumberGen.randomForAllThreads() < cudaSimulationParameters.radiationProbability) {

            auto radiation1 = 0.0f;
            auto radiation2 = 0.0f;
            auto usableEnergy = 0.0f;
            auto rawEnergy = 0.0f;
            auto age = 0u;

            // Fill radiation values based on object type
            if (object->type == ObjectType_Cell) {
                usableEnergy = object->typeData.cell.usableEnergy;
                rawEnergy = object->typeData.cell.getRawEnergy();
                age = object->typeData.cell.age;
            } else if (object->type == ObjectType_FreeCell) {
                rawEnergy = object->typeData.freeCell.energy;
                age = object->typeData.freeCell.age;
            }

            if (usableEnergy > cudaSimulationParameters.radiationType2_energyThreshold.value[object->color]) {
                radiation1 += cudaSimulationParameters.radiationType2_strength.value[object->color];
            }
            if (rawEnergy > cudaSimulationParameters.radiationType2_energyThreshold.value[object->color]) {
                radiation2 += cudaSimulationParameters.radiationType2_strength.value[object->color];
            }
            if (age > cudaSimulationParameters.radiationType1_minimumAge.value[object->color]) {
                radiation1 += ParameterCalculator::calcParameter(cudaSimulationParameters.radiationType1_strength, data, object->pos, object->color);
                radiation2 += ParameterCalculator::calcParameter(cudaSimulationParameters.radiationType1_strength, data, object->pos, object->color);
            }
            radiation1 *= usableEnergy;
            radiation2 *= rawEnergy;

            radiation1 = max(min(radiation1 / cudaSimulationParameters.radiationProbability * data.primaryNumberGen.random() * 2, usableEnergy - 1), 0.0f);
            radiation2 = max(min(radiation2 / cudaSimulationParameters.radiationProbability * data.primaryNumberGen.random() * 2, rawEnergy - 1), 0.0f);

            // Radiate (same code for both cases)
            if (radiation1 > 0 || radiation2 > 0) {
                float2 particleVel = object->vel * cudaSimulationParameters.radiationVelocityMultiplier
                    + Math::unitVectorOfAngle(data.primaryNumberGen.random() * 360) * cudaSimulationParameters.radiationVelocityPerturbation;
                float2 particlePos = object->pos + Math::getNormalized(particleVel) * 1.5f
                    - particleVel;  // Minus particleVel because particle will still be moved in current time step
                data.world.correctPosition(particlePos);

                EnergyProcessor::createEnergyParticle(data, particlePos, particleVel, object->color, radiation1 + radiation2);

                // Update energy based on object type
                if (object->type == ObjectType_Cell) {
                    object->typeData.cell.usableEnergy -= radiation1;
                    RawEnergyHelper::removeFromAllColors(object->typeData.cell, radiation2);
                } else if (object->type == ObjectType_FreeCell) {
                    object->typeData.freeCell.energy -= radiation2;
                }
            }
        }
    }
}

__inline__ __device__ void ObjectProcessor::resetDensity(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto partition = calcSystemThreadPartition(objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = objects.at(index);

        object->density = 1.0f;
    }
}
