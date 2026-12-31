#pragma once

#include "SimulationData.cuh"

// Objects of type ObjectType_RigidSolid that are connected with each other form a rigid body. The engine treats them like all other objects, so that
// fluids, cells, force fields and the user can change their velocities. Afterwards the velocities of all objects of a body are combined to one linear
// and one angular velocity, the contacts between the bodies are resolved and the objects are placed according to the motion of their body.
//
// Static objects determine the motion of their body: with one static object the body rotates around it like a wheel on its axle, with more of them it
// keeps its linear and angular velocity independently of all forces.
class RigidBodyProcessor
{
public:
    // Find bodies
    __inline__ __device__ static void collectObjects(SimulationData& data);
    __inline__ __device__ static void mergeConnectedObjects(SimulationData& data);
    __inline__ __device__ static void countObjects(SimulationData& data);

    // Calc motion
    __inline__ __device__ static void accumulateCenters(SimulationData& data);
    __inline__ __device__ static void accumulatePositions(SimulationData& data);
    __inline__ __device__ static void accumulateRotations(SimulationData& data);
    __inline__ __device__ static void calcMotions(SimulationData& data);

    // Resolve contacts
    __inline__ __device__ static void findContacts(SimulationData& data);
    __inline__ __device__ static void activateContacts(SimulationData& data);
    __inline__ __device__ static void calcImpulses(SimulationData& data);
    __inline__ __device__ static void applyImpulses(SimulationData& data);

    __inline__ __device__ static void moveObjects(SimulationData& data);

private:
    static auto constexpr MaxObjectsPerGridPosition = 10;
    static auto constexpr ContactDistance = 0.8f;        // Between the surfaces of two bodies, which run through the centers of the outer objects
    static auto constexpr ContactSearchRadius = 2.0f;    // Contacts are resolved before the surfaces touch each other
    static auto constexpr ContactFriction = 0.1f;        // Coulomb friction
    static auto constexpr PenetrationCorrection = 0.2f;  // Part of the penetration that is corrected in a timestep
    static auto constexpr MaxPenetrationCorrection = 0.2f;
    static auto constexpr PenetrationTolerance = 0.02f;
    static auto constexpr MinLeverArm = 0.01f;  // Relative to the distance from the pivot, a body on an axle cannot react to forces with smaller lever arms

    __inline__ __device__ static RigidSolid& getRigidSolid(SimulationData& data, int index);
    __inline__ __device__ static RigidBody& getBody(SimulationData& data, Object* object);
    __inline__ __device__ static bool isRepresentative(SimulationData& data, int index);
    __inline__ __device__ static int findRepresentative(SimulationData& data, int index);
    __inline__ __device__ static int findRepresentativeAndShortenPath(SimulationData& data, int index);
    __inline__ __device__ static void merge(SimulationData& data, int index, int otherIndex);

    __inline__ __device__ static bool determinesPivot(Object* object, RigidBody const& body);
    __inline__ __device__ static bool determinesRotation(Object* object, RigidBody const& body);

    __inline__ __device__ static float2 calcCenter(SimulationData& data, RigidBody const& body);
    __inline__ __device__ static float calcNumObjectsForPivot(RigidBody const& body);
    __inline__ __device__ static float2 calcRelPivot(RigidBody const& body);
    __inline__ __device__ static float2 calcFramePivot(RigidBody const& body);
    __inline__ __device__ static float2 calcVelocity(RigidBody const& body);

    __inline__ __device__ static bool canTouch(Object* object, LightObject const& other);
    __inline__ __device__ static float2 calcClosestPointOnConnection(float2 const& start, float2 const& end);

    __inline__ __device__ static float2 calcVelocityAt(float2 const& vel, float angularVel, float2 const& relPos);
    __inline__ __device__ static float2 calcContactVelocity(SimulationData& data, Object* object);
    __inline__ __device__ static float calcInverseMassAt(RigidBody const& body, float2 const& relPos, float2 const& direction);
    __inline__ __device__ static float calcInverseContactMass(SimulationData& data, Object* object, float2 const& direction);

    __inline__ __device__ static float cross(float2 const& a, float2 const& b) { return a.x * b.y - a.y * b.x; }

    template <typename Function>
    __inline__ __device__ static void forEachObject(SimulationData& data, Function const& function);
};

/************************************************************************/
/* Implementation                                                       */
/************************************************************************/

template <typename Function>
__inline__ __device__ void RigidBodyProcessor::forEachObject(SimulationData& data, Function const& function)
{
    auto const partition = calcSystemThreadPartition(data.rigidSolids.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        function(index, data.rigidSolids.at(index));
    }
}

__inline__ __device__ void RigidBodyProcessor::collectObjects(SimulationData& data)
{
    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto object = objects.at(index);
        if (object->type != ObjectType_RigidSolid) {
            continue;
        }
        auto& rigidSolid = object->typeData.rigidSolid;
        rigidSolid.bodyIndex = data.rigidSolids.tryAddEntry(object);

        auto& body = rigidSolid.body;
        body.numObjects = 0;
        body.numStaticObjects = 0;
        body.numOutdatedObjects = 0;
        body.motionSums.centerCosX = 0;
        body.motionSums.centerSinX = 0;
        body.motionSums.centerCosY = 0;
        body.motionSums.centerSinY = 0;
        body.motionSums.posX = 0;
        body.motionSums.posY = 0;
        body.motionSums.framePosX = 0;
        body.motionSums.framePosY = 0;
        body.motionSums.velX = 0;
        body.motionSums.velY = 0;
        body.motionSums.inertia = 0;
        body.motionSums.angularMomentum = 0;
        body.motionSums.rotationCos = 0;
        body.motionSums.rotationSin = 0;
    }
}

// Lock-free union-find: the object with the lowest index represents the body
__inline__ __device__ void RigidBodyProcessor::mergeConnectedObjects(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        for (int i = 0; i < object->numConnections; ++i) {
            auto connectedObject = object->connections[i].object;
            if (connectedObject->type == ObjectType_RigidSolid) {
                merge(data, index, connectedObject->typeData.rigidSolid.bodyIndex);
            }
        }
    });
}

__inline__ __device__ void RigidBodyProcessor::countObjects(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto representativeIndex = findRepresentative(data, index);
        object->typeData.rigidSolid.bodyIndex = representativeIndex;

        auto& body = getRigidSolid(data, representativeIndex).body;
        atomicAdd(&body.numObjects, 1);
        if (object->isStatic()) {
            atomicAdd(&body.numStaticObjects, 1);
        }

        // The frame does not fit any longer if objects have been added, removed or moved separately
        auto const& rigidSolid = object->typeData.rigidSolid;
        auto const& representative = getRigidSolid(data, representativeIndex);
        if (rigidSolid.frameSize != representative.frameSize || rigidSolid.frameId != representative.frameId) {
            atomicAdd(&body.numOutdatedObjects, 1);
        }
    });
}

__inline__ __device__ void RigidBodyProcessor::accumulateCenters(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& rigidSolid = object->typeData.rigidSolid;
        auto const& representative = getRigidSolid(data, rigidSolid.bodyIndex);
        auto& body = getBody(data, object);

        rigidSolid.isFrameOutdated = body.numOutdatedObjects > 0 || representative.frameSize != body.numObjects;
        if (rigidSolid.isFrameOutdated) {
            rigidSolid.relPos = {0, 0};
        }

        auto center = object->pos - rigidSolid.relPos;
        auto worldSize = data.world.getSize();
        auto angleX = center.x / toFloat(worldSize.x) * 2 * Const::PI;
        auto angleY = center.y / toFloat(worldSize.y) * 2 * Const::PI;
        atomicAdd(&body.motionSums.centerCosX, toDouble(cosf(angleX)));
        atomicAdd(&body.motionSums.centerSinX, toDouble(sinf(angleX)));
        atomicAdd(&body.motionSums.centerCosY, toDouble(cosf(angleY)));
        atomicAdd(&body.motionSums.centerSinY, toDouble(sinf(angleY)));
    });
}

__inline__ __device__ void RigidBodyProcessor::accumulatePositions(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& rigidSolid = object->typeData.rigidSolid;
        auto& body = getBody(data, object);

        rigidSolid.relPos += data.world.getCorrectedDirection(object->pos - rigidSolid.relPos - calcCenter(data, body));
        if (!determinesPivot(object, body)) {
            return;
        }
        atomicAdd(&body.motionSums.posX, toDouble(rigidSolid.relPos.x));
        atomicAdd(&body.motionSums.posY, toDouble(rigidSolid.relPos.y));
        atomicAdd(&body.motionSums.framePosX, toDouble(rigidSolid.framePos.x));
        atomicAdd(&body.motionSums.framePosY, toDouble(rigidSolid.framePos.y));
        atomicAdd(&body.motionSums.velX, toDouble(object->vel.x));
        atomicAdd(&body.motionSums.velY, toDouble(object->vel.y));
    });
}

__inline__ __device__ void RigidBodyProcessor::accumulateRotations(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& rigidSolid = object->typeData.rigidSolid;
        auto& body = getBody(data, object);

        rigidSolid.relPos -= calcRelPivot(body);
        if (rigidSolid.isFrameOutdated) {
            rigidSolid.framePos = rigidSolid.relPos;
            rigidSolid.frameSize = body.numObjects;
        }
        if (!determinesRotation(object, body)) {
            return;
        }
        auto framePosFromPivot = rigidSolid.isFrameOutdated ? rigidSolid.framePos : rigidSolid.framePos - calcFramePivot(body);
        atomicAdd(&body.motionSums.inertia, toDouble(Math::lengthSquared(framePosFromPivot)));
        atomicAdd(&body.motionSums.angularMomentum, toDouble(cross(rigidSolid.relPos, object->vel - calcVelocity(body))));
        atomicAdd(&body.motionSums.rotationCos, toDouble(Math::dot(framePosFromPivot, rigidSolid.relPos)));
        atomicAdd(&body.motionSums.rotationSin, toDouble(cross(framePosFromPivot, rigidSolid.relPos)));
    });
}

__inline__ __device__ void RigidBodyProcessor::calcMotions(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& rigidSolid = object->typeData.rigidSolid;
        if (rigidSolid.isFrameOutdated) {
            rigidSolid.frameId = data.rigidSolids.at(rigidSolid.bodyIndex)->id;
        }
        rigidSolid.contact.exists = false;
        if (!isRepresentative(data, index)) {
            return;
        }

        auto& body = rigidSolid.body;
        body.pivot = calcCenter(data, body) + calcRelPivot(body);
        data.world.correctPosition(body.pivot);
        body.framePivot = rigidSolid.isFrameOutdated ? float2{0, 0} : calcFramePivot(body);
        body.vel = calcVelocity(body);

        auto inertia = toFloat(body.motionSums.inertia);
        auto cosSum = toFloat(body.motionSums.rotationCos);
        auto sinSum = toFloat(body.motionSums.rotationSin);
        auto rotationLength = sqrtf(cosSum * cosSum + sinSum * sinSum);
        body.angularVel = inertia > NEAR_ZERO ? toFloat(body.motionSums.angularMomentum) / inertia : 0.0f;
        body.rotation = rotationLength > NEAR_ZERO ? float2{cosSum / rotationLength, sinSum / rotationLength} : float2{1.0f, 0.0f};

        // Every object has the same mass, which is used as unit
        body.inverseMass = body.numStaticObjects == 0 ? 1.0f / toFloat(body.numObjects) : 0.0f;
        body.inverseInertia = body.numStaticObjects <= 1 && inertia > NEAR_ZERO ? 1.0f / inertia : 0.0f;

        body.correctionVel = {0, 0};
        body.correctionAngularVel = 0;
        body.numActiveContacts = 0;
        body.impulseSums.impulseX = 0;
        body.impulseSums.impulseY = 0;
        body.impulseSums.angularImpulse = 0;
        body.impulseSums.correctionImpulseX = 0;
        body.impulseSums.correctionImpulseY = 0;
        body.impulseSums.correctionAngularImpulse = 0;
    });
}

// Each object touches at most the closest surface of another body. Together with the objects of the other body, for which the same applies, this is
// sufficient to describe the contact between two surfaces.
__inline__ __device__ void RigidBodyProcessor::findContacts(SimulationData& data)
{
    auto records = data.objectGrid.getRecords();
    auto const radiusInt = toInt(ceilf(ContactSearchRadius));

    forEachObject(data, [&](int index, Object* object) {
        Object* closestObject = nullptr;
        Object* closestConnectedObject = nullptr;
        float2 closestPoint{0, 0};  // Relative to the object
        auto closestDistance = ContactSearchRadius;

        int2 gridPos{floorInt(object->pos.x), floorInt(object->pos.y)};
        for (int dy = -radiusInt; dy <= radiusInt; ++dy) {
            for (int dx = -radiusInt; dx <= radiusInt; ++dx) {
                int2 scanPos{gridPos.x + dx, gridPos.y + dy};
                data.world.correctPosition(scanPos);
                auto otherIndex = data.objectGrid.getFirstIndex(scanPos);
                for (int level = 0; level < MaxObjectsPerGridPosition && otherIndex >= 0; ++level) {
                    auto const& other = records[otherIndex];
                    otherIndex = other.nextObjectIndex;
                    if (!canTouch(object, other)) {
                        continue;
                    }
                    auto otherObject = other.self;
                    auto otherRelPos = data.world.getCorrectedDirection(otherObject->pos - object->pos);
                    auto adoptIfCloser = [&](float2 const& point, Object* connectedObject) {
                        auto distance = Math::length(point);
                        if (distance < closestDistance) {
                            closestDistance = distance;
                            closestPoint = point;
                            closestObject = otherObject;
                            closestConnectedObject = connectedObject;
                        }
                    };
                    adoptIfCloser(otherRelPos, otherObject);
                    for (int i = 0; i < otherObject->numConnections; ++i) {
                        auto connectedObject = otherObject->connections[i].object;
                        if (connectedObject->type != otherObject->type) {
                            continue;
                        }
                        auto connectedRelPos = data.world.getCorrectedDirection(connectedObject->pos - object->pos);
                        adoptIfCloser(calcClosestPointOnConnection(otherRelPos, connectedRelPos), connectedObject);
                    }
                }
            }
        }
        if (!closestObject || closestDistance < NEAR_ZERO) {
            return;
        }

        auto& contact = object->typeData.rigidSolid.contact;
        contact.exists = true;
        contact.active = false;
        contact.normal = closestPoint / (-closestDistance);
        contact.gap = closestDistance - ContactDistance;
        contact.impulse = 0;
        contact.frictionImpulse = 0;
        contact.correctionImpulse = 0;

        if (closestObject->type == ObjectType_RigidSolid) {
            contact.otherBodyIndex = closestObject->typeData.rigidSolid.bodyIndex;
            contact.otherRelPos = closestObject->typeData.rigidSolid.relPos + data.world.getCorrectedDirection(object->pos + closestPoint - closestObject->pos);
        } else {
            contact.otherBodyIndex = RigidContact::NoBody;
            contact.otherVel = (closestObject->vel + closestConnectedObject->vel) / 2;
        }
    });
}

// The mass of a body is split among its active contacts, which makes the simultaneous calculation of their impulses stable
__inline__ __device__ void RigidBodyProcessor::activateContacts(SimulationData& data)
{
    auto const timestepSize = cudaSimulationParameters.timestepSize.value;
    forEachObject(data, [&](int index, Object* object) {
        auto& contact = object->typeData.rigidSolid.contact;
        if (!contact.exists) {
            return;
        }
        auto normalVel = Math::dot(calcContactVelocity(data, object), contact.normal);
        contact.active = contact.impulse > 0 || contact.gap < -PenetrationTolerance || normalVel * timestepSize < -max(contact.gap, 0.0f);
        if (!contact.active) {
            return;
        }
        atomicAdd(&getBody(data, object).numActiveContacts, 1);
        if (contact.otherBodyIndex != RigidContact::NoBody) {
            atomicAdd(&getRigidSolid(data, contact.otherBodyIndex).body.numActiveContacts, 1);
        }
    });
}

__inline__ __device__ void RigidBodyProcessor::calcImpulses(SimulationData& data)
{
    auto const timestepSize = cudaSimulationParameters.timestepSize.value;
    forEachObject(data, [&](int index, Object* object) {
        auto& contact = object->typeData.rigidSolid.contact;
        if (!contact.exists || !contact.active) {
            return;
        }
        auto& body = getBody(data, object);
        auto otherBody = contact.otherBodyIndex != RigidContact::NoBody ? &getRigidSolid(data, contact.otherBodyIndex).body : nullptr;

        auto const& normal = contact.normal;
        auto tangent = float2{-normal.y, normal.x};
        auto const& relPos = object->typeData.rigidSolid.relPos;
        auto inverseMass = calcInverseContactMass(data, object, normal);
        auto inverseTangentialMass = calcInverseContactMass(data, object, tangent);
        auto minInverseMass = (inverseMass + inverseTangentialMass) * MinLeverArm * MinLeverArm;
        if (inverseMass <= minInverseMass) {
            return;
        }

        // The bodies may approach each other until their surfaces touch
        auto contactVel = calcContactVelocity(data, object);
        auto minNormalVel = -max(contact.gap, 0.0f) / timestepSize;
        auto impulse = max(0.0f, contact.impulse - (Math::dot(contactVel, normal) - minNormalVel) / inverseMass);
        auto maxFrictionImpulse = ContactFriction * impulse;
        auto frictionImpulse = 0.0f;
        if (inverseTangentialMass > minInverseMass) {
            frictionImpulse = contact.frictionImpulse - Math::dot(contactVel, tangent) / inverseTangentialMass;
            frictionImpulse = max(-maxFrictionImpulse, min(maxFrictionImpulse, frictionImpulse));
        }
        auto impulseDelta = normal * (impulse - contact.impulse) + tangent * (frictionImpulse - contact.frictionImpulse);
        contact.impulse = impulse;
        contact.frictionImpulse = frictionImpulse;

        // Penetrations are corrected with separate velocities, which only change the positions. The bodies gain no energy by this.
        auto correctionVel = calcVelocityAt(body.correctionVel, body.correctionAngularVel, relPos);
        if (otherBody) {
            correctionVel = correctionVel - calcVelocityAt(otherBody->correctionVel, otherBody->correctionAngularVel, contact.otherRelPos);
        }
        auto penetration = max(-contact.gap - PenetrationTolerance, 0.0f);
        auto targetCorrectionVel = min(penetration * PenetrationCorrection, MaxPenetrationCorrection) / timestepSize;
        auto correctionImpulse = max(0.0f, contact.correctionImpulse - (Math::dot(correctionVel, normal) - targetCorrectionVel) / inverseMass);
        auto correctionImpulseDelta = normal * (correctionImpulse - contact.correctionImpulse);
        contact.correctionImpulse = correctionImpulse;

        auto addImpulses = [&](RigidBody& target, float2 const& contactPos, float sign) {
            atomicAdd(&target.impulseSums.impulseX, toDouble(impulseDelta.x * sign));
            atomicAdd(&target.impulseSums.impulseY, toDouble(impulseDelta.y * sign));
            atomicAdd(&target.impulseSums.angularImpulse, toDouble(cross(contactPos, impulseDelta) * sign));
            atomicAdd(&target.impulseSums.correctionImpulseX, toDouble(correctionImpulseDelta.x * sign));
            atomicAdd(&target.impulseSums.correctionImpulseY, toDouble(correctionImpulseDelta.y * sign));
            atomicAdd(&target.impulseSums.correctionAngularImpulse, toDouble(cross(contactPos, correctionImpulseDelta) * sign));
        };
        addImpulses(body, relPos, 1.0f);
        if (otherBody) {
            addImpulses(*otherBody, contact.otherRelPos, -1.0f);
        }
    });
}

__inline__ __device__ void RigidBodyProcessor::applyImpulses(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        if (!isRepresentative(data, index)) {
            return;
        }
        auto& body = object->typeData.rigidSolid.body;
        body.vel += float2{toFloat(body.impulseSums.impulseX), toFloat(body.impulseSums.impulseY)} * body.inverseMass;
        body.angularVel += toFloat(body.impulseSums.angularImpulse) * body.inverseInertia;
        body.correctionVel += float2{toFloat(body.impulseSums.correctionImpulseX), toFloat(body.impulseSums.correctionImpulseY)} * body.inverseMass;
        body.correctionAngularVel += toFloat(body.impulseSums.correctionAngularImpulse) * body.inverseInertia;

        body.numActiveContacts = 0;
        body.impulseSums.impulseX = 0;
        body.impulseSums.impulseY = 0;
        body.impulseSums.angularImpulse = 0;
        body.impulseSums.correctionImpulseX = 0;
        body.impulseSums.correctionImpulseY = 0;
        body.impulseSums.correctionAngularImpulse = 0;
    });
}

__inline__ __device__ void RigidBodyProcessor::moveObjects(SimulationData& data)
{
    auto const timestepSize = cudaSimulationParameters.timestepSize.value;
    forEachObject(data, [&](int index, Object* object) {
        auto const& body = getBody(data, object);

        auto angle = (body.angularVel + body.correctionAngularVel) * timestepSize;
        auto cosAngle = cosf(angle);
        auto sinAngle = sinf(angle);
        auto rotation = float2{body.rotation.x * cosAngle - body.rotation.y * sinAngle, body.rotation.x * sinAngle + body.rotation.y * cosAngle};

        auto& rigidSolid = object->typeData.rigidSolid;
        auto framePos = rigidSolid.framePos - body.framePivot;
        rigidSolid.relPos = {rotation.x * framePos.x - rotation.y * framePos.y, rotation.y * framePos.x + rotation.x * framePos.y};
        object->vel = calcVelocityAt(body.vel, body.angularVel, rigidSolid.relPos);
        if (object->isStatic() && object->vel.x == 0 && object->vel.y == 0) {
            return;  // Rounding errors must not move walls
        }
        object->pos = body.pivot + (body.vel + body.correctionVel) * timestepSize + rigidSolid.relPos;
        data.world.correctPosition(object->pos);
    });
}

__inline__ __device__ RigidSolid& RigidBodyProcessor::getRigidSolid(SimulationData& data, int index)
{
    return data.rigidSolids.at(index)->typeData.rigidSolid;
}

__inline__ __device__ RigidBody& RigidBodyProcessor::getBody(SimulationData& data, Object* object)
{
    return getRigidSolid(data, object->typeData.rigidSolid.bodyIndex).body;
}

__inline__ __device__ bool RigidBodyProcessor::isRepresentative(SimulationData& data, int index)
{
    return getRigidSolid(data, index).bodyIndex == index;
}

__inline__ __device__ int RigidBodyProcessor::findRepresentative(SimulationData& data, int index)
{
    auto parent = getRigidSolid(data, index).bodyIndex;
    while (parent != index) {
        index = parent;
        parent = getRigidSolid(data, index).bodyIndex;
    }
    return index;
}

// Must not run at the same time as the final assignment of the representatives, which it could overwrite with an object in between
__inline__ __device__ int RigidBodyProcessor::findRepresentativeAndShortenPath(SimulationData& data, int index)
{
    auto parent = getRigidSolid(data, index).bodyIndex;
    while (parent != index) {
        auto next = getRigidSolid(data, parent).bodyIndex;
        if (next != parent) {
            getRigidSolid(data, index).bodyIndex = next;
        }
        index = parent;
        parent = next;
    }
    return index;
}

__inline__ __device__ void RigidBodyProcessor::merge(SimulationData& data, int index, int otherIndex)
{
    index = findRepresentativeAndShortenPath(data, index);
    otherIndex = findRepresentativeAndShortenPath(data, otherIndex);
    while (index != otherIndex) {
        auto lowerIndex = min(index, otherIndex);
        auto higherIndex = max(index, otherIndex);
        auto origIndex = atomicCAS(&getRigidSolid(data, higherIndex).bodyIndex, higherIndex, lowerIndex);
        if (origIndex == higherIndex) {
            return;
        }
        index = findRepresentativeAndShortenPath(data, origIndex);
        otherIndex = findRepresentativeAndShortenPath(data, lowerIndex);
    }
}

__inline__ __device__ bool RigidBodyProcessor::determinesPivot(Object* object, RigidBody const& body)
{
    return body.numStaticObjects == 0 || object->isStatic();
}

__inline__ __device__ bool RigidBodyProcessor::determinesRotation(Object* object, RigidBody const& body)
{
    return body.numStaticObjects <= 1 || object->isStatic();
}

__inline__ __device__ float2 RigidBodyProcessor::calcCenter(SimulationData& data, RigidBody const& body)
{
    auto const& sums = body.motionSums;
    auto worldSize = data.world.getSize();
    return {
        atan2f(toFloat(sums.centerSinX), toFloat(sums.centerCosX)) / (2 * Const::PI) * toFloat(worldSize.x),
        atan2f(toFloat(sums.centerSinY), toFloat(sums.centerCosY)) / (2 * Const::PI) * toFloat(worldSize.y)};
}

__inline__ __device__ float RigidBodyProcessor::calcNumObjectsForPivot(RigidBody const& body)
{
    return toFloat(body.numStaticObjects > 0 ? body.numStaticObjects : body.numObjects);
}

__inline__ __device__ float2 RigidBodyProcessor::calcRelPivot(RigidBody const& body)
{
    return float2{toFloat(body.motionSums.posX), toFloat(body.motionSums.posY)} / calcNumObjectsForPivot(body);
}

__inline__ __device__ float2 RigidBodyProcessor::calcFramePivot(RigidBody const& body)
{
    return float2{toFloat(body.motionSums.framePosX), toFloat(body.motionSums.framePosY)} / calcNumObjectsForPivot(body);
}

__inline__ __device__ float2 RigidBodyProcessor::calcVelocity(RigidBody const& body)
{
    return float2{toFloat(body.motionSums.velX), toFloat(body.motionSums.velY)} / calcNumObjectsForPivot(body);
}

__inline__ __device__ bool RigidBodyProcessor::canTouch(Object* object, LightObject const& other)
{
    if (object->detached() + other.detached() == 1) {
        return false;
    }
    if (other.type == ObjectType_RigidSolid) {
        return other.self->typeData.rigidSolid.bodyIndex != object->typeData.rigidSolid.bodyIndex;
    }
    return other.type != ObjectType_Fluid && other.isStatic();
}

// The positions are relative to the point for which the closest one is searched
__inline__ __device__ float2 RigidBodyProcessor::calcClosestPointOnConnection(float2 const& start, float2 const& end)
{
    auto connection = end - start;
    auto lengthSquared = Math::lengthSquared(connection);
    if (lengthSquared < NEAR_ZERO) {
        return start;
    }
    auto fraction = max(0.0f, min(1.0f, -Math::dot(start, connection) / lengthSquared));
    return start + connection * fraction;
}

__inline__ __device__ float2 RigidBodyProcessor::calcVelocityAt(float2 const& vel, float angularVel, float2 const& relPos)
{
    return {vel.x - angularVel * relPos.y, vel.y + angularVel * relPos.x};
}

__inline__ __device__ float2 RigidBodyProcessor::calcContactVelocity(SimulationData& data, Object* object)
{
    auto const& contact = object->typeData.rigidSolid.contact;
    auto const& body = getBody(data, object);
    auto result = calcVelocityAt(body.vel, body.angularVel, object->typeData.rigidSolid.relPos);
    if (contact.otherBodyIndex == RigidContact::NoBody) {
        return result - contact.otherVel;
    }
    auto const& otherBody = getRigidSolid(data, contact.otherBodyIndex).body;
    return result - calcVelocityAt(otherBody.vel, otherBody.angularVel, contact.otherRelPos);
}

__inline__ __device__ float RigidBodyProcessor::calcInverseMassAt(RigidBody const& body, float2 const& relPos, float2 const& direction)
{
    auto leverArm = cross(relPos, direction);
    return (body.inverseMass + leverArm * leverArm * body.inverseInertia) * toFloat(body.numActiveContacts);
}

__inline__ __device__ float RigidBodyProcessor::calcInverseContactMass(SimulationData& data, Object* object, float2 const& direction)
{
    auto const& contact = object->typeData.rigidSolid.contact;
    auto result = calcInverseMassAt(getBody(data, object), object->typeData.rigidSolid.relPos, direction);
    if (contact.otherBodyIndex != RigidContact::NoBody) {
        result += calcInverseMassAt(getRigidSolid(data, contact.otherBodyIndex).body, contact.otherRelPos, direction);
    }
    return result;
}
