#pragma once

#include "SimulationData.cuh"

// Objects of type ObjectType_RigidSolid that are connected with each other form a rigid body. The engine treats them like all other objects, so that
// fluids, cells, force fields and the user can change their velocities. Afterwards the velocities of all objects of a body are combined to one linear
// and one angular velocity, the contacts between the bodies are resolved and the objects are placed according to the motion of their body.
//
// Static objects determine the motion of their body: with one static object the body rotates around it like a wheel on its axle, with more of them it
// keeps its linear and angular velocity independently of all forces.
//
// Cells, free cells and solids take part in the contacts as single objects with their own mass. Fluids only interact by their pressure.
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
    static auto constexpr ContactDistance = 0.8f;      // Between the surfaces of two bodies, which run through the centers of the outer objects
    static auto constexpr ContactSearchRadius = 2.0f;  // Contacts are resolved before the surfaces touch each other
    static auto constexpr PenetrationTolerance = 0.02f;
    static auto constexpr MinLeverArm = 0.01f;  // Relative to the distance from the pivot, a body on an axle cannot react to forces with smaller lever arms

    struct ContactProperties
    {
        float friction;               // Coulomb friction
        float penetrationCorrection;  // Part of the penetration that is corrected in a timestep
        float maxPenetrationCorrection;
        int weight;  // Share in the mass of the body
    };
    __inline__ __device__ static ContactProperties getRigidContactProperties() { return {0.1f, 0.2f, 0.2f, 10}; }
    __inline__ __device__ static ContactProperties getSoftContactProperties() { return {0.5f, 1.0f, 1.0f, 1}; }  // Single objects can leave a body at once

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

    struct Surface
    {
        Object* object;
        Object* connectedObject;
        float2 closestPoint;  // Relative to the object that touches the surface
        float distance;
    };
    __inline__ __device__ static bool canTouch(Object* object, LightObject const& other, int ignoredBodyIndex);
    __inline__ __device__ static bool isAttachedToBody(Object* object, int bodyIndex);
    __inline__ __device__ static bool findClosestSurface(SimulationData& data, Object* object, Surface& result, int ignoredBodyIndex = RigidContact::NoBody);
    __inline__ __device__ static bool isBehindSurface(SimulationData& data, Surface const& surface);
    __inline__ __device__ static void initContact(SimulationData& data, RigidContact& contact, Object* object, Surface const& surface);
    __inline__ __device__ static void findSoftContact(SimulationData& data, Object* object);
    __inline__ __device__ static float2 calcClosestPointOnConnection(float2 const& start, float2 const& end);

    __inline__ __device__ static float2 calcVelocityAt(float2 const& vel, float angularVel, float2 const& relPos);
    __inline__ __device__ static float2 calcVelocityOfSurface(SimulationData& data, RigidContact const& contact);
    __inline__ __device__ static float2 calcCorrectionVelocityOfSurface(SimulationData& data, RigidContact const& contact);
    __inline__ __device__ static float calcInverseMassAt(RigidBody const& body, float2 const& relPos, float2 const& direction, int contactWeight);
    __inline__ __device__ static float calcInverseMassOfSurface(SimulationData& data, RigidContact const& contact, float2 const& direction, int contactWeight);
    __inline__ __device__ static float calcInverseMass(Object* object);

    // The velocities are relative to the surface
    __inline__ __device__ static void activateContact(SimulationData& data, RigidContact& contact, float2 const& vel, int contactWeight);
    struct ContactImpulses
    {
        float2 impulse{0, 0};
        float2 correctionImpulse{0, 0};
    };
    __inline__ __device__ static ContactImpulses calcContactImpulses(
        RigidContact& contact,
        ContactProperties const& properties,
        float2 const& vel,
        float2 const& correctionVel,
        float inverseMass,
        float inverseTangentialMass);
    __inline__ __device__ static void addImpulses(RigidBody& body, float2 const& relPos, ContactImpulses const& impulses, float sign);

    __inline__ __device__ static float cross(float2 const& a, float2 const& b) { return a.x * b.y - a.y * b.x; }

    template <typename Function>
    __inline__ __device__ static void forEachObject(SimulationData& data, Function const& function);
    template <typename Function>
    __inline__ __device__ static void forEachConsecutiveObject(SimulationData& data, Function const& function);
    template <typename Sums, typename AddFunction, typename ApplyFunction>
    __inline__ __device__ static void sumUpObjects(SimulationData& data, AddFunction const& add, ApplyFunction const& apply);
    template <typename Function>
    __inline__ __device__ static void forEachSoftContact(SimulationData& data, Function const& function);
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

// Each thread processes objects that follow each other, which mostly belong to the same body
template <typename Function>
__inline__ __device__ void RigidBodyProcessor::forEachConsecutiveObject(SimulationData& data, Function const& function)
{
    auto numObjects = toInt(data.rigidSolids.getNumEntries());
    auto numThreads = toInt(gridDim.x * blockDim.x);
    auto numObjectsPerThread = (numObjects + numThreads - 1) / numThreads;
    auto startIndex = toInt(blockIdx.x * blockDim.x + threadIdx.x) * numObjectsPerThread;
    auto endIndex = min(startIndex + numObjectsPerThread, numObjects);
    for (int index = startIndex; index < endIndex; ++index) {
        function(index, data.rigidSolids.at(index));
    }
}

// The objects of a body are summed up for each thread at first, since many atomic operations at the sums of a large body slow each other down
template <typename Sums, typename AddFunction, typename ApplyFunction>
__inline__ __device__ void RigidBodyProcessor::sumUpObjects(SimulationData& data, AddFunction const& add, ApplyFunction const& apply)
{
    Sums sums;
    RigidBody* sumsBody = nullptr;
    forEachConsecutiveObject(data, [&](int index, Object* object) {
        auto& body = getBody(data, object);
        if (&body != sumsBody) {
            if (sumsBody) {
                apply(*sumsBody, sums);
            }
            sums = Sums();
            sumsBody = &body;
        }
        add(object, body, sums);
    });
    if (sumsBody) {
        apply(*sumsBody, sums);
    }
}

template <typename Function>
__inline__ __device__ void RigidBodyProcessor::forEachSoftContact(SimulationData& data, Function const& function)
{
    auto const partition = calcSystemThreadPartition(data.softContacts.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        function(data.softContacts.at(index));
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
    forEachConsecutiveObject(data, [&](int index, Object* object) { object->typeData.rigidSolid.bodyIndex = findRepresentative(data, index); });

    struct Sums
    {
        int numObjects = 0;
        int numStaticObjects = 0;
        int numOutdatedObjects = 0;
    };
    sumUpObjects<Sums>(
        data,
        [&](Object* object, RigidBody const& body, Sums& sums) {
            ++sums.numObjects;
            if (object->isStatic()) {
                ++sums.numStaticObjects;
            }

            // The frame does not fit any longer if objects have been added, removed or moved separately
            auto const& rigidSolid = object->typeData.rigidSolid;
            auto const& representative = getRigidSolid(data, rigidSolid.bodyIndex);
            if (rigidSolid.frameSize != representative.frameSize || rigidSolid.frameId != representative.frameId) {
                ++sums.numOutdatedObjects;
            }
        },
        [&](RigidBody& body, Sums const& sums) {
            atomicAdd(&body.numObjects, sums.numObjects);
            if (sums.numStaticObjects > 0) {
                atomicAdd(&body.numStaticObjects, sums.numStaticObjects);
            }
            if (sums.numOutdatedObjects > 0) {
                atomicAdd(&body.numOutdatedObjects, sums.numOutdatedObjects);
            }
        });
}

__inline__ __device__ void RigidBodyProcessor::accumulateCenters(SimulationData& data)
{
    struct Sums
    {
        float2 cos{0, 0};
        float2 sin{0, 0};
    };
    sumUpObjects<Sums>(
        data,
        [&](Object* object, RigidBody const& body, Sums& sums) {
            auto& rigidSolid = object->typeData.rigidSolid;
            rigidSolid.isFrameOutdated = body.numOutdatedObjects > 0 || getRigidSolid(data, rigidSolid.bodyIndex).frameSize != body.numObjects;
            if (rigidSolid.isFrameOutdated) {
                rigidSolid.relPos = {0, 0};
            }

            auto center = object->pos - rigidSolid.relPos;
            auto worldSize = data.world.getSize();
            auto angleX = center.x / toFloat(worldSize.x) * 2 * Const::PI;
            auto angleY = center.y / toFloat(worldSize.y) * 2 * Const::PI;
            sums.cos += float2{cosf(angleX), cosf(angleY)};
            sums.sin += float2{sinf(angleX), sinf(angleY)};
        },
        [&](RigidBody& body, Sums const& sums) {
            atomicAdd(&body.motionSums.centerCosX, toDouble(sums.cos.x));
            atomicAdd(&body.motionSums.centerSinX, toDouble(sums.sin.x));
            atomicAdd(&body.motionSums.centerCosY, toDouble(sums.cos.y));
            atomicAdd(&body.motionSums.centerSinY, toDouble(sums.sin.y));
        });
}

__inline__ __device__ void RigidBodyProcessor::accumulatePositions(SimulationData& data)
{
    struct Sums
    {
        float2 pos{0, 0};
        float2 framePos{0, 0};
        float2 vel{0, 0};
    };
    sumUpObjects<Sums>(
        data,
        [&](Object* object, RigidBody const& body, Sums& sums) {
            auto& rigidSolid = object->typeData.rigidSolid;
            rigidSolid.relPos += data.world.getCorrectedDirection(object->pos - rigidSolid.relPos - calcCenter(data, body));
            if (determinesPivot(object, body)) {
                sums.pos += rigidSolid.relPos;
                sums.framePos += rigidSolid.framePos;
                sums.vel += object->vel;
            }
        },
        [&](RigidBody& body, Sums const& sums) {
            atomicAdd(&body.motionSums.posX, toDouble(sums.pos.x));
            atomicAdd(&body.motionSums.posY, toDouble(sums.pos.y));
            atomicAdd(&body.motionSums.framePosX, toDouble(sums.framePos.x));
            atomicAdd(&body.motionSums.framePosY, toDouble(sums.framePos.y));
            atomicAdd(&body.motionSums.velX, toDouble(sums.vel.x));
            atomicAdd(&body.motionSums.velY, toDouble(sums.vel.y));
        });
}

__inline__ __device__ void RigidBodyProcessor::accumulateRotations(SimulationData& data)
{
    struct Sums
    {
        float inertia = 0;
        float angularMomentum = 0;
        float2 rotation{0, 0};
    };
    sumUpObjects<Sums>(
        data,
        [&](Object* object, RigidBody const& body, Sums& sums) {
            auto& rigidSolid = object->typeData.rigidSolid;
            rigidSolid.relPos -= calcRelPivot(body);
            if (rigidSolid.isFrameOutdated) {
                rigidSolid.framePos = rigidSolid.relPos;
                rigidSolid.frameSize = body.numObjects;
            }
            if (determinesRotation(object, body)) {
                auto framePosFromPivot = rigidSolid.isFrameOutdated ? rigidSolid.framePos : rigidSolid.framePos - calcFramePivot(body);
                sums.inertia += Math::lengthSquared(framePosFromPivot);
                sums.angularMomentum += cross(rigidSolid.relPos, object->vel - calcVelocity(body));
                sums.rotation += float2{Math::dot(framePosFromPivot, rigidSolid.relPos), cross(framePosFromPivot, rigidSolid.relPos)};
            }
        },
        [&](RigidBody& body, Sums const& sums) {
            atomicAdd(&body.motionSums.inertia, toDouble(sums.inertia));
            atomicAdd(&body.motionSums.angularMomentum, toDouble(sums.angularMomentum));
            atomicAdd(&body.motionSums.rotationCos, toDouble(sums.rotation.x));
            atomicAdd(&body.motionSums.rotationSin, toDouble(sums.rotation.y));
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
        body.contactWeight = 0;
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
    forEachObject(data, [&](int index, Object* object) {
        Surface surface;
        if (findClosestSurface(data, object, surface)) {
            initContact(data, object->typeData.rigidSolid.contact, object, surface);
        }
    });

    auto& objects = data.entities.objects;
    auto const partition = calcSystemThreadPartition(objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        findSoftContact(data, objects.at(index));
    }
}

// The mass of a body is split among its active contacts, which makes the simultaneous calculation of their impulses stable. The contacts with other
// bodies get a larger share, so that many small objects do not weaken them.
__inline__ __device__ void RigidBodyProcessor::activateContacts(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& contact = object->typeData.rigidSolid.contact;
        if (!contact.exists) {
            return;
        }
        auto& body = getBody(data, object);
        auto vel = calcVelocityAt(body.vel, body.angularVel, object->typeData.rigidSolid.relPos) - calcVelocityOfSurface(data, contact);
        activateContact(data, contact, vel, getRigidContactProperties().weight);
        if (contact.active) {
            atomicAdd(&body.contactWeight, getRigidContactProperties().weight);
        }
    });
    forEachSoftContact(data, [&](SoftContact& softContact) {
        for (auto& contact : softContact.contacts) {
            if (contact.exists) {
                activateContact(data, contact, softContact.object->vel - calcVelocityOfSurface(data, contact), getSoftContactProperties().weight);
            }
        }
    });
}

__inline__ __device__ void RigidBodyProcessor::calcImpulses(SimulationData& data)
{
    forEachObject(data, [&](int index, Object* object) {
        auto& contact = object->typeData.rigidSolid.contact;
        if (!contact.exists || !contact.active) {
            return;
        }
        auto& body = getBody(data, object);
        auto const& relPos = object->typeData.rigidSolid.relPos;
        auto const properties = getRigidContactProperties();
        auto tangent = float2{-contact.normal.y, contact.normal.x};
        auto impulses = calcContactImpulses(
            contact,
            properties,
            calcVelocityAt(body.vel, body.angularVel, relPos) - calcVelocityOfSurface(data, contact),
            calcVelocityAt(body.correctionVel, body.correctionAngularVel, relPos) - calcCorrectionVelocityOfSurface(data, contact),
            calcInverseMassAt(body, relPos, contact.normal, properties.weight) + calcInverseMassOfSurface(data, contact, contact.normal, properties.weight),
            calcInverseMassAt(body, relPos, tangent, properties.weight) + calcInverseMassOfSurface(data, contact, tangent, properties.weight));
        addImpulses(body, relPos, impulses, 1.0f);
        if (contact.otherBodyIndex != RigidContact::NoBody) {
            addImpulses(getRigidSolid(data, contact.otherBodyIndex).body, contact.otherRelPos, impulses, -1.0f);
        }
    });
    forEachSoftContact(data, [&](SoftContact& softContact) {
        auto object = softContact.object;
        auto inverseMass = calcInverseMass(object);
        auto const properties = getSoftContactProperties();
        for (auto& contact : softContact.contacts) {
            if (!contact.exists || !contact.active) {
                continue;
            }
            auto tangent = float2{-contact.normal.y, contact.normal.x};
            auto impulses = calcContactImpulses(
                contact,
                properties,
                object->vel - calcVelocityOfSurface(data, contact),
                softContact.correctionVel - calcCorrectionVelocityOfSurface(data, contact),
                inverseMass + calcInverseMassOfSurface(data, contact, contact.normal, properties.weight),
                inverseMass + calcInverseMassOfSurface(data, contact, tangent, properties.weight));
            object->vel += impulses.impulse * inverseMass;
            softContact.correctionVel += impulses.correctionImpulse * inverseMass;
            addImpulses(getRigidSolid(data, contact.otherBodyIndex).body, contact.otherRelPos, impulses, -1.0f);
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

        body.contactWeight = 0;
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
    forEachSoftContact(data, [&](SoftContact& softContact) {
        auto object = softContact.object;
        object->pos += softContact.correctionVel * timestepSize;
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

__inline__ __device__ bool RigidBodyProcessor::canTouch(Object* object, LightObject const& other, int ignoredBodyIndex)
{
    if (object->detached() + other.detached() == 1) {
        return false;
    }
    auto isObjectRigid = object->type == ObjectType_RigidSolid;
    if (other.type == ObjectType_RigidSolid) {
        auto bodyIndex = other.self->typeData.rigidSolid.bodyIndex;
        return isObjectRigid ? bodyIndex != object->typeData.rigidSolid.bodyIndex : bodyIndex != ignoredBodyIndex && !isAttachedToBody(object, bodyIndex);
    }
    return isObjectRigid && other.type != ObjectType_Fluid && other.isStatic();
}

__inline__ __device__ bool RigidBodyProcessor::isAttachedToBody(Object* object, int bodyIndex)
{
    for (int i = 0; i < object->numConnections; ++i) {
        auto connectedObject = object->connections[i].object;
        if (connectedObject->type == ObjectType_RigidSolid && connectedObject->typeData.rigidSolid.bodyIndex == bodyIndex) {
            return true;
        }
    }
    return false;
}

__inline__ __device__ bool RigidBodyProcessor::findClosestSurface(SimulationData& data, Object* object, Surface& result, int ignoredBodyIndex)
{
    result.object = nullptr;
    result.distance = ContactSearchRadius;

    auto records = data.objectGrid.getRecords();
    auto const radiusInt = toInt(ceilf(ContactSearchRadius));
    int2 gridPos{floorInt(object->pos.x), floorInt(object->pos.y)};
    for (int dy = -radiusInt; dy <= radiusInt; ++dy) {
        for (int dx = -radiusInt; dx <= radiusInt; ++dx) {
            int2 scanPos{gridPos.x + dx, gridPos.y + dy};
            data.world.correctPosition(scanPos);
            auto otherIndex = data.objectGrid.getFirstIndex(scanPos);
            for (int level = 0; level < MaxObjectsPerGridPosition && otherIndex >= 0; ++level) {
                auto const& other = records[otherIndex];
                otherIndex = other.nextObjectIndex;
                if (!canTouch(object, other, ignoredBodyIndex)) {
                    continue;
                }
                auto otherObject = other.self;
                auto otherRelPos = data.world.getCorrectedDirection(otherObject->pos - object->pos);
                auto adoptIfCloser = [&](float2 const& point, Object* connectedObject) {
                    auto distance = Math::length(point);
                    if (distance < result.distance) {
                        result = {otherObject, connectedObject, point, distance};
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
    return result.object && result.distance >= NEAR_ZERO;
}

// The objects at the surface of a body are mainly connected to objects inside the body. An object between them is close to one of their connections.
__inline__ __device__ bool RigidBodyProcessor::isBehindSurface(SimulationData& data, Surface const& surface)
{
    auto constexpr MinInsideProjection = 0.3f;

    auto connectionLength = Math::length(data.world.getCorrectedDirection(surface.connectedObject->pos - surface.object->pos));
    if (surface.distance > connectionLength / 2) {
        return false;
    }
    auto direction = surface.closestPoint / (-surface.distance);
    for (auto const& object : {surface.object, surface.connectedObject}) {
        auto projection = 0.0f;
        for (int i = 0; i < object->numConnections; ++i) {
            auto connectedObject = object->connections[i].object;
            if (connectedObject->type == ObjectType_RigidSolid) {
                projection += Math::dot(direction, Math::getNormalized(data.world.getCorrectedDirection(connectedObject->pos - object->pos)));
            }
        }
        if (projection < MinInsideProjection) {
            return false;
        }
    }
    return true;
}

__inline__ __device__ void RigidBodyProcessor::initContact(SimulationData& data, RigidContact& contact, Object* object, Surface const& surface)
{
    contact.exists = true;
    contact.active = false;
    contact.normal = surface.closestPoint / (-surface.distance);
    contact.gap = surface.distance - ContactDistance;
    contact.impulse = 0;
    contact.frictionImpulse = 0;
    contact.correctionImpulse = 0;

    if (surface.object->type == ObjectType_RigidSolid) {
        auto const& rigidSolid = surface.object->typeData.rigidSolid;
        contact.otherBodyIndex = rigidSolid.bodyIndex;
        contact.otherRelPos = rigidSolid.relPos + data.world.getCorrectedDirection(object->pos + surface.closestPoint - surface.object->pos);
    } else {
        contact.otherBodyIndex = RigidContact::NoBody;
        contact.otherVel = (surface.object->vel + surface.connectedObject->vel) / 2;
    }
}

__inline__ __device__ void RigidBodyProcessor::findSoftContact(SimulationData& data, Object* object)
{
    if (object->type == ObjectType_RigidSolid || object->type == ObjectType_Fluid || object->isStatic()) {
        return;
    }
    Surface surface;
    if (!findClosestSurface(data, object, surface)) {
        return;
    }
    auto init = [&](RigidContact& contact) {
        initContact(data, contact, object, surface);
        if (isBehindSurface(data, surface)) {
            contact.normal *= -1.0f;
            contact.gap = -surface.distance - ContactDistance;
        }
    };
    SoftContact softContact;
    softContact.object = object;
    softContact.correctionVel = {0, 0};
    auto& [secondContact, closestContact] = softContact.contacts;
    init(closestContact);
    secondContact.exists = findClosestSurface(data, object, surface, closestContact.otherBodyIndex);
    if (secondContact.exists) {
        init(secondContact);
    }
    data.softContacts.tryAddEntry(softContact);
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

__inline__ __device__ float2 RigidBodyProcessor::calcVelocityOfSurface(SimulationData& data, RigidContact const& contact)
{
    if (contact.otherBodyIndex == RigidContact::NoBody) {
        return contact.otherVel;
    }
    auto const& body = getRigidSolid(data, contact.otherBodyIndex).body;
    return calcVelocityAt(body.vel, body.angularVel, contact.otherRelPos);
}

__inline__ __device__ float2 RigidBodyProcessor::calcCorrectionVelocityOfSurface(SimulationData& data, RigidContact const& contact)
{
    if (contact.otherBodyIndex == RigidContact::NoBody) {
        return {0, 0};
    }
    auto const& body = getRigidSolid(data, contact.otherBodyIndex).body;
    return calcVelocityAt(body.correctionVel, body.correctionAngularVel, contact.otherRelPos);
}

__inline__ __device__ float RigidBodyProcessor::calcInverseMassAt(RigidBody const& body, float2 const& relPos, float2 const& direction, int contactWeight)
{
    auto leverArm = cross(relPos, direction);
    return (body.inverseMass + leverArm * leverArm * body.inverseInertia) * toFloat(body.contactWeight) / toFloat(contactWeight);
}

__inline__ __device__ float
RigidBodyProcessor::calcInverseMassOfSurface(SimulationData& data, RigidContact const& contact, float2 const& direction, int contactWeight)
{
    if (contact.otherBodyIndex == RigidContact::NoBody) {
        return 0;
    }
    return calcInverseMassAt(getRigidSolid(data, contact.otherBodyIndex).body, contact.otherRelPos, direction, contactWeight);
}

// Relative to the mass of a rigid solid, same ratios as for the pressure
__inline__ __device__ float RigidBodyProcessor::calcInverseMass(Object* object)
{
    return object->isSolid() ? 1.0f : 2.0f;
}

__inline__ __device__ void RigidBodyProcessor::activateContact(SimulationData& data, RigidContact& contact, float2 const& vel, int contactWeight)
{
    auto const timestepSize = cudaSimulationParameters.timestepSize.value;
    auto normalVel = Math::dot(vel, contact.normal);
    contact.active = contact.impulse > 0 || contact.gap < -PenetrationTolerance || normalVel * timestepSize < -max(contact.gap, 0.0f);
    if (contact.active && contact.otherBodyIndex != RigidContact::NoBody) {
        atomicAdd(&getRigidSolid(data, contact.otherBodyIndex).body.contactWeight, contactWeight);
    }
}

__inline__ __device__ RigidBodyProcessor::ContactImpulses RigidBodyProcessor::calcContactImpulses(
    RigidContact& contact,
    ContactProperties const& properties,
    float2 const& vel,
    float2 const& correctionVel,
    float inverseMass,
    float inverseTangentialMass)
{
    auto minInverseMass = (inverseMass + inverseTangentialMass) * MinLeverArm * MinLeverArm;
    if (inverseMass <= minInverseMass) {
        return {};
    }
    auto const timestepSize = cudaSimulationParameters.timestepSize.value;
    auto const& normal = contact.normal;
    auto tangent = float2{-normal.y, normal.x};

    // The bodies may approach each other until their surfaces touch
    auto minNormalVel = -max(contact.gap, 0.0f) / timestepSize;
    auto impulse = max(0.0f, contact.impulse - (Math::dot(vel, normal) - minNormalVel) / inverseMass);
    auto maxFrictionImpulse = properties.friction * impulse;
    auto frictionImpulse = 0.0f;
    if (inverseTangentialMass > minInverseMass) {
        frictionImpulse = contact.frictionImpulse - Math::dot(vel, tangent) / inverseTangentialMass;
        frictionImpulse = max(-maxFrictionImpulse, min(maxFrictionImpulse, frictionImpulse));
    }

    // Penetrations are corrected with separate velocities, which only change the positions. The bodies gain no energy by this.
    auto penetration = max(-contact.gap - PenetrationTolerance, 0.0f);
    auto targetCorrectionVel = min(penetration * properties.penetrationCorrection, properties.maxPenetrationCorrection) / timestepSize;
    auto correctionImpulse = max(0.0f, contact.correctionImpulse - (Math::dot(correctionVel, normal) - targetCorrectionVel) / inverseMass);

    ContactImpulses result;
    result.impulse = normal * (impulse - contact.impulse) + tangent * (frictionImpulse - contact.frictionImpulse);
    result.correctionImpulse = normal * (correctionImpulse - contact.correctionImpulse);
    contact.impulse = impulse;
    contact.frictionImpulse = frictionImpulse;
    contact.correctionImpulse = correctionImpulse;
    return result;
}

__inline__ __device__ void RigidBodyProcessor::addImpulses(RigidBody& body, float2 const& relPos, ContactImpulses const& impulses, float sign)
{
    atomicAdd(&body.impulseSums.impulseX, toDouble(impulses.impulse.x * sign));
    atomicAdd(&body.impulseSums.impulseY, toDouble(impulses.impulse.y * sign));
    atomicAdd(&body.impulseSums.angularImpulse, toDouble(cross(relPos, impulses.impulse) * sign));
    atomicAdd(&body.impulseSums.correctionImpulseX, toDouble(impulses.correctionImpulse.x * sign));
    atomicAdd(&body.impulseSums.correctionImpulseY, toDouble(impulses.correctionImpulse.y * sign));
    atomicAdd(&body.impulseSums.correctionAngularImpulse, toDouble(cross(relPos, impulses.correctionImpulse) * sign));
}
