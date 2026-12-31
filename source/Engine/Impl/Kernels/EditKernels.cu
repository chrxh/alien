#include "EditKernels.cuh"

namespace
{
    __device__ uint64_t constexpr KeyClaimed = 0xfffffffffffffffeull;
    __device__ uint64_t constexpr KeyFlattened = 0xffffffffffffffffull;
    __device__ int constexpr MaxFlatteningWalkLength = 100;
}

__global__ void cudaColorSelectedObjects(SimulationData data, unsigned char color, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if ((0 != object->selected && includeClusters) || (1 == object->selected && !includeClusters)) {
            object->color = color;
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            particle->color = color;
        }
    }
}

// Assumes that *changeTO.numObjects == 1
__global__ void cudaChangeObject(SimulationData data, TOs changeTO)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        auto const& objectTO = changeTO.objects[0];
        if (object->id == objectTO.id) {
            EntityFactory entityFactory;
            entityFactory.init(&data);
            entityFactory.changeObjectFromTO(changeTO, objectTO, object);
            if (objectTO.type == ObjectType_Cell) {
                auto const& creatureTO = changeTO.creatures[objectTO.typeData.cell.creatureIndex];
                entityFactory.changeCreatureFromTO(creatureTO, object->typeData.cell.creature);
            }
        }
    }
}

// Assumes that *changeTO.numEnergyParticles == 1
__global__ void cudaChangeParticle(SimulationData data, TOs changeTO)
{
    auto const partition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& particle = data.entities.energies.at(index);
        auto const& particleTO = changeTO.energyParticles[0];
        if (particle->id == particleTO.id) {
            EntityFactory entityFactory;
            entityFactory.init(&data);
            entityFactory.changeEnergyFromTO(particleTO, particle);
        }
    }
}

__global__ void cudaChangeSpawningPoint(SimulationData data, TOs changeTO)
{
    auto const partition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        auto const& spawningPointTO = changeTO.spawningPoints[0];
        if (spawningPoint->id == spawningPointTO.id) {
            EntityFactory entityFactory;
            entityFactory.init(&data);
            entityFactory.changeSpawningPointFromTO(changeTO, spawningPointTO, spawningPoint);
        }
    }
}

__global__ void cudaCreateGenomeFromTO(SimulationData data, TOs to, Genome** newGenome)
{
    EntityFactory factory;
    factory.init(&data);
    *newGenome = factory.createGenomeFromTO(to, 0);
}

__global__ void cudaInjectGenomeToSelectedCreatures(SimulationData data, Genome** newGenome, int* counter)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (object->type != ObjectType_Cell) {
            continue;
        }
        if (object->selected != 1) {
            continue;
        }
        auto oldGenome = alienAtomicExch(&object->typeData.cell.creature->genome, *newGenome);
        if (oldGenome != *newGenome) {
            object->typeData.cell.creature->updateGenomeColorBitset();
            atomicAdd(counter, 1);
        }
    }
}

namespace
{
    __inline__ __device__ bool isSelected(Object* object, bool includeClusters)
    {
        return (includeClusters && object->selected != 0) || (!includeClusters && object->selected == 1);
    }
}

__global__ void cudaRemoveSelectedEntities(SimulationData data, bool includeClusters)
{
    {
        auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto& object = data.entities.objects.at(index);
            if (isSelected(object, includeClusters)) {
                object = nullptr;
            }
        }
    }
    {
        auto const partition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto& particle = data.entities.energies.at(index);
            if (particle->selected == 1) {
                particle = nullptr;
            }
        }
    }
    {
        auto const partition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto& spawningPoint = data.entities.spawningPoints.at(index);
            if (spawningPoint->selected == 1) {
                spawningPoint = nullptr;
            }
        }
    }
}

__global__ void cudaRemoveSelectedObjectConnections(SimulationData data, bool includeClusters)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = data.entities.objects.at(index);
        for (int i = 0; i < object->numConnections; ++i) {
            auto connectedObject = object->connections[i].object;
            if ((includeClusters && object->selected != 0) || (!includeClusters && (object->selected == 1 || connectedObject->selected == 1))) {
                ObjectConnectionProcessor::deleteConnectionOneWay(object, connectedObject);
                --i;
            }
        }
    }
}

__global__ void cudaRelaxSelectedEntities(SimulationData data, bool includeClusters)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            auto const numConnections = object->numConnections;
            for (int i = 0; i < numConnections; ++i) {
                auto connectedObject = object->connections[i].object;
                if (isSelected(connectedObject, includeClusters)) {
                    auto delta = connectedObject->pos - object->pos;
                    data.world.correctDirection(delta);
                    object->connections[i].distance = Math::length(delta);
                }
            }

            if (numConnections > 1) {
                for (int i = 0; i < numConnections; ++i) {
                    auto prevConnectedObject = object->connections[(i + numConnections - 1) % numConnections].object;
                    auto connectedObject = object->connections[i].object;
                    if (isSelected(connectedObject, includeClusters) && isSelected(prevConnectedObject, includeClusters)) {
                        auto prevDisplacement = prevConnectedObject->pos - object->pos;
                        data.world.correctDirection(prevDisplacement);
                        auto prevAngle = Math::angleOfVector(prevDisplacement);

                        auto displacement = connectedObject->pos - object->pos;
                        data.world.correctDirection(displacement);
                        auto angle = Math::angleOfVector(displacement);

                        auto actualAngleFromPrevious = Math::subtractAngle(angle, prevAngle);
                        auto angleDiff = actualAngleFromPrevious - object->connections[i].angleFromPrevious;

                        auto nextAngleFromPrevious = object->connections[(i + 1) % numConnections].angleFromPrevious;
                        if (nextAngleFromPrevious - angleDiff >= 0) {
                            object->connections[i].angleFromPrevious = actualAngleFromPrevious;
                            object->connections[(i + 1) % numConnections].angleFromPrevious = nextAngleFromPrevious - angleDiff;
                        }
                    }
                }
            }
        }
    }
}

__global__ void cudaScheduleConnectSelection(SimulationData data, bool includeClusters, bool onlyWithinSelection, int* result)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto& object = data.entities.objects.at(index);
        if (!isSelected(object, includeClusters)) {
            continue;
        }
        data.objectGrid.executeForEach(object->pos, 1.3f, object->detached(), [&](auto const& otherObject) {
            if (!otherObject || otherObject == object) {
                return;
            }
            if (isSelected(otherObject, includeClusters) != onlyWithinSelection) {
                return;
            }
            if (onlyWithinSelection && otherObject < object) {
                return;
            }

            auto posDelta = object->pos - otherObject->pos;
            data.world.correctDirection(posDelta);

            for (int i = 0; i < object->numConnections; ++i) {
                auto const& connectedObject = object->connections[i].object;
                if (connectedObject == otherObject) {
                    return;
                }
            }
            if (object->numConnections < MAX_OBJECT_CONNECTIONS && otherObject->numConnections < MAX_OBJECT_CONNECTIONS) {
                ObjectConnectionProcessor::scheduleAddConnectionPair(data, object, otherObject);
                atomicExch(result, 1);
            }
        });
    }
}

__global__ void cudaUpdateMapForReconnection(SimulationData data)
{
    ObjectProcessor::fillGrids(data);
}

namespace
{
    __inline__ __device__ void accumulateAngles(float2 const& pos, int2 const& worldSize, SelectionReference* reference)
    {
        float sinX, cosX, sinY, cosY;
        sincosf(pos.x / toFloat(worldSize.x) * 2.0f * Const::PI, &sinX, &cosX);
        sincosf(pos.y / toFloat(worldSize.y) * 2.0f * Const::PI, &sinY, &cosY);
        atomicAdd(&reference->sumCosX, cosX);
        atomicAdd(&reference->sumSinX, sinX);
        atomicAdd(&reference->sumCosY, cosY);
        atomicAdd(&reference->sumSinY, sinY);
    }

    __inline__ __device__ float calcCircularMean(float sumCos, float sumSin, int size)
    {
        if (sumCos == 0 && sumSin == 0) {
            return 0;
        }
        auto result = atan2f(sumSin, sumCos) / (2.0f * Const::PI) * toFloat(size);
        return result < 0 ? result + toFloat(size) : result;
    }
}

__global__ void cudaAccumulateSelectionAngles(SimulationData data, SelectionReference* reference)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected) {
            accumulateAngles(object->pos, data.world.getSize(), reference);
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            accumulateAngles(particle->pos, data.world.getSize(), reference);
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (0 != spawningPoint->selected) {
            accumulateAngles(spawningPoint->pos, data.world.getSize(), reference);
        }
    }
}

__global__ void cudaCalcSelectionReferencePos(SimulationData data, SelectionReference* reference)
{
    reference->pos = {
        calcCircularMean(toFloat(reference->sumCosX), toFloat(reference->sumSinX), data.world.getSize().x),
        calcCircularMean(toFloat(reference->sumCosY), toFloat(reference->sumSinY), data.world.getSize().y)};
}

namespace
{
    __inline__ __device__ float2 getFlattenedPos(float2 const& pos, float2 const& refPos, WorldGeometry const& world)
    {
        return pos + world.getCorrectionIncrement(refPos, pos);
    }

    __inline__ __device__ float2 getFlattenedPos(Energy* particle, float2 const& refPos, WorldGeometry const& world)
    {
        return getFlattenedPos(particle->pos, refPos, world);
    }
}

// Yields the same positions as the propagation from the anchors if no connection is torn
__global__ void cudaPlaceSelectionAtReference(SimulationData data, SelectionReference* reference)
{
    auto refPos = reference->pos;
    auto worldSize = data.world.getSize();

    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 == object->selected) {
            continue;
        }
        auto flattenedPos = getFlattenedPos(object->pos, refPos, data.world);
        object->tempValue2.as_float2 = flattenedPos;

        for (int i = 0; i < object->numConnections; ++i) {
            auto connectedObject = object->connections[i].object;
            if (0 == connectedObject->selected) {
                continue;
            }
            auto delta = getFlattenedPos(connectedObject->pos, refPos, data.world) - flattenedPos;
            if (abs(delta.x) > toFloat(worldSize.x) / 2 || abs(delta.y) > toFloat(worldSize.y) / 2) {
                atomicExch(&reference->isConnectionTorn, 1);
            }
        }
    }
}

__global__ void cudaInitSelectionAnchorKeys(SimulationData data, float2 refPos)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected) {
            auto distance = data.world.getDistance(object->pos, refPos);
            object->tempValue1.as_uint64 = (static_cast<uint64_t>(__float_as_uint(distance)) << 32) | static_cast<uint64_t>(index);
        }
    }
}

__global__ void cudaPropagateSelectionAnchorKeys(SimulationData data, int step, int* lastChangingStep)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 == object->selected) {
            continue;
        }
        auto current = object;
        for (int walkStep = 0; walkStep < MaxFlatteningWalkLength && current; ++walkStep) {
            auto key = alienAtomicAdd64(&current->tempValue1.as_uint64, uint64_t{0});
            Object* next = nullptr;
            for (int i = 0; i < current->numConnections; ++i) {
                auto connectedObject = current->connections[i].object;
                if (0 != connectedObject->selected && alienAtomicMin64(&connectedObject->tempValue1.as_uint64, key) > key) {
                    next = connectedObject;
                    atomicExch(lastChangingStep, step);
                }
            }
            current = next;
        }
    }
}

__global__ void cudaPlaceSelectionAnchors(SimulationData data, float2 refPos)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected && static_cast<uint32_t>(object->tempValue1.as_uint64) == static_cast<uint32_t>(index)) {
            object->tempValue2.as_float2 = object->pos + data.world.getCorrectionIncrement(refPos, object->pos);
            object->tempValue1.as_uint64 = KeyFlattened;
        }
    }
}

namespace
{
    __inline__ __device__ float2 readVolatile(float2 const& value)
    {
        auto const components = reinterpret_cast<float const volatile*>(&value);
        return {components[0], components[1]};
    }
}

__global__ void cudaPropagateFlattenedSelectionPositions(SimulationData data, int step, int* lastChangingStep)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 == object->selected || alienAtomicAdd64(&object->tempValue1.as_uint64, uint64_t{0}) != KeyFlattened) {
            continue;
        }
        auto current = object;
        auto currentPos = readVolatile(object->tempValue2.as_float2);
        for (int walkStep = 0; walkStep < MaxFlatteningWalkLength; ++walkStep) {
            Object* next = nullptr;
            for (int i = 0; i < current->numConnections; ++i) {
                auto connectedObject = current->connections[i].object;
                if (0 == connectedObject->selected) {
                    continue;
                }
                auto key = alienAtomicAdd64(&connectedObject->tempValue1.as_uint64, uint64_t{0});
                if (key >= KeyClaimed || alienAtomicCAS64(&connectedObject->tempValue1.as_uint64, key, KeyClaimed) != key) {
                    continue;
                }
                auto delta = connectedObject->pos - current->pos;
                data.world.correctDirection(delta);
                connectedObject->tempValue2.as_float2 = currentPos + delta;
                __threadfence();
                alienAtomicExch64(&connectedObject->tempValue1.as_uint64, KeyFlattened);
                next = connectedObject;
                atomicExch(lastChangingStep, step);
            }
            if (!next) {
                break;
            }
            current = next;
            currentPos = next->tempValue2.as_float2;
        }
    }
}

__global__ void cudaCalcFlattenedSelectionCenter(SimulationData data, float2 refPos, float2* center, int* numEntities, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            atomicAdd(&center->x, object->tempValue2.as_float2.x);
            atomicAdd(&center->y, object->tempValue2.as_float2.y);
            atomicAdd(numEntities, 1);
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            auto pos = getFlattenedPos(particle, refPos, data.world);
            atomicAdd(&center->x, pos.x);
            atomicAdd(&center->y, pos.y);
            atomicAdd(numEntities, 1);
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (0 != spawningPoint->selected) {
            auto pos = getFlattenedPos(spawningPoint->pos, refPos, data.world);
            atomicAdd(&center->x, pos.x);
            atomicAdd(&center->y, pos.y);
            atomicAdd(numEntities, 1);
        }
    }
}

namespace
{
    // The selection may only contain a part of the body
    __inline__ __device__ void invalidateRigidFrame(Object* object)
    {
        if (object->type == ObjectType_RigidSolid) {
            object->typeData.rigidSolid.invalidateFrame();
        }
    }
}

__global__ void cudaRotateSelection(SimulationData data, float2 refPos, float2 center, float angleDelta, bool includeClusters)
{
    __shared__ Math::Matrix rotationMatrix;
    if (0 == threadIdx.x) {
        Math::rotationMatrix(angleDelta, rotationMatrix);
    }
    __syncthreads();

    {
        auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& object = data.entities.objects.at(index);
            if (isSelected(object, includeClusters)) {
                auto relPos = object->tempValue2.as_float2 - center;
                object->pos = Math::applyMatrix(relPos, rotationMatrix) + center;
                data.world.correctPosition(object->pos);
                invalidateRigidFrame(object);
            }
        }
    }

    {
        auto const partition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& particle = data.entities.energies.at(index);
            if (particle->selected != 0) {
                auto relPos = getFlattenedPos(particle, refPos, data.world) - center;
                particle->pos = Math::applyMatrix(relPos, rotationMatrix) + center;
                data.world.correctPosition(particle->pos);
            }
        }
    }

    {
        auto const partition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& spawningPoint = data.entities.spawningPoints.at(index);
            if (spawningPoint->selected != 0) {
                auto relPos = getFlattenedPos(spawningPoint->pos, refPos, data.world) - center;
                spawningPoint->pos = Math::applyMatrix(relPos, rotationMatrix) + center;
                data.world.correctPosition(spawningPoint->pos);
            }
        }
    }
}

__global__ void cudaSetAngularVelForSelection(SimulationData data, float2 center, float angularVel, bool includeClusters)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            auto newVel = object->tempValue2.as_float2 - center;
            Math::rotateQuarterClockwise(newVel);
            object->vel = newVel * angularVel * Const::DEG_TO_RAD;
        }
    }
}

__global__ void cudaCalcAccumulatedVel(SimulationData data, float2* velocity, int* numEntities, bool includeClusters)
{
    {
        auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& object = data.entities.objects.at(index);
            if (isSelected(object, includeClusters)) {
                atomicAdd(&velocity->x, object->vel.x);
                atomicAdd(&velocity->y, object->vel.y);
                atomicAdd(numEntities, 1);
            }
        }
    }
    {
        auto const partition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& particle = data.entities.energies.at(index);
            if (particle->selected != 0) {
                atomicAdd(&velocity->x, particle->vel.x);
                atomicAdd(&velocity->y, particle->vel.y);
                atomicAdd(numEntities, 1);
            }
        }
    }
}

__global__ void cudaIncrementPosForSelection(SimulationData data, float2 posDelta, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            object->pos = object->pos + posDelta;
            data.world.correctPosition(object->pos);
            invalidateRigidFrame(object);
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            particle->pos = particle->pos + posDelta;
            data.world.correctPosition(particle->pos);
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (0 != spawningPoint->selected) {
            spawningPoint->pos = spawningPoint->pos + posDelta;
            data.world.correctPosition(spawningPoint->pos);
        }
    }
}

__global__ void cudaSetVelocityForSelection(SimulationData data, float2 velocity, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            object->vel = velocity;
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            particle->vel = velocity;
        }
    }
}

__global__ void cudaMakeSticky(SimulationData data, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            object->setSticky(true);
        }
    }
}

__global__ void cudaRemoveStickiness(SimulationData data, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            object->setSticky(false);
        }
    }
}

__global__ void cudaSetStatic(SimulationData data, bool value, bool includeClusters)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (isSelected(object, includeClusters)) {
            if (object->isStatic() && !value) {
                object->density = 1.0f;
            }
            object->setStatic(value);
        }
    }
}

__global__ void cudaScheduleDisconnectSelectionFromRemainings(SimulationData data, int* result)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (1 == object->selected) {
            for (int i = 0; i < object->numConnections; ++i) {
                auto const& connectedObject = object->connections[i].object;

                if (1 != connectedObject->selected
                    && data.world.getDistance(object->pos, connectedObject->pos) > cudaSimulationParameters.maxBindingDistance.value[object->color]) {
                    ObjectConnectionProcessor::scheduleDeleteConnectionPair(data, object, connectedObject);
                    atomicExch(result, 1);
                }
            }
        }
    }
}

__global__ void cudaScheduleCutConnections(SimulationData data, float2 cutStart, float2 cutEnd, bool onlySelected, bool includeClusters, int* result)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (onlySelected && !isSelected(object, includeClusters)) {
            continue;
        }
        auto const cutStartNearObject = cutStart + data.world.getCorrectionIncrement(object->pos, cutStart);
        auto const cutEndNearObject = cutStartNearObject + (cutEnd - cutStart);

        for (int i = 0; i < object->numConnections; ++i) {
            auto const& connectedObject = object->connections[i].object;
            if (connectedObject < object) {
                continue;
            }
            if (onlySelected && !isSelected(connectedObject, includeClusters)) {
                continue;
            }
            auto connectedPos = connectedObject->pos - object->pos;
            data.world.correctDirection(connectedPos);
            connectedPos = connectedPos + object->pos;
            if (Math::crossing(object->pos, connectedPos, cutStartNearObject, cutEndNearObject)) {
                ObjectConnectionProcessor::scheduleDeleteConnectionPair(data, object, connectedObject);
                atomicExch(result, 1);
            }
        }
    }
}

__global__ void cudaPrepareConnectionChanges(SimulationData data)
{
    data.structuralOperations.saveNumEntries();
    ObjectConnectionProcessor::processAddOperations(data);
}

__global__ void cudaProcessDeleteConnectionChanges(SimulationData data)
{
    ObjectConnectionProcessor::processDeleteConnectionObjectOperations_step1(data);
}

__global__ void cudaProcessAddConnectionChanges(SimulationData data)
{
    ObjectConnectionProcessor::processDeleteConnectionObjectOperations_step2(data);
}

__global__ void cudaApplyForce(SimulationData data, ApplyForceData applyData)
{
    {
        auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

        for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
            auto const& object = data.entities.objects.at(index);
            auto pos = object->pos;
            pos += data.world.getCorrectionIncrement(applyData.startPos, pos);
            auto distanceToSegment = Math::calcDistanceToLineSegment(applyData.startPos, applyData.endPos, pos, applyData.radius);
            if (distanceToSegment < applyData.radius && !object->isStatic()) {
                auto weightedForce = applyData.force;
                //*(actionRadius - distanceToSegment) / actionRadius;
                object->vel = object->vel + weightedForce;
            }
        }
    }
    {
        auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

        for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
            auto const& particle = data.entities.energies.at(index);
            auto const& pos = particle->pos;
            auto distanceToSegment = Math::calcDistanceToLineSegment(applyData.startPos, applyData.endPos, pos, applyData.radius);
            if (distanceToSegment < applyData.radius) {
                auto weightedForce = applyData.force;  //*(actionRadius - distanceToSegment) / actionRadius;
                particle->vel = particle->vel + weightedForce;
            }
        }
    }
}

__global__ void cudaSetDetached(SimulationData data, bool value)
{
    auto const partition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected) {
            object->setDetached(value);
        }
    }
}

__global__ void cudaApplyCataclysm(SimulationData data)
{
    //auto& objects = data.entities.objects;
    //auto partition = calcAllThreadsPartition(cells.getNumEntries());

    //for (int index = partition.startIndex; index <= partition.endIndex; index += partition.step) {
    //    auto& object = cells.at(index);

    //    if (object->typeData.cell.cellType == CellType_Constructor) {
    //        if (data.primaryNumberGen.random() < 0.3f) {
    //            for (int j = 0; j < 100; ++j) {
    //                MutationProcessor::neuronDataMutation(data, object);
    //            }
    //            for (int j = 0; j < 50; ++j) {
    //                MutationProcessor::propertiesMutation(data, object);
    //            }
    //            MutationProcessor::geometryMutation(data, object);
    //            MutationProcessor::customGeometryMutation(data, object);
    //            MutationProcessor::cellTypeMutation(data, object);
    //            int num = data.primaryNumberGen.random(5);
    //            for (int i = 0; i < num; ++i) {
    //                MutationProcessor::insertMutation(data, object);
    //            }
    //            //                MutationProcessor::translateMutation(data, object);
    //            for (int i = 0; i < 2; ++i) {
    //                MutationProcessor::duplicateMutation(data, object);
    //            }
    //            //                MutationProcessor::deleteMutation(data, object);
    //        }
    //    }
    //}
}

__global__ void cudaResetSelectionResult(SelectionResult result)
{
    result.reset();
}

__global__ void cudaGetSelectionShallowData_step1(SimulationData data)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected && object->type == ObjectType_Cell) {
            object->typeData.cell.creature->creatureIndex = 0;
        }
    }
}

__global__ void cudaGetSelectionShallowData_step2(SimulationData data, float2 refPos, SelectionResult result)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (0 != object->selected) {
            result.collectObject(object, object->tempValue2.as_float2);
            if (object->selected == 1 && object->type == ObjectType_Cell) {
                if (alienAtomicExch64(&object->typeData.cell.creature->creatureIndex, static_cast<uint64_t>(1)) == static_cast<uint64_t>(0)) {
                    result.collectCreature();
                }
            }
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (0 != particle->selected) {
            result.collectParticle(particle, getFlattenedPos(particle, refPos, data.world));
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (0 != spawningPoint->selected) {
            result.collectSpawningPoint(getFlattenedPos(spawningPoint->pos, refPos, data.world));
        }
    }
}

__global__ void cudaFinalizeSelectionResult(SelectionResult result, WorldGeometry world)
{
    result.finalize(world, !cudaSimulationParameters.borderlessRendering.value);
}
