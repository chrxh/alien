#include "SelectionKernels.cuh"

namespace
{
    __device__ int constexpr MaxRolloutWalkLength = 300;
}

__global__ void cudaRemoveSelection(SimulationData data, bool onlyClusterSelection)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (!onlyClusterSelection || object->selected == 2) {
            object->selected = 0;
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (!onlyClusterSelection || particle->selected == 2) {
            particle->selected = 0;
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (!onlyClusterSelection || spawningPoint->selected == 2) {
            spawningPoint->selected = 0;
        }
    }
}

__global__ void cudaSwapSelection(float2 pos, float radius, SimulationData data)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (data.world.getDistance(pos, object->pos) < radius) {
            if (object->selected == 0) {
                object->selected = 1;
            } else if (object->selected == 1) {
                object->selected = 0;
            }
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (data.world.getDistance(pos, particle->pos) < radius) {
            particle->selected = 1 - particle->selected;
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (data.world.getDistance(pos, spawningPoint->pos) < radius) {
            spawningPoint->selected = 1 - spawningPoint->selected;
        }
    }
}

__global__ void cudaExistsSelection(PointSelectionData pointData, SimulationData data, int* result)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (1 == object->selected && data.world.getDistance(pointData.pos, object->pos) < pointData.radius) {
            atomicExch(result, 1);
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (1 == particle->selected && data.world.getDistance(pointData.pos, particle->pos) < pointData.radius) {
            atomicExch(result, 1);
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        if (1 == spawningPoint->selected && data.world.getDistance(pointData.pos, spawningPoint->pos) < pointData.radius) {
            atomicExch(result, 1);
        }
    }
}

__global__ void cudaSetSelectionAtPoint(float2 pos, float radius, SimulationData data)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);
        if (data.world.getDistance(pos, object->pos) < radius) {
            object->selected = 1;
        } else {
            object->selected = 0;
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());

    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (data.world.getDistance(pos, particle->pos) < radius) {
            particle->selected = 1;
        } else {
            particle->selected = 0;
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        spawningPoint->selected = data.world.getDistance(pos, spawningPoint->pos) < radius ? 1 : 0;
    }
}

__global__ void cudaSetSelectionInArea(AreaSelectionData selectionData, SimulationData data)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());
    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);

        if (Math::isInBetweenModulo(toFloat(selectionData.startPos.x), toFloat(selectionData.endPos.x), object->pos.x, toFloat(data.world.getSize().x))
            && Math::isInBetweenModulo(toFloat(selectionData.startPos.y), toFloat(selectionData.endPos.y), object->pos.y, toFloat(data.world.getSize().y))) {
            object->selected = 1;
        } else {
            object->selected = 0;
        }
    }

    auto const energyPartition = calcSystemThreadPartition(data.entities.energies.getNumEntries());
    for (int index = energyPartition.startIndex; index <= energyPartition.endIndex; index += energyPartition.step) {
        auto const& particle = data.entities.energies.at(index);
        if (Math::isInBetweenModulo(toFloat(selectionData.startPos.x), toFloat(selectionData.endPos.x), particle->pos.x, toFloat(data.world.getSize().x))
            && Math::isInBetweenModulo(toFloat(selectionData.startPos.y), toFloat(selectionData.endPos.y), particle->pos.y, toFloat(data.world.getSize().y))) {
            particle->selected = 1;
        } else {
            particle->selected = 0;
        }
    }

    auto const spawningPointPartition = calcSystemThreadPartition(data.entities.spawningPoints.getNumEntries());
    for (int index = spawningPointPartition.startIndex; index <= spawningPointPartition.endIndex; index += spawningPointPartition.step) {
        auto const& spawningPoint = data.entities.spawningPoints.at(index);
        auto isInArea =
            Math::isInBetweenModulo(toFloat(selectionData.startPos.x), toFloat(selectionData.endPos.x), spawningPoint->pos.x, toFloat(data.world.getSize().x))
            && Math::isInBetweenModulo(
                toFloat(selectionData.startPos.y), toFloat(selectionData.endPos.y), spawningPoint->pos.y, toFloat(data.world.getSize().y));
        spawningPoint->selected = isInArea ? 1 : 0;
    }
}

__global__ void cudaRolloutSelectionStep(SimulationData data, int step, int* lastChangingStep)
{
    auto const objectPartition = calcSystemThreadPartition(data.entities.objects.getNumEntries());

    for (int index = objectPartition.startIndex; index <= objectPartition.endIndex; index += objectPartition.step) {
        auto const& object = data.entities.objects.at(index);

        if (0 != object->selected) {
            auto currentObject = object;

            // Heuristics to cover connected cells
            for (int i = 0; i < MaxRolloutWalkLength; ++i) {
                bool found = false;
                for (int j = 0; j < currentObject->numConnections; ++j) {
                    auto candidateObject = currentObject->connections[j].object;
                    if (0 == candidateObject->selected && isfinite(candidateObject->pos.x) && isfinite(candidateObject->pos.y)) {
                        currentObject = candidateObject;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    break;
                }

                currentObject->selected = 2;
                atomicExch(lastChangingStep, step);
            }
        }
    }
}
