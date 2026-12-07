"""Independent survival, identity, and emission checks for fixed decay cohorts."""

import copy
import math
import struct

from object_removal_reference_validation import removalEnergy


DECAY_COHORTS = {
    f"decay_stochastic_{kind}_{profile}": (kind == "free", profile)
    for kind in ("cell", "free")
    for profile in ("uniform", "colors", "layer", "recycled")
}
POPULATION = 1024


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def inclusiveProbability(probability):
    low, high = 0, 0x7fffffff
    denominator = float32(0x7fffffff)
    while low <= high:
        middle = (low + high) // 2
        draw = float32(float32(middle) / denominator)
        if draw <= probability:
            low = middle + 1
        else:
            high = middle - 1
    return low / 2147483648.0


def unique(items, key):
    result = {}
    for item in items:
        identity = item[key]
        if identity in result:
            raise ValueError(f"Duplicate decay {key}: {identity}")
        result[identity] = item
    return result


def initialObject(identity, freeCell):
    index = identity - 1
    result = {"id": identity, "type": 2 if freeCell else 3, "color": index % 10, "static": False,
              "stiffness": 0.0, "energy": 100.0 if freeCell else 0.0, "usableEnergy": 0.0 if freeCell else 100.0,
              "age": 0, "position": [20.0 + 6 * (index % 32), 20.0 + 6 * (index // 32)],
              "velocity": [0.0, 0.0], "connections": []}
    if not freeCell:
        result["cell"] = {"state": 3, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                          "headCell": False, "creatureId": 1026, "frontAngle": 0.0}
        result["neural"] = {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                            "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}
    return result


def validateDecayCohort(case, failures, label):
    freeCell, profile = DECAY_COHORTS[case["name"]]
    if case["deterministic"] or case["worldSize"] != [256, 256] or case["timestepSize"] != float32(0.1):
        raise ValueError("Invalid decay cohort geometry or timestep")
    probabilities = [float32(color / 9) for color in range(10)] if profile == "colors" else [0.25] * 10
    baseProbabilities = [0.0] * 10 if profile == "layer" else probabilities
    layers = []
    if profile == "layer":
        probabilities = [0.5] * 10
        layers = [{"position": [128.0, 128.0], "velocity": [0.0, 0.0], "shape": 0, "radius": 300.0,
                   "rectangle": [0.0, 0.0], "fadeout": 0.0, "opacity": 0.5,
                   "minimumEnabled": False, "probabilityEnabled": True,
                   "minimumEnergy": [0.0] * 10, "probabilities": [1.0] * 10}]
    expectedSettings = {"minimumEnergy": [101.0 if freeCell else 0.0] * 10, "probabilities": baseProbabilities,
                        "maxCellAge": [0] * 10, "maxFreeCellAge": [0] * 10, "layers": layers}
    if case.get("cellFunctions", {}).get("decay") != expectedSettings:
        raise ValueError("Decay cohort settings differ from the fixed probability profile")
    probabilities = [inclusiveProbability(probability) for probability in probabilities]
    recycled = profile == "recycled"
    expectedBudget = {"initialEnergy": 0.0, "backflowLimit": 1000000.0,
                      "backflowFactors": [1.0 if recycled else 0.0] * 10, "sourceInflowRates": [100.0] * 10}
    if case.get("budget") != expectedBudget or case.get("sources") != []:
        raise ValueError("Decay cohort routing or recycling settings differ")
    snapshots = unique(case["snapshots"], "step")
    if snapshots.keys() != {0, 1, 2, 5}:
        raise ValueError("Decay cohort snapshot schedule differs")
    initial = unique(snapshots[0]["objects"], "id")
    expectedIds = set(range(1, POPULATION + 1))
    if initial.keys() != expectedIds or snapshots[0].get("energies") != []:
        raise ValueError("Decay cohort initial population differs")
    for identity, obj in initial.items():
        if obj != initialObject(identity, freeCell):
            raise ValueError(f"Decay initial object {identity} differs from the fixed cohort")
    initialCounts = [sum(obj["color"] == color for obj in initial.values()) for color in range(10)]
    previous = expectedIds
    previousCounts = initialCounts
    previousStep = 0
    previousEmissions = {}
    samples = {}
    maximumId = POPULATION if freeCell else POPULATION + 2
    for step, snapshot in sorted(snapshots.items()):
        path = f"{label}.step {step}"
        if snapshot["timestep"] != step:
            failures.append(f"{path}: incorrect decay clock")
        objects = unique(snapshot["objects"], "id")
        alive = objects.keys()
        if not alive <= previous:
            failures.append(f"{path}: removed objects reappeared or unknown objects were born")
        for identity, obj in objects.items():
            if identity not in initial:
                continue
            expected = copy.deepcopy(initial[identity])
            expected["age"] = step
            if not freeCell:
                expected["cell"]["lastUpdate"] = step % 256
            if obj != expected:
                failures.append(f"{path}.object {identity}: surviving decay state changed")
        expectedCreatures = [] if freeCell or not alive else [{
            "id": 1026, "genomeId": 1025, "headUpdateId": 0 if step == 0 else 1,
            "lineageId": 7, "numCells": len(alive), "ancestorId": None}]
        if snapshot.get("creatures") != expectedCreatures:
            failures.append(f"{path}: incorrect live decay creature metadata/count")
        removed = expectedIds - alive
        energies = unique(snapshot.get("energies", []), "id")
        emissions = {}
        if recycled:
            if energies:
                failures.append(f"{path}: fully recycled deaths emitted photons")
        else:
            if energies.keys() != set(range(maximumId + 1, maximumId + len(removed) + 1)):
                failures.append(f"{path}: death emission IDs are missing or noncontiguous")
            for identity, energy in energies.items():
                position = energy.get("position", [])
                if len(position) != 2 or any(type(value) not in (int, float) or not math.isfinite(value) for value in position):
                    raise ValueError(f"{path}: invalid death emission position")
                x, y = [round((value - 20) / 6) for value in position]
                emitter = 1 + x + 32 * y
                if not 0 <= x < 32 or not 0 <= y < 32 or any(abs(position[axis] - initial[emitter]["position"][axis]) > 1e-4 for axis in range(2)):
                    failures.append(f"{path}: death emission has no original emitter")
                    continue
                if emitter not in removed or emitter in emissions:
                    failures.append(f"{path}: a death emission duplicates an emitter or belongs to a survivor")
                emissions[emitter] = identity
                if energy != {"id": identity, "color": initial[emitter]["color"], "energy": 100.0,
                              "position": initial[emitter]["position"], "velocity": [0.0, 0.0]}:
                    failures.append(f"{path}: death emission energy, color, geometry, or velocity changed")
            if emissions.keys() != removed:
                failures.append(f"{path}: removed objects and death emitters differ")
            if any(emissions.get(emitter) != identity for emitter, identity in previousEmissions.items()):
                failures.append(f"{path}: an existing death emission changed identity")
        expectedPool = len(removed) * 100.0 if recycled else 0.0
        if snapshot.get("externalEnergy") != expectedPool:
            failures.append(f"{path}: incorrect decay recycling credit")
        if abs(removalEnergy(snapshot) - POPULATION * 100.0) > 1e-4:
            failures.append(f"{path}: decay energy is not conserved")
        counts = [sum(obj["color"] == color for obj in objects.values()) for color in range(10)]
        survival = [(1.0 - probability) ** step for probability in probabilities]
        for color, (count, total, probability) in enumerate(zip(counts, initialCounts, survival)):
            mean = total * probability
            sigma = math.sqrt(total * probability * (1.0 - probability))
            if (probability in (0, 1) and count != mean) or abs(count - mean) > 5 * sigma + 1:
                failures.append(f"{path}.color {color}: survival differs from the binomial decay law")
            interval = (1.0 - probabilities[color]) ** (step - previousStep)
            mean = previousCounts[color] * interval
            sigma = math.sqrt(previousCounts[color] * interval * (1.0 - interval))
            if abs(count - mean) > 5 * sigma + 1:
                failures.append(f"{path}.color {color}: conditional survival differs from independent decay")
        samples[str(step)] = {"counts": counts, "initialCounts": initialCounts, "expectedSurvival": survival}
        previous = set(alive)
        previousCounts = counts
        previousStep = step
        previousEmissions = emissions
    return samples


def compareDecayCohorts(first, second, failures):
    for step, sample in first.items():
        other = second[step]
        for color, (count, otherCount, total, probability) in enumerate(zip(
                sample["counts"], other["counts"], sample["initialCounts"], sample["expectedSurvival"])):
            sigma = math.sqrt(2 * total * probability * (1.0 - probability))
            if abs(count - otherCount) > 5 * sigma + 1:
                failures.append(f"step {step}.color {color}: CUDA/Metal decay survival distributions differ")
