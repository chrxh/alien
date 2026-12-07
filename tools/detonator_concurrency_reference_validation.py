"""Validate legal chain schedules and one-frame overlapping blast outcomes."""

import copy
import math

from decay_reference_validation import float32, unique


CONCURRENT_DETONATORS = {
    "detonator_concurrent_chain_uniform": "uniform",
    "detonator_concurrent_chain_colors": "colors",
    "detonator_concurrent_chain_static": "static",
    "detonator_concurrent_overlap": "overlap",
}


def strictProbability(probability):
    low, high = 0, 0x7fffffff
    while low <= high:
        middle = (low + high) // 2
        if float32(float32(middle) / float32(0x7fffffff)) < probability:
            low = middle + 1
        else:
            high = middle - 1
    return low / 2147483648.0


def checkState(actual, expected, failures, path):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            failures.append(f"{path}: state fields differ")
            return
        for key, value in expected.items():
            checkState(actual[key], value, failures, f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            failures.append(f"{path}: state dimensions differ")
            return
        for index, value in enumerate(expected):
            checkState(actual[index], value, failures, f"{path}[{index}]")
    elif type(expected) is float:
        if type(actual) not in (int, float) or not math.isfinite(actual) or abs(actual - expected) > 1e-4 + 1e-5 * max(abs(actual), abs(expected)):
            failures.append(f"{path}: physical value differs")
    elif type(actual) is not type(expected) or actual != expected:
        failures.append(f"{path}: metadata differs")


def advance(position, velocity, steps, timestep):
    for _ in range(steps):
        position = float32(position + float32(velocity * timestep))
    return position


def initialObjects(profile):
    result = {}
    count = 1280 if profile == "overlap" else 1024
    for identity in range(1, count + 1):
        index = identity - 1
        if profile == "overlap":
            group, role = divmod(index, 5)
            center = [12.0 + 24 * (group % 32), 12.0 + 24 * (group // 32)]
            position = center if role == 4 else [center[0] + (-2 if role % 2 == 0 else 2), center[1] + (-2 if role < 2 else 2)]
            freeCell, static, color, source = role == 4, False, 0, role != 4
        else:
            group, role = divmod(index, 2)
            position = [12.0 + 24 * (group % 32) + role, 12.0 + 24 * (group // 32)]
            freeCell = False
            static = profile == "static" and role == 1 and group % 2 != 0
            color, source = (group + (5 if role else 0)) % 10, role == 0
        obj = {"id": identity, "type": 2 if freeCell else 3, "color": color, "static": static, "stiffness": 0.0,
               "energy": 100.0 if freeCell else 0.0, "usableEnergy": 0.0 if freeCell else 100.0, "age": 0,
               "position": position, "velocity": [0.0, 0.0], "connections": []}
        if not freeCell:
            obj["cell"] = {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                           "headCell": False, "creatureId": count + 2, "frontAngle": 0.0}
            obj["neural"] = {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                             "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}
            obj["detonator"] = {"state": 1 if source else 0, "countdown": 0 if source else 60}
        result[identity] = obj
    return result


def chainObject(initial, step, choice, timestep):
    expected = copy.deepcopy(initial)
    source = initial["id"] % 2 != 0
    slots = (step + 5) // 6
    expected["age"] = 0 if initial["static"] else step
    expected["cell"]["lastUpdate"] = step
    if step == 0:
        return expected
    if source:
        expected["detonator"] = {"state": 2, "countdown": 0}
        expected["neural"].update(event=3, eventCounter=31 - slots)
        if choice is not None:
            explosionStep = 7 if choice == 0 else 13
            if step >= explosionStep:
                childX = advance(initial["position"][0] + 1.0, 4.0, explosionStep - 1, timestep)
                velocity = float32(-4.0 / float32(childX - initial["position"][0]))
                expected["velocity"][0] = velocity
                expected["position"][0] = advance(initial["position"][0], velocity, step - explosionStep, timestep)
    elif not initial["static"]:
        expected["velocity"][0] = 4.0
        expected["position"][0] = advance(initial["position"][0], 4.0, step - 1, timestep)
        if choice is not None:
            explosionSlot = 2 if choice == 0 else 3
            if slots >= explosionSlot:
                expected["detonator"] = {"state": 2, "countdown": 0}
                expected["neural"].update(event=3, eventCounter=30 - slots + explosionSlot)
            else:
                expected["detonator"] = {"state": 1, "countdown": choice if slots == 1 else 0}
    return expected


def normalizeConcurrentDetonators(case, failures, label):
    result = copy.deepcopy(case)
    profile = CONCURRENT_DETONATORS[case["name"]]
    overlap = profile == "overlap"
    timestep = float32(0.1 if overlap else 0.01)
    if case["deterministic"] or case["worldSize"] != [1024, 1024] or case["timestepSize"] != timestep:
        raise ValueError("Invalid concurrent detonator geometry or clock")
    configured = [float32(color / 9) for color in range(10)] if profile == "colors" else [0.0 if overlap else 0.5 if profile == "static" else 0.25] * 10
    settings = {"radii": [3.0 if overlap else 2.0] * 10, "chainProbabilities": configured}
    if case.get("cellFunctions", {}).get("detonator") != settings:
        raise ValueError("Concurrent detonator settings differ from the fixed profile")
    snapshots = unique(case["snapshots"], "step")
    if snapshots.keys() != ({0, 1} if overlap else {0, 1, 7, 13}):
        raise ValueError("Concurrent detonator snapshot schedule differs")
    initial = initialObjects(profile)
    choices = {}
    initialCounts, selected = [0] * 10, [0] * 10
    if not overlap:
        first = unique(snapshots[1]["objects"], "id")
        for group in range(512):
            identity = 2 * group + 2
            child = first.get(identity, {})
            state = child.get("detonator")
            if state == {"state": 0, "countdown": 60}:
                choice = None
            elif state in ({"state": 1, "countdown": 0}, {"state": 1, "countdown": 1}):
                choice = state["countdown"]
            else:
                raise ValueError("A first-frame chain target has an impossible countdown/state")
            choices[group] = choice
            if initial[identity]["static"] and choice is not None:
                failures.append(f"{label}: a static target joined the chain")
            if not initial[identity]["static"]:
                initialCounts[group % 10] += 1
                selected[group % 10] += choice is not None
    nonzeroTargets = 0
    for snapshot in result["snapshots"]:
        step = snapshot["step"]
        objects = unique(snapshot["objects"], "id")
        if objects.keys() != initial.keys():
            raise ValueError("Concurrent detonator object identities differ")
        for identity, obj in objects.items():
            origin = initial[identity]
            path = f"{label}.step {step}.object {identity}"
            if overlap:
                expected = copy.deepcopy(origin)
                expected["age"] = step
                if origin["type"] == 3:
                    expected["cell"]["lastUpdate"] = step
                    if step:
                        expected["detonator"] = {"state": 2, "countdown": 0}
                        expected["neural"].update(event=3, eventCounter=30)
                elif step:
                    velocity = obj.get("velocity", [])
                    if len(velocity) != 2 or any(type(value) not in (int, float) or not math.isfinite(value)
                            or min(abs(value - allowed) for allowed in (-3.0, -1.5, 0.0, 1.5, 3.0)) > 1e-4 for value in velocity):
                        failures.append(f"{path}: overlapping impulses exceed legal CUDA accumulation outcomes")
                    else:
                        expected["velocity"] = velocity
                        nonzeroTargets += any(abs(value) > 1e-4 for value in velocity)
                checkState(obj, expected, failures, path)
                expected["velocity"] = [0.0, 0.0]
                obj.clear()
                obj.update(expected)
            else:
                choice = choices[(identity - 1) // 2]
                checkState(obj, chainObject(origin, step, choice, timestep), failures, path)
                obj.clear()
                obj.update(chainObject(origin, step, None, timestep))
        count = len(initial)
        expectedCreatures = [{"id": count + 2, "genomeId": count + 1, "headUpdateId": int(step > 0), "lineageId": 7,
                              "numCells": 1024, "ancestorId": None}]
        checkState(snapshot.get("creatures"), expectedCreatures, failures, f"{label}.step {step}.creatures")
        if snapshot.get("energies") != [] or snapshot.get("externalEnergy") != 0 or snapshot.get("sourcePositions") != []:
            failures.append(f"{label}.step {step}: detonators changed the energy population or external pool")
    probabilities = [strictProbability(value) for value in configured]
    means = [total * probability for total, probability in zip(initialCounts, probabilities)]
    variances = [total * probability * (1.0 - probability) for total, probability in zip(initialCounts, probabilities)]
    if not overlap:
        for color, (count, mean, variance) in enumerate(zip(selected, means, variances)):
            if (probabilities[color] == 0 and count != 0) or abs(count - mean) > 5 * math.sqrt(variance) + 1:
                failures.append(f"{label}.color {color}: chain frequency differs from the configured probability")
        if abs(sum(selected) - sum(means)) > 5 * math.sqrt(sum(variances)) + 1:
            failures.append(f"{label}: total chain frequency differs from the configured probability")
    statistics = {"selectedByColor": selected, "eligibleByColor": initialCounts, "selectionVariance": variances,
                  "sameSlotUpdates": sum(choice == 0 for choice in choices.values()), "nonzeroOverlapTargets": nonzeroTargets}
    return result, statistics


def compareDetonatorChains(first, second, failures):
    for color, (count, other, variance) in enumerate(zip(first["selectedByColor"], second["selectedByColor"], first["selectionVariance"])):
        if abs(count - other) > 5 * math.sqrt(2 * variance) + 1:
            failures.append(f"color {color}: CUDA/Metal chain frequencies differ")
    if abs(sum(first["selectedByColor"]) - sum(second["selectedByColor"])) > 5 * math.sqrt(2 * sum(first["selectionVariance"])) + 1:
        failures.append("CUDA/Metal total chain frequencies differ")
