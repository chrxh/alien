"""Geometric checks for the isolated randomized sensor reference cohorts."""

import bisect
import math


SENSOR_SAMPLING_CASES = {
    "sensor_sampling_energy_cohort": (0, False),
    "sensor_sampling_free_cohort": (2, False),
    "sensor_sampling_creature_cohort": (3, False),
    "sensor_sampling_solid_cohort": (1, False),
    "sensor_sampling_occluded_energy": (0, True),
    "sensor_sampling_occluded_free": (2, True),
    "sensor_sampling_occluded_creature": (3, True),
}


def rayCircleEntry(origin, direction, center, radius=0.75):
    delta = [center[axis] - origin[axis] for axis in range(2)]
    along = sum(delta[axis] * direction[axis] for axis in range(2))
    perpendicular = delta[0] * direction[1] - delta[1] * direction[0]
    discriminant = radius * radius - perpendicular * perpendicular
    if discriminant < 0 or along + math.sqrt(discriminant) < 0:
        return math.inf
    return max(0.0, along - math.sqrt(discriminant))


def validateSensorSampling(capture, settings, failures, label):
    mode, occluded = SENSOR_SAMPLING_CASES[settings["name"]]
    if settings["worldSize"] != [1024, 512] or set(capture) != {0, 1} \
            or settings.get("particleSplitEnergy") != [1e6] * 10:
        raise ValueError("Sensor sampling requires the isolated world, two snapshots, and disabled particle splitting")
    initial = capture[0]
    sensors = [obj for obj in initial["objects"] if "sensor" in obj]
    if len(sensors) != 128:
        raise ValueError("Sensor sampling requires exactly 128 sensors")
    objectIds = {obj["id"] for obj in initial["objects"]}
    if len(objectIds) != len(initial["objects"]):
        raise ValueError("Sensor sampling object IDs must be unique")
    targets = {tuple(obj["position"]): obj for obj in initial["objects"] if "sensor" not in obj}
    if len(targets) != len(initial["objects"]) - len(sensors):
        raise ValueError("Sensor sampling target positions must be unique")
    energies = {tuple(obj["position"]): obj for obj in initial.get("energies", [])}
    if len(energies) != len(initial.get("energies", [])):
        raise ValueError("Sensor sampling energy positions must be unique")
    expectedTargetPositions = set()
    expectedEnergyPositions = set()
    groups = set()
    groupData = {}
    for sensor in sensors:
        origin = sensor["position"]
        group = ((origin[0] - 28) / 64, (origin[1] - 28) / 64)
        if any(value != int(value) for value in group) or not 0 <= group[0] < 16 or not 0 <= group[1] < 8 or group in groups:
            raise ValueError("Sensor sampling origins must occupy the complete regular cohort")
        groups.add(group)
        base = [group[0] * 64, group[1] * 64]
        config = sensor["sensor"]
        expectedConfig = {"mode": mode, "autoTrigger": True, "tagForAttackers": False,
                          "minRange": 0, "maxRange": 32, "lastMatch": None}
        if mode in (0, 2):
            expectedConfig["minDensity"] = 1.5 if mode == 0 else 0.5
        if mode == 2:
            expectedConfig["colors"] = 8
        if mode == 3:
            expectedConfig.update({"colors": 1023, "lineage": 0, "minCells": 0, "maxCells": 0})
        if config != expectedConfig or sensor["type"] != 3 or sensor["connections"] or sensor["velocity"] != [0, 0] \
                or sensor["cell"]["frontAngle"] != 0 or sensor["cell"]["activationTime"] != 0 or sensor["cell"]["state"] != 0 \
                or sensor["neural"]["signals"] != [0] * 8:
            raise ValueError("Sensor sampling requires ready, unconnected sensors with the declared configuration")
        targetPositions = [(base[0] + x, base[1] + y) for y in range(24, 32) for x in range(40, 48)]
        targetCreature = 0
        if mode == 0:
            position = (base[0] + 44, base[1] + 28)
            expectedEnergyPositions.add(position)
            energy = energies.get(position)
            if energy is None or energy["energy"] != 128 or energy["velocity"] != [0, 0]:
                raise ValueError("Energy sensors require a stationary 128-unit source in each target slot")
        else:
            expectedTargetPositions.update(targetPositions)
            for position in targetPositions:
                target = targets.get(position)
                expectedType = 0 if mode == 1 else 2 if mode == 2 else 3
                if target is None or target["type"] != expectedType or target["color"] != (3 if mode == 2 else 0) \
                        or target["velocity"] != [0, 0] or target["connections"]:
                    raise ValueError("Sensor target cells must fill the declared eight-by-eight region")
                if mode == 2 and target["energy"] != 100:
                    raise ValueError("Free-cell sampling targets must retain their initial energy")
                if mode == 3:
                    creature = target["cell"]["creatureId"]
                    if targetCreature not in (0, creature) or creature == sensor["cell"]["creatureId"]:
                        raise ValueError("A far-creature target region must belong to one different creature")
                    targetCreature = creature
        if occluded:
            for y in range(16, 41):
                position = (base[0] + 36, base[1] + y)
                expectedTargetPositions.add(position)
                wall = targets.get(position)
                if wall is None or wall["type"] != 0 or wall["velocity"] != [0, 0] or wall["connections"]:
                    raise ValueError("Occluded sensors require the complete solid wall between the sensor and target")
        groupData[sensor["id"]] = (sensor, targetPositions, targetCreature)
    if set(targets) != expectedTargetPositions or set(energies) != expectedEnergyPositions:
        raise ValueError("Sensor sampling contains extra or missing targets")
    final = {obj["id"]: obj for obj in capture[1]["objects"]}
    if set(final) != objectIds:
        failures.append(f"{label}: sensor sampling object identities changed")
        return []
    for obj in initial["objects"]:
        state = final[obj["id"]]
        if state["position"] != obj["position"] or state["velocity"] != [0, 0]:
            failures.append(f"{label}.object {obj['id']}: isolated sampling geometry moved")
    finalEnergy = {obj["id"]: obj for obj in capture[1].get("energies", [])}
    if finalEnergy != {obj["id"]: obj for obj in initial.get("energies", [])}:
        failures.append(f"{label}: isolated sensor energy sources changed")
    samples = []
    for objectId, (sensor, targetPositions, targetCreature) in groupData.items():
        state = final[objectId]
        path = f"{label}.sensor {objectId}"
        config = state["sensor"]
        if {key: value for key, value in config.items() if key != "lastMatch"} \
                != {key: value for key, value in sensor["sensor"].items() if key != "lastMatch"}:
            failures.append(f"{path}: sampling changed the sensor configuration")
        signals = state["neural"]["signals"]
        if len(signals) != 8 or any(not math.isfinite(value) for value in signals):
            failures.append(f"{path}: invalid sensor output channels")
            continue
        if occluded:
            if signals != [0] * 8 or config["lastMatch"] is not None:
                failures.append(f"{path}: a solid wall failed to occlude the target")
            continue
        if signals[0] != 1 or not 0 < signals[3] <= 1 or signals[4:] != [0] * 4:
            failures.append(f"{path}: successful sampling must report a finite hit and retain other channels")
            continue
        expectedMass = math.floor(100 * (0.25 * math.log2(64 / 30) + 0.5)) / 100 if mode == 3 else 1
        if abs(signals[2] - expectedMass) > 1e-6:
            failures.append(f"{path}: mass does not match the target density")
        distance = 128 * (1 / signals[3] - 1)
        if distance > 32.001 or abs(distance * 64 - round(distance * 64)) > 0.005:
            failures.append(f"{path}: distance is outside the radius or is not quantized")
        angle = signals[1] * 180
        angleCode = angle * 32768 / 180 - 0.5
        if abs(angleCode - round(angleCode)) > 0.01:
            failures.append(f"{path}: angle is not quantized")
        direction = [math.sin(math.radians(angle)), -math.cos(math.radians(angle))]
        origin = sensor["position"]
        position = [origin[axis] + direction[axis] * distance for axis in range(2)]
        if mode == 1:
            entry = min(rayCircleEntry(origin, direction, target) for target in targetPositions)
            if not math.isfinite(entry) or abs(distance - entry) > 0.033 or not 11.23 <= distance <= 11.6:
                failures.append(f"{path}: solid hit is not the nearest surface along its ray")
            if config["lastMatch"] is not None:
                failures.append(f"{path}: solid success unexpectedly created a relocation cache")
        else:
            delta = [position[axis] - origin[axis] for axis in range(2)]
            if not 11.97 <= delta[0] <= 20.03 or not -4.03 <= delta[1] <= 4.03:
                failures.append(f"{path}: reported ray misses the populated target slot")
            match = config["lastMatch"]
            if match is None or match.get("creatureIdPart") != (targetCreature & 65535):
                failures.append(f"{path}: missing or incorrect cached target identity")
            else:
                cached = match.get("position", [])
                if len(cached) != 2 or any(not math.isfinite(value) for value in cached) \
                        or any(abs((cached[axis] - position[axis] + settings["worldSize"][axis] / 2) % settings["worldSize"][axis]
                                   - settings["worldSize"][axis] / 2) > 0.003 for axis in range(2)):
                    failures.append(f"{path}: cached position does not reconstruct from the output ray")
        # Compare the published quantization bins, not float roundoff introduced by decoding reciprocal distances and normalized angles.
        samples.append((round(distance * 64) / 64, (round(angleCode) + 0.5) * 180 / 32768))
    if samples and max(value[1] for value in samples) - min(value[1] for value in samples) < 0.5:
        failures.append(f"{label}: randomized sensor angles collapsed across the cohort")
    if samples and len({value[1] for value in samples}) < 64:
        failures.append(f"{label}: randomized sensor angles repeat a small set of quantization bins")
    return samples


def compareSensorDistributions(first, second, failures):
    result = {"referenceCount": len(first), "candidateCount": len(second),
              "referenceDistinctAngles": len({value[1] for value in first}), "candidateDistinctAngles": len({value[1] for value in second})}
    if len(first) != 128 or len(second) != 128:
        failures.append("Sensor sampling must produce 128 successful hits in each backend")
        return result
    limit = math.sqrt(0.5 * math.log(2 / 1e-4) * (1 / len(first) + 1 / len(second)))
    result["ksLimit"] = limit
    for axis, name in enumerate(("distance", "angle")):
        left = sorted(value[axis] for value in first)
        right = sorted(value[axis] for value in second)
        statistic = max(abs(bisect.bisect_right(left, value) / len(left) - bisect.bisect_right(right, value) / len(right)) for value in left + right)
        result[name] = {"ksStatistic": statistic, "referenceMean": sum(left) / len(left), "candidateMean": sum(right) / len(right)}
        if statistic > limit:
            failures.append(f"Sensor {name} distributions differ: KS statistic {statistic:.4f} exceeds {limit:.4f}")
    return result
