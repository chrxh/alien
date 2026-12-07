"""Independent cost-radiation and concurrency checks for isolated attacker scenes."""

import bisect
import math
import struct


COST_PROFILES = {
    "attacker_cost_cohort": (False, False, 0.0, 1e6),
    "attacker_cost_moving": (True, False, 0.0, 1e6),
    "attacker_cost_source": (False, True, 0.0, 1e6),
    "attacker_cost_backflow": (False, False, 0.25, 1e6),
    "attacker_cost_backflow_cap": (False, False, 0.25, 327.0),
    "attacker_cost_full_backflow": (False, False, 1.0, 1e6),
    "attacker_cost_full_backflow_cap": (False, False, 1.0, 1287.0),
}
CONCURRENT_PROFILES = {"attacker_concurrent_free": False, "attacker_concurrent_creature": True}


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def wrappedDifference(first, second, period):
    return (first - second + period / 2) % period - period / 2


def requireAttackerSettings(settings, radius, cost, strength):
    functions = settings.get("cellFunctions", {})
    attack = functions.get("attacker", {})
    if functions.get("interval") != 6 or functions.get("conversionRates") != [0] * 10 \
            or attack.get("radii") != [radius] * 10 or attack.get("costs") != [cost] * 10 \
            or abs(attack.get("strength", math.inf) - strength) > 1e-8 \
            or attack.get("sizeProtection") != 0 or attack.get("lineageProtection") != [0] * 10 \
            or attack.get("foodChain") != [[1] * 10 for _ in range(10)] or attack.get("defenderStrength") != [0.5] * 10:
        raise ValueError("Attacker invariant scenes require their declared isolated function settings")
    radiation = settings.get("radiation", {})
    if radiation.get("type1Strength") != [0] * 10 or radiation.get("type2Strength") != [0] * 10:
        raise ValueError("Attacker invariant scenes must disable ordinary object radiation")


def indexedSnapshots(capture):
    if set(capture) != {0, 1} or capture[0]["timestep"] != 0 or capture[1]["timestep"] != 1:
        raise ValueError("Attacker invariant scenes require one initial and one completed timestep")
    first = {obj["id"]: obj for obj in capture[0]["objects"]}
    final = {obj["id"]: obj for obj in capture[1]["objects"]}
    if len(first) != len(capture[0]["objects"]) or len(final) != len(capture[1]["objects"]) or set(first) != set(final):
        raise ValueError("Attacker invariant object identities must remain unique and unchanged")
    return first, final


def validActor(obj, mode):
    return obj["type"] == 3 and not obj["static"] and not obj["connections"] \
        and obj.get("attacker") == ({"mode": 0, "colors": 1023} if mode == 0 else {"mode": 1}) \
        and obj["cell"]["state"] == 0 and obj["cell"]["activationTime"] == 0 \
        and obj["neural"]["signals"] == [1, 0, 0, 0, 0, 0, 0, 0] and obj["energy"] == 0 and obj["usableEnergy"] == 100


def validateCostRadiation(capture, settings, failures, label):
    moving, routed, factor, limit = COST_PROFILES[settings["name"]]
    requireAttackerSettings(settings, 0, 5, 0.05)
    world = settings["worldSize"]
    budget = settings.get("budget", {})
    if world != [1024, 512] or abs(settings.get("timestepSize", 0) - 0.1) > 1e-8 \
            or settings.get("particleSplitEnergy") != [1e6] * 10 or settings.get("transformation", {}).get("enabled") is not False \
            or budget.get("initialEnergy") != 7 or budget.get("backflowLimit") != limit \
            or budget.get("backflowFactors") != [factor] * 10 or budget.get("sourceInflowRates") != [0] * 10:
        raise ValueError("Attack-cost cohorts require the declared world, budget, and disabled splitting/transformation/inflow")
    sources = settings.get("sources", [])
    if routed:
        if len(sources) != 1 or sources[0]["position"] != [512, 256] or sources[0]["velocity"] != [0, 0] \
                or sources[0]["shape"] != 1 or sources[0]["rect"] != [0, 0] or sources[0]["angleEnabled"] is not True \
                or sources[0]["angle"] != 90 or sources[0]["strength"] != 1 or sources[0]["expectedActive"] is not True:
            raise ValueError("Routed attack costs require the stationary point source with a fixed eastward angle")
    elif sources:
        raise ValueError("Unrouted attack-cost cohorts cannot contain radiation sources")
    first, final = indexedSnapshots(capture)
    if len(first) != 512 or capture[0].get("energies", []) or capture[0].get("externalEnergy") != 7:
        raise ValueError("Attack-cost cohorts require 512 actors and no initial particles")
    velocity = [0.4, -0.3] if moving else [0, 0]
    origins = {}
    for obj in first.values():
        col = (obj["position"][0] - 16) / 32
        row = (obj["position"][1] - 16) / 32
        if col != int(col) or row != int(row) or not 0 <= col < 32 or not 0 <= row < 16 or (col, row) in origins \
                or not validActor(obj, 0) or any(abs(obj["velocity"][axis] - velocity[axis]) > 1e-7 for axis in range(2)) \
                or obj["color"] != (int(row) * 32 + int(col)) % 10:
            raise ValueError("Attack-cost actors must occupy the complete moving or stationary regular cohort")
        origins[(int(col), int(row))] = obj["id"]
        state = final[obj["id"]]
        path = f"{label}.actor {obj['id']}"
        if abs(state["usableEnergy"] - 95) > 1e-5 or state["energy"] != 0 or state["neural"]["signals"] != [1, 0, 0, 0, 0, 0, 0, 0] \
                or state["neural"]["event"] != 0 or state["neural"]["eventCounter"] != 0:
            failures.append(f"{path}: attack cost or no-target output is incorrect")
        for axis in range(2):
            if abs(wrappedDifference(state["position"][axis], obj["position"][axis] + obj["velocity"][axis] * settings["timestepSize"], world[axis])) > 0.002 \
                    or abs(state["velocity"][axis] - obj["velocity"][axis]) > 1e-7:
                failures.append(f"{path}: isolated actor motion changed")
    initialMax = max(list(first) + [creature[key] for creature in capture[0].get("creatures", []) for key in ("id", "genomeId")])
    expectedIds = set(range(initialMax + 1, initialMax + len(capture[1].get("energies", [])) + 1))
    return validateCostParticles(capture, first, final, origins, settings, COST_PROFILES[settings["name"]], failures, label, expectedIds)


def validateCostParticles(capture, first, final, origins, settings, profile, failures, label, expectedParticleIds, allocationOwners=None):
    """Check shared radiation physics after a processor-specific debit and allocation check."""
    moving, routed, factor, limit = profile
    world = settings["worldSize"]
    velocity = [0.4, -0.3] if moving else [0, 0]
    expectedColors = [sum(obj["color"] == color for obj in first.values()) for color in range(10)]
    credit = 5 * factor
    accepted = 0 if credit == 0 else min(512, int(math.floor((limit - 7) / credit)))
    expectedPool = 7 + accepted * credit
    if not math.isfinite(capture[1].get("externalEnergy", math.nan)) or abs(capture[1]["externalEnergy"] - expectedPool) > 1e-5:
        failures.append(f"{label}: cost backflow pool differs")
    photons = capture[1].get("energies", [])
    expectedCount = 512 - accepted if factor == 1 else 512
    if len(photons) != expectedCount:
        failures.append(f"{label}: cell-function costs produced {len(photons)} particles, expected {expectedCount}")
    ids = [photon["id"] for photon in photons]
    if expectedParticleIds is not None and (len(set(ids)) != len(ids) or set(ids) != expectedParticleIds):
        failures.append(f"{label}: cost-particle IDs are not unique expected allocations")
    samples = []
    seen = set()
    colors = [0] * 10
    reduced = 0
    photonEnergy = 0.0
    multiplier = settings["radiation"]["velocityMultiplier"]
    width = settings["radiation"]["velocityPerturbation"]
    if multiplier != 1 or width != 0.5:
        raise ValueError("Cost geometry requires the original radiation velocity constants")
    for photon in photons:
        path = f"{label}.cost particle {photon['id']}"
        if any(not math.isfinite(value) for key in ("position", "velocity") for value in photon[key]) \
                or not math.isfinite(photon["energy"]) or not 0 <= photon["color"] < 10:
            failures.append(f"{path}: nonfinite or invalid particle state")
            continue
        energy = photon["energy"]
        if abs(energy - 5) > 1e-6:
            if factor == 0.25 and abs(energy - 3.75) <= 1e-6:
                reduced += 1
            else:
                failures.append(f"{path}: incorrect cost energy")
        photonEnergy += energy
        colors[photon["color"]] += 1
        if routed:
            speed = photon["velocity"][0]
            if photon["position"] != [512, 256] or not 0.5 - 1e-6 <= speed <= 1 + 1e-6 or abs(photon["velocity"][1]) > 1e-6:
                failures.append(f"{path}: incorrect source position, direction, or speed")
            samples.append((speed,))
            continue
        bornVelocity = photon["velocity"]
        speed = math.hypot(*bornVelocity)
        direction = [value / speed for value in bornVelocity] if speed > 1e-4 else [1, 0]
        estimate = [photon["position"][axis] - direction[axis] * 1.5 + bornVelocity[axis] for axis in range(2)]
        col = round((estimate[0] - velocity[0] * settings["timestepSize"] - 16) / 32) % 32
        row = round((estimate[1] - velocity[1] * settings["timestepSize"] - 16) / 32) % 16
        owner = origins[(col, row)]
        if allocationOwners is not None:
            allocationOwners[photon["id"]] = owner
        if owner in seen:
            failures.append(f"{path}: multiple cost particles came from one actor")
        seen.add(owner)
        state = final[owner]
        if photon["color"] != state["color"] or any(abs(wrappedDifference(estimate[axis], state["position"][axis], world[axis])) > 0.002 for axis in range(2)):
            failures.append(f"{path}: birth position does not reconstruct its actor")
        residual = tuple(bornVelocity[axis] - state["velocity"][axis] * multiplier for axis in range(2))
        if any(abs(value) > width / 2 + 1e-6 for value in residual):
            failures.append(f"{path}: velocity is outside the Cartesian perturbation square")
        samples.append(residual)
    if factor == 0.25 and reduced != accepted:
        failures.append(f"{label}: incorrect count of accepted partial backflow credits")
    if (expectedCount == 512 and colors != expectedColors) or any(colors[color] > expectedColors[color] for color in range(10)):
        failures.append(f"{label}: cost-particle colors do not match the actor cohort")
    if abs(photonEnergy + expectedPool - 7 - 512 * 5) > 0.002:
        failures.append(f"{label}: cell-function costs do not conserve particle and external energy")
    if samples:
        for axis in range(len(samples[0])):
            values = [sample[axis] for sample in samples]
            centered = [value - 0.75 for value in values] if routed else values
            span = 0.5
            mean = math.fsum(centered) / len(centered)
            secondMoment = math.fsum(value * value for value in centered) / len(centered)
            if abs(mean) > 5 * span / math.sqrt(12 * len(centered)) or abs(secondMoment - span * span / 12) > 5 * span * span / math.sqrt(180 * len(centered)):
                failures.append(f"{label}: cost velocity moments differ from uniform Cartesian/source sampling")
        if not routed and abs(math.fsum(x * y for x, y in samples) / len(samples)) > 5 * width * width / (12 * math.sqrt(len(samples))):
            failures.append(f"{label}: Cartesian perturbation components are correlated")
    return samples


def compareCostDistributions(first, second, failures):
    result = {"referenceCount": len(first), "candidateCount": len(second)}
    if not first and not second:
        return result
    if len(first) != len(second) or len(first) < 256:
        failures.append("Cost distributions require equally sized cohorts with at least 256 particles")
        return result
    limit = math.sqrt(0.5 * math.log(2 / 1e-4) * (1 / len(first) + 1 / len(second)))
    result["ksLimit"] = limit
    axes = []
    for axis in range(len(first[0])):
        left = sorted(sample[axis] for sample in first)
        right = sorted(sample[axis] for sample in second)
        statistic = max(abs(bisect.bisect_right(left, value) / len(left) - bisect.bisect_right(right, value) / len(right)) for value in left + right)
        axes.append({"ksStatistic": statistic, "referenceMean": math.fsum(left) / len(left), "candidateMean": math.fsum(right) / len(right)})
        if statistic > limit:
            failures.append(f"Cost velocity distributions differ on axis {axis}: KS statistic {statistic:.4f} exceeds {limit:.4f}")
    result["axes"] = axes
    return result


def validateConcurrentAttacks(capture, settings, failures, label):
    creatureTarget = CONCURRENT_PROFILES[settings["name"]]
    requireAttackerSettings(settings, 3.5, 0, 0.0001)
    if settings["worldSize"] != [128, 128] or settings.get("sources"):
        raise ValueError("Concurrent attacks require the isolated 128-unit world")
    first, final = indexedSnapshots(capture)
    actors = [obj for obj in first.values() if "attacker" in obj]
    targetId = 259 if creatureTarget else 258
    expectedSize = 259 if creatureTarget else 258
    if len(actors) != 257 or len(first) != expectedSize or targetId not in first \
            or capture[0].get("energies", []) or capture[1].get("energies", []):
        raise ValueError("Concurrent attack scenes require 257 actors, one victim, and the optional sensor")
    creatureIds = set()
    for obj in actors:
        ordinal = obj["id"] - 1
        expectedPosition = [20 + ordinal % 8 * 0.02, 20 + ordinal // 8 * 0.02]
        if not 0 <= ordinal < 257 or not validActor(obj, 1 if creatureTarget else 0) or obj["color"] != 0 \
                or obj["velocity"] != [0, 0] or any(abs(obj["position"][axis] - expectedPosition[axis]) > 1e-5 for axis in range(2)):
            raise ValueError("Concurrent actors must occupy their declared compact stationary cohort")
        creatureIds.add(obj["cell"]["creatureId"])
    if len(creatureIds) != 1:
        raise ValueError("Concurrent attackers must belong to one creature")
    target = first[targetId]
    pool = "usableEnergy" if creatureTarget else "energy"
    if target["type"] != (3 if creatureTarget else 2) or target["position"] != [22, 20] or target["velocity"] != [0, 0] \
            or target["connections"] or target["color"] != 1 or target[pool] != 10000 or target["static"]:
        raise ValueError("Concurrent attack scenes require the declared stationary 10000-unit victim")
    if creatureTarget:
        sensor = first[258]
        if sensor["position"] != [19, 20] or sensor["cell"]["creatureId"] not in creatureIds \
                or sensor.get("sensor", {}).get("mode") != 3 or sensor["sensor"]["tagForAttackers"] is not True \
                or target["cell"]["creatureId"] in creatureIds:
            raise ValueError("Creature concurrency requires an active detector belonging to the attacking creature")
    for objectId, obj in first.items():
        state = final[objectId]
        if state["position"] != obj["position"] or state["velocity"] != [0, 0]:
            failures.append(f"{label}.object {objectId}: concurrent attack geometry moved")
    strength = float32(settings["cellFunctions"]["attacker"]["strength"])
    fraction = float32(strength * 6)
    maximumGain = float32(10000 * fraction)
    serialRemaining = 10000.0
    for _ in range(257):
        serialRemaining = float32(serialRemaining - float32(serialRemaining * fraction))
    tolerance = 0.15
    remaining = final[targetId][pool]
    if not math.isfinite(remaining) or not 10000 - 257 * maximumGain - tolerance <= remaining <= serialRemaining + tolerance:
        failures.append(f"{label}: concurrent victim energy lies outside the possible atomic-read order bounds")
    total = remaining
    for obj in actors:
        state = final[obj["id"]]
        gain = state["energy"]
        total += gain
        neural = state["neural"]
        if not math.isfinite(gain) or not 1e-4 < gain <= maximumGain + 1e-5 or state["usableEnergy"] != 100 \
                or abs(neural["signals"][2] - gain / 10) > 1e-6 or neural["signals"][0] != 1 \
                or neural["event"] != 1 or neural["eventCounter"] != 6:
            failures.append(f"{label}.actor {obj['id']}: inconsistent concurrent energy gain, signal, or event")
    if abs(total - 10000) > tolerance:
        failures.append(f"{label}: concurrent attacks failed energy conservation")
    if creatureTarget:
        neural = final[targetId]["neural"]
        position = neural["eventPosition"]
        if neural["event"] != 2 or neural["eventCounter"] != 10 or not any(all(abs(position[axis] - obj["position"][axis]) < 1e-5 for axis in range(2)) for obj in actors):
            failures.append(f"{label}: the victim event does not identify a participating attacker")
    return {"attackerCount": 257, "victimRemaining": remaining, "totalTransferred": 10000 - remaining, "conservationError": total - 10000}
