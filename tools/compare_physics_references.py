#!/usr/bin/env python3
"""Compare captures from alien-cuda-reference and alien-metal-reference."""

import argparse
import gzip
import json
import math
import struct
from pathlib import Path

from object_removal_reference_validation import OBJECT_REMOVAL_CASES, validateObjectRemoval
from decay_reference_validation import DECAY_COHORTS, validateDecayCohort, compareDecayCohorts
from detonator_reference_validation import DETONATOR_CASES, validateDetonators, validateDetonatorMetadata
from detonator_concurrency_reference_validation import CONCURRENT_DETONATORS, normalizeConcurrentDetonators, compareDetonatorChains
from reconnector_reference_validation import RECONNECTOR_CASES, validateReconnectors, validateReconnectorMetadata
from constructor_birth_reference_validation import BIRTH_CASES, validateConstructorBirths
from genome_mutation_reference_validation import GENOME_CASES, NEURAL_MUTATION_CASES, STOCHASTIC_GENOME_CASES, normalizeGenomeMutation, compareGenomeMutationSamples
from constructor_geometry_reference_validation import normalizeRollbackEnergy
from geometry_physics_validation import DENSE_GEOMETRY_CASES, validateGeometryPhysics
from constructor_reference_validation import CONSTRUCTOR_CASES, validateConstructorPreparation, validateConstructionMetadata
from injector_reference_validation import CONCURRENT_INJECTOR_PROFILES, INJECTOR_COST_PROFILES, normalizeConcurrentInjections, normalizeInjectorCosts
from sensor_reference_validation import SENSOR_SAMPLING_CASES, compareSensorDistributions, validateSensorSampling
from attacker_reference_validation import COST_PROFILES, CONCURRENT_PROFILES, compareCostDistributions, validateCostRadiation, validateConcurrentAttacks

FLOAT32_SIGNIFICAND_BITS = 24


def float32(value):
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def float32HalfUlp(value):
    return math.ldexp(1.0, math.frexp(max(abs(value), 2 ** -126))[1] - FLOAT32_SIGNIFICAND_BITS - 1)


def indexed(items, key):
    result = {}
    for item in items:
        value = item[key]
        if value in result:
            raise ValueError(f"Duplicate {key}: {value}")
        result[value] = item
    return result


def canonicalConnections(connections):
    indexed(connections, "target")
    if not connections:
        return []
    start = min(range(len(connections)), key=lambda i: connections[i]["target"])
    return connections[start:] + connections[:start]


def validateInjectorMetadata(case, snapshots):
    configuration = case.get("cellFunctions", {}).get("injector", {})
    if set(configuration) != {"radii", "costs", "defenses"} or any(len(configuration[key]) != 10
            or any(not math.isfinite(value) or value < 0 for value in configuration[key]) for key in configuration):
        raise ValueError("Injector references require ten finite radii, costs, and defense strengths")
    required = {"id", "genomeId", "headUpdateId", "lineageId", "numCells", "ancestorId", "generation", "mutationState",
                "mutations", "lineageMutations", "nextConstructionId", "resistance"}
    for snapshot in snapshots.values():
        for creature in snapshot.get("creatures", []):
            if not required <= set(creature) or creature["mutationState"] not in (0, 1, 2) or not isinstance(creature["resistance"], bool) \
                    or any(not math.isfinite(creature[key]) or creature[key] < 0 for key in ("mutations", "lineageMutations")):
                raise ValueError("Injector references require complete creature and shared-genome metadata")
        objects = indexed(snapshot["objects"], "id")
        creatures = indexed(snapshot.get("creatures", []), "id")
        genomes = indexed(snapshot.get("genomes", []), "id")
        liveCreatures = {obj["cell"]["creatureId"] for obj in objects.values() if "cell" in obj}
        if set(creatures) != liveCreatures or set(genomes) != {creature["genomeId"] for creature in creatures.values()}:
            raise ValueError("Injector exports must contain exactly the reachable creature and genome records")
        for genome in genomes.values():
            if not {"id", "resistance", "frontAngle", "nodeCounts"} <= set(genome) or not isinstance(genome["resistance"], bool) \
                    or not math.isfinite(genome["frontAngle"]) or any(not isinstance(count, int) or count < 0 for count in genome["nodeCounts"]):
                raise ValueError("Injector exports require shared-genome metadata and gene node counts")
        for creature in creatures.values():
            if creature["resistance"] != genomes[creature["genomeId"]]["resistance"]:
                raise ValueError("Creature resistance differs from its shared genome")
        if 1 not in objects or set(objects[1].get("injector", {})) != {"geneIndex"}:
            raise ValueError("Injector references require the source injector gene")
        for obj in objects.values():
            if "injector" in obj and not 0 <= obj["injector"]["geneIndex"] <= 65535:
                raise ValueError("Invalid injector gene index")
            if "reservedEnergy" in obj and set(obj.get("constructor", {})) != {"geneIndex", "offspring", "lastChild"}:
                raise ValueError("Injector references require complete constructor process state")
            if "constructor" in obj:
                constructor = obj["constructor"]
                if not 0 <= constructor["geneIndex"] <= 65535 or not 0 <= constructor["offspring"] <= 65535 \
                        or (constructor["lastChild"] is not None and not 0 <= constructor["lastChild"] <= 2**64 - 1):
                    raise ValueError("Invalid constructor process state")


def validateSplitting(capture, settings, world, close, equal, failures, label, absoluteTolerance):
    initial = indexed(capture[0]["energies"], "id")
    thresholds = settings.get("particleSplitEnergy", [])
    perturbation = settings.get("radiationVelocityPerturbation")
    timestepSize = settings.get("timestepSize")
    if len(initial) < 512 or len(thresholds) != 10 or any(not math.isfinite(value) or value < 0 for value in thresholds) \
            or perturbation is None or not math.isfinite(perturbation) or perturbation < 0 \
            or timestepSize is None or not math.isfinite(timestepSize) or timestepSize <= 0:
        raise ValueError("Splitting requires a cohort, ten thresholds, perturbation, and a positive timestep size")
    origins = {}
    for energyId, energy in initial.items():
        key = tuple(energy["position"])
        if key in origins or any(value != round(value) for value in key) or energy["velocity"] != [0, 0]:
            raise ValueError("Split cohort origins must be unique integer positions with zero velocity")
        if energy["energy"] / 2 > thresholds[energy["color"]]:
            raise ValueError("Split cohort children must be below the split threshold")
        origins[key] = energyId
    eligible = sum(energy["energy"] > thresholds[energy["color"]] for energy in initial.values())
    if eligible == 0:
        raise ValueError("Split cohort has no eligible particles")
    rates = {}
    previous = initial
    previousStep = 0
    for step in sorted(capture):
        current = indexed(capture[step]["energies"], "id")
        if not previous.keys() <= current.keys() or not initial.keys() <= current.keys():
            failures.append(f"{label}.step {step}: split particles disappeared or parent IDs changed")
        groups = {energyId: [] for energyId in initial}
        for energy in current.values():
            if any(not math.isfinite(value) for value in energy["position"]):
                continue
            key = tuple(round(energy["position"][axis]) % world[axis] for axis in range(2))
            parentId = origins.get(key)
            if parentId is None:
                failures.append(f"{label}.step {step}: energy {energy['id']} left its split cohort origin")
                continue
            groups[parentId].append(energy)
        splits = 0
        directions = []
        for parentId, members in groups.items():
            parent = initial[parentId]
            path = f"{label}.step {step}.split group {parentId}"
            canSplit = parent["energy"] > thresholds[parent["color"]]
            speed = perturbation / (parent["energy"] / 2 + 1)
            maximum = 0.2 + speed * max(step - 1, 0) * timestepSize
            roundoff = []
            for axis in range(2):
                magnitude = abs(parent["position"][axis]) + maximum
                if parent["position"][axis] < maximum or parent["position"][axis] + maximum >= world[axis]:
                    magnitude = world[axis]
                exponent = math.frexp(max(magnitude, 1.0))[1]
                roundoff.append((step + 2) * math.ldexp(1.0, exponent - FLOAT32_SIGNIFICAND_BITS - 1))
            if len(members) not in (1, 2) or (len(members) == 2 and not canSplit):
                failures.append(f"{path}: invalid particle count or threshold")
                continue
            if parentId not in {energy["id"] for energy in members}:
                failures.append(f"{path}: original parent ID is missing")
            if len(members) == 2:
                splits += 1
            close(parent["energy"], sum(energy["energy"] for energy in members), f"{path}.energy")
            for axis in range(2):
                close(0, sum(energy["energy"] * energy["velocity"][axis] for energy in members), f"{path}.weightedMomentum[{axis}]")
                offsets = [(energy["position"][axis] - parent["position"][axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for energy in members]
                close(0, sum(offsets), f"{path}.center[{axis}]", roundoff=2 * roundoff[axis])
            for energy in members:
                equal(parent["color"], energy["color"], f"{path}.color")
                if energy["id"] in initial and energy["id"] != parentId:
                    failures.append(f"{path}: unrelated parent ID was reused")
                if len(members) == 1:
                    close(parent["energy"], energy["energy"], f"{path}.unsplitEnergy")
                    close(0, math.hypot(*energy["velocity"]), f"{path}.unsplitSpeed")
                    continue
                close(parent["energy"] / 2, energy["energy"], f"{path}.halfEnergy")
                close(speed, math.hypot(*energy["velocity"]), f"{path}.speed")
                delta = [(energy["position"][axis] - parent["position"][axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for axis in range(2)]
                radius = math.hypot(*delta)
                if maximum >= 0.49:
                    raise ValueError("Split cohort displacement exceeds its origin lookup bound")
                roundingRadius = math.hypot(*roundoff)
                if radius < 0.2 - absoluteTolerance - roundingRadius or radius > maximum + absoluteTolerance + roundingRadius:
                    failures.append(f"{path}: invalid position offset")
                close(0, delta[0] * energy["velocity"][1] - delta[1] * energy["velocity"][0], f"{path}.direction")
                if sum(delta[axis] * energy["velocity"][axis] for axis in range(2)) < -1e-5:
                    failures.append(f"{path}: split velocity points inward")
                if energy["id"] == parentId and speed > 0:
                    directions.append([value / speed for value in energy["velocity"]])
                before = previous.get(energy["id"])
                if previousStep > 0 and before is not None and before["energy"] == parent["energy"] / 2:
                    for axis in range(2):
                        close(before["velocity"][axis], energy["velocity"][axis], f"{path}.ballisticVelocity[{axis}]")
                        position = before["position"][axis] + before["velocity"][axis] * (step - previousStep) * timestepSize
                        close(position, energy["position"][axis], f"{path}.ballisticPosition[{axis}]", world[axis])
        probability = 1 - 0.99 ** step
        deviation = math.sqrt(eligible * probability * (1 - probability))
        if abs(splits - eligible * probability) > 5 * deviation + 1:
            failures.append(f"{label}.step {step}: split count {splits} differs from the 1 percent process")
        if len(directions) >= 50:
            count = len(directions)
            for axis in range(2):
                mean = sum(direction[axis] for direction in directions) / count
                second = sum(direction[axis] ** 2 for direction in directions) / count
                if abs(mean) > 5 / math.sqrt(2 * count) or abs(second - 0.5) > 5 / math.sqrt(8 * count):
                    failures.append(f"{label}.step {step}: split angles are not consistent with uniform directions")
        rates[step] = splits / eligible
        previous = current
        previousStep = step
    return rates, eligible


def validateRadiation(capture, settings, world, close, equal, failures, label, absoluteTolerance, routing=False, backflow=False):
    initial = indexed(capture[0]["objects"], "id")
    config = settings["radiation"]
    probability = config["probability"]
    speed = config["velocityPerturbation"]
    timestepSize = settings["timestepSize"]
    budget = settings.get("budget")
    totalInitialEnergy = sum(item["energy"] + item["usableEnergy"] for item in initial.values())
    if backflow:
        if set(capture) != {0, 1} or routing or budget is None:
            raise ValueError("Backflow cohorts require budget settings and birth-timestep snapshots without source routing")
        factors = budget["backflowFactors"]
        if len(factors) != 10 or any(not math.isfinite(value) or not 0 <= value <= 1 for value in factors) \
                or any(not math.isfinite(budget[key]) or budget[key] < 0 for key in ("initialEnergy", "backflowLimit")):
            raise ValueError("Invalid backflow budget parameters")
    if len(initial) < 512 or capture[0]["energies"] or not 0 < probability <= 1 or not math.isfinite(speed) or speed <= 0 \
            or not math.isfinite(timestepSize) or timestepSize <= 0:
        raise ValueError("Radiation requires an object cohort, no initial photons, and positive probability and speed")
    for key in ("type1Strength", "minimumAge", "type2Strength", "type2Threshold"):
        if len(config[key]) != 10 or any(not math.isfinite(value) or value < 0 for value in config[key]):
            raise ValueError("Radiation parameters require ten finite nonnegative color values")
    gaps = []
    for axis in range(2):
        coordinates = sorted({obj["position"][axis] for obj in initial.values()})
        gaps.extend(b - a for a, b in zip(coordinates, coordinates[1:]))
    if not gaps:
        raise ValueError("Radiation cohort has no spatial separation")
    spacing = min(gaps)
    origins = {}
    coefficients = {}
    for objectId, obj in initial.items():
        if obj["type"] not in (2, 3) or obj["static"] or obj["velocity"] != [0, 0] or obj["connections"]:
            raise ValueError("Radiation cohorts require unconnected stationary dynamic cells or free cells")
        color = obj["color"]
        if obj["age"] <= config["minimumAge"][color]:
            raise ValueError("Radiation cohort must start above the minimum age")
        key = tuple(math.floor(obj["position"][axis] / spacing) for axis in range(2))
        if key in origins or any(abs((obj["position"][axis] / spacing) % 1 - 0.5) > 1e-6 for axis in range(2)):
            raise ValueError("Radiation origins must be centered in separate grid cells")
        origins[key] = objectId
        coefficients[objectId] = {}
        for pool in ("energy", "usableEnergy"):
            value = obj[pool]
            coefficient = config["type1Strength"][color]
            if value > config["type2Threshold"][color]:
                coefficient += config["type2Strength"][color]
            coefficients[objectId][pool] = coefficient
    previousObjects = initial
    previousPhotonIds = set()
    retiredIds = set()
    rates = {}
    for step in sorted(capture):
        objects = indexed(capture[step]["objects"], "id")
        if objects.keys() != initial.keys():
            raise ValueError("Radiation cohort object IDs changed")
        photons = indexed(capture[step]["energies"], "id")
        if photons.keys() & initial.keys() or photons.keys() & retiredIds:
            failures.append(f"{label}.step {step}: radiation reused an object or retired particle ID")
        groups = {objectId: [] for objectId in initial}
        directions = []
        radius = abs(1.5 - speed)
        maximumRadius = radius + speed * max(step - 1, 0) * timestepSize
        if maximumRadius >= spacing / 2:
            raise ValueError("Radiation cohort timestep span exceeds its origin lookup bound")
        for photon in (() if routing else photons.values()):
            if any(not math.isfinite(value) for value in photon["position"]):
                continue
            key = tuple(math.floor(photon["position"][axis] / spacing) for axis in range(2))
            objectId = origins.get(key)
            if objectId is None:
                failures.append(f"{label}.step {step}: radiation left its emitter region")
                continue
            origin = initial[objectId]
            groups[objectId].append(photon)
            equal(origin["color"], photon["color"], f"{label}.step {step}.photon {photon['id']}.color")
            delta = [(photon["position"][axis] - origin["position"][axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for axis in range(2)]
            actualSpeed = math.hypot(*photon["velocity"])
            actualRadius = math.hypot(*delta)
            rounding = math.sqrt(2) * (step + 2) * max(world) * 2 ** -24
            if actualSpeed > speed + absoluteTolerance or actualRadius > maximumRadius + rounding + absoluteTolerance:
                failures.append(f"{label}.step {step}: radiation speed or displacement exceeds its bound")
            if step == 1:
                close(speed, actualSpeed, f"{label}.photon {photon['id']}.birthSpeed")
                close(radius, actualRadius, f"{label}.photon {photon['id']}.birthRadius", roundoff=rounding)
                close(0, delta[0] * photon["velocity"][1] - delta[1] * photon["velocity"][0], f"{label}.photon {photon['id']}.birthDirection")
                if sum(delta[axis] * photon["velocity"][axis] for axis in range(2)) < 0:
                    failures.append(f"{label}.photon {photon['id']}: radiation points toward its emitter")
                directions.append([value / speed for value in photon["velocity"]])
        events = 0
        credited = 0.0
        budgetRoundoff = 0.0
        for objectId, origin in initial.items():
            obj = objects[objectId]
            previous = previousObjects[objectId]
            path = f"{label}.step {step}.emitter {objectId}"
            equal((origin["age"] + step) % (2 ** 32), obj["age"], f"{path}.age")
            for axis in range(2):
                close(origin["position"][axis], obj["position"][axis], f"{path}.position[{axis}]", world[axis])
                close(0, obj["velocity"][axis], f"{path}.velocity[{axis}]")
            for pool in ("energy", "usableEnergy"):
                value = obj[pool]
                minimum = min(origin[pool], 1.0)
                if not math.isfinite(value) or value < minimum - absoluteTolerance or value > previous[pool] + absoluteTolerance:
                    failures.append(f"{path}.{pool}: invalid radiation debit or reservoir floor")
            total = origin["energy"] + origin["usableEnergy"]
            remaining = obj["energy"] + obj["usableEnergy"]
            if remaining < total - absoluteTolerance:
                events += 1
            if not routing:
                emitted = sum(photon["energy"] for photon in groups[objectId])
                if backflow:
                    donated = total - remaining
                    factor = budget["backflowFactors"][origin["color"]]
                    roundoff = sum(math.ldexp(1.0, math.frexp(origin[pool])[1] - FLOAT32_SIGNIFICAND_BITS - 1)
                                   for pool in ("energy", "usableEnergy") if origin[pool] > 0)
                    roundoff += math.ldexp(1.0, math.frexp(max(donated, 1.0))[1] - FLOAT32_SIGNIFICAND_BITS - 1)
                    reduced = donated * (1 - factor)
                    accepted = factor > 0 and abs(emitted - reduced) < abs(emitted - donated)
                    expectedEmission = reduced if accepted else donated
                    close(0, emitted - expectedEmission, f"{path}.wholeCreditConservation", roundoff=roundoff)
                    if accepted:
                        credited += donated * factor
                        budgetRoundoff += roundoff
                    if donated * factor > absoluteTolerance + roundoff:
                        if budget["backflowLimit"] <= budget["initialEnergy"] and accepted:
                            failures.append(f"{path}: accepted backflow into a full pool")
                        if budget["backflowLimit"] >= budget["initialEnergy"] + totalInitialEnergy and not accepted:
                            failures.append(f"{path}: rejected backflow with sufficient capacity")
                else:
                    close(total, remaining + emitted, f"{path}.conservation")
            if step == 1 and len(groups[objectId]) > 1:
                failures.append(f"{path}: emitted more than one particle in a timestep")
        if backflow:
            pool = capture[step]["externalEnergy"]
            if not math.isfinite(pool) or pool < budget["initialEnergy"] or pool > max(budget["initialEnergy"], budget["backflowLimit"]):
                failures.append(f"{label}.step {step}: backflow pool is outside its permitted range")
            poolRounding = math.ldexp(1.0, math.frexp(max(pool, 1.0))[1] - FLOAT32_SIGNIFICAND_BITS - 1)
            close(0, pool - budget["initialEnergy"] - credited, f"{label}.step {step}.externalEnergyConservation",
                  roundoff=budgetRoundoff + poolRounding)
        if routing:
            if step not in (0, 1):
                raise ValueError("Source routing cohorts require birth-timestep snapshots")
            donated = 0.0
            rounding = 0.0
            donatedByColor = [0.0] * 10
            roundingByColor = [0.0] * 10
            for objectId, origin in initial.items():
                color = origin["color"]
                for pool in ("energy", "usableEnergy"):
                    difference = origin[pool] - objects[objectId][pool]
                    donated += difference
                    donatedByColor[color] += difference
                    if difference > 0:
                        exponent = math.frexp(max(origin[pool], 1.0))[1]
                        allowance = math.ldexp(1.0, exponent - FLOAT32_SIGNIFICAND_BITS - 1)
                        rounding += allowance
                        roundingByColor[color] += allowance
                if objects[objectId]["energy"] + objects[objectId]["usableEnergy"] < origin["energy"] + origin["usableEnergy"]:
                    allowance = math.ldexp(1.0, math.frexp(max(origin["energy"] + origin["usableEnergy"], 1.0))[1] - FLOAT32_SIGNIFICAND_BITS - 1)
                    rounding += allowance
                    roundingByColor[color] += allowance
            close(0, math.fsum(photon["energy"] for photon in photons.values()) - donated, f"{label}.step {step}.routedEnergyConservation", roundoff=rounding)
            for photon in photons.values():
                if not isinstance(photon["color"], int) or not 0 <= photon["color"] < 10:
                    failures.append(f"{label}.step {step}: invalid routed particle color")
            for color in range(10):
                energy = math.fsum(photon["energy"] for photon in photons.values() if photon["color"] == color)
                close(0, energy - donatedByColor[color], f"{label}.step {step}.routedColor {color}.conservation", roundoff=roundingByColor[color])
        for pool in ("energy", "usableEnergy"):
            expected = 0.0
            variance = 0.0
            actual = sum(obj[pool] for obj in objects.values())
            for objectId, origin in initial.items():
                value = origin[pool]
                coefficient = coefficients[objectId][pool]
                factor = 1 - coefficient
                secondMoment = 1 - 2 * coefficient + 4 * coefficient ** 2 / (3 * probability)
                lower = value * (1 - 2 * coefficient / probability) ** step
                if value > 0 and (2 * coefficient >= probability or lower <= 1
                                  or (value > config["type2Threshold"][origin["color"]] and lower <= config["type2Threshold"][origin["color"]])):
                    raise ValueError("Radiation cohort can reach a cap or cross its type-two threshold")
                expected += value * factor ** step
                variance += value * value * max(0.0, secondMoment ** step - factor ** (2 * step))
            if abs(expected - actual) > 5 * math.sqrt(variance) + len(initial) * absoluteTolerance:
                failures.append(f"{label}.step {step}.{pool}: radiation energy distribution differs from the expected process")
        cumulative = 1 - (1 - probability) ** step
        deviation = math.sqrt(len(initial) * cumulative * (1 - cumulative))
        if abs(events - len(initial) * cumulative) > 5 * deviation + 1:
            failures.append(f"{label}.step {step}: radiation participation rate differs from the configured probability")
        if len(directions) >= 50:
            for axis in range(2):
                if abs(sum(direction[axis] for direction in directions) / len(directions)) > 5 / math.sqrt(2 * len(directions)):
                    failures.append(f"{label}: radiation angles are not consistent with uniform directions")
        rates[step] = events / len(initial)
        retiredIds.update(previousPhotonIds - photons.keys())
        previousPhotonIds = set(photons)
        previousObjects = objects
    return rates, len(initial)


def validateSourceSampling(capture, settings, world, close, failures, label, absoluteTolerance, inflow=False):
    sources = settings.get("sources", [])
    if not sources or len(sources) > 40 or set(capture) != {0, 1}:
        raise ValueError("Source cohorts require sources and birth-timestep snapshots")
    initial = indexed(capture[0]["objects"], "id")
    origins = {}
    if not inflow:
        coordinates = [sorted({obj["position"][axis] for obj in initial.values()}) for axis in range(2)]
        spacing = min(b - a for values in coordinates for a, b in zip(values, values[1:]))
        origins = {tuple(math.floor(obj["position"][axis] / spacing) for axis in range(2)): obj for obj in initial.values()}
    counts = [0] * (len(sources) + 1)
    samples = [[] for _ in sources]
    assigned = [[] for _ in sources]
    outsideCircles = [0] * len(sources)
    for photon in capture[1]["energies"]:
        if any(not math.isfinite(value) for value in photon["position"] + photon["velocity"]):
            continue
        selected = None
        selectedDelta = None
        for i, source in enumerate(sources):
            if not source["expectedActive"]:
                continue
            delta = [(photon["position"][axis] - source["position"][axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for axis in range(2)]
            if source["shape"] == 0:
                radius = max(1.0, source["radius"])
                inside = all(abs(value) <= radius + absoluteTolerance for value in delta)
                if inside and math.hypot(*delta) > radius + absoluteTolerance and not source["angleEnabled"]:
                    inside = abs(delta[0] * photon["velocity"][1] - delta[1] * photon["velocity"][0]) <= absoluteTolerance \
                        and sum(delta[axis] * photon["velocity"][axis] for axis in range(2)) >= 0
            elif source["shape"] == 1:
                inside = all(abs(delta[axis]) <= source["rect"][axis] / 2 + absoluteTolerance for axis in range(2))
            else:
                raise ValueError("Unknown source shape")
            if inside:
                if selected is not None:
                    raise ValueError("Source cohort sampling regions overlap")
                selected, selectedDelta = i, delta
        speed = math.hypot(*photon["velocity"])
        if selected is None:
            counts[-1] += 1
            if inflow:
                failures.append(f"{label}: inflow particle left every active source region")
                continue
            origin = origins.get(tuple(math.floor(photon["position"][axis] / spacing) for axis in range(2)))
            if origin is None:
                failures.append(f"{label}: unassigned radiation left all emitter regions")
                continue
            delta = [(photon["position"][axis] - origin["position"][axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for axis in range(2)]
            close(settings["radiation"]["velocityPerturbation"], speed, f"{label}.fallback.birthSpeed")
            close(abs(1.5 - speed), math.hypot(*delta), f"{label}.fallback.birthRadius")
            close(0, delta[0] * photon["velocity"][1] - delta[1] * photon["velocity"][0], f"{label}.fallback.direction")
            if sum(delta[axis] * photon["velocity"][axis] for axis in range(2)) < 0:
                failures.append(f"{label}: fallback radiation points inward")
            continue
        counts[selected] += 1
        source = sources[selected]
        delta = selectedDelta
        samples[selected].append((delta, speed))
        assigned[selected].append(photon)
        if speed < 0.5 - absoluteTolerance or speed > 1 + absoluteTolerance:
            failures.append(f"{label}.source {selected}: sampled speed is outside [0.5, 1]")
        if source["angleEnabled"]:
            angle = math.radians(source["angle"])
            direction = [math.sin(angle), -math.cos(angle)]
        elif source["shape"] == 0:
            direction = delta
        else:
            roundSize = min(source["rect"]) / 2
            core = [source["rect"][axis] / 2 - roundSize for axis in range(2)]
            direction = [delta[axis] - max(-core[axis], min(core[axis], delta[axis])) for axis in range(2)]
        if math.hypot(*direction) > 1e-4:
            close(0, direction[0] * photon["velocity"][1] - direction[1] * photon["velocity"][0], f"{label}.source {selected}.direction")
            if sum(direction[axis] * photon["velocity"][axis] for axis in range(2)) < 0:
                failures.append(f"{label}.source {selected}: sampled direction points inward")
        if source["shape"] == 0 and math.hypot(*delta) > max(1.0, source["radius"]) + absoluteTolerance:
            outsideCircles[selected] += 1
    total = sum(counts)
    if total == 0:
        if inflow:
            return assigned
        failures.append(f"{label}: source cohort produced no particles")
        return []
    probabilities = []
    remaining = 1.0
    for source in sources:
        probability = min(remaining, source["strength"]) if source["expectedActive"] else 0.0
        probabilities.append(probability)
        remaining -= probability
    probabilities.append(remaining)
    if not inflow:
        for i, (count, probability) in enumerate(zip(counts, probabilities)):
            deviation = math.sqrt(total * probability * (1 - probability))
            if abs(count - total * probability) > 5 * deviation + 1:
                failures.append(f"{label}.source selection {i}: count differs from unnormalized source weights")
    for i, group in enumerate(samples):
        count = len(group)
        if not count:
            continue
        source = sources[i]
        if abs(sum(sample[1] for sample in group) / count - 0.75) > 5 / math.sqrt(48 * count) + absoluteTolerance:
            failures.append(f"{label}.source {i}: speed distribution is not uniform")
        speedVariance = sum((sample[1] - 0.75) ** 2 for sample in group) / count
        if abs(speedVariance - 1 / 48) > 5 / math.sqrt(2880 * count) + absoluteTolerance:
            failures.append(f"{label}.source {i}: speed variance is not consistent with uniform sampling")
        for axis in range(2):
            mean = sum(sample[0][axis] for sample in group) / count
            second = sum(sample[0][axis] ** 2 for sample in group) / count
            if source["shape"] == 0:
                radius = max(1.0, source["radius"])
                expectedSecond = radius ** 2 / 4
                meanDeviation = radius / (2 * math.sqrt(count))
                secondDeviation = radius ** 2 / (4 * math.sqrt(count))
            else:
                width = source["rect"][axis]
                expectedSecond = width ** 2 / 12
                meanDeviation = width / math.sqrt(12 * count)
                secondDeviation = width ** 2 / math.sqrt(180 * count)
            if abs(mean) > 5 * meanDeviation + absoluteTolerance or abs(second - expectedSecond) > 5 * secondDeviation + absoluteTolerance:
                failures.append(f"{label}.source {i}: position distribution differs from the source shape")
        failureProbability = (1 - math.pi / 4) ** 10
        if outsideCircles[i] > count * failureProbability + 5 * math.sqrt(count * failureProbability * (1 - failureProbability)) + 1:
            failures.append(f"{label}.source {i}: circular rejection limit was exceeded too often")
    return assigned if inflow else [count / total for count in counts]


def validateInflow(capture, settings, world, close, equal, failures, label, absoluteTolerance):
    if set(capture) != {0, 1} or any(snapshot["objects"] for snapshot in capture.values()) or capture[0]["energies"]:
        raise ValueError("Inflow cohorts require empty initial scenes and birth-timestep snapshots")
    budget = settings["budget"]
    rates = budget["sourceInflowRates"]
    initial = budget["initialEnergy"]
    if len(rates) != 10 or any(not math.isfinite(rate) or rate < 0 for rate in rates) or not math.isfinite(initial) or initial < 0:
        raise ValueError("Inflow requires ten finite nonnegative rates and a finite nonnegative pool")
    sources = settings["sources"]
    minimum = float32(1e-4)
    totalRate = 0.0
    for rate in rates:
        totalRate = float32(totalRate + rate)
    requests = []
    for source in sources:
        if not math.isfinite(source["strength"]) or source["strength"] < 0:
            raise ValueError("Invalid inflow source strength")
        requested = [float32(rate * source["strength"]) for rate in rates]
        if any(not math.isfinite(value) for value in requested):
            raise ValueError("Inflow source request overflowed")
        requests.append([value if totalRate >= minimum and source["expectedActive"] and value >= minimum else 0.0 for value in requested])
    unlimited = initial == float.fromhex("0x1.fffffep+127")
    requestedTotal = math.fsum(value for row in requests for value in row)
    fullyFunded = unlimited or initial >= requestedTotal
    expectedPool = initial
    if not unlimited:
        for row in requests:
            for request in row:
                expectedPool = max(0.0, expectedPool - request)
    equal(initial, capture[0]["externalEnergy"], f"{label}.initialExternalEnergy")
    equal(float32(expectedPool), capture[1]["externalEnergy"], f"{label}.finalExternalEnergy")
    assigned = validateSourceSampling(capture, settings, world, close, failures, label, absoluteTolerance, inflow=True)
    divisionRoundoff = 0.0
    for sourceIndex, photons in enumerate(assigned):
        for photon in photons:
            if not isinstance(photon["color"], int) or not 0 <= photon["color"] < 10:
                failures.append(f"{label}: invalid inflow color")
        partial = False
        for color, request in enumerate(requests[sourceIndex]):
            group = [photon for photon in photons if photon["color"] == color]
            path = f"{label}.source {sourceIndex}.color {color}"
            energy = math.fsum(photon["energy"] for photon in group)
            roundoff = math.fsum(2 * float32HalfUlp(photon["energy"]) for photon in group)
            divisionRoundoff += roundoff
            if request == 0 or partial:
                if group:
                    failures.append(f"{path}: emitted without an eligible request or after a starved earlier color")
                continue
            if fullyFunded:
                count = max(1, min(1000, int(float32(request / 10))))
                equal(count, len(group), f"{path}.count")
                expectedEnergy = float32(request / count)
                for photon in group:
                    if abs(photon["energy"] - expectedEnergy) > 2 * float32HalfUlp(expectedEnergy):
                        failures.append(f"{path}: particle energy exceeds the one-ULP division bound")
                    equal(group[0]["energy"], photon["energy"], f"{path}.equalParticleEnergy")
            elif group:
                if energy > request + roundoff:
                    failures.append(f"{path}: grant exceeds its request")
                lowCount = max(1, min(1000, int(float32(max(0.0, energy - roundoff) / 10))))
                highCount = max(1, min(1000, int(float32((energy + roundoff) / 10))))
                if not lowCount <= len(group) <= highCount:
                    failures.append(f"{path}: particle count differs from the granted energy")
                for photon in group:
                    equal(group[0]["energy"], photon["energy"], f"{path}.equalParticleEnergy")
            partial = energy < request - roundoff - absoluteTolerance
    if not unlimited:
        emitted = math.fsum(photon["energy"] for photon in capture[1]["energies"])
        consumed = min(initial, requestedTotal)
        lostTinyGrants = min(consumed, len(sources) * 10 * minimum)
        close(0, emitted - consumed, f"{label}.inflowEnergyConservation", roundoff=divisionRoundoff + lostTinyGrants)
    return [len(group) for group in assigned]


def validateTransformations(capture, settings, world, close, equal, failures, label, absoluteTolerance):
    if 0 not in capture or 1 not in capture:
        raise ValueError("Transformation captures require the initial and birth snapshots")
    config = settings["transformation"]
    thresholds = config["thresholds"]
    friction = config["friction"]
    timestep = settings["timestepSize"]
    if len(thresholds) != 10 or any(not math.isfinite(value) or value < 0 for value in thresholds) \
            or not isinstance(config["enabled"], bool) or not math.isfinite(friction) or not 0 <= friction <= 1 \
            or not math.isfinite(timestep) or timestep <= 0 or any(size < 1 or size != int(size) for size in world):
        raise ValueError("Invalid transformation threshold, friction, or timestep settings")
    initialObjects = indexed(capture[0]["objects"], "id")
    initialEnergies = indexed(capture[0]["energies"], "id")
    if not initialEnergies:
        raise ValueError("Transformation scenes require initial energy particles")
    eligible = {particleId: energy for particleId, energy in initialEnergies.items()
                if config["enabled"] and energy["energy"] >= thresholds[energy["color"]]}
    remaining = initialEnergies.keys() - eligible.keys()
    birthOrigins = {}
    for particleId, energy in eligible.items():
        position = [(energy["position"][axis] + energy["velocity"][axis] * timestep) % world[axis] for axis in range(2)]
        key = tuple(math.floor(value) for value in position)
        birthOrigins.setdefault(key, []).append((particleId, position))
    parents = {}
    birthStiffness = {}
    matched = set()
    initialTotal = math.fsum(energy["energy"] for energy in initialEnergies.values()) \
        + math.fsum(obj["energy"] + obj["usableEnergy"] for obj in initialObjects.values())
    for step in sorted(capture):
        if step == 0:
            continue
        objects = indexed(capture[step]["objects"], "id")
        energies = indexed(capture[step]["energies"], "id")
        new = objects.keys() - initialObjects.keys()
        equal(remaining, set(energies), f"{label}.step {step}.remainingEnergyIds")
        equal(len(eligible), len(new), f"{label}.step {step}.convertedCount")
        for energyId in remaining & energies.keys():
            energy = energies[energyId]
            origin = initialEnergies[energyId]
            equal(origin["color"], energy["color"], f"{label}.energy {energyId}.color")
            close(origin["energy"], energy["energy"], f"{label}.energy {energyId}.energy")
            for axis in range(2):
                close(origin["velocity"][axis], energy["velocity"][axis], f"{label}.energy {energyId}.velocity[{axis}]")
                expected = origin["position"][axis] + origin["velocity"][axis] * step * timestep
                close(expected, energy["position"][axis], f"{label}.energy {energyId}.position[{axis}]", world[axis])
        if step == 1:
            for objectId in new:
                obj = objects[objectId]
                if objectId in initialEnergies:
                    failures.append(f"{label}: conversion reused an energy particle ID")
                if len(obj["position"]) != 2 or any(not math.isfinite(value) for value in obj["position"]):
                    raise ValueError("Invalid transformed object position")
                key = [math.floor(value) for value in obj["position"]]
                candidates = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        cell = ((key[0] + dx) % int(world[0]), (key[1] + dy) % int(world[1]))
                        for particleId, position in birthOrigins.get(cell, []):
                            distance = math.hypot(*[(obj["position"][axis] - position[axis] + world[axis] / 2) % world[axis] - world[axis] / 2
                                                    for axis in range(2)])
                            if particleId not in matched and distance < 0.01:
                                candidates.append(particleId)
                if len(candidates) != 1:
                    failures.append(f"{label}.object {objectId}: conversion has no unique moved parent")
                    continue
                parents[objectId] = candidates[0]
                matched.add(candidates[0])
                birthStiffness[objectId] = obj["stiffness"]
            equal(set(eligible), matched, f"{label}.convertedParentIds")
            if len(birthStiffness) >= 256:
                count = len(birthStiffness)
                values = list(birthStiffness.values())
                if abs(math.fsum(values) / count - 0.5) > 5 / math.sqrt(12 * count) \
                        or abs(math.fsum(value * value for value in values) / count - 1 / 3) > 5 * math.sqrt(4 / (45 * count)):
                    failures.append(f"{label}: free-cell stiffness does not match uniform sampling")
        else:
            equal(set(parents), new, f"{label}.step {step}.stableNewObjectIds")
        for objectId in new & parents.keys():
            obj = objects[objectId]
            origin = eligible[parents[objectId]]
            path = f"{label}.step {step}.freeCell {objectId}"
            equal(2, obj["type"], f"{path}.type")
            equal(False, obj["static"], f"{path}.static")
            equal(origin["color"], obj["color"], f"{path}.color")
            equal([], obj["connections"], f"{path}.connections")
            equal(step - 1, obj["age"], f"{path}.age")
            close(origin["energy"], obj["energy"], f"{path}.energy")
            close(0, obj["usableEnergy"], f"{path}.usableEnergy")
            equal(birthStiffness[objectId], obj["stiffness"], f"{path}.stiffness")
            if not math.isfinite(obj["stiffness"]) or not 0 <= obj["stiffness"] <= 1:
                failures.append(f"{path}: invalid initial stiffness")
            factor = (1 - friction) ** (step - 1)
            distanceFactor = step if friction == 0 else 1 + (1 - factor) / friction
            for axis in range(2):
                close(origin["velocity"][axis] * factor, obj["velocity"][axis], f"{path}.velocity[{axis}]")
                expected = origin["position"][axis] + origin["velocity"][axis] * timestep * distanceFactor
                residual = (obj["position"][axis] - expected + world[axis] / 2) % world[axis] - world[axis] / 2
                close(0, residual, f"{path}.position[{axis}]", roundoff=step * 2 * float32HalfUlp(world[axis]))
        total = math.fsum(energy["energy"] for energy in energies.values()) \
            + math.fsum(obj["energy"] + obj["usableEnergy"] for obj in objects.values())
        close(initialTotal, total, f"{label}.step {step}.totalStoredEnergy")
    return len(eligible)


def validateColorAging(capture, settings, world, equal, failures, label):
    config = settings["aging"]
    timestep = settings["timestepSize"]
    if 0 not in capture or not math.isfinite(timestep) or timestep <= 0 or not isinstance(config["enabled"], bool):
        raise ValueError("Color aging requires initial state, a valid toggle, and a positive timestep")

    def validateRules(rules):
        if len(rules) != 10 or any(not isinstance(rule["duration"], int) or not isinstance(rule["targetColor"], int)
                                  or not 0 <= rule["targetColor"] < 10 for rule in rules):
            raise ValueError("Color aging requires ten valid duration/target rules")

    validateRules(config["rules"])
    for layer in config["layers"]:
        validateRules(layer["rules"])
        if layer["shape"] not in (0, 1) or not 0 <= layer["opacity"] <= 1 or layer["radius"] < 0 or layer["fadeout"] < 0:
            raise ValueError("Invalid aging layer geometry")
    initial = indexed(capture[0]["objects"], "id")
    if not initial:
        raise ValueError("Color aging requires initial objects")
    state = {objectId: [obj["color"], obj["age"] & 0xffffffff] for objectId, obj in initial.items()}
    transitions = 0
    for step in range(max(capture) + 1):
        if step > 0:
            for objectId, origin in initial.items():
                if origin["static"] or origin["type"] not in (2, 3):
                    continue
                color, age = state[objectId]
                age = (age + 1) & 0xffffffff
                if config["enabled"]:
                    rule = config["rules"][color]
                    position = [(origin["position"][axis] + origin["velocity"][axis] * timestep * step) % world[axis] for axis in range(2)]
                    for layer in config["layers"]:
                        if not layer["enabled"]:
                            continue
                        center = [layer["position"][axis] + (layer["velocity"][axis] if abs(layer["velocity"][axis]) > 1e-4 else 0)
                                  * timestep * (step - 1) for axis in range(2)]
                        delta = [(center[axis] - position[axis] + world[axis] / 2) % world[axis] - world[axis] / 2 for axis in range(2)]
                        distance = math.hypot(*[max(0.0, abs(delta[axis]) - layer["rect"][axis] / 2) for axis in range(2)]) \
                            if layer["shape"] == 1 else max(0.0, math.hypot(*delta) - layer["radius"])
                        weight = min(1.0, 1 - layer["opacity"] + distance / (layer["fadeout"] + 1))
                        if weight < 1e-4:
                            rule = layer["rules"][color]
                            break
                    if rule["duration"] > 0 and age > rule["duration"]:
                        color, age = rule["targetColor"], 0
                        transitions += 1
                state[objectId] = [color, age]
        if step in capture:
            objects = indexed(capture[step]["objects"], "id")
            equal(set(initial), set(objects), f"{label}.step {step}.agingObjectIds")
            for objectId in initial.keys() & objects.keys():
                color, age = state[objectId]
                equal(color, objects[objectId]["color"], f"{label}.step {step}.object {objectId}.agingColor")
                signedAge = age if age < 0x80000000 else age - 0x100000000
                equal(signedAge, objects[objectId]["age"], f"{label}.step {step}.object {objectId}.agingAge")
    return transitions


def validateDigestorConversion(capture, settings, close, failures, label):
    functions = settings["cellFunctions"]
    if functions["interval"] != 6 or len(functions["conversionRates"]) != 10:
        raise ValueError("Unsupported digestor conversion settings")
    if any(not math.isfinite(rate) or rate < 0 for rate in functions["conversionRates"]):
        raise ValueError("Invalid digestor conversion rate")
    digestors = indexed(functions["digestors"], "id")
    if any(not math.isfinite(digestor["conductivity"]) or not 0 <= digestor["conductivity"] <= 1 for digestor in digestors.values()):
        raise ValueError("Invalid digestor conductivity")
    initial = indexed(capture[0]["objects"], "id")
    if any(obj["connections"] for obj in initial.values()) or not digestors.keys() <= initial.keys():
        raise ValueError("Isolated digestor model requires unconnected objects with known digestors")
    states = {objectId: {"state": obj["cell"]["state"], "activation": obj["cell"]["activationTime"],
                          "raw": obj["energy"], "usable": obj["usableEnergy"]} for objectId, obj in initial.items()}
    completed = 0
    for step in sorted(capture):
        while completed < step:
            timestep = capture[0]["timestep"] + completed
            for objectId, obj in initial.items():
                state = states[objectId]
                if not obj["static"] and state["state"] == 0 and state["activation"] > 0:
                    state["activation"] -= 1
                if obj["static"] or state["state"] == 2:
                    state["state"] = 0
                if objectId in digestors and state["state"] not in (1, 2) and state["activation"] == 0 and timestep % 6 == 0:
                    conductivity = digestors[objectId]["conductivity"]
                    rate = functions["conversionRates"][obj["color"]]
                    limit = float32(float32(float32(1.0 - conductivity) * rate) * 6)
                    converted = min(state["raw"], limit)
                    state["raw"] = float32(state["raw"] - converted)
                    state["usable"] = float32(state["usable"] + converted)
            completed += 1
        actual = indexed(capture[step]["objects"], "id")
        if actual.keys() != initial.keys():
            failures.append(f"{label}.step {step}: isolated digestor IDs changed")
            continue
        for objectId, state in states.items():
            close(state["raw"], actual[objectId]["energy"], f"{label}.step {step}.object {objectId}.digestor raw energy")
            close(state["usable"], actual[objectId]["usableEnergy"], f"{label}.step {step}.object {objectId}.digestor usable energy")


def validateMuscleState(state, path):
    mode = state.get("mode") if isinstance(state, dict) else None
    if type(mode) is not int or not 0 <= mode < 6:
        raise ValueError(f"{path}: invalid muscle mode")
    fields = {"mode", "lastMovement"}
    if mode < 5:
        fields.update(("maxDeviation", "ratio", "initial"))
    if mode in (0, 3):
        fields.add("forward")
    if mode in (1, 4):
        fields.add("lastDelta")
    if mode in (3, 4):
        fields.add("lastActualDistance")
    if set(state) != fields:
        raise ValueError(f"{path}: incomplete or unexpected muscle state fields")
    if "forward" in state and type(state["forward"]) is not bool:
        raise ValueError(f"{path}: muscle direction must be boolean")
    if not isinstance(state["lastMovement"], list) or len(state["lastMovement"]) != 2:
        raise ValueError(f"{path}: muscle movement must have two coordinates")
    numbers = list(state["lastMovement"])
    numbers.extend(value for key, value in state.items() if key not in ("mode", "forward", "lastMovement") and value is not None)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers):
        raise ValueError(f"{path}: nonfinite or invalid muscle state")
    if any(value is None for key, value in state.items() if key != "initial"):
        raise ValueError(f"{path}: only the muscle reference value may be unset")


def compare(reference, candidate, absTol=1e-4, relTol=1e-5):
    if reference["schemaVersion"] != 1 or candidate["schemaVersion"] != 1:
        raise ValueError("Unsupported reference schema version")
    if absTol < 0 or relTol < 0 or not math.isfinite(absTol + relTol):
        raise ValueError("Tolerances must be finite and nonnegative")
    expectedCases = indexed(reference["cases"], "name")
    actualCases = indexed(candidate["cases"], "name")
    if not expectedCases or expectedCases.keys() != actualCases.keys():
        raise ValueError("Reference case names differ or are empty")
    reports = []

    for name, expected in expectedCases.items():
        actual = actualCases[name]
        failures = []
        maximumError = 0.0
        worstPath = None
        sensorStatistics = None
        costStatistics = None
        concurrentStatistics = None
        injectionStatistics = None
        injectionCostStatistics = None
        cellDecayStatistics = None
        detonatorStatistics = None
        genomeStatistics = None
        trajectorySeparation = {"position": 0.0, "velocity": 0.0}

        def equal(left, right, path):
            if left != right:
                failures.append(f"{path}: expected {left!r}, got {right!r}")

        def close(left, right, path, period=None, roundoff=0.0):
            nonlocal maximumError, worstPath
            if not math.isfinite(left) or not math.isfinite(right):
                failures.append(f"{path}: nonfinite value")
                return
            error = abs(left - right)
            if period is not None:
                error = abs((left - right + period / 2) % period - period / 2)
            if error > maximumError:
                maximumError, worstPath = error, path
            if error > absTol + relTol * max(abs(left), abs(right)) + roundoff:
                failures.append(f"{path}: expected {left:.9g}, got {right:.9g}, error {error:.3g}")

        equal(expected["deterministic"], actual["deterministic"], "deterministic")
        equal(expected["worldSize"], actual["worldSize"], "worldSize")
        equal(expected.get("timestepSize"), actual.get("timestepSize"), "timestepSize")
        equal(expected.get("particleSplitEnergy"), actual.get("particleSplitEnergy"), "particleSplitEnergy")
        equal(expected.get("radiationVelocityPerturbation"), actual.get("radiationVelocityPerturbation"), "radiationVelocityPerturbation")
        equal(expected.get("radiation"), actual.get("radiation"), "radiation settings")
        equal(expected.get("sources"), actual.get("sources"), "source settings")
        equal(expected.get("budget"), actual.get("budget"), "budget settings")
        equal(expected.get("transformation"), actual.get("transformation"), "transformation settings")
        equal(expected.get("aging"), actual.get("aging"), "aging settings")
        equal(expected.get("cellFunctions"), actual.get("cellFunctions"), "cell function settings")
        world = expected["worldSize"]
        if len(world) != 2 or any(not math.isfinite(v) or v <= 0 for v in world):
            raise ValueError(f"{name}: invalid world size")
        invariantOnly = not expected["deterministic"] and name in ("inner_friction", "fusion_inner_friction")
        rigidInvariant = not expected["deterministic"] and name == "rigidity_branching"
        forceDecay = not expected["deterministic"] and name == "force_decay_cohort"
        energyMerging = not expected["deterministic"] and name in (
            "energy_merge_stationary", "energy_merge_moving", "energy_merge_periodic", "energy_merge_cohort")
        geometryPhysics = name in DENSE_GEOMETRY_CASES
        rollbackEmission = name == "constructor_geometry_failed_pair"
        constructorBirth = (expected["deterministic"] and name in BIRTH_CASES) or name in GENOME_CASES
        objectRemoval = expected["deterministic"] and name in OBJECT_REMOVAL_CASES
        stochasticDecay = not expected["deterministic"] and name in DECAY_COHORTS
        concurrentDetonators = not expected["deterministic"] and name in CONCURRENT_DETONATORS
        energyAbsorption = expected["deterministic"] and name.startswith("energy_absorption_")
        energySplitting = not expected["deterministic"] and name in ("energy_split_cohort", "energy_split_color_cohort")
        sourceRouting = not expected["deterministic"] and name in (
            "source_circular_cohort", "source_rectangular_cohort", "source_fixed_angle_cohort", "source_weighted_fallback_cohort", "source_disabled_cohort")
        backflow = not expected["deterministic"] and name in (
            "backflow_color_cohort", "backflow_full_cohort", "backflow_capped_cohort", "backflow_blocked_cohort")
        sourceInflow = not expected["deterministic"] and name in (
            "inflow_finite_cohort", "inflow_unlimited_cohort", "inflow_starved_cohort", "inflow_disabled_cohort", "inflow_tiny_grant_cohort",
            "inflow_request_cutoff_cohort", "inflow_total_cutoff_cohort", "inflow_zero_weight_cohort", "inflow_motion_cohort", "inflow_double_budget_cohort")
        transformation = not expected["deterministic"] and name in (
            "transformation_free_cohort", "transformation_color_cohort", "transformation_disabled_cohort", "transformation_periodic_single",
            "transformation_below_single", "transformation_existing_graph")
        colorAging = expected["deterministic"] and name.startswith("aging_")
        isolatedDigestor = name in ("digestor_color_conversion", "digestor_activation_timing", "digestor_static_and_dying", "neural_telemetry_and_digestor_order")
        cellEnergyFlowInvariant = not expected["deterministic"] and name == "cell_energy_flow_cohort"
        communicationTie = not expected["deterministic"] and name == "communication_tied_senders"
        sensorSampling = not expected["deterministic"] and name in SENSOR_SAMPLING_CASES
        attackerCost = not expected["deterministic"] and name in COST_PROFILES
        concurrentAttack = not expected["deterministic"] and name in CONCURRENT_PROFILES
        concurrentInjection = not expected["deterministic"] and name in CONCURRENT_INJECTOR_PROFILES
        injectorCost = not expected["deterministic"] and name in INJECTOR_COST_PROFILES
        radiation = sourceRouting or backflow or (not expected["deterministic"] and name in ("radiation_free_cohort", "radiation_cell_cohort", "radiation_layer_cohort"))
        if not expected["deterministic"] and not (invariantOnly or forceDecay or rigidInvariant or energyMerging or energySplitting or radiation or sourceInflow or transformation or cellEnergyFlowInvariant or communicationTie or sensorSampling or attackerCost or concurrentAttack or concurrentInjection or injectorCost or stochasticDecay or concurrentDetonators or name in STOCHASTIC_GENOME_CASES):
            raise ValueError(f"No invariant comparison defined for {name}")
        if name in GENOME_CASES:
            expected, firstMutation = normalizeGenomeMutation(expected, failures, "reference")
            actual, secondMutation = normalizeGenomeMutation(actual, failures, "candidate")
            genomeStatistics = compareGenomeMutationSamples(firstMutation, secondMutation, failures)
        if rollbackEmission:
            validateConstructorBirths(expected, failures, "reference")
            validateConstructorBirths(actual, failures, "candidate")
            expected = normalizeRollbackEnergy(expected)
            actual = normalizeRollbackEnergy(actual)
        if concurrentInjection:
            validateInjectorMetadata(expected, indexed(expected["snapshots"], "step"))
            validateInjectorMetadata(actual, indexed(actual["snapshots"], "step"))
            expected, firstStatistics = normalizeConcurrentInjections(expected, failures, "reference")
            actual, secondStatistics = normalizeConcurrentInjections(actual, failures, "candidate")
            injectionStatistics = {"reference": firstStatistics, "candidate": secondStatistics}
        if injectorCost:
            validateInjectorMetadata(expected, indexed(expected["snapshots"], "step"))
            validateInjectorMetadata(actual, indexed(actual["snapshots"], "step"))
            expected, firstSamples, firstStatistics = normalizeInjectorCosts(expected, failures, "reference")
            actual, secondSamples, secondStatistics = normalizeInjectorCosts(actual, failures, "candidate")
            injectionCostStatistics = {"reference": firstStatistics, "candidate": secondStatistics,
                                       "velocity": compareCostDistributions(firstSamples, secondSamples, failures)}
        if concurrentDetonators:
            expected, firstDetonators = normalizeConcurrentDetonators(expected, failures, "reference")
            actual, secondDetonators = normalizeConcurrentDetonators(actual, failures, "candidate")
            compareDetonatorChains(firstDetonators, secondDetonators, failures)
            detonatorStatistics = {"reference": firstDetonators, "candidate": secondDetonators}
        expectedSnapshots = indexed(expected["snapshots"], "step")
        actualSnapshots = indexed(actual["snapshots"], "step")
        if not expectedSnapshots or expectedSnapshots.keys() != actualSnapshots.keys():
            raise ValueError(f"{name}: snapshot steps differ or are empty")
        if 0 not in expectedSnapshots:
            raise ValueError(f"{name}: missing initial snapshot")
        if name.startswith("injector_"):
            validateInjectorMetadata(expected, expectedSnapshots)
            validateInjectorMetadata(actual, actualSnapshots)
        if name in RECONNECTOR_CASES:
            validateReconnectors(expected, failures, "reference")
            validateReconnectors(actual, failures, "candidate")
        if constructorBirth and name not in GENOME_CASES:
            validateConstructorBirths(expected, failures, "reference")
            validateConstructorBirths(actual, failures, "candidate")
        if name in CONSTRUCTOR_CASES:
            validateConstructorPreparation(expected, failures, "reference")
            validateConstructorPreparation(actual, failures, "candidate")
        if objectRemoval:
            validateObjectRemoval(expected, failures, "reference")
            validateObjectRemoval(actual, failures, "candidate")
        if stochasticDecay:
            firstDecay = validateDecayCohort(expected, failures, "reference")
            secondDecay = validateDecayCohort(actual, failures, "candidate")
            compareDecayCohorts(firstDecay, secondDecay, failures)
            cellDecayStatistics = {"reference": firstDecay, "candidate": secondDecay}
        if name in DETONATOR_CASES:
            validateDetonators(expected, failures, "reference")
            validateDetonators(actual, failures, "candidate")
        initialIds = indexed(expectedSnapshots[0]["objects"], "id").keys()
        initialEnergyIds = indexed(expectedSnapshots[0].get("energies", []), "id").keys()
        if not initialIds and not initialEnergyIds and not expected.get("sources"):
            raise ValueError(f"{name}: empty scene")
        for step, snapshot in expectedSnapshots.items():
            other = actualSnapshots[step]
            equal(snapshot["timestep"], other["timestep"], f"step {step}.timestep")
            equal("creatures" in snapshot, "creatures" in other, f"step {step}.creatures field")
            creatures = indexed(snapshot.get("creatures", []), "id")
            otherCreatures = indexed(other.get("creatures", []), "id")
            if not stochasticDecay or step == 0:
                equal(set(creatures), set(otherCreatures), f"step {step}.creatureIds")
            for creatureId in creatures.keys() & otherCreatures.keys():
                if not stochasticDecay or step == 0:
                    equal(creatures[creatureId], otherCreatures[creatureId], f"step {step}.creature {creatureId}")
            equal("genomes" in snapshot, "genomes" in other, f"step {step}.genomes field")
            genomes = indexed(snapshot.get("genomes", []), "id")
            otherGenomes = indexed(other.get("genomes", []), "id")
            equal(set(genomes), set(otherGenomes), f"step {step}.genomeIds")
            for genomeId in genomes.keys() & otherGenomes.keys():
                equal(genomes[genomeId], otherGenomes[genomeId], f"step {step}.genome {genomeId}")
            equal("externalEnergy" in snapshot, "externalEnergy" in other, f"step {step}.externalEnergy field")
            if "budget" in expected:
                for label, state in (("reference", snapshot), ("candidate", other)):
                    if "externalEnergy" not in state or not math.isfinite(state["externalEnergy"]) or state["externalEnergy"] < 0:
                        raise ValueError(f"{name}: {label} is missing a valid external-energy pool")
                if (not backflow and not concurrentInjection and not stochasticDecay) or step == 0:
                    close(snapshot["externalEnergy"], other["externalEnergy"], f"step {step}.externalEnergy")
            equal("sourcePositions" in snapshot, "sourcePositions" in other, f"step {step}.sourcePositions field")
            sourcePositions = snapshot.get("sourcePositions", [])
            otherSourcePositions = other.get("sourcePositions", [])
            sourceSettings = expected.get("sources", [])
            if len(sourcePositions) != len(sourceSettings) or len(otherSourcePositions) != len(sourceSettings):
                raise ValueError("Source position count differs from the source settings")
            for i, source in enumerate(sourceSettings):
                for axis in range(2):
                    expectedPosition = source["position"][axis] + (source["velocity"][axis] if abs(source["velocity"][axis]) > 1e-4 else 0) * step * expected["timestepSize"]
                    close(expectedPosition, sourcePositions[i][axis], f"reference.step {step}.source {i}.position[{axis}]", world[axis])
                    close(sourcePositions[i][axis], otherSourcePositions[i][axis], f"step {step}.source {i}.position[{axis}]", world[axis])
            equal("energies" in snapshot, "energies" in other, f"step {step}.energies field")
            energies = indexed(snapshot.get("energies", []), "id")
            otherEnergies = indexed(other.get("energies", []), "id")
            if (energyMerging or energySplitting or radiation or sourceInflow or transformation or attackerCost or injectorCost or stochasticDecay) and step != 0:
                for label, collection in (("reference", energies), ("candidate", otherEnergies)):
                    for energyId, energy in collection.items():
                        if not math.isfinite(energy["energy"]) or energy["energy"] <= 0:
                            failures.append(f"{label}.step {step}.energy {energyId}: invalid dynamic energy")
                        for key in ("position", "velocity"):
                            if len(energy[key]) != 2:
                                raise ValueError(f"{name}: {label}.step {step}.energy {energyId}.{key} must have two coordinates")
                            if any(not math.isfinite(value) for value in energy[key]):
                                failures.append(f"{label}.step {step}.energy {energyId}.{key}: invalid vector")
            elif (objectRemoval or rollbackEmission) and energies.keys() != otherEnergies.keys():
                failures.append(f"step {step}: death energy particle IDs differ")
            elif (not energyAbsorption and not objectRemoval and not rollbackEmission and (energies.keys() != initialEnergyIds or otherEnergies.keys() != initialEnergyIds)) \
                    or (energyAbsorption and (not energies.keys() <= initialEnergyIds or energies.keys() != otherEnergies.keys())):
                failures.append(f"step {step}: energy particle IDs differ")
            else:
                for energyId, energy in energies.items():
                    otherEnergy = otherEnergies[energyId]
                    path = f"step {step}.energy {energyId}"
                    equal(energy["color"], otherEnergy["color"], f"{path}.color")
                    close(energy["energy"], otherEnergy["energy"], f"{path}.energy")
                    for key in ("position", "velocity"):
                        if len(energy[key]) != 2 or len(otherEnergy[key]) != 2:
                            raise ValueError(f"{name}: {path}.{key} must have two coordinates")
                        for axis in range(2):
                            close(energy[key][axis], otherEnergy[key][axis], f"{path}.{key}[{axis}]", world[axis] if key == "position" else None)
            objects = indexed(snapshot["objects"], "id")
            otherObjects = indexed(other["objects"], "id")
            if (objectRemoval and (objects.keys() != otherObjects.keys() or not objects.keys() <= initialIds)) \
                    or (stochasticDecay and (not objects.keys() <= initialIds or not otherObjects.keys() <= initialIds)) \
                    or (not constructorBirth and not objectRemoval and not stochasticDecay and not transformation and (objects.keys() != initialIds or otherObjects.keys() != initialIds)) \
                    or (transformation and (not initialIds <= objects.keys() or not initialIds <= otherObjects.keys())):
                failures.append(f"step {step}: object IDs differ")
                continue
            if constructorBirth and objects.keys() != otherObjects.keys():
                failures.append(f"step {step}: constructor newborn IDs differ")
                continue
            expectedMuscles = set(range(1, 13)) if name == "muscle_state_roundtrip" else (
                {2} if name in {f"muscle_head_reference_{mode}_{span}" for mode in range(4) for span in ("original", "complement")} else None)
            if expectedMuscles is not None:
                for objectSet in (objects, otherObjects):
                    if {objectId for objectId, obj in objectSet.items() if "muscle" in obj} != expectedMuscles:
                        raise ValueError(f"{name}: step {step} has missing muscle state")
            comparedIds = initialIds & objects.keys() & otherObjects.keys() if stochasticDecay else initialIds & objects.keys() if objectRemoval else initialIds
            if constructorBirth:
                comparedIds = objects.keys()
            for objectId in comparedIds:
                obj = objects[objectId]
                otherObj = otherObjects[objectId]
                path = f"step {step}.object {objectId}"
                sampledSensorOutput = sensorSampling and step != 0 and not SENSOR_SAMPLING_CASES[name][1] and "sensor" in obj
                concurrentActor = concurrentAttack and step != 0 and "attacker" in obj
                concurrentVictim = concurrentAttack and step != 0 and objectId == (259 if CONCURRENT_PROFILES[name] else 258)
                for key in ("type", "color", "static"):
                    equal(obj[key], otherObj[key], f"{path}.{key}")
                equal("cell" in obj, "cell" in otherObj, f"{path}.cell field")
                if "cell" in obj and "cell" in otherObj:
                    equal(set(obj["cell"]), set(otherObj["cell"]), f"{path}.cell fields")
                    for key in ("state", "activationTime", "lastUpdate", "headUpdateId", "headCell", "creatureId"):
                        equal(obj["cell"][key], otherObj["cell"][key], f"{path}.cell.{key}")
                    firstAngle = obj["cell"]["frontAngle"]
                    secondAngle = otherObj["cell"]["frontAngle"]
                    if firstAngle is None or secondAngle is None:
                        equal(firstAngle, secondAngle, f"{path}.cell.frontAngle")
                    else:
                        close(firstAngle, secondAngle, f"{path}.cell.frontAngle", 360)
                if constructorBirth:
                    equal(obj.get("birth"), otherObj.get("birth"), f"{path}.birth metadata")
                equal("stiffness" in obj, "stiffness" in otherObj, f"{path}.stiffness field")
                equal("construction" in obj, "construction" in otherObj, f"{path}.construction field")
                for label, state in (("reference", obj), ("candidate", otherObj)):
                    if "construction" in state:
                        validateConstructionMetadata(state, f"{label}.{path}")
                if "construction" in obj and "construction" in otherObj:
                    equal(obj["construction"], otherObj["construction"], f"{path}.construction")
                equal("reconnector" in obj, "reconnector" in otherObj, f"{path}.reconnector field")
                for label, state in (("reference", obj), ("candidate", otherObj)):
                    if "reconnector" in state:
                        validateReconnectorMetadata(state, f"{label}.{path}")
                if "reconnector" in obj and "reconnector" in otherObj:
                    equal(obj["reconnector"], otherObj["reconnector"], f"{path}.reconnector")
                equal("detonator" in obj, "detonator" in otherObj, f"{path}.detonator field")
                for label, state in (("reference", obj), ("candidate", otherObj)):
                    if "detonator" in state:
                        validateDetonatorMetadata(state, f"{label}.{path}")
                if "detonator" in obj and "detonator" in otherObj:
                    equal(obj["detonator"], otherObj["detonator"], f"{path}.detonator")
                equal("generator" in obj, "generator" in otherObj, f"{path}.generator field")
                for key in ("attacker", "defender", "injector", "constructor"):
                    equal(key in obj, key in otherObj, f"{path}.{key} field")
                    if key in obj and key in otherObj:
                        if concurrentInjection and step != 0 and key == "constructor":
                            equal({field: value for field, value in obj[key].items() if field != "geneIndex"},
                                  {field: value for field, value in otherObj[key].items() if field != "geneIndex"}, f"{path}.constructor progress")
                        else:
                            equal(obj[key], otherObj[key], f"{path}.{key} settings")
                for source in (obj, otherObj):
                    if "muscle" in source:
                        validateMuscleState(source["muscle"], f"{path}.muscle")
                equal("muscle" in obj, "muscle" in otherObj, f"{path}.muscle field")
                if "muscle" in obj and "muscle" in otherObj:
                    firstMuscle, secondMuscle = obj["muscle"], otherObj["muscle"]
                    equal(firstMuscle["mode"], secondMuscle["mode"], f"{path}.muscle.mode")
                    if firstMuscle["mode"] == secondMuscle["mode"]:
                        for field, value in firstMuscle.items():
                            otherValue = secondMuscle[field]
                            if field in ("mode", "forward") or value is None or otherValue is None:
                                equal(value, otherValue, f"{path}.muscle.{field}")
                            elif field == "lastMovement":
                                for axis in range(2):
                                    close(value[axis], otherValue[axis], f"{path}.muscle.lastMovement[{axis}]")
                            else:
                                close(value, otherValue, f"{path}.muscle.{field}")
                equal(obj.get("void"), otherObj.get("void"), f"{path}.void marker")
                equal("reservedEnergy" in obj, "reservedEnergy" in otherObj, f"{path}.reserved energy field")
                if "reservedEnergy" in obj and "reservedEnergy" in otherObj:
                    close(obj["reservedEnergy"], otherObj["reservedEnergy"], f"{path}.constructor reserved energy")
                equal("sensor" in obj, "sensor" in otherObj, f"{path}.sensor field")
                if "sensor" in obj and "sensor" in otherObj:
                    firstSensor, secondSensor = obj["sensor"], otherObj["sensor"]
                    equal({key: value for key, value in firstSensor.items() if key != "lastMatch"},
                          {key: value for key, value in secondSensor.items() if key != "lastMatch"}, f"{path}.sensor settings")
                    firstMatch, secondMatch = firstSensor["lastMatch"], secondSensor["lastMatch"]
                    if firstMatch is None or secondMatch is None:
                        equal(firstMatch, secondMatch, f"{path}.sensor last match")
                    else:
                        equal(firstMatch["creatureIdPart"], secondMatch["creatureIdPart"], f"{path}.sensor matched creature")
                        equal(len(firstMatch["position"]), 2, f"{path}.sensor reference match position dimensions")
                        equal(len(secondMatch["position"]), 2, f"{path}.sensor candidate match position dimensions")
                        if not sampledSensorOutput:
                            for axis in range(min(2, len(firstMatch["position"]), len(secondMatch["position"]))):
                                close(firstMatch["position"][axis], secondMatch["position"][axis],
                                      f"{path}.sensor match position {axis}", world[axis])
                equal("communicator" in obj, "communicator" in otherObj, f"{path}.communicator field")
                if "communicator" in obj and "communicator" in otherObj:
                    equal(obj["communicator"], otherObj["communicator"], f"{path}.communicator settings")
                equal("depot" in obj, "depot" in otherObj, f"{path}.depot field")
                if "depot" in obj and "depot" in otherObj:
                    equal(obj["depot"]["limit"], otherObj["depot"]["limit"], f"{path}.depot limit")
                    close(obj["depot"]["stored"], otherObj["depot"]["stored"], f"{path}.depot stored energy")
                if "generator" in obj and "generator" in otherObj:
                    equal(obj["generator"], otherObj["generator"], f"{path}.generator")
                equal("memory" in obj, "memory" in otherObj, f"{path}.memory field")
                if "memory" in obj and "memory" in otherObj:
                    firstMemory, secondMemory = obj["memory"], otherObj["memory"]
                    equal({key: value for key, value in firstMemory.items() if key != "entries"},
                          {key: value for key, value in secondMemory.items() if key != "entries"}, f"{path}.memory settings and counters")
                    firstEntries, secondEntries = firstMemory["entries"], secondMemory["entries"]
                    equal(len(firstEntries), len(secondEntries), f"{path}.memory entry count")
                    for state, entries in ((firstMemory, firstEntries), (secondMemory, secondEntries)):
                        if len(entries) > 32:
                            raise ValueError(f"{name}: {path}.memory has too many entries")
                        for row, entry in enumerate(entries):
                            if entry is not None:
                                continue
                            delay, initialized = state.get("delay", 0), state.get("initialized", 0)
                            if step == 0 or state["mode"] != 0 or delay <= 0 or len(entries) != delay or not 0 <= initialized < delay:
                                raise ValueError(f"{name}: {path}.memory has an invalid uninitialized entry")
                            firstWritten = (state["ring"] + delay - initialized) % delay
                            if (row + delay - firstWritten) % delay < initialized:
                                raise ValueError(f"{name}: {path}.memory hides an initialized entry")
                    for row, (firstEntry, secondEntry) in enumerate(zip(firstEntries, secondEntries)):
                        if firstEntry is None or secondEntry is None:
                            equal(firstEntry, secondEntry, f"{path}.memory entry {row} initialization")
                        else:
                            if len(firstEntry) != 8 or len(secondEntry) != 8:
                                raise ValueError(f"{name}: {path}.memory entry {row} must have eight channels")
                            for channel in range(8):
                                close(firstEntry[channel], secondEntry[channel], f"{path}.memory entry {row}[{channel}]")
                equal("neural" in obj, "neural" in otherObj, f"{path}.neural field")
                if "neural" in obj and "neural" in otherObj:
                    first = obj["neural"]
                    second = otherObj["neural"]
                    equal(set(first), set(second), f"{path}.neural fields")
                    for label, state in (("reference", first), ("candidate", second)):
                        for key, limit in (("highlight", 256), ("event", 4), ("eventCounter", 256)):
                            if not isinstance(state[key], int) or not 0 <= state[key] < limit:
                                failures.append(f"{label}.{path}.neural.{key}: invalid event metadata")
                    for key in ("highlight", "event", "eventCounter"):
                        equal(first[key], second[key], f"{path}.neural.{key}")
                    for key, count in (("signals", 8), ("memory", 4), ("eventPosition", 2)):
                        if len(first[key]) != count or len(second[key]) != count:
                            raise ValueError(f"{name}: {path}.neural.{key} has invalid dimensions")
                        for channel in range(count):
                            if communicationTie and step != 0 and obj.get("communicator", {}).get("mode") == 1 and key == "signals":
                                continue
                            if sampledSensorOutput and key == "signals" and channel in (1, 3):
                                continue
                            if concurrentInjection and step != 0 and "injector" in obj and key == "signals" and channel == 1:
                                continue
                            if concurrentActor and key == "signals" and channel == 2:
                                continue
                            if concurrentVictim and key == "eventPosition":
                                continue
                            close(first[key][channel], second[key][channel], f"{path}.neural.{key}[{channel}]",
                                  world[channel] if key == "eventPosition" else None)
                if "stiffness" in obj and "stiffness" in otherObj:
                    close(obj["stiffness"], otherObj["stiffness"], f"{path}.stiffness")
                for key in ("energy", "usableEnergy"):
                    equal(key in obj, key in otherObj, f"{path}.{key} field")
                    concurrentPool = (concurrentActor and key == "energy") or (concurrentVictim and key == ("usableEnergy" if CONCURRENT_PROFILES[name] else "energy"))
                    if key in obj and key in otherObj and not (radiation and step != 0) and not (cellEnergyFlowInvariant and key == "usableEnergy" and step != 0) and not concurrentPool and not (concurrentInjection and step != 0 and "injector" in obj and key == "usableEnergy"):
                        close(obj[key], otherObj[key], f"{path}.{key}")
                equal(obj.get("age"), otherObj.get("age"), f"{path}.age")
                for key in ("position", "velocity"):
                    if len(obj[key]) != 2 or len(otherObj[key]) != 2:
                        raise ValueError(f"{name}: {path}.{key} must have two coordinates")
                    for axis in range(2):
                        left, right = obj[key][axis], otherObj[key][axis]
                        if geometryPhysics and step != 0:
                            if not math.isfinite(left) or not math.isfinite(right):
                                failures.append(f"{path}.{key}[{axis}]: nonfinite value")
                            else:
                                difference = abs(left - right) if key == "velocity" else abs((left - right + world[axis] / 2) % world[axis] - world[axis] / 2)
                                trajectorySeparation[key] = max(trajectorySeparation[key], difference)
                        elif (invariantOnly or rigidInvariant) and step != 0:
                            if not math.isfinite(left) or not math.isfinite(right):
                                failures.append(f"{path}.{key}[{axis}]: nonfinite value")
                        else:
                            close(left, right, f"{path}.{key}[{axis}]", world[axis] if key == "position" else None)
                connections = canonicalConnections(obj["connections"])
                otherConnections = canonicalConnections(otherObj["connections"])
                if forceDecay and step != 0:
                    continue
                equal([c["target"] for c in connections], [c["target"] for c in otherConnections], f"{path}.connections")
                if [c["target"] for c in connections] == [c["target"] for c in otherConnections]:
                    for connection, otherConnection in zip(connections, otherConnections):
                        for key in ("distance", "angle"):
                            close(connection[key], otherConnection[key], f"{path}.connection {connection['target']}.{key}")

        if geometryPhysics:
            validateGeometryPhysics(expected, close, failures, "reference")
            validateGeometryPhysics(actual, close, failures, "candidate")

        radiationRates = {}
        sourceFractions = {}
        inflowCounts = {}
        conversionCounts = {}
        colorTransitionCounts = {}
        if colorAging:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                colorTransitionCounts[label] = validateColorAging(capture, expected, world, equal, failures, label)
        if transformation:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                conversionCounts[label] = validateTransformations(capture, expected, world, close, equal, failures, label, absTol)
        if sourceInflow:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                inflowCounts[label] = validateInflow(capture, expected, world, close, equal, failures, label, absTol)
        if radiation:
            eligible = 0
            probability = expected["radiation"]["probability"]
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                radiationRates[label], eligible = validateRadiation(capture, expected, world, close, equal, failures, label, absTol, sourceRouting, backflow)
                if sourceRouting:
                    sourceFractions[label] = validateSourceSampling(capture, expected, world, close, failures, label, absTol)
            for step in expectedSnapshots:
                cumulative = 1 - (1 - probability) ** step
                tolerance = (5 * math.sqrt(2 * eligible * cumulative * (1 - cumulative)) + 2) / eligible
                if abs(radiationRates["reference"][step] - radiationRates["candidate"][step]) > tolerance:
                    failures.append(f"step {step}: CUDA and candidate radiation rates differ")

        splitRates = {}
        if energySplitting:
            eligible = 0
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                if capture[0]["objects"]:
                    raise ValueError("Split cohorts must have no objects")
                splitRates[label], eligible = validateSplitting(capture, expected, world, close, equal, failures, label, absTol)
            for step in expectedSnapshots:
                probability = 1 - 0.99 ** step
                tolerance = (5 * math.sqrt(2 * eligible * probability * (1 - probability)) + 2) / eligible
                if abs(splitRates["reference"][step] - splitRates["candidate"][step]) > tolerance:
                    failures.append(f"step {step}: CUDA and candidate split rates differ")

        if energyAbsorption:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                def totalEnergy(snapshot):
                    if any("energy" not in obj for obj in snapshot["objects"]):
                        raise ValueError("Energy absorption requires object energy values")
                    return sum(energy["energy"] for energy in snapshot["energies"]) + sum(obj["energy"] + obj.get("usableEnergy", 0) for obj in snapshot["objects"])

                initialTotal = totalEnergy(capture[0])
                previousIds = indexed(capture[0]["energies"], "id").keys()
                for step in sorted(capture):
                    currentIds = indexed(capture[step]["energies"], "id").keys()
                    if not currentIds <= previousIds:
                        failures.append(f"{label}.step {step}: absorbed energy IDs reappeared or new IDs were added")
                    close(initialTotal, totalEnergy(capture[step]), f"{label}.step {step}.totalEnergy")
                    previousIds = currentIds

        if energyMerging:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                initial = indexed(capture[0]["energies"], "id")
                ids = sorted(initial)
                if len(ids) < 2 or len(ids) % 2:
                    raise ValueError("Energy merging requires pairs of initial particles")
                groups = [set(ids[i:i + 2]) for i in range(0, len(ids), 2)]
                previous = initial
                previousStep = 0
                for step in sorted(capture):
                    current = indexed(capture[step]["energies"], "id")
                    if not current.keys() <= previous.keys():
                        failures.append(f"{label}.step {step}: deleted energies reappeared or new IDs were added")
                    for groupIndex, group in enumerate(groups):
                        members = [energy for energyId, energy in current.items() if energyId in group]
                        equal(2 if step == 0 else 1, len(members), f"{label}.step {step}.merge group {groupIndex}.count")
                        initialEnergy = sum(initial[energyId]["energy"] for energyId in group)
                        close(initialEnergy, sum(energy["energy"] for energy in members), f"{label}.step {step}.merge group {groupIndex}.energy")
                        for axis in range(2):
                            initialMomentum = sum(initial[energyId]["energy"] * initial[energyId]["velocity"][axis] for energyId in group)
                            momentum = sum(energy["energy"] * energy["velocity"][axis] for energy in members)
                            close(initialMomentum, momentum, f"{label}.step {step}.merge group {groupIndex}.weightedMomentum[{axis}]")
                        for energy in members:
                            equal(initial[energy["id"]]["color"], energy["color"], f"{label}.step {step}.energy {energy['id']}.color")
                            if previousStep > 0 and energy["id"] in previous:
                                before = previous[energy["id"]]
                                timestepSize = expected.get("timestepSize")
                                if timestepSize is None or not math.isfinite(timestepSize) or timestepSize <= 0:
                                    raise ValueError("Energy merging requires a positive timestepSize")
                                for axis in range(2):
                                    position = before["position"][axis] + before["velocity"][axis] * (step - previousStep) * timestepSize
                                    close(position, energy["position"][axis], f"{label}.step {step}.energy {energy['id']}.ballistic[{axis}]", world[axis])
                    previous = current
                    previousStep = step

        if invariantOnly or rigidInvariant:
            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                initial = capture[0]["objects"]
                momentum = [sum(obj["velocity"][axis] for obj in initial) for axis in range(2)]
                initialEnergy = sum(sum(v * v for v in obj["velocity"]) / 2 for obj in initial)
                initialAngularMomentum = sum(obj["position"][0] * obj["velocity"][1] - obj["position"][1] * obj["velocity"][0] for obj in initial)
                previousEnergy = initialEnergy
                for step in sorted(capture):
                    objects = capture[step]["objects"]
                    for axis in range(2):
                        close(momentum[axis], sum(obj["velocity"][axis] for obj in objects), f"{label}.step {step}.momentum[{axis}]")
                    if rigidInvariant:
                        angularMomentum = sum(obj["position"][0] * obj["velocity"][1] - obj["position"][1] * obj["velocity"][0] for obj in objects)
                        close(initialAngularMomentum, angularMomentum, f"{label}.step {step}.angularMomentum")
                    energy = sum(sum(v * v for v in obj["velocity"]) / 2 for obj in objects)
                    if not math.isfinite(energy) or energy > previousEnergy + absTol + relTol * initialEnergy:
                        failures.append(f"{label}.step {step}: kinetic energy increased or is nonfinite")
                    previousEnergy = energy
                if previousEnergy >= initialEnergy - absTol:
                    failures.append(f"{label}: projection or friction did not dissipate energy")
        decayRates = {}
        if forceDecay:
            def edges(objects):
                return {(obj["id"], connection["target"]): connection for obj in objects for connection in obj["connections"]}

            for label, capture in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                initialEdges = edges(capture[0]["objects"])
                if len(initialEdges) < 256 or len(initialEdges) % 2:
                    raise ValueError("Force decay requires at least 128 initially reciprocal pairs")
                if any((target, owner) not in initialEdges for owner, target in initialEdges):
                    raise ValueError("Force decay initial graph is not reciprocal")
                previousEdges = initialEdges.keys()
                rates = {}
                for step in sorted(capture):
                    currentEdges = edges(capture[step]["objects"])
                    if not currentEdges.keys() <= previousEdges:
                        failures.append(f"{label}.step {step}: deleted bonds reappeared or new bonds were added")
                    for edge, connection in currentEdges.items():
                        if edge not in initialEdges:
                            continue
                        if (edge[1], edge[0]) not in currentEdges:
                            failures.append(f"{label}.step {step}: bond {edge} is not reciprocal")
                        for key in ("distance", "angle"):
                            close(initialEdges[edge][key], connection[key], f"{label}.step {step}.bond {edge}.{key}")
                    rate = 1 - len(currentEdges) / len(initialEdges)
                    rates[step] = rate
                    bounds = {0: (0, 0), 1: (0.12, 0.28), 3: (0.37, 0.61)}
                    if step not in bounds:
                        raise ValueError("Unsupported force-decay snapshot step")
                    lower, upper = bounds[step]
                    if not lower <= rate <= upper:
                        failures.append(f"{label}.step {step}: decay fraction {rate:.4f} outside [{lower}, {upper}]")
                    previousEdges = currentEdges.keys()
                decayRates[label] = rates
            for step in expectedSnapshots:
                if abs(decayRates["reference"][step] - decayRates["candidate"][step]) > 0.12:
                    failures.append(f"step {step}: CUDA and candidate decay fractions differ by more than 0.12")
        if attackerCost:
            firstSamples = validateCostRadiation(expectedSnapshots, expected, failures, "reference")
            secondSamples = validateCostRadiation(actualSnapshots, actual, failures, "candidate")
            costStatistics = compareCostDistributions(firstSamples, secondSamples, failures)
        if concurrentAttack:
            concurrentStatistics = {"reference": validateConcurrentAttacks(expectedSnapshots, expected, failures, "reference"),
                                    "candidate": validateConcurrentAttacks(actualSnapshots, actual, failures, "candidate")}
        if sensorSampling:
            referenceSamples = validateSensorSampling(expectedSnapshots, expected, failures, "reference")
            candidateSamples = validateSensorSampling(actualSnapshots, actual, failures, "candidate")
            if not SENSOR_SAMPLING_CASES[name][1]:
                sensorStatistics = compareSensorDistributions(referenceSamples, candidateSamples, failures)
        if name.startswith("depot_"):
            for label, states in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                initialEnergy = sum(obj["energy"] + obj["usableEnergy"] + obj.get("depot", {}).get("stored", 0) for obj in states[0]["objects"])
                for step, snapshot in states.items():
                    total = 0.0
                    for obj in snapshot["objects"]:
                        balances = [obj["energy"], obj["usableEnergy"], obj.get("depot", {}).get("stored", 0)]
                        if any(not math.isfinite(value) or value < 0 for value in balances):
                            failures.append(f"{label}.step {step}: invalid depot energy balance")
                        total += sum(balances)
                    close(initialEnergy, total, f"{label}.step {step}.depot energy conservation")
        if communicationTie:
            payloadChannels = (0, 2, 4, 5, 6, 7)
            for label, states in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                for step, snapshot in states.items():
                    if step == 0:
                        continue
                    senders = [obj for obj in snapshot["objects"] if obj.get("communicator", {}).get("mode") == 0]
                    receivers = [obj for obj in snapshot["objects"] if obj.get("communicator", {}).get("mode") == 1]
                    if len(senders) != 2 or len(receivers) != 1:
                        raise ValueError("The tied communication fixture requires two senders and one receiver")
                    receiver = receivers[0]
                    output = receiver["neural"]["signals"]
                    if any(sender["connections"] or sender["cell"]["frontAngle"] != 0 or sender["neural"]["signals"][1] != 0.5
                           or sender["neural"]["signals"][3] != 0.5 or abs(sender["position"][0] - receiver["position"][0]) != 2
                           or sender["position"][1] != receiver["position"][1] for sender in senders) or receiver["connections"] or receiver["cell"]["frontAngle"] != 0:
                        raise ValueError("Unsupported tied communication geometry")
                    valid = any(all(math.isfinite(output[channel]) and math.isclose(output[channel], sender["neural"]["signals"][channel],
                                  abs_tol=absTol, rel_tol=relTol) for channel in payloadChannels) for sender in senders)
                    if not valid:
                        failures.append(f"{label}.step {step}: communication payload is not a complete sender payload")
                    close(0.5, output[1], f"{label}.step {step}.communication angle")
                    close(float32(1 / (1 + 130 / 128)), output[3], f"{label}.step {step}.communication distance")
        if isolatedDigestor:
            validateDigestorConversion(expectedSnapshots, expected, close, failures, "reference")
            validateDigestorConversion(actualSnapshots, expected, close, failures, "candidate")
        if name.startswith("cell_energy_"):
            for label, states in (("reference", expectedSnapshots), ("candidate", actualSnapshots)):
                ordered = sorted(states)
                initial = indexed(states[0]["objects"], "id")
                totals = {key: sum(obj.get(key, float("nan")) for obj in initial.values()) for key in ("energy", "usableEnergy")}
                previous = initial
                previousStep = 0
                mean = totals["usableEnergy"] / len(initial)
                initialVariance = sum((obj["usableEnergy"] - mean) ** 2 for obj in initial.values()) / len(initial)
                previousVariance = initialVariance
                for step in ordered:
                    objects = indexed(states[step]["objects"], "id")
                    for key in totals:
                        values = [obj.get(key, float("nan")) for obj in objects.values()]
                        if any(not math.isfinite(value) or value < 0 for value in values):
                            failures.append(f"{label}.step {step}.{key}: invalid cell energy balance")
                        close(totals[key], sum(values), f"{label}.step {step}.{key} conservation")
                    for objectId in objects.keys() & previous.keys():
                        debit = previous[objectId]["usableEnergy"] - objects[objectId]["usableEnergy"]
                        if debit > 2 * (step - previousStep) + absTol:
                            failures.append(f"{label}.step {step}.object {objectId}: usable energy debit exceeds the transfer cap")
                    if cellEnergyFlowInvariant:
                        variance = sum((obj["usableEnergy"] - mean) ** 2 for obj in objects.values()) / len(objects)
                        if variance > previousVariance + absTol or (step >= 100 and variance > initialVariance * 0.2):
                            failures.append(f"{label}.step {step}: usable energy failed to equalize")
                        previousVariance = variance
                    previous = objects
                    previousStep = step
        comparison = "trajectory_and_topology"
        if geometryPhysics:
            comparison = "local_verlet_birth_kinematics_and_topology"
        elif forceDecay:
            comparison = "trajectory_and_decay_statistics"
        elif rigidInvariant:
            comparison = "momentum_angular_momentum_and_dissipation"
        elif invariantOnly:
            comparison = "momentum_and_dissipation"
        elif energyMerging:
            comparison = "energy_weighted_momentum_and_survivors"
        elif energySplitting:
            comparison = "energy_weighted_momentum_and_split_statistics"
        elif radiation:
            comparison = "backflow_budget_conservation_and_radiation_statistics" if backflow else (
                "source_sampling_energy_and_radiation_statistics" if sourceRouting else "radiation_conservation_geometry_and_statistics")
        elif sourceInflow:
            comparison = "source_inflow_budget_counts_geometry_and_statistics"
        elif transformation:
            comparison = "free_cell_conversion_identity_energy_motion_and_stiffness_statistics"
        elif colorAging:
            comparison = "trajectory_topology_and_color_aging_rules"
        elif name in GENOME_CASES:
            comparison = "genome_allocation_lifecycle_and_neural_mutation_distributions" if name in STOCHASTIC_GENOME_CASES else "genome_allocation_identity_inheritance_and_construction"
        elif name in CONSTRUCTOR_CASES:
            comparison = "constructor_readiness_inflow_reserves_and_budget"
        elif name in RECONNECTOR_CASES:
            comparison = "reconnector_selection_graph_transactions_and_success"
        elif objectRemoval:
            comparison = "cell_decay_timing_energy_identity_and_age" if name.startswith("decay_") else "void_removal_energy_identity_bonds_and_muscle_restoration"
        elif stochasticDecay:
            comparison = "cell_decay_survival_identity_emissions_and_energy_conservation"
        elif name in DETONATOR_CASES:
            comparison = "detonator_state_events_chain_reactions_and_shock_motion"
        elif concurrentDetonators:
            comparison = "detonator_chain_probability_legal_schedules_and_overlap_impulses"
        elif name.startswith("muscle_"):
            comparison = "muscle_state_and_head_reference_geometry"
        elif name.startswith("cell_energy_"):
            comparison = "cell_energy_conservation_transfer_caps_and_state"
        elif isolatedDigestor:
            comparison = "digestor_conversion_timing_rules_and_neural_state"
        elif name.startswith(("neural_", "digestor_")):
            comparison = "neural_activity_events_and_energy"
        elif name.startswith(("generator_", "memory_", "signal_")):
            comparison = "signal_outputs_process_counters_and_stored_entries"
        elif communicationTie:
            comparison = "communication_closest_route_tie_payloads"
        elif name.startswith(("communication_", "depot_")):
            comparison = "communication_geometry_payloads_and_depot_energy"
        elif sensorSampling:
            comparison = "sensor_sampled_geometry_density_cache_and_distributions"
        elif name.startswith("sensor_"):
            comparison = "sensor_signals_settings_and_cached_matches"
        elif attackerCost:
            comparison = "attack_cost_geometry_budget_and_velocity_distributions"
        elif concurrentAttack:
            comparison = "concurrent_attack_atomic_energy_bounds_signals_and_events"
        elif injectorCost:
            comparison = "injector_cost_clones_joint_birth_ids_radiation_geometry_and_distributions"
        elif concurrentInjection:
            comparison = "injector_concurrent_clone_ownership_genes_and_cost_conservation"
        elif name.startswith("injector_"):
            comparison = "injector_creature_identity_constructor_state_and_costs"
        elif name.startswith("attacker_"):
            comparison = "attacker_energy_signals_events_and_protections"
        reports.append({
            "name": name,
            "comparison": comparison,
            "passed": not failures,
            "maximumAbsoluteError": maximumError,
            "worstPath": worstPath,
            "failures": failures,
            **({"trajectorySeparation": trajectorySeparation, "physicsStepsValidatedPerBackend": 241} if geometryPhysics else {}),
            **({"decayFractions": decayRates} if forceDecay else {}),
            **({"splitFractions": splitRates} if energySplitting else {}),
            **({"radiationFractions": radiationRates} if radiation else {}),
            **({"sourceFractions": sourceFractions} if sourceRouting else {}),
            **({"inflowSourceCounts": inflowCounts} if sourceInflow else {}),
            **({"conversionCounts": conversionCounts} if transformation else {}),
            **({"colorTransitionCounts": colorTransitionCounts} if colorAging else {}),
            **({"sensorSampling": sensorStatistics} if sensorStatistics is not None else {}),
            **({"attackCost": costStatistics} if costStatistics is not None else {}),
            **({"concurrentAttacks": concurrentStatistics} if concurrentStatistics is not None else {}),
            **({"concurrentInjections": injectionStatistics} if injectionStatistics is not None else {}),
            **({"injectorCost": injectionCostStatistics} if injectionCostStatistics is not None else {}),
            **({"cellDecay": cellDecayStatistics} if cellDecayStatistics is not None else {}),
            **({"concurrentDetonators": detonatorStatistics} if detonatorStatistics is not None else {}),
            **({"genomeMutation": genomeStatistics} if genomeStatistics is not None else {}),
        })
    return {"passed": all(case["passed"] for case in reports), "absoluteTolerance": absTol,
            "relativeTolerance": relTol, "referenceBackend": reference.get("backend"),
            "referenceDevice": reference.get("device"), "candidateBackend": candidate.get("backend"),
            "candidateDevice": candidate.get("device"), "cases": reports}


def loadCapture(path):
    stream = gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")
    with stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--absolute-tolerance", dest="absoluteTolerance", type=float, default=1e-4)
    parser.add_argument("--relative-tolerance", dest="relativeTolerance", type=float, default=1e-5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = compare(loadCapture(args.reference), loadCapture(args.candidate),
                         args.absoluteTolerance, args.relativeTolerance)
    except (ValueError, KeyError, TypeError, OSError, EOFError) as error:
        parser.exit(2, f"Invalid capture: {error}\n")
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    for case in report["cases"]:
        print(f"{'PASS' if case['passed'] else 'FAIL'} {case['name']}: {case['comparison']}")
        for failure in case["failures"][:8]:
            print(f"  {failure}")
        if len(case["failures"]) > 8:
            print(f"  ... {len(case['failures']) - 8} additional failures")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
