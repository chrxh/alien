"""Validate isolated concurrent injections before comparing schedule-dependent IDs."""

import copy
import math


CONCURRENT_INJECTOR_PROFILES = {
    "injector_concurrent": (257, False, 0),
    "injector_concurrent_cost_backflow": (257, False, 5),
    "injector_concurrent_resistance": (128, True, 5),
}


def normalizeConcurrentInjections(case, failures, label):
    count, resistant, cost = CONCURRENT_INJECTOR_PROFILES[case["name"]]
    configuration = case.get("cellFunctions", {}).get("injector", {})
    budget = case.get("budget", {})
    radiation = case.get("radiation", {})
    if case["worldSize"] != [128, 128] or abs(case.get("timestepSize", 0) - 0.1) > 1e-8 \
            or configuration.get("radii") != [3.5] * 10 or configuration.get("costs") != [cost] * 10 \
            or case.get("sources") or budget.get("initialEnergy") != 7 or budget.get("backflowLimit") != 1e6 \
            or budget.get("backflowFactors") != [1] * 10 or budget.get("sourceInflowRates") != [0] * 10 \
            or radiation.get("type1Strength") != [0] * 10 or radiation.get("type2Strength") != [0] * 10 \
            or case.get("particleSplitEnergy") != [1e6] * 10 or case.get("transformation", {}).get("enabled") is not False:
        raise ValueError("Concurrent injector references require their declared isolated settings and full-backflow budget")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if len(snapshots) != 3 or set(snapshots) != {0, 1, 7} or any(state["timestep"] != step for step, state in snapshots.items()):
        raise ValueError("Concurrent injector references require snapshots at timesteps zero, one, and seven")
    first = {obj["id"]: obj for obj in snapshots[0]["objects"]}
    if len(first) != count + 1 or set(first) != set(range(1, count + 2)):
        raise ValueError("Concurrent injector references require the declared actor cohort and one constructor")
    sourceId = first[1]["cell"]["creatureId"]
    initialCreatures = {creature["id"]: creature for creature in snapshots[0]["creatures"]}
    targetId = count + 1
    targetCreatureId = first[targetId]["cell"]["creatureId"]
    if set(initialCreatures) != {sourceId, targetCreatureId} or sourceId == targetCreatureId:
        raise ValueError("The concurrent source and target must initially belong to different creatures")
    source = initialCreatures[sourceId]
    sourceGenome = source["genomeId"]
    genomes = {genome["id"]: genome for genome in snapshots[0]["genomes"]}
    if source["generation"] != 7 or source["lineageId"] != 11 or source["numCells"] != count \
            or source["mutationState"] != 2 or source["mutations"] != 13.25 or source["lineageMutations"] != 2.5 \
            or source["nextConstructionId"] != 23 or source["resistance"] != resistant \
            or genomes[sourceGenome]["nodeCounts"] != [0, 0, 2] or initialCreatures[targetCreatureId]["resistance"] is not False:
        raise ValueError("Concurrent injector references require the declared shared genome and creature metadata")
    for actorId in range(1, count + 1):
        actor = first[actorId]
        ordinal = actorId - 1
        position = [20 + ordinal % 8 * 0.02, 20 + ordinal // 8 * 0.02]
        if actor.get("injector") != {"geneIndex": ordinal % 3} or "constructor" in actor or "reservedEnergy" in actor \
                or actor["cell"]["creatureId"] != sourceId or actor["cell"]["state"] != 0 or actor["cell"]["activationTime"] != 0 \
                or actor["color"] != 0 or actor["energy"] != 0 or actor["usableEnergy"] != 100 \
                or actor["neural"]["signals"] != [1, 0, 0, 0, 0, 0, 0, 0] \
                or any(abs(actor["position"][axis] - position[axis]) > 1e-5 for axis in range(2)):
            raise ValueError("Concurrent injectors must occupy the complete ready, manually triggered, shared-creature cohort")
    target = first[targetId]
    if target["position"] != [22, 20] or target["color"] != 1 or target["energy"] != 0 or target["usableEnergy"] != 100 \
            or target.get("reservedEnergy") != 17 or target.get("constructor") != {"geneIndex": 0, "offspring": 9, "lastChild": None} \
            or "injector" in target:
        raise ValueError("Concurrent injection requires the declared untriggered constructor target")
    maximumId = max(list(first) + list(initialCreatures) + list(genomes))
    normalized = copy.deepcopy(case)
    normalizedSnapshots = {snapshot["step"]: snapshot for snapshot in normalized["snapshots"]}
    cumulative = {actorId: 0 for actorId in range(1, count + 1)}
    allocated = 0
    previousOwner = None
    previousGene = None
    statistics = {}
    initialEnergy = count * 100 + 100 + 17 + 7
    for step in (0, 1, 7):
        state = snapshots[step]
        objects = {obj["id"]: obj for obj in state["objects"]}
        creatures = {creature["id"]: creature for creature in state["creatures"]}
        if set(objects) != set(first) or len(objects) != len(state["objects"]):
            raise ValueError("Concurrent injections cannot change physical object identities")
        if state.get("energies", []) or state.get("sourcePositions", []):
            failures.append(f"{label}.step {step}: full-backflow injections must not leave particles or sources")
        successful = []
        for objectId, obj in objects.items():
            if obj["type"] != 3 or obj["static"] or obj["connections"] or obj["velocity"] != [0, 0] \
                    or obj["color"] != first[objectId]["color"] or obj["energy"] != 0 \
                    or any(abs(obj["position"][axis] - first[objectId]["position"][axis]) > 1e-5 for axis in range(2)):
                failures.append(f"{label}.step {step}.object {objectId}: isolated geometry, type, or raw energy changed")
            if obj["cell"]["state"] != 0 or obj["cell"]["activationTime"] != 0 \
                    or obj["neural"]["event"] != 0 or obj["neural"]["eventCounter"] != 0:
                failures.append(f"{label}.step {step}.object {objectId}: unexpected readiness or event state")
            if objectId == targetId:
                if obj["usableEnergy"] != 100 or obj.get("reservedEnergy") != 17 or obj["neural"]["signals"] != [0] * 8:
                    failures.append(f"{label}.step {step}: target energy or neural state changed")
                continue
            signals = obj["neural"]["signals"]
            success = signals[1]
            if success not in (0, 1) or signals[0] != 1 or any(value != 0 for value in signals[2:]) \
                    or obj.get("injector") != first[objectId]["injector"] or obj["cell"]["creatureId"] != sourceId:
                failures.append(f"{label}.step {step}.injector {objectId}: invalid signal, gene, or source identity")
            if step != 0 and success == 1:
                successful.append(objectId)
                cumulative[objectId] += 1
            expectedEnergy = 100 - cost * cumulative[objectId]
            if not math.isfinite(obj["usableEnergy"]) or abs(obj["usableEnergy"] - expectedEnergy) > 1e-5:
                failures.append(f"{label}.step {step}.injector {objectId}: cost debit differs from its successful attempts")
        number = len(successful)
        if step == 0:
            if any(objects[actorId]["neural"]["signals"][1] != 0 for actorId in cumulative):
                failures.append(f"{label}: initial injector success signals must be zero")
        elif (not resistant and number != count) or (resistant and step == 1 and not 1 <= number <= count) \
                or (resistant and step == 7 and number != 0):
            failures.append(f"{label}.step {step}: success count contradicts target resistance or cohort eligibility")
        expectedPool = 7 + cost * sum(cumulative.values())
        if not math.isfinite(state.get("externalEnergy", math.nan)) or abs(state["externalEnergy"] - expectedPool) > 1e-5:
            failures.append(f"{label}.step {step}: backflow credits differ from successful cost debits")
        totalEnergy = state.get("externalEnergy", math.nan) + sum(obj["energy"] + obj["usableEnergy"] + obj.get("reservedEnergy", 0) for obj in objects.values())
        if not math.isfinite(totalEnergy) or abs(totalEnergy - initialEnergy) > 1e-4:
            failures.append(f"{label}.step {step}: concurrent injection failed total energy conservation")
        if step != 0:
            owner = objects[targetId]["cell"]["creatureId"]
            if set(creatures) != {sourceId, owner} or owner == sourceId or owner not in creatures:
                raise ValueError("Concurrent exports require one shared source creature and one current clone")
            clone = creatures[owner]
            currentSource = creatures[sourceId]
            if number:
                if not maximumId + allocated + 1 <= owner <= maximumId + allocated + number:
                    failures.append(f"{label}.step {step}: winning clone ID lies outside this timestep's allocations")
                allowedGenes = {first[actorId]["injector"]["geneIndex"] for actorId in successful}
                if objects[targetId]["constructor"]["geneIndex"] not in allowedGenes:
                    failures.append(f"{label}.step {step}: constructor gene does not belong to a successful injector")
            elif owner != previousOwner or objects[targetId]["constructor"]["geneIndex"] != previousGene:
                failures.append(f"{label}.step {step}: resisted attempts changed the constructor owner or gene")
            for key in ("genomeId", "headUpdateId", "lineageId", "mutations", "lineageMutations", "nextConstructionId", "resistance"):
                if clone[key] != currentSource[key]:
                    failures.append(f"{label}.step {step}: cloned {key} differs from the source creature")
            if clone["ancestorId"] != sourceId or clone["generation"] != currentSource["generation"] + 1 \
                    or clone["mutationState"] != 0 or clone["numCells"] != 1 \
                    or clone["resistance"] != resistant or clone["genomeId"] != sourceGenome:
                failures.append(f"{label}.step {step}: clone ancestry, generation, or genome is invalid")
            constructor = objects[targetId]["constructor"]
            if constructor["offspring"] != 1 or constructor["lastChild"] is not None:
                failures.append(f"{label}.step {step}: constructor progress was not reset")
            allocated += number
            previousOwner, previousGene = owner, constructor["geneIndex"]
            canonicalId = maximumId + 1
            for creature in normalizedSnapshots[step]["creatures"]:
                if creature["id"] == owner:
                    creature["id"] = canonicalId
            for obj in normalizedSnapshots[step]["objects"]:
                if obj["id"] == targetId:
                    obj["cell"]["creatureId"] = canonicalId
            statistics[step] = {"successfulInjectors": number, "allocatedClones": allocated, "winningCloneId": owner,
                                "constructorGene": constructor["geneIndex"], "externalEnergy": state["externalEnergy"],
                                "conservationError": totalEnergy - initialEnergy}
    return normalized, statistics


INJECTOR_COST_PROFILES = {
    "injector_cost_cohort": (False, False, 0, 1e6),
    "injector_cost_moving": (True, False, 0, 1e6),
    "injector_cost_source": (False, True, 0, 1e6),
    "injector_cost_partial_backflow": (False, False, 0.25, 1e6),
    "injector_cost_partial_cap": (False, False, 0.25, 327),
    "injector_cost_full_backflow": (False, False, 1, 1e6),
    "injector_cost_full_cap": (False, False, 1, 1287),
}


def normalizeInjectorCosts(case, failures, label):
    from attacker_reference_validation import validateCostParticles, wrappedDifference

    profile = INJECTOR_COST_PROFILES[case["name"]]
    moving, routed, factor, limit = profile
    configuration = case.get("cellFunctions", {}).get("injector", {})
    budget = case.get("budget", {})
    radiation = case.get("radiation", {})
    if case["worldSize"] != [1024, 512] or abs(case.get("timestepSize", 0) - 0.1) > 1e-8 \
            or configuration.get("radii") != [3.5] * 10 or configuration.get("costs") != [5] * 10 \
            or case["cellFunctions"].get("interval") != 6 or case["cellFunctions"].get("conversionRates") != [0] * 10 \
            or budget.get("initialEnergy") != 7 or budget.get("backflowLimit") != limit \
            or budget.get("backflowFactors") != [factor] * 10 or budget.get("sourceInflowRates") != [0] * 10 \
            or radiation.get("type1Strength") != [0] * 10 or radiation.get("type2Strength") != [0] * 10 \
            or case.get("particleSplitEnergy") != [1e6] * 10 or case.get("transformation", {}).get("enabled") is not False:
        raise ValueError("Injector-cost cohorts require the declared isolated settings, five-unit cost, and energy budget")
    sources = case.get("sources", [])
    if routed:
        if len(sources) != 1 or sources[0]["position"] != [512, 256] or sources[0]["velocity"] != [0, 0] \
                or sources[0]["shape"] != 1 or sources[0]["rect"] != [0, 0] or sources[0]["angleEnabled"] is not True \
                or sources[0]["angle"] != 90 or sources[0]["strength"] != 1 or sources[0]["expectedActive"] is not True:
            raise ValueError("Routed injector costs require the stationary eastward point source")
    elif sources:
        raise ValueError("Unrouted injector-cost cohorts cannot contain sources")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if len(snapshots) != 2 or set(snapshots) != {0, 1} or any(state["timestep"] != step for step, state in snapshots.items()):
        raise ValueError("Injector-cost cohorts require one initial and one completed timestep")
    first = {obj["id"]: obj for obj in snapshots[0]["objects"]}
    final = {obj["id"]: obj for obj in snapshots[1]["objects"]}
    initialCreatures = {creature["id"]: creature for creature in snapshots[0]["creatures"]}
    creatures = {creature["id"]: creature for creature in snapshots[1]["creatures"]}
    initialGenomes = {genome["id"]: genome for genome in snapshots[0]["genomes"]}
    if set(first) != set(range(1, 1025)) or set(final) != set(first) or len(initialCreatures) != 1024 or len(initialGenomes) != 1024 \
            or snapshots[0].get("energies", []) or snapshots[0].get("externalEnergy") != 7:
        raise ValueError("Injector-cost cohorts require 512 independent source/constructor pairs and no initial particles")
    velocity = [0.4, -0.3] if moving else [0, 0]
    maximumId = max(list(first) + list(initialCreatures) + list(initialGenomes))
    normalized = copy.deepcopy(case)
    normalizedFinal = next(snapshot for snapshot in normalized["snapshots"] if snapshot["step"] == 1)
    normalizedObjects = {obj["id"]: obj for obj in normalizedFinal["objects"]}
    cloneAliases = {}
    sourceIds = set()
    sourceGenomeIds = set()
    cloneIds = []
    emitterCloneIds = {}
    origins = {}
    emitters = {}
    finalEmitters = {}
    for ordinal in range(512):
        sourceObjectId, targetId = ordinal * 2 + 1, ordinal * 2 + 2
        actor, target = first[sourceObjectId], first[targetId]
        position = [16 + ordinal % 32 * 32, 16 + ordinal // 32 * 32]
        sourceId = actor["cell"]["creatureId"]
        source = initialCreatures[sourceId]
        targetCreature = initialCreatures[target["cell"]["creatureId"]]
        if actor.get("injector") != {"geneIndex": ordinal % 3} or "constructor" in actor or "reservedEnergy" in actor \
                or actor["position"] != position or actor["color"] != ordinal % 10 \
                or any(abs(actor["velocity"][axis] - velocity[axis]) > 1e-7 for axis in range(2)) \
                or actor["neural"]["signals"] != [1, 0, 0, 0, 0, 0, 0, 0] or actor["usableEnergy"] != 100 \
                or target["position"] != [position[0] + 2, position[1]] or target["velocity"] != [0, 0] \
                or target["color"] != 1 or target["usableEnergy"] != 100 or target.get("reservedEnergy") != 17 \
                or target.get("constructor") != {"geneIndex": 0, "offspring": 9, "lastChild": None} or "injector" in target \
                or sourceId == targetCreature["id"] or source["numCells"] != 1 or targetCreature["numCells"] != 1 \
                or source["generation"] != 7 or source["mutationState"] != 2 or source["lineageId"] != 11 \
                or source["mutations"] != 13.25 or source["lineageMutations"] != 2.5 or source["nextConstructionId"] != 23 \
                or source["resistance"] is not False or targetCreature["resistance"] is not False \
                or initialGenomes[source["genomeId"]]["nodeCounts"] != [0, 0, 2]:
            raise ValueError("Injector-cost cohorts require their complete regular source/constructor geometry and genome metadata")
        sourceIds.add(sourceId)
        sourceGenomeIds.add(source["genomeId"])
        for objectId in (sourceObjectId, targetId):
            for step, state in ((0, first[objectId]), (1, final[objectId])):
                if state["type"] != 3 or state["static"] or state["connections"] or state["energy"] != 0 \
                        or state["cell"]["state"] != 0 or state["cell"]["activationTime"] != 0 \
                        or state["neural"]["event"] != 0 or state["neural"]["eventCounter"] != 0:
                    failures.append(f"{label}.step {step}.object {objectId}: invalid isolated readiness, geometry, raw energy, or event")
        state, targetState = final[sourceObjectId], final[targetId]
        if state["cell"]["creatureId"] != sourceId or state["usableEnergy"] != 95 \
                or state["neural"]["signals"] != [1, 1, 0, 0, 0, 0, 0, 0] or state.get("injector") != actor["injector"] \
                or targetState["usableEnergy"] != 100 or targetState.get("reservedEnergy") != 17 \
                or targetState["neural"]["signals"] != [0] * 8 \
                or targetState.get("constructor") != {"geneIndex": ordinal % 3, "offspring": 1, "lastChild": None}:
            failures.append(f"{label}.pair {ordinal}: invalid success, cost debit, or constructor reset")
        for objectId in (sourceObjectId, targetId):
            for axis in range(2):
                expected = first[objectId]["position"][axis] + first[objectId]["velocity"][axis] * case["timestepSize"]
                if abs(wrappedDifference(final[objectId]["position"][axis], expected, case["worldSize"][axis])) > 0.002 \
                        or abs(final[objectId]["velocity"][axis] - first[objectId]["velocity"][axis]) > 1e-7 \
                        or final[objectId]["color"] != first[objectId]["color"]:
                    failures.append(f"{label}.object {objectId}: isolated source or target motion/color changed")
        owner = targetState["cell"]["creatureId"]
        if owner not in creatures or owner in initialCreatures:
            raise ValueError("Each injector-cost target must belong to a newly cloned creature")
        clone = creatures[owner]
        currentSource = creatures[sourceId]
        for key in ("genomeId", "headUpdateId", "lineageId", "mutations", "lineageMutations", "nextConstructionId", "resistance"):
            if clone[key] != currentSource[key]:
                failures.append(f"{label}.pair {ordinal}: cloned {key} differs from its own source")
        if clone["ancestorId"] != sourceId or clone["generation"] != 8 or clone["generation"] != currentSource["generation"] + 1 \
                or clone["mutationState"] != 0 or clone["numCells"] != 1:
            failures.append(f"{label}.pair {ordinal}: invalid clone ancestry, generation, or state")
        cloneIds.append(owner)
        emitterCloneIds[sourceObjectId] = owner
        alias = maximumId + ordinal + 1
        cloneAliases[owner] = alias
        normalizedObjects[targetId]["cell"]["creatureId"] = alias
        origins[(ordinal % 32, ordinal // 32)] = sourceObjectId
        emitters[sourceObjectId] = actor
        finalEmitters[sourceObjectId] = state
    if len(sourceIds) != 512 or len(sourceGenomeIds) != 512 or len(creatures) != 1024:
        raise ValueError("Injector-cost pairs must have independent source genomes and one live clone each")
    birthIds = cloneIds + [particle["id"] for particle in snapshots[1].get("energies", [])]
    if len(set(birthIds)) != len(birthIds) or set(birthIds) != set(range(maximumId + 1, maximumId + len(birthIds) + 1)):
        failures.append(f"{label}: clone and cost-particle IDs must jointly form unique consecutive allocations")
    for creature in normalizedFinal["creatures"]:
        if creature["id"] in cloneAliases:
            creature["id"] = cloneAliases[creature["id"]]
    allocationOwners = {}
    samples = validateCostParticles(snapshots, emitters, finalEmitters, origins, case, profile, failures, label, None, allocationOwners)
    for particleId, emitterId in allocationOwners.items():
        if particleId <= emitterCloneIds[emitterId]:
            failures.append(f"{label}: a cost-particle ID precedes its own creature clone")
    if routed:
        for color in range(10):
            sourceAllocations = sorted(emitterCloneIds[emitterId] for emitterId, emitter in emitters.items() if emitter["color"] == color)
            particleAllocations = sorted(particle["id"] for particle in snapshots[1].get("energies", []) if particle["color"] == color)
            if len(sourceAllocations) != len(particleAllocations) or any(clone >= particle for clone, particle in zip(sourceAllocations, particleAllocations)):
                failures.append(f"{label}: routed costs cannot be matched to earlier same-color clone allocations")
    initialTotal = sum(obj["energy"] + obj["usableEnergy"] + obj.get("reservedEnergy", 0) for obj in first.values()) + 7
    finalTotal = sum(obj["energy"] + obj["usableEnergy"] + obj.get("reservedEnergy", 0) for obj in final.values()) \
        + sum(particle["energy"] for particle in snapshots[1].get("energies", [])) + snapshots[1]["externalEnergy"]
    if not math.isfinite(finalTotal) or abs(finalTotal - initialTotal) > 0.002:
        failures.append(f"{label}: injector cost, constructor reserves, radiation, and external energy do not conserve total energy")
    statistics = {"clones": len(cloneIds), "particles": len(snapshots[1].get("energies", [])), "jointAllocations": len(birthIds),
                  "externalEnergy": snapshots[1]["externalEnergy"], "conservationError": finalTotal - initialTotal}
    return normalized, samples, statistics
