"""Validate raw void mutations and homogeneous phenotype selection independently."""

import copy
import math

from genome_morph_reference_validation import DEFAULT_TRANSITIONS, confidence, validateInitialGenome
from genome_pruning_reference_validation import constructor

VOID_CASES = {"constructor_genome_void_" + suffix for suffix in ("to_void", "homogeneous", "homogeneous_memory", "homogeneous_hidden",
              "restore", "probability", "short", "lineage")}
STOCHASTIC_VOID_CASES = {"constructor_genome_void_restore", "constructor_genome_void_probability"}


def rawNode(kind=0, target=None, memory=False):
    return {"cellType": kind, "constructor": constructor(target) if target is not None else None,
            "injector": 0 if kind == 5 else None, "memory": [[0.75] + [0] * 7] if memory else [] if kind == 11 else None}


def voidProfile(suffix):
    if suffix in ("to_void", "lineage"):
        return [[rawNode(), rawNode(1, 0), rawNode()]]
    if suffix == "homogeneous":
        return [[rawNode(), rawNode(11, 0, True), rawNode(1, 0), rawNode()]]
    if suffix == "homogeneous_memory":
        return [[rawNode(11, memory=True), rawNode(1, 0), rawNode(13)]]
    if suffix == "homogeneous_hidden":
        return [[rawNode(), rawNode(11, 0, True), rawNode()]]
    if suffix == "short":
        return [[rawNode(target=1)], [rawNode(), rawNode(target=0)]]
    return [[rawNode()] + [rawNode(1 if suffix == "probability" and i % 2 == 0 else 13, 0) for i in range(1, 4097)]
            + [rawNode(11, memory=True)]]


def inspectVoidChanges(before, after, probability, failures, label):
    if len(after) != len(before) or after[0] != before[0] or after[-1] != before[-1]:
        raise ValueError("Void mutation changed the protected boundary nodes or node count")
    selected = 0
    restored = 0
    sourceTotals = {1: 0, 13: 0}
    selectedTotals = {1: 0, 13: 0}
    types = [0] * 13
    for old, new in zip(before[1:-1], after[1:-1]):
        source = old["cellType"]
        sourceTotals[source] += 1
        if new == old:
            if probability == 1:
                failures.append(f"{label}: eligible node was not selected by its full-probability void mutation")
            continue
        selected += 1
        selectedTotals[source] += 1
        target = new.get("cellType")
        if source == 13:
            if type(target) is not int or not 0 <= target < 13:
                raise ValueError("Restored void node must have a valid non-void cell type")
            restored += 1
            types[target] += 1
        elif target != 13:
            failures.append(f"{label}: selected non-void node did not become void")
        expected = rawNode(target, 0)
        if new != expected:
            failures.append(f"{label}: void mutation lost a homogeneous constructor or did not reset type attributes")
    for source, count in sourceTotals.items():
        if count and abs(selectedTotals[source] / count - probability) > confidence(count):
            failures.append(f"{label}: void mutation selection frequency differs from its node probability")
    if not restored:
        failures.append(f"{label}: void restoration cohort is missing non-void samples")
    else:
        for count in types:
            if abs(count / restored - 1 / 13) > confidence(restored):
                failures.append(f"{label}: restored cell types differ from the uniform non-void distribution")
    return selected, {"selectedNodes": selected, "eligibleNodes": len(before) - 2, "restoredNodes": restored,
                      "cellTypes": types, "sourceNodes": sourceTotals, "selectedSources": selectedTotals}


def normalizeVoidMutation(case, failures, label, rates):
    suffix = case["name"].removeprefix("constructor_genome_void_")
    stochastic = case["name"] in STOCHASTIC_VOID_CASES
    schedule = [0, 1, 7] if suffix.startswith("homogeneous") else [0, 1]
    if case["deterministic"] == stochastic or [snapshot["step"] for snapshot in case["snapshots"]] != schedule:
        raise ValueError("Void mutation differs from its fixed snapshot schedule")
    threshold = 0.25 if suffix == "lineage" else 1000
    if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": threshold, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Void mutation differs from its fixed global settings")
    initial = case["snapshots"][0]
    if len(initial["genomes"]) != 1 or {obj["id"] for obj in initial["objects"]} != {1, 2}:
        raise ValueError("Void mutation differs from its fixed source population")
    original = initial["genomes"][0]
    before = voidProfile(suffix)
    counts = [len(gene) for gene in before]
    homogeneous = suffix.startswith("homogeneous") or stochastic
    geometry = [{"shape": int(suffix in ("to_void", "lineage")), "stiffness": 0.25, "distance": 0.800000011920929,
                 "homogeneous": homogeneous, "colors": [0] * count, "restarts": [False] * count, "angles": [0] * count} for count in counts]
    validateInitialGenome(original, rates)
    if original["id"] != 3 or original["nodeCounts"] != counts or original.get("graph") != before or original.get("geometry") != geometry \
            or original.get("name") != "Void mutation reference" or original.get("meta") is not True \
            or original.get("resistance") is not False or original.get("frontAngle") != 0 \
            or [gene["name"] for gene in original["genes"]] != ["Void gene " + str(i) for i in range(len(counts))]:
        raise ValueError("Void mutation differs from its fixed raw gene profiles")
    expectedGraph = copy.deepcopy(before)
    selected = 0
    statistics = {}
    probability = 0.5 if suffix == "probability" else 1
    if stochastic:
        selected, statistics = inspectVoidChanges(before[0], case["snapshots"][1]["genomes"][0]["graph"][0], probability, failures, label)
    elif suffix in ("to_void", "lineage"):
        expectedGraph[0][1] = rawNode(13)
        selected = 1
    elif suffix == "homogeneous":
        expectedGraph[0][1] = rawNode(13, 0)
        expectedGraph[0][2] = rawNode(13, 0)
        selected = 2
    totalNodes = sum(counts)
    delta = selected / totalNodes
    normalized = copy.deepcopy(case)
    for position, snapshot in enumerate(case["snapshots"][1:], 1):
        step = snapshot["step"]
        births = 2 if step == 7 else 1
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        creatures = {value["id"]: value for value in snapshot["creatures"]}
        if set(objects) != {1, 2} | set(range(7, 7 + births)) or set(creatures) != {4, 6} or len(snapshot["genomes"]) != 1:
            raise ValueError("Void mutation changed its expected birth population")
        genome = snapshot["genomes"][0]
        for key in original:
            expected = 5 if key == "id" else original[key]
            if key != "graph" and genome.get(key) != expected:
                failures.append(f"{label}: void mutation changed unrelated genome field {key}")
        if not stochastic and genome.get("graph") != expectedGraph:
            failures.append(f"{label}: deterministic void mutation changed the wrong nodes, constructors, or raw types")
        if stochastic and position > 1 and genome.get("graph") != case["snapshots"][1]["genomes"][0]["graph"]:
            failures.append(f"{label}: genome changed again without another mutation")
        for identity, generation, state, ancestor, nextId in ((4, 7, 2, None, 17), (6, 8, 0, 4, 18)):
            value = creatures[identity]
            fields = {"genomeId": 5, "generation": generation, "mutationState": state, "ancestorId": ancestor, "nextConstructionId": nextId,
                      "lineageId": 12 if suffix == "lineage" else 11, "numCells": 2 if identity == 4 else births}
            if any(value.get(key) != target for key, target in fields.items()) or not math.isfinite(value["mutations"]) \
                    or not math.isclose(value["mutations"], 3 + delta, abs_tol=1e-6) \
                    or not math.isclose(value["lineageMutations"], 0 if suffix == "lineage" else 0.125 + delta, abs_tol=1e-6):
                failures.append(f"{label}: void mutation counters or inherited metadata differ")
        for i in range(births):
            child = objects[7 + i]
            kind = 11 if suffix == "homogeneous_memory" else 0
            if child["cell"]["creatureId"] != 6 or child["cell"]["state"] != (2 if counts[0] == 1 else 1) \
                    or child["birth"]["cellType"] != kind or child["birth"]["geneIndex"] != 0 or child["birth"]["nodeIndex"] != i \
                    or child["usableEnergy"] != 100 or child["stiffness"] != 0.25 or child["color"] != 0 \
                    or any(child["birth"].get(key) != target for key, target in original["genes"][0]["nodes"][i].items()):
                failures.append(f"{label}: newborn did not use homogeneous typing while retaining its own network and identity")
            if kind == 11 and child.get("memory") != {"mode": 2, "mask": 65535, "readOnly": True, "entries": [[0.75] + [0] * 7]}:
                failures.append(f"{label}: homogeneous memory birth lost its first node's storage")
            if kind != 11 and "memory" in child:
                failures.append(f"{label}: raw hidden memory incorrectly became the physical cell type")
        if objects[1]["usableEnergy"] != 1000 - 100 * births or snapshot["externalEnergy"] != 0 or snapshot["energies"]:
            failures.append(f"{label}: void mutation changed the construction energy ledger")
        if stochastic:
            target = normalized["snapshots"][position]
            target["genomes"][0]["graph"] = copy.deepcopy(before)
            meanDelta = probability * 4096 / totalNodes
            for value in target["creatures"]:
                value["mutations"] = 3 + meanDelta
                value["lineageMutations"] = 0.125 + meanDelta
    statistics["mutationDelta"] = delta
    return normalized, {"void": True, "statistics": statistics}
