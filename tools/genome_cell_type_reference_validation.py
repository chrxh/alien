"""Validate type selection, homogeneous toggles, and typed newborns independently."""

import copy
import math
import struct

from genome_morph_reference_validation import DEFAULT_TRANSITIONS, confidence, validateInitialGenome
from genome_void_reference_validation import rawNode

CELL_TYPE_CASES = {"constructor_genome_cell_type_" + suffix for suffix in ("full", "partial", "void_only", "lineage", "births")}
STOCHASTIC_CELL_TYPE_CASES = CELL_TYPE_CASES - {"constructor_genome_cell_type_void_only", "constructor_genome_cell_type_lineage"}
TYPE_FIELDS = {"sensor", "generator", "attacker", "injector", "muscle", "defender", "reconnector", "detonator", "memory", "communicator", "depot", "void"}


def physicalDefaults(kind):
    scalar = lambda value: struct.unpack("f", struct.pack("f", value))[0]
    return {
        0: {},
        1: {"depot": {"limit": 200, "stored": 0}},
        2: {"sensor": {"mode": 3, "autoTrigger": True, "tagForAttackers": True, "minRange": 0, "maxRange": 255,
                       "minCells": 0, "maxCells": 0, "colors": 1023, "lineage": 0, "lastMatch": None}},
        3: {"generator": {"mode": 0, "additive": False, "minimum": -1, "maximum": 1, "offset": 0, "period": 100, "pulses": 0}},
        4: {"attacker": {"mode": 1}}, 5: {"injector": {"geneIndex": 0}},
        6: {"muscle": {"mode": 0, "lastMovement": [0, 0], "maxDeviation": scalar(0.2), "initial": None, "ratio": scalar(0.8), "forward": True}},
        7: {"defender": 0}, 8: {"reconnector": {"mode": 2, "colors": 1023, "minimum": 0, "maximum": 0, "lineage": 0}},
        9: {"detonator": {"state": 0, "countdown": 10}}, 10: {},
        11: {"memory": {"mode": 0, "mask": 65535, "delay": 10, "initialized": 0, "ring": 0, "entries": []}},
        12: {"communicator": {"mode": 0, "range": 15, "oneway": True}}, 13: {"void": True}
    }[kind]


def sourceProfile(suffix):
    count = 6657 if suffix in ("full", "partial") else 1 if suffix == "births" else 2
    graph = []
    for i in range(count):
        kind = 0 if suffix == "births" else 13 if i == 0 or count == 2 else (i - 1) // 512
        graph.append([rawNode(kind, None if suffix == "births" else (i + 1) % count, kind == 11)])
    return graph


def validateSource(case, rates):
    suffix = case["name"].removeprefix("constructor_genome_cell_type_")
    if [snapshot["step"] for snapshot in case["snapshots"]] != [0, 1] or case["deterministic"] == (case["name"] in STOCHASTIC_CELL_TYPE_CASES):
        raise ValueError("Cell-type mutation requires its fixed snapshot schedule")
    threshold = 0.25 if suffix == "lineage" else 1000
    if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": threshold, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Cell-type mutation differs from its fixed global settings")
    initial = case["snapshots"][0]
    count = 128 if suffix == "births" else 1
    if {obj["id"] for obj in initial["objects"]} != set(range(1, 2 * count + 1)) or len(initial["genomes"]) != 1:
        raise ValueError("Cell-type mutation has an invalid initial population")
    original = initial["genomes"][0]
    graph = sourceProfile(suffix)
    geometry = [{"shape": 0, "stiffness": 0.25, "distance": 0.800000011920929, "homogeneous": suffix == "partial" and i % 2 == 0,
                 "colors": [0], "restarts": [False], "angles": [0]} for i in range(len(graph))]
    validateInitialGenome(original, rates)
    if original["id"] != 2 * count + 1 or original.get("name") != "Cell type mutation reference" or original.get("meta") is not True \
            or original.get("resistance") is not False or original.get("frontAngle") != 0 or original["nodeCounts"] != [1] * len(graph) \
            or original.get("graph") != graph or original.get("geometry") != geometry \
            or [gene["name"] for gene in original["genes"]] != ["Cell type gene " + str(i) for i in range(len(graph))]:
        raise ValueError("Cell-type mutation differs from its fixed authored gene profiles")
    return suffix, original


def inspectTypes(original, mutated, probability, failures, label):
    flips = 0
    changes = 0
    origins = [0] * 13
    selected = [0] * 13
    transitions = [[0] * 13 for _ in range(13)]
    count = len(original["graph"])
    if len(mutated.get("geometry", [])) != count or len(mutated.get("graph", [])) != count:
        raise ValueError("Cell-type mutation changed the gene count")
    for key in original:
        if key not in ("id", "geometry", "graph") and mutated.get(key) != original[key]:
            failures.append(f"{label}: cell-type mutation changed unrelated genome field {key}")
    for i in range(count):
        oldGeometry, geometry = original["geometry"][i], mutated["geometry"][i]
        if type(geometry.get("homogeneous")) is not bool or any(geometry.get(key) != value for key, value in oldGeometry.items() if key != "homogeneous"):
            raise ValueError("Cell-type mutation changed shape, node flags, or geometry")
        flips += geometry["homogeneous"] != oldGeometry["homogeneous"]
        before = original["graph"][i]
        after = mutated["graph"][i]
        if len(after) != 1:
            raise ValueError("Cell-type mutation changed its one-node gene")
        old, new = before[0], after[0]
        source, target = old["cellType"], new.get("cellType")
        if source == 13:
            if new != old:
                failures.append(f"{label}: cell-type mutation changed an authored void node")
            continue
        origins[source] += 1
        if new == old:
            continue
        if type(target) is not int or not 0 <= target < 13 or target == source:
            raise ValueError("Cell-type mutation selected the current or void type or changed attributes without selecting a new type")
        if new != rawNode(target, old["constructor"]["geneIndex"] if old["constructor"] else None):
            failures.append(f"{label}: selected cell type did not reset its attributes or retain its constructor")
        changes += 1
        selected[source] += 1
        transitions[source][target] += 1
    if abs(flips / count - probability) > confidence(count):
        failures.append(f"{label}: homogeneous toggle frequency differs from its probability")
    for source, size in enumerate(origins):
        if not size:
            continue
        if abs(selected[source] / size - probability) > confidence(size):
            failures.append(f"{label}: node selection frequency differs from its probability")
        for target, value in enumerate(transitions[source]):
            if selected[source] and abs(value / selected[source] - (0 if target == source else 1 / 12)) > confidence(selected[source]):
                failures.append(f"{label}: new cell types differ from the uniform distribution excluding the current and void types")
    if changes:
        for target in range(13):
            observed = sum(row[target] for row in transitions) / changes
            expected = sum(value for source, value in enumerate(selected) if source != target) / (12 * changes)
            if abs(observed - expected) > confidence(changes):
                failures.append(f"{label}: combined transition frequencies differ from the conditional uniform choices")
    return (flips + changes) / count, {"homogeneousToggles": flips, "selectedNodes": changes, "genes": count,
                                      "origins": origins, "selectedOrigins": selected, "transitions": transitions}


def checkCreature(value, genome, generation, state, ancestor, nextId, cells, delta, lineage, failures, label):
    fields = {"genomeId": genome, "generation": generation, "mutationState": state, "ancestorId": ancestor, "nextConstructionId": nextId,
              "lineageId": 12 if lineage else 11, "numCells": cells}
    if any(value.get(key) != target for key, target in fields.items()) or not math.isfinite(value["mutations"]) \
            or not math.isclose(value["mutations"], 3 + delta, abs_tol=1e-6) \
            or not math.isclose(value["lineageMutations"], 0 if lineage else 0.125 + delta, abs_tol=1e-6):
        failures.append(f"{label}: cell-type mutation counters, lineage, or creature inheritance differ")


def normalizeTypeBirths(case, original, failures, label):
    initial, final = case["snapshots"]
    count = 128
    originals = {obj["id"]: obj for obj in initial["objects"]}
    parents = {value["id"]: value for value in initial["creatures"]}
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {value["id"]: value for value in final["creatures"]}
    genomes = {value["id"]: value for value in final["genomes"]}
    first = max(set(originals) | set(parents) | {original["id"]}) + 1
    if len(parents) != count or len(objects) != 3 * count or len(creatures) != 2 * count or set(genomes) != set(range(first, first + count)):
        raise ValueError("Typed newborn cohort has an invalid cloned population or genome allocation range")
    mapping = {}
    types = [0] * 13
    for i in range(count):
        source = 2 * i + 1
        parentId = originals[source]["cell"]["creatureId"]
        parent = creatures[parentId]
        descendants = [value for value in creatures.values() if value["ancestorId"] == parentId]
        if len(descendants) != 1:
            raise ValueError("Typed newborn cohort requires one descendant per source")
        child = descendants[0]
        newborns = [obj for obj in objects.values() if obj["id"] not in originals and obj["cell"]["creatureId"] == child["id"]]
        if len(newborns) != 1 or child["genomeId"] != parent["genomeId"]:
            raise ValueError("Typed newborn cohort requires one newborn using its parent's changed genome")
        newborn = newborns[0]
        genome = genomes[parent["genomeId"]]
        expected = copy.deepcopy(original)
        expected["id"] = genome["id"]
        kind = genome["graph"][0][0]["cellType"]
        if type(kind) is not int or not 1 <= kind < 13:
            raise ValueError("Selected newborn type must exclude base and void")
        types[kind] += 1
        expected["graph"] = [[rawNode(kind)]]
        expected["geometry"][0]["homogeneous"] = True
        if genome != expected:
            failures.append(f"{label}: typed newborn genome did not reset its type and homogeneous flag")
        checkCreature(parent, genome["id"], 7, 2, None, 17, 2, 2, False, failures, label)
        checkCreature(child, genome["id"], 8, 0, parentId, 18, 1, 2, False, failures, label)
        if newborn["birth"]["cellType"] != kind or newborn["birth"]["nodeIndex"] != 0 or newborn["birth"]["geneIndex"] != 0 \
                or newborn["cell"]["state"] != 2 or newborn["usableEnergy"] != 100 or newborn["stiffness"] != 0.25 or newborn["color"] != 0 \
                or any(newborn["birth"].get(key) != value for key, value in original["genes"][0]["nodes"][0].items()) \
                or {key: newborn[key] for key in TYPE_FIELDS if key in newborn} != physicalDefaults(kind):
            failures.append(f"{label}: typed newborn did not use its changed type and default attributes")
        if objects[source]["usableEnergy"] != 900 or objects[source]["constructor"] != {"geneIndex": 0, "offspring": 1, "lastChild": newborn["id"]}:
            failures.append(f"{label}: typed birth changed its source energy or construction progress")
        edges = set()
        for identity in (source, source + 1, newborn["id"]):
            for bond in objects[identity]["connections"]:
                edges.add(tuple(sorted((identity, bond["target"]))))
        if edges != {(source, source + 1), tuple(sorted((source, newborn["id"])))}:
            failures.append(f"{label}: typed newborn changed construction topology")
        mapping[genome["id"]] = first + i
        mapping[child["id"]] = first + count + 2 * i
        mapping[newborn["id"]] = first + count + 2 * i + 1
    if len(mapping) != 3 * count or set(mapping) != set(range(first, first + 3 * count)):
        raise ValueError("Typed newborn cohort IDs collide or leave the shared allocation range")
    if final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: typed newborn cohort changed its energy ledger")
    for kind in range(1, 13):
        if abs(types[kind] / count - 1 / 12) > confidence(count):
            failures.append(f"{label}: typed newborn choices differ from the uniform non-base and non-void choices")
    result = copy.deepcopy(case)
    target = result["snapshots"][1]
    for value in target["genomes"]:
        value["id"] = mapping[value["id"]]
        value["graph"] = copy.deepcopy(original["graph"])
        value["geometry"] = copy.deepcopy(original["geometry"])
    for value in target["creatures"]:
        value["id"] = mapping.get(value["id"], value["id"])
        value["genomeId"] = mapping[value["genomeId"]]
    for obj in target["objects"]:
        if obj["id"] not in originals:
            obj["birth"]["cellType"] = 0
            for key in TYPE_FIELDS:
                obj.pop(key, None)
        obj["id"] = mapping.get(obj["id"], obj["id"])
        obj["cell"]["creatureId"] = mapping.get(obj["cell"]["creatureId"], obj["cell"]["creatureId"])
        if "constructor" in obj:
            value = obj["constructor"]["lastChild"]
            obj["constructor"]["lastChild"] = mapping.get(value, value)
        for bond in obj["connections"]:
            bond["target"] = mapping.get(bond["target"], bond["target"])
    for key in ("genomes", "creatures", "objects"):
        target[key].sort(key=lambda value: value["id"])
    return result, {"cellType": True, "statistics": {"birthTypes": types, "births": count}}


def normalizeCellTypeMutation(case, failures, label, rates):
    suffix, original = validateSource(case, rates)
    if suffix == "births":
        return normalizeTypeBirths(case, original, failures, label)
    final = case["snapshots"][1]
    if len(final["genomes"]) != 1 or final["genomes"][0]["id"] != 5:
        raise ValueError("Cell-type mutation changed its genome allocation")
    mutated = final["genomes"][0]
    probability = 0.5 if suffix == "partial" else 1
    delta, statistics = inspectTypes(original, mutated, probability, failures, label)
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {value["id"]: value for value in final["creatures"]}
    if set(objects) != {1, 2, 7} or set(creatures) != {4, 6}:
        raise ValueError("Cell-type mutation changed its expected birth population")
    checkCreature(creatures[4], 5, 7, 2, None, 17, 2, delta, suffix == "lineage", failures, label)
    checkCreature(creatures[6], 5, 8, 0, 4, 18, 1, delta, suffix == "lineage", failures, label)
    child = objects[7]
    if child["birth"]["cellType"] != 13 or child["cell"]["state"] != 2 or child.get("void") is not True \
            or child["birth"]["nodeIndex"] != 0 or child["birth"]["geneIndex"] != 0 or child["cell"]["creatureId"] != 6 \
            or child["usableEnergy"] != 100 or child["stiffness"] != 0.25 or child["color"] != 0 \
            or any(child["birth"].get(key) != value for key, value in original["genes"][0]["nodes"][0].items()):
        failures.append(f"{label}: unchanged void root did not retain its newborn template")
    if objects[1]["usableEnergy"] != 900 or final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: cell-type mutation changed the construction energy ledger")
    result = copy.deepcopy(case)
    if case["name"] in STOCHASTIC_CELL_TYPE_CASES:
        target = result["snapshots"][1]
        target["genomes"][0]["graph"] = copy.deepcopy(original["graph"])
        target["genomes"][0]["geometry"] = copy.deepcopy(original["geometry"])
        mean = probability * (2 - 1 / len(original["graph"]))
        for value in target["creatures"]:
            value["mutations"] = 3 + mean
            value["lineageMutations"] = 0.125 + mean
    statistics["mutationDelta"] = delta
    return result, {"cellType": True, "statistics": statistics}
