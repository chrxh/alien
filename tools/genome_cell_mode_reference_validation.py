"""Validate mode selection and mode-only resets against fixed authored profiles."""

import copy
import math
import struct

from genome_morph_reference_validation import DEFAULT_TRANSITIONS, confidence, validateInitialGenome
from genome_void_reference_validation import rawNode
from genome_cell_type_reference_validation import checkCreature

CELL_MODE_CASES = {"constructor_genome_cell_mode_" + suffix for suffix in ("full", "partial", "binary", "lineage", "unaffected")}
STOCHASTIC_CELL_MODE_CASES = {"constructor_genome_cell_mode_full", "constructor_genome_cell_mode_partial"}
MODE_COUNTS = {2: 4, 3: 2, 4: 2, 6: 6, 7: 2, 8: 3, 11: 4, 12: 2}
MEMORY_VALUES = [0.25, -0.5, 0.75, 1, -1, 0.125, 0.5, -0.25]


def scalar(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def modeState(mode, common=(), parameters=()):
    return {"mode": mode, "common": list(common), "parameters": list(parameters)}


def profiles():
    result = [(13, modeState(None)), (0, modeState(None)), (1, modeState(None, [987])), (5, modeState(None, [0])),
              (9, modeState(None, [77])), (10, modeState(None, [scalar(0.23)]))]
    for mode, parameters in enumerate(([scalar(0.73)], [], [scalar(0.67), 5], [3, 19, 9, 1])):
        result.append((2, modeState(mode, [False, False, 7, 91], parameters)))
    for mode, period in enumerate((31, 53)):
        result.append((3, modeState(mode, [True, scalar(-0.37), scalar(0.91), 17], [period])))
    result.extend(((4, modeState(0, parameters=[7])), (4, modeState(1))))
    for mode in range(6):
        result.append((6, modeState(mode, parameters=[] if mode == 5 else [scalar(0.63), scalar(0.31)])))
    result.extend((7, modeState(mode)) for mode in range(2))
    for mode, parameters in enumerate(([], [11], [4, 23, 17, 2])):
        result.append((8, modeState(mode, parameters=parameters)))
    for mode, parameters in enumerate(([3], [False, 1], [False], [scalar(0.81)])):
        result.append((11, modeState(mode, [0x1357], parameters)))
    result.extend(((12, modeState(0, parameters=[7, False])), (12, modeState(1, parameters=[13, 1]))))
    return result


def sourceProfiles(suffix):
    result = []
    for kind, state in profiles():
        eligible = kind in MODE_COUNTS
        if suffix == "unaffected" and eligible:
            continue
        if suffix in ("binary", "lineage") and eligible and MODE_COUNTS[kind] != 2:
            continue
        result.extend([(kind, state)] * (512 if eligible and suffix in ("full", "partial") else 1))
    return result


def defaultParameters(kind, mode):
    return {
        2: [[scalar(0.05)], [], [scalar(0.05), 1023], [0, 0, 1023, 0]],
        3: [[100], [100]], 4: [[1023], []],
        6: [[scalar(0.2), scalar(0.8)]] * 3 + [[scalar(0.8), scalar(0.8)]] * 2 + [[]],
        7: [[], []], 8: [[], [1023], [0, 0, 1023, 0]],
        11: [[10], [True, 0], [True], [scalar(0.5)]], 12: [[15, True], [1023, 0]]
    }[kind][mode]


def sameState(value, expected):
    if isinstance(expected, bool):
        return type(value) is bool and value == expected
    if isinstance(expected, dict):
        return isinstance(value, dict) and value.keys() == expected.keys() and all(sameState(value[key], item) for key, item in expected.items())
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(sameState(item, target) for item, target in zip(value, expected))
    return type(value) is not bool and value == expected


def validateSource(case, rates, failures, label):
    suffix = case["name"].removeprefix("constructor_genome_cell_mode_")
    stochastic = case["name"] in STOCHASTIC_CELL_MODE_CASES
    if case["deterministic"] == stochastic or [snapshot["step"] for snapshot in case["snapshots"]] != [0, 1]:
        raise ValueError("Cell-mode mutation requires its fixed two-snapshot schedule")
    threshold = 0.25 if suffix == "lineage" else 1000
    if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": threshold, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Cell-mode mutation has different global settings")
    initial = case["snapshots"][0]
    if len(initial["genomes"]) != 1 or {obj["id"] for obj in initial["objects"]} != {1, 2} \
            or {value["id"] for value in initial["creatures"]} != {4}:
        raise ValueError("Cell-mode mutation changed the fixed source population")
    original = initial["genomes"][0]
    sources = sourceProfiles(suffix)
    graph = []
    for i, (kind, _) in enumerate(sources):
        node = rawNode(kind, (i + 1) % len(sources))
        if kind == 11:
            node["memory"] = [MEMORY_VALUES]
        graph.append([node])
    modes = [[state] for _, state in sources]
    geometry = [{"shape": 0, "stiffness": 0.25, "distance": scalar(0.8), "homogeneous": False,
                 "colors": [0], "restarts": [False], "angles": [0]} for _ in sources]
    validateInitialGenome(original, rates)
    if original["id"] != 3 or original.get("name") != "Cell mode mutation reference" or original.get("meta") is not True \
            or original.get("resistance") is not False or original.get("frontAngle") != 0 or original["nodeCounts"] != [1] * len(sources) \
            or original.get("graph") != graph or original.get("geometry") != geometry or not sameState(original.get("modes"), modes) \
            or [gene["name"] for gene in original["genes"]] != ["Cell mode gene " + str(i) for i in range(len(sources))]:
        raise ValueError("Cell-mode mutation changed its fixed authored graph, modes, attributes, or geometry")
    checkCreature(initial["creatures"][0], 3, 7, 0, None, 17, 2, 0, False, failures, label + ".initial")
    return suffix, original, sources


def inspectModes(original, mutated, sources, probability, failures, label):
    if mutated.keys() != original.keys() or mutated.get("id") != 5 \
            or any(mutated[key] != value for key, value in original.items() if key not in ("id", "modes")) \
            or len(mutated.get("modes", [])) != len(sources):
        raise ValueError("Cell-mode mutation changed its genome allocation, graph, stored memory, geometry, or neural networks")
    histograms = {}
    selected = 0
    eligible = 0
    for i, (kind, old) in enumerate(sources):
        values = mutated["modes"][i]
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("Cell-mode mutation changed its one-node gene profile")
        new = values[0]
        if kind not in MODE_COUNTS:
            if not sameState(new, old):
                failures.append(f"{label}: a cell type without modes was mutated")
            continue
        eligible += 1
        count = MODE_COUNTS[kind]
        record = histograms.setdefault((kind, old["mode"]), {"cellType": kind, "mode": old["mode"], "nodes": 0,
                                                            "selected": 0, "transitions": [0] * count})
        record["nodes"] += 1
        mode = new.get("mode") if isinstance(new, dict) else None
        if type(mode) is not int or not 0 <= mode < count:
            raise ValueError("Cell-mode mutation selected a mode outside its own cell type")
        if mode == old["mode"]:
            if probability == 1 or not sameState(new, old):
                failures.append(f"{label}: mode mutation omitted full selection or changed an unselected node")
            continue
        selected += 1
        record["selected"] += 1
        record["transitions"][mode] += 1
        if not sameState(new, modeState(mode, old["common"], defaultParameters(kind, mode))):
            failures.append(f"{label}: selected mode did not reset mode data or preserve common attributes")
    for (kind, oldMode), record in histograms.items():
        if abs(record["selected"] / record["nodes"] - probability) > confidence(record["nodes"]):
            failures.append(f"{label}: per-source mode selection frequency differs from its configured probability")
        if record["selected"]:
            for mode, amount in enumerate(record["transitions"]):
                expected = 0 if mode == oldMode else 1 / (MODE_COUNTS[kind] - 1)
                if abs(amount / record["selected"] - expected) > confidence(record["selected"]):
                    failures.append(f"{label}: conditional target modes differ from uniform choices excluding the source")
    for kind, count in MODE_COUNTS.items():
        records = [record for (source, _), record in histograms.items() if source == kind]
        total = sum(record["selected"] for record in records)
        if not total:
            continue
        for mode in range(count):
            observed = sum(record["transitions"][mode] for record in records) / total
            expected = sum(record["selected"] for record in records if record["mode"] != mode) / ((count - 1) * total)
            if abs(observed - expected) > confidence(total):
                failures.append(f"{label}: combined mode transitions differ from their conditional target distribution")
    return selected / len(sources), {"sourceModes": list(histograms.values()), "eligibleNodes": eligible, "selectedNodes": selected}


def normalizeCellModeMutation(case, failures, label, rates):
    suffix, original, sources = validateSource(case, rates, failures, label)
    final = case["snapshots"][1]
    if len(final["genomes"]) != 1:
        raise ValueError("Cell-mode mutation requires one changed genome")
    probability = 0.5 if suffix == "partial" else 1
    delta, statistics = inspectModes(original, final["genomes"][0], sources, probability, failures, label)
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {value["id"]: value for value in final["creatures"]}
    if set(objects) != {1, 2, 7} or set(creatures) != {4, 6}:
        raise ValueError("Cell-mode mutation changed its birth population")
    checkCreature(creatures[4], 5, 7, 2, None, 17, 2, delta, suffix == "lineage", failures, label)
    checkCreature(creatures[6], 5, 8, 0, 4, 18, 1, delta, suffix == "lineage", failures, label)
    child = objects[7]
    if child["birth"]["cellType"] != 13 or child["cell"]["state"] != 2 or child.get("void") is not True \
            or child["birth"]["geneIndex"] != 0 or child["birth"]["nodeIndex"] != 0 or child["cell"]["creatureId"] != 6 \
            or child["usableEnergy"] != 100 or child["stiffness"] != 0.25 or child["color"] != 0 \
            or any(child["birth"].get(key) != value for key, value in original["genes"][0]["nodes"][0].items()):
        failures.append(f"{label}: cell-mode mutation changed the unchanged void-root birth")
    if objects[1]["usableEnergy"] != 900 or final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: cell-mode mutation changed its construction energy ledger")
    normalized = copy.deepcopy(case)
    if case["name"] in STOCHASTIC_CELL_MODE_CASES:
        target = normalized["snapshots"][1]
        target["genomes"][0]["modes"] = copy.deepcopy(original["modes"])
        mean = probability * statistics["eligibleNodes"] / len(sources)
        for value in target["creatures"]:
            value["mutations"] = 3 + mean
            value["lineageMutations"] = 0.125 + mean
    statistics["mutationDelta"] = delta
    return normalized, {"cellMode": True, "statistics": statistics}
