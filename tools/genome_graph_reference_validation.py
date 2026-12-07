"""Independent fixed-profile checks for CUDA's ordered genome graph cleanup."""

import copy
import math

from genome_morph_reference_validation import DEFAULT_TRANSITIONS
from genome_pruning_reference_validation import constructor

GRAPH_CASES = {"constructor_genome_graph_" + suffix for suffix in ("void_triangle", "void_remove", "root_replace", "void_fallback",
               "homogeneous", "cycle", "separation", "budget", "budget_cap", "budget_infinite")}


def graphProfile(suffix):
    def node(target=None, kind=0):
        return {"cellType": kind, "constructor": constructor(target) if target is not None else None, "injector": None, "memory": None}
    disconnected = [node(), node(kind=13), node()]
    if suffix == "void_triangle":
        graph = [[node() for _ in range(15)]]
        for index in (3, 8, 12):
            graph[0][index]["cellType"] = 13
        graph[0][5]["constructor"] = constructor(0)
        graph[0][9].update(cellType=11, constructor=constructor(0), memory=[[0.75] + [0] * 7])
    elif suffix == "void_remove":
        graph = [[node(), node(1)], disconnected]
    elif suffix in ("root_replace", "void_fallback", "homogeneous"):
        graph = [copy.deepcopy(disconnected)]
        if suffix == "root_replace":
            graph.append([node(kind=11)])
            graph[1][0]["memory"] = [[0.75] + [0] * 7]
        if suffix == "void_fallback":
            graph.append(copy.deepcopy(disconnected))
    elif suffix == "cycle":
        graph = [[node(), node(1)], [node(2)], [node(1), node(0)]]
    elif suffix == "separation":
        graph = [[node(), node(1), node(3), node(1)], [node(2)], [node()], [node()]]
        for gene in graph:
            for value in gene:
                if value["constructor"] is not None:
                    value["constructor"].update(separation=True, branches=7)
    else:
        graph = [[node(1)], [node(1), node()]]
        graph[0][0]["constructor"]["provideEnergy"] = 1
        if suffix == "budget_cap":
            graph[0][0]["constructor"].update(branches=255, concatenations=1000000)
        if suffix == "budget_infinite":
            graph[0][0]["constructor"].update(separation=True, branches=7, concatenations=2147483647)
    return graph


def expectedGraphGenome(suffix, rates):
    graph = graphProfile(suffix)
    counts = [len(gene) for gene in graph]
    network = {"weights": [int(row == column) for row in range(12) for column in range(16)], "biases": [0] * 12,
               "activationFunctions": [2] * 12, "connectionWeights": [1, 0, 0, 0, 0, 0]}
    genes = []
    for i, count in enumerate(counts):
        value = copy.deepcopy(network)
        value["biases"][0] = 0.125 * i
        genes.append({"name": "Graph gene " + str(i), "nodes": [copy.deepcopy(value) for _ in range(count)]})
    return {"id": 3, "name": "Gene graph reference", "resistance": False, "frontAngle": 0, "meta": True, "mutationRates": rates,
            "nodeCounts": counts, "graph": graph, "genes": genes,
            "geometry": [{"shape": int(suffix == "void_triangle"), "stiffness": 0.25 + 0.125 * i, "distance": 0.800000011920929,
                          "homogeneous": suffix == "homogeneous", "colors": [0] * count, "restarts": [False] * count, "angles": [0] * count}
                         for i, count in enumerate(counts)]}


def cleanExpectedGenome(original, suffix):
    expected = copy.deepcopy(original)
    expected["id"] = 5
    if suffix == "void_triangle":
        for index in (9, 10, 11):
            expected["graph"][0][index] = {"cellType": 13, "constructor": None, "injector": None, "memory": None}
    if suffix == "void_remove":
        for key in ("nodeCounts", "graph", "genes", "geometry"):
            expected[key] = expected[key][:1]
        expected["graph"][0][1]["constructor"] = None
    if suffix == "root_replace":
        for key in ("nodeCounts", "graph", "genes", "geometry"):
            expected[key] = expected[key][1:]
    if suffix == "void_fallback":
        for key in ("nodeCounts", "graph", "genes", "geometry"):
            expected[key] = expected[key][:1]
        expected["graph"][0][0]["cellType"] = 13
    if suffix == "cycle":
        expected["graph"][2][0]["constructor"] = None
    if suffix == "separation":
        expected["graph"][0][2]["constructor"]["separation"] = False
    if suffix.startswith("budget"):
        expected["graph"][1][0]["constructor"] = None
    return expected


def validateGenomeGraph(case, failures, label, rates):
    suffix = case["name"].removeprefix("constructor_genome_graph_")
    if not case["deterministic"] or [snapshot["step"] for snapshot in case["snapshots"]] != [0, 1]:
        raise ValueError("Genome graph cleanup requires its fixed deterministic schedule")
    if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": 0.25, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Genome graph cleanup has incorrect mutation settings")
    initial, final = case["snapshots"]
    original = expectedGraphGenome(suffix, rates)
    if len(initial["genomes"]) != 1:
        raise ValueError("Genome graph cleanup requires one authored genome")
    actual = copy.deepcopy(initial["genomes"][0])
    actualRates = actual.pop("mutationRates", [])
    expectedRates = original["mutationRates"]
    fixed = copy.deepcopy(original)
    fixed.pop("mutationRates")
    if actual != fixed or len(actualRates) != len(expectedRates) or any(len(row) != len(target) or any(
            not math.isclose(value, expected, abs_tol=1e-7) for value, expected in zip(row, target)) for row, target in zip(actualRates, expectedRates)):
        raise ValueError("Genome graph cleanup changed its fixed initial node graph, geometry, or neural templates")
    expected = cleanExpectedGenome(initial["genomes"][0], suffix)
    if final["genomes"] != [expected]:
        failures.append(f"{label}: genome graph cleanup differs from the fixed ordered repair result")
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {creature["id"]: creature for creature in final["creatures"]}
    if {obj["id"] for obj in initial["objects"]} != {1, 2} or {value["id"] for value in initial["creatures"]} != {4} \
            or set(objects) != {1, 2, 7} or set(creatures) != {4, 6}:
        failures.append(f"{label}: genome graph cleanup changed birth identities or population")
        return
    for identity, generation, state, ancestor, nextId in ((4, 7, 2, None, 17), (6, 8, 0, 4, 18)):
        fields = {"genomeId": 5, "generation": generation, "mutationState": state, "ancestorId": ancestor, "nextConstructionId": nextId,
                  "lineageId": 11, "mutations": 3, "lineageMutations": 0.125, "numCells": 2 if identity == 4 else 1}
        if any(creatures[identity].get(key) != value for key, value in fields.items()):
            failures.append(f"{label}: graph repair changed creature inheritance or mutation accounting")
    child = objects[7]
    rootType = expected["graph"][0][0]["cellType"]
    rootNetwork = expected["genes"][0]["nodes"][0]
    if child["cell"]["creatureId"] != 6 or child["cell"]["state"] != (2 if expected["nodeCounts"][0] == 1 else 1) \
            or child["stiffness"] != expected["geometry"][0]["stiffness"] or child["usableEnergy"] != 100 or child["color"] != 0 \
            or child["birth"]["cellType"] != rootType or child["birth"]["geneIndex"] != 0 or child["birth"]["nodeIndex"] != 0 \
            or any(child["birth"].get(key) != value for key, value in rootNetwork.items()):
        failures.append(f"{label}: newborn did not use the cleaned root's cell type, geometry, or network")
    reserve = 100000000 if suffix == "budget_cap" else 200 if suffix.startswith("budget") else 0
    sourceEnergy = 99999904 if suffix == "budget_cap" else 700 if suffix.startswith("budget") else 900
    if objects[1]["usableEnergy"] != sourceEnergy or child.get("reservedEnergy", 0) != reserve \
            or final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: graph cleanup used stale or uncapped transitive construction budgets")
    if suffix == "root_replace" and child.get("memory") != {"mode": 2, "mask": 65535, "readOnly": True, "entries": [[0.75] + [0] * 7]}:
        failures.append(f"{label}: replacement root did not receive its memory storage")
