"""Check stable constructor reachability and gene reference repair independently."""

import copy
import math

from genome_morph_reference_validation import DEFAULT_TRANSITIONS

PRUNING_CASES = {"constructor_genome_prune_" + suffix for suffix in
                 ("disconnected", "injector", "memory", "shared", "void_constructor", "all_reachable")}


def constructor(target):
    return {"geneIndex": target, "separation": False, "provideEnergy": 0, "branches": 1, "concatenations": 1}


def initialGraph(suffix):
    def node(target=None):
        return {"cellType": 0, "constructor": constructor(target) if target is not None else None, "injector": None, "memory": None}
    graph = [[node(), node(2)], [node(3)], [node(), node(0)], [node(1)]]
    if suffix == "injector":
        for gene, target in ((0, 1), (2, 2)):
            graph[gene][0].update(cellType=5, injector=target)
    if suffix == "memory":
        for gene, signal in ((1, 0.25), (2, 0.75)):
            graph[gene][0].update(cellType=11, memory=[[signal] + [0] * 7])
    if suffix == "void_constructor":
        graph[2] = [node(3)]
        graph[2][0]["cellType"] = 13
        graph[3] = [node()]
    if suffix == "all_reachable":
        graph[0][1]["constructor"] = constructor(1)
        graph[1][0]["constructor"] = constructor(2)
        graph[2][1]["constructor"] = constructor(3)
        graph[3][0]["constructor"] = constructor(0)
    return graph


def validatePrunedGenome(case, failures, label, rates):
    suffix = case["name"].removeprefix("constructor_genome_prune_")
    if not case["deterministic"] or [snapshot["step"] for snapshot in case["snapshots"]] != [0, 1]:
        raise ValueError("Genome pruning requires the fixed deterministic schedule")
    if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": 0.25, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Genome pruning differs from its fixed mutation settings")
    initial, final = case["snapshots"]
    initialObjects = {obj["id"]: obj for obj in initial["objects"]}
    expectedObjects = {1, 2, 11, 12} if suffix == "shared" else {1, 2}
    if set(initialObjects) != expectedObjects or len(initial["genomes"]) != 1:
        raise ValueError("Genome pruning differs from its fixed seed population")
    original = initial["genomes"][0]
    graph = initialGraph(suffix)
    counts = [len(gene) for gene in graph]
    expectedGeometry = [{"shape": 0, "stiffness": 0.25 + 0.125 * i, "distance": 0.800000011920929,
                         "homogeneous": False, "colors": [0] * count, "restarts": [False] * count, "angles": [0] * count}
                        for i, count in enumerate(counts)]
    network = {"weights": [int(row == column) for row in range(12) for column in range(16)],
               "biases": [0] * 12, "activationFunctions": [2] * 12, "connectionWeights": [1, 0, 0, 0, 0, 0]}
    neuralGenes = []
    for i, count in enumerate(counts):
        value = copy.deepcopy(network)
        value["biases"][0] = 0.125 * i
        neuralGenes.append({"name": "Prune gene " + str(i), "nodes": [copy.deepcopy(value) for _ in range(count)]})
    if original.get("name") != "Pruning reference" or original.get("meta") is not True \
            or original["id"] != max(expectedObjects) + 1 or original["nodeCounts"] != counts \
            or original.get("graph") != graph or original.get("geometry") != expectedGeometry or original.get("genes") != neuralGenes \
            or original.get("resistance") is not False or original.get("frontAngle") != 0:
        raise ValueError("Genome pruning differs from its fixed authored graph or node templates")
    actualRates = original.get("mutationRates", [])
    if len(actualRates) != len(rates) or any(len(row) != len(expected) or any(not math.isclose(value, target, abs_tol=1e-7)
            for value, target in zip(row, expected)) for row, expected in zip(actualRates, rates)):
        raise ValueError("Genome pruning differs from the fixed 48 mutation settings")
    reachable = {0}
    pending = [0]
    while pending:
        for node in graph[pending.pop()]:
            target = node["constructor"]
            if target is not None and target["geneIndex"] not in reachable:
                reachable.add(target["geneIndex"])
                pending.append(target["geneIndex"])
    retained = sorted(reachable)
    mapping = {old: new for new, old in enumerate(retained)}
    expected = copy.deepcopy(original)
    parentId = initialObjects[1]["cell"]["creatureId"]
    first = max([original["id"]] + list(initialObjects) + [creature["id"] for creature in initial["creatures"]]) + 1
    expected["id"] = first
    for key in ("genes", "geometry", "nodeCounts", "graph"):
        expected[key] = [expected[key][i] for i in retained]
    for gene in expected["graph"]:
        for node in gene:
            if node["constructor"] is not None:
                node["constructor"]["geneIndex"] = mapping[node["constructor"]["geneIndex"]]
            if node["injector"] is not None:
                node["injector"] = mapping.get(node["injector"], 0)
    genomes = {genome["id"]: genome for genome in final["genomes"]}
    expectedGenomes = {first: expected}
    if suffix == "shared":
        expectedGenomes[original["id"]] = original
    if genomes != expectedGenomes:
        failures.append(f"{label}: pruning did not retain the exact reachable genes and repair their references")
    parents = {creature["id"]: creature for creature in initial["creatures"]}
    creatures = {creature["id"]: creature for creature in final["creatures"]}
    if set(creatures) != set(parents) | {first + 1}:
        failures.append(f"{label}: pruning changed constructor clone identities")
    for identity, generation, state, ancestor, nextId in ((parentId, 7, 2, None, 17), (first + 1, 8, 0, parentId, 18)):
        value = creatures.get(identity, {})
        fields = {"genomeId": first, "generation": generation, "mutationState": state, "ancestorId": ancestor,
                  "nextConstructionId": nextId, "lineageId": 11, "mutations": 3, "lineageMutations": 0.125,
                  "numCells": 2 if identity == parentId else 1}
        if any(value.get(key) != target for key, target in fields.items()):
            failures.append(f"{label}: pruning changed mutation accounting or creature inheritance")
    if suffix == "shared":
        passive = next(identity for identity in parents if identity != parentId)
        if creatures.get(passive, {}).get("genomeId") != original["id"]:
            failures.append(f"{label}: pruning changed a passive creature's shared genome")
    objects = {obj["id"]: obj for obj in final["objects"]}
    if set(objects) != expectedObjects | {first + 2}:
        failures.append(f"{label}: pruning changed birth identities")
        return
    child = objects[first + 2]
    if child["cell"]["creatureId"] != first + 1 or child["cell"]["state"] != 1 or child["usableEnergy"] != 100 \
            or child["stiffness"] != 0.25 or child["color"] != 0 or child["birth"]["geneIndex"] != 0 or child["birth"]["nodeIndex"] != 0 \
            or child["birth"]["cellType"] != graph[0][0]["cellType"] \
            or any(child["birth"].get(key) != value for key, value in network.items()):
        failures.append(f"{label}: newborn did not use the retained root template")
    if objects[1]["usableEnergy"] != 900 or final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: pruning changed the construction energy ledger")
