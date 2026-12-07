"""Validate genome allocation and neural mutations independently of backend agreement."""

import bisect
import copy
import math

from genome_morph_reference_validation import MORPH_CASES, STOCHASTIC_MORPH_CASES, DEFAULT_TRANSITIONS, normalizeMorphMutation, compareMorphSamples
from genome_pruning_reference_validation import PRUNING_CASES, validatePrunedGenome
from genome_graph_reference_validation import GRAPH_CASES, validateGenomeGraph
from genome_void_reference_validation import VOID_CASES, STOCHASTIC_VOID_CASES, normalizeVoidMutation
from genome_cell_type_reference_validation import CELL_TYPE_CASES, STOCHASTIC_CELL_TYPE_CASES, normalizeCellTypeMutation

from genome_cell_mode_reference_validation import CELL_MODE_CASES, STOCHASTIC_CELL_MODE_CASES, normalizeCellModeMutation

from genome_cell_property_reference_validation import CELL_PROPERTY_CASES, normalizeCellPropertyMutation

GENOME_SUFFIXES = {"copy_root", "copy_memory", "copy_separation", "copy_shared", "copy_lineage", "copy_in_progress",
                   "neurons", "connections", "activation", "divergent", "divergent_inflow"}
GENOME_CASES = {"constructor_genome_" + suffix for suffix in GENOME_SUFFIXES} | MORPH_CASES | PRUNING_CASES | GRAPH_CASES | VOID_CASES | CELL_TYPE_CASES | CELL_MODE_CASES | CELL_PROPERTY_CASES
NEURAL_MUTATION_CASES = {"constructor_genome_" + suffix for suffix in ("neurons", "connections", "activation")}
STOCHASTIC_GENOME_CASES = NEURAL_MUTATION_CASES | STOCHASTIC_MORPH_CASES | STOCHASTIC_VOID_CASES | STOCHASTIC_CELL_TYPE_CASES | STOCHASTIC_CELL_MODE_CASES | CELL_PROPERTY_CASES
NETWORK_FIELDS = {"weights": 192, "biases": 12, "activationFunctions": 12, "connectionWeights": 6}


def normalCdf(value, sigma):
    return (1 + math.erf(value / (sigma * math.sqrt(2)))) / 2


def distribution(values, sigma, quantum, failures, path):
    if not values:
        raise ValueError(f"{path}: missing mutation samples")
    ordered = sorted(values)
    maximum = 0
    for value in set(ordered):
        lower = normalCdf(value - quantum / 2, sigma) if quantum else normalCdf(value, sigma)
        upper = normalCdf(value + quantum / 2, sigma) if quantum else lower
        maximum = max(maximum, abs(bisect.bisect_left(ordered, value) / len(values) - lower),
                      abs(bisect.bisect_right(ordered, value) / len(values) - upper))
    mean = math.fsum(values) / len(values)
    second = math.fsum(value * value for value in values) / len(values)
    limit = math.sqrt(math.log(2e6) / (2 * len(values)))
    if maximum > limit or abs(mean) > 6 * sigma / math.sqrt(len(values)) + quantum / 2 \
            or abs(second - sigma * sigma) > 6 * sigma * sigma * math.sqrt(2 / len(values)) + quantum * quantum:
        failures.append(f"{path}: mutation samples differ from the fixed Gaussian distribution")
    return {"count": len(values), "mean": mean, "secondMoment": second, "theoreticalKsStatistic": maximum, "theoreticalKsLimit": limit}


def expectedRates(suffix):
    rates = [[0, 0.05, 0.05, 0.05], [0, 0.05], [0, 0.05, 0.05], [0, 0.2, 0.2], [0, 0.05, 0.05, 0.05],
             [0, 0.5, 0.5, 0.5], [0, 0.5], [0, 0.5, 0.5], [0, 1, 0.5], [0, 0, 0.5, 0.5], [0] * 16]
    if suffix == "neurons":
        rates[0] = [1, 0.15, 0.1, 0]
    if suffix == "connections":
        rates[1] = [1, 0.1]
    if suffix == "activation":
        rates[0] = rates[5] = [1, 0, 0, 1]
    if suffix.startswith("geometry_"):
        rates[3] = [1, 0.1 if suffix == "geometry_stiffness" else 10 if suffix == "geometry_clamp" else 0,
                    0 if suffix in ("geometry_stiffness", "geometry_clamp") else 1]
        if suffix == "geometry_double":
            rates[8] = [1, 0, 1]
    if suffix.startswith("customization_"):
        rates[10][2] = 1
    if suffix.startswith("void_"):
        rates[10][3] = 0 if suffix in ("void_homogeneous_memory", "void_homogeneous_hidden") else 0.5 if suffix == "void_probability" else 1
    if suffix.startswith("cell_type_"):
        rates[10][1] = 0.5 if suffix == "cell_type_partial" else 1
    if suffix.startswith("cell_mode_"):
        rates[10][0] = 0.5 if suffix == "cell_mode_partial" else 1
    if suffix.startswith("cell_properties_"):
        name = suffix.removeprefix("cell_properties_")
        probability = 0.5 if name in ("enum_partial", "numeric_partial") else 1
        sigma = 0 if name.startswith("enum_") else 0.05 if name in ("numeric_partial", "numeric_second") else 2 if name == "memory" else 64 if name == "memory_clamp" else 0.1
        enumProbability = 0.5 if name == "enum_bits" else 1 if name.startswith("enum_") else 0
        rates[7 if name == "numeric_second" else 2] = [probability, sigma, enumProbability]
        if name == "enum_double":
            rates[7] = rates[2][:]
    return rates


def validateNetwork(network, path):
    if set(network) != set(NETWORK_FIELDS) or any(len(network[key]) != size for key, size in NETWORK_FIELDS.items()):
        raise ValueError(f"{path}: incomplete genome neural network")
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for key in NETWORK_FIELDS for value in network[key]):
        raise ValueError(f"{path}: nonfinite genome neural network")
    if any(type(value) is not int or not 0 <= value < 6 for value in network["activationFunctions"]):
        raise ValueError(f"{path}: invalid genome activation function")
    if any(not -4 <= value <= 127 / 32 or not math.isclose(value * 32, round(value * 32), abs_tol=1e-6)
           for value in network["weights"]):
        raise ValueError(f"{path}: genome weights are not signed quantized values")


def validateDivergentGenome(case, failures, label):
    inflow = case["name"].endswith("_inflow")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if not case["deterministic"] or set(snapshots) != {0, 1, 7, 13}:
        raise ValueError("Divergent-genome construction requires its fixed schedule")
    initial = snapshots[0]
    originals = {obj["id"]: obj for obj in initial["objects"]}
    creatures = {creature["id"]: creature for creature in initial["creatures"]}
    genomes = {genome["id"]: genome for genome in initial["genomes"]}
    if set(originals) != {1, 2, 50} or set(genomes) != {51, 52} or set(creatures) != {53, 54} \
            or creatures[53]["genomeId"] != 51 or creatures[54]["genomeId"] != 52 or creatures[54]["ancestorId"] != 53 \
            or genomes[51]["nodeCounts"] != [2] or genomes[52]["nodeCounts"] != ([3, 2] if inflow else [3]):
        raise ValueError("Divergent-genome construction has a different initial allocation")
    network = genomes[52]["genes"][0]["nodes"]
    if network[1]["biases"][0] != 0.75 or network[2]["biases"][0] != 0.5:
        raise ValueError("Divergent offspring must retain its independently authored neural biases")
    expectedInitialEnergy = 800 if inflow else 1200
    for step, snapshot in snapshots.items():
        path = f"{label}.{case['name']}.step{step}"
        count = 0 if step == 0 else min(2, max(0, (step + 5) // 6 - int(inflow)))
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        current = {creature["id"]: creature for creature in snapshot["creatures"]}
        if set(objects) != {1, 2, 50} | set(range(55, 55 + count)) or set(current) != {53, 54} or snapshot["genomes"] != initial["genomes"]:
            failures.append(f"{path}: divergent offspring allocation or immutable genomes differ")
            continue
        for identity, creature in current.items():
            expected = copy.deepcopy(creatures[identity])
            expected["numCells"] += count if identity == 54 else 0
            expected["headUpdateId"] += int(step > 0)
            if creature != expected:
                failures.append(f"{path}: divergent offspring creature metadata differs")
        if objects[1]["constructor"] != {"geneIndex": 0, "offspring": int(count == 2), "lastChild": 54 + count if count else 50}:
            failures.append(f"{path}: constructor finished against its parent's genome instead of its offspring's")
        if inflow and step == 1 and (snapshot["externalEnergy"] != 0 or objects[1].get("reservedEnergy") != 300):
            failures.append(f"{path}: construction-time energy recheck did not request the required external grant")
        total = math.fsum(obj["usableEnergy"] + obj["energy"] + obj.get("reservedEnergy", 0) for obj in objects.values()) + snapshot["externalEnergy"]
        if snapshot["energies"] or not math.isclose(total, expectedInitialEnergy, abs_tol=0.002):
            failures.append(f"{path}: divergent construction violated its energy ledger")
        expectedEdges = {(1, 2), (1, 50)}
        previous = 50
        for i in range(count):
            identity = 55 + i
            obj = objects[identity]
            metadata = obj.get("birth", {})
            expectedType = 11 if i == 0 else 0
            if obj["cell"]["creatureId"] != 54 or any(metadata.get(key) != value for key, value in (
                    ("geneIndex", 0), ("nodeIndex", i + 1), ("concatenation", 0), ("branch", 0), ("constructionId", 17), ("cellType", expectedType))) \
                    or any(metadata.get(key) != network[i + 1][key] for key in NETWORK_FIELDS) \
                    or not math.isclose(obj["stiffness"], 0.6, abs_tol=1e-6):
                failures.append(f"{path}: newborn used the parent's template instead of its offspring's template")
            if inflow and i == 0 and obj.get("reservedEnergy") != 200:
                failures.append(f"{path}: newborn constructor did not receive its offspring-genome reserve")
            expectedEdges.discard(tuple(sorted((1, previous))))
            expectedEdges.add(tuple(sorted((previous, identity))))
            expectedEdges.add((1, identity))
            previous = identity
        edges = set()
        for identity, obj in objects.items():
            bonds = obj["connections"]
            if bonds and not math.isclose(sum(bond["angle"] for bond in bonds), 360, abs_tol=0.001):
                failures.append(f"{path}: divergent offspring cyclic angles differ")
            for bond in bonds:
                target = bond["target"]
                if target not in objects or not any(reverse["target"] == identity for reverse in objects[target]["connections"]):
                    failures.append(f"{path}: divergent offspring has a nonreciprocal bond")
                if identity >= 55 or target >= 55:
                    distance = 1 if identity == 1 or target == 1 else 1.25
                    if not math.isclose(bond["distance"], distance, abs_tol=1e-6):
                        failures.append(f"{path}: newborn used the parent's connection distance")
                edges.add(tuple(sorted((identity, target))))
        if edges != expectedEdges:
            failures.append(f"{path}: divergent offspring branch topology differs")


def normalizeGenomeMutation(case, failures, label):
    suffix = case["name"].removeprefix("constructor_genome_")
    if case["name"] in CELL_PROPERTY_CASES:
        return normalizeCellPropertyMutation(case, failures, label, expectedRates(suffix))
    if case["name"] in CELL_MODE_CASES:
        return normalizeCellModeMutation(case, failures, label, expectedRates(suffix))
    if case["name"] in CELL_TYPE_CASES:
        return normalizeCellTypeMutation(case, failures, label, expectedRates(suffix))
    if case["name"] in VOID_CASES:
        return normalizeVoidMutation(case, failures, label, expectedRates(suffix))
    if case["name"] in GRAPH_CASES:
        validateGenomeGraph(case, failures, label, expectedRates(suffix))
        return copy.deepcopy(case), {"statistics": {}, "samples": {key: [] for key in ("weights", "biases", "connections")}}
    if case["name"] in PRUNING_CASES:
        validatePrunedGenome(case, failures, label, expectedRates(suffix))
        return copy.deepcopy(case), {"statistics": {}, "samples": {key: [] for key in ("weights", "biases", "connections")}}
    if case["name"] in MORPH_CASES:
        return normalizeMorphMutation(case, failures, label, expectedRates(suffix))
    if suffix in ("divergent", "divergent_inflow"):
        validateDivergentGenome(case, failures, label)
        return copy.deepcopy(case), {"statistics": {}, "samples": {key: [] for key in ("weights", "biases", "connections")}}
    stochastic = case["name"] in NEURAL_MUTATION_CASES
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != ({0, 1} if stochastic else {0, 1, 7, 13}) or case["deterministic"] == stochastic:
        raise ValueError("Genome mutation reference has an invalid execution schedule")
    settings = case.get("cellFunctions", {}).get("genomeMutation", {})
    if settings != {"lineageThreshold": 1000 if stochastic else 0.25, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
        raise ValueError("Genome mutation reference differs from the fixed global settings")
    initial = snapshots[0]
    initialObjects = {obj["id"]: obj for obj in initial["objects"]}
    expectedInitialIds = {1, 2, 11, 12} if suffix == "copy_shared" else {1, 2}
    if set(initialObjects) != expectedInitialIds or len(initial["genomes"]) != 1:
        raise ValueError("Genome mutation reference has an invalid seed")
    original = initial["genomes"][0]
    parentId = initialObjects[1]["cell"]["creatureId"]
    parents = {creature["id"]: creature for creature in initial["creatures"]}
    if set(parents) != ({parentId, parentId + 1} if suffix == "copy_shared" else {parentId}) \
            or original["id"] != max(expectedInitialIds) + 1 or parentId != original["id"] + 1:
        raise ValueError("Genome mutation reference has invalid initial identities")
    nodes = 256 if stochastic else 3 if suffix == "copy_root" else 2
    referenceRates = expectedRates(suffix)
    if original.get("name") != "Genome allocation reference" or original.get("meta") is not True \
            or original["nodeCounts"] != [nodes] or len(original.get("genes", [])) != 1 \
            or original["genes"][0].get("name") != "Root gene" or len(original["genes"][0].get("nodes", [])) != nodes:
        raise ValueError("Genome mutation reference has an invalid authored genome")
    actualRates = original.get("mutationRates", [])
    if len(actualRates) != len(referenceRates) or any(len(actual) != len(expected)
            or any(not math.isclose(a, b, abs_tol=1e-7) for a, b in zip(actual, expected))
            for actual, expected in zip(actualRates, referenceRates)):
        raise ValueError("Genome mutation reference differs from the fixed 48 mutation settings")
    baseNetwork = {"weights": [int(row == col) for row in range(12) for col in range(16)], "biases": [0] * 12,
                   "activationFunctions": [2] * 12, "connectionWeights": [1, 0, 0, 0, 0, 0]}
    if any(network != baseNetwork for network in original["genes"][0]["nodes"]):
        raise ValueError("Genome mutation reference has a different initial neural network")
    firstId = max(set(initialObjects) | set(parents) | {original["id"]}) + 1
    changedGenome = suffix != "copy_in_progress"
    genomeId = firstId if changedGenome else original["id"]
    childCreature = firstId + int(changedGenome)
    mutated = copy.deepcopy(case)
    samples = {"weights": [], "biases": [], "connections": [], "clippedConnections": [], "activation": []}
    statistics = {}
    for snapshot, normalized in zip(case["snapshots"], mutated["snapshots"]):
        step = snapshot["step"]
        path = f"{label}.{case['name']}.step{step}"
        count = 0 if step == 0 else min((step + 5) // 6, nodes) if suffix != "copy_separation" else (step + 5) // 6
        births = []
        nextId = childCreature
        for i in range(count):
            if i == 0 or (suffix == "copy_separation" and i % nodes == 0):
                offspring = nextId
                nextId += 1
            births.append({"id": nextId, "creature": offspring, "node": i % nodes})
            nextId += 1
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        creatures = {creature["id"]: creature for creature in snapshot["creatures"]}
        genomes = {genome["id"]: genome for genome in snapshot["genomes"]}
        expectedGenomes = {original["id"]} if step == 0 else {genomeId} | ({original["id"]} if suffix == "copy_shared" else set())
        if set(objects) != set(initialObjects) | {birth["id"] for birth in births} \
                or set(creatures) != set(parents) | {birth["creature"] for birth in births} or set(genomes) != expectedGenomes:
            failures.append(f"{path}: genome allocation, creature, or cell identities differ from the fixed schedule")
            continue
        current = genomes[genomeId] if step else original
        if step and suffix == "copy_shared" and genomes[original["id"]] != original:
            failures.append(f"{path}: cloning changed the genome still shared by a passive creature")
        for key in ("name", "meta", "mutationRates", "nodeCounts", "frontAngle", "resistance"):
            if current.get(key) != original.get(key):
                failures.append(f"{path}: copied genome metadata {key} differs")
        if len(current.get("genes", [])) != 1 or current["genes"][0].get("name") != "Root gene" \
                or len(current["genes"][0].get("nodes", [])) != nodes:
            raise ValueError(f"{path}: copied genome has incomplete genes or nodes")
        for nodeIndex, network in enumerate(current["genes"][0]["nodes"]):
            validateNetwork(network, path)
            for key in NETWORK_FIELDS:
                selected = (suffix == "neurons" and key in ("weights", "biases")) \
                    or (suffix == "connections" and key == "connectionWeights") or (suffix == "activation" and key == "activationFunctions")
                if (step == 0 or not selected) and network[key] != baseNetwork[key]:
                    failures.append(f"{path}: mutation changed an unselected neural field")
            if stochastic and step:
                if suffix == "neurons":
                    samples["weights"].extend(value for i, value in enumerate(network["weights"]) if i // 16 != i % 16)
                    samples["biases"].extend(network["biases"])
                    if any(not -2 <= value <= 2 for value in network["weights"] + network["biases"]):
                        failures.append(f"{path}: mutated neurons exceeded their clamp limits")
                elif suffix == "connections":
                    samples["connections"].extend(network["connectionWeights"][1:])
                    samples["clippedConnections"].append(network["connectionWeights"][0] - 1)
                    if any(not -1 <= value <= 1 for value in network["connectionWeights"]):
                        failures.append(f"{path}: mutated connection weights exceeded their clamp limits")
                else:
                    samples["activation"].extend(network["activationFunctions"])
        parent = creatures[parentId]
        delta = parent["mutations"] - 3
        expectedDelta = (0.25 if suffix == "neurons" else 0.1) * math.sqrt(2 / math.pi) if suffix in ("neurons", "connections") else 2 if suffix == "activation" else 0
        if step == 0:
            expectedDelta = 0
        tolerance = 0.012 if suffix in ("neurons", "connections") and step else 0.001 if suffix == "activation" and step else 1e-6
        if not math.isfinite(delta) or abs(delta - expectedDelta) > tolerance:
            failures.append(f"{path}: accumulated mutation counter differs from the fixed operator expectation")
        lineage = 12 if suffix == "copy_lineage" and step else 11
        lineageMutations = 0 if suffix == "copy_lineage" and step else (1 if suffix == "copy_lineage" else 0.125) + delta
        for identity, creature in creatures.items():
            passive = suffix == "copy_shared" and identity == parentId + 1
            isParent = identity == parentId
            members = [birth for birth in births if birth["creature"] == identity]
            expected = {"genomeId": original["id"] if passive or step == 0 else genomeId, "generation": 7 if identity in parents else 8,
                        "lineageId": 11 if passive else lineage, "mutations": 3 if passive else parent["mutations"],
                        "lineageMutations": 0.125 if passive else lineageMutations, "numCells": 2 if identity in parents else len(members),
                        "ancestorId": None if identity in parents else parentId, "nextConstructionId": 23 if passive else 17 if isParent else 18,
                        "resistance": False, "mutationState": 2 if passive or (isParent and step) else (1 if suffix == "copy_in_progress" else 0) if isParent else 0}
            if any(((not math.isfinite(creature.get(key, math.inf)) or abs(creature.get(key, math.inf) - value) > 1e-6) if key in ("mutations", "lineageMutations")
                    else creature.get(key) != value) for key, value in expected.items()):
                failures.append(f"{path}: genome mutation changed creature ancestry, counters, or inherited metadata")
        if objects[1]["constructor"] != {"geneIndex": 0, "offspring": count // nodes,
                                         "lastChild": births[-1]["id"] if births else None}:
            failures.append(f"{path}: copied-genome constructor progress differs")
        energy = math.fsum(obj["usableEnergy"] + obj["energy"] + obj.get("reservedEnergy", 0) for obj in objects.values())
        if snapshot["energies"] or snapshot["externalEnergy"] != 0 or not math.isclose(energy, 1000 + 100 * (len(initialObjects) - 1), abs_tol=0.002):
            failures.append(f"{path}: genome allocation or mutation changed the construction energy ledger")
        expectedEdges = {(1, 2)} | ({(11, 12)} if suffix == "copy_shared" else set())
        previous = None
        for birth in births:
            obj = objects[birth["id"]]
            metadata = obj.get("birth", {})
            network = current["genes"][0]["nodes"][birth["node"]]
            if set(metadata) != set(NETWORK_FIELDS) | {"geneIndex", "nodeIndex", "concatenation", "branch", "constructionId", "cellType"} \
                    or obj["cell"]["creatureId"] != birth["creature"] or obj["cell"]["headCell"] != (birth["node"] == 0) \
                    or any(metadata.get(key) != value for key, value in (("geneIndex", 0), ("nodeIndex", birth["node"]),
                        ("concatenation", 0), ("branch", 0), ("constructionId", 17), ("cellType", 11 if suffix == "copy_memory" and birth["node"] == 0 else 0))) \
                    or any(metadata.get(key) != network[key] for key in NETWORK_FIELDS):
                failures.append(f"{path}: newborn did not use its copied or mutated genome template")
            if birth["node"] != 0:
                expectedEdges.discard(tuple(sorted((1, previous))))
                expectedEdges.add(tuple(sorted((previous, birth["id"]))))
            if suffix != "copy_separation" or birth["node"] + 1 != nodes:
                expectedEdges.add(tuple(sorted((1, birth["id"]))))
            previous = birth["id"]
        edges = set()
        for identity, obj in objects.items():
            bonds = obj["connections"]
            if len(bonds) > 6 or len({bond["target"] for bond in bonds}) != len(bonds) \
                    or (bonds and not math.isclose(sum(bond["angle"] for bond in bonds), 360, abs_tol=0.001)):
                failures.append(f"{path}: invalid copied-genome bond capacity or cyclic angles")
            for bond in bonds:
                target = bond["target"]
                if target not in objects or not any(reverse["target"] == identity for reverse in objects[target]["connections"]):
                    failures.append(f"{path}: copied-genome bond is not reciprocal")
                if (identity not in initialObjects or target not in initialObjects) and not math.isclose(bond["distance"], 0.8, abs_tol=1e-6):
                    failures.append(f"{path}: copied-genome bond rest length differs")
                edges.add(tuple(sorted((identity, target))))
        if edges != expectedEdges:
            failures.append(f"{path}: copied-genome branch or separation topology differs")
        if stochastic and step:
            statistics["accumulatedMutationDelta"] = delta
            for creature in normalized["creatures"]:
                creature["mutations"] = 3 + expectedDelta
                creature["lineageMutations"] = 0.125 + expectedDelta
            for genome in normalized["genomes"]:
                genome["genes"][0]["nodes"] = copy.deepcopy(original["genes"][0]["nodes"])
            for obj in normalized["objects"]:
                if obj["id"] not in initialObjects:
                    for key in NETWORK_FIELDS:
                        obj["birth"][key] = copy.deepcopy(baseNetwork[key])
    if suffix == "neurons":
        statistics["weights"] = distribution(samples["weights"], 0.15, 1 / 32, failures, label + ".weights")
        statistics["biases"] = distribution(samples["biases"], 0.1, 0, failures, label + ".biases")
    if suffix == "connections":
        statistics["connections"] = distribution(samples["connections"], 0.1, 0, failures, label + ".connections")
        clipped = samples["clippedConnections"]
        if not clipped or any(value > 0 for value in clipped) or abs(math.fsum(clipped) / len(clipped) + 0.1 / math.sqrt(2 * math.pi)) > 0.02 \
                or abs(sum(value == 0 for value in clipped) / len(clipped) - 0.5) > 0.15:
            failures.append(f"{label}: connection mutation differs from the expected upper-clamp distribution")
    if suffix == "activation":
        values = samples["activation"]
        if len(values) != nodes * 12 or any(abs(values.count(value) / len(values) - 1 / 6) > 0.05 for value in range(6)):
            failures.append(f"{label}: activation-function mutations differ from the uniform enum distribution")
        statistics["activationCounts"] = [values.count(value) for value in range(6)]
    return mutated, {"statistics": statistics, "samples": samples}


def compareGenomeMutationSamples(reference, candidate, failures):
    if reference.get("cellProperty"):
        return {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    if reference.get("cellMode"):
        return {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    if reference.get("cellType"):
        return {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    if reference.get("void"):
        return {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    if reference.get("morph") or candidate.get("morph"):
        return compareMorphSamples(reference, candidate, failures)
    report = {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    for key in ("weights", "biases", "connections"):
        left = sorted(reference["samples"][key])
        right = sorted(candidate["samples"][key])
        if not left and not right:
            continue
        if not left or not right:
            failures.append(f"{key}: mutation sample populations differ")
            continue
        statistic = max(abs(bisect.bisect_right(left, value) / len(left) - bisect.bisect_right(right, value) / len(right)) for value in set(left + right))
        limit = max(0.02, math.sqrt(math.log(2e6) * (len(left) + len(right)) / (2 * len(left) * len(right))))
        report[key + "KsStatistic"] = statistic
        report[key + "KsLimit"] = limit
        if statistic > limit:
            failures.append(f"{key}: CUDA and Metal mutation distributions differ")
    return report
