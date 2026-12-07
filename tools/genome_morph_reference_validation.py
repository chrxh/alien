"""Independent geometry and genome-wide customization mutation checks."""

import bisect
import copy
import math

GEOMETRY_MUTATION_CASES = {"constructor_genome_geometry_" + suffix for suffix in ("enum", "stiffness", "clamp", "single", "double")}
CUSTOMIZATION_CASES = {"constructor_genome_customization_" + suffix for suffix in ("forced", "blocked", "unused", "cohort")}
MORPH_CASES = GEOMETRY_MUTATION_CASES | CUSTOMIZATION_CASES
STOCHASTIC_MORPH_CASES = GEOMETRY_MUTATION_CASES | {"constructor_genome_customization_cohort"}
DEFAULT_TRANSITIONS = [1023 ^ (1 << color) for color in range(10)]


def confidence(count):
    return math.sqrt(math.log(2e6) / (2 * count))


def validateInitialGenome(genome, rates):
    actual = genome.get("mutationRates", [])
    if len(actual) != len(rates) or any(len(row) != len(expected)
            or any(not math.isclose(value, target, abs_tol=1e-7) for value, target in zip(row, expected)) for row, expected in zip(actual, rates)):
        raise ValueError("Morph mutation rates differ from the fixed 48-field profile")
    network = {"weights": [int(row == column) for row in range(12) for column in range(16)], "biases": [0] * 12,
               "activationFunctions": [2] * 12, "connectionWeights": [1, 0, 0, 0, 0, 0]}
    if len(genome.get("genes", [])) != len(genome["nodeCounts"]):
        raise ValueError("Morph mutation is missing its authored neural genes")
    for gene, count in zip(genome["genes"], genome["nodeCounts"]):
        if len(gene.get("nodes", [])) != count or any(node != network for node in gene["nodes"]):
            raise ValueError("Morph mutation changed its initial neural networks")


def compareMorphSamples(reference, candidate, failures):
    result = {"reference": reference["statistics"], "candidate": candidate["statistics"]}
    left = sorted(reference.get("stiffness", []))
    right = sorted(candidate.get("stiffness", []))
    if left or right:
        if not left or not right:
            failures.append("Geometry mutation sample counts differ")
        else:
            statistic = max(abs(bisect.bisect_right(left, value) / len(left) - bisect.bisect_right(right, value) / len(right)) for value in set(left + right))
            limit = math.sqrt(math.log(2e6) * (len(left) + len(right)) / (2 * len(left) * len(right)))
            result.update(stiffnessKsStatistic=statistic, stiffnessKsLimit=limit)
            if statistic > limit:
                failures.append("CUDA and Metal stiffness mutation distributions differ")
    return result


def inspectColorChange(before, after, transitions, failures, path):
    used = sorted({color for gene in before for color in gene["colors"]})
    replacements = set()
    for source, target in zip(before, after):
        for old, new in zip(source["colors"], target["colors"]):
            if type(new) is not int or not 0 <= new < 10:
                raise ValueError(f"{path}: invalid mutated customization")
            if old != new:
                replacements.add((old, new))
    if not replacements:
        if any(transitions[source] & ~(1 << source) for source in used):
            failures.append(f"{path}: permitted genome-wide customization mutation was omitted")
        return None
    if len(replacements) != 1:
        failures.append(f"{path}: customization changed more than one used color")
        return None
    source, target = next(iter(replacements))
    if not transitions[source] & (1 << target):
        failures.append(f"{path}: customization used a disallowed transition")
    for old, new in zip(before, after):
        if new["colors"] != [target if value == source else value for value in old["colors"]]:
            failures.append(f"{path}: customization did not replace the source color everywhere")
    return source, target


def clippedStiffness(values, sigma, failures, path):
    ordered = sorted(values)
    maximum = 0
    for value in set(ordered):
        lower = 0 if math.isclose(value, 0.05, abs_tol=1e-7) else (1 + math.erf((value - 0.5) / (0.95 * sigma * math.sqrt(2)))) / 2
        upper = 1 if value == 1 else (1 + math.erf((value - 0.5) / (0.95 * sigma * math.sqrt(2)))) / 2
        maximum = max(maximum, abs(bisect.bisect_left(ordered, value) / len(ordered) - lower),
                      abs(bisect.bisect_right(ordered, value) / len(ordered) - upper))
    limit = confidence(len(values))
    if maximum > limit:
        failures.append(f"{path}: stiffness differs from its clamped Gaussian distribution")
    return {"count": len(values), "mean": math.fsum(values) / len(values), "theoreticalKsStatistic": maximum, "theoreticalKsLimit": limit}


def normalizeSingleMorph(case, failures, label):
    suffix = case["name"].removeprefix("constructor_genome_")
    geometryCase = case["name"] in GEOMETRY_MUTATION_CASES
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != {0, 1} or case["deterministic"] == geometryCase:
        raise ValueError("Morph mutation requires the fixed two-snapshot schedule")
    initial, final = snapshots[0], snapshots[1]
    if {obj["id"] for obj in initial["objects"]} != {1, 2} or len(initial["genomes"]) != 1 or len(final["genomes"]) != 1:
        raise ValueError("Morph mutation has invalid seed objects or genomes")
    original = initial["genomes"][0]
    mutated = final["genomes"][0]
    count = 512 if suffix in ("geometry_enum", "geometry_stiffness") else 256 if geometryCase else 2
    nodes = 1 if suffix == "geometry_single" else 4 if suffix in ("geometry_enum", "geometry_double") else 2 if geometryCase else 3
    if original["id"] != 3 or mutated["id"] != 5 or original["nodeCounts"] != [nodes] * count \
            or len(original.get("geometry", [])) != count or len(mutated.get("geometry", [])) != count:
        raise ValueError("Morph mutation has invalid genome allocation or gene counts")
    settings = case.get("cellFunctions", {}).get("genomeMutation", {})
    transitions = DEFAULT_TRANSITIONS[:]
    if not geometryCase:
        transitions = [0] * 10
        transitions[0 if suffix != "customization_blocked" else 9] = (1 << 7) | 1 if suffix == "customization_forced" else 1 << 9 if suffix == "customization_blocked" else 1 << 7
    if settings != {"lineageThreshold": 1000, "metaSigmas": [0] * 21, "transitions": transitions}:
        raise ValueError("Morph mutation global settings differ from the fixed profile")
    before, after = original["geometry"], mutated["geometry"]
    color = 9 if suffix == "customization_blocked" else 2 if suffix == "customization_unused" else 0
    for i, gene in enumerate(before):
        shape = i % 8 if suffix in ("geometry_enum", "geometry_single") else 0
        if gene != {"shape": shape, "stiffness": 0.5, "distance": 0.800000011920929, "homogeneous": False,
                    "colors": [color] * nodes, "restarts": [False] * nodes, "angles": [0] * nodes}:
            raise ValueError("Morph mutation initial geometry differs from the fixed profile")
    for key in ("name", "meta", "mutationRates", "nodeCounts", "frontAngle", "resistance", "genes"):
        if mutated.get(key) != original.get(key):
            failures.append(f"{label}: geometry/customization changed an unrelated genome field {key}")
    stiffness = []
    shapes = [[0] * 8 for _ in range(8)]
    restartCounts = []
    for i, (old, new) in enumerate(zip(before, after)):
        if set(new) != set(old) or type(new["shape"]) is not int or not 0 <= new["shape"] < 8 \
                or len(new["colors"]) != nodes or len(new["restarts"]) != nodes or any(type(value) is not bool for value in new["restarts"]):
            raise ValueError("Mutated gene has invalid geometry or node flags")
        for key in ("distance", "homogeneous", "angles"):
            if new[key] != old[key]:
                failures.append(f"{label}: mutation changed immutable gene {key}")
        if geometryCase:
            if new["colors"] != old["colors"] or new["restarts"][0]:
                failures.append(f"{label}: geometry changed colors or restarted the first node")
            restarts = sum(new["restarts"])
            restartCounts.append(restarts)
            if suffix in ("geometry_enum", "geometry_single", "geometry_double"):
                if suffix != "geometry_double" and new["shape"] == old["shape"]:
                    failures.append(f"{label}: shape mutation selected the current shape")
                if restarts not in ((0, 2) if suffix == "geometry_double" else (0,) if nodes == 1 else (1,)):
                    failures.append(f"{label}: geometry restarted the wrong number of eligible nodes")
                if new["stiffness"] != old["stiffness"]:
                    failures.append(f"{label}: enum-only geometry changed stiffness")
                shapes[old["shape"]][new["shape"]] += 1
            else:
                if new["shape"] != old["shape"] or new["restarts"] != old["restarts"] or not math.isfinite(new["stiffness"]) \
                        or not 0.05 - 1e-7 <= new["stiffness"] <= 1:
                    failures.append(f"{label}: numeric geometry changed shape/restarts or exceeded stiffness limits")
                stiffness.append(new["stiffness"])
        elif any(new[key] != old[key] for key in ("shape", "stiffness", "restarts")):
            failures.append(f"{label}: customization changed gene geometry")
    statistics = {}
    if geometryCase and suffix not in ("geometry_stiffness", "geometry_clamp"):
        for source, row in enumerate(shapes):
            size = sum(row)
            if not size:
                continue
            for target, value in enumerate(row):
                probability = (1 / 7 if target == source else 6 / 49) if suffix == "geometry_double" else 0 if target == source else 1 / 7
                if abs(value / size - probability) > confidence(size):
                    failures.append(f"{label}: shape mutation transition frequencies differ from the fixed enum distribution")
        if suffix == "geometry_double" and abs(restartCounts.count(0) / count - 1 / 3) > confidence(count):
            failures.append(f"{label}: double geometry restart collisions differ from two independent selections")
        statistics["shapeTransitions"] = shapes
    if stiffness:
        sigma = 10 if suffix == "geometry_clamp" else 0.1
        statistics["stiffness"] = clippedStiffness(stiffness, sigma, failures, label)
        expectedDelta = 4 * sigma * math.sqrt(2 / math.pi) / nodes
        deltaLimit = 6 * 4 * sigma * math.sqrt(1 - 2 / math.pi) / (nodes * math.sqrt(count))
    elif geometryCase:
        expectedDelta = (2 if suffix == "geometry_double" else 1) * (1 + int(nodes > 1) / nodes)
        deltaLimit = 0.001
    else:
        replacement = inspectColorChange(before, after, transitions, failures, label)
        expectedDelta = int(replacement is not None) / (count * nodes)
        deltaLimit = 1e-6
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {creature["id"]: creature for creature in final["creatures"]}
    if set(objects) != {1, 2, 7} or set(creatures) != {4, 6}:
        failures.append(f"{label}: morph mutation changed the expected birth identities")
        return copy.deepcopy(case), {"morph": True, "statistics": statistics, "stiffness": stiffness}
    delta = creatures[4]["mutations"] - 3
    if not math.isfinite(delta) or abs(delta - expectedDelta) > deltaLimit:
        failures.append(f"{label}: mutation accounting differs from the proposed geometry/customization changes")
    for identity, creature in creatures.items():
        expected = {"genomeId": 5, "generation": 7 if identity == 4 else 8, "lineageId": 11, "numCells": 2 if identity == 4 else 1,
                    "ancestorId": None if identity == 4 else 4, "mutationState": 2 if identity == 4 else 0, "nextConstructionId": 17 if identity == 4 else 18}
        if any(creature.get(key) != value for key, value in expected.items()) \
                or not math.isfinite(creature["mutations"]) or abs(creature["mutations"] - creatures[4]["mutations"]) > 1e-6 \
                or not math.isfinite(creature["lineageMutations"]) or abs(creature["lineageMutations"] - 0.125 - delta) > 1e-5:
            failures.append(f"{label}: morph mutation changed creature identity or inherited counters")
    child = objects[7]
    expectedState = 2 if nodes == 1 or after[0]["restarts"][1] else 1
    if child["color"] != after[0]["colors"][0] or child["stiffness"] != after[0]["stiffness"] \
            or child["usableEnergy"] != 100 or child["cell"]["creatureId"] != 6 or child["birth"]["nodeIndex"] != 0 \
            or child["cell"]["state"] != expectedState:
        failures.append(f"{label}: newborn did not use its mutated geometry/customization with source-color energy")
    if objects[1]["usableEnergy"] != 900 or final["externalEnergy"] != 0 or final["energies"]:
        failures.append(f"{label}: morph mutation changed the source construction energy ledger")
    result = copy.deepcopy(case)
    statistics["accumulatedMutationDelta"] = delta
    if geometryCase:
        target = result["snapshots"][1]
        target["genomes"][0]["geometry"] = copy.deepcopy(before)
        for creature in target["creatures"]:
            creature["mutations"] = 3 + expectedDelta
            creature["lineageMutations"] = 0.125 + expectedDelta
        target["objects"][-1]["stiffness"] = 0.5
        target["objects"][-1]["cell"]["state"] = 2 if nodes == 1 else 1
    return result, {"morph": True, "statistics": statistics, "stiffness": stiffness}


def normalizeCustomizationCohort(case, failures, label):
    initial, final = case["snapshots"]
    count = 512
    originals = {obj["id"]: obj for obj in initial["objects"]}
    parents = {creature["id"]: creature for creature in initial["creatures"]}
    if initial["step"] != 0 or final["step"] != 1 or set(originals) != set(range(1, 2 * count + 1)) \
            or len(parents) != count or len(initial["genomes"]) != 1:
        raise ValueError("Customization cohort has an invalid initial population")
    before = initial["genomes"][0]
    if before["nodeCounts"] != [4] or before.get("geometry") != [{"shape": 0, "stiffness": 0.5,
            "distance": 0.800000011920929, "homogeneous": False, "colors": [0, 2, 0, 2], "restarts": [False] * 4, "angles": [0] * 4}]:
        raise ValueError("Customization cohort has an invalid authored genome")
    objects = {obj["id"]: obj for obj in final["objects"]}
    creatures = {creature["id"]: creature for creature in final["creatures"]}
    genomes = {genome["id"]: genome for genome in final["genomes"]}
    first = max(set(originals) | set(parents) | {before["id"]}) + 1
    if len(objects) != 3 * count or len(creatures) != 2 * count or set(genomes) != set(range(first, first + count)):
        raise ValueError("Customization cohort has an invalid cloned population or genome ID range")
    mapping = {}
    transitions = [[0] * 10 for _ in range(10)]
    colors = {}
    for i in range(count):
        source = originals[2 * i + 1]["cell"]["creatureId"]
        parent = creatures[source]
        descendants = [creature for creature in creatures.values() if creature["ancestorId"] == source]
        if len(descendants) != 1:
            raise ValueError("Customization cohort requires one descendant per source creature")
        child = descendants[0]
        newborns = [obj for obj in objects.values() if obj["id"] not in originals and obj["cell"]["creatureId"] == child["id"]]
        if len(newborns) != 1 or parent["genomeId"] != child["genomeId"]:
            raise ValueError("Customization cohort requires one newborn using its parent's copied genome")
        newborn = newborns[0]
        genome = genomes[parent["genomeId"]]
        if len(genome.get("geometry", [])) != len(before["geometry"]):
            raise ValueError("Customization cohort changed its gene geometry count")
        for key in ("name", "meta", "mutationRates", "nodeCounts", "frontAngle", "resistance", "genes"):
            if genome[key] != before[key]:
                failures.append(f"{label}: customization cohort changed unrelated genome {key}")
        for originalGeometry, currentGeometry in zip(before["geometry"], genome["geometry"]):
            if set(currentGeometry) != set(originalGeometry) or any(currentGeometry.get(key) != value for key, value in originalGeometry.items() if key != "colors"):
                failures.append(f"{label}: customization cohort changed unrelated gene geometry")
        replacement = inspectColorChange(before["geometry"], genome["geometry"], DEFAULT_TRANSITIONS, failures, label)
        if replacement is not None:
            transitions[replacement[0]][replacement[1]] += 1
        if newborn["color"] != genome["geometry"][0]["colors"][0] or newborn["usableEnergy"] != 100 \
                or newborn["birth"]["nodeIndex"] != 0 or parent["numCells"] != 2 or child["numCells"] != 1 \
                or parent["generation"] != 7 or child["generation"] != 8 or originals[2 * i + 1]["constructor"]["geneIndex"] != 0 \
                or objects[2 * i + 1]["constructor"] != {"geneIndex": 0, "offspring": 0, "lastChild": newborn["id"]} \
                or objects[2 * i + 1]["usableEnergy"] != 900:
            failures.append(f"{label}: customization cohort newborn metadata differs")
        expected = {(2 * i + 1, 2 * i + 2), tuple(sorted((2 * i + 1, newborn["id"])))}
        edges = set()
        for identity in (2 * i + 1, 2 * i + 2, newborn["id"]):
            for bond in objects[identity]["connections"]:
                edges.add(tuple(sorted((identity, bond["target"]))))
        if edges != expected or any(newborn["birth"].get(key) != before["genes"][0]["nodes"][0][key]
                                    for key in ("weights", "biases", "activationFunctions", "connectionWeights")):
            failures.append(f"{label}: customization cohort changed birth topology or neural templates")
        for creature, mutationState in ((parent, 2), (child, 0)):
            if creature["mutationState"] != mutationState or creature["lineageId"] != 11 \
                    or not math.isclose(creature["mutations"], 0.25, abs_tol=1e-6) or not math.isclose(creature["lineageMutations"], 0.25, abs_tol=1e-6):
                failures.append(f"{label}: customization cohort mutation or lineage accounting differs")
        mapping[parent["genomeId"]] = first + i
        mapping[child["id"]] = first + count + 2 * i
        mapping[newborn["id"]] = first + count + 2 * i + 1
        colors[newborn["id"]] = 0
    if len(mapping) != 3 * count or set(mapping) != set(range(first, first + 3 * count)):
        raise ValueError("Customization cohort IDs collide or leave the shared allocation range")
    sourceTotal = [sum(row) for row in transitions]
    if abs(sourceTotal[0] / count - 0.5) > confidence(count) or sourceTotal[0] + sourceTotal[2] != count:
        failures.append(f"{label}: customization did not choose uniformly from the used colors")
    for source in (0, 2):
        size = sourceTotal[source]
        if size == 0:
            failures.append(f"{label}: missing customization source samples")
            continue
        for target in range(10):
            expected = 0 if target == source else 1 / 9
            if abs(transitions[source][target] / size - expected) > confidence(size):
                failures.append(f"{label}: customization target frequencies differ from the allowed uniform choices")
    result = copy.deepcopy(case)
    normalized = result["snapshots"][1]
    for genome in normalized["genomes"]:
        genome["id"] = mapping[genome["id"]]
        genome["geometry"] = copy.deepcopy(before["geometry"])
    for creature in normalized["creatures"]:
        creature["id"] = mapping.get(creature["id"], creature["id"])
        creature["genomeId"] = mapping[creature["genomeId"]]
    for obj in normalized["objects"]:
        if obj["id"] in colors:
            obj["color"] = colors[obj["id"]]
        obj["id"] = mapping.get(obj["id"], obj["id"])
        obj["cell"]["creatureId"] = mapping.get(obj["cell"]["creatureId"], obj["cell"]["creatureId"])
        if "constructor" in obj:
            value = obj["constructor"]["lastChild"]
            obj["constructor"]["lastChild"] = mapping.get(value, value)
        for bond in obj["connections"]:
            bond["target"] = mapping.get(bond["target"], bond["target"])
    return result, {"morph": True, "statistics": {"customizationTransitions": transitions, "samples": count}, "stiffness": []}


def normalizeMorphMutation(case, failures, label, rates):
    for genome in case["snapshots"][0].get("genomes", []):
        validateInitialGenome(genome, rates)
    if case["name"] == "constructor_genome_customization_cohort":
        if case["cellFunctions"].get("genomeMutation") != {"lineageThreshold": 1000, "metaSigmas": [0] * 21, "transitions": DEFAULT_TRANSITIONS}:
            raise ValueError("Customization cohort has invalid global mutation settings")
        return normalizeCustomizationCohort(case, failures, label)
    return normalizeSingleMorph(case, failures, label)
