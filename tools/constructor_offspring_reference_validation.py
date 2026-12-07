"""Check offspring identities, ancestry, energy, and separation against fixed schedules."""

import math

OFFSPRING_CASES = {"constructor_offspring_" + suffix for suffix in (
    "root", "branches", "concatenations", "separation", "single_separation", "nonroot_separation", "blocked", "free")}


def offspringSchedule(suffix, firstId):
    if suffix == "blocked":
        return []
    separated = suffix in ("separation", "single_separation", "nonroot_separation")
    nodes = 1 if suffix == "single_separation" else 3 if suffix in ("root", "free") else 2
    concatenations = 2 if suffix == "concatenations" else 1
    branches = 2 if suffix == "branches" else 1
    count = 4 if separated else nodes * concatenations * branches
    identity = firstId
    result = []
    for i in range(count):
        if i == 0 or (separated and i % nodes == 0):
            creature = identity
            identity += 1
        result.append({"id": identity, "creature": creature, "node": i % nodes,
                       "concatenation": i // nodes % concatenations, "branch": 0 if separated else i // (nodes * concatenations),
                       "constructionId": 17 if separated else 17 + i // (nodes * concatenations)})
        identity += 1
    return result


def validateConstructorOffspring(case, failures, label):
    suffix = case["name"].removeprefix("constructor_offspring_")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != {0, 1, 7, 13, 19} or case["cellFunctions"].get("interval") != 6:
        raise ValueError("Offspring references require the fixed construction schedule")
    config = case["cellFunctions"].get("constructor", {})
    if config.get("normalEnergy") != [100] * 10 or config.get("inflowRates") != [50] * 10 \
            or config.get("thresholds") != [0] * 10 or config.get("onlyFirst") != [False] * 10:
        raise ValueError("Offspring references require the fixed constructor energy settings")
    initial = snapshots[0]
    parents = initial["creatures"]
    if len(parents) != 1 or len(initial["genomes"]) != 1:
        raise ValueError("Offspring references require one initial creature and genome")
    parent = parents[0]
    initialIds = {obj["id"] for obj in initial["objects"]}
    if initialIds != set(range(1, 8 if suffix == "blocked" else 3)):
        raise ValueError("Offspring reference seed differs from the fixed profile")
    nodes = 1 if suffix in ("single_separation", "blocked") else 3 if suffix in ("root", "free") else 2
    expectedNodes = [1, nodes] if suffix == "nonroot_separation" else [nodes]
    if parent["id"] != len(initialIds) + 2 or parent["genomeId"] != len(initialIds) + 1 \
            or initial["genomes"][0]["nodeCounts"] != expectedNodes:
        raise ValueError("Offspring reference genome or initial entity identities differ from the fixed profile")
    firstId = max(initialIds | {parent["id"], parent["genomeId"]}) + 1
    schedule = offspringSchedule(suffix, firstId)
    separated = suffix in ("separation", "single_separation", "nonroot_separation")
    length = 1 if suffix == "single_separation" else 2 if separated or suffix == "branches" else len(schedule)
    for step, snapshot in snapshots.items():
        path = f"{label}.{case['name']}.step{step}"
        count = min(len(schedule), (step + 5) // 6)
        births = schedule[:count]
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        creatures = {creature["id"]: creature for creature in snapshot["creatures"]}
        expectedIds = initialIds | {birth["id"] for birth in births}
        expectedCreatures = {parent["id"]} | {birth["creature"] for birth in births}
        if set(objects) != expectedIds or set(creatures) != expectedCreatures or snapshot["genomes"] != initial["genomes"]:
            failures.append(f"{path}: offspring identities, population, or shared genome differ from the fixed schedule")
            continue
        host = objects[1]
        completed = count // length if length else 0
        if host["constructor"] != {"geneIndex": int(suffix == "nonroot_separation"), "offspring": completed,
                                    "lastChild": births[-1]["id"] if births else None}:
            failures.append(f"{path}: constructor offspring progress differs from the fixed schedule")
        expectedMode = 2 if suffix == "free" and completed == 0 else 0
        construction = host.get("construction", {})
        if construction != {"autoInterval": 0, "angle": 0, "energyMode": expectedMode, "separation": separated,
                            "branches": 2 if suffix == "branches" else 1, "concatenations": 2 if suffix == "concatenations" else 1}:
            failures.append(f"{path}: constructor configuration or free-energy completion differs")
        flowAfterCompletion = suffix in ("root", "free") and step == 19
        expectedEnergy = 1000 + 100 * (len(initialIds) - 1) + (100 * count if suffix == "free" else 0)
        totalEnergy = sum(obj["usableEnergy"] + obj["energy"] + obj.get("reservedEnergy", 0) for obj in objects.values())
        if snapshot["energies"] or snapshot["externalEnergy"] != 0 or not math.isclose(totalEnergy, expectedEnergy, abs_tol=0.001):
            failures.append(f"{path}: offspring construction violated the fixed energy ledger")
        if not flowAfterCompletion and not math.isclose(host["usableEnergy"], 1000 - (0 if suffix == "free" else count * 100), abs_tol=0.001):
            failures.append(f"{path}: parent construction energy differs from the fixed schedule")
        for identity, creature in creatures.items():
            original = identity == parent["id"]
            members = [birth for birth in births if birth["creature"] == identity]
            expected = {"lineageId": 11, "numCells": len(initialIds) if original else len(members),
                        "ancestorId": None if original else parent["id"], "genomeId": parent["genomeId"],
                        "generation": 7 if original else 8, "mutationState": 2 if original else 0,
                        "mutations": 13.25, "lineageMutations": 2.5, "resistance": False,
                        "nextConstructionId": 17 if original else max(birth["constructionId"] for birth in members) + 1}
            if any(creature.get(key) != value for key, value in expected.items()):
                failures.append(f"{path}: offspring ancestry, genome, counters, or inherited metadata differ")
        edges = {tuple(sorted((1, identity))) for identity in initialIds - {1}}
        previous = None
        for birth in births:
            obj = objects[birth["id"]]
            metadata = obj.get("birth", {})
            if obj["cell"]["creatureId"] != birth["creature"] or obj["cell"]["headCell"] != (birth["node"] == 0) \
                    or any(metadata.get(key) != value for key, value in (
                        ("geneIndex", int(suffix == "nonroot_separation")), ("nodeIndex", birth["node"]),
                        ("concatenation", birth["concatenation"]), ("branch", birth["branch"]), ("constructionId", birth["constructionId"]), ("cellType", 0))):
                failures.append(f"{path}: newborn creature, head, or construction indices differ")
            if obj["color"] != 0 or not math.isclose(obj["stiffness"], 0.25) \
                    or (not flowAfterCompletion and not math.isclose(obj["usableEnergy"], 100, abs_tol=0.001)):
                failures.append(f"{path}: newborn color, stiffness, or energy differ")
            if metadata.get("weights") != [int(row == column) for row in range(12) for column in range(16)] \
                    or metadata.get("biases") != [0] * 12 or metadata.get("activationFunctions") != [2] * 12 \
                    or metadata.get("connectionWeights") != [1, 0, 0, 0, 0, 0]:
                failures.append(f"{path}: offspring neural network differs from the fixed genome")
            first = birth["node"] == 0 and birth["concatenation"] == 0
            final = separated and birth["node"] + 1 == length
            if not first:
                edges.discard(tuple(sorted((1, previous))))
                edges.add(tuple(sorted((previous, birth["id"]))))
            if not final:
                edges.add(tuple(sorted((1, birth["id"]))))
            previous = birth["id"]
        actualEdges = set()
        for identity, obj in objects.items():
            bonds = obj["connections"]
            targets = [bond["target"] for bond in bonds]
            if len(targets) != len(set(targets)) or len(bonds) > 6 \
                    or (bonds and not math.isclose(sum(bond["angle"] for bond in bonds), 360, abs_tol=0.001)):
                failures.append(f"{path}: invalid offspring connection capacity or cyclic angles")
            for bond in bonds:
                target = bond["target"]
                if target not in objects or not any(reverse["target"] == identity for reverse in objects[target]["connections"]):
                    failures.append(f"{path}: offspring connection is not reciprocal")
                if identity not in initialIds or target not in initialIds:
                    if not math.isclose(bond["distance"], 0.8, abs_tol=1e-6):
                        failures.append(f"{path}: offspring connection rest length differs")
                actualEdges.add(tuple(sorted((identity, target))))
        if actualEdges != edges:
            failures.append(f"{path}: offspring detachment or branch topology differs from the fixed schedule")
