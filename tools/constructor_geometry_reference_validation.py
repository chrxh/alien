"""Construction geometry profiles and independent topology/rollback requirements."""

import math
import copy

from geometry_physics_validation import DENSE_GEOMETRY_CASES

GEOMETRY_CASES = {"constructor_geometry_shape_" + str(shape) for shape in range(8)} | {
    "constructor_geometry_" + suffix for suffix in ("full_source", "crossing", "nonpivot_muscle", "failed_pair")}


def validateConstructorGeometry(case, failures, label):
    suffix = case["name"].removeprefix("constructor_geometry_")
    shape = int(suffix.removeprefix("shape_")) if suffix.startswith("shape_") else None
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    expectedSteps = {0, 1, 7, 13, 19, 25, 37, 61, 97, 145, 241} if shape is not None else {0, 1, 7, 13}
    if case["name"] in DENSE_GEOMETRY_CASES:
        expectedSteps = set(range(242))
    if set(snapshots) != expectedSteps or not case["deterministic"]:
        raise ValueError("Invalid construction geometry execution schedule")
    config = case.get("cellFunctions", {}).get("constructorGeometry")
    expectedConfig = {"shape": shape if shape is not None else 0, "nodes": 24 if shape is not None else 1,
                      "stiffness": 1 if shape is not None else 0, "connectionDistance": 1,
                      "friction": 0, "innerFriction": 0, "pressure": 0, "viscosity": 0, "minDistance": 0}
    if config != expectedConfig:
        raise ValueError("Construction geometry settings differ from the fixed profile")
    initial = snapshots[0]
    originals = {obj["id"]: obj for obj in initial["objects"]}
    expectedIds = set(range(1, 8)) if suffix == "full_source" else {1, 2, 3, 4} if suffix == "crossing" else {1, 2, 3} if shape is None else {1, 2}
    if set(originals) != expectedIds or initial.get("energies"):
        raise ValueError("Invalid initial construction geometry population")
    if originals[1].get("construction", {}).get("energyMode") != 2:
        raise ValueError("Construction geometry profiles require free provision")
    firstId = max([*originals] + [obj["id"] for field in ("creatures", "genomes") for obj in initial[field]]) + 1

    def totalEnergy(snapshot):
        return snapshot["externalEnergy"] + sum(obj["energy"] + obj["usableEnergy"] + obj.get("reservedEnergy", 0)
            + obj.get("depot", {}).get("stored", 0) for obj in snapshot["objects"]) + sum(obj["energy"] for obj in snapshot.get("energies", []))

    previousCount = 0
    for step, snapshot in snapshots.items():
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        path = f"{label}.step {step}"
        if not originals.keys() <= objects.keys():
            failures.append(f"{path}: construction geometry removed an original object")
            continue
        newborns = sorted((obj for identity, obj in objects.items() if identity not in originals), key=lambda obj: obj["id"])
        count = len(newborns)
        expectedCount = 1 if suffix == "nonpivot_muscle" and step > 0 else 0
        if shape is not None:
            if count < previousCount or count > min(24, (step + 5) // 6) or (step == 241 and count != 24):
                failures.append(f"{path}: generated shape population violates the construction schedule")
        elif count != expectedCount:
            failures.append(f"{path}: blocked placement or rollback created the wrong population")
        previousCount = count
        if [obj["id"] for obj in newborns] != list(range(firstId, firstId + count)):
            failures.append(f"{path}: constructor geometry allocated unexpected cell IDs")
        if len(snapshot.get("creatures", [])) != 1 or snapshot["creatures"][0]["numCells"] != sum(obj["type"] == 3 for obj in objects.values()):
            failures.append(f"{path}: constructor geometry creature population is inconsistent")
        genealogy = ("geneIndex", "nodeIndex", "concatenation", "branch", "constructionId")
        for node, obj in enumerate(newborns):
            metadata = obj.get("birth", {})
            if any(key not in metadata for key in genealogy):
                raise ValueError(f"{path}: missing construction geometry genealogy")
            if tuple(metadata[key] for key in genealogy) != (1, node, 0, 0, 17) or metadata.get("cellType") != 0 or obj["type"] != 3 or obj["stiffness"] != (1 if shape is not None else 0):
                failures.append(f"{path}: constructed shape has incorrect node metadata")
            weights = [1 if row == col else 0 for row in range(12) for col in range(16)]
            if metadata.get("weights") != weights or metadata.get("biases") != [0] * 12 \
                    or metadata.get("activationFunctions") != [2] * 12 or metadata.get("connectionWeights") != [1, 0, 0, 0, 0, 0]:
                failures.append(f"{path}: construction geometry changed the node neural template")
        edges = set()
        for obj in objects.values():
            bonds = obj["connections"]
            if shape is not None and any(bond["distance"] != 1 for bond in bonds):
                failures.append(f"{path}: generated shape changed its fixed bond distance")
            if len(bonds) > 6 or (bonds and not math.isclose(sum(bond["angle"] for bond in bonds), 360, abs_tol=0.001)):
                failures.append(f"{path}: invalid construction geometry angle sum or degree")
            if len({bond["target"] for bond in bonds}) != len(bonds):
                failures.append(f"{path}: duplicate constructor bond")
            for bond in bonds:
                other = objects.get(bond["target"])
                if other is None or not any(back["target"] == obj["id"] for back in other["connections"]):
                    failures.append(f"{path}: constructor geometry bond is not reciprocal")
                edges.add(tuple(sorted((obj["id"], bond["target"]))))
        if count:
            backbone = [(1, firstId + count - 1)] + [(firstId + node, firstId + node + 1) for node in range(count - 1)]
            if any(tuple(sorted(edge)) not in edges for edge in backbone):
                failures.append(f"{path}: construction geometry lost its chain backbone")
        required = {1: [(0, 2)], 2: [(0, 3)], 3: [(0, 4), (1, 4), (2, 4)], 4: [(0, 2)], 7: [(1, 3)]}.get(shape, [])
        for first, second in required:
            if count > second and (firstId + first, firstId + second) not in edges:
                failures.append(f"{path}: generated shape is missing a mandatory extra bond")
        if step == 241 and shape is not None:
            additional = len(edges) - (count + 1)
            if additional < (1 if shape != 0 else 0) or (shape == 0 and additional != 0):
                failures.append(f"{path}: generated shape has incorrect extra-bond topology")
        attempts = (step + 5) // 6 if suffix == "failed_pair" else count
        if not math.isclose(totalEnergy(snapshot), totalEnergy(initial) + attempts * 100, rel_tol=1e-5, abs_tol=0.001):
            failures.append(f"{path}: construction geometry violated its energy ledger")
        actor = objects[1]
        attempts = (step + 5) // 6 if suffix == "failed_pair" else count
        expectedLast = firstId + (2 * attempts - 2 if suffix == "failed_pair" else attempts - 1) if attempts else None
        if actor["constructor"]["lastChild"] != expectedLast or snapshot["creatures"][0]["nextConstructionId"] != 17 + (attempts if suffix == "failed_pair" else (1 if count else 0)):
            failures.append(f"{path}: construction geometry rollback or allocation accounting is incorrect")
        if suffix in ("full_source", "crossing", "failed_pair"):
            originalEdges = {tuple(sorted((obj["id"], bond["target"]))) for obj in originals.values() for bond in obj["connections"]}
            if edges != originalEdges:
                failures.append(f"{path}: blocked construction changed existing bonds")
        if suffix == "failed_pair" and step > 0 and actor["neural"]["signals"][4] != 1:
            failures.append(f"{path}: rollback did not preserve the CUDA success signal")


def normalizeRollbackEnergy(case):
    result = copy.deepcopy(case)
    initial = next(snapshot for snapshot in result["snapshots"] if snapshot["step"] == 0)
    first = max(obj["id"] for field in ("objects", "creatures", "genomes") for obj in initial[field]) + 1
    for snapshot in result["snapshots"]:
        attempts = (snapshot["step"] + 5) // 6
        expected = {0: [], 1: [(first + 1, 100)], 2: [(first + 1, 100), (first + 3, 100)], 3: [(first + 1, 200), (first + 5, 100)]}[attempts]
        particles = snapshot.get("energies", [])
        if len(particles) != len(expected):
            raise ValueError("Rollback energy population differs from its fixed schedule")
        if attempts == 3:
            merged = [particle for particle in particles if particle["energy"] == 200]
            if len(merged) != 1 or merged[0]["id"] not in (first + 1, first + 3):
                raise ValueError("Rollback merge has an invalid survivor or amount")
            merged[0]["id"] = first + 1
        if sorted((particle["id"], particle["energy"]) for particle in particles) != expected:
            raise ValueError("Rollback energy IDs or amounts differ from the fixed schedule")
    return result
