"""Validate deterministic construction schedules independently of backend agreement."""

import math

from constructor_geometry_reference_validation import GEOMETRY_CASES, validateConstructorGeometry
from constructor_offspring_reference_validation import OFFSPRING_CASES, validateConstructorOffspring

BIRTH_CASES = {"constructor_birth_" + suffix for suffix in (
    "single", "continuation", "branches", "concatenations", "color", "reserved", "starved",
    "inflow", "transitive", "free", "memory", "homogeneous", "restart", "friction")} | GEOMETRY_CASES | OFFSPRING_CASES


def expectedBirths(suffix):
    if suffix == "starved":
        return []
    if suffix in ("transitive", "free"):
        return [(1, 0, 0, 0, 17), (2, 0, 0, 0, 18), (2, 1, 0, 0, 18)]
    nodes = 3 if suffix in ("continuation", "branches", "concatenations", "homogeneous", "restart") else 2 if suffix == "memory" else 1
    return [(1, node, concatenation, branch, 17 + branch)
            for branch in range(2 if suffix == "branches" else 1)
            for concatenation in range(2 if suffix == "concatenations" else 1)
            for node in range(nodes)]


def validateConstructorBirths(case, failures, label):
    if case["name"] in OFFSPRING_CASES:
        validateConstructorOffspring(case, failures, label)
        return
    if case["name"] in GEOMETRY_CASES:
        validateConstructorGeometry(case, failures, label)
        return
    suffix = case["name"].removeprefix("constructor_birth_")
    profile = expectedBirths(suffix)
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != {0, 1, 7, 13, 19, 25, 37} or not case.get("deterministic"):
        raise ValueError("Constructor birth reference has an invalid execution schedule")
    initial = snapshots[0]
    if {obj["id"] for obj in initial["objects"]} != {1, 2} or initial.get("energies"):
        raise ValueError("Constructor birth reference has invalid initial entities")
    if "constructor" not in case.get("cellFunctions", {}):
        raise ValueError("Constructor birth reference is missing construction settings")

    def energy(snapshot):
        total = snapshot["externalEnergy"]
        for obj in snapshot["objects"]:
            total += obj["energy"] + obj["usableEnergy"] + obj.get("reservedEnergy", 0) + obj.get("depot", {}).get("stored", 0)
        return total + sum(particle["energy"] for particle in snapshot.get("energies", []))

    initialEnergy = energy(initial)
    for step, snapshot in snapshots.items():
        count = min(len(profile), max(0, (step + 5) // 6 - (1 if suffix == "inflow" else 0)))
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        path = f"{label}.step {step}"
        if len(objects) != 2 + count or not {1, 2} <= objects.keys():
            failures.append(f"{path}: constructor birth population differs from the fixed schedule")
            continue
        if snapshot.get("energies"):
            failures.append(f"{path}: constructor birth unexpectedly emitted energy particles")
        if len(snapshot.get("creatures", [])) != 1 or snapshot["creatures"][0]["numCells"] != len(objects):
            failures.append(f"{path}: constructor creature population is inconsistent")
        newborns = sorted((obj for obj in objects.values() if obj["id"] not in (1, 2)), key=lambda obj: obj["id"])
        for obj, expected in zip(newborns, profile):
            metadata = obj.get("birth", {})
            fields = {"geneIndex", "nodeIndex", "concatenation", "branch", "constructionId", "cellType", "weights", "biases", "activationFunctions", "connectionWeights"}
            if set(metadata) != fields:
                raise ValueError(f"{path}: newborn is missing genome and neural metadata")
            actual = tuple(metadata[key] for key in ("geneIndex", "nodeIndex", "concatenation", "branch", "constructionId"))
            if actual != expected or obj["type"] != 3:
                failures.append(f"{path}: newborn genealogy differs from the fixed construction schedule")
            for key, length in (("weights", 192), ("biases", 12), ("activationFunctions", 12), ("connectionWeights", 6)):
                if len(metadata[key]) != length or any(type(value) not in (int, float) or not math.isfinite(value) for value in metadata[key]):
                    raise ValueError(f"{path}: invalid newborn neural network")
            weights = [1.0 if row == column else 0.0 for row in range(12) for column in range(16)]
            biases = [0.0] * 12
            if suffix == "homogeneous" and metadata["nodeIndex"] == 1:
                weights[0] = 0.25
                biases[0] = 0.5
            if metadata["weights"] != weights or metadata["biases"] != biases \
                    or metadata["activationFunctions"] != [2] * 12 or metadata["connectionWeights"] != [1.0, 0, 0, 0, 0, 0]:
                failures.append(f"{path}: newborn neural template differs from the fixed genome profile")
            expectedType = 10 if suffix == "color" else 11 if suffix == "memory" else 1 if suffix == "homogeneous" else 0
            if metadata["cellType"] != expectedType or obj["color"] != (3 if suffix == "color" else 0):
                failures.append(f"{path}: newborn cell template differs from the fixed profile")
        for obj in objects.values():
            bonds = obj["connections"]
            if len(bonds) > 6 or (bonds and not math.isclose(sum(bond["angle"] for bond in bonds), 360, abs_tol=0.001)):
                failures.append(f"{path}: invalid constructor bond angles or capacity")
            for bond in bonds:
                other = objects.get(bond["target"])
                if other is None or not any(back["target"] == obj["id"] for back in other["connections"]):
                    failures.append(f"{path}: constructor connection is not reciprocal")
        expectedEnergy = initialEnergy + (100 * count if suffix == "free" else 0)
        if not math.isclose(energy(snapshot), expectedEnergy, rel_tol=1e-5, abs_tol=0.001):
            failures.append(f"{path}: constructor birth violated its energy ledger")
