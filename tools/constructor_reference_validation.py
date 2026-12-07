"""Fixed constructor-preparation schedules and independent energy allocation checks."""

import math
import struct

from object_removal_reference_validation import removalEnergy


NO_REQUEST = {"no_trigger", "unfinished", "activating", "delayed", "threshold_denied", "rate_zero", "later_offspring",
              "invalid_gene", "empty_gene", "empty_genome", "zero_branches", "finished", "transitive_denied"}
CONSTRUCTOR_CASES = {"constructor_preparation_" + suffix for suffix in NO_REQUEST | {
    "basic", "negative_trigger", "static", "dying", "reserved", "threshold_allowed", "pool_zero", "pool_unlimited", "first_allowed",
    "nonroot_later_offspring", "separation", "automatic", "color", "next_concatenation", "next_branch", "disconnected_child",
    "transitive_allowed", "supply_cap", "infinite_supply", "cohort_finite", "cohort_unlimited"}}


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def validateConstructionMetadata(obj, path):
    config = obj["construction"]
    if set(config) != {"autoInterval", "angle", "energyMode", "separation", "branches", "concatenations"} \
            or obj["type"] != 3 or set(obj.get("constructor", {})) != {"geneIndex", "offspring", "lastChild"}:
        raise ValueError(f"{path}: incomplete constructor configuration")
    limits = {"autoInterval": (0, 2 ** 32 - 1), "energyMode": (0, 2), "branches": (0, 255), "concatenations": (-2 ** 31, 2 ** 31 - 1)}
    if any(type(config[key]) is not int or not low <= config[key] <= high for key, (low, high) in limits.items()) \
            or type(config["separation"]) is not bool or type(config["angle"]) not in (int, float) or not math.isfinite(config["angle"]):
        raise ValueError(f"{path}: invalid constructor configuration")
    state = obj["constructor"]
    if any(type(state[key]) is not int or not 0 <= state[key] <= 65535 for key in ("geneIndex", "offspring")) \
            or (state["lastChild"] is not None and (type(state["lastChild"]) is not int or not 0 <= state["lastChild"] < 2 ** 64)):
        raise ValueError(f"{path}: invalid constructor process state")


def validateConstructorPreparation(case, failures, label):
    name = case["name"]
    suffix = name.removeprefix("constructor_preparation_")
    config = case.get("cellFunctions", {}).get("constructor", {})
    if set(config) != {"normalEnergy", "inflowRates", "thresholds", "onlyFirst", "genomes"}:
        raise ValueError(f"{name}: incomplete constructor inflow settings")
    for key in ("normalEnergy", "inflowRates", "thresholds"):
        if len(config[key]) != 10 or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in config[key]):
            raise ValueError(f"{name}: invalid constructor color settings")
    if len(config["onlyFirst"]) != 10 or any(type(value) is not bool for value in config["onlyFirst"]):
        raise ValueError(f"{name}: invalid constructor first-offspring flags")
    expectedNormal = [40 if suffix == "color" and color == 3 else 100 for color in range(10)]
    expectedRates = [color + 1 if suffix.startswith("cohort_") else 0 if suffix == "rate_zero" else 7 if suffix == "color" and color == 3 else 5 for color in range(10)]
    threshold = 0.5 if suffix in ("threshold_allowed", "threshold_denied", "supply_cap", "infinite_supply") else (
        0.75 if suffix in ("transitive_allowed", "transitive_denied") else 0)
    if config["normalEnergy"] != expectedNormal or config["inflowRates"] != expectedRates or config["thresholds"] != [threshold] * 10 \
            or config["onlyFirst"] != [suffix in ("first_allowed", "later_offspring", "nonroot_later_offspring")] * 10:
        raise ValueError(f"{name}: constructor settings differ from the fixed profile")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != {0, 1, 7, 13} or case["cellFunctions"].get("interval") != 6:
        raise ValueError(f"{name}: invalid constructor execution schedule")
    initial = snapshots[0]
    originals = {obj["id"]: obj for obj in initial["objects"]}
    count = 512 if suffix.startswith("cohort_") else 2 if suffix in ("finished", "next_concatenation", "next_branch", "disconnected_child") else 1
    if set(originals) != set(range(1, count + 1)) or initial.get("energies", []):
        raise ValueError(f"{name}: invalid initial constructor population")
    actors = {identity: obj for identity, obj in originals.items() if "construction" in obj}
    if set(actors) != (set(range(1, 513)) if suffix.startswith("cohort_") else {1}):
        raise ValueError(f"{name}: invalid constructor identities")
    for obj in actors.values():
        validateConstructionMetadata(obj, name)
        expected = {"autoInterval": 12 if suffix == "automatic" else 0, "angle": 0,
                    "energyMode": 1 if suffix in ("transitive_allowed", "transitive_denied", "supply_cap", "infinite_supply") else 0,
                    "separation": suffix == "separation", "branches": 0 if suffix in ("zero_branches", "separation") else 2 if suffix == "next_branch" else 1,
                    "concatenations": 2 if suffix == "next_concatenation" else 1}
        process = {"geneIndex": 3 if suffix == "invalid_gene" else 1 if suffix == "nonroot_later_offspring" else 0,
                   "offspring": 1 if suffix in ("later_offspring", "nonroot_later_offspring") else 0,
                   "lastChild": 2 if count == 2 else None}
        if obj["construction"] != expected or obj["constructor"] != process or obj["reservedEnergy"] != (20 if suffix == "reserved" else 0):
            raise ValueError(f"{name}: initial constructor differs from the fixed profile")
    tables = {genome["id"]: genome["genes"] for genome in config["genomes"]}
    if len(tables) != len(config["genomes"]) or set(tables) != {genome["id"] for genome in initial["genomes"]}:
        raise ValueError(f"{name}: constructor genome table identities differ")
    for genome in initial["genomes"]:
        genes = tables[genome["id"]]
        if any(not isinstance(gene, list) for gene in genes) or [len(gene) for gene in genes] != genome["nodeCounts"]:
            raise ValueError(f"{name}: constructor genome node counts differ")
        for gene in genes:
            for child in gene:
                if child is None:
                    continue
                limits = {"geneIndex": (0, 65535), "branches": (0, 255), "concatenations": (-2 ** 31, 2 ** 31 - 1), "energyMode": (0, 1)}
                if not isinstance(child, dict) or set(child) != set(limits) | {"separation"} or type(child["separation"]) is not bool \
                        or any(type(child[key]) is not int or not low <= child[key] <= high for key, (low, high) in limits.items()):
                    raise ValueError(f"{name}: invalid child constructor genome")
    creatures = {creature["id"]: creature for creature in initial["creatures"]}
    reserves = {identity: obj["reservedEnergy"] for identity, obj in actors.items()}
    pool = initial["externalEnergy"]
    initialPool = f32(3.4028234663852886e38) if suffix in ("pool_unlimited", "cohort_unlimited") else (
        0 if suffix == "pool_zero" else 1000 if suffix == "cohort_finite" else 500)
    if pool != initialPool:
        raise ValueError(f"{name}: invalid initial constructor budget")
    initialEnergy = removalEnergy(initial)
    previous = 0
    for step, snapshot in sorted(snapshots.items()):
        for at in range(previous, step):
            if at % 6 != 0:
                continue
            eligible = [identity for identity in actors if suffix not in NO_REQUEST and (suffix != "automatic" or (
                (at + creatures[actors[identity]["cell"]["creatureId"]]["id"]) % 12 < 6))]
            counts = [sum(actors[identity]["color"] == color for identity in eligible) for color in range(10)]
            total = math.fsum(f32(float(counts[color]) * config["inflowRates"][color]) for color in range(10))
            unlimited = pool == f32(3.4028234663852886e38)
            factor = (1 if unlimited else min(1, pool / total)) if total > 0 and pool > 0 else 0
            for identity in eligible:
                grant = f32(config["inflowRates"][actors[identity]["color"]] * factor)
                reserves[identity] = f32(reserves[identity] + grant)
            if factor > 0 and not unlimited:
                pool = max(0, pool - total)
        previous = step
        path = f"{label}.step {step}"
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        if set(objects) != set(originals) or len(snapshot["objects"]) != len(originals) or snapshot.get("energies", []):
            failures.append(f"{path}: constructor preparation created or removed entities")
        if snapshot.get("genomes") != initial.get("genomes"):
            failures.append(f"{path}: underfunded constructors changed their genomes")
        if abs(snapshot["externalEnergy"] - f32(pool)) > 1e-4:
            failures.append(f"{path}: incorrect proportional constructor budget debit")
        for identity, obj in objects.items():
            if identity not in originals:
                continue
            original = originals[identity]
            if obj["connections"] != original["connections"] or obj["position"] != original["position"] or obj["velocity"] != original["velocity"]:
                failures.append(f"{path}.object {identity}: constructor preparation changed geometry")
            if obj.get("construction") != original.get("construction") or obj.get("constructor") != original.get("constructor"):
                failures.append(f"{path}.object {identity}: immutable constructor configuration or process state changed")
            if identity in actors:
                validateConstructionMetadata(obj, path)
                if abs(obj["reservedEnergy"] - reserves[identity]) > 1e-4:
                    failures.append(f"{path}.object {identity}: incorrect earmarked constructor grant")
            if obj["energy"] != original["energy"] or obj["usableEnergy"] != original["usableEnergy"]:
                failures.append(f"{path}.object {identity}: constructor inflow changed the ordinary energy pools")
            if obj.get("neural", {}).get("signals") != original.get("neural", {}).get("signals"):
                failures.append(f"{path}.object {identity}: underfunded constructor changed its output signals")
        if abs(removalEnergy(snapshot) - initialEnergy) > 1e-4 + 1e-5 * max(1, initialEnergy):
            failures.append(f"{path}: constructor total energy is not conserved")
        counts = {}
        for obj in objects.values():
            creature = obj["cell"]["creatureId"]
            counts[creature] = counts.get(creature, 0) + 1
        live = {creature["id"]: creature for creature in snapshot.get("creatures", [])}
        if set(live) != set(creatures) or any(live[identity]["numCells"] != count for identity, count in counts.items() if identity in live):
            failures.append(f"{path}: incorrect live constructor creature counts")
