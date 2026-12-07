"""Independent graph transactions and scheduling checks for fixed reconnector scenes."""

import math

from object_removal_reference_validation import removalEnergy


def profile(count=2, mode=0, initial=(), additions=(), removals=(), pulses=(), source=1):
    return {"count": count, "mode": mode, "initial": set(initial), "additions": additions,
            "removals": removals, "pulses": None if pulses is None else set(pulses), "source": source}


RECONNECTOR_CASES = {
    **{f"reconnector_mode_{mode}": profile(3, mode, additions=((1, (1, 2)),), pulses=(1,)) for mode in range(3)},
    **{f"reconnector_ignore_type_{mode}": profile(mode=mode) for mode in range(3)},
    "reconnector_own_creature": profile(mode=2),
    "reconnector_color_allowed": profile(mode=1, additions=((1, (1, 2)),), pulses=(1,)),
    "reconnector_color_denied": profile(mode=1),
    "reconnector_color_closest": profile(3, 1, additions=((1, (1, 3)),), pulses=(1,)),
    **{f"reconnector_{suffix}": profile() for suffix in (
        "no_trigger", "negative_empty", "out_of_range", "under_construction", "activation_delay")},
    **{f"reconnector_{suffix}": profile(additions=((1, (1, 2)),), pulses=(1,)) for suffix in (
        "exact_range", "static_source", "static_target", "dying_source", "color_radius")},
    "reconnector_cadence": profile(additions=((6, (1, 2)),), pulses=(6,)),
    **{f"reconnector_{limit}_{result}": profile(4, 2, additions=((1, (1, 2)),) if result == "allowed" else (),
        pulses=(1,) if result == "allowed" else ())
       for limit in ("min", "max", "related", "unrelated") for result in ("allowed", "denied")},
    "reconnector_source_full": profile(8, initial=tuple((1, target) for target in range(2, 8))),
    "reconnector_closest_full": profile(9, 1, initial=tuple((2, target) for target in range(4, 10))),
    "reconnector_remove_mixed": profile(6, 2, initial=tuple((1, target) for target in range(2, 7)),
        removals=tuple((1, (1, target)) for target in range(3, 7)), pulses=(1,)),
    "reconnector_two_hop": profile(4, 1, initial=((1, 2), (2, 3)), additions=((1, (1, 4)),), pulses=(1,)),
    "reconnector_existing": profile(initial=((1, 2),)),
    "reconnector_angle_insertion": profile(3, initial=((1, 2),), additions=((1, (1, 3)),), pulses=(1,)),
    "reconnector_collinear_rejection": profile(3, initial=((1, 2),), pulses=None),
    "reconnector_second_endpoint_rejection": profile(4, initial=((1, 2), (3, 4)), pulses=None),
    "reconnector_blocked": profile(4, 1, initial=((3, 4),)),
    **{f"reconnector_{suffix}": profile(4, 1, initial=((3, 4),), additions=((1, (1, 2)),), pulses=(1,))
       for suffix in ("blocker_radius_short", "foreign_blockers")},
    "reconnector_periodic_raw_gate": profile(mode=1),
    "reconnector_moving_grid": profile(3, 1),
    "reconnector_repeated": profile(4, additions=((1, (1, 2)), (7, (1, 3)), (13, (1, 4))), pulses=(1, 7, 13)),
    "reconnector_after_void_removal": profile(3, additions=((7, (2, 3)),), pulses=(7,), source=2),
}


def validateReconnectorMetadata(obj, path):
    settings = obj["reconnector"]
    mode = settings.get("mode")
    if type(mode) is not int or mode not in (0, 1, 2) or obj["type"] != 3:
        raise ValueError(f"{path}: invalid reconnector mode or object type")
    fields = {"mode"} if mode == 0 else {"mode", "colors"} if mode == 1 else {"mode", "colors", "minimum", "maximum", "lineage"}
    if set(settings) != fields:
        raise ValueError(f"{path}: incomplete reconnector configuration")
    limits = {"colors": 65535, "minimum": 2 ** 32 - 1, "maximum": 2 ** 32 - 1, "lineage": 2}
    if any(type(settings[key]) is not int or not 0 <= settings[key] <= limits[key] for key in fields - {"mode"}):
        raise ValueError(f"{path}: invalid reconnector filter")


def validateReconnectors(case, failures, label):
    name = case["name"]
    spec = RECONNECTOR_CASES[name]
    settings = case.get("cellFunctions", {}).get("reconnector", {})
    if set(settings) != {"radii", "blockerRadii"} or any(len(values) != 10 or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values) for values in settings.values()):
        raise ValueError(f"{name}: reconnector references require ten finite radii and blocker radii")
    if case["cellFunctions"].get("interval") != 6:
        raise ValueError(f"{name}: invalid reconnector execution interval")
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    expectedSteps = {0, 1} if name == "reconnector_moving_grid" else {0, 1, 5, 6, 7} if name == "reconnector_cadence" else (
        {0, 1, 7, 13, 19} if name == "reconnector_repeated" else {0, 1, 7, 13})
    if set(snapshots) != expectedSteps:
        raise ValueError(f"{name}: invalid reconnector snapshot schedule")
    initial = snapshots[0]
    originals = {obj["id"]: obj for obj in initial["objects"]}
    initialEnergy = removalEnergy(initial)
    source = spec["source"]
    initialTime = initial["timestep"]
    if initialTime != (1 if name == "reconnector_cadence" else 0):
        raise ValueError(f"{name}: invalid initial reconnector clock")
    originalConfig = originals.get(source, {}).get("reconnector")
    for step, snapshot in snapshots.items():
        path = f"{label}.step {step}"
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        expectedIds = set(range(1, spec["count"] + 1))
        if name == "reconnector_after_void_removal" and step >= 1:
            expectedIds.remove(1)
        if set(objects) != expectedIds or len(snapshot["objects"]) != len(expectedIds):
            failures.append(f"{path}: incorrect reconnector object identities")
        reconnectors = {obj["id"]: obj for obj in objects.values() if "reconnector" in obj}
        if set(reconnectors) != {source}:
            raise ValueError(f"{path}: missing or unexpected reconnector identities")
        actor = reconnectors[source]
        validateReconnectorMetadata(actor, path)
        if actor["reconnector"] != originalConfig or actor["reconnector"]["mode"] != spec["mode"]:
            failures.append(f"{path}: reconnector configuration changed")
        pulse = ((initialTime + step - 1) // 6) * 6 - initialTime + 1
        success = int(step > 0 and pulse >= 1 and (spec["pulses"] is None or pulse in spec["pulses"]))
        if actor.get("neural", {}).get("signals", [])[2:3] != [success]:
            failures.append(f"{path}: incorrect reconnector success signal or execution cadence")
        expectedEdges = set(spec["initial"])
        expectedEdges.update(edge for at, edge in spec["additions"] if step >= at)
        expectedEdges.difference_update(edge for at, edge in spec["removals"] if step >= at)
        expectedDirected = expectedEdges | {(second, first) for first, second in expectedEdges}
        directed = []
        for identity, obj in objects.items():
            row = obj["connections"]
            directed.extend((identity, bond["target"]) for bond in row)
            if len(row) > 6:
                failures.append(f"{path}: reconnector exceeded connection capacity")
            if row and (any(type(bond["angle"]) not in (int, float) or not math.isfinite(bond["angle"]) or bond["angle"] < 0 for bond in row)
                        or abs(math.fsum(bond["angle"] for bond in row) - 360) > 1e-3):
                failures.append(f"{path}: invalid cyclic reference angles")
            for bond in row:
                target = bond["target"]
                distance = bond["distance"]
                if target not in originals or identity not in originals:
                    failures.append(f"{path}: dangling bond endpoint")
                    continue
                delta = [(originals[target]["position"][axis] - originals[identity]["position"][axis] + size / 2) % size - size / 2
                         for axis, size in enumerate(case["worldSize"])]
                expectedDistance = math.hypot(*delta)
                if type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0 \
                        or abs(distance - expectedDistance) > 1e-4 + 1e-5 * expectedDistance:
                    failures.append(f"{path}: incorrect connection rest distance")
        if set(directed) != expectedDirected or len(directed) != len(expectedDirected):
            failures.append(f"{path}: incorrect reciprocal graph transaction")
        if abs(removalEnergy(snapshot) - initialEnergy) > 1e-4 + 1e-5 * max(1, initialEnergy):
            failures.append(f"{path}: reconnector total energy is not conserved")
        if name != "reconnector_after_void_removal" and snapshot.get("energies", []):
            failures.append(f"{path}: reconnector emitted unexpected energy particles")
        counts = {}
        for obj in objects.values():
            if "cell" in obj:
                creatureId = obj["cell"]["creatureId"]
                counts[creatureId] = counts.get(creatureId, 0) + 1
        creatures = {creature["id"]: creature for creature in snapshot.get("creatures", [])}
        if set(creatures) != set(counts) or len(creatures) != len(snapshot.get("creatures", [])) \
                or any(creatures[identity]["numCells"] != count for identity, count in counts.items() if identity in creatures):
            failures.append(f"{path}: incorrect live creature identities or counts")
