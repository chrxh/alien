"""Independent identity and energy checks for the fixed void/decay corpus."""

import math


# Removed IDs, first removal snapshot, surviving death-particle count, initial void IDs.
OBJECT_REMOVAL_CASES = {
    "void_triangle_redistribution": ({2}, 1, 0, {2}),
    "void_constructor_reserve": ({2}, 1, 0, {2}),
    "void_isolated": ({1}, 1, 1, {1}),
    "void_muscle_pivot": ({1}, 1, 0, {1}),
    "void_zero_energy": ({1}, 1, 0, {1}),
    "void_static": (set(), 1, 0, {1}),
    "void_under_construction": (set(), 1, 0, {1}),
    "void_activation_delay": (set(), 1, 0, {1}),
    "void_activation_timing": ({1}, 7, 1, {1}),
    "void_neighbor_types": ({1}, 1, 0, {1, 5}),
    "void_no_nonvoid_receiver": ({1}, 1, 1, {1, 2}),
    "void_isolated_moving": ({1}, 1, 1, {1}),
    "void_full_backflow": ({1}, 1, 0, {1}),
    "void_partial_backflow": ({1}, 1, 1, {1}),
    "void_backflow_cap": ({1}, 1, 1, {1}),
    "instant_removal_depot": ({1}, 1, 1, set()),
    "instant_removal_static": (set(), 1, 0, set()),
    "detonator_after_void_removal": ({1}, 1, 1, {1}),
    "reconnector_after_void_removal": ({1}, 1, 1, {1}),
    **{f"void_muscle_restore_{mode}_{profile}": ({1}, 1, 0, {1}) for mode in range(3) for profile in ("full", "clamped")},
    "void_muscle_crawling_reference": ({1}, 1, 0, {1}),
    "decay_cell_low_energy": ({1}, 2, 1, set()),
    "decay_cell_energy_equal": (set(), 1, 0, set()),
    "decay_cell_dying": ({1}, 1, 1, set()),
    "decay_cell_probability_zero": (set(), 1, 0, set()),
    "decay_cell_age": ({1}, 4, 1, set()),
    "decay_cell_age_disabled": (set(), 1, 0, set()),
    "decay_free_low_energy": ({1}, 1, 1, set()),
    "decay_free_energy_equal": (set(), 1, 0, set()),
    "decay_free_probability_zero": (set(), 1, 0, set()),
    "decay_free_age": ({1}, 3, 1, set()),
    "decay_free_age_disabled": (set(), 1, 0, set()),
    "decay_cell_static": (set(), 1, 0, set()),
    "decay_free_static": (set(), 1, 0, set()),
    "decay_cell_layer_minimum": ({1}, 2, 1, set()),
    "decay_free_layer_minimum": ({1}, 1, 1, set()),
    "decay_cell_layer_probability": ({1}, 1, 1, set()),
    "decay_free_layer_probability": ({1}, 1, 1, set()),
    "decay_cell_layer_disabled": (set(), 1, 0, set()),
    "decay_layer_order": (set(), 1, 0, set()),
    "decay_layer_rectangular": ({1}, 1, 1, set()),
    "decay_layer_periodic": ({1}, 1, 1, set()),
    "decay_layer_motion": ({1}, 3, 1, set()),
}


def removalEnergy(snapshot):
    values = [snapshot.get("externalEnergy", 0.0)]
    for obj in snapshot["objects"]:
        values.extend(obj.get(key, 0.0) for key in ("energy", "usableEnergy", "reservedEnergy"))
        values.append(obj.get("depot", {}).get("stored", 0.0))
    values.extend(energy["energy"] for energy in snapshot.get("energies", []))
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Object-removal ledger contains invalid energy")
    return math.fsum(values)


def validateObjectRemoval(case, failures, label):
    name = case["name"]
    removed, firstStep, particleCount, initialVoids = OBJECT_REMOVAL_CASES[name]
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    initial = snapshots[0]
    initialObjects = {obj["id"]: obj for obj in initial["objects"]}
    if {obj["id"] for obj in initial["objects"] if obj.get("void") is True} != initialVoids:
        raise ValueError(f"{name}: invalid initial void markers")
    if any("void" in obj and obj["void"] is not True for obj in initial["objects"]):
        raise ValueError(f"{name}: void markers must be true")
    if not removed <= initialObjects.keys() or initial.get("energies", []):
        raise ValueError(f"{name}: invalid initial removal identity or energy population")
    initialEnergy = removalEnergy(initial)
    if name.startswith("decay_"):
        settings = case.get("cellFunctions", {}).get("decay", {})
        for key in ("minimumEnergy", "probabilities", "maxCellAge", "maxFreeCellAge"):
            values = settings.get(key, [])
            if len(values) != 10 or any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError(f"{name}: missing or invalid decay settings")
        if any(value < 0 for value in settings["minimumEnergy"]) or any(not 0 <= value <= 1 for value in settings["probabilities"]):
            raise ValueError(f"{name}: invalid decay energy/probability range")
    maximumId = max([*initialObjects, *[creature["id"] for creature in initial.get("creatures", [])],
                     *[creature["genomeId"] for creature in initial.get("creatures", [])]])
    for step, snapshot in snapshots.items():
        expectedIds = initialObjects.keys() - removed if step >= firstStep else initialObjects.keys()
        objects = {obj["id"]: obj for obj in snapshot["objects"]}
        if objects.keys() != expectedIds:
            failures.append(f"{label}.step {step}: incorrect removed or surviving object IDs")
        for obj in objects.values():
            if obj["id"] not in initialObjects:
                continue
            if obj.get("void") != initialObjects[obj["id"]].get("void"):
                failures.append(f"{label}.step {step}: void identity changed")
            if name.startswith("decay_"):
                original = initialObjects[obj["id"]]
                expectedAge = original["age"] + (0 if original["static"] else step)
                if obj["age"] != expectedAge:
                    failures.append(f"{label}.step {step}: incorrect decay age")
                if "cell" in obj:
                    expectedState = original["cell"]["state"]
                    if original["static"] and step > 0:
                        expectedState = 0
                    elif name in ("decay_cell_low_energy", "decay_cell_layer_minimum") and step > 0:
                        expectedState = 3
                    elif name == "decay_cell_age" and step > 2:
                        expectedState = 3
                    if obj["cell"]["state"] != expectedState:
                        failures.append(f"{label}.step {step}: incorrect dying-state transition")
            for connection in obj["connections"]:
                if connection["target"] not in objects:
                    failures.append(f"{label}.step {step}: a surviving bond references a removed object")
        energies = snapshot.get("energies", [])
        expectedEnergyIds = {maximumId + 1} if step >= firstStep and particleCount else set()
        if {energy["id"] for energy in energies} != expectedEnergyIds or len(energies) != len(expectedEnergyIds):
            failures.append(f"{label}.step {step}: incorrect death emission identity/count")
        if energies and step >= firstStep and removed:
            emitter = initialObjects[next(iter(removed))]
            amount = emitter.get("energy", 0.0) + emitter.get("usableEnergy", 0.0) + emitter.get("reservedEnergy", 0.0) + emitter.get("depot", {}).get("stored", 0.0)
            factor = 0.25 if name == "void_partial_backflow" else 0.0
            expectedAmount = amount * (1.0 - factor)
            friction = 0.25 if name == "void_isolated_moving" else 0.0
            velocity = [value * (1.0 - friction) for value in emitter["velocity"]]
            timestep = case["timestepSize"]
            for energy in energies:
                if energy["color"] != emitter["color"] or abs(energy["energy"] - expectedAmount) > 1e-4:
                    failures.append(f"{label}.step {step}: incorrect death emission energy/color")
                for axis, size in enumerate(case["worldSize"]):
                    position = (emitter["position"][axis] + emitter["velocity"][axis] * timestep * firstStep
                                + velocity[axis] * timestep * (step - firstStep)) % size
                    error = abs((energy["position"][axis] - position + size / 2) % size - size / 2)
                    if error > 1e-4 or abs(energy["velocity"][axis] - velocity[axis]) > 1e-4:
                        failures.append(f"{label}.step {step}: incorrect death emission position/velocity")
        if step >= firstStep and name.startswith("void_muscle_restore_"):
            if objects.get(3, {}).get("muscle", {}).get("initial", 0) is not None:
                failures.append(f"{label}.step {step}: restored muscle retained its reference")
        if step >= firstStep and name == "void_muscle_crawling_reference":
            if objects.get(3, {}).get("muscle", {}).get("initial") != 1.25:
                failures.append(f"{label}.step {step}: crawling reference was modified")
        ledger = removalEnergy(snapshot)
        if abs(ledger - initialEnergy) > 1e-4 + 1e-5 * max(1.0, initialEnergy):
            failures.append(f"{label}.step {step}: object-removal total energy is not conserved")
        counts = {}
        for obj in objects.values():
            if "cell" in obj:
                creature = obj["cell"]["creatureId"]
                counts[creature] = counts.get(creature, 0) + 1
        creatures = {creature["id"]: creature for creature in snapshot.get("creatures", [])}
        if creatures.keys() != counts.keys() or any(creatures[creature]["numCells"] != count for creature, count in counts.items() if creature in creatures):
            failures.append(f"{label}.step {step}: live creature identities or cell counts differ")
