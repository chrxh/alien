"""Detonator metadata and fixed scheduling frontiers for the reference corpus."""

import math


DETONATOR_CASES = {
    "detonator_idle": {1}, "detonator_activation": {1}, "detonator_negative_trigger": {1},
    "detonator_trigger_thresholds": set(range(1, 7)), "detonator_countdown_boundaries": set(range(1, 5)),
    "detonator_readiness": set(range(1, 9)), "detonator_static_emitter": {1},
    "detonator_matter_impulse": {1}, "detonator_blast_boundaries": {1}, "detonator_raw_periodic_blast": {1},
    "detonator_periodic_shock": {1}, "detonator_shock_boundaries": {1}, "detonator_shock_flow": {1},
    "detonator_shock_lifetime": {1}, "detonator_chain_zero": {1, 2}, "detonator_chain_unfinished": {1, 2, 3},
    "detonator_color_parameters": {1, 3}, "detonator_after_void_removal": {2},
}


def validateDetonatorMetadata(obj, path):
    state = obj["detonator"]
    if set(state) != {"state", "countdown"} or type(state["state"]) is not int or not 0 <= state["state"] <= 2 \
            or type(state["countdown"]) is not int or not -(2 ** 31) <= state["countdown"] < 2 ** 31 or obj["type"] != 3:
        raise ValueError(f"{path}: invalid detonator state or countdown")


def validateDetonators(case, failures, label):
    name = case["name"]
    settings = case.get("cellFunctions", {}).get("detonator", {})
    if set(settings) != {"radii", "chainProbabilities"}:
        raise ValueError(f"{name}: missing detonator settings")
    for key in settings:
        if len(settings[key]) != 10 or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in settings[key]):
            raise ValueError(f"{name}: invalid detonator parameters")
    if any(value > 1 for value in settings["chainProbabilities"]):
        raise ValueError(f"{name}: invalid chain probability")
    for snapshot in case["snapshots"]:
        step = snapshot["step"]
        slots = (step + 5) // 6
        detonators = {obj["id"]: obj for obj in snapshot["objects"] if "detonator" in obj}
        if detonators.keys() != DETONATOR_CASES[name]:
            raise ValueError(f"{name}: missing or unexpected detonator identities")
        for identity, obj in detonators.items():
            path = f"{label}.step {step}.object {identity}"
            validateDetonatorMetadata(obj, path)
            expected = None
            if name == "detonator_idle":
                expected = (0, 14, 0, 0)
            elif name == "detonator_activation":
                expected = (0, 2, 0, 0) if slots == 0 else (1, 2 - slots, 0, 0) if slots < 3 else (2, 0, 3, max(0, 33 - slots))
            elif name == "detonator_negative_trigger":
                expected = (0, 0, 0, 0) if slots == 0 else (2, 0, 3, max(0, 31 - slots))
            elif name == "detonator_shock_lifetime":
                expected = (2, 0, 3, max(0, 30 - slots))
            elif name == "detonator_after_void_removal":
                expected = (1, 1 - slots, 0, 0) if slots < 2 else (2, 0, 3, max(0, 32 - slots))
            if expected is not None:
                actual = (obj["detonator"]["state"], obj["detonator"]["countdown"], obj["neural"]["event"], obj["neural"]["eventCounter"])
                if actual != expected:
                    failures.append(f"{path}: detonator activation, countdown, or event frontier differs")
