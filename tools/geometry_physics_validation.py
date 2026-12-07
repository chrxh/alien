"""Check every spring/Verlet update against the recorded state and fixed profile."""

import math

DENSE_GEOMETRY_CASES = {"constructor_geometry_shape_" + str(shape) for shape in range(8)}


def direction(first, second, world):
    result = [second[axis] - first[axis] for axis in range(2)]
    return [value - round(value / world[axis]) * world[axis] for axis, value in enumerate(result)]


def angle(vector):
    distance = math.hypot(*vector)
    if distance < 1e-4:
        return 0.0
    sine = math.degrees(math.asin(max(-1, min(1, -vector[1] / distance))))
    return 90 - sine if vector[0] >= 0 else sine + 270


def normalized(value, minimum=0):
    return (value - minimum) % 360 + minimum


def accelerations(objects, positions, world, angular):
    result = {identity: [0.0, 0.0] for identity in objects}
    for identity, obj in objects.items():
        bonds = obj["connections"]
        if not bonds:
            continue
        previous = bonds[-1]["target"]
        before = direction(positions[identity], positions[previous], world)
        previousAngle = angle(before)
        stiffness = obj["stiffness"] ** 2
        for bond in bonds:
            other = bond["target"]
            delta = direction(positions[identity], positions[other], world)
            distance = math.hypot(*delta)
            unit = [value / distance for value in delta] if distance > 1e-4 else [1.0, 0.0]
            strength = (distance - bond["distance"]) * (stiffness + objects[other]["stiffness"] ** 2) / 6
            for axis in range(2):
                result[identity][axis] += unit[axis] * strength
            if angular:
                currentAngle = angle(delta)
                theta = normalized(currentAngle - previousAngle)
                sign = -1 if theta < bond["angle"] else 1
                magnitude = 5e-4 * abs(normalized(theta - bond["angle"], -180)) * stiffness
                firstScale = sign * magnitude / max(delta[0] ** 2 + delta[1] ** 2, 0.1)
                secondScale = sign * magnitude / max(before[0] ** 2 + before[1] ** 2, 0.1)
                first = [delta[1] * firstScale, -delta[0] * firstScale]
                second = [-before[1] * secondScale, before[0] * secondScale]
                for axis in range(2):
                    result[identity][axis] -= first[axis] + second[axis]
                    result[other][axis] += first[axis]
                    result[previous][axis] += second[axis]
                previousAngle = currentAngle
            before = delta
            previous = other
    return result


def validateGeometryPhysics(case, close, failures, label):
    snapshots = {snapshot["step"]: snapshot for snapshot in case["snapshots"]}
    if set(snapshots) != set(range(242)):
        raise ValueError("Dense construction physics requires every timestep through 241")
    world = case["worldSize"]
    dt = case["timestepSize"]
    if not math.isclose(0.1, dt, rel_tol=0, abs_tol=2e-9):
        raise ValueError("Dense construction physics changed its fixed timestep size")

    def ulp(value):
        value = abs(value)
        return 2 ** max(-149, math.floor(math.log2(value)) - 23) if value else 2 ** -149

    def check(expected, actual, path, period=None):
        error = abs(expected - actual) if period is None else abs((expected - actual + period / 2) % period - period / 2)
        scale = max(abs(expected), abs(actual))
        limit = 2 * ulp(scale) if period is not None else max(1e-5, 16 * ulp(scale))
        close(expected, actual, path, period)
        if error > limit:
            failures.append(f"{path}: local integration residual {error:.9g} exceeds {limit:.9g}")
    config = case["cellFunctions"]["constructorGeometry"]
    if any(config.get(key) != 0 for key in ("friction", "innerFriction", "pressure", "viscosity", "minDistance")):
        raise ValueError("Dense construction physics must use the fixed spring-only force profile")
    for step in range(1, 242):
        oldSnapshot, newSnapshot = snapshots[step - 1], snapshots[step]
        if oldSnapshot["timestep"] != step - 1 or newSnapshot["timestep"] != step:
            raise ValueError("Dense construction physics changed its fixed simulation clock")
        old = {obj["id"]: obj for obj in oldSnapshot["objects"]}
        new = {obj["id"]: obj for obj in newSnapshot["objects"]}
        if not old.keys() <= new.keys():
            raise ValueError("Dense construction physics unexpectedly removed an object")
        for obj in [*old.values(), *new.values()]:
            if obj["static"] or any(len(obj[key]) != 2 or any(not math.isfinite(value) for value in obj[key]) for key in ("position", "velocity")):
                raise ValueError("Dense construction physics requires finite, movable objects")
        positions = {identity: obj["position"] for identity, obj in old.items()}
        moved = {identity: new[identity]["position"] for identity in old}
        angular = oldSnapshot["timestep"] % 3 == 0
        first = accelerations(old, positions, world, angular)
        second = accelerations(old, moved, world, angular)
        for identity, obj in old.items():
            path = f"{label}.step {step}.object {identity}"
            for axis in range(2):
                position = obj["position"][axis] + obj["velocity"][axis] * dt + first[identity][axis] * dt * dt / 2
                velocity = obj["velocity"][axis] + (first[identity][axis] + second[identity][axis]) * dt / 2
                check(position, new[identity]["position"][axis], f"{path}.Verlet position[{axis}]", world[axis])
                check(velocity, new[identity]["velocity"][axis], f"{path}.Verlet velocity[{axis}]")
        born = new.keys() - old.keys()
        if len(born) > 1 or (born and oldSnapshot["timestep"] % 6 != 0):
            failures.append(f"{label}.step {step}: birth violates constructor execution cadence")
        for identity in born:
            previous = old[1]["constructor"]["lastChild"]
            if previous is None:
                expected = [moved[1][0] + 0.5, moved[1][1]]
            else:
                offset = direction(moved[1], moved[previous], world)
                expected = [moved[1][axis] + offset[axis] / 2 for axis in range(2)]
            for axis in range(2):
                check(expected[axis], new[identity]["position"][axis], f"{label}.step {step}.newborn placement[{axis}]", world[axis])
                check(new[1]["velocity"][axis], new[identity]["velocity"][axis], f"{label}.step {step}.newborn velocity[{axis}]")
