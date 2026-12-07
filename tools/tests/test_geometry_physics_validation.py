import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry_physics_validation import accelerations, validateGeometryPhysics


def capture():
    objects = [{"id": 1, "position": [2, 1], "velocity": [0, 0], "stiffness": 1, "static": False,
                "connections": [{"target": 2, "distance": 1, "angle": 360}], "constructor": {"lastChild": None}},
               {"id": 2, "position": [1, 1], "velocity": [0, 0], "stiffness": 1, "static": False,
                "connections": [{"target": 1, "distance": 1, "angle": 360}]}]
    return {"name": "constructor_geometry_shape_1", "worldSize": [128, 128], "timestepSize": 0.1,
            "cellFunctions": {"constructorGeometry": dict.fromkeys(("friction", "innerFriction", "pressure", "viscosity", "minDistance"), 0)},
            "snapshots": [{"step": step, "timestep": step, "objects": copy.deepcopy(objects)} for step in range(242)]}


def validate(case):
    failures = []
    def close(expected, actual, path, period=None):
        error = abs(expected - actual) if period is None else abs((expected - actual + period / 2) % period - period / 2)
        if error > 1e-4 + 1e-5 * max(abs(expected), abs(actual)):
            failures.append(path)
    validateGeometryPhysics(case, close, failures, "test")
    return failures


class GeometryPhysicsTests(unittest.TestCase):
    def testEquilibriumPreservesEveryStepAndInput(self):
        fixture = capture()
        original = copy.deepcopy(fixture)
        self.assertEqual([], validate(fixture))
        self.assertEqual(original, fixture)

    def testSpringPairHasAnalyticOppositeForces(self):
        objects = {obj["id"]: obj for obj in capture()["snapshots"][0]["objects"]}
        positions = {1: [3, 1], 2: [1, 1]}
        forces = accelerations(objects, positions, [128, 128], False)
        self.assertAlmostEqual(-1 / 3, forces[1][0])
        self.assertAlmostEqual(1 / 3, forces[2][0])
        self.assertEqual(0, forces[1][1])

    def testAngularJointConservesForceAndTorque(self):
        positions = {1: [0, 0], 2: [1, 0], 3: [0, 1]}
        objects = {1: {"stiffness": 1, "connections": [{"target": 2, "distance": 1, "angle": 90}, {"target": 3, "distance": 1, "angle": 270}]},
                   2: {"stiffness": 0, "connections": [{"target": 1, "distance": 1, "angle": 360}]},
                   3: {"stiffness": 0, "connections": [{"target": 1, "distance": 1, "angle": 360}]}}
        forces = accelerations(objects, positions, [128, 128], True)
        self.assertAlmostEqual(0.18, forces[1][0])
        self.assertAlmostEqual(0.18, forces[1][1])
        for axis in range(2):
            self.assertAlmostEqual(0, sum(force[axis] for force in forces.values()))
        self.assertAlmostEqual(0, sum(positions[identity][0] * force[1] - positions[identity][1] * force[0] for identity, force in forces.items()))

    def testMissingTimestepRejectsCapture(self):
        fixture = capture()
        fixture["snapshots"].pop(80)
        with self.assertRaises(ValueError):
            validate(fixture)

    def testVelocityErrorFailsEvenWithoutBackendDisagreement(self):
        fixture = capture()
        fixture["snapshots"][80]["objects"][0]["velocity"][0] = 0.01
        self.assertTrue(any("Verlet velocity" in failure for failure in validate(fixture)))

    def testPositionErrorFailsEvenWithoutBackendDisagreement(self):
        fixture = capture()
        fixture["snapshots"][80]["objects"][0]["position"][0] += 0.01
        self.assertTrue(any("Verlet position" in failure for failure in validate(fixture)))

    def testWrongForceProfileRejectsCapture(self):
        fixture = capture()
        fixture["cellFunctions"]["constructorGeometry"]["friction"] = 0.1
        with self.assertRaises(ValueError):
            validate(fixture)

    def testBirthOutsideExecutionCadenceFails(self):
        fixture = capture()
        for snapshot in fixture["snapshots"][2:]:
            snapshot["objects"].append({"id": 3, "position": [2.5, 1], "velocity": [0, 0], "stiffness": 0,
                                        "static": False, "connections": []})
        self.assertTrue(any("cadence" in failure for failure in validate(fixture)))

    def testNewbornVelocityMustMatchItsParent(self):
        fixture = capture()
        for snapshot in fixture["snapshots"][1:]:
            snapshot["objects"].append({"id": 3, "position": [2.5, 1], "velocity": [0.01, 0], "stiffness": 0,
                                        "static": False, "connections": []})
        self.assertTrue(any("newborn velocity" in failure for failure in validate(fixture)))


class GeometryComparisonIntegrationTests(unittest.TestCase):
    @staticmethod
    def reference():
        import gzip
        import json
        from functools import lru_cache
        if not hasattr(GeometryComparisonIntegrationTests, "_load"):
            @lru_cache(maxsize=1)
            def load():
                path = Path(__file__).resolve().parents[2] / "source/Engine/Interface/TestData/CudaPhysicsReference.json.gz"
                with gzip.open(path, "rt") as stream:
                    baseline = json.load(stream)
                fixture = next(case for case in baseline["cases"] if case["name"] == "constructor_geometry_shape_1")
                return {"schemaVersion": 1, "cases": [fixture]}
            GeometryComparisonIntegrationTests._load = load
        return copy.deepcopy(GeometryComparisonIntegrationTests._load())

    def testVerifiedCaptureUsesLocalPhysicsAndReportsSeparation(self):
        from compare_physics_references import compare
        reference = self.reference()
        report = compare(reference, copy.deepcopy(reference))
        self.assertTrue(report["passed"])
        case = report["cases"][0]
        self.assertEqual("local_verlet_birth_kinematics_and_topology", case["comparison"])
        self.assertEqual(241, case["physicsStepsValidatedPerBackend"])
        self.assertEqual({"position": 0, "velocity": 0}, case["trajectorySeparation"])

    def testInitialRigidTranslationRemainsAComparisonFailure(self):
        from compare_physics_references import compare
        reference = self.reference()
        candidate = copy.deepcopy(reference)
        for snapshot in candidate["cases"][0]["snapshots"]:
            for obj in snapshot["objects"]:
                obj["position"][0] += 0.005
        report = compare(reference, candidate)
        self.assertFalse(report["passed"])
        self.assertTrue(any("step 0" in failure and "position" in failure for failure in report["cases"][0]["failures"]))

    def testSharedVelocityErrorFailsFullComparison(self):
        from compare_physics_references import compare
        reference = self.reference()
        reference["cases"][0]["snapshots"][80]["objects"][0]["velocity"][0] += 0.01
        report = compare(reference, copy.deepcopy(reference))
        self.assertFalse(report["passed"])
        self.assertTrue(any("Verlet velocity" in failure for failure in report["cases"][0]["failures"]))

    def testSharedFinalPositionErrorFailsFullComparison(self):
        from compare_physics_references import compare
        reference = self.reference()
        reference["cases"][0]["snapshots"][-1]["objects"][0]["position"][0] += 0.01
        report = compare(reference, copy.deepcopy(reference))
        self.assertFalse(report["passed"])
        self.assertTrue(any("Verlet position" in failure for failure in report["cases"][0]["failures"]))

    def testSharedWrongBondDistanceFailsFullComparison(self):
        from compare_physics_references import compare
        reference = self.reference()
        reference["cases"][0]["snapshots"][80]["objects"][0]["connections"][0]["distance"] += 0.1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedNewbornVelocityErrorFailsFullComparison(self):
        from compare_physics_references import compare
        reference = self.reference()
        initial = {obj["id"] for obj in reference["cases"][0]["snapshots"][0]["objects"]}
        child = next(obj for obj in reference["cases"][0]["snapshots"][1]["objects"] if obj["id"] not in initial)
        child["velocity"][0] += 0.01
        report = compare(reference, copy.deepcopy(reference))
        self.assertFalse(report["passed"])
        self.assertTrue(any("newborn velocity" in failure for failure in report["cases"][0]["failures"]))

    def testSmallSystematicTransportErrorExceedsLocalPositionBudget(self):
        from compare_physics_references import compare
        reference = self.reference()
        for snapshot in reference["cases"][0]["snapshots"]:
            for obj in snapshot["objects"]:
                obj["position"][0] += snapshot["step"] / 241 * 0.005
        report = compare(reference, copy.deepcopy(reference))
        self.assertFalse(report["passed"])
        self.assertTrue(any("local integration residual" in failure for failure in report["cases"][0]["failures"]))


if __name__ == "__main__":
    unittest.main()
