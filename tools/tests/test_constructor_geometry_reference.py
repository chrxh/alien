import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_physics_references import compare
from test_constructor_birth_reference import capture as basicCapture


def capture(mergeSurvivor=7):
    result = basicCapture()
    fixture = result["cases"][0]
    fixture["name"] = "constructor_geometry_failed_pair"
    fixture["cellFunctions"] = {"constructor": {}, "constructorGeometry": {"shape": 0, "nodes": 1, "stiffness": 0, "connectionDistance": 1,
        "friction": 0, "innerFriction": 0, "pressure": 0, "viscosity": 0, "minDistance": 0}}
    initial = fixture["snapshots"][0]
    source, anchor = initial["objects"]
    source["construction"] = {"autoInterval": 0, "angle": -150, "energyMode": 2, "separation": False, "branches": 1, "concatenations": 1}
    source["constructor"] = {"geneIndex": 1, "offspring": 0, "lastChild": None}
    source["neural"] = {"signals": [1, 0, 0, 0, 0, 0, 0, 0], "memory": [0] * 4,
                        "highlight": 0, "event": 0, "eventCounter": 0, "eventPosition": [0, 0]}
    source["connections"] = [{"target": 2, "distance": 1, "angle": 360}, {"target": 3, "distance": 1, "angle": 0}]
    extra = copy.deepcopy(anchor)
    extra["id"] = 3
    initial["objects"].append(extra)
    initial["genomes"] = [{"id": 4}]
    initial["creatures"] = [{"id": 5, "numCells": 3, "nextConstructionId": 17}]
    snapshots = [initial]
    for attempts, step in enumerate((1, 7, 13), 1):
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=step, timestep=step)
        snapshot["objects"][0]["constructor"]["lastChild"] = 6 + 2 * (attempts - 1)
        snapshot["objects"][0]["neural"]["signals"][4] = 1
        snapshot["creatures"][0]["nextConstructionId"] = 17 + attempts
        emissions = [(7, 100)] if attempts == 1 else [(7, 100), (9, 100)] if attempts == 2 else [(mergeSurvivor, 200), (11, 100)]
        snapshot["energies"] = [{"id": identity, "energy": amount, "color": 0,
            "position": [40.25, 39.566986083984375], "velocity": [0, 0]} for identity, amount in emissions]
        snapshots.append(snapshot)
    fixture["snapshots"] = snapshots
    return result


class ConstructorGeometryComparisonTests(unittest.TestCase):
    def testBothLegalMergeSurvivorsCompare(self):
        self.assertTrue(compare(capture(7), capture(9))["passed"])

    def testIllegalMergeSurvivorRejectsCapture(self):
        with self.assertRaises(ValueError):
            compare(capture(7), capture(8))

    def testNormalizationPreservesInput(self):
        candidate = capture(9)
        original = copy.deepcopy(candidate)
        self.assertTrue(compare(capture(7), candidate)["passed"])
        self.assertEqual(original, candidate)

    def testMergeAmountsRemainStrict(self):
        candidate = capture(9)
        candidate["cases"][0]["snapshots"][-1]["energies"][0]["energy"] += 1
        with self.assertRaises(ValueError):
            compare(capture(), candidate)

    def testSharedWrongConstructionCounterFails(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["creatures"][0]["nextConstructionId"] += 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedBrokenOriginalBondFails(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["objects"][0]["connections"].pop()
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testEmissionPositionRemainsStrict(self):
        candidate = capture(9)
        candidate["cases"][0]["snapshots"][-1]["energies"][0]["position"][0] += 1
        self.assertFalse(compare(capture(), candidate)["passed"])


if __name__ == "__main__":
    unittest.main()
