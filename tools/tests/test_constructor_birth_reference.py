import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_physics_references import compare


def capture():
    def obj(identity, energy, target):
        return {"id": identity, "type": 3, "color": 0, "static": False, "stiffness": 0,
                "energy": 0, "usableEnergy": energy, "age": 0, "position": [40, 40], "velocity": [0, 0],
                "connections": [{"target": target, "distance": 1, "angle": 360}],
                "cell": {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                         "headCell": False, "creatureId": 4, "frontAngle": None}}
    initial = {"step": 0, "timestep": 0, "externalEnergy": 0, "energies": [],
               "objects": [obj(1, 1000, 2), obj(2, 100, 1)], "creatures": [{"id": 4, "numCells": 2}]}
    snapshots = [initial]
    for step in (1, 7, 13, 19, 25, 37):
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=step, timestep=step)
        snapshot["creatures"][0]["numCells"] = 3
        snapshot["objects"][0]["usableEnergy"] = 900
        snapshot["objects"][0]["connections"] = [{"target": 2, "distance": 1, "angle": 180}, {"target": 5, "distance": 1, "angle": 180}]
        child = obj(5, 100, 1)
        child["birth"] = {"geneIndex": 1, "nodeIndex": 0, "concatenation": 0, "branch": 0, "constructionId": 17,
                          "cellType": 0, "weights": [1 if row == column else 0 for row in range(12) for column in range(16)], "biases": [0] * 12,
                          "activationFunctions": [2] * 12, "connectionWeights": [1, 0, 0, 0, 0, 0]}
        snapshot["objects"].append(child)
        snapshots.append(snapshot)
    return {"schemaVersion": 1, "backend": "CUDA", "cases": [{"name": "constructor_birth_single", "deterministic": True,
            "worldSize": [128, 128], "cellFunctions": {"constructor": {}}, "snapshots": snapshots}]}


class ConstructorBirthComparisonTests(unittest.TestCase):
    def testValidBirthComparesAllNewbornFields(self):
        reference = capture()
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        for field in ("position", "weights", "biases", "connectionWeights"):
            candidate = copy.deepcopy(reference)
            child = candidate["cases"][0]["snapshots"][1]["objects"][2]
            (child[field] if field == "position" else child["birth"][field])[0] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSharedWrongBirthScheduleFails(self):
        reference = capture()
        snapshot = reference["cases"][0]["snapshots"][1]
        snapshot["objects"].pop()
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedWrongGenealogyFails(self):
        for field in ("geneIndex", "nodeIndex", "concatenation", "branch", "constructionId", "cellType"):
            reference = capture()
            reference["cases"][0]["snapshots"][1]["objects"][2]["birth"][field] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedWrongNeuralTemplateFails(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["objects"][2]["birth"]["weights"][0] += 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedEnergyCreationFails(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["objects"][2]["usableEnergy"] += 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedAsymmetricConnectionFails(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["objects"][2]["connections"] = []
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testMissingNewbornMetadataRejectsCapture(self):
        reference = capture()
        del reference["cases"][0]["snapshots"][1]["objects"][2]["birth"]
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testWrongNewbornIdsFail(self):
        reference = capture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][2]["id"] += 1
        self.assertFalse(compare(reference, candidate)["passed"])

    def testSharedBadNeuralDimensionsRejectCapture(self):
        reference = capture()
        reference["cases"][0]["snapshots"][1]["objects"][2]["birth"]["weights"].pop()
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))


if __name__ == "__main__":
    unittest.main()
