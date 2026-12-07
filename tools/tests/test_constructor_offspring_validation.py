import copy
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_physics_references import compare
from constructor_offspring_reference_validation import OFFSPRING_CASES


@lru_cache(maxsize=1)
def baseline():
    path = Path(__file__).resolve().parents[2] / "source/Engine/Interface/TestData/CudaPhysicsReference.json.gz"
    with gzip.open(path, "rt") as stream:
        return {case["name"]: case for case in json.load(stream)["cases"] if case["name"] in OFFSPRING_CASES}


def fixture(suffix="root"):
    return {"schemaVersion": 1, "cases": [copy.deepcopy(baseline()["constructor_offspring_" + suffix])]}


class ConstructorOffspringValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testAllVerifiedOffspringProfilesPass(self):
        self.assertEqual(OFFSPRING_CASES, set(baseline()))
        for name in sorted(OFFSPRING_CASES):
            with self.subTest(name=name):
                reference = fixture(name.removeprefix("constructor_offspring_"))
                self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])

    def testSharedWrongAncestorFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["creatures"][1]["ancestorId"] = None
        self.assertRejectedByBoth(reference)

    def testSharedWrongGenerationFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["creatures"][1]["generation"] += 1
        self.assertRejectedByBoth(reference)

    def testSharedWrongGenomeFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["creatures"][1]["genomeId"] += 100
        self.assertRejectedByBoth(reference)

    def testSharedWrongCompletionCounterFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["objects"][0]["constructor"]["offspring"] = 0
        self.assertRejectedByBoth(reference)

    def testSharedWrongParentPopulationFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["creatures"][0]["numCells"] += 1
        self.assertRejectedByBoth(reference)

    def testSharedWrongHeadFlagFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][1]["objects"][-1]["cell"]["headCell"] = False
        self.assertRejectedByBoth(reference)

    def testSharedWrongNodeIndexFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["objects"][-1]["birth"]["nodeIndex"] = 0
        self.assertRejectedByBoth(reference)

    def testSharedWrongNeuralTemplateFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["objects"][-1]["birth"]["weights"][0] = 0.5
        self.assertRejectedByBoth(reference)

    def testSharedEnergyCreationFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][-1]["objects"][-1]["usableEnergy"] += 1
        self.assertRejectedByBoth(reference)

    def testSharedWrongRestLengthFails(self):
        reference = fixture("separation")
        for obj in reference["cases"][0]["snapshots"][2]["objects"][2:]:
            for bond in obj["connections"]:
                bond["distance"] = 0.9
        self.assertRejectedByBoth(reference)

    def testSharedReattachedOffspringFails(self):
        reference = fixture("separation")
        objects = reference["cases"][0]["snapshots"][2]["objects"]
        host, newborn = objects[0], objects[-1]
        host["connections"][0]["angle"] = 180
        newborn["connections"][0]["angle"] = 180
        host["connections"].append({"target": newborn["id"], "distance": 0.8, "angle": 180})
        newborn["connections"].append({"target": host["id"], "distance": 0.8, "angle": 180})
        self.assertRejectedByBoth(reference)

    def testSharedWrongGenomeNodeCountFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"][0]["genomes"][0]["nodeCounts"] = [4]
        self.assertRejectedByBoth(reference)

    def testMissingConstructionSnapshotFails(self):
        reference = fixture()
        reference["cases"][0]["snapshots"].pop(2)
        self.assertRejectedByBoth(reference)

    def testSharedWrongFreeCompletionFails(self):
        reference = fixture("free")
        reference["cases"][0]["snapshots"][-1]["objects"][0]["construction"]["energyMode"] = 2
        self.assertRejectedByBoth(reference)


if __name__ == "__main__":
    unittest.main()
