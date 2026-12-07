import copy
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_physics_references import compare
from genome_mutation_reference_validation import GENOME_CASES


@lru_cache(maxsize=1)
def baseline():
    path = Path(__file__).resolve().parents[2] / "source/Engine/Interface/TestData/CudaPhysicsReference.json.gz"
    with gzip.open(path, "rt") as stream:
        return {case["name"]: case for case in json.load(stream)["cases"] if case["name"] in GENOME_CASES}


def fixture(suffix):
    return {"schemaVersion": 1, "cases": [copy.deepcopy(baseline()["constructor_genome_" + suffix])]}


def final(capture):
    return capture["cases"][0]["snapshots"][-1]


def syncNewbornNetwork(capture):
    snapshot = final(capture)
    network = snapshot["genomes"][-1]["genes"][0]["nodes"][0]
    for key, values in network.items():
        snapshot["objects"][-1]["birth"][key] = copy.deepcopy(values)


class GenomeMutationValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testAllVerifiedGenomeCasesPass(self):
        self.assertEqual(GENOME_CASES, set(baseline()))
        for name in sorted(GENOME_CASES):
            with self.subTest(name=name):
                reference = fixture(name.removeprefix("constructor_genome_"))
                self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])

    def testGaussianReportRetainsSampleCountsAndErrors(self):
        reference = fixture("neurons")
        case = compare(reference, copy.deepcopy(reference))["cases"][0]
        self.assertEqual("genome_allocation_lifecycle_and_neural_mutation_distributions", case["comparison"])
        report = case["genomeMutation"]
        self.assertEqual(46080, report["reference"]["weights"]["count"])
        self.assertEqual(3072, report["reference"]["biases"]["count"])
        self.assertEqual(0, report["weightsKsStatistic"])
        self.assertAlmostEqual(math.sqrt(math.log(2e6) / (2 * 46080)), report["reference"]["weights"]["theoreticalKsLimit"])

    def testSharedWrongMutationRateFails(self):
        reference = fixture("neurons")
        reference["cases"][0]["snapshots"][0]["genomes"][0]["mutationRates"][0][1] = 0.1
        self.assertRejectedByBoth(reference)

    def testSharedLostGenomeNameFails(self):
        reference = fixture("copy_root")
        final(reference)["genomes"][0]["name"] = "Different genome"
        self.assertRejectedByBoth(reference)

    def testSharedUnallocatedGenomeFails(self):
        reference = fixture("copy_root")
        final(reference)["genomes"][0]["id"] = 3
        self.assertRejectedByBoth(reference)

    def testSharedPassiveGenomeMutationFails(self):
        reference = fixture("copy_shared")
        final(reference)["genomes"][0]["genes"][0]["nodes"][0]["biases"][0] = 0.5
        self.assertRejectedByBoth(reference)

    def testSharedZeroMutationChangesFail(self):
        reference = fixture("copy_root")
        final(reference)["genomes"][0]["genes"][0]["nodes"][0]["biases"][0] = 0.1
        self.assertRejectedByBoth(reference)

    def testSharedNewbornIgnoringMutationFails(self):
        reference = fixture("neurons")
        final(reference)["objects"][-1]["birth"]["biases"] = [0] * 12
        self.assertRejectedByBoth(reference)

    def testSharedBiasedGaussianFails(self):
        reference = fixture("neurons")
        for network in final(reference)["genomes"][0]["genes"][0]["nodes"]:
            network["biases"] = [value + 0.05 for value in network["biases"]]
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedNonquantizedWeightsFail(self):
        reference = fixture("neurons")
        final(reference)["genomes"][0]["genes"][0]["nodes"][0]["weights"][0] += 0.001
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedMissingWeightNoiseFails(self):
        reference = fixture("neurons")
        for network in final(reference)["genomes"][0]["genes"][0]["nodes"]:
            network["weights"] = [int(row == col) for row in range(12) for col in range(16)]
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedMissingConnectionNoiseFails(self):
        reference = fixture("connections")
        for network in final(reference)["genomes"][0]["genes"][0]["nodes"]:
            network["connectionWeights"] = [1, 0, 0, 0, 0, 0]
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedMissingConnectionClampFails(self):
        reference = fixture("connections")
        final(reference)["genomes"][0]["genes"][0]["nodes"][0]["connectionWeights"][0] = 1.1
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedConstantActivationEnumsFail(self):
        reference = fixture("activation")
        for network in final(reference)["genomes"][0]["genes"][0]["nodes"]:
            network["activationFunctions"] = [2] * 12
        syncNewbornNetwork(reference)
        self.assertRejectedByBoth(reference)

    def testSharedMissingMutationCountersFail(self):
        reference = fixture("neurons")
        for creature in final(reference)["creatures"]:
            creature["mutations"] = 3
            creature["lineageMutations"] = 0.125
        self.assertRejectedByBoth(reference)

    def testSharedNonfiniteInheritedCounterFails(self):
        reference = fixture("neurons")
        final(reference)["creatures"][-1]["mutations"] = float("nan")
        self.assertRejectedByBoth(reference)

    def testSharedIncorrectLineageResetFails(self):
        reference = fixture("copy_lineage")
        for creature in final(reference)["creatures"]:
            creature["lineageId"] = 11
        self.assertRejectedByBoth(reference)

    def testSharedMutatedInitialGenomeFails(self):
        reference = fixture("neurons")
        reference["cases"][0]["snapshots"][0]["genomes"][0]["genes"][0]["nodes"][0]["biases"][0] = 0.05
        self.assertRejectedByBoth(reference)

    def testDivergentOffspringCannotUseItsParentNetwork(self):
        reference = fixture("divergent")
        final(reference)["objects"][-1]["birth"]["biases"][0] = 0
        self.assertRejectedByBoth(reference)

    def testDivergentOffspringCannotFinishAtParentNodeCount(self):
        reference = fixture("divergent")
        final(reference)["objects"].pop()
        final(reference)["creatures"][-1]["numCells"] -= 1
        self.assertRejectedByBoth(reference)

    def testDivergentConstructionRecheckMustRequestExternalEnergy(self):
        reference = fixture("divergent_inflow")
        snapshot = reference["cases"][0]["snapshots"][1]
        snapshot["externalEnergy"] = 300
        snapshot["objects"][0]["reservedEnergy"] = 0
        self.assertRejectedByBoth(reference)

    def testDivergentChildConstructorMustReceiveItsOwnGenomeReserve(self):
        reference = fixture("divergent_inflow")
        snapshot = final(reference)
        snapshot["objects"][-2]["reservedEnergy"] = 100
        snapshot["objects"][0]["usableEnergy"] += 100
        self.assertRejectedByBoth(reference)


if __name__ == "__main__":
    unittest.main()
