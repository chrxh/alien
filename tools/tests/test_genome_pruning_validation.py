import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare


def retained(capture):
    return final(capture)["genomes"][-1]


class GenomePruningValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testDisconnectedCycleCannotKeepUnreachableGenes(self):
        capture = fixture("prune_disconnected")
        original = capture["cases"][0]["snapshots"][0]["genomes"][0]
        for key in ("genes", "geometry", "nodeCounts", "graph"):
            retained(capture)[key].append(copy.deepcopy(original[key][1]))
        self.assertRejectedByBoth(capture)

    def testPruningCannotLoseTheRoot(self):
        capture = fixture("prune_disconnected")
        for key in ("genes", "geometry", "nodeCounts", "graph"):
            retained(capture)[key].pop(0)
        self.assertRejectedByBoth(capture)

    def testRetainedGeneMustKeepItsOwnName(self):
        capture = fixture("prune_disconnected")
        retained(capture)["genes"][1]["name"] = "Prune gene 1"
        self.assertRejectedByBoth(capture)

    def testConstructorTargetMustUseTheCompactedIndex(self):
        capture = fixture("prune_disconnected")
        retained(capture)["graph"][0][1]["constructor"]["geneIndex"] = 2
        self.assertRejectedByBoth(capture)

    def testRemovedInjectorPayloadMustFallBackToRoot(self):
        capture = fixture("prune_injector")
        retained(capture)["graph"][0][0]["injector"] = 1
        self.assertRejectedByBoth(capture)

    def testRetainedInjectorPayloadMustUseTheCompactedIndex(self):
        capture = fixture("prune_injector")
        retained(capture)["graph"][1][0]["injector"] = 2
        self.assertRejectedByBoth(capture)

    def testConstructorOnVoidNodeStillRetainsItsTarget(self):
        capture = fixture("prune_void_constructor")
        for key in ("genes", "geometry", "nodeCounts", "graph"):
            retained(capture)[key].pop()
        self.assertRejectedByBoth(capture)

    def testVoidConstructorMustRetainItsRemappedReference(self):
        capture = fixture("prune_void_constructor")
        retained(capture)["graph"][1][0]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testMemoryMustComeFromTheRetainedGene(self):
        capture = fixture("prune_memory")
        retained(capture)["graph"][1][0]["memory"][0][0] = 0.25
        self.assertRejectedByBoth(capture)

    def testPassiveSharedGenomeCannotBePruned(self):
        capture = fixture("prune_shared")
        snapshot = final(capture)
        snapshot["genomes"][0] = copy.deepcopy(snapshot["genomes"][-1])
        snapshot["genomes"][0]["id"] = 13
        self.assertRejectedByBoth(capture)

    def testCleanupCannotIncreaseMutationAccounting(self):
        capture = fixture("prune_disconnected")
        for creature in final(capture)["creatures"]:
            creature["mutations"] = 4
            creature["lineageMutations"] = 1.125
        self.assertRejectedByBoth(capture)

    def testPruningCannotSuppressTheBirth(self):
        capture = fixture("prune_disconnected")
        final(capture)["objects"].pop()
        self.assertRejectedByBoth(capture)

    def testNewbornMustUseTheRootNetwork(self):
        capture = fixture("prune_disconnected")
        final(capture)["objects"][-1]["birth"]["biases"][0] = 0.25
        self.assertRejectedByBoth(capture)

    def testPruningCannotChangeConstructionCost(self):
        capture = fixture("prune_disconnected")
        final(capture)["objects"][0]["usableEnergy"] = 800
        self.assertRejectedByBoth(capture)

    def testFullyReachableCycleThroughRootMustKeepAllGenes(self):
        capture = fixture("prune_all_reachable")
        for key in ("genes", "geometry", "nodeCounts", "graph"):
            retained(capture)[key].pop()
        self.assertRejectedByBoth(capture)

    def testSharedIncorrectInitialGraphCannotPass(self):
        capture = fixture("prune_disconnected")
        capture["cases"][0]["snapshots"][0]["genomes"][0]["graph"][0][1]["constructor"] = None
        self.assertRejectedByBoth(capture)
