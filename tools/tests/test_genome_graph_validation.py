import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare


def genome(capture):
    return final(capture)["genomes"][0]


class GenomeGraphValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testDisconnectedNodesMustBecomeVoid(self):
        capture = fixture("graph_void_triangle")
        genome(capture)["graph"][0][10]["cellType"] = 0
        self.assertRejectedByBoth(capture)

    def testShapeConnectionsMustPreserveTheRootComponent(self):
        capture = fixture("graph_void_triangle")
        genome(capture)["graph"][0][0]["cellType"] = 13
        self.assertRejectedByBoth(capture)

    def testConnectedNodeMustKeepItsConstructor(self):
        capture = fixture("graph_void_triangle")
        genome(capture)["graph"][0][5]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testVoidedMemoryMustLoseItsStorage(self):
        capture = fixture("graph_void_triangle")
        genome(capture)["graph"][0][9]["memory"] = [[0.75] + [0] * 7]
        self.assertRejectedByBoth(capture)

    def testRemovedGeneMustDisableItsConstructor(self):
        capture = fixture("graph_void_remove")
        genome(capture)["graph"][0][1]["constructor"] = {"geneIndex": 1, "separation": False, "provideEnergy": 0,
                                                        "branches": 1, "concatenations": 1}
        self.assertRejectedByBoth(capture)

    def testReplacementRootMustKeepItsOwnName(self):
        capture = fixture("graph_root_replace")
        genome(capture)["genes"][0]["name"] = "Graph gene 0"
        self.assertRejectedByBoth(capture)

    def testReplacementRootMustSupplyItsMemoryToTheNewborn(self):
        capture = fixture("graph_root_replace")
        final(capture)["objects"][-1]["memory"]["entries"][0][0] = 0
        self.assertRejectedByBoth(capture)

    def testFallbackCannotProduceAnEmptyGenome(self):
        capture = fixture("graph_void_fallback")
        for key in ("graph", "genes", "geometry", "nodeCounts"):
            genome(capture)[key] = []
        self.assertRejectedByBoth(capture)

    def testFallbackMustPreserveTheLastConnectedNode(self):
        capture = fixture("graph_void_fallback")
        genome(capture)["graph"][0][2]["cellType"] = 13
        self.assertRejectedByBoth(capture)

    def testHomogeneousGenesMustKeepTheirAuthoredRawTypes(self):
        capture = fixture("graph_homogeneous")
        genome(capture)["graph"][0][1]["cellType"] = 0
        self.assertRejectedByBoth(capture)

    def testNonrootBackEdgeMustBeRemoved(self):
        capture = fixture("graph_cycle")
        genome(capture)["graph"][2][0]["constructor"] = {"geneIndex": 1, "separation": False, "provideEnergy": 0,
                                                       "branches": 1, "concatenations": 1}
        self.assertRejectedByBoth(capture)

    def testCycleThroughRootMustRemainIntact(self):
        capture = fixture("graph_cycle")
        genome(capture)["graph"][2][1]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testSeparationLimitMustFollowDepthFirstOrder(self):
        capture = fixture("graph_separation")
        genome(capture)["graph"][0][2]["constructor"]["separation"] = True
        genome(capture)["graph"][1][0]["constructor"]["separation"] = False
        self.assertRejectedByBoth(capture)

    def testRepeatedAcceptedSeparationTargetMustBeRetained(self):
        capture = fixture("graph_separation")
        genome(capture)["graph"][0][3]["constructor"]["separation"] = False
        self.assertRejectedByBoth(capture)

    def testBudgetsMustBeRebuiltAfterCycleRemoval(self):
        capture = fixture("graph_budget")
        final(capture)["objects"][-1]["reservedEnergy"] = 400
        final(capture)["objects"][0]["usableEnergy"] = 500
        self.assertRejectedByBoth(capture)

    def testTransitiveSupplyMustBeCapped(self):
        capture = fixture("graph_budget_cap")
        final(capture)["objects"][-1]["reservedEnergy"] = 51000000000
        self.assertRejectedByBoth(capture)

    def testInfiniteConcatenationsCountOnceForSupply(self):
        capture = fixture("graph_budget_infinite")
        final(capture)["objects"][-1]["reservedEnergy"] = 2147483647 * 200
        self.assertRejectedByBoth(capture)

    def testGraphCleanupCannotChangeMutationAccounting(self):
        capture = fixture("graph_cycle")
        final(capture)["creatures"][0]["mutations"] = 4
        self.assertRejectedByBoth(capture)

    def testSharedIncorrectInitialGraphCannotPass(self):
        capture = fixture("graph_cycle")
        capture["cases"][0]["snapshots"][0]["genomes"][0]["graph"][2][0]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testNewbornActivationMustFollowTheCleanedRoot(self):
        capture = fixture("graph_root_replace")
        final(capture)["objects"][-1]["cell"]["state"] = 1
        self.assertRejectedByBoth(capture)
