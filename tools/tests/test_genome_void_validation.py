import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare
from genome_void_reference_validation import rawNode


def graph(capture):
    return final(capture)["genomes"][0]["graph"][0]


class GenomeVoidValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testRestorationReportRetainsAllSamples(self):
        capture = fixture("void_restore")
        report = compare(capture, copy.deepcopy(capture))["cases"][0]["genomeMutation"]["reference"]
        self.assertEqual(4096, report["eligibleNodes"])
        self.assertEqual(4096, report["restoredNodes"])
        self.assertEqual(4096, sum(report["cellTypes"]))

    def testVoidMutationCannotChangeTheFirstNode(self):
        capture = fixture("void_restore")
        graph(capture)[0]["cellType"] = 13
        self.assertRejectedByBoth(capture)

    def testVoidMutationMustPreserveBoundaryMemory(self):
        capture = fixture("void_restore")
        graph(capture)[-1]["memory"][0][0] = 0
        self.assertRejectedByBoth(capture)

    def testFullProbabilityMustToggleEligibleNodes(self):
        capture = fixture("void_to_void")
        graph(capture)[1] = rawNode(1, 0)
        self.assertRejectedByBoth(capture)

    def testActualVoidNodeMustLoseItsConstructor(self):
        capture = fixture("void_to_void")
        graph(capture)[1] = rawNode(13, 0)
        self.assertRejectedByBoth(capture)

    def testHomogeneousVoidNodeMustKeepItsConstructor(self):
        capture = fixture("void_homogeneous")
        graph(capture)[1]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testHomogeneousMemoryMustDetermineThePhysicalCellType(self):
        capture = fixture("void_homogeneous_memory")
        final(capture)["objects"][-1]["birth"]["cellType"] = 1
        self.assertRejectedByBoth(capture)

    def testHiddenMemoryCannotDetermineThePhysicalCellType(self):
        capture = fixture("void_homogeneous_hidden")
        final(capture)["objects"][-1]["birth"]["cellType"] = 11
        self.assertRejectedByBoth(capture)

    def testVoidMutationCannotChangeNeuralGenes(self):
        capture = fixture("void_restore")
        final(capture)["genomes"][0]["genes"][0]["nodes"][1]["biases"][0] = 0.5
        self.assertRejectedByBoth(capture)

    def testVoidAccountingMustCountSelectedNodes(self):
        capture = fixture("void_homogeneous")
        for value in final(capture)["creatures"]:
            value["mutations"] = 3
            value["lineageMutations"] = 0.125
        self.assertRejectedByBoth(capture)

    def testVoidLineageThresholdMustAllocateANewLineage(self):
        capture = fixture("void_lineage")
        for value in final(capture)["creatures"]:
            value["lineageId"] = 11
        self.assertRejectedByBoth(capture)

    def testVoidLineageThresholdMustResetItsCounter(self):
        capture = fixture("void_lineage")
        for value in final(capture)["creatures"]:
            value["lineageMutations"] = 0.125 + 1 / 3
        self.assertRejectedByBoth(capture)

    def testFullRestorationCannotLeaveAnInteriorVoid(self):
        capture = fixture("void_restore")
        graph(capture)[1] = rawNode(13, 0)
        self.assertRejectedByBoth(capture)

    def testRestoredTypesMustBeValidNonVoidEnums(self):
        capture = fixture("void_restore")
        graph(capture)[1]["cellType"] = 14
        self.assertRejectedByBoth(capture)

    def testRestoredTypesCannotCollapseToOneChoice(self):
        capture = fixture("void_restore")
        for index in range(1, 4097):
            graph(capture)[index] = rawNode(0, 0)
        self.assertRejectedByBoth(capture)

    def testRestoredMemoryMustHaveDefaultEmptyEntries(self):
        capture = fixture("void_restore")
        node = next(value for value in graph(capture)[1:-1] if value["cellType"] == 11)
        node["memory"] = [[0.75] + [0] * 7]
        self.assertRejectedByBoth(capture)

    def testPartialProbabilityCannotSelectNothing(self):
        capture = fixture("void_probability")
        case = capture["cases"][0]
        case["snapshots"][-1]["genomes"][0]["graph"] = copy.deepcopy(case["snapshots"][0]["genomes"][0]["graph"])
        for value in final(capture)["creatures"]:
            value["mutations"] = 3
            value["lineageMutations"] = 0.125
        self.assertRejectedByBoth(capture)

    def testRestoredInjectorMustUseItsDefaultPayload(self):
        capture = fixture("void_probability")
        node = next(value for value in graph(capture)[1:-1] if value["cellType"] == 5)
        node["injector"] = 1
        self.assertRejectedByBoth(capture)

    def testShortGenesMustKeepBothBoundaries(self):
        capture = fixture("void_short")
        graph(capture)[0]["cellType"] = 13
        self.assertRejectedByBoth(capture)

    def testSharedIncorrectMutationProbabilityCannotPass(self):
        capture = fixture("void_restore")
        capture["cases"][0]["snapshots"][0]["genomes"][0]["mutationRates"][10][3] = 0.5
        self.assertRejectedByBoth(capture)

    def testVoidMutationCannotChangeHomogeneousTyping(self):
        capture = fixture("void_restore")
        final(capture)["genomes"][0]["geometry"][0]["homogeneous"] = False
        self.assertRejectedByBoth(capture)
