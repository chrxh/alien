import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare
from genome_void_reference_validation import rawNode


def genome(capture):
    return final(capture)["genomes"][0]


def newborn(capture, kind):
    return next(obj for obj in final(capture)["objects"] if obj["id"] > 256 and obj["birth"]["cellType"] == kind)


class GenomeCellTypeValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testTransitionReportRetainsEverySourceType(self):
        capture = fixture("cell_type_full")
        report = compare(capture, copy.deepcopy(capture))["cases"][0]["genomeMutation"]["reference"]
        self.assertEqual(6657, report["genes"])
        self.assertEqual([512] * 13, report["origins"])
        self.assertGreater(report["selectedNodes"], 6600)
        self.assertEqual(report["selectedNodes"], sum(sum(row) for row in report["transitions"]))

    def testSharedIncorrectInitialTypesCannotPass(self):
        capture = fixture("cell_type_full")
        capture["cases"][0]["snapshots"][0]["genomes"][0]["graph"][1][0]["cellType"] = 1
        self.assertRejectedByBoth(capture)

    def testAuthoredVoidNodesCannotChange(self):
        capture = fixture("cell_type_full")
        genome(capture)["graph"][0][0] = rawNode(0, 1)
        self.assertRejectedByBoth(capture)

    def testRetainingCurrentTypeCannotCountAsATypeChange(self):
        capture = fixture("cell_type_full")
        genome(capture)["graph"][1][0] = rawNode(0, 2)
        self.assertRejectedByBoth(capture)

    def testTypeMutationCannotSelectVoid(self):
        capture = fixture("cell_type_full")
        genome(capture)["graph"][1][0] = rawNode(13, 2)
        self.assertRejectedByBoth(capture)

    def testFullProbabilityCannotOmitHomogeneousToggles(self):
        capture = fixture("cell_type_full")
        for value in genome(capture)["geometry"]:
            value["homogeneous"] = False
        self.assertRejectedByBoth(capture)

    def testPartialProbabilityCannotOmitEveryMutation(self):
        capture = fixture("cell_type_partial")
        case = capture["cases"][0]
        genome(capture)["graph"] = copy.deepcopy(case["snapshots"][0]["genomes"][0]["graph"])
        genome(capture)["geometry"] = copy.deepcopy(case["snapshots"][0]["genomes"][0]["geometry"])
        for value in final(capture)["creatures"]:
            value["mutations"] = 3
            value["lineageMutations"] = 0.125
        self.assertRejectedByBoth(capture)

    def testTypeMutationMustPreserveConstructors(self):
        capture = fixture("cell_type_full")
        genome(capture)["graph"][1][0]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testSelectedMemoryMustStartWithEmptyEntries(self):
        capture = fixture("cell_type_full")
        node = next(gene[0] for gene in genome(capture)["graph"][1:] if gene[0]["cellType"] == 11)
        node["memory"] = [[0.75] + [0] * 7]
        self.assertRejectedByBoth(capture)

    def testSelectedInjectorMustUseItsDefaultPayload(self):
        capture = fixture("cell_type_full")
        node = next(gene[0] for gene in genome(capture)["graph"][1:] if gene[0]["cellType"] == 5)
        node["injector"] = 1
        self.assertRejectedByBoth(capture)

    def testTypeMutationCannotChangeNeuralGenes(self):
        capture = fixture("cell_type_full")
        genome(capture)["genes"][1]["nodes"][0]["biases"][0] = 0.5
        self.assertRejectedByBoth(capture)

    def testHomogeneousChangesMustContributeToAccounting(self):
        capture = fixture("cell_type_full")
        for value in final(capture)["creatures"]:
            value["mutations"] -= 1
            value["lineageMutations"] -= 1
        self.assertRejectedByBoth(capture)

    def testTypeMutationMustUpdateLineages(self):
        capture = fixture("cell_type_lineage")
        for value in final(capture)["creatures"]:
            value["lineageId"] = 11
        self.assertRejectedByBoth(capture)

    def testTypedBirthMustUseTheChangedGenomeType(self):
        capture = fixture("cell_type_births")
        newborn(capture, 11)["birth"]["cellType"] = 0
        self.assertRejectedByBoth(capture)

    def testTypedSensorMustUseDefaultAttributes(self):
        capture = fixture("cell_type_births")
        newborn(capture, 2)["sensor"]["minRange"] = 1
        self.assertRejectedByBoth(capture)

    def testTypedMemoryMustUseItsDefaultDelay(self):
        capture = fixture("cell_type_births")
        newborn(capture, 11)["memory"]["delay"] = 1
        self.assertRejectedByBoth(capture)

    def testTypedMuscleMustUseItsDefaultRatio(self):
        capture = fixture("cell_type_births")
        newborn(capture, 6)["muscle"]["ratio"] = 0.5
        self.assertRejectedByBoth(capture)

    def testTypedCohortMustKeepGenomeAllocationsUnique(self):
        capture = fixture("cell_type_births")
        values = final(capture)["genomes"]
        values[0]["id"] = values[1]["id"]
        self.assertRejectedByBoth(capture)

    def testTypedBirthMustPreserveAncestry(self):
        capture = fixture("cell_type_births")
        child = next(value for value in final(capture)["creatures"] if value["ancestorId"] is not None)
        child["ancestorId"] = 0
        self.assertRejectedByBoth(capture)

    def testConditionalChoicesCannotCollapseToOneTargetPerSource(self):
        capture = fixture("cell_type_full")
        for i in range(1, 6657):
            source = (i - 1) // 512
            genome(capture)["graph"][i][0] = rawNode((source + 1) % 13, (i + 1) % 6657)
        self.assertRejectedByBoth(capture)

    def testTypedBirthCannotChangeConstructionCost(self):
        capture = fixture("cell_type_births")
        final(capture)["objects"][0]["usableEnergy"] = 800
        self.assertRejectedByBoth(capture)
