import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare
from genome_cell_mode_reference_validation import MODE_COUNTS, defaultParameters, modeState


def genome(capture, step=-1):
    return capture["cases"][0]["snapshots"][step]["genomes"][0]


def changedMode(capture, kind, nonempty=False):
    data = genome(capture)
    return next(values[0] for graph, values in zip(data["graph"], data["modes"])
                if graph[0]["cellType"] == kind and (not nonempty or values[0]["parameters"]))


class GenomeCellModeValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testFullReportRetainsAllSourceModesAndTransitions(self):
        capture = fixture("cell_mode_full")
        report = compare(capture, copy.deepcopy(capture))["cases"][0]["genomeMutation"]["reference"]
        self.assertEqual(25, len(report["sourceModes"]))
        self.assertEqual(12800, report["eligibleNodes"])
        self.assertEqual(12800, report["selectedNodes"])
        self.assertTrue(all(record["nodes"] == record["selected"] == 512 for record in report["sourceModes"]))
        self.assertTrue(all(record["transitions"][record["mode"]] == 0 for record in report["sourceModes"]))

    def testWrongInitialCommonAttributesFail(self):
        capture = fixture("cell_mode_binary")
        changedMode(capture, 3)
        genome(capture, 0)["modes"][6][0]["common"][0] = False
        self.assertRejectedByBoth(capture)

    def testWrongInitialModeFails(self):
        capture = fixture("cell_mode_binary")
        genome(capture, 0)["modes"][6][0]["mode"] = 1
        self.assertRejectedByBoth(capture)

    def testMissingModeTableFails(self):
        capture = fixture("cell_mode_binary")
        del genome(capture)["modes"]
        self.assertRejectedByBoth(capture)

    def testModeOutsideItsCellTypeFails(self):
        capture = fixture("cell_mode_binary")
        changedMode(capture, 3)["mode"] = 2
        self.assertRejectedByBoth(capture)

    def testBooleanModeFails(self):
        capture = fixture("cell_mode_binary")
        changedMode(capture, 3)["mode"] = True
        self.assertRejectedByBoth(capture)

    def testOmittedFullModeMutationFails(self):
        capture = fixture("cell_mode_binary")
        genome(capture)["modes"][6] = copy.deepcopy(genome(capture, 0)["modes"][6])
        self.assertRejectedByBoth(capture)

    def testChangedCommonGeneratorAttributesFail(self):
        capture = fixture("cell_mode_binary")
        changedMode(capture, 3)["common"][0] = False
        self.assertRejectedByBoth(capture)

    def testNonDefaultGeneratorPeriodFails(self):
        capture = fixture("cell_mode_binary")
        changedMode(capture, 3)["parameters"] = [73]
        self.assertRejectedByBoth(capture)

    def testNonDefaultSensorParametersFail(self):
        capture = fixture("cell_mode_full")
        changedMode(capture, 2, True)["parameters"][0] = 0.77
        self.assertRejectedByBoth(capture)

    def testNonDefaultMuscleParametersFail(self):
        capture = fixture("cell_mode_full")
        changedMode(capture, 6, True)["parameters"][0] = 0.61
        self.assertRejectedByBoth(capture)

    def testChangedMemoryMaskFails(self):
        capture = fixture("cell_mode_full")
        changedMode(capture, 11)["common"][0] = 65535
        self.assertRejectedByBoth(capture)

    def testLostStoredMemoryFails(self):
        capture = fixture("cell_mode_full")
        node = next(values[0] for values in genome(capture)["graph"] if values[0]["cellType"] == 11)
        node["memory"][0][0] = 0
        self.assertRejectedByBoth(capture)

    def testChangedModeLessTypeFails(self):
        capture = fixture("cell_mode_unaffected")
        changedMode(capture, 1)["common"] = [200]
        self.assertRejectedByBoth(capture)

    def testChangedNeuralNetworkFails(self):
        capture = fixture("cell_mode_binary")
        genome(capture)["genes"][6]["nodes"][0]["biases"][0] = 0.25
        self.assertRejectedByBoth(capture)

    def testLostConstructorFails(self):
        capture = fixture("cell_mode_binary")
        genome(capture)["graph"][6][0]["constructor"] = None
        self.assertRejectedByBoth(capture)

    def testChangedHomogeneousFlagFails(self):
        capture = fixture("cell_mode_binary")
        genome(capture)["geometry"][6]["homogeneous"] = True
        self.assertRejectedByBoth(capture)

    def testIncorrectMutationCostFails(self):
        capture = fixture("cell_mode_binary")
        for creature in final(capture)["creatures"]:
            creature["mutations"] += 0.1
        self.assertRejectedByBoth(capture)

    def testIncorrectLineageFails(self):
        capture = fixture("cell_mode_lineage")
        for creature in final(capture)["creatures"]:
            creature["lineageId"] = 11
        self.assertRejectedByBoth(capture)

    def testSkippedPartialMutationsFail(self):
        capture = fixture("cell_mode_partial")
        genome(capture)["modes"] = copy.deepcopy(genome(capture, 0)["modes"])
        for creature in final(capture)["creatures"]:
            creature["mutations"] = 3
            creature["lineageMutations"] = 0.125
        self.assertRejectedByBoth(capture)

    def testCyclicChoicesFailDespiteUniformMarginals(self):
        capture = fixture("cell_mode_full")
        before = genome(capture, 0)
        after = genome(capture)
        for graph, old, new in zip(before["graph"], before["modes"], after["modes"]):
            kind = graph[0]["cellType"]
            if kind in MODE_COUNTS:
                mode = (old[0]["mode"] + 1) % MODE_COUNTS[kind]
                new[0] = modeState(mode, old[0]["common"], defaultParameters(kind, mode))
        self.assertRejectedByBoth(capture)

    def testNonDefaultMemoryModeDataFail(self):
        capture = fixture("cell_mode_full")
        value = changedMode(capture, 11)["parameters"]
        value[0] = False if type(value[0]) is bool else 123
        self.assertRejectedByBoth(capture)

    def testChangedUnselectedModeDataFail(self):
        capture = fixture("cell_mode_partial")
        before = genome(capture, 0)
        after = genome(capture)
        value = next(new[0] for graph, old, new in zip(before["graph"], before["modes"], after["modes"])
                     if graph[0]["cellType"] == 3 and old == new)
        value["parameters"][0] += 1
        self.assertRejectedByBoth(capture)

    def testChangedInitialMutationCountersFail(self):
        capture = fixture("cell_mode_binary")
        capture["cases"][0]["snapshots"][0]["creatures"][0]["lineageMutations"] = 0.25
        self.assertRejectedByBoth(capture)
