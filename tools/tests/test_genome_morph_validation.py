import copy
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare


def geometry(capture):
    return final(capture)["genomes"][0]["geometry"]


class GenomeMorphValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report["passed"])

    def testEnumMutationCannotRetainTheOriginalShape(self):
        capture = fixture("geometry_enum")
        geometry(capture)[0]["shape"] = 0
        self.assertRejectedByBoth(capture)

    def testGeometryCannotRestartTheFirstNode(self):
        capture = fixture("geometry_enum")
        geometry(capture)[0]["restarts"][0] = True
        self.assertRejectedByBoth(capture)

    def testEnumMutationMustToggleOneEligibleRestart(self):
        capture = fixture("geometry_enum")
        geometry(capture)[0]["restarts"] = [False] * 4
        self.assertRejectedByBoth(capture)

    def testSingleNodeGenesCannotGainARestart(self):
        capture = fixture("geometry_single")
        geometry(capture)[0]["restarts"] = [True]
        self.assertRejectedByBoth(capture)

    def testTwoGeometryRatesCannotToggleJustOneRestart(self):
        capture = fixture("geometry_double")
        geometry(capture)[0]["restarts"] = [False, True, False, False]
        self.assertRejectedByBoth(capture)

    def testShapeSelectionMustCoverOtherEnumsUniformly(self):
        capture = fixture("geometry_enum")
        for index, gene in enumerate(geometry(capture)):
            gene["shape"] = (index + 1) % 8
        self.assertRejectedByBoth(capture)

    def testGeometryCannotChangeConnectionDistance(self):
        capture = fixture("geometry_enum")
        geometry(capture)[0]["distance"] = 1.2
        self.assertRejectedByBoth(capture)

    def testNumericGeometryMustIncludeGaussianNoise(self):
        capture = fixture("geometry_stiffness")
        for gene in geometry(capture):
            gene["stiffness"] = 0.5
        final(capture)["objects"][-1]["stiffness"] = 0.5
        self.assertRejectedByBoth(capture)

    def testNumericGeometryMustClampStiffness(self):
        capture = fixture("geometry_clamp")
        geometry(capture)[0]["stiffness"] = 1.2
        final(capture)["objects"][-1]["stiffness"] = 1.2
        self.assertRejectedByBoth(capture)

    def testGeometryAccountingCannotUseOnlyClampedChanges(self):
        capture = fixture("geometry_clamp")
        delta = sum(4 * abs(gene["stiffness"] - 0.5) / 0.95 for gene in geometry(capture)) / 512
        for creature in final(capture)["creatures"]:
            creature["mutations"] = 3 + delta
            creature["lineageMutations"] = 0.125 + delta
        self.assertRejectedByBoth(capture)

    def testNewbornMustUseTheMutatedStiffness(self):
        capture = fixture("geometry_stiffness")
        final(capture)["objects"][-1]["stiffness"] = 0.5
        self.assertRejectedByBoth(capture)

    def testNewbornActivationMustFollowTheMutatedRestart(self):
        capture = fixture("geometry_double")
        child = final(capture)["objects"][-1]
        child["cell"]["state"] = 1 if child["cell"]["state"] == 2 else 2
        self.assertRejectedByBoth(capture)

    def testCustomizationMustReplaceEverySourceOccurrence(self):
        capture = fixture("customization_forced")
        geometry(capture)[1]["colors"][2] = 0
        self.assertRejectedByBoth(capture)

    def testCustomizationMustRespectItsTransitionMatrix(self):
        capture = fixture("customization_forced")
        for gene in geometry(capture):
            gene["colors"] = [8] * 3
        final(capture)["objects"][-1]["color"] = 8
        self.assertRejectedByBoth(capture)

    def testBlockedSelfTransitionCannotChangeColor(self):
        capture = fixture("customization_blocked")
        geometry(capture)[0]["colors"][1] = 7
        self.assertRejectedByBoth(capture)

    def testUnusedColorsCannotEnableCustomization(self):
        capture = fixture("customization_unused")
        geometry(capture)[0]["colors"][1] = 7
        self.assertRejectedByBoth(capture)

    def testNewbornMustUseTheCustomizedColor(self):
        capture = fixture("customization_forced")
        final(capture)["objects"][-1]["color"] = 0
        self.assertRejectedByBoth(capture)

    def testCustomizedColorCannotChangeSourceEnergyCost(self):
        capture = fixture("customization_forced")
        final(capture)["objects"][0]["usableEnergy"] = 300
        self.assertRejectedByBoth(capture)

    def testCohortCannotDropGeometryDuringNormalization(self):
        capture = fixture("customization_cohort")
        final(capture)["genomes"][0]["geometry"] = []
        self.assertRejectedByBoth(capture)

    def testCohortCannotHideAdditionalGeometry(self):
        capture = fixture("customization_cohort")
        geometry(capture).append(copy.deepcopy(geometry(capture)[0]))
        self.assertRejectedByBoth(capture)

    def testCohortMustPreserveAuthoredGeometry(self):
        capture = fixture("customization_cohort")
        geometry(capture)[0]["distance"] = 1.2
        self.assertRejectedByBoth(capture)

    def testCohortCannotChangeTwoSourceColors(self):
        capture = fixture("customization_cohort")
        geometry(capture)[0]["colors"] = [7] * 4
        self.assertRejectedByBoth(capture)

    def testCohortCannotSelectTheSameSourceEveryTime(self):
        capture = fixture("customization_cohort")
        snapshot = final(capture)
        for genome in snapshot["genomes"]:
            genome["geometry"][0]["colors"] = [7, 2, 7, 2]
        for obj in snapshot["objects"]:
            if obj["id"] > 1024:
                obj["color"] = 7
        self.assertRejectedByBoth(capture)

    def testCohortMustPreserveChildAncestry(self):
        capture = fixture("customization_cohort")
        child = next(creature for creature in final(capture)["creatures"] if creature["ancestorId"] is not None)
        child["ancestorId"] = 0
        self.assertRejectedByBoth(capture)

    def testCohortMustKeepAllocatedGenomeIdsUnique(self):
        capture = fixture("customization_cohort")
        snapshot = final(capture)
        snapshot["genomes"][0]["id"] = snapshot["genomes"][1]["id"]
        self.assertRejectedByBoth(capture)

    def testCohortMustCountOneMutationPerGenome(self):
        capture = fixture("customization_cohort")
        final(capture)["creatures"][0]["mutations"] = 1
        self.assertRejectedByBoth(capture)
