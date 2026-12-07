import copy
import gzip
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_physics_references import compare, loadCapture
from sensor_reference_validation import rayCircleEntry
from attacker_reference_validation import COST_PROFILES, compareCostDistributions
from injector_reference_validation import CONCURRENT_INJECTOR_PROFILES, INJECTOR_COST_PROFILES


def capture():
    obj = {"id": 1, "type": 0, "color": 0, "static": False, "position": [1.0, 2.0],
           "velocity": [1.0, 0.0], "connections": [
               {"target": 2, "distance": 1.0, "angle": 120.0},
               {"target": 3, "distance": 1.0, "angle": 240.0}]}
    return {"schemaVersion": 1, "cases": [{"name": "spring_pair", "deterministic": True,
            "worldSize": [128, 128], "snapshots": [{"step": 0, "timestep": 0, "objects": [obj]}]}]}


class ComparisonTests(unittest.TestCase):
    def testConstructorPreparationComparesGrantsAndConfiguration(self):
        reference = constructorPreparationCapture()
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][0]["construction"]["angle"] += 1
        self.assertFalse(compare(reference, candidate)["passed"])

    def testConstructorPreparationRejectsSharedGrantErrorsWithConservedEnergy(self):
        reference = constructorPreparationCapture()
        snapshot = reference["cases"][0]["snapshots"][1]
        snapshot["objects"][0]["reservedEnergy"] += 1
        snapshot["externalEnergy"] -= 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConstructorPreparationChecksEachCohortGrantBeforeAcceptingConservation(self):
        reference = constructorPreparationCapture(cohort=True)
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        objects = reference["cases"][0]["snapshots"][1]["objects"]
        objects[0]["reservedEnergy"], objects[1]["reservedEnergy"] = objects[1]["reservedEnergy"], objects[0]["reservedEnergy"]
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConstructorPreparationRejectsSharedBudgetAndSignalErrors(self):
        for corruption in ("budget", "signal", "ordinary_energy", "geometry"):
            reference = constructorPreparationCapture()
            snapshot = reference["cases"][0]["snapshots"][1]
            if corruption == "budget":
                snapshot["externalEnergy"] += 1
            elif corruption == "signal":
                snapshot["objects"][0]["neural"]["signals"][2] = 1
            elif corruption == "geometry":
                snapshot["objects"][0]["position"][0] += 1
            else:
                snapshot["objects"][0]["usableEnergy"] += 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConstructorPreparationRequiresCompleteMetadataAndFixedSettings(self):
        for corruption in ("missing", "boolean_mode", "rate", "genome", "schedule"):
            reference = constructorPreparationCapture()
            fixture = reference["cases"][0]
            if corruption == "missing":
                fixture["snapshots"][0]["objects"][0].pop("construction")
            elif corruption == "boolean_mode":
                fixture["snapshots"][0]["objects"][0]["construction"]["energyMode"] = False
            elif corruption == "rate":
                fixture["cellFunctions"]["constructor"]["inflowRates"][0] += 1
            elif corruption == "genome":
                fixture["cellFunctions"]["constructor"]["genomes"][0]["genes"].clear()
            else:
                fixture["snapshots"].pop()
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testConstructorPreparationRejectsSharedBirthsAndGenomeChanges(self):
        for corruption in ("birth", "genome", "count"):
            reference = constructorPreparationCapture()
            snapshot = reference["cases"][0]["snapshots"][1]
            if corruption == "birth":
                obj = copy.deepcopy(snapshot["objects"][0])
                obj["id"] = 2
                snapshot["objects"].append(obj)
            elif corruption == "genome":
                snapshot["genomes"][0]["nodeCounts"][0] += 1
            else:
                snapshot["creatures"][0]["numCells"] += 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConstructorPreparationValidatesInitialConfiguration(self):
        reference = constructorPreparationCapture()
        reference["cases"][0]["snapshots"][0]["objects"][0]["construction"]["autoInterval"] = 12
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testUnknownConstructorsDoNotAcquireEntityExceptions(self):
        reference = constructorPreparationCapture()
        fixture = reference["cases"][0]
        fixture["name"] = "constructor_preparation_unknown"
        fixture["snapshots"][1]["objects"].clear()
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testReconnectorsCompareTransactionsAndImmutableConfiguration(self):
        reference = reconnectorCapture()
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][0]["reconnector"] = {"mode": 1, "colors": 1023}
        self.assertFalse(compare(reference, candidate)["passed"])

    def testReconnectorsRejectSharedMissingOrOneSidedBonds(self):
        for corruption in ("missing", "one_sided", "extra"):
            reference = reconnectorCapture()
            objects = reference["cases"][0]["snapshots"][1]["objects"]
            if corruption == "missing":
                objects[0]["connections"] = []
                objects[1]["connections"] = []
            elif corruption == "one_sided":
                objects[1]["connections"] = []
            else:
                objects[0]["connections"].append({"target": 1, "distance": 0.0, "angle": 0.0})
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testReconnectorsRejectSharedGeometryAndSuccessCorruption(self):
        for corruption in ("distance", "angle", "success", "cadence"):
            reference = reconnectorCapture()
            snapshots = reference["cases"][0]["snapshots"]
            if corruption in ("distance", "angle"):
                snapshots[1]["objects"][0]["connections"][0][corruption] += 1
            else:
                snapshots[1 if corruption == "success" else 2]["objects"][0]["neural"]["signals"][2] ^= 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testReconnectorsRequireCompleteConfigurationAndFiniteSettings(self):
        for corruption in ("missing", "mode", "boolean", "mask", "radius", "settings", "schedule"):
            reference = reconnectorCapture()
            fixture = reference["cases"][0]
            actor = fixture["snapshots"][0]["objects"][0]
            if corruption == "missing":
                actor.pop("reconnector")
            elif corruption == "mode":
                actor["reconnector"]["mode"] = 3
            elif corruption == "boolean":
                actor["reconnector"]["mode"] = False
            elif corruption == "mask":
                actor["reconnector"] = {"mode": 1, "colors": 65536}
            elif corruption == "radius":
                fixture["cellFunctions"]["reconnector"]["radii"][0] = float("nan")
            elif corruption == "settings":
                fixture["cellFunctions"]["reconnector"].pop("blockerRadii")
            else:
                fixture["snapshots"].pop()
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testReconnectorsRejectSharedEnergyAndCreatureCountCorruption(self):
        for corruption in ("energy", "count"):
            reference = reconnectorCapture()
            snapshot = reference["cases"][0]["snapshots"][1]
            if corruption == "energy":
                snapshot["objects"][0]["usableEnergy"] += 1
            else:
                snapshot["creatures"][0]["numCells"] += 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testUnknownReconnectorsDoNotAcquireRemovalExceptions(self):
        reference = reconnectorCapture()
        fixture = reference["cases"][0]
        fixture["name"] = "reconnector_unknown"
        fixture["snapshots"][1]["objects"].pop()
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testCompressedAndPlainCapturesLoadIdentically(self):
        reference = capture()
        with tempfile.TemporaryDirectory() as directory:
            plain = Path(directory) / "reference.json"
            compressed = Path(directory) / "reference.json.gz"
            data = json.dumps(reference).encode("utf-8")
            plain.write_bytes(data)
            compressed.write_bytes(gzip.compress(data, mtime=0))
            self.assertEqual(loadCapture(plain), loadCapture(compressed))
            self.assertTrue(compare(loadCapture(plain), loadCapture(compressed))["passed"])

    def testMalformedCompressedCapturesAreRejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json.gz"
            path.write_bytes(b"not a gzip stream")
            with self.assertRaises(OSError):
                loadCapture(path)

    def testTruncatedCompressedCapturesReportAnInputError(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truncated.json.gz"
            path.write_bytes(gzip.compress(json.dumps(capture()).encode("utf-8"), mtime=0)[:-4])
            process = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "compare_physics_references.py"),
                                      str(path), str(path)], capture_output=True, text=True)
            self.assertEqual(process.returncode, 2)
            self.assertIn("Invalid capture:", process.stderr)
            self.assertNotIn("Traceback", process.stderr)

    def testConcurrentDetonatorsAllowIndependentChoicesAndLegalSchedules(self):
        for profile in ("uniform", "colors", "static"):
            with self.subTest(profile=profile):
                self.assertTrue(compare(concurrentDetonatorCapture(profile, 13), concurrentDetonatorCapture(profile, 29))["passed"])

    def testConcurrentDetonatorsRejectImpossibleFirstSlotCountdowns(self):
        reference = concurrentDetonatorCapture()
        reference["cases"][0]["snapshots"][1]["objects"][1]["detonator"] = {"state": 1, "countdown": 59}
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testConcurrentDetonatorsCannotNormalizeIncorrectEvents(self):
        reference = concurrentDetonatorCapture()
        reference["cases"][0]["snapshots"][3]["objects"][0]["neural"]["eventCounter"] += 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConcurrentDetonatorsValidateEachPairTrajectoryBeforeNormalization(self):
        for corruption in ("position", "velocity", "memory", "age"):
            reference = concurrentDetonatorCapture()
            obj = reference["cases"][0]["snapshots"][3]["objects"][0]
            if corruption in ("position", "velocity"):
                obj[corruption][0] += 0.1
            elif corruption == "memory":
                obj["neural"]["memory"][0] = 0.1
            else:
                obj["age"] += 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConcurrentDetonatorsRejectBiasedChainsWithConservedEnergy(self):
        reference = concurrentDetonatorCapture(forceMiss=True)
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConcurrentDetonatorsNeverTriggerAtStrictZeroProbability(self):
        reference = concurrentDetonatorCapture("colors", forceZero=True)
        report = compare(reference, copy.deepcopy(reference))
        self.assertFalse(report["passed"])
        self.assertTrue(any("color 0" in failure for failure in report["cases"][0]["failures"]))

    def testConcurrentDetonatorsRejectStaticTargetActivation(self):
        reference = concurrentDetonatorCapture("static")
        reference["cases"][0]["snapshots"][1]["objects"][3]["detonator"] = {"state": 1, "countdown": 1}
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testOverlappingDetonatorsAcceptOnlyBoundedConcurrentImpulses(self):
        self.assertTrue(compare(overlappingDetonatorCapture(), overlappingDetonatorCapture(partial=True))["passed"])
        reference = overlappingDetonatorCapture()
        reference["cases"][0]["snapshots"][1]["objects"][4]["velocity"][0] = 2.0
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testOverlappingDetonatorsDoNotRelaxOtherStateOrEnergy(self):
        for corruption in ("source_motion", "energy", "creature"):
            reference = overlappingDetonatorCapture()
            snapshot = reference["cases"][0]["snapshots"][1]
            if corruption == "source_motion":
                snapshot["objects"][0]["position"][0] += 0.1
            elif corruption == "energy":
                snapshot["objects"][4]["energy"] -= 1
            else:
                snapshot["creatures"][0]["numCells"] -= 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testUnknownConcurrentDetonatorsDoNotAcquireScheduleExceptions(self):
        reference = concurrentDetonatorCapture()
        reference["cases"][0]["name"] = "detonator_concurrent_unknown"
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testDetonatorsCompareCountdownsAndIndependentSchedulingFrontiers(self):
        reference = detonatorCapture()
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][0]["detonator"]["countdown"] = 2
        self.assertFalse(compare(reference, candidate)["passed"])
        self.assertFalse(compare(candidate, copy.deepcopy(candidate))["passed"])

    def testDetonatorsRejectSharedEventTimingCorruption(self):
        reference = detonatorCapture()
        reference["cases"][0]["snapshots"][5]["objects"][0]["neural"]["eventCounter"] = 29
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testDetonatorsRequireMetadataAndValidIntegerStates(self):
        for corruption in ("missing", "state", "countdown", "overflow"):
            reference = detonatorCapture()
            obj = reference["cases"][0]["snapshots"][0]["objects"][0]
            if corruption == "missing":
                obj.pop("detonator")
            elif corruption == "state":
                obj["detonator"]["state"] = 3
            elif corruption == "countdown":
                obj["detonator"]["countdown"] = 1.5
            else:
                obj["detonator"]["countdown"] = 2 ** 31
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testDetonatorsRequireCompleteFiniteSettings(self):
        for corruption in ("missing", "length", "probability", "radius"):
            reference = detonatorCapture()
            settings = reference["cases"][0]["cellFunctions"]["detonator"]
            if corruption == "missing":
                settings.pop("radii")
            elif corruption == "length":
                settings["radii"].pop()
            elif corruption == "probability":
                settings["chainProbabilities"][0] = 1.01
            else:
                settings["radii"][0] = float("nan")
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testStochasticDecayAllowsIndependentSurvivorsAndBirthOrdering(self):
        for freeCell in (False, True):
            for profile in ("uniform", "colors", "layer", "recycled"):
                with self.subTest(freeCell=freeCell, profile=profile):
                    reference = stochasticDecayCapture(freeCell, profile, seed=13)
                    candidate = stochasticDecayCapture(freeCell, profile, seed=29)
                    self.assertTrue(compare(reference, candidate)["passed"])

    def testStochasticDecayValidatesEverySurvivorIncludingUnsharedIdentities(self):
        reference = stochasticDecayCapture(seed=13)
        candidate = stochasticDecayCapture(seed=29)
        firstIds = {obj["id"] for obj in reference["cases"][0]["snapshots"][1]["objects"]}
        objects = candidate["cases"][0]["snapshots"][1]["objects"]
        extra = next(obj for obj in objects if obj["id"] not in firstIds)
        extra["neural"]["memory"][0] = 0.1
        self.assertFalse(compare(reference, candidate)["passed"])

    def testStochasticDecayRejectsSharedEmissionAndLedgerCorruptions(self):
        for corruption in ("missing", "duplicate_emitter", "id", "color", "energy", "velocity", "position", "creature", "pool"):
            reference = stochasticDecayCapture()
            snapshot = reference["cases"][0]["snapshots"][1]
            energies = snapshot["energies"]
            if corruption == "missing":
                energies.pop()
            elif corruption == "duplicate_emitter":
                energies[1].update(position=copy.deepcopy(energies[0]["position"]), color=energies[0]["color"])
            elif corruption == "creature":
                snapshot["creatures"][0]["numCells"] += 1
            elif corruption == "pool":
                snapshot["externalEnergy"] = 100
            elif corruption == "energy":
                energies[0]["energy"] -= 1
                snapshot["externalEnergy"] += 1
            elif corruption in ("position", "velocity"):
                energies[0][corruption][0] += 0.1
            elif corruption == "id":
                energies[0]["id"] += 100000
            else:
                energies[0][corruption] += 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testStochasticDecayRejectsPersistentPhotonIdentityChanges(self):
        reference = stochasticDecayCapture()
        energies = reference["cases"][0]["snapshots"][2]["energies"]
        energies[0]["id"], energies[1]["id"] = energies[1]["id"], energies[0]["id"]
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testStochasticDecayRejectsRecyclingPhotonsOrMissingCredits(self):
        for freeCell in (False, True):
            for corruption in ("photon", "pool"):
                reference = stochasticDecayCapture(freeCell, "recycled")
                snapshot = reference["cases"][0]["snapshots"][1]
                if corruption == "photon":
                    snapshot["energies"].append({"id": 2000, "color": 0, "energy": 100,
                                                "position": [20, 20], "velocity": [0, 0]})
                    snapshot["externalEnergy"] -= 100
                else:
                    snapshot["externalEnergy"] -= 100
                with self.subTest(freeCell=freeCell, corruption=corruption):
                    self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testStochasticDecayRejectsBiasedSurvivalEvenWithCorrectEnergy(self):
        for freeCell in (False, True):
            reference = stochasticDecayCapture(freeCell)
            fixture = reference["cases"][0]
            initial = fixture["snapshots"][0]
            for snapshot in fixture["snapshots"][1:]:
                step = snapshot["step"]
                snapshot.update(objects=copy.deepcopy(initial["objects"]), energies=[], externalEnergy=0)
                for obj in snapshot["objects"]:
                    obj["age"] = step
                    if not freeCell:
                        obj["cell"]["lastUpdate"] = step
                snapshot["creatures"] = copy.deepcopy(initial["creatures"])
                if not freeCell:
                    snapshot["creatures"][0]["headUpdateId"] = 1
            with self.subTest(freeCell=freeCell):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testStochasticDecayRequiresFixedConfigurationAndInitialPopulation(self):
        for corruption in ("probability", "layer", "minimum", "source", "population", "initial_state"):
            reference = stochasticDecayCapture(profile="layer")
            fixture = reference["cases"][0]
            decay = fixture["cellFunctions"]["decay"]
            if corruption == "probability":
                decay["probabilities"][0] = 0.25
            elif corruption == "layer":
                decay["layers"][0]["opacity"] = 0.75
            elif corruption == "minimum":
                decay["minimumEnergy"][0] = 101
            elif corruption == "source":
                fixture["sources"] = [{}]
            elif corruption == "population":
                fixture["snapshots"][0]["objects"].pop()
            else:
                fixture["snapshots"][0]["objects"][0]["cell"]["state"] = 0
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testUnknownStochasticDecayNamesCannotRelaxIdentityChecks(self):
        reference = stochasticDecayCapture()
        reference["cases"][0]["name"] = "decay_stochastic_unknown"
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testStochasticDecayEnforcesInclusiveZeroAndUnitProbabilityEndpoints(self):
        for color in (0, 9):
            reference = stochasticDecayCapture(profile="colors")
            fixture = reference["cases"][0]
            initial, snapshot = fixture["snapshots"][:2]
            if color == 0:
                removed = [obj for obj in snapshot["objects"] if obj["color"] == color][:2]
                snapshot["objects"] = [obj for obj in snapshot["objects"] if obj not in removed]
            else:
                obj = copy.deepcopy(next(obj for obj in initial["objects"] if obj["color"] == color))
                obj["age"] = 1
                obj["cell"]["lastUpdate"] = 1
                snapshot["objects"].append(obj)
            with self.subTest(color=color):
                report = compare(reference, copy.deepcopy(reference))
                self.assertFalse(report["passed"])
                self.assertTrue(any(f"color {color}: survival differs" in failure for failure in report["cases"][0]["failures"]))

    def testDecayRequiresMarkingBeforeLaterCellRemoval(self):
        reference = cellDecayCapture()
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        fixture = reference["cases"][0]
        fixture["snapshots"][1]["objects"][0]["cell"]["state"] = 0
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testDecayRejectsSharedEarlyOrLateDeletion(self):
        for corruption in ("early", "late"):
            reference = cellDecayCapture()
            initial, marked, removed, final = reference["cases"][0]["snapshots"]
            if corruption == "early":
                marked.update(objects=[], creatures=[], energies=copy.deepcopy(removed["energies"]))
            else:
                removed.update(objects=copy.deepcopy(marked["objects"]), creatures=copy.deepcopy(marked["creatures"]), energies=[])
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testDecayRejectsSharedAgeOrEmissionCorruptions(self):
        for corruption in ("age", "energy", "color", "position", "creature"):
            reference = cellDecayCapture()
            initial, marked, removed, final = reference["cases"][0]["snapshots"]
            if corruption == "age":
                marked["objects"][0]["age"] = 0
            elif corruption == "creature":
                marked["creatures"][0]["numCells"] = 2
            elif corruption == "position":
                removed["energies"][0]["position"][0] += 0.1
            elif corruption == "energy":
                removed["energies"][0]["energy"] -= 1
                removed["externalEnergy"] += 1
            else:
                removed["energies"][0]["color"] = 1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testDecayRequiresCompleteValidSettings(self):
        for corruption in ("missing", "length", "probability", "minimum", "nonfinite"):
            reference = cellDecayCapture()
            settings = reference["cases"][0]["cellFunctions"]["decay"]
            if corruption == "missing":
                settings.pop("maxCellAge")
            elif corruption == "length":
                settings["probabilities"].pop()
            elif corruption == "probability":
                settings["probabilities"][0] = 1.01
            elif corruption == "minimum":
                settings["minimumEnergy"][0] = -1
            else:
                settings["maxFreeCellAge"][0] = float("inf")
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testUnknownDecayNamesDoNotAcquireRemovalExceptions(self):
        reference = cellDecayCapture()
        reference["cases"][0]["name"] = "decay_unknown_loss"
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testObjectRemovalComparesSurvivorsAndDeathParticles(self):
        reference = objectRemovalCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"].reverse()
        self.assertTrue(compare(reference, candidate)["passed"])
        for field in ("position", "velocity", "energy", "id"):
            candidate = copy.deepcopy(reference)
            energy = candidate["cases"][0]["snapshots"][1]["energies"][0]
            if field in ("position", "velocity"):
                energy[field][0] += 0.01
            else:
                energy[field] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testObjectRemovalOracleRejectsSharedIdentityAndLedgerCorruptions(self):
        for corruption in ("retained", "missing_particle", "id", "energy", "geometry", "velocity", "color", "live_creature"):
            reference = objectRemovalCapture()
            fixture = reference["cases"][0]
            initial, final = fixture["snapshots"]
            if corruption == "retained":
                final["objects"] = copy.deepcopy(initial["objects"])
            elif corruption == "missing_particle":
                final["energies"] = []
            elif corruption == "live_creature":
                final["creatures"] = copy.deepcopy(initial["creatures"])
            else:
                energy = final["energies"][0]
                if corruption in ("id", "color"):
                    energy[corruption] += 1
                elif corruption == "energy":
                    energy["energy"] -= 1
                    final["externalEnergy"] += 1
                elif corruption == "geometry":
                    energy["position"][0] += 0.1
                else:
                    energy["velocity"][1] += 0.1
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testUnknownVoidNamesCannotAllowObjectsToDisappear(self):
        reference = objectRemovalCapture()
        reference["cases"][0]["name"] = "void_unknown_loss"
        self.assertFalse(compare(reference, reference)["passed"])

    def testVoidMarkersAndInitialPopulationAreValidated(self):
        reference = objectRemovalCapture()
        reference["cases"][0]["snapshots"][0]["objects"][0]["void"] = False
        with self.assertRaises(ValueError):
            compare(reference, reference)
        reference = objectRemovalCapture()
        reference["cases"][0]["snapshots"][0]["energies"] = copy.deepcopy(reference["cases"][0]["snapshots"][1]["energies"])
        with self.assertRaises(ValueError):
            compare(reference, reference)

    def testVoidRemovalTimingDoesNotHidePrematureDeletion(self):
        reference = objectRemovalCapture()
        fixture = reference["cases"][0]
        fixture["name"] = "void_activation_timing"
        self.assertFalse(compare(reference, reference)["passed"])
        final = fixture["snapshots"][1]
        final.update(step=7, timestep=7)
        final["energies"][0]["position"][0] = 1.7
        self.assertTrue(compare(reference, reference)["passed"])

    def testSurvivingBondsAndCreatureCountsCannotHideRemovalCorruption(self):
        for corruption in ("bond", "count"):
            reference = objectRemovalCapture()
            fixture = reference["cases"][0]
            initial, final = fixture["snapshots"]
            fixture["name"] = "void_triangle_redistribution"
            source = initial["objects"][0]
            source["id"] = 2
            first = copy.deepcopy(source)
            first.update(id=1, energy=0.0, usableEnergy=100.0, reservedEnergy=0.0, connections=[])
            first.pop("void")
            third = copy.deepcopy(first)
            third["id"] = 3
            initial["objects"] = [first, source, third]
            initial["creatures"][0]["numCells"] = 3
            final["objects"] = copy.deepcopy([first, third])
            for obj in final["objects"]:
                obj["usableEnergy"] = 111.0
            final["energies"] = []
            final["creatures"] = copy.deepcopy(initial["creatures"])
            final["creatures"][0]["numCells"] = 2
            self.assertTrue(compare(reference, reference)["passed"])
            if corruption == "bond":
                final["objects"][0]["connections"] = [{"target": 2, "distance": 1.0, "angle": 360.0}]
            else:
                final["creatures"][0]["numCells"] = 3
            with self.subTest(corruption=corruption):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testAllMuscleModesCompareStateWithNumericTolerance(self):
        for mode in range(6):
            reference = muscleCapture(mode)
            candidate = copy.deepcopy(reference)
            state = candidate["cases"][0]["snapshots"][0]["objects"][0]["muscle"]
            state["lastMovement"][0] += 1e-6
            if mode < 5:
                state["initial"] += 1e-6
            with self.subTest(mode=mode):
                self.assertTrue(compare(reference, candidate)["passed"])

    def testMuscleConfigurationAndEveryProcessFieldAreCompared(self):
        for mode in range(6):
            reference = muscleCapture(mode)
            original = reference["cases"][0]["snapshots"][0]["objects"][0]["muscle"]
            for field in original:
                candidate = copy.deepcopy(reference)
                state = candidate["cases"][0]["snapshots"][0]["objects"][0]["muscle"]
                if field == "mode":
                    state.clear()
                    state.update(muscleCapture((mode + 1) % 6)["cases"][0]["snapshots"][0]["objects"][0]["muscle"])
                elif field == "lastMovement":
                    state[field][1] += 0.01
                elif field == "forward":
                    state[field] = not state[field]
                elif field == "initial":
                    state[field] = None
                else:
                    state[field] += 0.01
                with self.subTest(mode=mode, field=field):
                    self.assertFalse(compare(reference, candidate)["passed"])
            candidate = copy.deepcopy(reference)
            del candidate["cases"][0]["snapshots"][0]["objects"][0]["muscle"]
            self.assertFalse(compare(reference, candidate)["passed"])

    def testMuscleSchemaRejectsSharedCorruptions(self):
        for mode in range(6):
            for corruption in ("missing", "extra", "mode", "movement", "nan", "boolean", "null"):
                reference = muscleCapture(mode)
                state = reference["cases"][0]["snapshots"][0]["objects"][0]["muscle"]
                if corruption == "missing":
                    del state["lastMovement"]
                elif corruption == "extra":
                    state["extra"] = 1
                elif corruption == "mode":
                    state["mode"] = True
                elif corruption == "movement":
                    state["lastMovement"].append(0.0)
                elif corruption == "nan":
                    state["lastMovement"][1] = float("nan")
                elif corruption == "boolean":
                    state["lastMovement"][0] = False
                else:
                    state["lastMovement"][0] = None
                with self.subTest(mode=mode, corruption=corruption), self.assertRaises(ValueError):
                    compare(reference, copy.deepcopy(reference))
        for mode in (0, 3):
            reference = muscleCapture(mode)
            reference["cases"][0]["snapshots"][0]["objects"][0]["muscle"]["forward"] = 1
            with self.assertRaises(ValueError):
                compare(reference, reference)

    def testKnownMuscleReferenceCasesCannotHideAllMuscleData(self):
        reference = muscleCapture(0)
        fixture = reference["cases"][0]
        fixture["name"] = "muscle_head_reference_0_original"
        obj = fixture["snapshots"][0]["objects"][0]
        obj["id"] = 2
        self.assertTrue(compare(reference, reference)["passed"])
        del obj["muscle"]
        with self.assertRaises(ValueError):
            compare(reference, reference)

    def testInjectorCostsAcceptIndependentDrawsAndAllocationOrders(self):
        for name in INJECTOR_COST_PROFILES:
            reference = injectorCostCapture(name)
            candidate = injectorCostCapture(name, offset=17, reverseAllocations=True)
            if name == "injector_cost_moving":
                candidate["cases"][0]["snapshots"].reverse()
            unchanged = copy.deepcopy(candidate)
            report = compare(reference, candidate)
            with self.subTest(name=name):
                self.assertTrue(report["passed"], report["cases"][0]["failures"][:3])
                self.assertEqual(512, report["cases"][0]["injectorCost"]["candidate"]["clones"])
                self.assertEqual(unchanged, candidate)

    def testInjectorCostOracleRejectsSharedBiologicalCorruptions(self):
        for field in ("genome", "ancestor", "gene", "reset", "debit", "success", "reserve"):
            reference = injectorCostCapture()
            final = reference["cases"][0]["snapshots"][1]
            source, target, clone = final["objects"][0], final["objects"][1], final["creatures"][1]
            if field == "genome":
                clone["genomeId"] += 2
            elif field == "ancestor":
                clone["ancestorId"] += 2
            elif field == "gene":
                target["constructor"]["geneIndex"] = 1
            elif field == "reset":
                target["constructor"]["offspring"] = 2
            elif field == "debit":
                source["usableEnergy"] += 1
            elif field == "success":
                source["neural"]["signals"][1] = 0
            else:
                target["reservedEnergy"] -= 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testInjectorCostBirthIdsRequireJointAllocationAndClonePrecedence(self):
        for name in ("injector_cost_cohort", "injector_cost_source"):
            for field in ("precedence", "gap", "duplicate"):
                reference = injectorCostCapture(name)
                final = reference["cases"][0]["snapshots"][1]
                clone, photon = final["creatures"][1], final["energies"][0]
                if field == "precedence":
                    clone["id"], photon["id"] = photon["id"], clone["id"]
                    final["objects"][1]["cell"]["creatureId"] = clone["id"]
                elif field == "gap":
                    photon["id"] = 999999
                else:
                    photon["id"] = clone["id"]
                with self.subTest(name=name, field=field):
                    self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testInjectorCostRadiationGeometryHasAnIndependentOracle(self):
        for field in ("position", "velocity", "color", "energy", "duplicateEmitter"):
            reference = injectorCostCapture()
            particles = reference["cases"][0]["snapshots"][1]["energies"]
            if field == "position":
                particles[0]["position"][0] += 1
            elif field == "velocity":
                particles[0]["velocity"][0] += 0.5
            elif field == "color":
                particles[0]["color"] = 9
            elif field == "energy":
                particles[0]["energy"] += 1
            else:
                particles[10].update(position=particles[0]["position"][:], velocity=particles[0]["velocity"][:])
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testInjectorCostRoutingAndBackflowRejectSharedErrors(self):
        for name, field in (("injector_cost_source", "position"), ("injector_cost_source", "direction"),
                            ("injector_cost_source", "speed"), ("injector_cost_partial_cap", "credit"),
                            ("injector_cost_full_cap", "count"), ("injector_cost_full_backflow", "pool")):
            reference = injectorCostCapture(name)
            final = reference["cases"][0]["snapshots"][1]
            if field == "position":
                final["energies"][0]["position"][0] += 1
            elif field == "direction":
                final["energies"][0]["velocity"][1] = 0.1
            elif field == "speed":
                final["energies"][0]["velocity"][0] = 1.1
            elif field == "credit":
                final["energies"][0]["energy"] = 5
            elif field == "count":
                final["energies"].pop()
            else:
                final["externalEnergy"] -= 5
            with self.subTest(name=name, field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testInjectorCostUniformityRejectsBiasedButGeometricallyValidDraws(self):
        reference = injectorCostCapture()
        final = reference["cases"][0]["snapshots"][1]
        for i, particle in enumerate(final["energies"]):
            source = final["objects"][2 * i]
            particle.update(velocity=[0.2, 0.2], position=[value + 1.5 / math.sqrt(2) - 0.2 for value in source["position"]])
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testInjectorCostSpecialRulesAreRestrictedToTheDeclaredProfiles(self):
        for field in ("radius", "budget", "unknown", "deterministic"):
            reference = injectorCostCapture()
            candidate = injectorCostCapture(reverseAllocations=True)
            if field == "radius":
                reference["cases"][0]["cellFunctions"]["injector"]["radii"][0] = 3
            elif field == "budget":
                reference["cases"][0]["budget"]["backflowFactors"][0] = 0.5
            elif field == "unknown":
                reference["cases"][0]["name"] = "injector_cost_unknown"
            else:
                reference["cases"][0]["deterministic"] = True
                candidate["cases"][0]["deterministic"] = True
            with self.subTest(field=field):
                if field == "deterministic":
                    self.assertFalse(compare(reference, candidate)["passed"])
                else:
                    with self.assertRaises(ValueError):
                        compare(reference, copy.deepcopy(reference))

    def testConcurrentInjectorsAcceptDifferentValidWinners(self):
        for name in CONCURRENT_INJECTOR_PROFILES:
            reference = concurrentInjectorCapture(name, winner=0)
            candidate = concurrentInjectorCapture(name, winner=2)
            unchanged = copy.deepcopy(candidate)
            report = compare(reference, candidate)
            with self.subTest(name=name):
                self.assertTrue(report["passed"], report["cases"][0]["failures"][:3])
                self.assertIn("concurrentInjections", report["cases"][0])
                self.assertEqual(unchanged, candidate)

    def testConcurrentResistantInjectorsAcceptDifferentSuccessfulSubsets(self):
        name = "injector_concurrent_resistance"
        report = compare(concurrentInjectorCapture(name, successful=3, winner=0), concurrentInjectorCapture(name, successful=7, winner=6))
        self.assertTrue(report["passed"], report["cases"][0]["failures"][:3])
        self.assertEqual(22, report["cases"][0]["concurrentInjections"]["reference"][1]["externalEnergy"])
        self.assertEqual(42, report["cases"][0]["concurrentInjections"]["candidate"][1]["externalEnergy"])

    def testSparseSuccessfulInjectorsDetermineTheAllowedConstructorGenes(self):
        name = "injector_concurrent_resistance"
        reference = concurrentInjectorCapture(name, successful=3, winner=2)
        candidate = concurrentInjectorCapture(name, successfulIndices=[4, 9, 13], winner=2)
        self.assertTrue(compare(reference, candidate)["passed"])
        for snapshot in candidate["cases"][0]["snapshots"][1:]:
            snapshot["objects"][-1]["constructor"]["geneIndex"] = 2
        self.assertFalse(compare(candidate, copy.deepcopy(candidate))["passed"])

    def testConcurrentInjectorNormalizationIsRestrictedToKnownNondeterministicCases(self):
        reference = concurrentInjectorCapture(winner=0)
        candidate = concurrentInjectorCapture(winner=2)
        reference["cases"][0]["deterministic"] = True
        candidate["cases"][0]["deterministic"] = True
        self.assertFalse(compare(reference, candidate)["passed"])
        reference["cases"][0].update(name="injector_unknown_concurrent", deterministic=False)
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testConcurrentInjectorOracleRejectsSharedCorruptions(self):
        for field in ("allocation", "ancestor", "generation", "mutation", "gene", "progress", "debit", "pool", "signal", "missingAttempt", "event", "geometry", "targetEnergy"):
            reference = concurrentInjectorCapture("injector_concurrent_cost_backflow")
            state = reference["cases"][0]["snapshots"][1]
            actor, target = state["objects"][0], state["objects"][-1]
            clone = state["creatures"][-1]
            if field == "allocation":
                clone["id"] = 999999
                target["cell"]["creatureId"] = clone["id"]
            elif field == "ancestor":
                clone["ancestorId"] += 1
            elif field == "generation":
                clone["generation"] += 1
            elif field == "mutation":
                clone["mutationState"] = 1
            elif field == "gene":
                target["constructor"]["geneIndex"] = 3
            elif field == "progress":
                target["constructor"]["offspring"] = 2
            elif field == "debit":
                actor["usableEnergy"] += 1
            elif field == "pool":
                state["externalEnergy"] += 1
            elif field == "signal":
                actor["neural"]["signals"][1] = 0.5
            elif field == "missingAttempt":
                actor["neural"]["signals"][1] = 0
            elif field == "event":
                actor["neural"]["event"] = 1
            elif field == "geometry":
                actor["position"][0] += 0.01
            else:
                target["usableEnergy"] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testResistedInjectionsCannotChangeTheOwnerOrResume(self):
        for field in ("owner", "gene", "resume"):
            reference = concurrentInjectorCapture("injector_concurrent_resistance", successful=3)
            state = reference["cases"][0]["snapshots"][2]
            if field == "owner":
                state["creatures"][-1]["id"] += 1
                state["objects"][-1]["cell"]["creatureId"] += 1
            elif field == "gene":
                state["objects"][-1]["constructor"]["geneIndex"] = 1
            else:
                state["objects"][0]["neural"]["signals"][1] = 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testConcurrentInjectorRulesRejectOtherSettingsAndDoNotMaskGeometry(self):
        reference = concurrentInjectorCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][0]["position"][1] += 0.1
        self.assertFalse(compare(reference, candidate)["passed"])
        reference["cases"][0]["budget"]["backflowFactors"][0] = 0
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testInjectorAndConstructorStateAndCloneMetadataAreCompared(self):
        reference = neuralCapture()
        case = reference["cases"][0]
        case["name"] = "injector_clone_fixture"
        case["cellFunctions"] = {"injector": {"radii": [3.5] * 10, "costs": [0] * 10, "defenses": [0.5] * 10}}
        initial = case["snapshots"][0]
        obj = initial["objects"][0]
        obj["injector"] = {"geneIndex": 2}
        obj["constructor"] = {"geneIndex": 0, "offspring": 9, "lastChild": 12}
        creature = initial["creatures"][0]
        creature.update(generation=7, mutationState=2, mutations=13.25, lineageMutations=2.5, nextConstructionId=23, resistance=False,
                        lineageId=7, numCells=1, ancestorId=None)
        body = copy.deepcopy(obj)
        body["id"] = 2
        body.pop("injector")
        body.pop("constructor")
        initial["objects"].append(body)
        initial["genomes"] = [{"id": 3, "resistance": False, "frontAngle": 0, "nodeCounts": [1, 1, 2]}]
        final = copy.deepcopy(initial)
        final.update(step=1, timestep=1)
        clone = copy.deepcopy(creature)
        clone.update(id=5, generation=8, mutationState=0, ancestorId=4)
        final["creatures"].append(clone)
        final["objects"][0]["cell"]["creatureId"] = 5
        final["objects"][0]["constructor"] = {"geneIndex": 2, "offspring": 1, "lastChild": None}
        case["snapshots"].append(final)
        self.assertTrue(compare(reference, reference)["passed"])
        for field in ("injector", "geneIndex", "offspring", "lastChild", "genomeId", "generation", "mutationState", "mutations",
                      "lineageMutations", "nextConstructionId", "resistance", "ancestorId"):
            candidate = copy.deepcopy(reference)
            last = candidate["cases"][0]["snapshots"][1]
            if field == "injector":
                last["objects"][0]["injector"]["geneIndex"] += 1
            elif field in ("geneIndex", "offspring", "lastChild"):
                last["objects"][0]["constructor"][field] = 4
            elif field == "resistance":
                last["creatures"][1][field] = True
            else:
                last["creatures"][1][field] += 1
            with self.subTest(field=field):
                if field in ("genomeId", "resistance"):
                    with self.assertRaises(ValueError):
                        compare(reference, candidate)
                else:
                    self.assertFalse(compare(reference, candidate)["passed"])

    def testInjectorMetadataSchemaRejectsSharedOmissions(self):
        reference = neuralCapture()
        case = reference["cases"][0]
        case["name"] = "injector_metadata_fixture"
        case["cellFunctions"] = {"injector": {"radii": [3.5] * 10, "costs": [0] * 10, "defenses": [0.5] * 10}}
        snapshot = case["snapshots"][0]
        snapshot["objects"][0].update(injector={"geneIndex": 2}, reservedEnergy=17,
                                      constructor={"geneIndex": 0, "offspring": 9, "lastChild": None})
        snapshot["creatures"][0].update(generation=7, mutationState=2, mutations=13.25, lineageMutations=2.5,
                                        nextConstructionId=23, resistance=False, lineageId=7, numCells=1, ancestorId=None)
        snapshot["genomes"] = [{"id": 3, "resistance": False, "frontAngle": 0, "nodeCounts": [1, 1, 2]}]
        self.assertTrue(compare(reference, reference)["passed"])
        for field in ("injector", "constructor", "generation", "resistance", "settings", "genomes"):
            candidate = copy.deepcopy(reference)
            fixture = candidate["cases"][0]
            if field == "settings":
                del fixture["cellFunctions"]["injector"]["defenses"]
            elif field == "genomes":
                del fixture["snapshots"][0]["genomes"]
            elif field in ("injector", "constructor"):
                del fixture["snapshots"][0]["objects"][0][field]
            else:
                del fixture["snapshots"][0]["creatures"][0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(candidate, copy.deepcopy(candidate))

    def testInjectorLiveRecordReachabilityAndGenomeContentsAreChecked(self):
        reference = neuralCapture()
        case = reference["cases"][0]
        case["name"] = "injector_live_fixture"
        case["cellFunctions"] = {"injector": {"radii": [3.5] * 10, "costs": [0] * 10, "defenses": [0.5] * 10}}
        snapshot = case["snapshots"][0]
        snapshot["objects"][0]["injector"] = {"geneIndex": 2}
        snapshot["creatures"][0].update(generation=7, mutationState=2, mutations=0, lineageMutations=0,
                                        nextConstructionId=0, resistance=False, lineageId=7, numCells=1, ancestorId=None)
        snapshot["genomes"] = [{"id": 3, "resistance": False, "frontAngle": 0, "nodeCounts": [1, 1, 2]}]
        for field in ("unusedCreature", "unusedGenome", "missingCreature"):
            candidate = copy.deepcopy(reference)
            state = candidate["cases"][0]["snapshots"][0]
            if field == "unusedCreature":
                ghost = copy.deepcopy(state["creatures"][0])
                ghost["id"] = 5
                state["creatures"].append(ghost)
            elif field == "unusedGenome":
                ghost = copy.deepcopy(state["genomes"][0])
                ghost["id"] = 6
                state["genomes"].append(ghost)
            else:
                state["creatures"] = []
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(candidate, copy.deepcopy(candidate))
        for field in ("frontAngle", "nodeCounts"):
            candidate = copy.deepcopy(reference)
            genome = candidate["cases"][0]["snapshots"][0]["genomes"][0]
            if field == "frontAngle":
                genome[field] += 10
            else:
                genome[field][2] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testInjectorSettingsCannotSilentlyDiffer(self):
        reference = neuralCapture()
        reference["cases"][0]["cellFunctions"] = {"injector": {"radii": [3.5] * 10, "costs": [5] * 10, "defenses": [0.5] * 10}}
        for field in ("radii", "costs", "defenses"):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["cellFunctions"]["injector"][field][3] += 1
            with self.subTest(field=field):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testAttackCostProfilesAcceptIndependentDraws(self):
        for name in COST_PROFILES:
            with self.subTest(name=name):
                report = compare(attackCostCapture(name), attackCostCapture(name, offset=17))
                self.assertTrue(report["passed"], report["cases"][0]["failures"][:3])
                self.assertIn("attackCost", report["cases"][0])

    def testAttackCostOracleRejectsMatchingInvalidResults(self):
        for field in ("geometry", "velocity", "color", "energy", "pool", "debit", "duplicate", "id", "signal", "count"):
            reference = attackCostCapture()
            final = reference["cases"][0]["snapshots"][1]
            photon = final["energies"][0]
            if field == "geometry":
                photon["position"][0] += 1
            elif field == "velocity":
                photon["velocity"][0] = 0.4
            elif field == "color":
                photon["color"] = 9
            elif field == "energy":
                photon["energy"] += 1
            elif field == "pool":
                final["externalEnergy"] += 1
            elif field == "debit":
                final["objects"][0]["usableEnergy"] += 1
            elif field == "duplicate":
                final["energies"][1].update(position=photon["position"][:], velocity=photon["velocity"][:], color=photon["color"])
            elif field == "id":
                photon["id"] += 10000
            elif field == "signal":
                final["objects"][0]["neural"]["signals"][2] = 1
            else:
                final["energies"].pop()
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testAttackCostBackflowAndSourceOraclesRejectMatchingErrors(self):
        for name, field in (("attacker_cost_source", "position"), ("attacker_cost_source", "direction"),
                            ("attacker_cost_source", "speed"), ("attacker_cost_backflow_cap", "credit"),
                            ("attacker_cost_full_backflow", "count"), ("attacker_cost_full_backflow_cap", "pool")):
            reference = attackCostCapture(name)
            final = reference["cases"][0]["snapshots"][1]
            if field == "position":
                final["energies"][0]["position"][0] += 1
            elif field == "direction":
                final["energies"][0]["velocity"][1] = 0.1
            elif field == "speed":
                final["energies"][0]["velocity"][0] = 1.1
            elif field == "credit":
                final["energies"][0]["energy"] = 5
            elif field == "count":
                final["energies"] = [{"id": 2000, "color": 0, "position": [1, 1], "velocity": [0, 0], "energy": 5}]
            else:
                final["externalEnergy"] += 5
            with self.subTest(name=name, field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testAttackCostRequiresDeclaredSettings(self):
        for field in ("inflow", "radius", "conversion", "source", "world"):
            reference = attackCostCapture()
            case = reference["cases"][0]
            if field == "inflow":
                case["budget"]["sourceInflowRates"][0] = 100
            elif field == "radius":
                case["cellFunctions"]["attacker"]["radii"][0] = 3
            elif field == "conversion":
                case["cellFunctions"]["conversionRates"][0] = 0.1
            elif field == "world":
                case["worldSize"][0] = 2048
            else:
                case["sources"] = [{}]
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(reference, copy.deepcopy(reference))

    def testAttackCostUniformityAndDistributionChecksRejectBias(self):
        reference = attackCostCapture()
        case = reference["cases"][0]
        for obj, photon in zip(case["snapshots"][1]["objects"], case["snapshots"][1]["energies"]):
            photon.update(velocity=[0.2, 0.2], position=[value + 1.5 / math.sqrt(2) - 0.2 for value in obj["position"]])
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])
        failures = []
        compareCostDistributions([(i / 512,) for i in range(512)], [(i / 512 + 0.5,) for i in range(512)], failures)
        self.assertTrue(failures)

    def testConcurrentAttackComparisonAcceptsDifferentAtomicOrders(self):
        for creature in (False, True):
            with self.subTest(creature=creature):
                report = compare(concurrentAttackCapture(creature), concurrentAttackCapture(creature, reverse=True))
                self.assertTrue(report["passed"], report["cases"][0]["failures"][:3])
                self.assertEqual(257, report["cases"][0]["concurrentAttacks"]["candidate"]["attackerCount"])

    def testConcurrentAttackOracleRejectsMatchingInvalidResults(self):
        for field in ("conservation", "zero", "signal", "event", "victim", "owner", "bound", "geometry"):
            reference = concurrentAttackCapture(True)
            final = reference["cases"][0]["snapshots"][1]
            actor, target = final["objects"][0], final["objects"][-1]
            if field == "conservation":
                actor["energy"] += 0.5
                actor["neural"]["signals"][2] = actor["energy"] / 10
            elif field == "zero":
                actor["energy"] = 0
            elif field == "signal":
                actor["neural"]["signals"][2] += 0.01
            elif field == "event":
                actor["neural"]["event"] = 0
            elif field == "victim":
                target["neural"]["eventCounter"] = 0
            elif field == "owner":
                target["neural"]["eventPosition"] = [99, 99]
            elif field == "bound":
                target["usableEnergy"] = 10000
            else:
                actor["position"][0] += 0.01
            with self.subTest(field=field):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testAttackerDefenderReservedEnergyAndAncestryAreCompared(self):
        reference = neuralCapture()
        obj = reference["cases"][0]["snapshots"][0]["objects"][0]
        obj.update({"attacker": {"mode": 0, "colors": 1023}, "defender": 0, "reservedEnergy": 5})
        reference["cases"][0]["snapshots"][0]["creatures"][0].update({"ancestorId": 71, "numCells": 3})
        self.assertTrue(compare(reference, reference)["passed"])
        for key in ("attacker", "defender", "reservedEnergy", "ancestorId", "numCells"):
            candidate = copy.deepcopy(reference)
            snapshot = candidate["cases"][0]["snapshots"][0]
            if key in ("ancestorId", "numCells"):
                snapshot["creatures"][0][key] += 1
            elif key == "attacker":
                snapshot["objects"][0][key]["colors"] = 0
            else:
                snapshot["objects"][0][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSampledSensorModesAcceptIndependentHits(self):
        for mode in (0, 1, 2, 3):
            with self.subTest(mode=mode):
                report = compare(sampledSensorCapture(mode), sampledSensorCapture(mode, angleOffset=0.01))
                self.assertTrue(report["passed"])
                self.assertEqual(128, report["cases"][0]["sensorSampling"]["candidateCount"])
                self.assertLessEqual(report["cases"][0]["sensorSampling"]["angle"]["ksStatistic"], report["cases"][0]["sensorSampling"]["ksLimit"])

    def testSampledSensorGeometryRejectsMatchingMisses(self):
        reference = sampledSensorCapture()
        sensor = reference["cases"][0]["snapshots"][1]["objects"][0]
        sensor["neural"]["signals"][3] = 1 / (1 + 30 / 128)
        sensor["sensor"]["lastMatch"]["position"] = [58, 28]
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSensorOutputMustReconstructItsCache(self):
        reference = sampledSensorCapture()
        reference["cases"][0]["snapshots"][1]["objects"][0]["sensor"]["lastMatch"]["position"][0] += 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSensorFoundMassAndIdentityHaveIndependentChecks(self):
        for key in ("found", "mass", "identity"):
            reference = sampledSensorCapture()
            sensor = reference["cases"][0]["snapshots"][1]["objects"][0]
            if key == "identity":
                sensor["sensor"]["lastMatch"]["creatureIdPart"] += 1
            else:
                sensor["neural"]["signals"][0 if key == "found" else 2] = 0
            with self.subTest(key=key):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSolidMustReportTheFirstSurface(self):
        reference = sampledSensorCapture(1)
        sensor = reference["cases"][0]["snapshots"][1]["objects"][0]
        sensor["neural"]["signals"][3] = 1 / (1 + 13.25 / 128)
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSensorDistributionsIgnoreDecodingRoundoff(self):
        reference = sampledSensorCapture(1)
        candidate = copy.deepcopy(reference)
        for obj in candidate["cases"][0]["snapshots"][1]["objects"]:
            if "sensor" in obj:
                obj["neural"]["signals"][1] += 1e-10
                obj["neural"]["signals"][3] += 1e-9
        report = compare(reference, candidate)
        self.assertTrue(report["passed"])
        self.assertEqual(0, report["cases"][0]["sensorSampling"]["distance"]["ksStatistic"])
        self.assertEqual(0, report["cases"][0]["sensorSampling"]["angle"]["ksStatistic"])

    def testSampledSensorAnglesMustUseThePublishedQuantization(self):
        reference = sampledSensorCapture(1)
        reference["cases"][0]["snapshots"][1]["objects"][0]["neural"]["signals"][1] += 1e-4 / 180
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSensorAnglesMustNotRepeatASmallCycle(self):
        reference = sampledSensorCapture(1)
        sensors = [obj for obj in reference["cases"][0]["snapshots"][1]["objects"] if "sensor" in obj]
        for index, sensor in enumerate(sensors):
            sensor["neural"]["signals"][1] = (16320 + (index % 8) * 16 + 0.5) / 32768
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testSampledSensorDistributionsRejectBiasedHits(self):
        reference = sampledSensorCapture(1)
        candidate = sampledSensorCapture(1, angleOffset=2)
        self.assertTrue(compare(candidate, copy.deepcopy(candidate))["passed"])
        self.assertFalse(compare(reference, candidate)["passed"])

    def testSampledSensorRequiresTheDeclaredTargets(self):
        reference = sampledSensorCapture(2)
        for snapshot in reference["cases"][0]["snapshots"]:
            snapshot["objects"].pop(1)
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testSampledSensorMustNotChangeUnrelatedNeuralState(self):
        reference = sampledSensorCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["objects"][0]["neural"]["memory"][0] = 1
        self.assertFalse(compare(reference, candidate)["passed"])

    def testOccludedSamplingRequiresNoHitInEveryMode(self):
        for mode in (0, 2, 3):
            reference = sampledSensorCapture(mode, occluded=True)
            with self.subTest(mode=mode):
                self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
                sensor = reference["cases"][0]["snapshots"][1]["objects"][0]
                sensor["neural"]["signals"][0] = 1
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testNonSamplingSensorCasesStillCompareExactSignals(self):
        reference = sampledSensorCapture()
        candidate = sampledSensorCapture(angleOffset=0.01)
        for capture in (reference, candidate):
            capture["cases"][0]["name"] = "sensor_exact_outputs"
            capture["cases"][0]["deterministic"] = True
        self.assertFalse(compare(reference, candidate)["passed"])

    def testSensorSettingsAreCompared(self):
        reference = sensorCapture()
        self.assertTrue(compare(reference, reference)["passed"])
        for key in ("mode", "autoTrigger", "tagForAttackers", "minRange", "maxRange", "colors", "lineage", "minCells", "maxCells"):
            candidate = copy.deepcopy(reference)
            sensor = candidate["cases"][0]["snapshots"][0]["objects"][0]["sensor"]
            sensor[key] = not sensor[key] if isinstance(sensor[key], bool) else sensor[key] + 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSensorCachedIdentityAndPositionAreCompared(self):
        reference = sensorCapture()
        for key in ("creatureIdPart", "position"):
            candidate = copy.deepcopy(reference)
            match = candidate["cases"][0]["snapshots"][0]["objects"][0]["sensor"]["lastMatch"]
            if key == "position":
                match[key][0] += 1
            else:
                match[key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMissingSensorMetadataOrCacheIsRejected(self):
        reference = sensorCapture()
        for missing in ("sensor", "lastMatch"):
            candidate = copy.deepcopy(reference)
            obj = candidate["cases"][0]["snapshots"][0]["objects"][0]
            if missing == "sensor":
                del obj["sensor"]
            else:
                obj["sensor"]["lastMatch"] = None
            with self.subTest(missing=missing):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSensorCacheUsesPeriodicTolerance(self):
        reference = sensorCapture()
        candidate = copy.deepcopy(reference)
        match = candidate["cases"][0]["snapshots"][0]["objects"][0]["sensor"]["lastMatch"]
        match["position"][0] += 128
        match["position"][1] += 1e-6
        self.assertTrue(compare(reference, candidate)["passed"])

    def testDepotStorageAndLimitsAreCompared(self):
        reference = depotCapture()
        self.assertTrue(compare(reference, reference)["passed"])
        for key in ("stored", "limit"):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["snapshots"][1]["objects"][0]["depot"][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMatchingDepotEnergyLossIsRejected(self):
        reference = depotCapture()
        reference["cases"][0]["snapshots"][1]["objects"][0]["usableEnergy"] -= 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testCommunicatorRestrictionsAndCreatureLineageAreCompared(self):
        reference = neuralCapture()
        obj = reference["cases"][0]["snapshots"][0]["objects"][0]
        obj["communicator"] = {"mode": 1, "colors": 1023, "lineage": 0}
        reference["cases"][0]["snapshots"][0]["creatures"][0]["lineageId"] = 7
        for key in ("colors", "lineage", "creatureLineage"):
            candidate = copy.deepcopy(reference)
            snapshot = candidate["cases"][0]["snapshots"][0]
            if key == "creatureLineage":
                snapshot["creatures"][0]["lineageId"] = 8
            else:
                snapshot["objects"][0]["communicator"][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMissingDepotOrCommunicatorMetadataFails(self):
        for key in ("depot", "communicator"):
            reference = depotCapture()
            if key == "communicator":
                reference["cases"][0]["snapshots"][0]["objects"][0][key] = {"mode": 0, "range": 10, "oneway": False}
            candidate = copy.deepcopy(reference)
            del candidate["cases"][0]["snapshots"][0]["objects"][0][key]
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testTiedCommunicationAllowsEitherCompleteSender(self):
        self.assertTrue(compare(communicationTieCapture(0), communicationTieCapture(1))["passed"])

    def testTiedCommunicationRejectsTornPayloads(self):
        reference = communicationTieCapture(0)
        candidate = communicationTieCapture(1)
        candidate["cases"][0]["snapshots"][1]["objects"][2]["neural"]["signals"][4] = -0.4
        self.assertFalse(compare(reference, candidate)["passed"])

    def testMatchingIncorrectCommunicationRoutesAreRejected(self):
        for channel in (1, 3):
            reference = communicationTieCapture(0)
            reference["cases"][0]["snapshots"][1]["objects"][2]["neural"]["signals"][channel] += 0.1
            with self.subTest(channel=channel):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testTiedCommunicationRequiresTheDeclaredSources(self):
        reference = communicationTieCapture(0)
        reference["cases"][0]["snapshots"][1]["objects"][0]["communicator"]["mode"] = 1
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testGeneratorPulseCounterAndSettingsAreCompared(self):
        reference = neuralCapture()
        obj = reference["cases"][0]["snapshots"][0]["objects"][0]
        obj["generator"] = {"mode": 0, "pulses": -3, "period": 7, "offset": -1, "additive": False, "minimum": -1, "maximum": 1}
        self.assertTrue(compare(reference, reference)["passed"])
        for key in ("mode", "pulses", "period", "offset", "minimum", "maximum"):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["snapshots"][0]["objects"][0]["generator"][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMemoryCountersAndStoredChannelsAreCompared(self):
        reference = memoryCapture()
        self.assertTrue(compare(reference, reference)["passed"])
        for key in ("mask", "ring", "initialized", "entries"):
            candidate = copy.deepcopy(reference)
            memory = candidate["cases"][0]["snapshots"][0]["objects"][0]["memory"]
            if key == "entries":
                memory[key][0][7] += 0.1
            else:
                memory[key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMemoryEntryShapeAndFiniteValuesAreRequired(self):
        reference = memoryCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][0]["objects"][0]["memory"]["entries"][0].pop()
        with self.assertRaises(ValueError):
            compare(reference, candidate)
        reference["cases"][0]["snapshots"][0]["objects"][0]["memory"]["entries"][0][0] = float("nan")
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testUnwrittenDelayEntriesAreAllowedButWrittenEntriesCannotBeHidden(self):
        reference = memoryCapture()
        fixture = reference["cases"][0]
        initial = fixture["snapshots"][0]
        initial["objects"][0]["memory"].update(initialized=0, ring=0, entries=[])
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=1, timestep=1)
        memory = snapshot["objects"][0]["memory"]
        memory.update(initialized=1, ring=1, entries=[[0.25] * 8, None])
        fixture["snapshots"].append(snapshot)
        self.assertTrue(compare(reference, reference)["passed"])
        memory["entries"][0] = None
        with self.assertRaises(ValueError):
            compare(reference, copy.deepcopy(reference))

    def testMissingGeneratorOrMemoryStateFails(self):
        reference = memoryCapture()
        candidate = copy.deepcopy(reference)
        del candidate["cases"][0]["snapshots"][0]["objects"][0]["memory"]
        self.assertFalse(compare(reference, candidate)["passed"])
        reference["cases"][0]["snapshots"][0]["objects"][0]["generator"] = {"pulses": 6}
        candidate = copy.deepcopy(reference)
        del candidate["cases"][0]["snapshots"][0]["objects"][0]["generator"]
        self.assertFalse(compare(reference, candidate)["passed"])

    def testNeuralSignalsMemoryAndWrappedEventsMatch(self):
        reference = neuralCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][0]["objects"][0]["neural"]["eventPosition"][0] += 128
        self.assertTrue(compare(reference, candidate)["passed"])

    def testChangedNeuralSignalsMemoryOrEventsFail(self):
        reference = neuralCapture()
        for key in ("signals", "memory", "highlight", "event", "eventCounter", "eventPosition"):
            candidate = copy.deepcopy(reference)
            neural = candidate["cases"][0]["snapshots"][0]["objects"][0]["neural"]
            if isinstance(neural[key], list):
                neural[key][0] += 0.1
            else:
                neural[key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMissingNeuralStateFailsAndWrongDimensionsAreInvalid(self):
        reference = neuralCapture()
        candidate = copy.deepcopy(reference)
        del candidate["cases"][0]["snapshots"][0]["objects"][0]["neural"]
        self.assertFalse(compare(reference, candidate)["passed"])
        for key in ("signals", "memory", "eventPosition"):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["snapshots"][0]["objects"][0]["neural"][key].pop()
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(reference, candidate)

    def testMatchingNonfiniteNeuralStateFails(self):
        for key in ("signals", "memory", "eventPosition"):
            reference = neuralCapture()
            reference["cases"][0]["snapshots"][0]["objects"][0]["neural"][key][0] = float("nan")
            with self.subTest(key=key):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testMatchingOutOfRangeNeuralEventMetadataFails(self):
        for key, value in (("highlight", 256), ("event", 4), ("eventCounter", -1)):
            reference = neuralCapture()
            reference["cases"][0]["snapshots"][0]["objects"][0]["neural"][key] = value
            with self.subTest(key=key):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testIsolatedDigestorModelChecksConversionAndCadence(self):
        reference = digestorCapture()
        self.assertTrue(compare(reference, reference)["passed"])
        reference["cases"][0]["snapshots"][2]["objects"][0].update(energy=0.4, usableEnergy=100.6)
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testMatchingPrematureDigestorActivationFails(self):
        reference = digestorCapture()
        reference["cases"][0]["snapshots"][0]["objects"][0]["cell"].update(state=2, activationTime=1)
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testDigestorModelChecksConductivityAndAvailableEnergy(self):
        reference = digestorCapture()
        fixture = reference["cases"][0]
        fixture["cellFunctions"]["digestors"][0]["conductivity"] = 1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])
        for snapshot in fixture["snapshots"]:
            snapshot["objects"][0].update(energy=1.0, usableEnergy=100.0)
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])
        fixture["cellFunctions"]["digestors"][0]["conductivity"] = 0.5
        for snapshot in fixture["snapshots"]:
            snapshot["objects"][0].update(energy=0.1 if snapshot["step"] == 0 else 0.0,
                                          usableEnergy=100.0 if snapshot["step"] == 0 else 100.1)
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])

    def testChangedCellFunctionSettingsFail(self):
        reference = digestorCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["cellFunctions"]["conversionRates"][0] = 0
        self.assertFalse(compare(reference, candidate)["passed"])

    def testCellEnergyFlowConservesBothPools(self):
        reference = cellEnergyCapture()
        self.assertTrue(compare(reference, reference)["passed"])

    def testMatchingCellEnergyLossIsRejected(self):
        for key in ("energy", "usableEnergy"):
            reference = cellEnergyCapture()
            reference["cases"][0]["snapshots"][1]["objects"][1][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testMatchingExcessiveTransferIsRejected(self):
        reference = cellEnergyCapture()
        final = reference["cases"][0]["snapshots"][1]
        final["objects"][0]["usableEnergy"] = 197
        final["objects"][1]["usableEnergy"] = 3
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])
        final.update(step=2, timestep=2)
        self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])

    def testMatchingNegativeCellBalanceIsRejected(self):
        reference = cellEnergyCapture()
        final = reference["cases"][0]["snapshots"][1]
        final["objects"][0]["usableEnergy"] = 201
        final["objects"][1]["usableEnergy"] = -1
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testContendedCellEnergyAllowsDifferentConservedDistributions(self):
        reference = cellEnergyCapture()
        fixture = reference["cases"][0]
        fixture.update(name="cell_energy_flow_cohort", deterministic=False)
        final = fixture["snapshots"][1]
        final.update(step=100, timestep=100)
        final["objects"][0]["usableEnergy"] = 100
        final["objects"][1]["usableEnergy"] = 100
        candidate = copy.deepcopy(reference)
        final = candidate["cases"][0]["snapshots"][1]
        final["objects"][0]["usableEnergy"] = 105
        final["objects"][1]["usableEnergy"] = 95
        self.assertTrue(compare(reference, candidate)["passed"])

    def testMatchingFailureToEqualizeCellEnergyIsRejected(self):
        reference = cellEnergyCapture()
        fixture = reference["cases"][0]
        fixture.update(name="cell_energy_flow_cohort", deterministic=False)
        final = fixture["snapshots"][1]
        final.update(step=100, timestep=100)
        final["objects"][0]["usableEnergy"] = 200
        final["objects"][1]["usableEnergy"] = 0
        self.assertFalse(compare(reference, copy.deepcopy(reference))["passed"])

    def testBiologyMetadataAndWrappedFrontAnglesMatch(self):
        reference = biologyCapture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][0]["objects"][0]["cell"]["frontAngle"] += 360
        self.assertTrue(compare(reference, candidate)["passed"])

    def testChangedCellStateOrOwnershipFails(self):
        reference = biologyCapture()
        for key in ("state", "activationTime", "lastUpdate", "headUpdateId", "headCell", "creatureId"):
            candidate = copy.deepcopy(reference)
            cell = candidate["cases"][0]["snapshots"][0]["objects"][0]["cell"]
            cell[key] = not cell[key] if key == "headCell" else cell[key] + 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testUnsetOrChangedCellFrontAngleFails(self):
        reference = biologyCapture()
        for angle in (None, 31.0, float("nan")):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["snapshots"][0]["objects"][0]["cell"]["frontAngle"] = angle
            with self.subTest(angle=angle):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMissingCellOrCreatureMetadataFails(self):
        reference = biologyCapture()
        for key in ("cell", "creatures"):
            candidate = copy.deepcopy(reference)
            snapshot = candidate["cases"][0]["snapshots"][0]
            if key == "cell":
                del snapshot["objects"][0][key]
            else:
                del snapshot[key]
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testChangedCreatureClockOrGenomeFails(self):
        reference = biologyCapture()
        for key in ("id", "genomeId", "headUpdateId"):
            candidate = copy.deepcopy(reference)
            candidate["cases"][0]["snapshots"][0]["creatures"][0][key] += 1
            with self.subTest(key=key):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testDuplicateCreatureIsInvalid(self):
        reference = biologyCapture()
        candidate = copy.deepcopy(reference)
        creatures = candidate["cases"][0]["snapshots"][0]["creatures"]
        creatures.append(copy.deepcopy(creatures[0]))
        with self.assertRaises(ValueError):
            compare(reference, candidate)

    def testRotatedConnectionsAndWrappedPositionsMatch(self):
        reference = capture()
        candidate = copy.deepcopy(reference)
        obj = candidate["cases"][0]["snapshots"][0]["objects"][0]
        obj["position"][0] += 128
        obj["connections"].reverse()
        self.assertTrue(compare(reference, candidate)["passed"])

    def testTrajectoryChangeFails(self):
        reference = capture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][0]["objects"][0]["velocity"][0] += 0.01
        self.assertFalse(compare(reference, candidate)["passed"])

    def testMissingCaseOrSnapshotIsInvalid(self):
        reference = capture()
        for field in ("cases", "snapshots"):
            candidate = copy.deepcopy(reference)
            if field == "cases":
                candidate[field] = []
            else:
                candidate["cases"][0][field] = []
            with self.assertRaises(ValueError):
                compare(reference, candidate)

    def testNonfiniteValueFails(self):
        reference = capture()
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][0]["objects"][0]["position"][0] = float("nan")
        self.assertFalse(compare(reference, candidate)["passed"])

    def testRemovedBondOrChangedAngleFails(self):
        reference = capture()
        for change in ("remove", "angle"):
            candidate = copy.deepcopy(reference)
            connections = candidate["cases"][0]["snapshots"][0]["objects"][0]["connections"]
            if change == "remove":
                connections.pop()
            else:
                connections[0]["angle"] += 1
            self.assertFalse(compare(reference, candidate)["passed"])

    def testDuplicateObjectIsInvalid(self):
        reference = capture()
        candidate = copy.deepcopy(reference)
        objects = candidate["cases"][0]["snapshots"][0]["objects"]
        objects.append(copy.deepcopy(objects[0]))
        with self.assertRaises(ValueError):
            compare(reference, candidate)

    def testInnerFrictionRequiresMomentumAndDissipation(self):
        reference = capture()
        fixture = reference["cases"][0]
        fixture.update(name="inner_friction", deterministic=False)
        initial = fixture["snapshots"][0]
        initial["objects"][0]["connections"] = []
        second = copy.deepcopy(initial["objects"][0])
        second.update(id=2, velocity=[-1.0, 0.0])
        initial["objects"].append(second)
        final = copy.deepcopy(initial)
        final.update(step=3, timestep=3)
        for obj in final["objects"]:
            obj["velocity"][0] *= 0.5
        fixture["snapshots"].append(final)
        candidate = copy.deepcopy(reference)
        for obj in candidate["cases"][0]["snapshots"][1]["objects"]:
            obj["velocity"][0] *= 0.5
        self.assertTrue(compare(reference, candidate)["passed"])
        candidate["cases"][0]["snapshots"][1]["objects"][0]["velocity"][0] += 0.1
        self.assertFalse(compare(reference, candidate)["passed"])
        self.assertFalse(compare(captureWithNoDissipation(reference), reference)["passed"])

    def testForceDecayComparesDifferentDeletedPairs(self):
        self.assertTrue(compare(decayCapture(), decayCapture(reverse=True))["passed"])

    def testEnergyOnlySceneIsCompared(self):
        reference = capture()
        initial = reference["cases"][0]["snapshots"][0]
        initial["objects"] = []
        initial["energies"] = [{"id": 7, "color": 3, "energy": 10.0, "position": [127.0, 1.0], "velocity": [3.0, -2.0]}]
        self.assertTrue(compare(reference, reference)["passed"])
        for change in ("missing", "energy", "color", "position", "velocity", "nonfinite"):
            candidate = copy.deepcopy(reference)
            energies = candidate["cases"][0]["snapshots"][0]["energies"]
            if change == "missing":
                energies.clear()
            elif change in ("energy", "color"):
                energies[0][change] += 1
            else:
                key = "velocity" if change == "nonfinite" else change
                energies[0][key][0] = float("nan") if change == "nonfinite" else 0
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testMergingAllowsEitherSurvivorAndChecksConservation(self):
        reference = mergeCapture()
        candidate = mergeCapture(survivor=1)
        self.assertTrue(compare(reference, candidate)["passed"])
        for change in ("energy", "momentum", "color", "position", "resurrection", "missing"):
            altered = copy.deepcopy(candidate)
            snapshots = altered["cases"][0]["snapshots"]
            energy = snapshots[1]["energies"][0]
            if change == "energy":
                energy["energy"] += 1
            elif change == "momentum":
                energy["velocity"][0] += 0.1
            elif change == "color":
                energy["color"] = 9
            elif change == "position":
                snapshots[2]["energies"][0]["position"][0] += 0.1
            elif change == "resurrection":
                snapshots[2]["energies"] = copy.deepcopy(snapshots[0]["energies"])
            else:
                snapshots[1]["energies"] = []
            with self.subTest(change=change):
                self.assertFalse(compare(reference, altered)["passed"])

    def testMergingRejectsCrossGroupEnergyTransfer(self):
        reference = mergeCapture()
        fixture = reference["cases"][0]
        fixture["name"] = "energy_merge_cohort"
        for snapshot in fixture["snapshots"]:
            copies = copy.deepcopy(snapshot["energies"])
            for energy in copies:
                energy["id"] += 2
                energy["position"][0] += 3
            snapshot["energies"].extend(copies)
        candidate = copy.deepcopy(reference)
        energies = candidate["cases"][0]["snapshots"][1]["energies"]
        energies[0]["energy"] -= 1
        energies[1]["energy"] += 1
        self.assertFalse(compare(reference, candidate)["passed"])

    def testAbsorptionRequiresTransferredEnergyAndValidDeletion(self):
        reference = capture()
        fixture = reference["cases"][0]
        fixture["name"] = "energy_absorption_free"
        initial = fixture["snapshots"][0]
        initial["objects"][0].update(energy=100.0, connections=[])
        initial["energies"] = [{"id": 7, "color": 0, "energy": 10.0, "position": [1.0, 2.0], "velocity": [0.0, 0.0]}]
        final = copy.deepcopy(initial)
        final.update(step=1, timestep=1)
        final["objects"][0]["energy"] = 110.0
        final["energies"] = []
        fixture["snapshots"].append(final)
        later = copy.deepcopy(final)
        later.update(step=4, timestep=4)
        fixture["snapshots"].append(later)
        self.assertTrue(compare(reference, reference)["passed"])
        for change in ("lost_energy", "resurrection", "missing_field"):
            candidate = copy.deepcopy(reference)
            snapshots = candidate["cases"][0]["snapshots"]
            if change == "lost_energy":
                snapshots[1]["objects"][0]["energy"] = 100.0
            elif change == "resurrection":
                snapshots[2]["energies"] = copy.deepcopy(initial["energies"])
                snapshots[2]["objects"][0]["energy"] = 100.0
            else:
                del snapshots[1]["objects"][0]["energy"]
                with self.assertRaises(ValueError):
                    compare(reference, candidate)
                continue
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSplittingAllowsDifferentRandomAnglesAndChildIds(self):
        self.assertTrue(compare(splitCapture(), splitCapture(rotation=0.5, childBase=10000))["passed"])

    def testSplittingRejectsConservationTrajectoryIdentityAndRateErrors(self):
        reference = splitCapture()
        for change in ("energy", "momentum", "position", "identity", "rate"):
            candidate = splitCapture(lateSplits=512) if change == "rate" else copy.deepcopy(reference)
            energies = candidate["cases"][0]["snapshots"][2]["energies"]
            if change == "energy":
                energies[0]["energy"] += 1
            elif change == "momentum":
                energies[0]["velocity"][0] += 0.01
            elif change == "position":
                energies[0]["position"][0] += 0.001
                energies[1]["position"][0] -= 0.001
            elif change == "identity":
                energies[1]["id"] += 10000
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testRadiationAllowsDifferentAnglesAndIds(self):
        self.assertTrue(compare(radiationCapture(), radiationCapture(rotation=0.5, photonBase=10000))["passed"])

    def testBackflowAllowsDifferentRandomBirthsAndWholeCreditChoices(self):
        for factor, limit in ((0.25, 1e30), (1.0, 1e30), (1.0, 100.0), (1.0, 7.0)):
            reference = backflowCapture(factor, limit)
            candidate = backflowCapture(factor, limit, rotation=0.5, photonBase=10000, reverse=True)
            with self.subTest(factor=factor, limit=limit):
                self.assertTrue(compare(reference, candidate)["passed"])

    def testBackflowRejectsMissingPoolLostCreditsPartialCreditsAndWrongColor(self):
        reference = backflowCapture()
        for change in ("missing_pool", "lost_credit", "partial_credit", "color", "missing_factor", "full_pool", "unused_capacity"):
            candidate = copy.deepcopy(reference)
            fixture = candidate["cases"][0]
            snapshot = fixture["snapshots"][1]
            if change == "missing_pool":
                del snapshot["externalEnergy"]
                with self.assertRaises(ValueError):
                    compare(reference, candidate)
                continue
            if change == "lost_credit":
                snapshot["externalEnergy"] -= 1
            elif change == "partial_credit":
                snapshot["energies"][0]["energy"] += 1
                snapshot["externalEnergy"] -= 1
            elif change == "color":
                snapshot["energies"][0]["color"] = 1
            elif change == "missing_factor":
                fixture["budget"]["backflowFactors"].pop()
                with self.assertRaises(ValueError):
                    compare(candidate, candidate)
            elif change == "full_pool":
                fixture["budget"]["backflowLimit"] = 7.0
            elif change == "unused_capacity":
                snapshot["externalEnergy"] = 7.0
                for photon in snapshot["energies"]:
                    photon["energy"] /= 0.75
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testRadiationRejectsLostEnergyBirthTimingAgesAndStatistics(self):
        reference = radiationCapture()
        for change in ("lost_energy", "birth_time", "age", "speed", "rate", "distribution"):
            candidate = radiationCapture(lateEvents=400) if change == "rate" else copy.deepcopy(reference)
            snapshots = candidate["cases"][0]["snapshots"]
            if change == "lost_energy":
                snapshots[1]["energies"][0]["energy"] += 1
            elif change == "birth_time":
                snapshots[1]["energies"][0]["position"][0] += 0.05
            elif change == "age":
                snapshots[1]["objects"][0]["age"] += 1
            elif change == "speed":
                snapshots[1]["energies"][0]["velocity"][0] += 0.1
            elif change == "distribution":
                for snapshot in snapshots[1:]:
                    for obj in snapshot["objects"]:
                        obj["energy"] = 1000 - 2 * (1000 - obj["energy"])
                    for photon in snapshot["energies"]:
                        photon["energy"] *= 2
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSourceSamplingChecksGeometryColorSpeedAndClock(self):
        reference = sourceCapture()
        self.assertTrue(compare(reference, reference)["passed"])
        for change in ("position", "angle", "speed_variance", "color", "energy", "clock"):
            candidate = copy.deepcopy(reference)
            snapshot = candidate["cases"][0]["snapshots"][1]
            photon = snapshot["energies"][0]
            if change == "position":
                photon["position"][0] += 100
            elif change == "angle":
                photon["velocity"][1] = 0.1
            elif change == "speed_variance":
                for item in snapshot["energies"]:
                    item["velocity"][0] = 0.75
            elif change == "color":
                photon["color"] = 1
            elif change == "energy":
                photon["energy"] += 1
            else:
                snapshot["sourcePositions"][0][0] += 1
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testSourceWeightsRetainTheFallbackProbability(self):
        reference = sourceCapture(weighted=True)
        self.assertTrue(compare(reference, reference)["passed"])
        result = compare(reference, sourceCapture(weighted=True, normalized=True))
        self.assertFalse(result["passed"])
        self.assertTrue(any("unnormalized" in failure for failure in result["cases"][0]["failures"]))

    def testInflowAllowsIndependentSamplingAndUnlimitedOrPartialGrants(self):
        for unlimited, starved in ((False, False), (True, False), (False, True)):
            reference = inflowCapture(unlimited=unlimited, starved=starved)
            candidate = copy.deepcopy(reference)
            photons = candidate["cases"][0]["snapshots"][1]["energies"]
            for photon in photons:
                photon["id"] += 10000
            photons.reverse()
            with self.subTest(unlimited=unlimited, starved=starved):
                self.assertTrue(compare(reference, candidate)["passed"])

    def testInflowRejectsBudgetCountsEnergyColorGeometryAndSpeedErrors(self):
        reference = inflowCapture()
        for change in ("pool", "count", "energy", "color", "position", "speed_variance", "missing_pool", "missing_rates"):
            candidate = copy.deepcopy(reference)
            fixture = candidate["cases"][0]
            snapshot = fixture["snapshots"][1]
            photons = snapshot["energies"]
            if change == "pool":
                snapshot["externalEnergy"] += 1
            elif change == "count":
                photons[0]["energy"] += photons.pop()["energy"]
            elif change == "energy":
                photons[0]["energy"] += 1
                snapshot["externalEnergy"] -= 1
            elif change == "color":
                photons[0]["color"] = 3
            elif change == "position":
                photons[0]["position"][0] += 30
            elif change == "speed_variance":
                for photon in photons:
                    photon["velocity"] = [0.75, 0.0]
            elif change == "missing_pool":
                del snapshot["externalEnergy"]
                with self.assertRaises(ValueError):
                    compare(reference, candidate)
                continue
            elif change == "missing_rates":
                del fixture["budget"]["sourceInflowRates"]
                with self.assertRaises(KeyError):
                    compare(candidate, candidate)
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testInflowDivisionAllowanceIsLimitedToOneFloatUlp(self):
        reference = inflowCapture()
        candidate = copy.deepcopy(reference)
        photons = candidate["cases"][0]["snapshots"][1]["energies"]
        for photon in photons:
            photon["energy"] = 10 + 2 ** -20
        self.assertTrue(compare(reference, candidate)["passed"])
        for photon in photons:
            photon["energy"] = 10 + 2 ** -19
        self.assertFalse(compare(reference, candidate)["passed"])

    def testInflowUsesDoublePrecisionAndRoundsOncePerFrame(self):
        reference = inflowCapture()
        fixture = reference["cases"][0]
        fixture["budget"]["initialEnergy"] = 16777216.0
        fixture["budget"]["sourceInflowRates"] = [0.25] * 10
        first, last = fixture["snapshots"]
        first["externalEnergy"] = 16777216.0
        last["externalEnergy"] = 16777214.0
        last["energies"] = [last["energies"][25 + i * 51] for i in range(10)]
        for i, photon in enumerate(last["energies"]):
            photon["color"] = i
            photon["energy"] = 0.25
        self.assertTrue(compare(reference, reference)["passed"])
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][1]["externalEnergy"] = 16777216.0
        self.assertFalse(compare(reference, candidate)["passed"])

    def testTransformationsAllowDifferentNewIdsAndRandomStiffness(self):
        for partial, disabled in ((False, False), (True, False), (False, True)):
            reference = transformationCapture(partial=partial, disabled=disabled)
            candidate = transformationCapture(partial=partial, disabled=disabled, objectBase=20000, reverseStiffness=True)
            with self.subTest(partial=partial, disabled=disabled):
                self.assertTrue(compare(reference, candidate)["passed"])

    def testTransformationsRejectWrongParentsDefaultsTimingAndState(self):
        reference = transformationCapture()
        for change in ("parent", "energy", "color", "type", "age", "velocity", "connections", "identity", "stiffness", "stiffness_distribution", "late_stiffness"):
            candidate = copy.deepcopy(reference)
            snapshots = candidate["cases"][0]["snapshots"]
            obj = snapshots[1]["objects"][0]
            if change == "parent":
                obj["position"][0] += 0.05
            elif change == "energy":
                obj["energy"] += 1
            elif change == "color":
                obj["color"] = 3
            elif change == "type":
                obj["type"] = 3
            elif change == "age":
                obj["age"] = 1
            elif change == "velocity":
                obj["velocity"][0] *= 0.98
            elif change == "connections":
                obj["connections"] = [{"target": 10001, "distance": 1, "angle": 360}]
            elif change == "identity":
                for snapshot in snapshots[1:]:
                    snapshot["objects"][0]["id"] = 1001
            elif change == "stiffness":
                obj["stiffness"] = 2
            elif change == "stiffness_distribution":
                for snapshot in snapshots[1:]:
                    for item in snapshot["objects"]:
                        item["stiffness"] = 0.5
            elif change == "late_stiffness":
                snapshots[2]["objects"][0]["stiffness"] += 0.1
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])

    def testTransformationsRequireValidThresholdsAndInitialSnapshots(self):
        for change in ("thresholds", "enabled", "snapshot"):
            reference = transformationCapture()
            fixture = reference["cases"][0]
            if change == "thresholds":
                fixture["transformation"]["thresholds"].pop()
            elif change == "enabled":
                fixture["transformation"]["enabled"] = "yes"
            else:
                del fixture["snapshots"][1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(reference, reference)

    def testColorAgingValidatesBaseRulesAndFirstCoveredLayers(self):
        for layers in (False, True):
            reference = agingCapture(layers=layers)
            with self.subTest(layers=layers):
                self.assertTrue(compare(reference, copy.deepcopy(reference))["passed"])

    def testColorAgingRejectsMatchingCapturesWithWrongRulesOrAgeReset(self):
        for change in ("premature", "age_reset", "multiple_rules", "layer_order", "disabled_toggle"):
            reference = agingCapture(layers=change == "layer_order")
            fixture = reference["cases"][0]
            if change == "premature":
                fixture["snapshots"][2]["objects"][0].update(color=1, age=0)
            elif change == "age_reset":
                fixture["snapshots"][3]["objects"][0]["age"] = 3
            elif change == "multiple_rules":
                fixture["snapshots"][3]["objects"][0].update(color=2, age=0)
            elif change == "layer_order":
                for snapshot in fixture["snapshots"][2:]:
                    snapshot["objects"][0]["color"] = 3
            else:
                fixture["aging"]["enabled"] = False
            with self.subTest(change=change):
                self.assertFalse(compare(reference, reference)["passed"])

    def testColorAgingKeepsUnsignedOverflowAndDisabledDurations(self):
        reference = agingCapture()
        fixture = reference["cases"][0]
        original = fixture["snapshots"][0]["objects"][0]
        fixture["snapshots"] = []
        for step, color, age in ((0, 0, -1), (1, 0, 0), (2, 0, 1), (3, 0, 2), (4, 1, 0)):
            obj = copy.deepcopy(original)
            obj.update(color=color, age=age)
            fixture["snapshots"].append({"step": step, "timestep": step, "objects": [obj], "energies": []})
        self.assertTrue(compare(reference, reference)["passed"])
        fixture["aging"]["rules"][0]["duration"] = -1
        fixture["snapshots"][-1]["objects"][0].update(color=0, age=3)
        self.assertTrue(compare(reference, reference)["passed"])
        fixture["aging"]["rules"].pop()
        with self.assertRaises(ValueError):
            compare(reference, reference)

    def testSourceOnlyWorldCanMoveWithoutParticles(self):
        reference = {"schemaVersion": 1, "cases": [{"name": "source_motion", "deterministic": True, "worldSize": [128, 128],
                     "timestepSize": 1.0, "sources": [{"position": [127.9, 10.0], "velocity": [1.0, 1e-4]}], "snapshots": [
                         {"step": step, "timestep": step, "objects": [], "energies": [], "sourcePositions": [[(127.9 + step) % 128, 10.0]]}
                         for step in (0, 1, 5)]}]}
        self.assertTrue(compare(reference, reference)["passed"])
        candidate = copy.deepcopy(reference)
        candidate["cases"][0]["snapshots"][2]["sourcePositions"][0][1] += 0.01
        self.assertFalse(compare(reference, candidate)["passed"])

    def testRigidityRequiresAngularMomentumConservation(self):
        reference = capture()
        fixture = reference["cases"][0]
        fixture.update(name="rigidity_branching", deterministic=False)
        initial = fixture["snapshots"][0]
        first = initial["objects"][0]
        first.update(position=[-1.0, 0.0], velocity=[1.0, -1.0], connections=[])
        second = copy.deepcopy(first)
        second.update(id=2, position=[1.0, 0.0], velocity=[-1.0, 1.0])
        initial["objects"].append(second)
        final = copy.deepcopy(initial)
        final.update(step=1, timestep=1)
        for obj in final["objects"]:
            obj["velocity"][0] = 0.0
        fixture["snapshots"].append(final)
        self.assertTrue(compare(reference, reference)["passed"])
        candidate = copy.deepcopy(reference)
        for obj in candidate["cases"][0]["snapshots"][1]["objects"]:
            obj["velocity"][1] *= -1.0
        result = compare(reference, candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("angularMomentum" in error for error in result["cases"][0]["failures"]))

    def testForceDecayRejectsGraphAndRateErrors(self):
        reference = decayCapture()
        for change in ("rate", "reciprocal", "resurrection", "new_bond", "trajectory"):
            candidate = copy.deepcopy(reference)
            snapshots = candidate["cases"][0]["snapshots"]
            if change == "rate":
                snapshots[2]["objects"] = copy.deepcopy(snapshots[0]["objects"])
            elif change == "reciprocal":
                snapshots[1]["objects"][102]["connections"] = []
            elif change == "resurrection":
                for i in (0, 1):
                    snapshots[2]["objects"][i]["connections"] = copy.deepcopy(snapshots[0]["objects"][i]["connections"])
            elif change == "new_bond":
                snapshots[1]["objects"][0]["connections"] = [{"target": 3, "distance": 1.0, "angle": 360.0}]
            else:
                snapshots[1]["objects"][0]["position"][0] += 0.01
            with self.subTest(change=change):
                self.assertFalse(compare(reference, candidate)["passed"])


def captureWithNoDissipation(reference):
    result = copy.deepcopy(reference)
    snapshots = result["cases"][0]["snapshots"]
    snapshots[1]["objects"] = copy.deepcopy(snapshots[0]["objects"])
    return result


def mergeCapture(survivor=2):
    initial = [
        {"id": 1, "color": 3, "energy": 2.0, "position": [10.1, 10.1], "velocity": [0.3, 0.0]},
        {"id": 2, "color": 4, "energy": 6.0, "position": [10.4, 10.1], "velocity": [0.0, 0.0]}]
    merged = copy.deepcopy(initial[survivor - 1])
    merged.update(energy=8.0, velocity=[0.075, 0.0])
    final = copy.deepcopy(merged)
    final["position"][0] += 0.3
    return {"schemaVersion": 1, "cases": [{"name": "energy_merge_stationary", "deterministic": False,
            "worldSize": [128, 128], "timestepSize": 1.0, "snapshots": [
                {"step": 0, "timestep": 0, "objects": [], "energies": initial},
                {"step": 1, "timestep": 1, "objects": [], "energies": [merged]},
                {"step": 5, "timestep": 5, "objects": [], "energies": [final]}]}]}


def splitCapture(rotation=0.0, childBase=2000, lateSplits=113):
    initial = [{"id": 1001 + i, "color": 0, "energy": 80.0, "position": [2.0 + (i % 32) * 3, 2.0 + (i // 32) * 3], "velocity": [0.0, 0.0]}
               for i in range(512)]
    snapshots = [{"step": 0, "timestep": 0, "objects": [], "energies": initial}]
    speed = 0.5 / 41
    for step, splits in ((1, 5), (25, lateSplits)):
        energies = []
        for i, parent in enumerate(initial):
            if i >= splits:
                energies.append(copy.deepcopy(parent))
                continue
            angle = i * 2 * math.pi / 113 + rotation
            direction = [math.cos(angle), math.sin(angle)]
            born = 1 if i < 5 else 25
            radius = 0.2 + speed * (step - born) * 0.1
            for sign, energyId in ((-1, parent["id"]), (1, childBase + i)):
                energies.append({"id": energyId, "color": 0, "energy": 40.0,
                                 "position": [parent["position"][axis] + sign * radius * direction[axis] for axis in range(2)],
                                 "velocity": [sign * speed * value for value in direction]})
        snapshots.append({"step": step, "timestep": step, "objects": [], "energies": energies})
    return {"schemaVersion": 1, "cases": [{"name": "energy_split_cohort", "deterministic": False,
            "worldSize": [128, 128], "timestepSize": 0.1, "particleSplitEnergy": [50.0] * 10,
            "radiationVelocityPerturbation": 0.5, "snapshots": snapshots}]}


def radiationCapture(rotation=0.0, photonBase=2000, lateEvents=134):
    initial = [{"id": 1001 + i, "type": 2, "color": 0, "static": False, "energy": 1000.0, "usableEnergy": 0.0,
                "age": 1, "position": [4.0 + (i % 32) * 8, 4.0 + (i // 32) * 8], "velocity": [0.0, 0.0], "connections": []}
               for i in range(512)]
    snapshots = [{"step": 0, "timestep": 0, "objects": initial, "energies": []}]
    for step, events in ((1, 15), (10, lateEvents)):
        objects = copy.deepcopy(initial)
        photons = []
        loss = 512 * 1000 * (1 - 0.999 ** step) / events
        for i, obj in enumerate(objects):
            obj["age"] += step
            if i >= events:
                continue
            obj["energy"] -= loss
            angle = i * 2 * math.pi / 134 + rotation
            direction = [math.cos(angle), math.sin(angle)]
            born = 1 if i < 15 else 10
            radius = 1 + 0.5 * (step - born) * 0.1
            photons.append({"id": photonBase + i, "color": 0, "energy": loss,
                            "position": [obj["position"][axis] + radius * direction[axis] for axis in range(2)],
                            "velocity": [0.5 * value for value in direction]})
        snapshots.append({"step": step, "timestep": step, "objects": objects, "energies": photons})
    return {"schemaVersion": 1, "cases": [{"name": "radiation_free_cohort", "deterministic": False,
            "worldSize": [512, 512], "timestepSize": 0.1, "radiation": {
                "probability": 0.03, "velocityMultiplier": 1, "velocityPerturbation": 0.5,
                "type1Strength": [0.001] * 10, "minimumAge": [0] * 10, "type2Strength": [0] * 10, "type2Threshold": [500] * 10},
            "snapshots": snapshots}]}


def depotCapture():
    result = neuralCapture()
    fixture = result["cases"][0]
    fixture["name"] = "depot_transfer_limits"
    obj = fixture["snapshots"][0]["objects"][0]
    obj.update(type=3, energy=7.0, usableEnergy=150.0, connections=[], depot={"stored": 0.0, "limit": 200.0})
    obj["cell"].update(state=0, activationTime=0)
    final = copy.deepcopy(fixture["snapshots"][0])
    final.update(step=1, timestep=1)
    final["objects"][0].update(usableEnergy=148.0, depot={"stored": 2.0, "limit": 200.0})
    fixture["snapshots"].append(final)
    return result


def communicationTieCapture(winner=0):
    result = neuralCapture()
    fixture = result["cases"][0]
    fixture.update(name="communication_tied_senders", deterministic=False)
    initial = fixture["snapshots"][0]
    template = initial["objects"][0]
    objects = []
    for i, position in enumerate(([20.0, 40.0], [24.0, 40.0], [22.0, 40.0])):
        obj = copy.deepcopy(template)
        obj.update(id=i + 1, type=3, position=position, velocity=[0.0, 0.0], connections=[])
        obj["cell"].update(state=0, activationTime=0, frontAngle=0.0, creatureId=i + 100)
        obj["neural"].update(signals=[0.0] * 8, highlight=0, event=0, eventCounter=0)
        obj["communicator"] = {"mode": 0, "range": 10, "oneway": False} if i < 2 else {"mode": 1, "colors": 1023, "lineage": 0}
        if i < 2:
            obj["neural"]["signals"] = [1.0, 0.5, 0.75 if i == 0 else -0.5, 0.5, -0.4 if i == 0 else 0.6, 0.2, -0.3, 0.6]
        objects.append(obj)
    initial["objects"] = objects
    initial["creatures"] = [{"id": i + 100, "genomeId": 90, "headUpdateId": 0, "lineageId": 7} for i in range(3)]
    final = copy.deepcopy(initial)
    final.update(step=1, timestep=1)
    received = copy.deepcopy(objects[winner]["neural"]["signals"])
    received[3] = 1 / (1 + 130 / 128)
    final["objects"][2]["neural"]["signals"] = received
    fixture["snapshots"].append(final)
    return result


def memoryCapture():
    result = neuralCapture()
    result["cases"][0]["snapshots"][0]["objects"][0]["memory"] = {
        "mode": 0, "mask": 255, "delay": 2, "initialized": 2, "ring": 0, "entries": [[0.25] * 8, [0.5] * 8]}
    return result


def sampledSensorCapture(mode=0, occluded=False, angleOffset=0):
    names = {0: "energy", 1: "solid", 2: "free", 3: "creature"}
    name = "sensor_sampling_" + ("occluded_" + names[mode] if occluded else names[mode] + "_cohort")
    objects, energies = [], []
    sensors = []
    nextId = 1

    def obj(position, kind, creature=0):
        nonlocal nextId
        result = {"id": nextId, "type": kind, "color": 0, "static": False, "stiffness": 0,
                  "position": position, "velocity": [0, 0], "connections": [], "energy": 0, "usableEnergy": 0, "age": 0}
        nextId += 1
        if kind == 3:
            result["cell"] = {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                              "headCell": False, "creatureId": creature, "frontAngle": 0}
            result["neural"] = {"signals": [0] * 8, "memory": [0] * 4, "highlight": 0, "event": 0, "eventCounter": 0, "eventPosition": [0, 0]}
        return result

    for group in range(128):
        base = [(group % 16) * 64, (group // 16) * 64]
        sensor = obj([base[0] + 28, base[1] + 28], 3, 20000 + group * 2)
        config = {"mode": mode, "autoTrigger": True, "tagForAttackers": False, "minRange": 0, "maxRange": 32, "lastMatch": None}
        if mode in (0, 2):
            config["minDensity"] = 1.5 if mode == 0 else 0.5
        if mode == 2:
            config["colors"] = 8
        if mode == 3:
            config.update({"colors": 1023, "lineage": 0, "minCells": 0, "maxCells": 0})
        sensor["sensor"] = config
        objects.append(sensor)
        sensors.append((sensor["id"], group, base))
        if mode == 0:
            energies.append({"id": nextId, "position": [base[0] + 44, base[1] + 28], "velocity": [0, 0], "color": 0, "energy": 128})
            nextId += 1
        else:
            for y in range(24, 32):
                for x in range(40, 48):
                    target = obj([base[0] + x, base[1] + y], 0 if mode == 1 else 2 if mode == 2 else 3, 20001 + group * 2)
                    if mode == 2:
                        target["color"], target["energy"] = 3, 100
                    objects.append(target)
        if occluded:
            for y in range(16, 41):
                objects.append(obj([base[0] + 36, base[1] + y], 0))
    first = {"step": 0, "timestep": 0, "objects": objects, "energies": energies}
    final = copy.deepcopy(first)
    final["step"], final["timestep"] = 1, 1
    states = {state["id"]: state for state in final["objects"]}
    for objectId, group, base in sensors:
        if occluded:
            continue
        sensor = states[objectId]
        encoded = 16320 + group + round(angleOffset * 32768 / 180)
        angle = (encoded + 0.5) * 180 / 32768
        direction = [math.sin(math.radians(angle)), -math.cos(math.radians(angle))]
        origin = sensor["position"]
        if mode == 1:
            centers = [(base[0] + x, base[1] + y) for y in range(24, 32) for x in range(40, 48)]
            distance = math.floor(min(rayCircleEntry(origin, direction, center) for center in centers) * 64) / 64
        else:
            distance = 12.125 + (group % 8) * 0.0625
            sensor["sensor"]["lastMatch"] = {"creatureIdPart": (20001 + group * 2) if mode == 3 else 0,
                "position": [origin[axis] + direction[axis] * distance for axis in range(2)]}
        mass = math.floor(100 * (0.25 * math.log2(64 / 30) + 0.5)) / 100 if mode == 3 else 1
        sensor["neural"]["signals"][:4] = [1, angle / 180, mass, 1 / (1 + distance / 128)]
    return {"schemaVersion": 1, "cases": [{"name": name, "deterministic": False, "worldSize": [1024, 512],
            "particleSplitEnergy": [1e6] * 10, "snapshots": [first, final]}]}


def sensorCapture():
    result = neuralCapture()
    result["cases"][0]["name"] = "sensor_near_creature"
    result["cases"][0]["snapshots"][0]["objects"][0]["sensor"] = {
        "mode": 3, "autoTrigger": True, "tagForAttackers": True, "minRange": 0, "maxRange": 255,
        "colors": 1023, "lineage": 0, "minCells": 0, "maxCells": 0,
        "lastMatch": {"creatureIdPart": 7, "position": [1.0, 2.0]}}
    return result


def injectorCostCapture(name="injector_cost_cohort", offset=0, reverseAllocations=False):
    profile = INJECTOR_COST_PROFILES[name]
    attackerName = next(key for key, value in COST_PROFILES.items() if value == profile)
    result = attackCostCapture(attackerName, offset=offset)
    case = result["cases"][0]
    case["name"] = name
    case["cellFunctions"]["injector"] = {"radii": [3.5] * 10, "costs": [5] * 10, "defenses": [0.5] * 10}
    first, final = case["snapshots"]
    initialActors, finalActors = first["objects"], final["objects"]
    particles = final["energies"]
    _, _, factor, limit = profile
    accepted = min(512, int((limit - 7) / (5 * factor))) if factor else 0
    emitting = [i for i in range(512) if factor != 1 or i >= accepted]
    order = list(reversed(range(512))) if reverseAllocations else list(range(512))
    particleOrder = list(reversed(emitting)) if reverseAllocations else emitting
    cloneIds = {i: 3073 + rank for rank, i in enumerate(order)}
    particleIds = {i: 3585 + rank for rank, i in enumerate(particleOrder)}
    first.update(objects=[], creatures=[], genomes=[])
    final.update(objects=[], creatures=[], genomes=[])
    for i in range(512):
        sourceId, targetId = 2049 + 2 * i, 2050 + 2 * i
        sourceGenome, targetGenome = 1025 + 2 * i, 1026 + 2 * i
        actor = copy.deepcopy(initialActors[i])
        actor.pop("attacker")
        actor.update(id=2 * i + 1, injector={"geneIndex": i % 3})
        actor["cell"].update(creatureId=sourceId, state=0, activationTime=0, frontAngle=0, headUpdateId=0, lastUpdate=0)
        source = {"id": sourceId, "genomeId": sourceGenome, "headUpdateId": 0, "lineageId": 11, "numCells": 1, "ancestorId": None,
                  "generation": 7, "mutationState": 2, "mutations": 13.25, "lineageMutations": 2.5, "nextConstructionId": 23, "resistance": False}
        targetCreature = {**source, "id": targetId, "genomeId": targetGenome, "lineageId": 12, "generation": 0,
                          "mutations": 0, "lineageMutations": 0, "nextConstructionId": 0}
        target = copy.deepcopy(actor)
        target.pop("injector")
        target.update(id=2 * i + 2, color=1, position=[actor["position"][0] + 2, actor["position"][1]], velocity=[0, 0],
                      reservedEnergy=17, constructor={"geneIndex": 0, "offspring": 9, "lastChild": None})
        target["cell"]["creatureId"] = targetId
        target["neural"]["signals"] = [0] * 8
        first["objects"].extend((actor, target))
        first["creatures"].extend((source, targetCreature))
        first["genomes"].extend(({"id": sourceGenome, "resistance": False, "frontAngle": 0, "nodeCounts": [0, 0, 2]},
                                 {"id": targetGenome, "resistance": False, "frontAngle": 0, "nodeCounts": []}))
        currentActor = copy.deepcopy(actor)
        currentActor.update(position=finalActors[i]["position"][:], usableEnergy=95)
        currentActor["neural"]["signals"][1] = 1
        currentSource = {**source, "headUpdateId": 1}
        clone = {**currentSource, "id": cloneIds[i], "ancestorId": sourceId, "generation": 8, "mutationState": 0}
        currentTarget = copy.deepcopy(target)
        currentTarget["cell"]["creatureId"] = cloneIds[i]
        currentTarget["constructor"] = {"geneIndex": i % 3, "offspring": 1, "lastChild": None}
        final["objects"].extend((currentActor, currentTarget))
        final["creatures"].extend((currentSource, clone))
        final["genomes"].append(copy.deepcopy(first["genomes"][-2]))
    for i, particle in zip(emitting, particles):
        particle["id"] = particleIds[i]
    final["energies"] = list(reversed(particles)) if reverseAllocations else particles
    return result


def concurrentInjectorCapture(name="injector_concurrent", winner=0, successful=None, successfulIndices=None):
    count, resistant, cost = CONCURRENT_INJECTOR_PROFILES[name]
    if successful is None:
        successful = 3 if resistant else count
    successfulIndices = list(range(successful)) if successfulIndices is None else sorted(successfulIndices)
    successful = len(successfulIndices)
    result = neuralCapture()
    case = result["cases"][0]
    case.update(name=name, deterministic=False, timestepSize=0.1, sources=[], particleSplitEnergy=[1e6] * 10,
                transformation={"enabled": False}, radiation={"type1Strength": [0] * 10, "type2Strength": [0] * 10})
    case["cellFunctions"] = {"injector": {"radii": [3.5] * 10, "costs": [cost] * 10, "defenses": [0.5] * 10}}
    case["budget"] = {"initialEnergy": 7, "backflowLimit": 1e6, "backflowFactors": [1] * 10, "sourceInflowRates": [0] * 10}
    sourceId, targetId = count + 4, count + 5
    sourceGenome, targetGenome = count + 2, count + 3
    source = {"id": sourceId, "genomeId": sourceGenome, "headUpdateId": 0, "lineageId": 11, "numCells": count, "ancestorId": None,
              "generation": 7, "mutationState": 2, "mutations": 13.25, "lineageMutations": 2.5, "nextConstructionId": 23, "resistance": resistant}
    targetCreature = {**source, "id": targetId, "genomeId": targetGenome, "lineageId": 12, "numCells": 1, "generation": 0,
                      "mutations": 0, "lineageMutations": 0, "nextConstructionId": 0, "resistance": False}
    initial = case["snapshots"][0]
    template = initial["objects"][0]
    template.update(type=3, energy=0, usableEnergy=100, connections=[], velocity=[0, 0])
    template["cell"].update(state=0, activationTime=0, lastUpdate=0, headUpdateId=0, headCell=False, creatureId=sourceId, frontAngle=0)
    template["neural"].update(signals=[1, 0, 0, 0, 0, 0, 0, 0], highlight=0, event=0, eventCounter=0, eventPosition=[0, 0])
    initial.update(objects=[], energies=[], externalEnergy=7, sourcePositions=[], creatures=[source, targetCreature],
                   genomes=[{"id": sourceGenome, "resistance": resistant, "frontAngle": 0, "nodeCounts": [0, 0, 2]},
                            {"id": targetGenome, "resistance": False, "frontAngle": 0, "nodeCounts": []}])
    for i in range(count):
        actor = copy.deepcopy(template)
        actor.update(id=i + 1, position=[20 + i % 8 * 0.02, 20 + i // 8 * 0.02], injector={"geneIndex": i % 3})
        initial["objects"].append(actor)
    target = copy.deepcopy(template)
    target.update(id=count + 1, color=1, position=[22, 20], reservedEnergy=17,
                  constructor={"geneIndex": 0, "offspring": 9, "lastChild": None})
    target["cell"]["creatureId"] = targetId
    target["neural"]["signals"] = [0] * 8
    initial["objects"].append(target)
    allocated = 0
    owner = None
    for step in (1, 7):
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=step, timestep=step)
        currentSuccess = successful if step == 1 or not resistant else 0
        currentIndices = set(successfulIndices) if currentSuccess else set()
        if currentSuccess:
            owner = count + 6 + allocated + winner
            allocated += currentSuccess
        for i, actor in enumerate(snapshot["objects"][:-1]):
            totalSuccess = int(i in successfulIndices) * (1 if resistant or step == 1 else 2)
            actor["usableEnergy"] = 100 - totalSuccess * cost
            actor["neural"]["signals"][1] = int(i in currentIndices)
        snapshot["externalEnergy"] = 7 + allocated * cost
        snapshot["creatures"][0]["headUpdateId"] = 1
        clone = copy.deepcopy(snapshot["creatures"][0])
        clone.update(id=owner, ancestorId=sourceId, generation=8, mutationState=0, numCells=1)
        snapshot["creatures"] = [snapshot["creatures"][0], clone]
        snapshot["genomes"] = snapshot["genomes"][:1]
        snapshot["objects"][-1]["cell"]["creatureId"] = owner
        snapshot["objects"][-1]["constructor"] = {"geneIndex": successfulIndices[winner] % 3, "offspring": 1, "lastChild": None}
        case["snapshots"].append(snapshot)
    return result


def attackerFixture(name, cost, radius, strength):
    result = neuralCapture()
    case = result["cases"][0]
    case.update(name=name, deterministic=False, timestepSize=0.1, sources=[], particleSplitEnergy=[1e6] * 10,
                transformation={"enabled": False}, radiation={"type1Strength": [0] * 10, "type2Strength": [0] * 10,
                "velocityMultiplier": 1, "velocityPerturbation": 0.5})
    case["cellFunctions"] = {"interval": 6, "conversionRates": [0] * 10, "attacker": {
        "radii": [radius] * 10, "costs": [cost] * 10, "strength": strength, "sizeProtection": 0,
        "lineageProtection": [0] * 10, "foodChain": [[1] * 10 for _ in range(10)], "defenderStrength": [0.5] * 10}}
    actor = case["snapshots"][0]["objects"][0]
    actor.update(type=3, energy=0, usableEnergy=100, connections=[], velocity=[0, 0], attacker={"mode": 0, "colors": 1023})
    actor["cell"].update(state=0, activationTime=0)
    actor["neural"].update(signals=[1, 0, 0, 0, 0, 0, 0, 0], event=0, eventCounter=0, eventPosition=[0, 0])
    return result, case, actor


def attackCostCapture(name="attacker_cost_cohort", offset=0):
    moving, routed, factor, limit = COST_PROFILES[name]
    result, case, template = attackerFixture(name, 5, 0, 0.05)
    case["worldSize"] = [1024, 512]
    case["budget"] = {"initialEnergy": 7, "backflowLimit": limit, "backflowFactors": [factor] * 10, "sourceInflowRates": [0] * 10}
    if routed:
        case["sources"] = [{"position": [512, 256], "velocity": [0, 0], "shape": 1, "rect": [0, 0],
                            "angleEnabled": True, "angle": 90, "strength": 1, "expectedActive": True}]
    first = case["snapshots"][0]
    first.update(objects=[], energies=[], externalEnergy=7, sourcePositions=[[512, 256]] if routed else [])
    for i in range(512):
        obj = copy.deepcopy(template)
        obj.update(id=i + 1, color=i % 10, position=[16 + i % 32 * 32, 16 + i // 32 * 32], velocity=[0.4, -0.3] if moving else [0, 0])
        first["objects"].append(obj)
    final = copy.deepcopy(first)
    final.update(step=1, timestep=1)
    accepted = min(512, int((limit - 7) / (5 * factor))) if factor else 0
    final["externalEnergy"] = 7 + accepted * 5 * factor
    for i, obj in enumerate(final["objects"]):
        obj["usableEnergy"] = 95
        obj["position"] = [obj["position"][axis] + obj["velocity"][axis] * 0.1 for axis in range(2)]
        if factor == 1 and i < accepted:
            continue
        cohortSize = 512 - accepted if factor == 1 else 512
        rank = (i + offset) % cohortSize
        perturbation = [((rank + 0.5) / cohortSize - 0.5) * 0.5, (((rank * 173) % cohortSize + 0.5) / cohortSize - 0.5) * 0.5]
        velocity = [obj["velocity"][axis] + perturbation[axis] for axis in range(2)]
        speed = math.hypot(*velocity)
        position = [obj["position"][axis] + velocity[axis] / speed * 1.5 - velocity[axis] for axis in range(2)]
        if routed:
            position, velocity = [512, 256], [0.5 + (rank + 0.5) / 1024, 0]
        final["energies"].append({"id": 513 + len(final["energies"]), "color": obj["color"], "energy": 5 * (1 - factor) if i < accepted else 5,
                                  "position": position, "velocity": velocity})
    case["snapshots"].append(final)
    return result


def concurrentAttackCapture(creature=False, reverse=False):
    from attacker_reference_validation import float32
    result, case, template = attackerFixture("attacker_concurrent_creature" if creature else "attacker_concurrent_free", 0, 3.5, 0.0001)
    first = case["snapshots"][0]
    first.update(objects=[], energies=[])
    for i in range(257):
        obj = copy.deepcopy(template)
        obj.update(id=i + 1, position=[20 + i % 8 * 0.02, 20 + i // 8 * 0.02], attacker={"mode": 1} if creature else {"mode": 0, "colors": 1023})
        first["objects"].append(obj)
    target = copy.deepcopy(template)
    target.pop("attacker")
    target.update(id=259 if creature else 258, type=3 if creature else 2, color=1, position=[22, 20], energy=0 if creature else 10000,
                  usableEnergy=10000 if creature else 0)
    target["cell"]["creatureId"] = 6
    if creature:
        sensor = copy.deepcopy(template)
        sensor.pop("attacker")
        sensor.update(id=258, position=[19, 20], sensor={"mode": 3, "tagForAttackers": True, "lastMatch": None})
        first["objects"].append(sensor)
    first["objects"].append(target)
    final = copy.deepcopy(first)
    final.update(step=1, timestep=1)
    remaining = 10000
    order = list(range(257))
    if reverse:
        order.reverse()
    for i in order:
        gain = float32(remaining * float32(float32(0.0001) * 6))
        remaining = float32(remaining - gain)
        actor = final["objects"][i]
        actor["energy"] = gain
        actor["neural"]["signals"][2] = gain / 10
        actor["neural"].update(event=1, eventCounter=6)
    final["objects"][-1]["usableEnergy" if creature else "energy"] = remaining
    if creature:
        final["objects"][-1]["neural"].update(event=2, eventCounter=10, eventPosition=final["objects"][order[-1]]["position"][:])
    case["snapshots"].append(final)
    return result


def muscleCapture(mode):
    result = neuralCapture()
    result["cases"][0]["name"] = "muscle_validator_fixture"
    state = {"mode": mode, "lastMovement": [0.125, -0.25]}
    if mode < 5:
        state.update(maxDeviation=0.4, ratio=0.6, initial=120.0 if mode < 3 else 1.25)
    if mode in (0, 3):
        state["forward"] = False
    if mode in (1, 4):
        state["lastDelta"] = -0.025
    if mode in (3, 4):
        state["lastActualDistance"] = 1.3
    result["cases"][0]["snapshots"][0]["objects"][0]["muscle"] = state
    return result


def neuralCapture():
    result = biologyCapture()
    result["cases"][0]["snapshots"][0]["objects"][0]["neural"] = {
        "signals": [0.25] * 8, "memory": [0.5] * 4, "highlight": 32, "event": 2, "eventCounter": 1, "eventPosition": [127.0, 2.0]}
    return result


def digestorCapture():
    result = biologyCapture()
    fixture = result["cases"][0]
    fixture["name"] = "digestor_color_conversion"
    fixture["cellFunctions"] = {"interval": 6, "conversionRates": [0.1] * 10, "digestors": [{"id": 1, "conductivity": 0.5}]}
    initial = fixture["snapshots"][0]
    obj = initial["objects"][0]
    obj.update(type=3, energy=1.0, usableEnergy=100.0, connections=[])
    obj["cell"].update(state=0, activationTime=0)
    for step, raw, usable in ((1, 0.7, 100.3), (6, 0.7, 100.3), (7, 0.4, 100.6)):
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=step, timestep=step)
        snapshot["objects"][0].update(energy=raw, usableEnergy=usable)
        fixture["snapshots"].append(snapshot)
    return result


def cellEnergyCapture():
    result = capture()
    fixture = result["cases"][0]
    fixture["name"] = "cell_energy_usable"
    initial = fixture["snapshots"][0]
    first = initial["objects"][0]
    first.update(type=3, energy=10.0, usableEnergy=200.0)
    first["connections"] = [{"target": 2, "distance": 1.0, "angle": 360.0}]
    second = copy.deepcopy(first)
    second.update(id=2, usableEnergy=0.0)
    second["connections"][0]["target"] = 1
    initial["objects"].append(second)
    final = copy.deepcopy(initial)
    final.update(step=1, timestep=1)
    final["objects"][0]["usableEnergy"] = 198.0
    final["objects"][1]["usableEnergy"] = 2.0
    fixture["snapshots"].append(final)
    return result


def concurrentDetonatorCapture(profile="uniform", seed=13, forceMiss=False, forceZero=False):
    generator = random.Random(seed)
    probability = [struct.unpack("f", struct.pack("f", color / 9))[0] for color in range(10)] if profile == "colors" else [0.5 if profile == "static" else 0.25] * 10
    timestep = struct.unpack("f", struct.pack("f", 0.01))[0]
    rounded = lambda value: struct.unpack("f", struct.pack("f", value))[0]
    objects = []
    decisions = []
    for group in range(512):
        x, y = 12.0 + 24 * (group % 32), 12.0 + 24 * (group // 32)
        static = profile == "static" and group % 2 != 0
        hit = not static and not forceMiss and generator.random() < probability[group % 10]
        hit = hit or (forceZero and group == 0)
        decisions.append(generator.randrange(2) if hit else None)
        for role in range(2):
            obj = {"id": 2 * group + role + 1, "type": 3, "color": (group + 5 * role) % 10,
                   "static": static and role == 1, "stiffness": 0.0, "energy": 0.0, "usableEnergy": 100.0,
                   "age": 0, "position": [x + role, y], "velocity": [0.0, 0.0], "connections": [],
                   "cell": {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                            "headCell": False, "creatureId": 1026, "frontAngle": 0.0},
                   "detonator": {"state": 1 if role == 0 else 0, "countdown": 0 if role == 0 else 60},
                   "neural": {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                              "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}}
            objects.append(obj)
    snapshots = []
    for step in range(14):
        if step:
            for obj in objects:
                if not obj["static"]:
                    obj["age"] += 1
                    obj["position"][0] = rounded(obj["position"][0] + rounded(obj["velocity"][0] * timestep))
                obj["cell"]["lastUpdate"] += 1
                if (step - 1) % 6 == 0 and obj["neural"]["eventCounter"]:
                    obj["neural"]["eventCounter"] -= 1
            for group, decision in enumerate(decisions):
                source, target = objects[2 * group:2 * group + 2]
                if step == 1:
                    source["detonator"] = {"state": 2, "countdown": 0}
                    source["neural"].update(event=3, eventCounter=30)
                    if not target["static"]:
                        target["velocity"][0] = 4.0
                    if decision is not None:
                        target["detonator"] = {"state": 1, "countdown": decision}
                if decision is not None and step == (7 if decision == 0 else 13):
                    target["detonator"] = {"state": 2, "countdown": 0}
                    target["neural"].update(event=3, eventCounter=30)
                    source["velocity"][0] = rounded(-4.0 / rounded(target["position"][0] - source["position"][0]))
                elif decision == 1 and step == 7:
                    target["detonator"]["countdown"] = 0
        if step not in (0, 1, 7, 13):
            continue
        snapshots.append({"step": step, "timestep": step, "objects": copy.deepcopy(objects), "energies": [],
                          "externalEnergy": 0.0, "sourcePositions": [], "creatures": [{"id": 1026, "genomeId": 1025,
                          "headUpdateId": int(step > 0), "lineageId": 7, "numCells": 1024, "ancestorId": None}]})
    return {"schemaVersion": 1, "cases": [{"name": f"detonator_concurrent_chain_{profile}", "deterministic": False,
            "worldSize": [1024, 1024], "timestepSize": timestep, "sources": [],
            "cellFunctions": {"detonator": {"radii": [2.0] * 10, "chainProbabilities": probability}}, "snapshots": snapshots}]}


def overlappingDetonatorCapture(partial=False):
    objects = []
    for group in range(256):
        x, y = 12.0 + 24 * (group % 32), 12.0 + 24 * (group // 32)
        for role in range(5):
            free = role == 4
            obj = {"id": 5 * group + role + 1, "type": 2 if free else 3, "color": 0, "static": False,
                   "stiffness": 0.0, "energy": 100.0 if free else 0.0, "usableEnergy": 0.0 if free else 100.0,
                   "age": 0, "position": [x, y] if free else [x + (-2 if role % 2 == 0 else 2), y + (-2 if role < 2 else 2)],
                   "velocity": [0.0, 0.0], "connections": []}
            if not free:
                obj["cell"] = {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                               "headCell": False, "creatureId": 1282, "frontAngle": 0.0}
                obj["detonator"] = {"state": 1, "countdown": 0}
                obj["neural"] = {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                                 "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}
            objects.append(obj)
    snapshots = []
    for step in (0, 1):
        frame = copy.deepcopy(objects)
        if step:
            for obj in frame:
                obj["age"] = 1
                if obj["type"] == 3:
                    obj["cell"]["lastUpdate"] = 1
                    obj["detonator"] = {"state": 2, "countdown": 0}
                    obj["neural"].update(event=3, eventCounter=30)
                elif partial:
                    obj["velocity"] = [1.5, -1.5]
        snapshots.append({"step": step, "timestep": step, "objects": frame, "energies": [], "externalEnergy": 0.0,
                          "sourcePositions": [], "creatures": [{"id": 1282, "genomeId": 1281, "headUpdateId": step,
                          "lineageId": 7, "numCells": 1024, "ancestorId": None}]})
    return {"schemaVersion": 1, "cases": [{"name": "detonator_concurrent_overlap", "deterministic": False,
            "worldSize": [1024, 1024], "timestepSize": struct.unpack("f", struct.pack("f", 0.1))[0], "sources": [],
            "cellFunctions": {"detonator": {"radii": [3.0] * 10, "chainProbabilities": [0.0] * 10}}, "snapshots": snapshots}]}


def detonatorCapture():
    result = biologyCapture()
    fixture = result["cases"][0]
    fixture.update(name="detonator_activation", timestepSize=0.1,
                   cellFunctions={"detonator": {"radii": [4.0] * 10, "chainProbabilities": [0.0] * 10}})
    initial = fixture["snapshots"][0]
    obj = initial["objects"][0]
    obj.update(type=3, age=0, energy=0.0, usableEnergy=100.0, velocity=[0.0, 0.0], connections=[], detonator={"state": 0, "countdown": 2})
    obj["cell"].update(state=0, activationTime=0, lastUpdate=0, headUpdateId=0, headCell=False, frontAngle=0.0)
    obj["neural"] = {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                     "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}
    snapshots = []
    for step, state, countdown, event, counter in ((0, 0, 2, 0, 0), (1, 1, 1, 0, 0), (6, 1, 1, 0, 0),
                                                  (7, 1, 0, 0, 0), (12, 1, 0, 0, 0), (13, 2, 0, 3, 30), (19, 2, 0, 3, 29)):
        snapshot = copy.deepcopy(initial)
        snapshot.update(step=step, timestep=step)
        obj = snapshot["objects"][0]
        obj["age"] = step
        obj["cell"]["lastUpdate"] = step
        obj["detonator"] = {"state": state, "countdown": countdown}
        obj["neural"].update(event=event, eventCounter=counter)
        snapshots.append(snapshot)
    fixture["snapshots"] = snapshots
    return result


def stochasticDecayCapture(freeCell=False, profile="uniform", seed=13):
    probability = [struct.unpack("f", struct.pack("f", color / 9))[0] for color in range(10)] if profile == "colors" else [0.25] * 10
    layers = []
    if profile == "layer":
        probability = [0.5] * 10
        layers = [{"position": [128.0, 128.0], "velocity": [0.0, 0.0], "shape": 0, "radius": 300.0,
                   "rectangle": [0.0, 0.0], "fadeout": 0.0, "opacity": 0.5, "minimumEnabled": False,
                   "probabilityEnabled": True, "minimumEnergy": [0.0] * 10, "probabilities": [1.0] * 10}]
    decay = {"minimumEnergy": [101.0 if freeCell else 0.0] * 10,
             "probabilities": [0.0] * 10 if profile == "layer" else probability,
             "maxCellAge": [0] * 10, "maxFreeCellAge": [0] * 10, "layers": layers}
    budget = {"initialEnergy": 0.0, "backflowLimit": 1000000.0, "backflowFactors": [1.0 if profile == "recycled" else 0.0] * 10,
              "sourceInflowRates": [100.0] * 10}
    objects = []
    for i in range(1024):
        obj = {"id": i + 1, "type": 2 if freeCell else 3, "color": i % 10, "static": False, "stiffness": 0.0,
               "energy": 100.0 if freeCell else 0.0, "usableEnergy": 0.0 if freeCell else 100.0, "age": 0,
               "position": [20.0 + i % 32 * 6, 20.0 + i // 32 * 6], "velocity": [0.0, 0.0], "connections": []}
        if not freeCell:
            obj["cell"] = {"state": 3, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0,
                           "headCell": False, "creatureId": 1026, "frontAngle": 0.0}
            obj["neural"] = {"signals": [0.0] * 8, "memory": [0.0] * 4, "highlight": 0,
                             "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}
        objects.append(obj)
    generator = random.Random(seed)
    energies = []
    nextId = 1025 if freeCell else 1027
    snapshots = []
    for step in range(6):
        if step > 0:
            alive = []
            for obj in objects:
                if generator.random() < probability[obj["color"]]:
                    if profile != "recycled":
                        energies.append({"id": nextId, "color": obj["color"], "energy": 100.0,
                                         "position": copy.deepcopy(obj["position"]), "velocity": [0.0, 0.0]})
                        nextId += 1
                else:
                    obj["age"] = step
                    if not freeCell:
                        obj["cell"]["lastUpdate"] = step
                    alive.append(obj)
            objects = alive
        if step not in (0, 1, 2, 5):
            continue
        creatures = [] if freeCell or not objects else [{"id": 1026, "genomeId": 1025, "headUpdateId": int(step > 0),
                     "lineageId": 7, "numCells": len(objects), "ancestorId": None}]
        snapshots.append({"step": step, "timestep": step, "objects": copy.deepcopy(objects), "creatures": creatures,
                          "energies": copy.deepcopy(energies), "externalEnergy": (1024 - len(objects)) * 100.0 if profile == "recycled" else 0.0})
    return {"schemaVersion": 1, "cases": [{"name": f"decay_stochastic_{'free' if freeCell else 'cell'}_{profile}",
            "deterministic": False, "worldSize": [256, 256], "timestepSize": struct.unpack("f", struct.pack("f", 0.1))[0],
            "cellFunctions": {"decay": decay}, "budget": budget, "sources": [], "snapshots": snapshots}]}


def cellDecayCapture():
    result = objectRemovalCapture()
    fixture = result["cases"][0]
    fixture["name"] = "decay_cell_low_energy"
    fixture["cellFunctions"] = {"decay": {"minimumEnergy": [50.0] * 10, "probabilities": [1.0] * 10,
                                           "maxCellAge": [0] * 10, "maxFreeCellAge": [0] * 10, "layers": []}}
    initial = fixture["snapshots"][0]
    obj = initial["objects"][0]
    obj.pop("void")
    obj.update(age=0, energy=0.0, usableEnergy=49.0, reservedEnergy=0.0, velocity=[0.0, 0.0])
    marked = copy.deepcopy(initial)
    marked.update(step=1, timestep=1)
    marked["objects"][0]["age"] = 1
    marked["objects"][0]["cell"]["state"] = 3
    removed = copy.deepcopy(fixture["snapshots"][1])
    removed.update(step=2, timestep=2)
    removed["energies"][0].update(energy=49.0, position=copy.deepcopy(obj["position"]), velocity=[0.0, 0.0])
    final = copy.deepcopy(removed)
    final.update(step=7, timestep=7)
    fixture["snapshots"] = [initial, marked, removed, final]
    return result


def objectRemovalCapture():
    result = biologyCapture()
    fixture = result["cases"][0]
    fixture.update(name="void_isolated", timestepSize=0.1)
    initial = fixture["snapshots"][0]
    initial.update(energies=[], externalEnergy=0.0)
    initial["creatures"][0]["numCells"] = 1
    obj = initial["objects"][0]
    obj.update(type=3, energy=5.0, usableEnergy=10.0, reservedEnergy=7.0, connections=[], void=True)
    obj["cell"].update(state=0, activationTime=0, headCell=False, lastUpdate=0)
    final = copy.deepcopy(initial)
    final.update(step=1, timestep=1, objects=[], creatures=[], energies=[{
        "id": 5, "color": 0, "energy": 22.0, "position": [1.1, 2.0], "velocity": [1.0, 0.0]}])
    fixture["snapshots"].append(final)
    return result


def constructorPreparationCapture(cohort=False):
    result = reconnectorCapture()
    fixture = result["cases"][0]
    fixture["name"] = "constructor_preparation_basic"
    fixture["cellFunctions"] = {"interval": 6, "constructor": {"normalEnergy": [100] * 10, "inflowRates": [5] * 10,
        "thresholds": [0] * 10, "onlyFirst": [False] * 10, "genomes": [{"id": 3, "genes": [[None]]}]}}
    for snapshot in fixture["snapshots"]:
        step = snapshot["step"]
        grants = (step + 5) // 6
        snapshot["objects"] = snapshot["objects"][:1]
        obj = snapshot["objects"][0]
        obj.pop("reconnector")
        obj["connections"] = []
        obj["neural"]["signals"][2] = 0
        obj["constructor"] = {"geneIndex": 0, "offspring": 0, "lastChild": None}
        obj["construction"] = {"autoInterval": 0, "angle": 0, "energyMode": 0, "separation": False, "branches": 1, "concatenations": 1}
        obj["reservedEnergy"] = 5.0 * grants
        snapshot["externalEnergy"] = 500.0 - 5.0 * grants
        snapshot["genomes"] = [{"id": 3, "nodeCounts": [1]}]
    if cohort:
        fixture["name"] = "constructor_preparation_cohort_finite"
        fixture["cellFunctions"]["constructor"]["inflowRates"] = list(range(1, 11))
        fixture["cellFunctions"]["constructor"]["genomes"][0]["id"] = 513
        for snapshot in fixture["snapshots"]:
            prototype = snapshot["objects"][0]
            snapshot["objects"] = []
            snapshot["externalEnergy"] = 1000.0 if snapshot["step"] == 0 else 0.0
            snapshot["creatures"] = [{"id": 514, "genomeId": 513, "headUpdateId": 0, "numCells": 512}]
            snapshot["genomes"] = [{"id": 513, "nodeCounts": [1]}]
            for index in range(512):
                obj = copy.deepcopy(prototype)
                obj["id"] = index + 1
                obj["color"] = index % 10
                obj["cell"]["creatureId"] = 514
                obj["reservedEnergy"] = struct.unpack("f", struct.pack("f", (index % 10 + 1) * 1000.0 / 2808))[0] if snapshot["step"] else 0.0
                snapshot["objects"].append(obj)
    return result


def reconnectorCapture():
    actor = {"id": 1, "type": 3, "color": 0, "static": False, "energy": 0.0, "usableEnergy": 100.0,
             "position": [20.0, 40.0], "velocity": [0.0, 0.0], "connections": [], "reconnector": {"mode": 0},
             "cell": {"state": 0, "activationTime": 0, "lastUpdate": 0, "headUpdateId": 0, "headCell": False,
                      "creatureId": 4, "frontAngle": 0.0},
             "neural": {"signals": [1, 0, 0, 0, 0, 0, 0, 0], "memory": [0.0] * 4,
                        "highlight": 0, "event": 0, "eventCounter": 0, "eventPosition": [0.0, 0.0]}}
    target = {"id": 2, "type": 0, "color": 0, "static": True, "energy": 0.0, "usableEnergy": 0.0,
              "position": [22.0, 40.0], "velocity": [0.0, 0.0], "connections": []}
    snapshots = []
    for step in (0, 1, 7, 13):
        objects = copy.deepcopy([actor, target])
        if step:
            for obj, targetId in zip(objects, (2, 1)):
                obj["connections"] = [{"target": targetId, "distance": 2.0, "angle": 360.0}]
            objects[0]["neural"]["signals"][2] = int(step == 1)
        snapshots.append({"step": step, "timestep": step, "objects": objects, "energies": [],
                          "creatures": [{"id": 4, "genomeId": 3, "headUpdateId": 0, "numCells": 1}]})
    return {"schemaVersion": 1, "cases": [{"name": "reconnector_static_target", "deterministic": True,
            "worldSize": [128, 128], "timestepSize": 0.1,
            "cellFunctions": {"interval": 6, "reconnector": {"radii": [5.0] * 10, "blockerRadii": [2.0] * 10}},
            "snapshots": snapshots}]}


def biologyCapture():
    result = capture()
    snapshot = result["cases"][0]["snapshots"][0]
    snapshot["objects"][0]["cell"] = {"state": 1, "activationTime": 3, "lastUpdate": 199,
                                      "headUpdateId": 5, "headCell": True, "creatureId": 4, "frontAngle": 30.0}
    snapshot["creatures"] = [{"id": 4, "genomeId": 3, "headUpdateId": 6}]
    return result


def agingCapture(layers=False):
    rules = [{"duration": 0x7fffffff, "targetColor": 0} for _ in range(10)]
    rules[0] = {"duration": 2, "targetColor": 1}
    rules[1] = {"duration": 1, "targetColor": 2}
    regions = []
    if layers:
        for opacity, target in ((0.5, 3), (1.0, 4)):
            layerRules = copy.deepcopy(rules)
            layerRules[0] = {"duration": 1, "targetColor": target}
            regions.append({"position": [40.0, 40.0], "velocity": [0.0, 0.0], "shape": 0, "rect": [10.0, 10.0],
                            "radius": 5.0, "fadeout": 0.0, "opacity": opacity, "enabled": True, "rules": layerRules})
    states = ((0, 0, 0), (1, 0, 1), (2, 4, 0), (3, 4, 1), (4, 4, 2)) if layers else (
        (0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 1, 0), (4, 1, 1), (5, 2, 0), (6, 2, 1))
    snapshots = []
    for step, color, age in states:
        obj = {"id": 1, "type": 2, "color": color, "static": False, "stiffness": 0.0,
               "energy": 1000.0, "usableEnergy": 0.0, "age": age, "position": [40.0, 40.0], "velocity": [0.0, 0.0], "connections": []}
        snapshots.append({"step": step, "timestep": step, "objects": [obj], "energies": []})
    return {"schemaVersion": 1, "cases": [{"name": "aging_first_layer" if layers else "aging_base_rules", "deterministic": True,
            "worldSize": [128, 128], "timestepSize": 1.0, "aging": {"enabled": True, "rules": rules, "layers": regions}, "snapshots": snapshots}]}


def transformationCapture(partial=False, disabled=False, objectBase=10000, reverseStiffness=False):
    initial = [{"id": 1001 + i, "color": i % 10, "energy": 100.0,
                "position": [4.0 + (i % 32) * 8, 4.0 + (i // 32) * 8], "velocity": [0.2, 0.1]} for i in range(512)]
    thresholds = [101.0 if partial and color % 2 else 100.0 for color in range(10)]
    snapshots = [{"step": 0, "timestep": 0, "objects": [], "energies": copy.deepcopy(initial)}]
    for step in (1, 5):
        objects = []
        energies = []
        factor = 0.98 ** (step - 1)
        distanceFactor = 1 + (1 - factor) / 0.02
        for i, energy in enumerate(initial):
            if disabled or energy["energy"] < thresholds[energy["color"]]:
                particle = copy.deepcopy(energy)
                particle["position"] = [energy["position"][axis] + energy["velocity"][axis] * step * 0.1 for axis in range(2)]
                energies.append(particle)
                continue
            stiffness = (i + 0.5) / 512
            objects.append({"id": objectBase + i, "type": 2, "color": energy["color"], "static": False,
                            "energy": energy["energy"], "usableEnergy": 0.0, "age": step - 1,
                            "stiffness": 1 - stiffness if reverseStiffness else stiffness,
                            "position": [energy["position"][axis] + energy["velocity"][axis] * 0.1 * distanceFactor for axis in range(2)],
                            "velocity": [value * factor for value in energy["velocity"]], "connections": []})
        snapshots.append({"step": step, "timestep": step, "objects": objects, "energies": energies})
    return {"schemaVersion": 1, "cases": [{"name": "transformation_free_cohort", "deterministic": False, "worldSize": [256, 256],
            "timestepSize": 0.1, "transformation": {"enabled": not disabled, "thresholds": thresholds, "friction": 0.02}, "snapshots": snapshots}]}


def inflowCapture(unlimited=False, starved=False):
    result = sourceCapture()
    fixture = result["cases"][0]
    fixture["name"] = "inflow_finite_cohort"
    pool = float.fromhex("0x1.fffffep+127") if unlimited else (7.5 if starved else 10000.0)
    fixture["budget"] = {"initialEnergy": pool, "backflowLimit": float.fromhex("0x1.fffffep+127"),
                         "backflowFactors": [0.0] * 10, "sourceInflowRates": [5120.0] + [0.0] * 9}
    for snapshot in fixture["snapshots"]:
        snapshot["objects"] = []
    first, last = fixture["snapshots"]
    first["externalEnergy"] = pool
    last["externalEnergy"] = pool if unlimited else max(0.0, pool - 5120.0)
    if starved:
        last["energies"] = last["energies"][:1]
    for photon in last["energies"]:
        photon["energy"] = 7.5 if starved else 10.0
    return result


def backflowCapture(factor=0.25, limit=1e30, rotation=0.0, photonBase=2000, reverse=False):
    result = radiationCapture(rotation, photonBase)
    fixture = result["cases"][0]
    fixture["name"] = "backflow_color_cohort"
    fixture["snapshots"] = fixture["snapshots"][:2]
    fixture["budget"] = {"initialEnergy": 7.0, "backflowLimit": limit, "backflowFactors": [factor] * 10}
    initial, final = fixture["snapshots"]
    initial["externalEnergy"] = 7.0
    pool = 7.0
    photons = list(reversed(final["energies"])) if reverse else final["energies"]
    for photon in photons:
        credit = photon["energy"] * factor
        if pool + credit <= limit:
            pool += credit
            photon["energy"] *= 1 - factor
    final["energies"] = [photon for photon in photons if photon["energy"] > 1e-4]
    final["externalEnergy"] = pool
    return result


def sourceCapture(weighted=False, normalized=False):
    result = radiationCapture()
    fixture = result["cases"][0]
    fixture["name"] = "source_weighted_fallback_cohort" if weighted else "source_fixed_angle_cohort"
    fixture["radiation"]["probability"] = 1.0
    fixture["snapshots"] = fixture["snapshots"][:2]
    first = {"position": [384.0, 128.0], "velocity": [0.0, 0.0], "shape": 1, "rect": [8.0, 16.0], "radius": 1.0,
             "angleEnabled": True, "angle": 90.0, "strength": 0.2 if weighted else 1.0, "expectedActive": True}
    second = {"position": [384.0, 256.0], "velocity": [0.0, 0.0], "shape": 0, "rect": [4.0, 4.0], "radius": 2.0,
              "angleEnabled": False, "angle": 0.0, "strength": 0.3, "expectedActive": True}
    fixture["sources"] = [first, second] if weighted else [first]
    for snapshot in fixture["snapshots"]:
        snapshot["sourcePositions"] = [copy.deepcopy(source["position"]) for source in fixture["sources"]]
    initial = fixture["snapshots"][0]["objects"]
    final = fixture["snapshots"][1]
    final["objects"] = copy.deepcopy(initial)
    final["energies"] = []
    counts = (205, 307, 0) if normalized else (102, 154, 256)
    if not weighted:
        counts = (512, 0, 0)
    for i, obj in enumerate(final["objects"]):
        obj["energy"] = 999.0
        obj["age"] = 2
        if i < counts[0]:
            local = i
            speed = 0.5 + (local + 0.5) / counts[0] * 0.5
            position = [384 + ((local % 16 + 0.5) / 16 - 0.5) * 8, 128 + ((local + 0.5) / counts[0] - 0.5) * 16]
            velocity = [speed, 0.0]
        elif i < counts[0] + counts[1]:
            local = i - counts[0]
            angle = local * math.pi * (3 - math.sqrt(5))
            direction = [math.cos(angle), math.sin(angle)]
            radius = 2 * math.sqrt((local + 0.5) / counts[1])
            speed = 0.5 + (local + 0.5) / counts[1] * 0.5
            position = [second["position"][axis] + radius * direction[axis] for axis in range(2)]
            velocity = [speed * value for value in direction]
        else:
            angle = i * math.pi * (3 - math.sqrt(5))
            direction = [math.cos(angle), math.sin(angle)]
            position = [obj["position"][axis] + direction[axis] for axis in range(2)]
            velocity = [0.5 * value for value in direction]
        final["energies"].append({"id": 2000 + i, "color": 0, "energy": 1.0, "position": position, "velocity": velocity})
    return result


def decayCapture(reverse=False):
    snapshots = []
    for step, removed in ((0, 0), (1, 51), (3, 125)):
        objects = []
        for i in range(256):
            deleted = (255 - i if reverse else i) < removed
            for owner, target in ((2 * i + 1, 2 * i + 2), (2 * i + 2, 2 * i + 1)):
                objects.append({"id": owner, "type": 0, "color": 0, "static": False,
                                "position": [1.0, 2.0], "velocity": [0.0, 0.0],
                                "connections": [] if deleted else [{"target": target, "distance": 1.0, "angle": 360.0}]})
        snapshots.append({"step": step, "timestep": step, "objects": objects})
    return {"schemaVersion": 1, "cases": [{"name": "force_decay_cohort", "deterministic": False,
            "worldSize": [128, 128], "snapshots": snapshots}]}


if __name__ == "__main__":
    unittest.main()
