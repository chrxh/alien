import copy
import math
import unittest

from test_genome_mutation_validation import fixture, final
from compare_physics_references import compare


def genome(capture, step=-1):
    return capture['cases'][0]['snapshots'][step]['genomes'][0]


def attribute(capture, kind, mode=None):
    data = genome(capture)
    return next(values[0] for graph, values in zip(data['graph'], data['modes'])
                if graph[0]['cellType'] == kind and (mode is None or values[0]['mode'] == mode))


class GenomeCellPropertyValidationTests(unittest.TestCase):
    def assertRejectedByBoth(self, capture):
        try:
            report = compare(capture, copy.deepcopy(capture))
        except ValueError:
            return
        self.assertFalse(report['passed'])

    def testNumericReportsRetainConditionalModelsAndCostBounds(self):
        capture = fixture('cell_properties_numeric_full')
        report = compare(capture, copy.deepcopy(capture))['cases'][0]['genomeMutation']['reference']
        self.assertEqual(10240, report['scalarDraws'])
        self.assertEqual(1024, report['memoryNodes'])
        self.assertGreater(len(report['numericSamples']), 30)
        self.assertLess(report['latentCostBounds'][0], report['latentCost'])
        self.assertGreater(report['latentCostBounds'][1], report['latentCost'])

    def testWrongInitialAttributeFails(self):
        capture = fixture('cell_properties_numeric_partial')
        genome(capture, 0)['modes'][1][0]['common'][0] = 499
        self.assertRejectedByBoth(capture)

    def testWrongPropertyRateFails(self):
        capture = fixture('cell_properties_enum_full')
        genome(capture, 0)['mutationRates'][2][2] = 0.5
        self.assertRejectedByBoth(capture)

    def testMissingAttributeTableFails(self):
        capture = fixture('cell_properties_numeric_partial')
        del genome(capture)['modes']
        self.assertRejectedByBoth(capture)

    def testWrongAttributeShapeFails(self):
        capture = fixture('cell_properties_enum_full')
        attribute(capture, 2)['common'].pop()
        self.assertRejectedByBoth(capture)

    def testChangedCellModeFails(self):
        capture = fixture('cell_properties_enum_full')
        attribute(capture, 3)['mode'] = 1
        self.assertRejectedByBoth(capture)

    def testChangedCellTypeFails(self):
        capture = fixture('cell_properties_enum_full')
        genome(capture)['graph'][1][0]['cellType'] = 1
        self.assertRejectedByBoth(capture)

    def testLostConstructorFails(self):
        capture = fixture('cell_properties_enum_full')
        genome(capture)['graph'][1][0]['constructor'] = None
        self.assertRejectedByBoth(capture)

    def testChangedNeuralDataFail(self):
        capture = fixture('cell_properties_enum_full')
        genome(capture)['genes'][1]['nodes'][0]['biases'][0] = 0.25
        self.assertRejectedByBoth(capture)

    def testChangedHomogeneousFlagFails(self):
        capture = fixture('cell_properties_enum_full')
        genome(capture)['geometry'][1]['homogeneous'] = True
        self.assertRejectedByBoth(capture)

    def testNumericChangeDuringEnumMutationFails(self):
        capture = fixture('cell_properties_enum_full')
        attribute(capture, 3)['parameters'][0] = 99
        self.assertRejectedByBoth(capture)

    def testOmittedBooleanToggleFails(self):
        capture = fixture('cell_properties_enum_full')
        attribute(capture, 3)['common'][0] = True
        self.assertRejectedByBoth(capture)

    def testBitsOutsideMaskFail(self):
        capture = fixture('cell_properties_enum_bits')
        attribute(capture, 4, 0)['parameters'][0] |= 1024
        self.assertRejectedByBoth(capture)

    def testTwoPassCostCannotBeHalved(self):
        capture = fixture('cell_properties_enum_double')
        for creature in final(capture)['creatures']:
            creature['mutations'] = 3 + (creature['mutations'] - 3) / 2
            creature['lineageMutations'] = 0.125 + (creature['lineageMutations'] - 0.125) / 2
        self.assertRejectedByBoth(capture)

    def testPerBitCostDoesNotReplacePerMaskCost(self):
        capture = fixture('cell_properties_enum_full')
        for creature in final(capture)['creatures']:
            creature['mutations'] += 1
            creature['lineageMutations'] += 1
        self.assertRejectedByBoth(capture)

    def testCorrelatedMaskBitsFailDespiteCorrectMarginals(self):
        capture = fixture('cell_properties_enum_bits')
        before = genome(capture, 0)
        after = genome(capture)
        for i, (graph, old, new) in enumerate(zip(before['graph'], before['modes'], after['modes'])):
            if graph[0]['cellType'] == 11:
                shift = i % 16
                mask = ((255 << shift) | (255 >> (16 - shift))) & 65535
                new[0]['common'][0] = old[0]['common'][0] ^ mask
        report = compare(capture, copy.deepcopy(capture))
        self.assertFalse(report['passed'])
        self.assertTrue(any('maskFlips' in item for item in report['cases'][0]['failures']))

    def testOmittedNumericFieldFailsItsDistribution(self):
        capture = fixture('cell_properties_numeric_full')
        for graph, state in zip(genome(capture)['graph'], genome(capture)['modes']):
            if graph[0]['cellType'] == 1:
                state[0]['common'][0] = 500
        self.assertRejectedByBoth(capture)

    def testNumericMutationCannotChangeFlags(self):
        capture = fixture('cell_properties_numeric_full')
        attribute(capture, 2)['common'][0] = True
        self.assertRejectedByBoth(capture)

    def testUnorderedGeneratorBoundsFail(self):
        capture = fixture('cell_properties_numeric_full')
        attribute(capture, 3)['common'][1:3] = [1.5, -1.5]
        self.assertRejectedByBoth(capture)

    def testInjectorPayloadMustMatchItsGraph(self):
        capture = fixture('cell_properties_numeric_full')
        node = next(values[0] for values in genome(capture)['graph'] if values[0]['cellType'] == 5)
        node['injector'] = -1
        self.assertRejectedByBoth(capture)

    def testOmittedSecondNumericPassFails(self):
        capture = fixture('cell_properties_numeric_second')
        genome(capture)['modes'] = copy.deepcopy(genome(capture, 0)['modes'])
        for creature in final(capture)['creatures']:
            creature['mutations'] = 3
            creature['lineageMutations'] = 0.125
        self.assertRejectedByBoth(capture)

    def testPartialNumericCostIsReconstructedFromActualChanges(self):
        capture = fixture('cell_properties_numeric_partial')
        for creature in final(capture)['creatures']:
            creature['mutations'] += 0.01
            creature['lineageMutations'] += 0.01
        self.assertRejectedByBoth(capture)

    def testMemoryCannotExceedCapacity(self):
        capture = fixture('cell_properties_memory_clamp')
        node = next(values[0] for values in genome(capture)['graph'] if values[0]['cellType'] == 11)
        node['memory'] = [[0] * 8 for _ in range(33)]
        self.assertRejectedByBoth(capture)

    def testMemoryEntryMustHaveEightChannels(self):
        capture = fixture('cell_properties_memory')
        node = next(values[0] for values in genome(capture)['graph'] if values[0]['memory'])
        node['memory'][0].pop()
        self.assertRejectedByBoth(capture)

    def testNonfiniteMemoryFails(self):
        capture = fixture('cell_properties_memory')
        node = next(values[0] for values in genome(capture)['graph'] if values[0]['memory'])
        node['memory'][0][0] = math.inf
        self.assertRejectedByBoth(capture)

    def testNewMemoryEntriesMustBePerturbed(self):
        capture = fixture('cell_properties_memory')
        for values in genome(capture)['graph']:
            if values[0]['memory']:
                for entry in values[0]['memory'][1:]:
                    entry[:] = [0] * 8
        self.assertRejectedByBoth(capture)

    def testMissingNumericMutationCostFails(self):
        capture = fixture('cell_properties_memory_clamp')
        for creature in final(capture)['creatures']:
            creature['mutations'] = 3
            creature['lineageMutations'] = 0.125
        self.assertRejectedByBoth(capture)

    def testMemoryReadOnlyCannotChangeDuringNumericMutation(self):
        capture = fixture('cell_properties_memory')
        attribute(capture, 11, 2)['parameters'][0] = True
        self.assertRejectedByBoth(capture)
