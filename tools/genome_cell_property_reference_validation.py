"""Independent property-only mutation profiles, distributions, and cost checks."""

import copy
import math

from genome_cell_mode_reference_validation import profiles, scalar, modeState, sameState, MEMORY_VALUES
from genome_cell_type_reference_validation import checkCreature
from genome_morph_reference_validation import DEFAULT_TRANSITIONS, confidence, validateInitialGenome
from genome_void_reference_validation import rawNode

PROPERTY_SUFFIXES = ('enum_full', 'enum_double', 'enum_partial', 'enum_bits', 'numeric_full', 'numeric_partial', 'numeric_second', 'memory', 'memory_clamp')
CELL_PROPERTY_CASES = {'constructor_genome_cell_properties_' + suffix for suffix in PROPERTY_SUFFIXES}


def sourceProfiles(suffix):
    values = profiles()[1:]
    if suffix in ('numeric_partial', 'numeric_second'):
        values = [(1, modeState(None, [500]))]
        count = 2048
    elif suffix.startswith('memory'):
        values = [(kind, state) for kind, state in values if kind == 11]
        count = 512
    else:
        count = 256 if suffix == 'numeric_full' else 128
        if suffix == 'numeric_full':
            values[1] = (1, modeState(None, [500]))
    return [(13, modeState(None))] + [(kind, state) for kind, state in values for _ in range(count)]


def enumFields(kind, state):
    mode = state['mode']
    fields = []
    if kind == 2:
        fields = [('common', 0, 'bool', 0), ('common', 1, 'bool', 0)]
        if mode == 2:
            fields.append(('parameters', 1, 'mask', 1023))
        if mode == 3:
            fields.extend((('parameters', 2, 'mask', 1023), ('parameters', 3, 'enum', 3)))
    elif kind == 3:
        fields = [('common', 0, 'bool', 0)]
    elif kind == 4 and mode == 0:
        fields = [('parameters', 0, 'mask', 1023)]
    elif kind == 8:
        if mode == 1:
            fields = [('parameters', 0, 'mask', 1023)]
        if mode == 2:
            fields = [('parameters', 2, 'mask', 1023), ('parameters', 3, 'enum', 3)]
    elif kind == 11:
        fields = [('common', 0, 'mask', 65535)]
        if mode in (1, 2):
            fields.append(('parameters', 0, 'bool', 0))
    elif kind == 12:
        fields = [('parameters', 1, 'bool', 0)] if mode == 0 else [('parameters', 0, 'mask', 1023), ('parameters', 1, 'enum', 3)]
    return fields


def cdf(value):
    return math.erfc(-value / math.sqrt(2)) / 2


def intervalStatistic(values, failures, label):
    if not values:
        return None
    lower = sorted(value[0] for value in values)
    upper = sorted(value[1] for value in values)
    n = len(values)
    statistic = max(max((i + 1) / n - value for i, value in enumerate(upper)),
                    max(value - i / n for i, value in enumerate(lower)))
    limit = confidence(n)
    if statistic > limit:
        failures.append(f'{label}: mutation samples differ from their fixed conditional distribution')
    return {'count': n, 'statistic': statistic, 'limit': limit}


def gaussianInterval(value, old, lower, upper, sigma, integer=False):
    if not math.isfinite(value) or value < lower or value > upper or (integer and type(value) is not int):
        raise ValueError('Property mutation produced a nonfinite, out-of-range, or nonintegral attribute')
    deviation = sigma * (upper - lower)
    if not deviation:
        if value != lower:
            raise ValueError('Property mutation changed a zero-width numeric range')
        return None
    left = 0 if value == lower else cdf((value - (0.5 if integer else 0) - old) / deviation)
    right = 1 if value == upper else cdf((value + (0.5 if integer else 0) - old) / deviation)
    return left, right


def validateSource(case, rates, failures, label):
    suffix = case['name'].removeprefix('constructor_genome_cell_properties_')
    if case['deterministic'] or [snapshot['step'] for snapshot in case['snapshots']] != [0, 1]:
        raise ValueError('Property mutation requires its fixed stochastic two-snapshot schedule')
    if case['cellFunctions'].get('genomeMutation') != {'lineageThreshold': 1000, 'metaSigmas': [0] * 21, 'transitions': DEFAULT_TRANSITIONS}:
        raise ValueError('Property mutation changed its fixed global settings')
    initial = case['snapshots'][0]
    if len(initial['genomes']) != 1 or {obj['id'] for obj in initial['objects']} != {1, 2} or {value['id'] for value in initial['creatures']} != {4}:
        raise ValueError('Property mutation changed its fixed source population')
    original = initial['genomes'][0]
    sources = sourceProfiles(suffix)
    graph = []
    for i, (kind, _) in enumerate(sources):
        node = rawNode(kind, (i + 1) % len(sources))
        if kind == 11:
            node['memory'] = [MEMORY_VALUES]
        graph.append([node])
    geometry = [{'shape': 0, 'stiffness': 0.25, 'distance': scalar(0.8), 'homogeneous': False,
                 'colors': [0], 'restarts': [False], 'angles': [0]} for _ in sources]
    validateInitialGenome(original, rates)
    if original['id'] != 3 or original.get('name') != 'Cell property mutation reference' or original.get('meta') is not True \
            or original.get('resistance') is not False or original.get('frontAngle') != 0 or original['nodeCounts'] != [1] * len(sources) \
            or original.get('graph') != graph or original.get('geometry') != geometry \
            or not sameState(original.get('modes'), [[state] for _, state in sources]) \
            or [gene['name'] for gene in original['genes']] != ['Cell property gene ' + str(i) for i in range(len(sources))]:
        raise ValueError('Property mutation changed its exact authored source attributes, graph, memory, or geometry')
    checkCreature(initial['creatures'][0], 3, 7, 0, None, 17, 2, 0, False, failures, label + '.initial')
    return suffix, original, sources


def inspectEnums(original, mutated, sources, suffix, failures, label):
    if mutated['graph'] != original['graph']:
        raise ValueError('Enum property mutation changed its graph, memory, constructors, or cell types')
    double = suffix == 'enum_double'
    probability = 0.5 if suffix == 'enum_partial' else 1
    enumProbability = 0.5 if suffix == 'enum_bits' else 1
    records = {}
    cost = mean = 0
    pooledLineages = []
    for i, (kind, old) in enumerate(sources):
        fields = enumFields(kind, old)
        new = mutated['modes'][i][0]
        expected = copy.deepcopy(old)
        nodeChanged = new != old
        key = (kind, old['mode'])
        record = records.setdefault(key, {'cellType': kind, 'mode': old['mode'], 'nodes': 0, 'selected': 0, 'selectionBuckets': [0] * 4, 'fields': {}})
        record['nodes'] += 1
        selected = bool(fields) and (double or nodeChanged)
        record['selected'] += selected
        record['selectionBuckets'][min(3, (record['nodes'] - 1) // 32)] += selected
        for area, index, category, parameter in fields:
            before, after = old[area][index], new[area][index]
            field = record['fields'].setdefault(area + str(index), {'category': category, 'changes': 0, 'bits': [0] * parameter.bit_count() if category == 'mask' else [],
                                                                  'targets': [0] * parameter if category == 'enum' else [], 'flipIntervals': []})
            changed = before != after
            field['changes'] += changed
            if category == 'bool':
                if type(after) is not bool or (double and changed) or (not double and enumProbability == 1 and changed != nodeChanged):
                    raise ValueError('Boolean property mutation broke its toggle or node-selection contract')
                chance = enumProbability
            elif category == 'mask':
                if type(after) is not int or not 0 <= after <= 65535 or (before ^ after) & ~parameter:
                    raise ValueError('Masked property mutation changed bits outside its allowed mask')
                if double and changed or not double and enumProbability == 1 and (before ^ after) != (parameter if nodeChanged else 0):
                    raise ValueError('Masked property mutation omitted full flips or did not restore a second pass')
                flips = (before ^ after).bit_count()
                bits = [bit for bit in range(16) if parameter & (1 << bit)]
                for position, bit in enumerate(bits):
                    field['bits'][position] += bool((before ^ after) & (1 << bit))
                if enumProbability == 0.5:
                    n = len(bits)
                    masses = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
                    field['flipIntervals'].append((sum(masses[:flips]), sum(masses[:flips + 1])))
                chance = 1 - (1 - enumProbability) ** parameter.bit_count()
            else:
                if type(after) is not int or not 0 <= after < parameter:
                    raise ValueError('Filter-lineage mutation selected an invalid enum')
                if not double and enumProbability == 1 and changed != nodeChanged:
                    raise ValueError('Filter-lineage mutation did not exclude the current enum')
                field['targets'][after] += 1
                if double:
                    pooledLineages.append(after == before)
                chance = enumProbability
            expected[area][index] = after
            cost += 2 if double else changed
            mean += 2 if double else probability * chance
        if not sameState(new, expected):
            raise ValueError('Enum mutation changed numeric data, a cell mode, or unrelated attributes')
        if fields and probability == enumProbability == 1 and not double and not nodeChanged:
            failures.append(f'{label}: full enum-property selection was omitted')
    for (kind, mode), record in records.items():
        fields = enumFields(kind, next(state for source, state in sources if source == kind and state['mode'] == mode))
        if probability < 1 and fields and abs(record['selected'] / record['nodes'] - probability) > confidence(record['nodes']):
            failures.append(f'{label}: property node-selection frequency differs from its fixed probability')
        if suffix == 'enum_partial' and fields and any(abs(value / 32 - probability) > confidence(32) for value in record['selectionBuckets']):
            failures.append(f'{label}: property node selection is biased across fixed source partitions')
        for area, index, category, parameter in fields:
            field = record['fields'][area + str(index)]
            if category == 'enum':
                before = next(state for source, state in sources if source == kind and state['mode'] == mode)[area][index]
                for target, count in enumerate(field['targets']):
                    expected = (0.5 if target == before else 0.25) if double else 1 - probability * enumProbability if target == before else probability * enumProbability / (parameter - 1)
                    if abs(count / record['nodes'] - expected) > confidence(record['nodes']):
                        failures.append(f'{label}: property enum choices differ from the configured transition distribution')
            elif not double:
                chance = 1 - (1 - enumProbability) ** parameter.bit_count() if category == 'mask' else enumProbability
                if abs(field['changes'] / record['nodes'] - probability * chance) > confidence(record['nodes']):
                    failures.append(f'{label}: boolean or mask change frequency differs from its configured probability')
                if category == 'mask':
                    for count in field['bits']:
                        if abs(count / record['nodes'] - probability * enumProbability) > confidence(record['nodes']):
                            failures.append(f'{label}: individual mask-bit frequencies differ')
                    intervalStatistic(field['flipIntervals'], failures, label + '.maskFlips')
            field.pop('flipIntervals')
    if pooledLineages and abs(sum(pooledLineages) / len(pooledLineages) - 0.5) > confidence(len(pooledLineages)):
        failures.append(f'{label}: two-pass lineage transitions do not retain the correct return probability')
    return cost / len(sources), mean / len(sources), {'sourceProperties': list(records.values()), 'mutationCost': cost}


def numericFields(kind, old, new, geneCount, memoryCount, sigma, intervals):
    expected = copy.deepcopy(old)
    count = 0
    def number(area, index, lower, upper, integer=False):
        nonlocal count
        value = new[area][index]
        if type(value) is bool or type(value) not in (int, float):
            raise ValueError('Numeric property has an invalid scalar type')
        interval = gaussianInterval(value, old[area][index], lower, upper, sigma, integer)
        if interval is not None:
            intervals.setdefault(f'{kind}.{old["mode"]}.{area}{index}', []).append(interval)
        count += 1
        expected[area][index] = value
    mode = old['mode']
    if kind == 1:
        number('common', 0, 0, 1000)
    elif kind == 2:
        number('common', 2, 0, old['common'][3], True)
        number('common', 3, new['common'][2], 512, True)
        if mode in (0, 2):
            number('parameters', 0, 0, 1)
        if mode == 3:
            number('parameters', 0, 0, 100, True)
            number('parameters', 1, 0, 100, True)
    elif kind == 3:
        low, high = new['common'][1:3]
        if type(low) is bool or type(high) is bool or not math.isfinite(low) or not math.isfinite(high) or not -2 <= low <= high <= 2:
            raise ValueError('Generator property bounds are nonfinite, unordered, or outside their range')
        def orderedCdf(value, maximum):
            left = cdf((value - old['common'][1]) / (4 * sigma))
            right = cdf((value - old['common'][2]) / (4 * sigma))
            return left * right if maximum else 1 - (1 - left) * (1 - right)
        for index, value in ((1, low), (2, high)):
            probability = orderedCdf(value, index == 2)
            interval = (0 if value == -2 else probability, 1 if value == 2 else probability)
            intervals.setdefault(f'{kind}.{mode}.common{index}', []).append(interval)
            expected['common'][index] = value
            count += 1
        number('common', 3, 0, 100, True)
        number('parameters', 0, 1, 100, True)
    elif kind == 5:
        number('common', 0, 0, geneCount - 1, True)
    elif kind == 6 and mode != 5:
        number('parameters', 0, 0, 1)
        number('parameters', 1, 0, 1)
    elif kind == 8 and mode == 2:
        number('parameters', 0, 0, 100, True)
        number('parameters', 1, 0, 100, True)
    elif kind == 9:
        number('common', 0, 1, 100, True)
    elif kind == 10:
        number('common', 0, 0, 1)
    elif kind == 11:
        if mode == 0:
            number('parameters', 0, 0, 32, True)
        if mode == 1:
            number('parameters', 1, 0, memoryCount, True)
        if mode == 3:
            number('parameters', 0, 0, 1)
    elif kind == 12 and mode == 0:
        number('parameters', 0, 0, 20, True)
    if not sameState(new, expected):
        raise ValueError('Numeric property mutation changed a mode, flag, bitmask, filter enum, or unrelated attribute')
    return count


def roundedMasses(sigma):
    survival = lambda x: math.erfc(x / math.sqrt(2)) / 2
    values = [(0, 1 - 2 * survival(0.5 / sigma))]
    for k in range(1, math.ceil(12 * sigma + 1)):
        mass = 2 * (survival((k - 0.5) / sigma) - survival((k + 0.5) / sigma))
        if mass:
            values.append((k, mass))
    return values


def gaussianCostBounds(scalars, memories, sigma):
    masses = roundedMasses(sigma)
    sizeMean = sum(k * p for k, p in masses)
    sizeVariance = sum(k * k * p for k, p in masses) - sizeMean ** 2
    scalarMean = 4 * sigma * math.sqrt(2 / math.pi)
    scalarVariance = 16 * sigma * sigma * (1 - 2 / math.pi)
    mean = scalars * scalarMean + memories * sizeMean
    variance = scalars * scalarVariance + memories * sizeVariance
    if not variance:
        return mean, mean, mean
    logError = math.log(1e6)
    t = math.sqrt(2 * logError / variance)
    def centeredMoment(parameter):
        scalarMoment = math.log(2) + (4 * sigma * parameter) ** 2 / 2 + math.log(cdf(4 * sigma * parameter))
        sizeMoment = math.log(sum(p * math.exp(parameter * k) for k, p in masses))
        return scalars * scalarMoment + memories * sizeMoment - parameter * mean
    return mean - (centeredMoment(-t) + logError) / t, mean, mean + (centeredMoment(t) + logError) / t


def clippedSignalMean(old, sigma):
    lower, upper = (-2 - old) / sigma, (2 - old) / sigma
    density = lambda value: math.exp(-value * value / 2) / math.sqrt(2 * math.pi)
    return sigma * (2 * density(0) - density(lower) - density(upper)) + (old + 2) * cdf(lower) + (2 - old) * (1 - cdf(upper))


def expectedSignalCost(sigma):
    oldCost = sum(clippedSignalMean(value, sigma) for value in MEMORY_VALUES)
    newCost = 8 * clippedSignalMean(0, sigma)
    total = 0
    for size in range(1, 33):
        lower = cdf((size - 1.5) / sigma)
        upper = 1 if size == 32 else cdf((size - 0.5) / sigma)
        total += (upper - lower) * (oldCost + (size - 1) * newCost) / size
    return total


def inspectNumbers(original, mutated, sources, suffix, observedCost, failures, label):
    if suffix in ('numeric_partial', 'numeric_second'):
        selected = 0
        cost = 0
        samples = []
        selectionBuckets = [0] * 4
        for i in range(1, len(sources)):
            value = mutated['modes'][i][0]['common'][0]
            expected = modeState(None, [value])
            if not sameState(mutated['modes'][i][0], expected) or not 0 < value < 1000:
                raise ValueError('Depot cohort changed its mode or reached an excluded clipping boundary')
            if value != 500:
                selected += 1
                selectionBuckets[(i - 1) // 512] += 1
                cost += abs(value - 500) * 0.004
                samples.append(gaussianInterval(value, 500, 0, 1000, 0.05))
        if mutated['graph'] != original['graph'] or not sameState(mutated['modes'][0], original['modes'][0]):
            raise ValueError('Depot property mutation changed its graph or void root')
        probability = 0.5 if suffix == 'numeric_partial' else 1
        if abs(selected / (len(sources) - 1) - probability) > confidence(len(sources) - 1):
            failures.append(f'{label}: numeric node-selection frequency differs')
        if any(abs(value / 512 - probability) > confidence(512) for value in selectionBuckets):
            failures.append(f'{label}: numeric selection is biased across fixed source partitions')
        report = intervalStatistic(samples, failures, label + '.depot')
        mean = probability * (len(sources) - 1) * 4 * 0.05 * math.sqrt(2 / math.pi)
        return cost / len(sources), mean / len(sources), {'selectedNodes': selected, 'selectionBuckets': selectionBuckets, 'depot': report, 'mutationCost': cost}
    sigma = 2 if suffix == 'memory' else 64 if suffix == 'memory_clamp' else 0.1
    graph = copy.deepcopy(original['graph'])
    intervals = {}
    scalars = memories = 0
    signals = 0
    for i, (kind, old) in enumerate(sources):
        new = mutated['modes'][i][0]
        memoryCount = 0
        if kind == 11:
            values = mutated['graph'][i][0]['memory']
            if not isinstance(values, list) or len(values) > 32:
                raise ValueError('Memory property mutation exceeded its 32-entry capacity')
            memoryCount = len(values)
            memories += 1
            intervals.setdefault('memorySize', []).append(gaussianInterval(memoryCount, 1, 0, 32, sigma / 32, True))
            changed = 0
            for position, channels in enumerate(values):
                if not isinstance(channels, list) or len(channels) != 8:
                    raise ValueError('Mutated memory entry has an invalid channel count')
                for channel, value in enumerate(channels):
                    oldValue = MEMORY_VALUES[channel] if position == 0 else 0
                    if type(value) is bool or type(value) not in (int, float):
                        raise ValueError('Mutated memory channel is not numeric')
                    intervals.setdefault('memorySignals', []).append(gaussianInterval(value, oldValue, -2, 2, sigma / 4))
                    changed += abs(value - oldValue)
            signals += changed / memoryCount if memoryCount else 0
            graph[i][0]['memory'] = copy.deepcopy(values)
        scalars += numericFields(kind, old, new, len(sources), memoryCount, sigma, intervals)
        if kind == 5:
            graph[i][0]['injector'] = new['common'][0]
    if mutated['graph'] != graph:
        raise ValueError('Numeric mutation changed an unrelated graph field, type, or constructor')
    reports = {key: intervalStatistic(values, failures, label + '.' + key) for key, values in intervals.items()}
    lower, mean, upper = gaussianCostBounds(scalars, memories, sigma)
    latent = observedCost - signals
    roundoff = max(1e-4, abs(observedCost) * 1e-5)
    if not math.isfinite(latent) or not lower - roundoff <= latent <= upper + roundoff:
        failures.append(f'{label}: numeric mutation cost differs from the fixed folded-Gaussian and rounded-size model')
    return observedCost / len(sources), (mean + memories * expectedSignalCost(sigma)) / len(sources), {
        'numericSamples': reports, 'scalarDraws': scalars, 'memoryNodes': memories, 'observedSignalCost': signals,
        'latentCost': latent, 'latentCostMean': mean, 'latentCostBounds': [lower, upper]}


def normalizeCellPropertyMutation(case, failures, label, rates):
    suffix, original, sources = validateSource(case, rates, failures, label)
    final = case['snapshots'][1]
    if len(final['genomes']) != 1:
        raise ValueError('Property mutation requires one changed genome')
    mutated = final['genomes'][0]
    if mutated.keys() != original.keys() or mutated.get('id') != 5 \
            or any(mutated[key] != value for key, value in original.items() if key not in ('id', 'modes', 'graph')) \
            or len(mutated['graph']) != len(sources) or len(mutated['modes']) != len(sources) \
            or any(not isinstance(value, list) or len(value) != 1 for value in mutated['modes']) \
            or any(not isinstance(value, list) or len(value) != 1 for value in mutated['graph']):
        raise ValueError('Property mutation changed its genome allocation, neural data, geometry, or node tables')
    for state in mutated['modes']:
        if not isinstance(state[0], dict) or set(state[0]) != {'mode', 'common', 'parameters'}:
            raise ValueError('Property mutation has an incomplete attribute table')
    for (_, source), state in zip(sources, mutated['modes']):
        if any(not isinstance(state[0][key], list) or len(state[0][key]) != len(source[key]) for key in ('common', 'parameters')):
            raise ValueError('Property mutation changed the shape of its attribute payload')
    objects = {obj['id']: obj for obj in final['objects']}
    creatures = {value['id']: value for value in final['creatures']}
    if set(objects) != {1, 2, 7} or set(creatures) != {4, 6}:
        raise ValueError('Property mutation changed its fixed birth population')
    observed = (creatures[4]['mutations'] - 3) * len(sources)
    if not math.isfinite(observed) or observed < 0:
        raise ValueError('Property mutation has an invalid accumulated cost')
    if suffix.startswith('enum_'):
        delta, mean, stats = inspectEnums(original, mutated, sources, suffix, failures, label)
    else:
        delta, mean, stats = inspectNumbers(original, mutated, sources, suffix, observed, failures, label)
    checkCreature(creatures[4], 5, 7, 2, None, 17, 2, delta, False, failures, label)
    checkCreature(creatures[6], 5, 8, 0, 4, 18, 1, delta, False, failures, label)
    child = objects[7]
    if child['birth']['cellType'] != 13 or child['cell']['state'] != 2 or child.get('void') is not True \
            or child['birth']['geneIndex'] != 0 or child['birth']['nodeIndex'] != 0 or child['cell']['creatureId'] != 6 \
            or child['usableEnergy'] != 100 or child['stiffness'] != 0.25 or child['color'] != 0 \
            or any(child['birth'].get(key) != value for key, value in original['genes'][0]['nodes'][0].items()):
        failures.append(f'{label}: property mutation changed its fixed void-root birth')
    if objects[1]['usableEnergy'] != 900 or final['externalEnergy'] != 0 or final['energies']:
        failures.append(f'{label}: property mutation changed the construction energy ledger')
    normalized = copy.deepcopy(case)
    target = normalized['snapshots'][1]
    target['genomes'][0]['modes'] = copy.deepcopy(original['modes'])
    target['genomes'][0]['graph'] = copy.deepcopy(original['graph'])
    for value in target['creatures']:
        value['mutations'] = 3 + mean
        value['lineageMutations'] = 0.125 + mean
    stats.update(mutationDelta=delta, theoreticalMeanDelta=mean)
    return normalized, {'cellProperty': True, 'statistics': stats}
