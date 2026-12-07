#include "MetalMath.h"

using namespace metal;
using namespace AlienMetal;

static_assert(sizeof(ConstructorBirthParameters) == 512, "Constructor birth parameters must match the host");
static_assert(sizeof(GenomeStateData) == 248 && sizeof(GenomeAllocationParameters) == 104, "Genome layouts must match the host");

inline float genomeRandom(thread RandomState& random)
{
    return float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
}

inline float genomeGaussian(thread RandomState& random)
{
    auto first = max(1.0e-7f, genomeRandom(random));
    auto second = genomeRandom(random);
    return sqrt(-2.0f * log(first)) * cos(6.2831853071795864769f * second);
}

inline void metaMutateGenomeRate(thread float& probability, float sigma, thread RandomState& random)
{
    if (sigma > 0)
    {
        probability = clamp(probability + genomeGaussian(random) * sigma, 0.0f, 1.0f);
    }
}

inline uint genomeHasActiveMutations(thread const MutationRatesData& rates)
{
    for (uint i = 0; i < 2; ++i)
    {
        if (rates.neurons[i][0] > 0 || rates.connections[i][0] > 0 || rates.cellTypeProperties[i][0] > 0 || rates.geometry[i][0] > 0
            || rates.constructors[i][0] > 0)
        {
            return 1;
        }
    }
    for (uint i = 0; i < 12; ++i)
    {
        if (rates.structural[i] > 0)
        {
            return 1;
        }
    }
    return rates.cellTypeMode > 0 || rates.cellType > 0 || rates.customization > 0 || rates.voidCell > 0;
}

kernel void previewGenomeMetaMutations(
    device GenomeMutationJob* jobs [[buffer(0)]],
    device const GenomeStateData* genomes [[buffer(1)]],
    constant GenomeMetaMutationParameters& arguments [[buffer(2)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= arguments.count || genomes[jobs[index].genomeIndex].applyMetaMutations == 0)
    {
        return;
    }
    auto job = jobs[index];
    auto rates = job.rates;
    RandomState random{job.randomState, job.randomIncrement};
    for (uint i = 0; i < 2; ++i)
    {
        metaMutateGenomeRate(rates.neurons[i][0], arguments.sigmas[META_NEURONS], random);
    }
    for (uint i = 0; i < 2; ++i)
    {
        metaMutateGenomeRate(rates.connections[i][0], arguments.sigmas[META_CONNECTIONS], random);
    }
    for (uint i = 0; i < 2; ++i)
    {
        metaMutateGenomeRate(rates.cellTypeProperties[i][0], arguments.sigmas[META_CELL_PROPERTIES], random);
    }
    for (uint i = 0; i < 2; ++i)
    {
        metaMutateGenomeRate(rates.geometry[i][0], arguments.sigmas[META_GEOMETRY], random);
    }
    metaMutateGenomeRate(rates.cellTypeMode, arguments.sigmas[META_CELL_MODE], random);
    metaMutateGenomeRate(rates.cellType, arguments.sigmas[META_CELL_TYPE], random);
    metaMutateGenomeRate(rates.customization, arguments.sigmas[META_CUSTOMIZATION], random);
    metaMutateGenomeRate(rates.voidCell, arguments.sigmas[META_VOID], random);
    constexpr uint order[12] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7};
    for (uint i = 0; i < 12; ++i)
    {
        auto field = order[i];
        metaMutateGenomeRate(rates.structural[field], arguments.sigmas[META_STRUCTURAL + field], random);
    }
    for (uint i = 0; i < 2; ++i)
    {
        metaMutateGenomeRate(rates.constructors[i][0], arguments.sigmas[META_CONSTRUCTORS], random);
    }
    job.rates = rates;
    job.randomState = random.state;
    job.randomIncrement = random.increment;
    jobs[index] = job;
}

inline float mutateGenomePropertyNumber(float value, float lower, float upper, float sigma, thread RandomState& random, thread float& total)
{
    if (sigma <= 0)
    {
        return value;
    }
    auto relative = genomeGaussian(random) * sigma;
    total += abs(relative) * 4;
    return max(lower, min(upper, value + relative * (upper - lower)));
}

inline uint mutateGenomePropertyInteger(uint value, int lower, int upper, float sigma, thread RandomState& random, thread float& total)
{
    if (sigma <= 0)
    {
        return value;
    }
    auto relative = genomeGaussian(random) * sigma;
    total += abs(relative) * 4;
    return uint(max(lower, min(upper, int(value) + int(round(relative * float(upper - lower))))));
}

inline void mutateGenomePropertyFlag(device uint& value, uint flag, float probability, thread RandomState& random, thread float& total)
{
    if (genomeRandom(random) < probability)
    {
        value ^= flag;
        total += 1;
    }
}

inline void mutateGenomePropertyMask(device uint& value, uint mask, float probability, thread RandomState& random, thread float& total)
{
    auto previous = value;
    for (uint bit = 0; bit < 16; ++bit)
    {
        auto flag = 1u << bit;
        if ((mask & flag) != 0 && genomeRandom(random) < probability)
        {
            value ^= flag;
        }
    }
    total += value != previous ? 1.0f : 0.0f;
}

inline void mutateGenomePropertyEnum(device uint& value, uint count, float probability, thread RandomState& random, thread float& total)
{
    if (genomeRandom(random) < probability)
    {
        value = randomDifferentGenomeMode(value, count, random);
        total += 1;
    }
}

inline void mutateGenomePropertyFilter(device uint& minimum, device uint& maximum, device uint& colors, device uint& lineage,
    float sigma, float probability, thread RandomState& random, thread float& total)
{
    minimum = mutateGenomePropertyInteger(minimum, 0, 100, sigma, random, total);
    maximum = mutateGenomePropertyInteger(maximum, 0, 100, sigma, random, total);
    mutateGenomePropertyMask(colors, 1023u, probability, random, total);
    mutateGenomePropertyEnum(lineage, 3u, probability, random, total);
}

inline void mutateGenomePropertyMemory(device SignalCellData& signal, device SignalEntryData* entries, uint entryBase,
    float sigma, thread RandomState& random, thread float& total)
{
    if (sigma <= 0)
    {
        return;
    }
    auto previous = signal.entryCount;
    auto delta = int(round(genomeGaussian(random) * sigma));
    signal.entryCount = uint(clamp(int(previous) + delta, 0, int(MEMORY_ENTRY_LIMIT)));
    total += float(abs(delta));
    auto start = signal.entryStart - entryBase;
    float changed = 0;
    for (uint i = 0; i < signal.entryCount; ++i)
    {
        for (uint channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
        {
            auto old = i < previous ? entries[start + i].channels[channel] : 0.0f;
            auto next = clamp(old + genomeGaussian(random) * sigma, -2.0f, 2.0f);
            entries[start + i].channels[channel] = next;
            changed += abs(next - old);
        }
    }
    if (signal.entryCount != 0)
    {
        total += changed / float(signal.entryCount);
    }
}

struct GenomePropertyOperation
{
    float sigma;
    float enumProbability;
    bool randomize;

    float number(float value, float lower, float upper, thread RandomState& random, thread float& total) const
    {
        return randomize ? lower + genomeRandom(random) * (upper - lower) : mutateGenomePropertyNumber(value, lower, upper, sigma, random, total);
    }

    uint integer(uint value, int lower, int upper, thread RandomState& random, thread float& total) const
    {
        return randomize ? uint(lower) + (nextRandom(random) & 0x7fffffffu) % uint(upper - lower + 1)
                         : mutateGenomePropertyInteger(value, lower, upper, sigma, random, total);
    }

    void flag(device uint& value, uint bit, thread RandomState& random, thread float& total) const
    {
        if (randomize)
        {
            value = (value & ~bit) | ((nextRandom(random) & 1u) != 0 ? bit : 0u);
        }
        else
        {
            mutateGenomePropertyFlag(value, bit, enumProbability, random, total);
        }
    }

    void mask(device uint& value, uint bits, thread RandomState& random, thread float& total) const
    {
        if (randomize)
        {
            auto low = nextRandom(random) & 255u;
            value = (low | ((nextRandom(random) & 255u) << 8u)) & bits;
        }
        else
        {
            mutateGenomePropertyMask(value, bits, enumProbability, random, total);
        }
    }

    void enumeration(device uint& value, uint count, thread RandomState& random, thread float& total) const
    {
        if (randomize)
        {
            value = (nextRandom(random) & 0x7fffffffu) % count;
        }
        else
        {
            mutateGenomePropertyEnum(value, count, enumProbability, random, total);
        }
    }

    void filter(device uint& minimum, device uint& maximum, device uint& colors, device uint& lineage, thread RandomState& random, thread float& total) const
    {
        if (!randomize)
        {
            mutateGenomePropertyFilter(minimum, maximum, colors, lineage, sigma, enumProbability, random, total);
            return;
        }
        minimum = integer(minimum, 0, 100, random, total);
        maximum = integer(maximum, 0, 100, random, total);
        mask(colors, 1023u, random, total);
        enumeration(lineage, 3u, random, total);
        if (maximum > 0 && minimum > maximum)
        {
            auto previous = minimum;
            minimum = maximum;
            maximum = previous;
        }
    }

    void memory(device SignalCellData& signal, device SignalEntryData* entries, uint entryBase, thread RandomState& random, thread float& total) const
    {
        if (!randomize)
        {
            mutateGenomePropertyMemory(signal, entries, entryBase, sigma, random, total);
            return;
        }
        signal.entryCount = integer(signal.entryCount, 0, int(MEMORY_ENTRY_LIMIT), random, total);
        auto start = signal.entryStart - entryBase;
        for (uint i = 0; i < signal.entryCount; ++i)
        {
            for (uint channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
            {
                entries[start + i].channels[channel] = number(0, -2, 2, random, total);
            }
        }
    }
};

inline void applyGenomeProperties(
    device GenomeNodeTemplate& node,
    uint geneCount,
    device SignalEntryData* entries,
    uint entryBase,
    thread const GenomePropertyOperation& operation,
    thread RandomState& random,
    thread float& total)
{
    device auto& signal = node.signal;
    switch (signal.type)
    {
    case SIGNAL_DEPOT_CELL:
        signal.depotLimit = operation.number(signal.depotLimit, 0, 1000, random, total);
        break;
    case SIGNAL_SENSOR_CELL:
        operation.flag(node.sensor.flags, SENSOR_AUTO_TRIGGER, random, total);
        operation.flag(node.sensor.flags, SENSOR_TAG_FOR_ATTACKERS, random, total);
        node.sensor.minRange = operation.integer(node.sensor.minRange, 0, int(node.sensor.maxRange), random, total);
        node.sensor.maxRange = operation.integer(node.sensor.maxRange, int(node.sensor.minRange), 512, random, total);
        if (node.sensor.mode == SENSOR_ENERGY || node.sensor.mode == SENSOR_FREE_CELL)
        {
            node.sensor.minDensity = operation.number(node.sensor.minDensity, 0, 1, random, total);
        }
        if (node.sensor.mode == SENSOR_FREE_CELL)
        {
            operation.mask(node.sensor.restrictToColors, 1023u, random, total);
        }
        if (node.sensor.mode == SENSOR_CREATURE)
        {
            operation.filter(node.sensor.minNumCells, node.sensor.maxNumCells, node.sensor.restrictToColors, node.sensor.restrictToLineage, random, total);
        }
        break;
    case SIGNAL_GENERATOR_CELL:
        operation.flag(signal.flags, SIGNAL_ADDITIVE, random, total);
        signal.minimum = operation.number(signal.minimum, -2, 2, random, total);
        signal.maximum = operation.number(signal.maximum, -2, 2, random, total);
        signal.timeOffset = int(operation.integer(uint(signal.timeOffset), 0, 100, random, total));
        signal.period = int(operation.integer(uint(signal.period), 1, 100, random, total));
        if (signal.minimum > signal.maximum)
        {
            auto previous = signal.minimum;
            signal.minimum = signal.maximum;
            signal.maximum = previous;
        }
        break;
    case SIGNAL_ATTACKER_CELL:
        if (signal.mode == ATTACK_FREE_CELL)
        {
            operation.mask(signal.attackColors, 1023u, random, total);
        }
        break;
    case SIGNAL_INJECTOR_CELL:
        signal.injectorGeneIndex = operation.integer(signal.injectorGeneIndex, 0, int(max(1u, geneCount) - 1u), random, total);
        break;
    case SIGNAL_MUSCLE_CELL:
        if (node.muscle.mode != MUSCLE_DIRECT_MOVEMENT)
        {
            node.muscle.maxDeviation = operation.number(node.muscle.maxDeviation, 0, 1, random, total);
            node.muscle.ratio = operation.number(node.muscle.ratio, 0, 1, random, total);
        }
        break;
    case SIGNAL_RECONNECTOR_CELL:
        if (signal.mode == RECONNECT_FREE_CELL)
        {
            operation.mask(signal.reconnectorColors, 1023u, random, total);
        }
        if (signal.mode == RECONNECT_CREATURE)
        {
            operation.filter(signal.reconnectorMinCells, signal.reconnectorMaxCells, signal.reconnectorColors, signal.lineageRestriction, random, total);
        }
        break;
    case SIGNAL_DETONATOR_CELL:
        signal.detonatorCountdown = int(operation.integer(uint(signal.detonatorCountdown), 1, 100, random, total));
        break;
    case SIGNAL_DIGESTOR_CELL:
        node.cell.rawEnergyConductivity = operation.number(node.cell.rawEnergyConductivity, 0, 1, random, total);
        break;
    case SIGNAL_MEMORY_CELL:
        operation.mask(signal.channelMask, 65535u, random, total);
        operation.memory(signal, entries, entryBase, random, total);
        if (signal.mode == MEMORY_DELAY)
        {
            signal.delay = operation.integer(signal.delay, 0, int(MEMORY_ENTRY_LIMIT), random, total);
        }
        if (signal.mode == MEMORY_RECORDER || signal.mode == MEMORY_STORAGE)
        {
            operation.flag(signal.flags, SIGNAL_READ_ONLY, random, total);
            if (signal.mode == MEMORY_RECORDER)
            {
                signal.written = operation.integer(signal.written, 0, int(signal.entryCount), random, total);
            }
        }
        if (signal.mode == MEMORY_INTEGRATOR)
        {
            signal.newSignalWeight = operation.number(signal.newSignalWeight, 0, 1, random, total);
        }
        break;
    case SIGNAL_COMMUNICATOR_CELL:
        if (signal.mode == COMMUNICATOR_SENDER)
        {
            signal.senderRange = operation.integer(signal.senderRange, 0, 20, random, total);
            operation.flag(signal.flags, COMMUNICATOR_ONEWAY, random, total);
        }
        else
        {
            operation.mask(signal.receiverColors, 1023u, random, total);
            operation.enumeration(signal.lineageRestriction, 3u, random, total);
        }
        break;
    }
}

inline float mutateGenomeProperties(device GenomeNodeTemplate* nodes, uint count, uint geneCount,
    device SignalEntryData* entries, uint entryBase, thread const MutationRatesData& rates, thread RandomState& random)
{
    float total = 0;
    for (uint rateIndex = 0; rateIndex < 2; ++rateIndex)
    {
        auto probability = rates.cellTypeProperties[rateIndex][0];
        auto sigma = rates.cellTypeProperties[rateIndex][1];
        auto enumProbability = rates.cellTypeProperties[rateIndex][2];
        if (probability <= 0 || (sigma <= 0 && enumProbability <= 0))
        {
            continue;
        }
        for (uint i = 0; i < count; ++i)
        {
            if (genomeRandom(random) >= probability)
            {
                continue;
            }
            GenomePropertyOperation operation{sigma, enumProbability, false};
            applyGenomeProperties(nodes[i], geneCount, entries, entryBase, operation, random, total);
        }
    }
    return total;
}

inline float mutateGenomeNetworks(device GenomeNodeTemplate* nodes, uint count, thread const MutationRatesData& rates, thread RandomState& random)
{
    float accumulated = 0;
    for (uint rateIndex = 0; rateIndex < 2; ++rateIndex)
    {
        auto probability = rates.neurons[rateIndex][0];
        auto weightSigma = rates.neurons[rateIndex][1];
        auto biasSigma = rates.neurons[rateIndex][2];
        auto activationProbability = rates.neurons[rateIndex][3];
        if (probability <= 0 || (weightSigma <= 0 && biasSigma <= 0 && activationProbability <= 0))
        {
            continue;
        }
        for (uint node = 0; node < count; ++node)
        {
            device auto& network = nodes[node].network;
            for (uint neuron = 0; neuron < NEURAL_OUTPUT_COUNT; ++neuron)
            {
                if (genomeRandom(random) >= probability)
                {
                    continue;
                }
                if (weightSigma > 0)
                {
                    float local = 0;
                    for (uint column = 0; column < NEURAL_INPUT_COUNT; ++column)
                    {
                        auto index = neuron * NEURAL_INPUT_COUNT + column;
                        auto delta = genomeGaussian(random) * weightSigma;
                        auto value = clamp(float(network.weights[index]) / 32.0f + delta, -2.0f, 2.0f);
                        auto scaled = value * 32.0f;
                        network.weights[index] = char(clamp(int(scaled + (scaled >= 0 ? 0.5f : -0.5f)), -128, 127));
                        local += abs(delta);
                    }
                    accumulated += local / float(NEURAL_OUTPUT_COUNT * NEURAL_INPUT_COUNT);
                }
                if (biasSigma > 0)
                {
                    auto delta = genomeGaussian(random) * biasSigma;
                    network.biases[neuron] = clamp(network.biases[neuron] + delta, -2.0f, 2.0f);
                    accumulated += abs(delta) / float(NEURAL_OUTPUT_COUNT);
                }
                if (activationProbability > 0 && genomeRandom(random) < activationProbability)
                {
                    network.activationFunctions[neuron] = (nextRandom(random) & 0x7fffffffu) % NEURAL_ACTIVATION_COUNT;
                    accumulated += 1.0f / float(NEURAL_OUTPUT_COUNT);
                }
            }
        }
    }
    for (uint rateIndex = 0; rateIndex < 2; ++rateIndex)
    {
        auto probability = rates.connections[rateIndex][0];
        auto sigma = rates.connections[rateIndex][1];
        if (probability <= 0 || sigma <= 0)
        {
            continue;
        }
        for (uint node = 0; node < count; ++node)
        {
            for (uint connection = 0; connection < CONNECTION_LIMIT; ++connection)
            {
                if (genomeRandom(random) < probability)
                {
                    auto delta = genomeGaussian(random) * sigma;
                    device auto& weight = nodes[node].network.connectionWeights[connection];
                    weight = clamp(weight + delta, -1.0f, 1.0f);
                    accumulated += abs(delta) / float(CONNECTION_LIMIT);
                }
            }
        }
    }
    return accumulated;
}

inline void rebuildGenomeShape(device GenomeGeneData const& gene, device GenomeNodeTemplate* nodes, uint count)
{
    ShapeGenerator generator;
    for (uint i = 0; i < count; ++i)
    {
        auto restart = (nodes[i].flags & GENOME_RESTART_NODE) != 0;
        auto first = i == 0 || restart;
        auto last = i + 1u == count || (nodes[i + 1u].flags & GENOME_RESTART_NODE) != 0;
        auto shape = generator.generateNextConstructionData(int(gene.shape), restart);
        nodes[i].flags = (first ? uint(GENOME_FIRST_NODE) : 0u) | (last ? uint(GENOME_LAST_NODE) : 0u) | (restart ? uint(GENOME_RESTART_NODE) : 0u)
            | (gene.homogeneous != 0 ? uint(GENOME_HOMOGENEOUS_TYPE) : 0u);
        nodes[i].shapeConnections = uint(shape.numAdditionalConnections);
        nodes[i].shapeAngle = shape.angle;
        for (uint j = 0; j < 3; ++j)
        {
            nodes[i].requiredNodeIds[j] = shape.requiredNodeId[j];
            nodes[i].requiredAngles1[j] = shape.requiredNodeAngle1[j];
            nodes[i].requiredAngles2[j] = shape.requiredNodeAngle2[j];
        }
    }
}

inline float mutateGenomeGeometry(device GenomeGeneData* genes, device const ConstructorGeneData* ranges,
    device GenomeNodeTemplate* nodes, uint count, thread const MutationRatesData& rates, thread RandomState& random)
{
    float accumulated = 0;
    for (uint rateIndex = 0; rateIndex < 2; ++rateIndex)
    {
        auto probability = rates.geometry[rateIndex][0];
        auto sigma = rates.geometry[rateIndex][1];
        auto enumProbability = rates.geometry[rateIndex][2];
        if (probability <= 0 || (sigma <= 0 && enumProbability <= 0))
        {
            continue;
        }
        for (uint i = 0; i < count; ++i)
        {
            if (genomeRandom(random) >= probability)
            {
                continue;
            }
            device auto& gene = genes[i];
            auto range = ranges[i];
            bool changed = false;
            if (enumProbability > 0 && genomeRandom(random) < enumProbability)
            {
                auto next = (nextRandom(random) & 0x7fffffffu) % (GENOME_SHAPE_COUNT - 1u);
                gene.shape = next >= gene.shape ? next + 1u : next;
                accumulated += float(range.nodeCount);
                changed = true;
            }
            if (enumProbability > 0 && range.nodeCount > 1 && genomeRandom(random) < enumProbability)
            {
                auto node = range.nodeStart + 1u + (nextRandom(random) & 0x7fffffffu) % (range.nodeCount - 1u);
                nodes[node].flags ^= GENOME_RESTART_NODE;
                accumulated += 1;
                changed = true;
            }
            if (sigma > 0)
            {
                auto relative = genomeGaussian(random) * sigma;
                gene.stiffness = clamp(gene.stiffness + relative * 0.95f, 0.05f, 1.0f);
                accumulated += abs(relative) * 4;
            }
            if (changed)
            {
                rebuildGenomeShape(gene, nodes + range.nodeStart, range.nodeCount);
            }
        }
    }
    return accumulated;
}

inline float mutateGenomeCustomization(device GenomeNodeTemplate* nodes, uint count, float probability,
    constant GenomeAllocationParameters& arguments, thread RandomState& random)
{
    if (probability <= 0 || genomeRandom(random) >= probability)
    {
        return 0;
    }
    uint used = 0;
    for (uint i = 0; i < count; ++i)
    {
        used |= 1u << nodes[i].color;
    }
    if (used == 0)
    {
        return 0;
    }
    uint choices[COLOR_COUNT];
    uint size = 0;
    for (uint color = 0; color < COLOR_COUNT; ++color)
    {
        if ((used & (1u << color)) != 0)
        {
            choices[size++] = color;
        }
    }
    auto source = choices[(nextRandom(random) & 0x7fffffffu) % size];
    size = 0;
    for (uint color = 0; color < COLOR_COUNT; ++color)
    {
        if (color != source && (arguments.customizationTransitions[source] & (1u << color)) != 0)
        {
            choices[size++] = color;
        }
    }
    if (size == 0)
    {
        return 0;
    }
    auto target = choices[(nextRandom(random) & 0x7fffffffu) % size];
    for (uint i = 0; i < count; ++i)
    {
        if (nodes[i].color == source)
        {
            nodes[i].color = target;
        }
    }
    return 1;
}

inline float mutateGenomeConstructors(thread const GenomeStateData& genome, device const ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device GenomeNodeTemplate* nodes, thread RandomState& random)
{
    float total = 0;
    for (uint rateIndex = 0; rateIndex < 2; ++rateIndex)
    {
        auto probability = genome.rates.constructors[rateIndex][0];
        auto sigma = genome.rates.constructors[rateIndex][1];
        auto enumProbability = genome.rates.constructors[rateIndex][2];
        auto toggleProbability = genome.rates.constructors[rateIndex][3];
        if (probability <= 0 || (sigma <= 0 && enumProbability <= 0 && toggleProbability <= 0))
        {
            continue;
        }
        for (uint geneIndex = 0; geneIndex < genome.geneCount; ++geneIndex)
        {
            auto range = ranges[genome.geneStart + geneIndex];
            for (uint nodeIndex = 0; nodeIndex < range.nodeCount; ++nodeIndex)
            {
                if (genomeRandom(random) >= probability)
                {
                    continue;
                }
                auto index = range.nodeStart + nodeIndex;
                device auto& constructor = constructors[index];
                device auto& node = nodes[index];
                device auto& cell = node.cell;
                if (constructor.available != 0)
                {
                    auto interval = cell.constructorAutoTriggerInterval;
                    if ((interval == 0 || interval == uint(GenomeDefaults::ConstructorAutoTriggerInterval_Default))
                        && genomeRandom(random) < enumProbability)
                    {
                        interval = interval == 0 ? uint(GenomeDefaults::ConstructorAutoTriggerInterval_Default) : 0u;
                        total += 1;
                    }
                    if (interval > 0)
                    {
                        interval = mutateGenomePropertyInteger(interval, GenomeDefaults::ConstructorAutoTriggerInterval_Min,
                            GenomeDefaults::ConstructorAutoTriggerInterval_Min + 100, sigma, random, total);
                    }
                    cell.constructorAutoTriggerInterval = interval;
                    if (genome.geneCount > 1)
                    {
                        mutateGenomePropertyEnum(constructor.geneIndex, genome.geneCount, enumProbability, random, total);
                    }
                    cell.constructorAngle = mutateGenomePropertyNumber(cell.constructorAngle, GenomeDefaults::ConstructorConstructionAngle_Min,
                        GenomeDefaults::ConstructorConstructionAngle_Max, sigma, random, total);
                    mutateGenomePropertyEnum(constructor.provideEnergy, 2u, enumProbability, random, total);
                    constructor.numBranches = mutateGenomePropertyInteger(constructor.numBranches, 1, 6, sigma, random, total);
                    if (constructor.numConcatenations != 0x7fffffffu)
                    {
                        constructor.numConcatenations =
                            mutateGenomePropertyInteger(constructor.numConcatenations, 1, int(GENOME_MAX_MUTATED_CONCATENATIONS), sigma, random, total);
                    }
                    mutateGenomePropertyFlag(constructor.separation, 1u, enumProbability, random, total);
                }
                auto effectiveType = (node.flags & GENOME_HOMOGENEOUS_TYPE) != 0 ? nodes[range.nodeStart].signal.type : node.signal.type;
                if (effectiveType != SIGNAL_VOID_CELL && genomeRandom(random) < toggleProbability)
                {
                    constructor.available ^= 1u;
                    if (constructor.available != 0)
                    {
                        constructor = {1, 0, 1, 1, 0, 0};
                        cell.constructorAutoTriggerInterval = GenomeDefaults::ConstructorAutoTriggerInterval_Default;
                        cell.constructorAngle = 0;
                    }
                    total += 1;
                }
                if (constructor.available == 0)
                {
                    disableGenomeConstructor(constructor, node);
                    continue;
                }
                cell.flags |= BIOLOGY_CONSTRUCTOR;
                cell.flags &= ~uint(BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE);
                cell.constructorGeneIndex = constructor.geneIndex;
                cell.constructorNumConcatenations = constructor.numConcatenations;
                cell.constructorProvideEnergy = constructor.provideEnergy;
                cell.constructorSeparation = constructor.separation;
                cell.constructorBranchLimit = constructor.separation != 0 ? INVALID_INDEX : constructor.numBranches;
                cell.constructorNumBranches = constructor.numBranches;
                if (constructor.geneIndex < genome.geneCount)
                {
                    cell.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
                    cell.constructorNodeCount = ranges[genome.geneStart + constructor.geneIndex].nodeCount;
                }
            }
        }
    }
    return total;
}

#include "GenomeNodeGrowthKernels.metal"

inline void removeGenomeNode(device ConstructorGeneData& range, device GenomeNodeTemplate* nodes, device ConstructorNodeData* constructors, uint position)
{
    for (uint i = position; i + 1u < range.nodeCount; ++i)
    {
        nodes[range.nodeStart + i] = nodes[range.nodeStart + i + 1u];
        constructors[range.nodeStart + i] = constructors[range.nodeStart + i + 1u];
    }
    --range.nodeCount;
}

inline void refreshGenomeNodeLayout(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    thread RandomState& random,
    bool correctBoundaries)
{
    uint count = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto geneIndex = genome.geneStart + i;
        auto range = ranges[geneIndex];
        auto start = genome.nodeStart + count;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto value = nodes[range.nodeStart + j];
            auto constructor = constructors[range.nodeStart + j];
            if (correctBoundaries && (j == 0 || j + 1u == range.nodeCount) && value.signal.type == SIGNAL_VOID_CELL)
            {
                auto type = (nextRandom(random) & 0x7fffffffu) % (SIGNAL_CELL_TYPE_COUNT - 1u);
                if (type >= SIGNAL_VOID_CELL)
                {
                    ++type;
                }
                resetGenomeCellType(nodes[range.nodeStart + j], type);
                value = nodes[range.nodeStart + j];
            }
            value.geneIndex = i;
            value.nodeIndex = j;
            value.cell.geneIndex = ushort(i);
            value.cell.nodeIndex = ushort(j);
            nodes[start + j] = value;
            constructors[start + j] = constructor;
        }
        ranges[geneIndex].nodeStart = start;
        nodeCounts[geneIndex] = range.nodeCount;
        rebuildGenomeShape(genes[geneIndex], nodes + start, range.nodeCount);
        count += range.nodeCount;
    }
    genome.nodeCount = count;
    for (uint i = 0; i < genome.nodeCount; ++i)
    {
        device auto& cell = nodes[genome.nodeStart + i].cell;
        if ((cell.flags & BIOLOGY_CONSTRUCTOR) != 0 && cell.constructorGeneIndex < genome.geneCount)
        {
            cell.flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
            cell.constructorNodeCount = ranges[genome.geneStart + cell.constructorGeneIndex].nodeCount;
        }
    }
}

inline float mutateGenomeNodeRemovals(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    thread RandomState& random)
{
    auto trim = genome.rates.structural[2];
    auto remove = genome.rates.structural[3];
    if (trim <= 0 && remove <= 0 && genome.rates.structural[0] <= 0 && genome.rates.structural[1] <= 0)
    {
        return 0;
    }
    float total = 0;
    if (trim > 0)
    {
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            device auto& range = ranges[genome.geneStart + i];
            if (range.nodeCount > 1 && genomeRandom(random) < trim)
            {
                auto position = genomeRandom(random) < 0.5f ? 0u : range.nodeCount - 1u;
                removeGenomeNode(range, nodes, constructors, position);
                total += 1;
            }
        }
    }
    if (remove > 0)
    {
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            device auto& range = ranges[genome.geneStart + i];
            for (uint remaining = range.nodeCount; remaining > 0; --remaining)
            {
                if (range.nodeCount > 1 && genomeRandom(random) < remove)
                {
                    removeGenomeNode(range, nodes, constructors, remaining - 1u);
                    total += 1;
                }
            }
        }
    }
    refreshGenomeNodeLayout(genome, ranges, constructors, nodeCounts, genes, nodes, random, true);
    return total;
}

#include "GenomeGeneGrowthKernels.metal"
#include "GenomeGeneOrderKernels.metal"
#include "GenomeNodeSectionKernels.metal"
#include "GenomeRepeatKernels.metal"

kernel void mutateConstructorGenomes(
    device const CellStateData* cells [[buffer(0)]],
    device CreatureStateData* creatures [[buffer(1)]],
    device ConstructorGeneData* ranges [[buffer(2)]],
    device ConstructorNodeData* constructors [[buffer(3)]],
    device uint* nodeCounts [[buffer(4)]],
    device GenomeGeneData* genes [[buffer(5)]],
    device GenomeNodeTemplate* nodes [[buffer(6)]],
    device SignalEntryData* entries [[buffer(7)]],
    device GenomeStateData* genomes [[buffer(8)]],
    device uint* result [[buffer(9)]],
    device RandomState* randomStates [[buffer(10)]],
    device uint* graphScratch [[buffer(11)]],
    device SignalEntryData* mutableEntries [[buffer(12)]],
    device GenomeNodeTemplate* sectionNodes [[buffer(13)]],
    device ConstructorNodeData* sectionConstructors [[buffer(14)]],
    device const GenomeMutationJob* jobs [[buffer(15)]],
    device const uint* readyIndices [[buffer(16)]],
    constant GenomeAllocationParameters& arguments [[buffer(17)]],
    uint index [[thread_position_in_grid]])
{
    if (index != 0)
    {
        return;
    }
    for (uint ready = 0; ready < readyIndices[0]; ++ready)
    {
        auto i = readyIndices[1u + ready];
        auto cell = cells[i];
        if (cell.constructorReady == 0 || (cell.constructorGeneIndex != 0 && cell.constructorSeparation == 0)
            || cell.creatureIndex >= arguments.creatureCount)
        {
            continue;
        }
        device auto& creature = creatures[cell.creatureIndex];
        if (creature.mutationState != BIOLOGY_NOT_MUTATED)
        {
            creature.mutationState = BIOLOGY_MUTATED;
            continue;
        }
        if (result[0] >= arguments.genomeCapacity - arguments.genomeCount)
        {
            result[4] = 4;
            return;
        }
        auto job = jobs[result[0]];
        if (job.particleIndex != i || job.genomeIndex >= arguments.genomeCount || genomes[job.genomeIndex].id != creature.genomeId)
        {
            result[4] = 4;
            return;
        }
        auto source = genomes[job.genomeIndex];
        source.rates = job.rates;
        source.activeMutations = genomeHasActiveMutations(source.rates);
        auto destination = arguments.genomeCount + result[0];
        auto geneStart = arguments.geneCount + result[1];
        auto nodeStart = arguments.nodeCount + result[2];
        auto entryStart = arguments.entryCount + result[3];
        if (destination >= arguments.genomeCapacity
            || ulong(geneStart) + source.geneCount > arguments.geneCapacity
            || ulong(nodeStart) + source.nodeCount > arguments.nodeCapacity
            || ulong(entryStart) + source.entryCount > arguments.entryCapacity)
        {
            result[4] = 2;
            return;
        }
        if (arguments.firstId == 0 || ulong(result[0]) > ~ulong(0) - arguments.firstId)
        {
            result[4] = 1;
            return;
        }
        for (uint j = 0; j < source.geneCount; ++j)
        {
            auto old = source.geneStart + j;
            auto next = geneStart + j;
            ranges[next] = ranges[old];
            ranges[next].nodeStart = nodeStart + ranges[old].nodeStart - source.nodeStart;
            nodeCounts[next] = nodeCounts[old];
            genes[next] = genes[old];
            genes[next].genomeStart = geneStart;
            genes[next].ancestorGeneIndex = j;
            genes[next].newGeneOrdinal = 0;
        }
        auto mutableEntryStart = entryStart;
        for (uint j = 0; j < source.nodeCount; ++j)
        {
            auto old = source.nodeStart + j;
            auto next = nodeStart + j;
            constructors[next] = constructors[old];
            nodes[next] = nodes[old];
            if (nodes[next].signal.type == SIGNAL_MEMORY_CELL)
            {
                auto original = nodes[next].signal.entryStart;
                for (uint k = 0; k < MEMORY_ENTRY_LIMIT; ++k)
                {
                    mutableEntries[mutableEntryStart - arguments.entryCount + k] = entries[original + k];
                }
                nodes[next].signal.entryStart = mutableEntryStart;
                mutableEntryStart += MEMORY_ENTRY_LIMIT;
            }
        }
        auto clone = source;
        clone.id = arguments.firstId + ulong(result[0]);
        clone.ancestorId = source.id;
        clone.geneStart = geneStart;
        clone.nodeStart = nodeStart;
        clone.entryStart = entryStart;
        clone.entryCount = 0;
        RandomState random{job.randomState, job.randomIncrement};
        auto total = mutateGenomeNetworks(nodes + nodeStart, source.nodeCount, source.rates, random);
        total += mutateGenomeProperties(nodes + nodeStart, source.nodeCount, source.geneCount, mutableEntries, arguments.entryCount, source.rates, random);
        total += mutateGenomeGeometry(genes + geneStart, ranges + geneStart, nodes, source.geneCount, source.rates, random);
        total += mutateGenomeCellModes(nodes + nodeStart, source.nodeCount, source.rates.cellTypeMode, random);
        total += mutateGenomeCellTypes(clone, ranges, nodes, genes, random);
        total += mutateGenomeCustomization(nodes + nodeStart, source.nodeCount, source.rates.customization, arguments, random);
        total += mutateGenomeVoids(clone, ranges, constructors, nodes, genes, random);
        total += mutateGenomeConstructors(clone, ranges, constructors, nodes, random);
        total += mutateGenomeNodeGrowth(clone, ranges, constructors, nodes, mutableEntries, arguments, mutableEntryStart, graphScratch, random, result);
        if (result[4] != 0)
        {
            return;
        }
        total += mutateGenomeNodeRemovals(clone, ranges, constructors, nodeCounts, genes, nodes, random);
        for (uint phase = 0; phase < 2; ++phase)
        {
            total += mutateGenomeNodeSections(
                clone, ranges, constructors, nodeCounts, genes, nodes, sectionNodes, sectionConstructors, graphScratch, arguments, phase != 0, random, result);
            if (result[4] != 0)
            {
                return;
            }
        }
        total += mutateGenomeRepetitions(clone, ranges, constructors, nodeCounts, genes, nodes, graphScratch, arguments, random, result);
        if (result[4] != 0)
        {
            return;
        }
        total += mutateGenomeGeneGrowth(
            clone, ranges, constructors, nodeCounts, genes, nodes, mutableEntries, graphScratch, arguments, mutableEntryStart, random, result);
        if (result[4] != 0)
        {
            return;
        }
        total += mutateGenomeGeneOrder(
            clone, ranges, constructors, nodeCounts, genes, nodes, sectionNodes, sectionConstructors, graphScratch, arguments, random, result);
        if (result[4] != 0)
        {
            return;
        }
        for (uint j = 0; j < clone.nodeCount; ++j)
        {
            device auto& node = nodes[nodeStart + j];
            if (node.signal.type == SIGNAL_MEMORY_CELL)
            {
                auto target = entryStart + clone.entryCount;
                if (ulong(target) + MEMORY_ENTRY_LIMIT > arguments.entryCapacity)
                {
                    result[4] = 2;
                    return;
                }
                auto original = node.signal.entryStart;
                for (uint k = 0; k < MEMORY_ENTRY_LIMIT; ++k)
                {
                    entries[target + k] = original == INVALID_INDEX ? SignalEntryData{} : mutableEntries[original - arguments.entryCount + k];
                }
                node.signal.entryStart = target;
                clone.entryCount += MEMORY_ENTRY_LIMIT;
            }
        }
        auto delta = total / float(max(1u, clone.nodeCount));
        randomStates[i] = random;
        creature.accumulatedMutations += delta;
        creature.accumulatedMutationsInLineage += delta;
        if (creature.accumulatedMutationsInLineage > arguments.newLineageThreshold)
        {
            creature.lineageId = arguments.firstLineageId + result[5]++;
            creature.accumulatedMutationsInLineage = 0;
        }
        cleanConstructorGenome(clone, ranges, constructors, nodeCounts, genes, nodes, entries, graphScratch);
        genomes[destination] = clone;
        creature.genomeId = clone.id;
        creature.geneStart = geneStart;
        creature.geneCount = clone.geneCount;
        creature.mutationState = BIOLOGY_MUTATED;
        ++result[0];
        result[1] += clone.geneCount;
        result[2] += clone.nodeCount;
        result[3] += clone.entryCount;
    }
}

struct ConstructorBirthContext
{
    device Particle* particles;
    device ParticleProperties* properties;
    device Connection* connections;
    device CellStateData* cells;
    device CreatureStateData* creatures;
    device ObjectEnergy* energies;
    device SignalCellData* signals;
    device MuscleCellData* muscles;
    device uint* deletionFlags;
    device const atomic_uint* heads;
    device const GridEntry* grid;
    constant ConstructorBirthParameters* arguments;
};

struct ConstructorBirthIndices
{
    uint node;
    uint concatenation;
    uint branch;
    uint last;
};

inline ConstructorBirthIndices constructorBirthIndices(uint source, uint nodeCount, thread const ConstructorBirthContext& context)
{
    auto result = nextConstructorIndices(source, nodeCount, context.particles, context.connections, context.properties, context.energies, context.cells);
    return {result.x, result.y, result.z, result.w};
}

inline float2 constructorGapAngles(uint source, float deviation, thread const ConstructorBirthContext& context, thread RandomState& random)
{
    auto object = context.particles[source];
    if (object.connectionCount == 0)
    {
        auto draw = float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f;
        return float2(0, draw * 360.0f);
    }
    auto world = context.arguments->functions.biology.physics.worldSize;
    auto angle = angleOfVector(wrapDirection(context.particles[context.connections[object.connectionStart].particleIndex].position - object.position, world));
    uint selected = 0;
    float largest = 0;
    float origin = 0;
    for (uint i = 1; i <= object.connectionCount; ++i)
    {
        auto difference = context.connections[object.connectionStart + i % object.connectionCount].angleFromPrevious;
        if (difference > largest)
        {
            largest = difference;
            selected = i % object.connectionCount;
            origin = angle;
        }
        angle += difference;
    }
    auto span = context.connections[object.connectionStart + selected].angleFromPrevious;
    for (uint i = 0; i + 1u < object.connectionCount; ++i)
    {
        if (deviation > span / 2.0f)
        {
            deviation -= span / 2.0f;
            selected = (selected + 1u) % object.connectionCount;
            origin += span;
            span = context.connections[object.connectionStart + selected].angleFromPrevious;
            deviation -= span / 2.0f;
        }
        if (deviation < -span / 2.0f)
        {
            deviation += span / 2.0f;
            selected = (selected + object.connectionCount - 1u) % object.connectionCount;
            span = context.connections[object.connectionStart + selected].angleFromPrevious;
            deviation += span / 2.0f;
            origin -= span;
        }
    }
    auto reference = span / 2.0f + deviation;
    if (reference > 360.0f)
    {
        reference -= 360.0f;
    }
    reference = max(30.0f, min(span - 30.0f, reference));
    return float2(reference, origin + reference);
}

inline void constructorRestoreMuscle(uint index, thread const ConstructorBirthContext& context, bool restoreAngle = true)
{
    if (context.properties[index].type != CELL_PARTICLE || context.signals[index].type != SIGNAL_MUSCLE_CELL
        || context.muscles[index].mode > MUSCLE_ANGLE_BENDING)
        {
        return;
    }
    context.cells[index].frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
    auto muscle = context.particles[index];
    if (!restoreAngle || muscle.connectionCount == 0 || context.muscles[index].initialValue == BIOLOGY_UNSET_FRONT_ANGLE)
    {
        return;
    }
    auto pivotIndex = context.connections[muscle.connectionStart].particleIndex;
    auto pivot = context.particles[pivotIndex];
    for (uint i = 0; i < pivot.connectionCount; ++i)
    {
        if (context.connections[pivot.connectionStart + i].particleIndex != index)
        {
            continue;
        }
        device auto& angle = context.connections[pivot.connectionStart + i].angleFromPrevious;
        device auto& next = context.connections[pivot.connectionStart + (i + 1u) % pivot.connectionCount].angleFromPrevious;
        auto difference = context.muscles[index].initialValue - angle;
        auto available = max(0.0f, next - 1.0e-4f);
        if (difference > available)
        {
            angle += available;
            next -= available;
        }
        else
        {
            angle = context.muscles[index].initialValue;
            next -= difference;
        }
        context.muscles[index].initialValue = BIOLOGY_UNSET_FRONT_ANGLE;
        break;
    }
}

inline bool constructorInRange(float2 position, uint source, uint other, float radius, thread const ConstructorBirthContext& context)
{
    return precise::length(context.particles[other].position - position) <= radius
        && ((context.particles[source].flags ^ context.particles[other].flags) & DETACHED_PARTICLE) == 0;
}

inline uint constructorGridHead(int2 position, thread const ConstructorBirthContext& context)
{
    constant auto& physics = context.arguments->functions.biology.physics;
    auto slot = wrapCell(position.x, physics.gridWidth) + wrapCell(position.y, physics.gridHeight) * physics.gridWidth;
    return atomic_load_explicit(&context.heads[slot], memory_order_relaxed);
}

inline bool constructorCrossing(uint source, float2 position, thread const ConstructorBirthContext& context)
{
    auto radius = context.arguments->connectingDistance[context.properties[source].color];
    auto extent = int(ceil(radius));
    auto center = int2(floor(position));
    for (int y = -extent; y <= extent; ++y)
    {
        for (int x = -extent; x <= extent; ++x)
        {
            auto entry = constructorGridHead(center + int2(x, y), context);
            for (uint level = 0; level < 10u && entry != INVALID_INDEX; ++level)
            {
                auto record = context.grid[entry];
                auto other = record.particleIndex;
                entry = record.next;
                if (other == source || !constructorInRange(position, source, other, radius, context))
                {
                    continue;
                }
                auto object = context.particles[other];
                for (uint i = 0; i < object.connectionCount; ++i)
                {
                    auto target = context.connections[object.connectionStart + i].particleIndex;
                    if (sensorSegmentsCross(context.particles[source].position, position, object.position, context.particles[target].position))
                    {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

inline uint constructorAdditionalTargets(
    uint source,
    uint last,
    float2 position,
    uint concatenation,
    thread const GenomeNodeTemplate& node,
    uint required,
    thread uint* targets,
    thread const ConstructorBirthContext& context)
{
    uint found = 0;
    auto center = int2(floor(position));
    for (int y = -5; y <= 5 && found < required; ++y)
    {
        for (int x = -5; x <= 5 && found < required; ++x)
        {
            auto entry = constructorGridHead(center + int2(x, y), context);
            for (uint level = 0; level < 10u && entry != INVALID_INDEX && found < required; ++level)
            {
                auto record = context.grid[entry];
                auto other = record.particleIndex;
                entry = record.next;
                if (other == source || context.properties[other].type != CELL_PARTICLE || !constructorInRange(position, source, other, 5.0f, context)
                    || (context.cells[other].state != BIOLOGY_UNDER_CONSTRUCTION && context.cells[other].activationTime == 0)
                    || context.cells[other].creatureIndex != context.cells[last].creatureIndex
                    || context.properties[other].constructionId != context.properties[last].constructionId)
                    {
                    continue;
                }
                for (uint i = 0; i < required; ++i)
                {
                    if (targets[i] == INVALID_INDEX && context.cells[other].nodeIndex == uint(node.requiredNodeIds[i])
                        && context.cells[other].concatenationIndex == concatenation)
                        {
                        targets[i] = other;
                        ++found;
                        break;
                    }
                }
            }
        }
    }
    return found;
}

inline LocalConnections constructorConnections(uint index, thread const ConstructorBirthContext& context)
{
    LocalConnections result;
    result.count = context.particles[index].connectionCount;
    auto start = context.particles[index].connectionStart;
    for (uint i = 0; i < result.count; ++i)
    {
        result.values[i] = context.connections[start + i];
        result.deletions[i] = context.deletionFlags[start + i];
    }
    return result;
}

inline bool constructorInsert(
    thread LocalConnections& list,
    uint source,
    uint target,
    float distance,
    float reference,
    bool absolute,
    thread const ConstructorBirthContext& context)
{
    if (list.count >= CONNECTION_LIMIT)
    {
        return false;
    }
    if (list.count == 0)
    {
        auto delta =
            wrapDirection(context.particles[target].position - context.particles[source].position, context.arguments->functions.biology.physics.worldSize);
        list.values[0] = {target, !absolute && distance == 0 ? precise::length(delta) : distance, 360.0f};
        list.deletions[0] = 0;
        list.count = 1;
        return true;
    }
    uint insertion = 0;
    float angle = 0;
    if (absolute)
    {
        reference = normalizedAngle(reference, 0.0f);
        if (reference < 1.0e-4f)
        {
            reference = 360.0f;
        }
        float sum = 0;
        for (uint i = 1; i <= list.count; ++i)
        {
            auto next = sum + list.values[i % list.count].angleFromPrevious;
            if (reference > sum + 1.0e-4f && reference <= next + 1.0e-4f)
            {
                insertion = i;
                angle = min(reference, next) - sum;
                break;
            }
            sum = next;
        }
        if (insertion == 0)
        {
            return false;
        }
    }
    else
    {
        auto world = context.arguments->functions.biology.physics.worldSize;
        auto origin = context.particles[source].position;
        auto delta = wrapDirection(context.particles[target].position - origin, world);
        if (distance == 0)
        {
            distance = precise::length(delta);
        }
        auto direction = angleOfVector(delta);
        if (list.count == 1)
        {
            auto previous = angleOfVector(wrapDirection(context.particles[list.values[0].particleIndex].position - origin, world));
            angle = reference != 0 ? reference : normalizedAngle(direction - previous, 0.0f);
            if (angle < 0)
            {
                angle += 360.0f;
            }
            if (abs(angle) < 1.0e-4f || abs(angle - 360.0f) < 1.0e-4f || abs(angle + 360.0f) < 1.0e-4f)
            {
                return false;
            }
            list.values[0].angleFromPrevious = 360.0f - angle;
            list.values[1] = {target, distance, angle};
            list.deletions[1] = 0;
            list.count = 2;
            return true;
        }
        float previous = 0;
        float next = 0;
        for (; insertion < list.count; ++insertion)
        {
            previous =
                angleOfVector(wrapDirection(context.particles[list.values[(insertion + list.count - 1u) % list.count].particleIndex].position - origin, world));
            next = angleOfVector(wrapDirection(context.particles[list.values[insertion].particleIndex].position - origin, world));
            if (isAngleInBetween(previous, next, direction))
            {
                break;
            }
        }
        if (insertion == list.count)
        {
            return false;
        }
        auto span = normalizedAngle(next - previous, 0.0f);
        angle =
            min(reference != 0 ? reference : list.values[insertion].angleFromPrevious * (span != 0 ? normalizedAngle(direction - previous, 0.0f) / span : 0.5f),
                list.values[insertion].angleFromPrevious);
        if (angle < 1.0e-4f)
        {
            return false;
        }
        if (insertion == 0)
        {
            insertion = list.count;
        }
    }
    auto gap = list.values[insertion % list.count].angleFromPrevious;
    for (uint i = list.count; i > insertion; --i)
    {
        list.values[i] = list.values[i - 1u];
        list.deletions[i] = list.deletions[i - 1u];
    }
    list.values[insertion] = {target, distance, angle};
    list.deletions[insertion] = 0;
    list.values[(insertion + 1u) % (list.count + 1u)].angleFromPrevious = gap - angle;
    ++list.count;
    return true;
}

inline bool
constructorConnect(uint first, uint second, float distance, float firstAngle, float secondAngle, bool absolute, thread const ConstructorBirthContext& context)
{
    auto a = constructorConnections(first, context);
    auto b = constructorConnections(second, context);
    if (!constructorInsert(a, first, second, distance, firstAngle, absolute, context)
        || !constructorInsert(b, second, first, distance, secondAngle, absolute, context))
        {
        return false;
    }
    for (uint endpoint = 0; endpoint < 2; ++endpoint)
    {
        auto index = endpoint == 0 ? first : second;
        auto row = endpoint == 0 ? a : b;
        auto start = context.particles[index].connectionStart;
        for (uint i = 0; i < row.count; ++i)
        {
            context.connections[start + i] = row.values[i];
            context.deletionFlags[start + i] = row.deletions[i];
        }
        context.particles[index].connectionCount = row.count;
    }
    return true;
}

inline uint constructorOffspring(uint source, uint last, thread const ConstructorBirthContext& context, device uint* result)
{
    device auto& cell = context.cells[source];
    auto cached = cell.constructorOffspringIndex;
    if (cached != INVALID_INDEX && (last != INVALID_INDEX || context.creatures[cached].numCells == 0))
    {
        return cached;
    }
    if (cell.constructorGeneIndex != 0 && cell.constructorSeparation == 0)
    {
        cell.constructorOffspringIndex = cell.creatureIndex;
        return cell.creatureIndex;
    }
    if (last != INVALID_INDEX)
    {
        cell.constructorOffspringIndex = context.cells[last].creatureIndex;
        return cell.constructorOffspringIndex;
    }
    constant auto& arguments = *context.arguments;
    auto destination = arguments.functions.biology.creatureCount + result[10];
    if (destination >= arguments.creatureCapacity)
    {
        result[2] |= 8u;
        return INVALID_INDEX;
    }
    if (arguments.firstId == 0 || ulong(result[13]) > ~ulong(0) - arguments.firstId)
    {
        result[2] |= 1u;
        return INVALID_INDEX;
    }
    device auto& parent = context.creatures[cell.creatureIndex];
    device auto& clone = context.creatures[destination];
    clone.id = arguments.firstId + ulong(result[13]++);
    clone.headUpdateId = parent.headUpdateId;
    atomic_store_explicit(&clone.hostConfirmed, 1u, memory_order_relaxed);
    clone.frontAngle = parent.frontAngle;
    atomic_store_explicit(&clone.active, 0u, memory_order_relaxed);
    clone.lineageId = parent.lineageId;
    clone.numCells = 0;
    clone.ancestorId = parent.id;
    clone.genomeId = parent.genomeId;
    clone.generation = parent.generation + 1u;
    clone.mutationState = BIOLOGY_NOT_MUTATED;
    clone.accumulatedMutations = parent.accumulatedMutations;
    clone.accumulatedMutationsInLineage = parent.accumulatedMutationsInLineage;
    clone.nextConstructionId = parent.nextConstructionId;
    clone.resistanceToInjection = parent.resistanceToInjection;
    clone.geneStart = parent.geneStart;
    clone.geneCount = parent.geneCount;
    clone.constructorInflowCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
    atomic_store_explicit(&clone.constructorInflowLock, 0u, memory_order_relaxed);
    clone.constructorPadding = 0;
    ++result[10];
    cell.constructorOffspringIndex = destination;
    return destination;
}

inline void constructorDetachHost(uint source, uint slot, thread const ConstructorBirthContext& context)
{
    device auto& host = context.particles[source];
    auto relative = slot - host.connectionStart;
    auto angle = context.connections[slot].angleFromPrevious;
    for (uint i = relative; i + 1u < host.connectionCount; ++i)
    {
        context.connections[host.connectionStart + i] = context.connections[host.connectionStart + i + 1u];
        context.deletionFlags[host.connectionStart + i] = context.deletionFlags[host.connectionStart + i + 1u];
    }
    --host.connectionCount;
    if (host.connectionCount != 0)
    {
        context.connections[host.connectionStart + relative % host.connectionCount].angleFromPrevious += angle;
    }
}

kernel void constructSameCreatureCells(
    device Particle* particles [[buffer(0)]],
    device ParticleProperties* properties [[buffer(1)]],
    device Connection* connections [[buffer(2)]],
    device CellStateData* cells [[buffer(3)]],
    device CreatureStateData* creatures [[buffer(4)]],
    device ObjectEnergy* energies [[buffer(5)]],
    device NeuralNetworkData* networks [[buffer(6)]],
    device NeuralStateData* neural [[buffer(7)]],
    device SignalCellData* signals [[buffer(8)]],
    device SignalEntryData* entries [[buffer(9)]],
    device SensorCellData* sensors [[buffer(10)]],
    device MuscleCellData* muscles [[buffer(11)]],
    device RandomState* randomStates [[buffer(12)]],
    device const ConstructorGeneData* ranges [[buffer(13)]],
    device const GenomeGeneData* genes [[buffer(14)]],
    device const GenomeNodeTemplate* templates [[buffer(15)]],
    device const SignalEntryData* templateEntries [[buffer(16)]],
    device const atomic_uint* heads [[buffer(17)]],
    device const GridEntry* grid [[buffer(18)]],
    device uint* deletionFlags [[buffer(19)]],
    device uint* result [[buffer(20)]],
    device atomic_uint* added [[buffer(21)]],
    device uint* sensorIndices [[buffer(22)]],
    device SensorDetectionData* detections [[buffer(23)]],
    device atomic_uint* requests [[buffer(24)]],
    device const uint* readyIndices [[buffer(25)]],
    device uint* networkIndices [[buffer(26)]],
    device const uint* birthNetworkIndices [[buffer(27)]],
    constant ConstructorBirthParameters& arguments [[buffer(28)]],
    uint index [[thread_position_in_grid]])
{
    if (index != 0)
    {
        return;
    }
    ConstructorBirthContext context{particles, properties, connections, cells, creatures, energies, signals, muscles, deletionFlags, heads, grid, &arguments};
    auto original = arguments.functions.biology.physics.particleCount;
    auto world = arguments.functions.biology.physics.worldSize;
    for (uint ready = 0; ready < readyIndices[0]; ++ready)
    {
        auto source = readyIndices[1u + ready];
        if (properties[source].type != CELL_PARTICLE || cells[source].constructorReady == 0)
        {
            continue;
        }
        auto createsCreature = cells[source].constructorGeneIndex == 0 || cells[source].constructorSeparation != 0;
        if (createsCreature && (arguments.functions.constructionEnabled < 2u
            || creatures[cells[source].creatureIndex].mutationState != BIOLOGY_MUTATED))
        {
            result[2] |= 2u;
            continue;
        }
        auto parent = cells[source];
        auto indices = constructorBirthIndices(source, INVALID_INDEX, context);
        auto offspring = constructorOffspring(source, indices.last, context, result);
        if (offspring == INVALID_INDEX)
        {
            break;
        }
        device auto& creature = creatures[offspring];
        if (parent.constructorGeneIndex >= creature.geneCount)
        {
            continue;
        }
        auto geneIndex = creature.geneStart + parent.constructorGeneIndex;
        auto range = ranges[geneIndex];
        indices = constructorBirthIndices(source, range.nodeCount, context);
        if (indices.node >= range.nodeCount || indices.concatenation >= parent.constructorNumConcatenations
            || (parent.constructorSeparation == 0 && indices.branch >= parent.constructorBranchLimit))
        {
            continue;
        }
        auto node = templates[range.nodeStart + indices.node];
        auto gene = genes[geneIndex];
        if (gene.homogeneous != 0)
        {
            auto type = templates[range.nodeStart];
            node.signal = type.signal;
            node.sensor = type.sensor;
            node.muscle = type.muscle;
            node.cell.rawEnergyConductivity = type.cell.rawEnergyConductivity;
        }
        auto first = indices.node == 0 && indices.concatenation == 0;
        auto completed = indices.node + 1u == range.nodeCount && indices.concatenation + 1u == parent.constructorNumConcatenations;
        auto separation = completed && parent.constructorSeparation != 0;
        auto angle = node.shapeAngle;
        if (first)
        {
            angle = indices.branch == 0 ? parent.constructorAngle : 0.0f;
        }
        else if ((node.flags & (GENOME_FIRST_NODE | GENOME_LAST_NODE)) != 0)
        {
            angle = node.referenceAngle;
        }
        auto required = (node.flags & (GENOME_FIRST_NODE | GENOME_LAST_NODE)) == (GENOME_FIRST_NODE | GENOME_LAST_NODE) ? 0u : node.shapeConnections;
        uint targets[3] = {INVALID_INDEX, INVALID_INDEX, INVALID_INDEX};
        auto object = particles[source];
        float2 position;
        float reference = 0;
        auto random = randomStates[source];
        if (first)
        {
            if (object.connectionCount >= CONNECTION_LIMIT)
            {
                neural[source].activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL] = 0;
                continue;
            }
            auto angles = constructorGapAngles(source, angle, context, random);
            randomStates[source] = random;
            reference = angles.x;
            position = object.position + sensorDirection(angles.y) / 2.0f;
            if (constructorCrossing(source, position, context))
            {
                neural[source].activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL] = 0;
                continue;
            }
        }
        else
        {
            if (indices.last == INVALID_INDEX)
            {
                result[2] |= 4u;
                continue;
            }
            position = object.position + wrapDirection(particles[indices.last].position - object.position, world) / 2.0f;
            if (constructorAdditionalTargets(source, indices.last, position, indices.concatenation, node, required, targets, context) < required)
            {
                neural[source].activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL] = 0;
                continue;
            }
        }
        uint hostSlot = INVALID_INDEX;
        uint lastSlot = INVALID_INDEX;
        if (!first)
        {
            for (uint i = 0; i < particles[source].connectionCount; ++i)
            {
                if (connections[particles[source].connectionStart + i].particleIndex == indices.last)
                {
                    hostSlot = particles[source].connectionStart + i;
                }
            }
            for (uint i = 0; i < particles[indices.last].connectionCount; ++i)
            {
                if (connections[particles[indices.last].connectionStart + i].particleIndex == source)
                {
                    lastSlot = particles[indices.last].connectionStart + i;
                }
            }
            if (hostSlot == INVALID_INDEX || lastSlot == INVALID_INDEX)
            {
                result[2] |= 4u;
                break;
            }
        }
        auto normal = arguments.functions.normalEnergy[properties[source].color];
        float reserved = 0;
        if (parent.constructorProvideEnergy == 1 && (node.cell.flags & BIOLOGY_CONSTRUCTOR) != 0 && node.cell.constructorGeneIndex != 0
            && node.cell.constructorGeneIndex < creature.geneCount)
            {
            auto reached = ranges[creature.geneStart + node.cell.constructorGeneIndex];
            auto count = ulong(node.cell.constructorProvideEnergy == 1 ? reached.transitiveCells : reached.nodeCount);
            auto branches = node.cell.constructorSeparation != 0 ? 1u : node.cell.constructorBranchLimit;
            auto concatenations =
                node.cell.constructorNumConcatenations == 0x7fffffffu ? 1u : uint(max(1, as_type<int>(node.cell.constructorNumConcatenations)));
            reserved = float(min(count * ulong(branches) * ulong(concatenations), 1000000ul)) * normal;
        }
        auto needed = normal + reserved;
        if (parent.constructorProvideEnergy != 2 && parent.constructorReservedEnergy + max(0.0f, energies[source].usableEnergy - normal) < needed)
        {
            auto color = properties[source].color;
            auto allowed = arguments.functions.inflowRates[color] > 0;
            if (allowed && arguments.functions.onlyFirstOffspring[color] != 0 && createsCreature)
            {
                device auto& hostCreature = creatures[parent.creatureIndex];
                auto claimant = hostCreature.constructorInflowCellId;
                allowed = parent.constructorCurrentOffspring == 0 && (claimant == BIOLOGY_NO_CONSTRUCTED_CELL || claimant == energies[source].id);
                if (allowed)
                {
                    hostCreature.constructorInflowCellId = energies[source].id;
                }
            }
            auto available = parent.constructorReservedEnergy + max(0.0f, energies[source].usableEnergy - normal);
            if (allowed && available >= needed * arguments.functions.inflowThresholds[color])
            {
                cells[source].constructorEnergyNeeded = 1;
                atomic_fetch_add_explicit(&requests[color], 1u, memory_order_relaxed);
            }
            neural[source].activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL] = 0;
            continue;
        }
        auto destination = original + result[0];
        auto memory = node.signal.type == SIGNAL_MEMORY_CELL;
        auto entryStart = arguments.entryStart + result[1];
        if (destination >= arguments.objectCapacity || (memory && ulong(entryStart) + MEMORY_ENTRY_LIMIT > arguments.entryCapacity))
        {
            result[2] |= 8u;
            break;
        }
        if (arguments.firstId == 0 || ulong(result[13]) > ~ulong(0) - arguments.firstId)
        {
            result[2] |= 1u;
            break;
        }
        if (parent.constructorProvideEnergy != 2)
        {
            auto fromReserve = min(parent.constructorReservedEnergy, needed);
            cells[source].constructorReservedEnergy -= fromReserve;
            energies[source].usableEnergy -= needed - fromReserve;
        }
        if (first)
        {
            for (uint i = 0; i < object.connectionCount; ++i)
            {
                auto neighbor = connections[object.connectionStart + i].particleIndex;
                auto pivoting = particles[neighbor].connectionCount != 0 && connections[particles[neighbor].connectionStart].particleIndex == source;
                constructorRestoreMuscle(neighbor, context, pivoting);
                if (pivoting && properties[neighbor].type == CELL_PARTICLE && signals[neighbor].type == SIGNAL_MUSCLE_CELL
                    && muscles[neighbor].mode <= MUSCLE_ANGLE_BENDING)
                {
                    auto angles = constructorGapAngles(source, angle, context, random);
                    reference = angles.x;
                    position = object.position + sensorDirection(angles.y) / 2.0f;
                }
            }
        }
        else
        {
            constructorRestoreMuscle(
                indices.last,
                context,
                particles[indices.last].connectionCount != 0 && connections[particles[indices.last].connectionStart].particleIndex == source);
            constructorRestoreMuscle(source, context, object.connectionCount != 0 && connections[object.connectionStart].particleIndex == indices.last);
        }
        auto id = arguments.firstId + ulong(result[13]++);
        auto constructionId = first ? (creature.nextConstructionId++ & 65535u) : properties[indices.last].constructionId;
        auto newborn = node.cell;
        newborn.creatureIndex = offspring;
        newborn.concatenationIndex = indices.concatenation;
        newborn.branchIndex = indices.branch;
        newborn.headUpdateId = creature.headUpdateId;
        newborn.constructorReservedEnergy = reserved;
        if (createsCreature && (node.flags & GENOME_FIRST_NODE) != 0)
        {
            newborn.flags |= BIOLOGY_HEAD_CELL;
        }
        if (!first && cells[indices.last].state == BIOLOGY_DYING)
        {
            newborn.state = BIOLOGY_DYING;
        }
        if ((node.flags & GENOME_LAST_NODE) != 0)
        {
            newborn.state = BIOLOGY_BEING_ACTIVATED;
        }
        if (parent.constructorProvideEnergy == 2 && (newborn.flags & BIOLOGY_CONSTRUCTOR) != 0 && newborn.constructorGeneIndex != 0
            && newborn.constructorGeneIndex < creature.geneCount && (newborn.constructorSeparation == 0 || newborn.constructorProvideEnergy == 1))
            {
            newborn.constructorProvideEnergy = 2;
        }
        particles[destination] = {wrapPosition(position, world), object.velocity, gene.stiffness, 0, destination * CONNECTION_LIMIT, 0};
        properties[destination] = {CELL_PARTICLE, uint(creature.id), uint(creature.id >> 32), constructionId, node.color};
        cells[destination] = newborn;
        energies[destination] =
        {
            0,
            (node.signal.type == SIGNAL_DIGESTOR_CELL ? uint(ENERGY_DIGESTOR) : 0u)
                | (newborn.state == BIOLOGY_UNDER_CONSTRUCTION ? uint(ENERGY_UNDER_CONSTRUCTION) : 0u),
            normal,
            0,
            id};
        auto networkIndex = birthNetworkIndices[result[0]];
        networkIndices[destination] = networkIndex;
        networks[networkIndex] = node.network;
        neural[destination] = NeuralStateData{};
        signals[destination] = node.signal;
        packedCell(sensors, destination) = node.sensor;
        packedCell(sensors, destination).minNumCells = min(node.sensor.minNumCells, 65535u);
        packedCell(sensors, destination).maxNumCells = min(node.sensor.maxNumCells, 65535u);
        muscles[destination] = node.muscle;
        if (memory)
        {
            signals[destination].entryStart = entryStart;
            for (uint i = 0; i < MEMORY_ENTRY_LIMIT; ++i)
            {
                entries[entryStart + i] = templateEntries[node.signal.entryStart + i];
            }
            result[1] += MEMORY_ENTRY_LIMIT;
        }
        for (uint i = 0; i < CONNECTION_LIMIT; ++i)
        {
            connections[destination * CONNECTION_LIMIT + i] = {INVALID_INDEX, 0, 0};
            deletionFlags[destination * CONNECTION_LIMIT + i] = 0;
        }
        cells[source].lastConstructedCellId = id;
        neural[source].activity.signals[CONSTRUCTOR_SUCCESS_CHANNEL] = 1;
        bool structuralDeletion = false;
        if (first)
        {
            if (!separation && !constructorConnect(source, destination, gene.connectionDistance, reference, 0, false, context))
            {
                cells[destination].flags |= BIOLOGY_STRUCTURAL_DELETION;
                structuralDeletion = true;
            }
        }
        else
        {
            connections[lastSlot].particleIndex = destination;
            connections[lastSlot].distance = gene.connectionDistance;
            if (separation)
            {
                particles[destination].connectionCount = 1;
                connections[destination * CONNECTION_LIMIT] = {indices.last, gene.connectionDistance, 360.0f};
                constructorDetachHost(source, hostSlot, context);
            }
            else
            {
                connections[hostSlot].particleIndex = destination;
                connections[hostSlot].distance = min(1.0f, gene.connectionDistance);
                particles[destination].connectionCount = 2;
                connections[destination * CONNECTION_LIMIT] = {source, min(1.0f, gene.connectionDistance), 180.0f + angle};
                connections[destination * CONNECTION_LIMIT + 1u] = {indices.last, gene.connectionDistance, 180.0f - angle};
            }
        }
        uint connected = 0;
        for (uint i = 0; i < required && connected < required; ++i)
        {
            if (targets[i] != INVALID_INDEX
                && constructorConnect(
                    destination, targets[i], gene.connectionDistance, node.requiredAngles1[i] - angle + (separation ? 180.0f + angle : 0.0f),
                    node.requiredAngles2[i], true, context))
                    {
                ++connected;
            }
        }
        if (!structuralDeletion)
        {
            atomic_fetch_add_explicit(added, (separation ? 0u : 2u) + 2u * connected, memory_order_relaxed);
            ++creature.numCells;
        }
        if (createsCreature)
        {
            atomic_store_explicit(&creature.hostConfirmed, 1u, memory_order_relaxed);
            if (completed)
            {
                cells[source].constructorCurrentOffspring = (parent.constructorCurrentOffspring + 1u) & 65535u;
                if (parent.constructorProvideEnergy == 2)
                {
                    cells[source].constructorProvideEnergy = 0;
                }
                cells[source].constructorOffspringIndex = INVALID_INDEX;
                if (arguments.functions.preview != 0)
                {
                    particles[source].position.y += 66.0f;
                }
            }
        }
        ++result[0];
        if (node.signal.type == SIGNAL_SENSOR_CELL)
        {
            auto sensor = arguments.sensorCount + result[3]++;
            sensorIndices[sensor] = destination;
            for (uint i = 0; i < SENSOR_TAG_LIMIT; ++i)
            {
                detections[sensor * SENSOR_TAG_LIMIT + i] = {INVALID_INDEX, 0, 0, 0};
            }
        }
        if (node.signal.type == SIGNAL_ATTACKER_CELL)
        {
            ++result[4];
        }
        if (node.signal.type == SIGNAL_INJECTOR_CELL)
        {
            ++result[5];
        }
        if (node.signal.type == SIGNAL_MUSCLE_CELL)
        {
            ++result[6];
        }
        if (node.signal.type == SIGNAL_COMMUNICATOR_CELL)
        {
            if (node.signal.mode == COMMUNICATOR_SENDER)
            {
                ++result[7];
                result[9] = max(result[9], node.signal.senderRange);
            }
            else
            {
                ++result[8];
            }
        }
    }
}

kernel void initializeConstructorBirthState(
    device const ObjectEnergy* energies [[buffer(0)]],
    device const SignalCellData* signals [[buffer(1)]],
    device RandomState* random [[buffer(2)]],
    device RandomState* removal [[buffer(3)]],
    device RandomState* radiation [[buffer(4)]],
    device RandomState* sensor [[buffer(5)]],
    device RandomState* attacker [[buffer(6)]],
    device RandomState* injector [[buffer(7)]],
    device RandomState* muscle [[buffer(8)]],
    device AttackerResult* attackerResults [[buffer(9)]],
    device InjectorResult* injectorResults [[buffer(10)]],
    device MuscleResult* muscleResults [[buffer(11)]],
    device float* densities [[buffer(12)]],
    device SphResult* sph [[buffer(13)]],
    device float2* boundary [[buffer(14)]],
    device float2* initial [[buffer(15)]],
    device float2* updated [[buffer(16)]],
    device uint* forceFlags [[buffer(17)]],
    device atomic_uint* locks [[buffer(18)]],
    device uint* voidExecuted [[buffer(19)]],
    device uint* reconnectors [[buffer(20)]],
    device const SensorCellData* sensorStorage [[buffer(21)]],
    constant ConstructorBirthParameters& arguments [[buffer(22)]],
    uint index [[thread_position_in_grid]])
{
    auto destination = arguments.functions.biology.physics.particleCount + index;
    auto id = energies[destination].id;
    auto seed = arguments.randomSeed;
    random[destination] = makeRandom(seed ^ id, id);
    if ((arguments.featureFlags & BIRTH_REMOVAL) != 0)
    {
        removal[destination] = makeRandom(seed ^ id ^ 0x9fb21c651e98df25ull, id);
    }
    if ((arguments.featureFlags & BIRTH_RADIATION) != 0)
    {
        radiation[destination] = makeRandom(seed ^ id ^ 0x9e3779b97f4a7c15ull, id);
    }
    if ((arguments.featureFlags & BIRTH_SENSORS) != 0)
    {
        auto slot = packedCellSlot(sensorStorage, destination);
        if (slot >= PACKED_CELL_SHARED_SLOTS)
        {
            sensor[slot] = makeRandom(seed ^ id ^ 0xd1b54a32d192ed03ull, id);
        }
    }
    if ((arguments.featureFlags & BIRTH_ATTACKERS) != 0)
    {
        attacker[destination] = makeRandom(seed ^ id ^ 0x8cb92ba72f3d8dd7ull, id);
    }
    if ((arguments.featureFlags & BIRTH_INJECTORS) != 0)
    {
        injector[destination] = makeRandom(seed ^ id ^ 0x589965cc75374cc3ull, id);
    }
    if ((arguments.featureFlags & BIRTH_MUSCLES) != 0)
    {
        muscle[destination] = makeRandom(seed ^ id ^ 0xa24baed4963ee407ull, id);
    }
    attackerResults[destination] = AttackerResult{};
    injectorResults[destination] = InjectorResult{};
    muscleResults[destination] = MuscleResult{};
    densities[destination] = 1;
    sph[destination] = SphResult{};
    boundary[destination] = float2(0);
    initial[destination] = float2(0);
    updated[destination] = float2(0);
    forceFlags[destination] = 0;
    atomic_store_explicit(&locks[destination], 0u, memory_order_relaxed);
    if ((arguments.featureFlags & BIRTH_VOIDS) != 0)
    {
        voidExecuted[destination] = 0;
    }
    if ((arguments.featureFlags & BIRTH_RECONNECTORS) != 0)
    {
        reconnectors[destination] = INVALID_INDEX;
    }
}
