inline float genomeConnectionWeight(thread RandomState& random)
{
    return GenomeDefaults::ConnectionWeight_Min + genomeRandom(random) * (GenomeDefaults::ConnectionWeight_Max - GenomeDefaults::ConnectionWeight_Min);
}

inline bool initializeGenomeNode(
    device GenomeNodeTemplate& node,
    uint color,
    uint geneCount,
    device SignalEntryData* entries,
    uint entryBase,
    uint entryCapacity,
    thread uint& nextEntry,
    thread RandomState& random)
{
    node = {};
    node.color = color;
    node.cell.state = BIOLOGY_UNDER_CONSTRUCTION;
    node.cell.frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
    node.cell.creatureIndex = INVALID_INDEX;
    node.cell.lastConstructedCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
    node.cell.constructorNodeCount = 1;
    node.cell.constructorNumConcatenations = 1;
    node.cell.constructorBranchLimit = 1;
    node.cell.constructorOffspringIndex = INVALID_INDEX;
    for (uint i = 0; i < NEURAL_OUTPUT_COUNT; ++i)
    {
        node.network.weights[i * NEURAL_INPUT_COUNT + i] = 32;
        node.network.activationFunctions[i] = NEURAL_IDENTITY;
    }
    node.network.connectionWeights[0] = 1;
    auto type = (nextRandom(random) & 0x7fffffffu) % (SIGNAL_CELL_TYPE_COUNT - 1u);
    if (type >= SIGNAL_VOID_CELL)
    {
        ++type;
    }
    resetGenomeCellType(node, type);
    setGenomeCellMode(node, random, false);
    if (type == SIGNAL_MEMORY_CELL)
    {
        if (ulong(nextEntry) + MEMORY_ENTRY_LIMIT > entryCapacity)
        {
            return false;
        }
        node.signal.entryStart = nextEntry;
        for (uint i = 0; i < MEMORY_ENTRY_LIMIT; ++i)
        {
            entries[nextEntry - entryBase + i] = {};
        }
        nextEntry += MEMORY_ENTRY_LIMIT;
    }
    if (genomeRandom(random) < 0.5f)
    {
        auto density = 1.0f / float(NEURAL_INPUT_COUNT);
        for (uint i = 0; i < NEURAL_OUTPUT_COUNT * NEURAL_INPUT_COUNT; ++i)
        {
            auto value = genomeRandom(random) < density ? -2.0f + 4.0f * genomeRandom(random) : 0.0f;
            node.network.weights[i] = char(int(round(value * 32.0f)));
        }
        for (uint i = 0; i < NEURAL_OUTPUT_COUNT; ++i)
        {
            node.network.biases[i] = genomeRandom(random) < density ? -2.0f + 4.0f * genomeRandom(random) : 0.0f;
            node.network.activationFunctions[i] = NEURAL_IDENTITY;
            if (genomeRandom(random) < density)
            {
                node.network.activationFunctions[i] = (nextRandom(random) & 0x7fffffffu) % NEURAL_ACTIVATION_COUNT;
            }
        }
        for (uint i = 0; i < CONNECTION_LIMIT; ++i)
        {
            node.network.connectionWeights[i] = genomeConnectionWeight(random);
        }
        GenomePropertyOperation operation{0, 0, true};
        float unused = 0;
        applyGenomeProperties(node, geneCount, entries, entryBase, operation, random, unused);
    }
    return true;
}

inline bool insertGenomeNode(
    thread GenomeStateData& genome,
    uint geneIndex,
    uint position,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeNodeTemplate* nodes,
    device SignalEntryData* entries,
    constant GenomeAllocationParameters& arguments,
    uint reservedEnd,
    thread uint& nextEntry,
    device uint* newLastNodes,
    thread RandomState& random)
{
    device auto& range = ranges[genome.geneStart + geneIndex];
    auto limit = geneIndex + 1u < genome.geneCount ? ranges[genome.geneStart + geneIndex + 1u].nodeStart : reservedEnd;
    if (ulong(range.nodeStart) + range.nodeCount >= limit)
    {
        return false;
    }
    uint color = 0;
    if (position > 0)
    {
        color = nodes[range.nodeStart + position - 1u].color;
    }
    else if (range.nodeCount > 0)
    {
        color = nodes[range.nodeStart].color;
    }
    else
    {
        color = (nextRandom(random) & 0x7fffffffu) % COLOR_COUNT;
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            auto other = ranges[genome.geneStart + i];
            if (other.nodeCount > 0)
            {
                color = nodes[other.nodeStart].color;
                break;
            }
        }
    }
    auto index = range.nodeStart + position;
    for (uint i = range.nodeStart + range.nodeCount; i > index; --i)
    {
        nodes[i] = nodes[i - 1u];
        constructors[i] = constructors[i - 1u];
    }
    if (!initializeGenomeNode(nodes[index], color, genome.geneCount, entries, arguments.entryCount, arguments.entryCapacity, nextEntry, random))
    {
        return false;
    }
    constructors[index] = {};
    auto last = position == range.nodeCount;
    ++range.nodeCount;
    ++genome.nodeCount;
    if (genomeRandom(random) < 0.5f)
    {
        if (last)
        {
            newLastNodes[geneIndex] = 1;
        }
        else
        {
            nodes[index + 1u].network.connectionWeights[1] = genomeConnectionWeight(random);
        }
    }
    return true;
}

inline uint maximumGenomeGeneNodes(uint count, thread const MutationRatesData& rates)
{
    if (count < GENOME_MAX_MUTATED_NODES && rates.structural[0] > 0)
    {
        ++count;
    }
    if (count < GENOME_MAX_MUTATED_NODES && rates.structural[1] > 0)
    {
        count = min(uint(GENOME_MAX_MUTATED_NODES), count * 2u + 1u);
    }
    return count;
}

inline float mutateGenomeNodeGrowth(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeNodeTemplate* nodes,
    device SignalEntryData* entries,
    constant GenomeAllocationParameters& arguments,
    thread uint& nextEntry,
    device uint* newLastNodes,
    thread RandomState& random,
    device uint* result)
{
    if (genome.rates.structural[0] <= 0 && genome.rates.structural[1] <= 0)
    {
        return 0;
    }
    ulong reserved = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        newLastNodes[i] = 0;
        reserved += maximumGenomeGeneNodes(ranges[genome.geneStart + i].nodeCount, genome.rates);
    }
    if (ulong(genome.nodeStart) + reserved > arguments.nodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    auto reservedEnd = genome.nodeStart + uint(reserved);
    for (uint remaining = genome.geneCount; remaining > 0; --remaining)
    {
        device auto& range = ranges[genome.geneStart + remaining - 1u];
        reserved -= maximumGenomeGeneNodes(range.nodeCount, genome.rates);
        auto start = genome.nodeStart + uint(reserved);
        for (uint j = range.nodeCount; j > 0; --j)
        {
            nodes[start + j - 1u] = nodes[range.nodeStart + j - 1u];
            constructors[start + j - 1u] = constructors[range.nodeStart + j - 1u];
        }
        range.nodeStart = start;
    }
    float total = 0;
    if (genome.rates.structural[0] > 0)
    {
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            auto range = ranges[genome.geneStart + i];
            if (range.nodeCount >= GENOME_MAX_MUTATED_NODES || genomeRandom(random) >= genome.rates.structural[0])
            {
                continue;
            }
            auto position = genomeRandom(random) < 0.5f ? 0u : range.nodeCount;
            if (!insertGenomeNode(genome, i, position, ranges, constructors, nodes, entries, arguments, reservedEnd, nextEntry, newLastNodes, random))
            {
                result[4] = 2;
                return total;
            }
            total += 1;
        }
    }
    if (genome.rates.structural[1] > 0)
    {
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            auto originalCount = ranges[genome.geneStart + i].nodeCount;
            for (uint remaining = originalCount + 1u; remaining > 0; --remaining)
            {
                if (ranges[genome.geneStart + i].nodeCount >= GENOME_MAX_MUTATED_NODES || genomeRandom(random) >= genome.rates.structural[1])
                {
                    continue;
                }
                if (!insertGenomeNode(genome, i, remaining - 1u, ranges, constructors, nodes, entries, arguments, reservedEnd, nextEntry, newLastNodes, random))
                {
                    result[4] = 2;
                    return total;
                }
                total += 1;
            }
        }
    }
    for (uint target = 0; target < genome.geneCount; ++target)
    {
        if (newLastNodes[target] == 0)
        {
            continue;
        }
        bool concatenated = false;
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            auto range = ranges[genome.geneStart + i];
            for (uint j = 0; j < range.nodeCount; ++j)
            {
                auto index = range.nodeStart + j;
                auto constructor = constructors[index];
                if (constructor.available == 0 || constructor.geneIndex != target)
                {
                    continue;
                }
                concatenated |= as_type<int>(constructor.numConcatenations) > 1;
                if (constructor.separation == 0)
                {
                    nodes[index].network.connectionWeights[1] = genomeConnectionWeight(random);
                    nodes[index].network.connectionWeights[2] = genomeConnectionWeight(random);
                }
            }
        }
        if (concatenated)
        {
            nodes[ranges[genome.geneStart + target].nodeStart].network.connectionWeights[1] = genomeConnectionWeight(random);
        }
    }
    return total;
}
