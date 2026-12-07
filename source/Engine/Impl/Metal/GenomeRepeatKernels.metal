inline uint genomeGreatestCommonDivisor(uint first, uint second)
{
    while (second != 0)
    {
        auto remainder = first % second;
        first = second;
        second = remainder;
    }
    return first;
}

inline float rollOutGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeNodeTemplate* nodes,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread RandomState& random,
    device uint* result)
{
    if (genome.rates.structural[6] <= 0)
    {
        return 0;
    }
    auto copies = scratch;
    auto injected = scratch + genome.geneCount;
    auto selected = scratch + 2u * genome.geneCount;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        copies[i] = 0;
        injected[i] = 0;
        selected[i] = genomeRandom(random) < genome.rates.structural[6];
    }
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto index = range.nodeStart + j;
            auto constructor = constructors[index];
            if (constructor.available != 0 && constructor.geneIndex < genome.geneCount && constructor.numConcatenations != 0x7fffffffu)
            {
                auto target = constructor.geneIndex;
                copies[target] = genomeGreatestCommonDivisor(copies[target], constructor.numConcatenations);
            }
            auto signal = nodes[index].signal;
            if (signal.type == SIGNAL_INJECTOR_CELL && signal.injectorGeneIndex < genome.geneCount)
            {
                injected[signal.injectorGeneIndex] = 1;
            }
        }
    }
    ulong reserved = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto count = ranges[genome.geneStart + i].nodeCount;
        if (selected[i] == 0 || injected[i] != 0 || count == 0 || copies[i] < 2 || ulong(count) * copies[i] > GENOME_MAX_MUTATED_NODES)
        {
            copies[i] = 1;
        }
        reserved += ulong(count) * copies[i];
    }
    if (ulong(genome.nodeStart) + reserved > arguments.nodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    auto newCount = uint(reserved);
    for (uint remaining = genome.geneCount; remaining > 0; --remaining)
    {
        auto index = remaining - 1u;
        device auto& range = ranges[genome.geneStart + index];
        reserved -= ulong(range.nodeCount) * copies[index];
        auto start = genome.nodeStart + uint(reserved);
        for (uint j = range.nodeCount; j > 0; --j)
        {
            nodes[start + j - 1u] = nodes[range.nodeStart + j - 1u];
            constructors[start + j - 1u] = constructors[range.nodeStart + j - 1u];
        }
        range.nodeStart = start;
    }
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto index = range.nodeStart + j;
            device auto& constructor = constructors[index];
            if (constructor.available != 0 && constructor.geneIndex < genome.geneCount && constructor.numConcatenations != 0x7fffffffu)
            {
                constructor.numConcatenations /= copies[constructor.geneIndex];
                nodes[index].cell.constructorNumConcatenations = constructor.numConcatenations;
            }
        }
    }
    auto added = newCount - genome.nodeCount;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        if (copies[i] < 2)
        {
            continue;
        }
        device auto& range = ranges[genome.geneStart + i];
        auto original = range.nodeCount;
        range.nodeCount *= copies[i];
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto index = range.nodeStart + j;
            if (j >= original)
            {
                nodes[index] = nodes[range.nodeStart + j % original];
                constructors[index] = constructors[range.nodeStart + j % original];
            }
            if (j % original == 0)
            {
                nodes[index].flags |= GENOME_RESTART_NODE;
            }
        }
    }
    genome.nodeCount = newCount;
    return float(added);
}

inline float compactGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeNodeTemplate* nodes,
    device uint* selected,
    thread RandomState& random)
{
    if (genome.rates.structural[7] <= 0)
    {
        return 0;
    }
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        selected[i] = genomeRandom(random) < genome.rates.structural[7];
    }
    uint removed = 0;
    for (uint target = 0; target < genome.geneCount; ++target)
    {
        if (selected[target] == 0)
        {
            continue;
        }
        device auto& range = ranges[genome.geneStart + target];
        uint prefix = 0;
        for (uint j = 1; j < range.nodeCount; ++j)
        {
            if ((nodes[range.nodeStart + j].flags & GENOME_RESTART_NODE) != 0)
            {
                prefix = j;
                break;
            }
        }
        if (prefix == 0 || range.nodeCount % prefix != 0)
        {
            continue;
        }
        auto copies = range.nodeCount / prefix;
        bool allowed = true;
        for (uint i = 0; i < genome.geneCount && allowed; ++i)
        {
            auto source = ranges[genome.geneStart + i];
            for (uint j = 0; j < source.nodeCount; ++j)
            {
                auto index = source.nodeStart + j;
                auto signal = nodes[index].signal;
                auto constructor = constructors[index];
                if ((signal.type == SIGNAL_INJECTOR_CELL && signal.injectorGeneIndex == target)
                    || (constructor.available != 0 && constructor.geneIndex == target && constructor.numConcatenations != 0x7fffffffu
                        && ulong(constructor.numConcatenations) * copies > GENOME_MAX_MUTATED_CONCATENATIONS))
                {
                    allowed = false;
                    break;
                }
            }
        }
        if (!allowed)
        {
            continue;
        }
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            auto source = ranges[genome.geneStart + i];
            for (uint j = 0; j < source.nodeCount; ++j)
            {
                auto index = source.nodeStart + j;
                device auto& constructor = constructors[index];
                if (constructor.available != 0 && constructor.geneIndex == target && constructor.numConcatenations != 0x7fffffffu)
                {
                    constructor.numConcatenations *= copies;
                    nodes[index].cell.constructorNumConcatenations = constructor.numConcatenations;
                }
            }
        }
        removed += range.nodeCount - prefix;
        range.nodeCount = prefix;
    }
    genome.nodeCount -= removed;
    return float(removed);
}

inline float mutateGenomeRepetitions(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread RandomState& random,
    device uint* result)
{
    if (genome.rates.structural[6] <= 0 && genome.rates.structural[7] <= 0)
    {
        return 0;
    }
    auto total = rollOutGenomeGenes(genome, ranges, constructors, nodes, scratch, arguments, random, result);
    if (result[4] != 0)
    {
        return total;
    }
    total += compactGenomeGenes(genome, ranges, constructors, nodes, scratch, random);
    refreshGenomeNodeLayout(genome, ranges, constructors, nodeCounts, genes, nodes, random, true);
    return total;
}
