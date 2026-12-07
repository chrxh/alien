inline uint chooseGenomeConstructorNode(
    device const ConstructorGeneData& range,
    device const GenomeGeneData& gene,
    device const GenomeNodeTemplate* nodes,
    thread RandomState& random)
{
    if (range.nodeCount == 0 || (gene.homogeneous != 0 && nodes[range.nodeStart].signal.type == SIGNAL_VOID_CELL))
    {
        return INVALID_INDEX;
    }
    auto start = (nextRandom(random) & 0x7fffffffu) % range.nodeCount;
    if (gene.homogeneous != 0)
    {
        return range.nodeStart + start;
    }
    for (uint i = 0; i < range.nodeCount; ++i)
    {
        auto index = range.nodeStart + (start + i) % range.nodeCount;
        if (nodes[index].signal.type != SIGNAL_VOID_CELL)
        {
            return index;
        }
    }
    return INVALID_INDEX;
}

inline float addGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device SignalEntryData* entries,
    device uint* selected,
    constant GenomeAllocationParameters& arguments,
    thread uint& nextEntry,
    thread RandomState& random,
    device uint* result)
{
    if (genome.rates.structural[8] <= 0)
    {
        return 0;
    }
    auto oldCount = genome.geneCount;
    auto room = oldCount < GENOME_MAX_ADDED_GENES ? GENOME_MAX_ADDED_GENES - oldCount : 0u;
    uint added = 0;
    for (uint i = 0; i < oldCount; ++i)
    {
        if (genomeRandom(random) >= genome.rates.structural[8])
        {
            continue;
        }
        auto index = genome.geneStart + i;
        auto donor = chooseGenomeConstructorNode(ranges[index], genes[index], nodes, random);
        if (donor != INVALID_INDEX && added < room)
        {
            selected[added++] = donor;
        }
    }
    if (ulong(genome.geneStart) + oldCount + added > arguments.geneCapacity || ulong(genome.nodeStart) + genome.nodeCount + added > arguments.nodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    for (uint i = 0; i < added; ++i)
    {
        auto geneIndex = oldCount + i;
        auto nodeIndex = genome.nodeStart + genome.nodeCount + i;
        if (!initializeGenomeNode(
                nodes[nodeIndex], nodes[selected[i]].color, oldCount, entries, arguments.entryCount, arguments.entryCapacity, nextEntry, random))
        {
            result[4] = 2;
            return 0;
        }
        constructors[nodeIndex] = {};
        ranges[genome.geneStart + geneIndex] = {nodeIndex, 1, 0, 0};
        genes[genome.geneStart + geneIndex] = {1, 1, 0, 0, genome.geneStart, oldCount + added, geneIndex, INVALID_INDEX, i + 1u};
        auto donorIndex = selected[i];
        constructors[donorIndex] = {1, geneIndex, 1, 1, 0, 0};
        device auto& donor = nodes[donorIndex];
        donor.cell.flags |= BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
        donor.cell.constructorAutoTriggerInterval = GenomeDefaults::ConstructorAutoTriggerInterval_Default;
        donor.cell.constructorAngle = 0;
        donor.cell.constructorGeneIndex = geneIndex;
        donor.cell.constructorNodeCount = 1;
        donor.cell.constructorNumConcatenations = 1;
        donor.cell.constructorBranchLimit = 1;
        donor.cell.constructorNumBranches = 1;
        donor.cell.constructorProvideEnergy = 0;
        donor.cell.constructorSeparation = 0;
        if (genomeRandom(random) < 0.5f)
        {
            donor.network.connectionWeights[1] = genomeConnectionWeight(random);
            donor.network.connectionWeights[2] = genomeConnectionWeight(random);
        }
    }
    genome.geneCount += added;
    genome.nodeCount += added;
    return float(added * 2u);
}

inline void selectGenomeReference(uint target, uint node, uint injector, device uint* pending, device uint* selected, device uint* kinds)
{
    if (pending[target] == INVALID_INDEX)
    {
        return;
    }
    if (pending[target] == 0)
    {
        selected[target] = node;
        kinds[target] = injector;
        pending[target] = INVALID_INDEX;
    }
    else
    {
        --pending[target];
    }
}

inline float duplicateGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread RandomState& random,
    device uint* result)
{
    if (genome.rates.structural[9] <= 0)
    {
        return 0;
    }
    auto oldCount = genome.geneCount;
    auto counts = scratch;
    auto pending = scratch + oldCount;
    auto selected = scratch + 2u * oldCount;
    auto kinds = scratch + 3u * oldCount;
    for (uint i = 0; i < oldCount; ++i)
    {
        counts[i] = 0;
        pending[i] = INVALID_INDEX;
        selected[i] = INVALID_INDEX;
        kinds[i] = 0;
    }
    for (uint i = 0; i < genome.nodeCount; ++i)
    {
        auto index = genome.nodeStart + i;
        auto constructor = constructors[index];
        auto signal = nodes[index].signal;
        if (constructor.available != 0 && constructor.geneIndex < oldCount)
        {
            ++counts[constructor.geneIndex];
        }
        if (signal.type == SIGNAL_INJECTOR_CELL && signal.injectorGeneIndex < oldCount)
        {
            ++counts[signal.injectorGeneIndex];
        }
    }
    for (uint i = 0; i < oldCount; ++i)
    {
        if (genomeRandom(random) < genome.rates.structural[9] && counts[i] >= 2)
        {
            pending[i] = (nextRandom(random) & 0x7fffffffu) % counts[i];
        }
    }
    for (uint i = 0; i < genome.nodeCount; ++i)
    {
        auto index = genome.nodeStart + i;
        auto constructor = constructors[index];
        auto signal = nodes[index].signal;
        if (constructor.available != 0 && constructor.geneIndex < oldCount)
        {
            selectGenomeReference(constructor.geneIndex, index, 0, pending, selected, kinds);
        }
        if (signal.type == SIGNAL_INJECTOR_CELL && signal.injectorGeneIndex < oldCount)
        {
            selectGenomeReference(signal.injectorGeneIndex, index, 1, pending, selected, kinds);
        }
    }
    uint added = 0;
    uint nodesAdded = 0;
    for (uint i = 0; i < oldCount; ++i)
    {
        if (selected[i] == INVALID_INDEX)
        {
            continue;
        }
        auto next = oldCount + added;
        auto source = ranges[genome.geneStart + i];
        auto start = genome.nodeStart + genome.nodeCount + nodesAdded;
        if (next > 65535u || ulong(genome.geneStart) + next >= arguments.geneCapacity || ulong(start) + source.nodeCount > arguments.nodeCapacity)
        {
            result[4] = 2;
            return 0;
        }
        for (uint j = 0; j < source.nodeCount; ++j)
        {
            nodes[start + j] = nodes[source.nodeStart + j];
            constructors[start + j] = constructors[source.nodeStart + j];
        }
        auto gene = genes[genome.geneStart + i];
        gene.geneIndex = next;
        genes[genome.geneStart + next] = gene;
        source.nodeStart = start;
        ranges[genome.geneStart + next] = source;
        counts[i] = next;
        nodesAdded += source.nodeCount;
        ++added;
    }
    for (uint i = 0; i < oldCount; ++i)
    {
        if (selected[i] == INVALID_INDEX)
        {
            continue;
        }
        auto index = selected[i];
        if (kinds[i] != 0)
        {
            nodes[index].signal.injectorGeneIndex = counts[i];
        }
        else
        {
            constructors[index].geneIndex = counts[i];
            nodes[index].cell.constructorGeneIndex = counts[i];
        }
    }
    genome.geneCount += added;
    genome.nodeCount += nodesAdded;
    return float(nodesAdded);
}

inline float mutateGenomeGeneGrowth(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device SignalEntryData* entries,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread uint& nextEntry,
    thread RandomState& random,
    device uint* result)
{
    auto original = genome.geneCount;
    auto total = addGenomeGenes(genome, ranges, constructors, genes, nodes, entries, scratch, arguments, nextEntry, random, result);
    if (result[4] != 0)
    {
        return total;
    }
    total += duplicateGenomeGenes(genome, ranges, constructors, genes, nodes, scratch, arguments, random, result);
    if (result[4] == 0 && original != genome.geneCount)
    {
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            genes[genome.geneStart + i].genomeSize = genome.geneCount;
        }
        refreshGenomeNodeLayout(genome, ranges, constructors, nodeCounts, genes, nodes, random, false);
    }
    return total;
}
