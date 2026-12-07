inline float deleteGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device uint* mapping,
    thread RandomState& random,
    thread bool& changed)
{
    if (genome.rates.structural[10] <= 0 || genome.geneCount == 0)
    {
        return 0;
    }
    uint kept = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto remove = genomeRandom(random) < genome.rates.structural[10];
        mapping[i] = remove ? uint(INVALID_INDEX) : kept++;
    }
    if (kept == 0)
    {
        mapping[0] = 0;
        kept = 1;
    }
    if (kept == genome.geneCount)
    {
        return 0;
    }
    changed = true;
    uint count = 0;
    float total = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        auto target = mapping[i];
        if (target == INVALID_INDEX)
        {
            total += float(range.nodeCount);
            continue;
        }
        auto gene = genes[genome.geneStart + i];
        gene.geneIndex = target;
        gene.genomeSize = kept;
        genes[genome.geneStart + target] = gene;
        auto start = genome.nodeStart + count;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto node = nodes[range.nodeStart + j];
            auto constructor = constructors[range.nodeStart + j];
            if (constructor.available != 0)
            {
                auto reached = constructor.geneIndex < genome.geneCount ? mapping[constructor.geneIndex] : uint(INVALID_INDEX);
                if (reached == INVALID_INDEX)
                {
                    constructor.available = 0;
                    node.cell.flags &= ~(BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE);
                }
                else
                {
                    constructor.geneIndex = reached;
                    node.cell.constructorGeneIndex = reached;
                }
            }
            if (node.signal.type == SIGNAL_INJECTOR_CELL)
            {
                auto reached = node.signal.injectorGeneIndex < genome.geneCount ? mapping[node.signal.injectorGeneIndex] : uint(INVALID_INDEX);
                node.signal.injectorGeneIndex = reached == INVALID_INDEX ? 0u : reached;
            }
            nodes[start + j] = node;
            constructors[start + j] = constructor;
        }
        range.nodeStart = start;
        ranges[genome.geneStart + target] = range;
        count += range.nodeCount;
    }
    genome.geneCount = kept;
    genome.nodeCount = count;
    return total;
}

inline float swapGenomeGenes(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device GenomeNodeTemplate* temporaryNodes,
    device ConstructorNodeData* temporaryConstructors,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread RandomState& random,
    thread bool& changed,
    device uint* result)
{
    if (genome.rates.structural[11] <= 0 || genome.geneCount < 2)
    {
        return 0;
    }
    auto partners = scratch;
    auto exchanged = scratch + genome.geneCount;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        partners[i] = INVALID_INDEX;
        exchanged[i] = 0;
        if (genomeRandom(random) < genome.rates.structural[11])
        {
            auto partner = (nextRandom(random) & 0x7fffffffu) % (genome.geneCount - 1u);
            partners[i] = partner >= i ? partner + 1u : partner;
        }
    }
    uint swaps = 0;
    float total = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto partner = partners[i];
        if (partner == INVALID_INDEX || exchanged[i] != 0 || exchanged[partner] != 0)
        {
            continue;
        }
        exchanged[i] = exchanged[partner] = 1;
        auto first = genome.geneStart + i;
        auto second = genome.geneStart + partner;
        auto range = ranges[first];
        ranges[first] = ranges[second];
        ranges[second] = range;
        auto gene = genes[first];
        genes[first] = genes[second];
        genes[second] = gene;
        total += float(ranges[first].nodeCount + ranges[second].nodeCount);
        ++swaps;
    }
    if (swaps == 0)
    {
        return 0;
    }
    if (genome.nodeCount > arguments.sectionNodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    changed = true;
    for (uint i = 0; i < genome.nodeCount; ++i)
    {
        temporaryNodes[i] = nodes[genome.nodeStart + i];
        temporaryConstructors[i] = constructors[genome.nodeStart + i];
    }
    uint count = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        device auto& range = ranges[genome.geneStart + i];
        auto original = range.nodeStart - genome.nodeStart;
        auto start = genome.nodeStart + count;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            nodes[start + j] = temporaryNodes[original + j];
            constructors[start + j] = temporaryConstructors[original + j];
        }
        range.nodeStart = start;
        genes[genome.geneStart + i].geneIndex = i;
        count += range.nodeCount;
    }
    return total;
}

inline float mutateGenomeGeneOrder(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device GenomeNodeTemplate* temporaryNodes,
    device ConstructorNodeData* temporaryConstructors,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    thread RandomState& random,
    device uint* result)
{
    bool changed = false;
    auto total = deleteGenomeGenes(genome, ranges, constructors, genes, nodes, scratch, random, changed);
    total += swapGenomeGenes(genome, ranges, constructors, genes, nodes, temporaryNodes, temporaryConstructors, scratch, arguments, random, changed, result);
    if (changed && result[4] == 0)
    {
        refreshGenomeNodeLayout(genome, ranges, constructors, nodeCounts, genes, nodes, random, false);
    }
    return total;
}
