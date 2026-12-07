inline void compactConstructorGenome(thread GenomeStateData& genome, device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device uint* nodeCounts, device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes, device SignalEntryData* entries, device uint* mapping, bool force)
{
    uint kept = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        if (mapping[i] != INVALID_INDEX)
        {
            mapping[i] = kept++;
        }
    }
    if (kept == genome.geneCount && !force)
    {
        return;
    }
    uint nodeCount = 0;
    uint entryCount = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto mapped = mapping[i];
        if (mapped == INVALID_INDEX)
        {
            continue;
        }
        auto range = ranges[genome.geneStart + i];
        auto target = genome.geneStart + mapped;
        auto gene = genes[genome.geneStart + i];
        gene.genomeSize = kept;
        gene.geneIndex = mapped;
        genes[target] = gene;
        auto start = genome.nodeStart + nodeCount;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto original = range.nodeStart + j;
            auto value = nodes[original];
            auto constructor = constructors[original];
            if (constructor.available != 0)
            {
                auto reached = constructor.geneIndex < genome.geneCount ? mapping[constructor.geneIndex] : INVALID_INDEX;
                if (reached == INVALID_INDEX)
                {
                    constructor.available = 0;
                    value.cell.flags &= ~(BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE);
                }
                else
                {
                    constructor.geneIndex = reached;
                    value.cell.constructorGeneIndex = reached;
                }
            }
            if (value.signal.type == SIGNAL_INJECTOR_CELL)
            {
                auto reached = value.signal.injectorGeneIndex < genome.geneCount ? mapping[value.signal.injectorGeneIndex] : INVALID_INDEX;
                value.signal.injectorGeneIndex = reached == INVALID_INDEX ? 0u : reached;
            }
            if (value.signal.type == SIGNAL_MEMORY_CELL)
            {
                auto entryStart = genome.entryStart + entryCount;
                for (uint k = 0; k < MEMORY_ENTRY_LIMIT; ++k)
                {
                    entries[entryStart + k] = entries[value.signal.entryStart + k];
                }
                value.signal.entryStart = entryStart;
                entryCount += MEMORY_ENTRY_LIMIT;
            }
            value.geneIndex = mapped;
            value.cell.geneIndex = ushort(mapped);
            nodes[start + j] = value;
            constructors[start + j] = constructor;
        }
        range.nodeStart = start;
        ranges[target] = range;
        nodeCounts[target] = range.nodeCount;
        nodeCount += range.nodeCount;
    }
    genome.geneCount = kept;
    genome.nodeCount = nodeCount;
    genome.entryCount = entryCount;
}

inline void pruneConstructorGenome(thread GenomeStateData& genome, device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device uint* nodeCounts, device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes, device SignalEntryData* entries, device uint* mapping)
{
    if (genome.geneCount == 0)
    {
        return;
    }
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        mapping[i] = i == 0 ? 0u : INVALID_INDEX;
    }
    auto pending = mapping + genome.geneCount;
    uint queued = 1;
    pending[0] = 0;
    for (uint visited = 0; visited < queued; ++visited)
    {
        auto range = ranges[genome.geneStart + pending[visited]];
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto constructor = constructors[range.nodeStart + j];
            if (constructor.available != 0 && constructor.geneIndex < genome.geneCount
                && mapping[constructor.geneIndex] == INVALID_INDEX)
            {
                mapping[constructor.geneIndex] = 0;
                pending[queued++] = constructor.geneIndex;
            }
        }
    }
    compactConstructorGenome(genome, ranges, constructors, nodeCounts, genes, nodes, entries, mapping, false);
}

inline void disableGenomeConstructor(device ConstructorNodeData& constructor, device GenomeNodeTemplate& node)
{
    constructor.available = 0;
    node.cell.flags &= ~(BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE);
}

inline uint genomeNodeComponent(device uint* components, uint node)
{
    while (components[node] != node)
    {
        components[node] = components[components[node]];
        node = components[node];
    }
    return node;
}

inline void voidDisconnectedGenomeNodes(thread GenomeStateData& genome, device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device uint* nodeCounts, device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes, device SignalEntryData* entries, device uint* scratch)
{
    auto components = scratch + 3u * genome.geneCount;
    bool changed = false;
    bool survivor = false;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        auto gene = genes[genome.geneStart + i];
        scratch[i] = 0;
        bool hasVoid = false;
        if (gene.homogeneous == 0 && range.nodeCount > 1)
        {
            for (uint j = 0; j < range.nodeCount; ++j)
            {
                hasVoid |= nodes[range.nodeStart + j].signal.type == SIGNAL_VOID_CELL;
            }
        }
        if (!hasVoid)
        {
            survivor = true;
            continue;
        }
        changed = true;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            components[j] = j;
        }
        ShapeGenerator generator;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto node = nodes[range.nodeStart + j];
            auto shape = generator.generateNextConstructionData(int(gene.shape), (node.flags & GENOME_RESTART_NODE) != 0);
            if (node.signal.type == SIGNAL_VOID_CELL)
            {
                continue;
            }
            if (j > 0 && nodes[range.nodeStart + j - 1u].signal.type != SIGNAL_VOID_CELL)
            {
                auto first = genomeNodeComponent(components, j);
                auto second = genomeNodeComponent(components, j - 1u);
                components[second] = first;
            }
            for (int k = 0; k < shape.numAdditionalConnections; ++k)
            {
                auto other = shape.requiredNodeId[k];
                if (other >= 0 && uint(other) < j && nodes[range.nodeStart + uint(other)].signal.type != SIGNAL_VOID_CELL)
                {
                    auto first = genomeNodeComponent(components, j);
                    auto second = genomeNodeComponent(components, uint(other));
                    components[second] = first;
                }
            }
        }
        auto last = genomeNodeComponent(components, range.nodeCount - 1u);
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            if (genomeNodeComponent(components, j) != last)
            {
                device auto& node = nodes[range.nodeStart + j];
                node.signal = {};
                node.signal.type = SIGNAL_VOID_CELL;
                node.cell.rawEnergyConductivity = 0;
                disableGenomeConstructor(constructors[range.nodeStart + j], node);
            }
        }
        if (nodes[range.nodeStart].signal.type == SIGNAL_VOID_CELL)
        {
            scratch[i] = INVALID_INDEX;
        }
        else
        {
            survivor = true;
        }
    }
    if (genome.geneCount != 0 && !survivor)
    {
        scratch[0] = 0;
    }
    if (changed)
    {
        compactConstructorGenome(genome, ranges, constructors, nodeCounts, genes, nodes, entries, scratch, true);
    }
}

inline void removeNonrootGenomeCycles(thread const GenomeStateData& genome, device const ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device GenomeNodeTemplate* nodes, device uint* scratch)
{
    if (genome.geneCount <= 1)
    {
        return;
    }
    auto stackGenes = scratch + genome.geneCount;
    auto stackNodes = scratch + 2u * genome.geneCount;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        scratch[i] = i == 0 ? 2u : 0u;
    }
    for (uint i = 1; i < genome.geneCount; ++i)
    {
        if (scratch[i] != 0)
        {
            continue;
        }
        scratch[i] = 1;
        uint depth = 1;
        stackGenes[0] = i;
        stackNodes[0] = 0;
        while (depth != 0)
        {
            auto current = stackGenes[depth - 1u];
            auto range = ranges[genome.geneStart + current];
            auto next = stackNodes[depth - 1u];
            if (next >= range.nodeCount)
            {
                scratch[current] = 2;
                --depth;
                continue;
            }
            ++stackNodes[depth - 1u];
            device auto& constructor = constructors[range.nodeStart + next];
            if (constructor.available == 0 || constructor.geneIndex >= genome.geneCount)
            {
                continue;
            }
            auto target = constructor.geneIndex;
            if (scratch[target] == 1)
            {
                disableGenomeConstructor(constructor, nodes[range.nodeStart + next]);
            }
            else if (scratch[target] == 0)
            {
                scratch[target] = 1;
                stackGenes[depth] = target;
                stackNodes[depth++] = 0;
            }
        }
    }
}

inline void limitGenomeSeparation(thread const GenomeStateData& genome, device const ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device GenomeNodeTemplate* nodes, device uint* scratch)
{
    if (genome.geneCount == 0)
    {
        return;
    }
    auto stackGenes = scratch + genome.geneCount;
    auto stackNodes = scratch + 2u * genome.geneCount;
    uint targets[GENOME_MAX_SEPARATION_TARGETS];
    uint targetCount = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        scratch[i] = i == 0 ? 1u : 0u;
    }
    uint depth = 1;
    stackGenes[0] = 0;
    stackNodes[0] = 0;
    while (depth != 0)
    {
        auto range = ranges[genome.geneStart + stackGenes[depth - 1u]];
        auto next = stackNodes[depth - 1u];
        if (next >= range.nodeCount)
        {
            --depth;
            continue;
        }
        ++stackNodes[depth - 1u];
        device auto& constructor = constructors[range.nodeStart + next];
        if (constructor.available == 0 || constructor.geneIndex >= genome.geneCount)
        {
            continue;
        }
        auto target = constructor.geneIndex;
        if (constructor.separation != 0)
        {
            bool known = false;
            for (uint i = 0; i < targetCount; ++i)
            {
                known |= targets[i] == target;
            }
            if (!known)
            {
                if (targetCount < GENOME_MAX_SEPARATION_TARGETS)
                {
                    targets[targetCount++] = target;
                }
                else
                {
                    constructor.separation = 0;
                    nodes[range.nodeStart + next].cell.constructorSeparation = 0;
                    nodes[range.nodeStart + next].cell.constructorBranchLimit = constructor.numBranches;
                }
            }
        }
        if (scratch[target] == 0)
        {
            scratch[target] = 1;
            stackGenes[depth] = target;
            stackNodes[depth++] = 0;
        }
    }
}

inline void updateGenomeConstructionBudgets(thread const GenomeStateData& genome, device ConstructorGeneData* ranges,
    device const ConstructorNodeData* constructors, device uint* scratch)
{
    if (genome.geneCount == 0)
    {
        return;
    }
    auto stackGenes = scratch + genome.geneCount;
    auto stackNodes = scratch + 2u * genome.geneCount;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        scratch[i] = i == 0 ? 1u : 0u;
        ranges[genome.geneStart + i].transitiveCells = 0;
    }
    uint depth = 1;
    stackGenes[0] = 0;
    stackNodes[0] = 0;
    while (depth != 0)
    {
        auto current = stackGenes[depth - 1u];
        device auto& range = ranges[genome.geneStart + current];
        auto next = stackNodes[depth - 1u];
        if (next < range.nodeCount)
        {
            ++stackNodes[depth - 1u];
            auto constructor = constructors[range.nodeStart + next];
            auto target = constructor.geneIndex;
            if (constructor.available != 0 && target != 0 && target < genome.geneCount && scratch[target] == 0)
            {
                scratch[target] = 1;
                stackGenes[depth] = target;
                stackNodes[depth++] = 0;
            }
            continue;
        }
        ulong count = range.nodeCount;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            auto constructor = constructors[range.nodeStart + j];
            if (constructor.available == 0 || constructor.geneIndex == 0 || constructor.geneIndex >= genome.geneCount)
            {
                continue;
            }
            auto reached = ranges[genome.geneStart + constructor.geneIndex];
            auto cells = ulong(constructor.provideEnergy == 1 ? reached.transitiveCells : reached.nodeCount);
            auto branches = ulong(constructor.separation != 0 ? 1u : constructor.numBranches);
            auto concatenations = ulong(constructor.numConcatenations == 0x7fffffffu ? 1u : uint(max(1, as_type<int>(constructor.numConcatenations))));
            count += min(cells * branches * concatenations, 1000000ul);
        }
        range.transitiveCells = uint(min(count, 1000000ul));
        scratch[current] = 2;
        --depth;
    }
}

inline void cleanConstructorGenome(thread GenomeStateData& genome, device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device uint* nodeCounts, device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes, device SignalEntryData* entries, device uint* scratch)
{
    voidDisconnectedGenomeNodes(genome, ranges, constructors, nodeCounts, genes, nodes, entries, scratch);
    removeNonrootGenomeCycles(genome, ranges, constructors, nodes, scratch);
    pruneConstructorGenome(genome, ranges, constructors, nodeCounts, genes, nodes, entries, scratch);
    limitGenomeSeparation(genome, ranges, constructors, nodes, scratch);
    updateGenomeConstructionBudgets(genome, ranges, constructors, scratch);
}
