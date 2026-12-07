struct GenomeSectionOperation
{
    uint sourceStart;
    uint sourceCount;
    uint sectionStart;
    uint sectionLength;
    uint targetGene;
    uint targetPosition;
    uint accepted;
    uint next;
};

static_assert(sizeof(GenomeSectionOperation) == 8 * sizeof(uint), "Section scratch allocation must match the host");

inline float mutateGenomeNodeSections(
    thread GenomeStateData& genome,
    device ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors,
    device uint* nodeCounts,
    device GenomeGeneData* genes,
    device GenomeNodeTemplate* nodes,
    device GenomeNodeTemplate* sectionNodes,
    device ConstructorNodeData* sectionConstructors,
    device uint* scratch,
    constant GenomeAllocationParameters& arguments,
    bool move,
    thread RandomState& random,
    device uint* result)
{
    auto probability = genome.rates.structural[move ? 5 : 4];
    if (probability <= 0)
    {
        return 0;
    }
    if (genome.nodeCount > arguments.sectionNodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    auto operations = reinterpret_cast<device GenomeSectionOperation*>(scratch);
    auto incoming = scratch + genome.geneCount * 8u;
    uint read = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        if (ulong(read) + range.nodeCount > genome.nodeCount)
        {
            result[4] = 4;
            return 0;
        }
        operations[i] = {read, range.nodeCount, 0, 0, INVALID_INDEX, 0, 0, INVALID_INDEX};
        incoming[i] = INVALID_INDEX;
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            sectionNodes[read] = nodes[range.nodeStart + j];
            sectionConstructors[read] = constructors[range.nodeStart + j];
            ++read;
        }
    }
    if (read != genome.nodeCount)
    {
        result[4] = 4;
        return 0;
    }
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        device auto& operation = operations[i];
        if (operation.sourceCount <= uint(move) || genomeRandom(random) >= probability)
        {
            continue;
        }
        operation.sectionLength = 1u + (nextRandom(random) & 0x7fffffffu) % (operation.sourceCount - uint(move));
        operation.sectionStart = (nextRandom(random) & 0x7fffffffu) % (operation.sourceCount - operation.sectionLength + 1u);
        operation.targetGene = (nextRandom(random) & 0x7fffffffu) % genome.geneCount;
        operation.targetPosition = (nextRandom(random) & 0x7fffffffu) % (operations[operation.targetGene].sourceCount + 1u);
    }
    uint addedTotal = 0;
    for (uint target = 0; target < genome.geneCount; ++target)
    {
        ulong count = operations[target].sourceCount;
        for (uint i = 0; i < genome.geneCount; ++i)
        {
            device auto& operation = operations[i];
            if (operation.targetGene == target && count + operation.sectionLength <= GENOME_MAX_MUTATED_NODES)
            {
                operation.accepted = 1;
                count += operation.sectionLength;
                addedTotal += operation.sectionLength;
                uint previous = INVALID_INDEX;
                auto next = incoming[target];
                while (next != INVALID_INDEX && operations[next].targetPosition <= operation.targetPosition)
                {
                    previous = next;
                    next = operations[next].next;
                }
                operation.next = next;
                if (previous == INVALID_INDEX)
                {
                    incoming[target] = i;
                }
                else
                {
                    operations[previous].next = i;
                }
            }
        }
    }
    auto count = ulong(genome.nodeCount) + (move ? 0u : addedTotal);
    if (ulong(genome.nodeStart) + count > arguments.nodeCapacity)
    {
        result[4] = 2;
        return 0;
    }
    uint written = 0;
    for (uint target = 0; target < genome.geneCount; ++target)
    {
        auto original = operations[target];
        auto start = genome.nodeStart + written;
        auto next = incoming[target];
        for (uint slot = 0; slot <= original.sourceCount; ++slot)
        {
            while (next != INVALID_INDEX && operations[next].targetPosition == slot)
            {
                auto operation = operations[next];
                for (uint j = 0; j < operation.sectionLength; ++j)
                {
                    auto source = operation.sourceStart + operation.sectionStart + j;
                    nodes[genome.nodeStart + written] = sectionNodes[source];
                    constructors[genome.nodeStart + written] = sectionConstructors[source];
                    ++written;
                }
                next = operation.next;
            }
            auto removed = move && original.accepted != 0 && slot >= original.sectionStart && slot < original.sectionStart + original.sectionLength;
            if (slot < original.sourceCount && !removed)
            {
                nodes[genome.nodeStart + written] = sectionNodes[original.sourceStart + slot];
                constructors[genome.nodeStart + written] = sectionConstructors[original.sourceStart + slot];
                ++written;
            }
        }
        ranges[genome.geneStart + target].nodeStart = start;
        ranges[genome.geneStart + target].nodeCount = genome.nodeStart + written - start;
    }
    genome.nodeCount = written;
    refreshGenomeNodeLayout(genome, ranges, constructors, nodeCounts, genes, nodes, random, true);
    return float(addedTotal);
}
