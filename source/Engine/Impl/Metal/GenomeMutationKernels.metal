inline void resetGenomeCellType(device GenomeNodeTemplate& node, uint type)
{
    node.signal = {};
    node.sensor = {};
    node.muscle = {};
    node.cell.rawEnergyConductivity = 0;
    node.signal.type = type;
    node.signal.channelMask = 65535;
    node.signal.minimum = GenomeDefaults::GeneratorMinValue_Default;
    node.signal.maximum = GenomeDefaults::GeneratorMaxValue_Default;
    node.signal.period = GenomeDefaults::GeneratorPeriod_Default;
    node.signal.timeOffset = GenomeDefaults::GeneratorTimeOffset_Default;
    node.signal.newSignalWeight = 0.5f;
    node.signal.depotLimit = GenomeDefaults::DepotStorageLimit_Default;
    node.signal.senderRange = GenomeDefaults::CommunicatorRange_Default;
    node.signal.receiverColors = GenomeDefaults::RestrictToColors_Default;
    node.signal.attackColors = GenomeDefaults::RestrictToColors_Default;
    node.signal.reconnectorColors = GenomeDefaults::RestrictToColors_Default;
    node.signal.detonatorCountdown = GenomeDefaults::DetonatorCountdown_Default;
    node.signal.injectorGeneIndex = GenomeDefaults::InjectorGeneIndex_Default;
    node.signal.delay = GenomeDefaults::SignalDelay_Default;
    node.sensor.mode = SENSOR_CREATURE;
    node.sensor.flags = (GenomeDefaults::SensorAutoTrigger_Default ? uint(SENSOR_AUTO_TRIGGER) : 0u)
        | (GenomeDefaults::SensorTagForAttackers_Default ? uint(SENSOR_TAG_FOR_ATTACKERS) : 0u);
    node.sensor.minRange = GenomeDefaults::SensorMinRange_Default;
    node.sensor.maxRange = GenomeDefaults::SensorMaxRange_Default;
    node.sensor.restrictToColors = GenomeDefaults::RestrictToColors_Default;
    node.muscle.mode = MUSCLE_AUTO_BENDING;
    node.muscle.maxDeviation = GenomeDefaults::MuscleMaxAngleDeviation_Default;
    node.muscle.ratio = GenomeDefaults::MuscleForwardBackwardRatio_Default;
    node.muscle.initialValue = BIOLOGY_UNSET_FRONT_ANGLE;
    node.muscle.forward = 1;
    if (type == SIGNAL_ATTACKER_CELL)
    {
        node.signal.mode = ATTACK_CREATURE;
    }
    else if (type == SIGNAL_RECONNECTOR_CELL)
    {
        node.signal.mode = RECONNECT_CREATURE;
    }
    else if (type == SIGNAL_GENERATOR_CELL)
    {
        node.signal.flags = GenomeDefaults::GeneratorAdditive_Default ? uint(SIGNAL_ADDITIVE) : 0u;
    }
    else if (type == SIGNAL_COMMUNICATOR_CELL)
    {
        node.signal.flags = GenomeDefaults::CommunicatorOneway_Default ? uint(COMMUNICATOR_ONEWAY) : 0u;
    }
    else if (type == SIGNAL_DIGESTOR_CELL)
    {
        node.cell.rawEnergyConductivity = GenomeDefaults::DigestorRawEnergyConductivity_Default;
    }
    else if (type == SIGNAL_MEMORY_CELL)
    {
        node.signal.entryStart = INVALID_INDEX;
    }
}

inline uint randomDifferentGenomeMode(uint current, uint count, thread RandomState& random)
{
    auto mode = (nextRandom(random) & 0x7fffffffu) % (count - 1u);
    return mode >= current ? mode + 1u : mode;
}

inline uint selectGenomeMode(uint current, uint count, thread RandomState& random, bool excludeCurrent)
{
    return excludeCurrent ? randomDifferentGenomeMode(current, count, random) : (nextRandom(random) & 0x7fffffffu) % count;
}

inline float setGenomeCellMode(device GenomeNodeTemplate& node, thread RandomState& random, bool excludeCurrent)
{
    device auto& signal = node.signal;
    switch (signal.type)
    {
    case SIGNAL_SENSOR_CELL:
        node.sensor.mode = selectGenomeMode(node.sensor.mode, SENSOR_CREATURE + 1u, random, excludeCurrent);
        node.sensor.minDensity =
            node.sensor.mode == SENSOR_ENERGY ? GenomeDefaults::DetectEnergyMinDensity_Default : GenomeDefaults::DetectFreeCellMinDensity_Default;
        node.sensor.restrictToColors = GenomeDefaults::RestrictToColors_Default;
        node.sensor.restrictToLineage = 0;
        node.sensor.minNumCells = 0;
        node.sensor.maxNumCells = 0;
        break;
    case SIGNAL_GENERATOR_CELL:
        signal.mode = selectGenomeMode(signal.mode, GENERATOR_SAWTOOTH + 1u, random, excludeCurrent);
        signal.period = GenomeDefaults::GeneratorPeriod_Default;
        break;
    case SIGNAL_ATTACKER_CELL:
        signal.mode = selectGenomeMode(signal.mode, ATTACK_CREATURE + 1u, random, excludeCurrent);
        signal.attackColors = GenomeDefaults::RestrictToColors_Default;
        break;
    case SIGNAL_MUSCLE_CELL: {
        auto mode = selectGenomeMode(node.muscle.mode, MUSCLE_MODE_COUNT, random, excludeCurrent);
        node.muscle = {};
        node.muscle.mode = mode;
        node.muscle.initialValue = BIOLOGY_UNSET_FRONT_ANGLE;
        node.muscle.forward = 1;
        node.muscle.maxDeviation = mode == MUSCLE_AUTO_CRAWLING || mode == MUSCLE_MANUAL_CRAWLING ? GenomeDefaults::MuscleMaxDistanceDeviation_Default
                                                                                                  : GenomeDefaults::MuscleMaxAngleDeviation_Default;
        node.muscle.ratio =
            mode == MUSCLE_ANGLE_BENDING ? GenomeDefaults::MuscleAttractionRepulsionRatio_Default : GenomeDefaults::MuscleForwardBackwardRatio_Default;
        break;
    }
    case SIGNAL_DEFENDER_CELL:
        signal.mode = selectGenomeMode(signal.mode, DEFEND_AGAINST_INJECTOR + 1u, random, excludeCurrent);
        break;
    case SIGNAL_RECONNECTOR_CELL:
        signal.mode = selectGenomeMode(signal.mode, RECONNECT_CREATURE + 1u, random, excludeCurrent);
        signal.reconnectorColors = GenomeDefaults::RestrictToColors_Default;
        signal.reconnectorMinCells = 0;
        signal.reconnectorMaxCells = 0;
        signal.lineageRestriction = 0;
        break;
    case SIGNAL_MEMORY_CELL:
        signal.mode = selectGenomeMode(signal.mode, MEMORY_INTEGRATOR + 1u, random, excludeCurrent);
        signal.delay = GenomeDefaults::SignalDelay_Default;
        signal.flags = signal.mode == MEMORY_RECORDER || signal.mode == MEMORY_STORAGE ? uint(SIGNAL_READ_ONLY) : 0u;
        signal.written = 0;
        signal.newSignalWeight = GenomeDefaults::SignalIntegratorNewSignalWeight_Default;
        break;
    case SIGNAL_COMMUNICATOR_CELL:
        signal.mode = selectGenomeMode(signal.mode, COMMUNICATOR_RECEIVER + 1u, random, excludeCurrent);
        signal.senderRange = GenomeDefaults::CommunicatorRange_Default;
        signal.flags = signal.mode == COMMUNICATOR_SENDER && GenomeDefaults::CommunicatorOneway_Default ? uint(COMMUNICATOR_ONEWAY) : 0u;
        signal.receiverColors = GenomeDefaults::RestrictToColors_Default;
        signal.lineageRestriction = 0;
        break;
    default:
        return 0;
    }
    return 1;
}

inline float mutateGenomeCellModes(device GenomeNodeTemplate* nodes, uint count, float probability, thread RandomState& random)
{
    if (probability <= 0)
    {
        return 0;
    }
    float total = 0;
    for (uint i = 0; i < count; ++i)
    {
        if (float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f >= probability)
        {
            continue;
        }
        total += setGenomeCellMode(nodes[i], random, true);
    }
    return total;
}

inline float mutateGenomeCellTypes(thread const GenomeStateData& genome, device const ConstructorGeneData* ranges,
    device GenomeNodeTemplate* nodes, device GenomeGeneData* genes, thread RandomState& random)
{
    auto probability = genome.rates.cellType;
    if (probability <= 0)
    {
        return 0;
    }
    float total = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        device auto& gene = genes[genome.geneStart + i];
        auto range = ranges[genome.geneStart + i];
        if (float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f < probability)
        {
            gene.homogeneous ^= 1u;
            total += float(range.nodeCount);
        }
        for (uint j = 0; j < range.nodeCount; ++j)
        {
            device auto& node = nodes[range.nodeStart + j];
            node.flags = (node.flags & ~uint(GENOME_HOMOGENEOUS_TYPE))
                | (gene.homogeneous != 0 ? uint(GENOME_HOMOGENEOUS_TYPE) : 0u);
            if (node.signal.type == SIGNAL_VOID_CELL || float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f >= probability)
            {
                continue;
            }
            auto type = (nextRandom(random) & 0x7fffffffu) % (SIGNAL_CELL_TYPE_COUNT - 2u);
            if (type >= node.signal.type)
            {
                ++type;
            }
            if (type >= SIGNAL_VOID_CELL)
            {
                ++type;
            }
            resetGenomeCellType(node, type);
            total += 1;
        }
    }
    return total;
}

inline float mutateGenomeVoids(thread const GenomeStateData& genome, device const ConstructorGeneData* ranges,
    device ConstructorNodeData* constructors, device GenomeNodeTemplate* nodes, device const GenomeGeneData* genes, thread RandomState& random)
{
    if (genome.rates.voidCell <= 0)
    {
        return 0;
    }
    float total = 0;
    for (uint i = 0; i < genome.geneCount; ++i)
    {
        auto range = ranges[genome.geneStart + i];
        auto gene = genes[genome.geneStart + i];
        for (uint j = 1; j + 1u < range.nodeCount; ++j)
        {
            if (float(nextRandom(random) & 0x7fffffffu) / 2147483647.0f >= genome.rates.voidCell)
            {
                continue;
            }
            device auto& node = nodes[range.nodeStart + j];
            uint type = SIGNAL_VOID_CELL;
            if (node.signal.type == SIGNAL_VOID_CELL)
            {
                type = (nextRandom(random) & 0x7fffffffu) % (SIGNAL_CELL_TYPE_COUNT - 1u);
                if (type >= SIGNAL_VOID_CELL)
                {
                    ++type;
                }
            }
            resetGenomeCellType(node, type);
            if (gene.homogeneous == 0 && type == SIGNAL_VOID_CELL)
            {
                disableGenomeConstructor(constructors[range.nodeStart + j], node);
            }
            total += 1;
        }
    }
    return total;
}
