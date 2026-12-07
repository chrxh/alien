#include <filesystem>
#include <bit>
#include <fstream>
#include <ranges>
#include <sstream>

#include <gtest/gtest.h>

#include <Base/Resources.h>
#include <Engine/Interface/TestData/DescTestDataFactory.h>

#include <Persister/Interface/SerializerService.h>
#include <Persister/Interface/ContentSpool.h>
#include <Persister/Interface/ZstdStream.h>

class SerializerServiceTests : public ::testing::Test
{
public:
    SerializerServiceTests()
    {
        _descTestDataFactory = &DescTestDataFactory::get();
        _serializerService = &SerializerService::get();
        _testDirectory = std::filesystem::temp_directory_path() / "alien-serializer-service-tests";
        std::filesystem::create_directories(_testDirectory);
    }

    ~SerializerServiceTests() override { std::filesystem::remove_all(_testDirectory); }

    void testSerializationAndDeserialization(ContentDesc const& data)
    {
        auto deserializedSimulationBefore = SimulationDesc().mainData(data);
        std::string serializedSimulation;
        _serializerService->serializeSimulationToString(serializedSimulation, deserializedSimulationBefore);

        SimulationDesc deserializedSimulationAfter;
        _serializerService->deserializeSimulationFromString(deserializedSimulationAfter, serializedSimulation);

        EXPECT_TRUE(_descTestDataFactory->compare(deserializedSimulationBefore._mainData, deserializedSimulationAfter._mainData));

        auto snapshot = _serializerService->serializeContentSnapshot(data);
        EXPECT_EQ(data, _serializerService->deserializeContentSnapshot(snapshot));
    }

protected:
    ColorSamples createOverallSample(double base)
    {
        ColorSamples result;
        result.timestep = base + 1;
        result.systemClock = base + 2;

        // The same set of color combinations in every sample, so the column-wise round-trip is exact
        for (auto&& [colorBitset, offset] : {std::pair{0x1u, 3.0}, std::pair{0x6u, 12.0}}) {
            ColorOverallDataPoint colorPoint;
            colorPoint.numCreatures = base + offset;
            colorPoint.numGenomes = base + offset + 1;
            colorPoint.sumCreatureCells = base + offset + 2;
            colorPoint.sumCreatureGenerations = base + offset + 3;
            colorPoint.sumGenomeNodes = base + offset + 4;
            colorPoint.sumMutationRates = base + offset + 5;
            colorPoint.sumCreatureEnergy = base + offset + 6;
            colorPoint.numCreatedCreatures = base + offset + 7;
            colorPoint.totalMutations = base + offset + 8;
            colorPoint.totalAttackedEnergy = base + offset + 9;
            colorPoint.totalMuscleActivity = base + offset + 10;
            result.data.emplace(colorBitset, colorPoint);
        }
        return result;
    }

    LineageSample createLineageSample(double base)
    {
        LineageSample result;
        result.timestep = base + 1;
        result.systemClock = base + 2;
        result.data.colorBitset = static_cast<uint32_t>(base) + 3;
        result.data.representativeCellId = (1ull << 60) + static_cast<uint64_t>(base);
        result.data.numCreatures = base + 4;
        result.data.numGenomes = base + 5;
        result.data.sumCreatureCells = base + 6;
        result.data.sumCreatureGenerations = base + 7;
        result.data.sumGenomeNodes = base + 8;
        result.data.sumMutationRates = base + 9;
        result.data.sumCreatureEnergy = base + 10;
        result.data.numCreatedCreatures = base + 11;
        result.data.totalMutations = base + 12;
        result.data.totalAttackedEnergy = base + 13;
        result.data.totalMuscleActivity = base + 14;
        return result;
    }

    LineageSample createLineageSample(double base, double numCreatures)
    {
        auto result = createLineageSample(base);
        result.data.numCreatures = numCreatures;
        return result;
    }


    void compare(ColorSamples const& expected, ColorSamples const& actual)
    {
        EXPECT_EQ(expected.timestep, actual.timestep);
        EXPECT_EQ(expected.systemClock, actual.systemClock);

        ASSERT_EQ(expected.data.size(), actual.data.size());
        for (auto const& [colorBitset, expectedColor] : expected.data) {
            auto actualColorIt = actual.data.find(colorBitset);
            ASSERT_TRUE(actualColorIt != actual.data.end());
            auto const& actualColor = actualColorIt->second;
            EXPECT_EQ(expectedColor.numCreatures, actualColor.numCreatures);
            EXPECT_EQ(expectedColor.numGenomes, actualColor.numGenomes);
            EXPECT_EQ(expectedColor.sumCreatureCells, actualColor.sumCreatureCells);
            EXPECT_EQ(expectedColor.sumCreatureGenerations, actualColor.sumCreatureGenerations);
            EXPECT_EQ(expectedColor.sumGenomeNodes, actualColor.sumGenomeNodes);
            EXPECT_EQ(expectedColor.sumMutationRates, actualColor.sumMutationRates);
            EXPECT_EQ(expectedColor.sumCreatureEnergy, actualColor.sumCreatureEnergy);
            EXPECT_EQ(expectedColor.numCreatedCreatures, actualColor.numCreatedCreatures);
            EXPECT_EQ(expectedColor.totalMutations, actualColor.totalMutations);
            EXPECT_EQ(expectedColor.totalAttackedEnergy, actualColor.totalAttackedEnergy);
            EXPECT_EQ(expectedColor.totalMuscleActivity, actualColor.totalMuscleActivity);
        }
    }

    void compare(LineageSample const& expected, LineageSample const& actual)
    {
        EXPECT_EQ(expected.timestep, actual.timestep);
        EXPECT_EQ(expected.systemClock, actual.systemClock);
        EXPECT_EQ(expected.data.colorBitset, actual.data.colorBitset);
        EXPECT_EQ(expected.data.representativeCellId, actual.data.representativeCellId);
        EXPECT_EQ(expected.data.numCreatures, actual.data.numCreatures);
        EXPECT_EQ(expected.data.numGenomes, actual.data.numGenomes);
        EXPECT_EQ(expected.data.sumCreatureCells, actual.data.sumCreatureCells);
        EXPECT_EQ(expected.data.sumCreatureGenerations, actual.data.sumCreatureGenerations);
        EXPECT_EQ(expected.data.sumGenomeNodes, actual.data.sumGenomeNodes);
        EXPECT_EQ(expected.data.sumMutationRates, actual.data.sumMutationRates);
        EXPECT_EQ(expected.data.sumCreatureEnergy, actual.data.sumCreatureEnergy);
        EXPECT_EQ(expected.data.numCreatedCreatures, actual.data.numCreatedCreatures);
        EXPECT_EQ(expected.data.totalMutations, actual.data.totalMutations);
        EXPECT_EQ(expected.data.totalAttackedEnergy, actual.data.totalAttackedEnergy);
        EXPECT_EQ(expected.data.totalMuscleActivity, actual.data.totalMuscleActivity);
    }

    void compare(StatisticsHistoryData const& expected, StatisticsHistoryData const& actual)
    {
        ASSERT_EQ(expected.colors.size(), actual.colors.size());
        for (auto const& [expectedSample, actualSample] : std::views::zip(expected.colors, actual.colors)) {
            compare(expectedSample, actualSample);
        }
        ASSERT_EQ(expected.lineages.size(), actual.lineages.size());
        for (auto const& [lineageId, expectedSamples] : expected.lineages) {
            auto actualSamplesIt = actual.lineages.find(lineageId);
            ASSERT_TRUE(actualSamplesIt != actual.lineages.end());
            ASSERT_EQ(expectedSamples.size(), actualSamplesIt->second.size());
            for (auto const& [expectedSample, actualSample] : std::views::zip(expectedSamples, actualSamplesIt->second)) {
                compare(expectedSample, actualSample);
            }
        }
    }

    std::string readFile(std::filesystem::path const& filename)
    {
        std::ifstream stream(filename, std::ios::binary);
        std::stringstream result;
        result << stream.rdbuf();
        return result.str();
    }

    DescTestDataFactory* _descTestDataFactory;
    SerializerService* _serializerService;
    std::filesystem::path _testDirectory;
};

TEST_F(SerializerServiceTests, snapshotPreservesRuntimeBitPatternsAndVectorSizes)
{
    auto nan = std::bit_cast<float>(uint32_t(0x7fc12345));
    CellDesc cell;
    cell._neuralActivity._signals = {-0.0f, nan};
    cell._neuralActivity._memory.clear();
    cell._neuralNetwork._weights = {NeuralNetWeight::fromRawValue(0x80), NeuralNetWeight::fromRawValue(0xff)};
    cell._neuralNetwork._biases = {nan};
    cell._neuralNetwork._activationFunctions.clear();
    ContentDesc content;
    content._objects = {ObjectDesc().id(0).pos({nan, -0.0f}).type(cell)};
    auto snapshot = _serializerService->serializeContentSnapshot(content);
    auto restored = _serializerService->deserializeContentSnapshot(snapshot);
    ASSERT_EQ(1, restored._objects.size());
    auto const& object = restored._objects.at(0);
    EXPECT_EQ(0, object._id);
    EXPECT_EQ(0x7fc12345, std::bit_cast<uint32_t>(object._pos.x));
    EXPECT_EQ(0x80000000, std::bit_cast<uint32_t>(object._pos.y));
    auto const& restoredCell = object.getCellRef();
    ASSERT_EQ(2, restoredCell._neuralActivity._signals.size());
    EXPECT_EQ(0x80000000, std::bit_cast<uint32_t>(restoredCell._neuralActivity._signals.at(0)));
    EXPECT_EQ(0x7fc12345, std::bit_cast<uint32_t>(restoredCell._neuralActivity._signals.at(1)));
    EXPECT_TRUE(restoredCell._neuralActivity._memory.empty());
    EXPECT_EQ(cell._neuralNetwork._weights, restoredCell._neuralNetwork._weights);
    ASSERT_EQ(1, restoredCell._neuralNetwork._biases.size());
    EXPECT_EQ(0x7fc12345, std::bit_cast<uint32_t>(restoredCell._neuralNetwork._biases.at(0)));
    EXPECT_TRUE(restoredCell._neuralNetwork._activationFunctions.empty());
    EXPECT_THROW(_serializerService->deserializeContentSnapshot(snapshot.substr(0, snapshot.size() / 2)), std::exception);
    EXPECT_THROW(_serializerService->deserializeContentSnapshot(""), std::exception);
}

TEST_F(SerializerServiceTests, borrowedContentKeepsTheExistingSimulationWireFormatAndMetadata)
{
    ContentDesc content;
    content.addCreature(
        {ObjectDesc().id(7).pos({20, 30}).type(CellDesc().usableEnergy(42))},
        CreatureDesc().id(17).lineageId(7),
        GenomeDesc().id(23).name("Borrowed genome").genes({GeneDesc().nodes({NodeDesc().color(3)})}));
    content._energies.push_back(_descTestDataFactory->createNonDefaultEnergyDesc().id(100));
    auto beforeContent = content;
    auto expected = SimulationDesc().timestep(1234).realTime(std::chrono::milliseconds(98765))
                        .zoom(3.5f).center({111, 222}).worldSize({700, 300}).mainData(content);
    expected._simulationParameters.timestepSize.value = 0.5f;
    expected._simulationParameters.neuronsMetaMutationsSigma.value = 0.02f;
    expected._statistics.colors.push_back(createOverallSample(100));
    expected._statistics.lineages.emplace(7, std::vector{createLineageSample(1000)});
    std::string legacy;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(legacy, expected));
    auto metadata = expected;
    metadata._mainData = ContentDesc().objects({ObjectDesc().id(999).type(SolidDesc())});
    auto filename = _testDirectory / "borrowed.sim";
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(filename, metadata, content));
    std::istringstream legacyCompressed(legacy, std::ios::binary);
    zstd::istream legacyStream(legacyCompressed);
    zstd::ifstream borrowedStream(filename, std::ios::binary);
    std::ostringstream legacyBytes;
    std::ostringstream borrowedBytes;
    legacyBytes << legacyStream.rdbuf();
    borrowedBytes << borrowedStream.rdbuf();
    EXPECT_EQ(legacyBytes.str(), borrowedBytes.str());
    SimulationDesc actual;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromFiles(actual, filename));
    EXPECT_EQ(expected._timestep, actual._timestep);
    EXPECT_EQ(expected._realTime, actual._realTime);
    EXPECT_EQ(expected._worldSize, actual._worldSize);
    EXPECT_EQ(expected._zoom, actual._zoom);
    EXPECT_EQ(expected._center, actual._center);
    EXPECT_EQ(expected._simulationParameters, actual._simulationParameters);
    EXPECT_TRUE(_descTestDataFactory->compare(content, actual._mainData));
    EXPECT_EQ(beforeContent, content);
    ASSERT_EQ(1, metadata._mainData._objects.size());
    EXPECT_EQ(999, metadata._mainData._objects.at(0)._id);
    metadata._statistics = {};
    auto historyFilename = _testDirectory / "borrowed-history.sim";
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(historyFilename, metadata, content, expected._statistics));
    zstd::ifstream historyStream(historyFilename, std::ios::binary);
    std::ostringstream historyBytes;
    historyBytes << historyStream.rdbuf();
    EXPECT_EQ(legacyBytes.str(), historyBytes.str());
    auto streamedFilename = _testDirectory / "streamed-history.sim";
    DescContentSource streamed(content);
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(streamedFilename, metadata, streamed, expected._statistics));
    zstd::ifstream streamedHistory(streamedFilename, std::ios::binary);
    std::ostringstream streamedBytes;
    streamedBytes << streamedHistory.rdbuf();
    EXPECT_EQ(legacyBytes.str(), streamedBytes.str());
    std::string streamedCloudBytes;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(streamedCloudBytes, metadata, streamed, expected._statistics));
    SimulationDesc fromCloud;
    auto cloudSource = ContentSpool::fromSimulationString(streamedCloudBytes, fromCloud);
    compare(expected._statistics, fromCloud._statistics);
    EXPECT_TRUE(_descTestDataFactory->compare(content, cloudSource->readAll()));
    SimulationDesc streamedMetadata;
    auto spool = ContentSpool::fromSimulationFile(streamedFilename, streamedMetadata);
    compare(expected._statistics, streamedMetadata._statistics);
    EXPECT_TRUE(_descTestDataFactory->compare(content, spool->readAll()));
    EXPECT_TRUE(metadata._statistics.colors.empty());
    EXPECT_TRUE(metadata._statistics.lineages.empty());
}

TEST_F(SerializerServiceTests, simulationFiles)
{
    auto filename = _testDirectory / "simulation.sim";

    SimulationDesc before;
    before._mainData._energies.emplace_back(_descTestDataFactory->createNonDefaultEnergyDesc());
    before._timestep = 1234;
    before._realTime = std::chrono::milliseconds(9876543210);
    before._zoom = 3.5f;
    before._center = {111.0f, 222.0f};
    before._worldSize = {700, 300};
    before._simulationParameters.timestepSize.value = 0.5f;
    before._statistics.colors.emplace_back(createOverallSample(100));

    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(filename, before));

    SimulationDesc after;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromFiles(after, filename));

    EXPECT_EQ(before._timestep, after._timestep);
    EXPECT_EQ(before._realTime, after._realTime);
    EXPECT_EQ(before._zoom, after._zoom);
    EXPECT_EQ(before._center, after._center);
    EXPECT_EQ(before._worldSize, after._worldSize);
    EXPECT_EQ(before._simulationParameters.timestepSize.value, after._simulationParameters.timestepSize.value);
    EXPECT_TRUE(_descTestDataFactory->compare(before._mainData, after._mainData));
    compare(before._statistics, after._statistics);

    EXPECT_TRUE(_serializerService->deleteSimulation(filename));
    EXPECT_FALSE(std::filesystem::exists(filename));
}

TEST_F(SerializerServiceTests, simulationInfoFromFile)
{
    auto filename = _testDirectory / "simulation.sim";

    SimulationDesc simulation;
    simulation._mainData._energies.emplace_back(_descTestDataFactory->createNonDefaultEnergyDesc());
    simulation._timestep = 171204388;
    simulation._worldSize = {3000, 2000};
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(filename, simulation));

    SimulationFileInfo info;
    EXPECT_TRUE(_serializerService->deserializeSimulationInfoFromFile(info, filename));
    EXPECT_EQ(Const::ProgramVersion, info.version);
    EXPECT_EQ(171204388ull, info.timestep);
    EXPECT_EQ(IntVector2D(3000, 2000), info.worldSize);
}

TEST_F(SerializerServiceTests, simulationInfoFromFile_noSimulation)
{
    auto filename = _testDirectory / "other.sim";
    {
        std::ofstream stream(filename, std::ios::binary);
        stream << "not a simulation";
    }

    SimulationFileInfo info;
    EXPECT_FALSE(_serializerService->deserializeSimulationInfoFromFile(info, filename));
    EXPECT_FALSE(_serializerService->deserializeSimulationInfoFromFile(info, _testDirectory / "missing.sim"));
}

TEST_F(SerializerServiceTests, simulationParametersFile)
{
    auto filename = _testDirectory / "parameters.settings.json";

    SimulationParameters before;
    before.timestepSize.value = 0.5f;
    ASSERT_TRUE(_serializerService->serializeSimulationParametersToFile(filename, before));
    EXPECT_NE(std::string::npos, readFile(filename).find(Const::ProgramVersion));

    SimulationParameters after;
    ASSERT_TRUE(_serializerService->deserializeSimulationParametersFromFile(after, filename));

    EXPECT_EQ(before.timestepSize.value, after.timestepSize.value);
}

TEST_F(SerializerServiceTests, simulationParametersFile_assignsLocationIds)
{
    auto filename = _testDirectory / "parameters.settings.json";

    SimulationParameters before;
    before.numLayers = 1;
    before.layerOrderNumbers[0] = 2;
    before.layerIds[0] = 7;
    before.numSources = 1;
    before.sourceOrderNumbers[0] = 1;
    before.sourceIds[0] = 3;
    ASSERT_TRUE(_serializerService->serializeSimulationParametersToFile(filename, before));

    SimulationParameters after;
    ASSERT_TRUE(_serializerService->deserializeSimulationParametersFromFile(after, filename));

    EXPECT_EQ(1, after.layerIds[0]);
    EXPECT_EQ(2, after.sourceIds[0]);
}

TEST_F(SerializerServiceTests, statisticsHistory)
{
    SimulationDesc before;
    for (int i = 0; i < 5; ++i) {
        before._statistics.colors.emplace_back(createOverallSample(toDouble(i) * 100));
    }
    before._statistics.lineages.emplace(7, std::vector{createLineageSample(1000), createLineageSample(2000)});
    before._statistics.lineages.emplace(42, std::vector{createLineageSample(3000)});
    before._statistics.lineages.emplace(43, std::vector<LineageSample>{});

    std::string serialized;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(serialized, before));

    SimulationDesc after;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromString(after, serialized));

    compare(before._statistics, after._statistics);
}

TEST_F(SerializerServiceTests, statisticsHistoryWithManyLineages)
{
    auto constexpr NumLineages = 260;
    auto constexpr MaxSavedLineages = 250;

    SimulationDesc before;
    for (uint32_t lineageId = 1; lineageId <= NumLineages; ++lineageId) {
        // The higher the lineage id, the more creatures; the history samples suggest the opposite order
        for (uint32_t i = 0; i < lineageId; ++i) {
            before._mainData._creatures.emplace_back(CreatureDesc().lineageId(toInt(lineageId)));
        }
        before._statistics.lineages.emplace(lineageId, std::vector{createLineageSample(1000, toDouble(NumLineages - lineageId))});
    }

    std::string serialized;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(serialized, before));

    SimulationDesc after;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromString(after, serialized));

    // Only the lineages with the most creatures are saved
    StatisticsHistoryData expected;
    for (uint32_t lineageId = NumLineages - MaxSavedLineages + 1; lineageId <= NumLineages; ++lineageId) {
        expected.lineages.emplace(lineageId, before._statistics.lineages.at(lineageId));
    }
    compare(expected, after._statistics);
}

TEST_F(SerializerServiceTests, statisticsHistoryWithDeduplicatedColorTimelines)
{
    // Many color combinations share the same timeline; a few carry distinct data
    auto createSample = [](double base) {
        ColorSamples result;
        result.timestep = base + 1;
        result.systemClock = base + 2;
        for (uint32_t colorBitset = 1; colorBitset < 64; ++colorBitset) {
            ColorOverallDataPoint colorPoint;
            if (colorBitset == 0x1u) {
                colorPoint.numCreatures = base + 100;
            } else if (colorBitset == 0x2u) {
                colorPoint.numCreatures = base + 200;
            }
            result.data.emplace(colorBitset, colorPoint);
        }
        return result;
    };

    SimulationDesc before;
    for (int i = 0; i < 5; ++i) {
        before._statistics.colors.emplace_back(createSample(toDouble(i) * 100));
    }
    auto originalHistory = before._statistics;

    std::string serialized;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(serialized, before));
    compare(originalHistory, before._statistics);
    std::string repeated;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(repeated, before));
    EXPECT_EQ(serialized, repeated);
    compare(originalHistory, before._statistics);

    SimulationDesc after;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromString(after, serialized));

    compare(originalHistory, after._statistics);
}

TEST_F(SerializerServiceTests, emptyStatisticsHistory)
{
    SimulationDesc before;

    std::string serialized;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(serialized, before));

    SimulationDesc after;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromString(after, serialized));

    EXPECT_TRUE(after._statistics.colors.empty());
    EXPECT_TRUE(after._statistics.lineages.empty());
}

TEST_F(SerializerServiceTests, truncatedSimulationIsRejected)
{
    SimulationDesc before;
    before._mainData._energies.emplace_back(_descTestDataFactory->createNonDefaultEnergyDesc());
    before._statistics.colors.emplace_back(createOverallSample(100));

    std::string serialized;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(serialized, before));

    // Reads that fail in a deferred operation must be reported as an error instead of terminating the process
    for (auto length = size_t(0); length < serialized.size(); length += 7) {
        SimulationDesc after;
        EXPECT_FALSE(_serializerService->deserializeSimulationFromString(after, serialized.substr(0, length)));
    }
}

TEST_F(SerializerServiceTests, singleEnergyParticle)
{
    ContentDesc data;
    data._energies.emplace_back(_descTestDataFactory->createNonDefaultEnergyDesc());

    testSerializationAndDeserialization(data);
}

using ObjectParameter = DescTestDataFactory::ObjectParameter;
class SerializerServiceTests_AllCellTypes
    : public SerializerServiceTests
    , public testing::WithParamInterface<ObjectParameter>
{};

INSTANTIATE_TEST_SUITE_P(
    SerializerServiceTests_AllCellTypes,
    SerializerServiceTests_AllCellTypes,
    ::testing::ValuesIn(DescTestDataFactory::get().getAllObjectParameters()));

TEST_P(SerializerServiceTests_AllCellTypes, objectWithEmptyGenome)
{
    auto objectParameter = GetParam();

    ContentDesc data;
    if (objectParameter.objectType == ObjectType_Cell) {
        data.addCreature({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)}, CreatureDesc(), GenomeDesc());
    } else {
        data.objects({_descTestDataFactory->createNonDefaultObjectDesc(objectParameter)});
    }


    testSerializationAndDeserialization(data);
}

using NodeParameter = DescTestDataFactory::NodeParameter;
class SerializerServiceTests_AllNodeTypes
    : public SerializerServiceTests
    , public testing::WithParamInterface<NodeParameter>
{};

INSTANTIATE_TEST_SUITE_P(
    SerializerServiceTests_AllNodeTypes,
    SerializerServiceTests_AllNodeTypes,
    ::testing::ValuesIn(DescTestDataFactory::get().getAllNodeParameters()));

TEST_P(SerializerServiceTests_AllNodeTypes, objectWithNonEmptyGenome)
{
    auto nodeParameter = GetParam();

    auto [creature, genome] = _descTestDataFactory->createNonDefaultCreatureDesc(nodeParameter);

    auto data = ContentDesc().addCreature({ObjectDesc()}, creature, genome);

    testSerializationAndDeserialization(data);
}

TEST_F(SerializerServiceTests, streamedContentUsesTheExistingSnapshotAndSimulationFormats)
{
    ContentDesc content;
    content.addCreature({ObjectDesc().id(1000001).pos({12, 13}).type(CellDesc().usableEnergy(123)),
        ObjectDesc().id(1000002).pos({14, 13}).type(CellDesc().rawEnergy(17))}, CreatureDesc().lineageId(9),
        GenomeDesc().genes({GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
    content.addConnection(1000001, 1000002);
    content._energies.push_back(EnergyDesc().id(1000003).pos({11, 12}).vel({0.25f, -0.5f}).energy(19).color(3));
    DescContentSource source(content);
    std::ostringstream encoded(std::ios::binary);
    _serializerService->serializeContentSnapshot(source, encoded);
    EXPECT_EQ(content, _serializerService->deserializeContentSnapshot(encoded.str()));
    auto legacy = _serializerService->serializeContentSnapshot(content);
    std::istringstream legacyInput(legacy, std::ios::binary);
    auto spool = ContentSpool::fromSnapshot(legacyInput);
    EXPECT_EQ(content, spool->readAll());
    SimulationDesc simulation;
    simulation._timestep = 123;
    simulation._worldSize = {256, 256};
    simulation._mainData = content;
    auto oldFile = _testDirectory / "stream-reference.sim";
    auto newFile = _testDirectory / "stream-new.sim";
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(oldFile, simulation));
    ASSERT_TRUE(_serializerService->serializeSimulationToFiles(newFile, simulation, source, simulation._statistics));
    auto decompressed = [](std::filesystem::path const& path)
    {
        zstd::ifstream input(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    EXPECT_EQ(decompressed(oldFile), decompressed(newFile));
    SimulationDesc metadata;
    auto loaded = ContentSpool::fromSimulationFile(oldFile, metadata);
    EXPECT_EQ(123, metadata._timestep);
    EXPECT_TRUE(metadata._mainData.isEmpty());
    EXPECT_EQ(content, loaded->readAll());
    std::string cloudBytes;
    ASSERT_TRUE(_serializerService->serializeSimulationToString(cloudBytes, simulation));
    SimulationDesc cloudMetadata;
    auto cloudSource = ContentSpool::fromSimulationString(cloudBytes, cloudMetadata);
    EXPECT_TRUE(_descTestDataFactory->compare(content, cloudSource->readAll()));
    EXPECT_EQ(123, cloudMetadata._timestep);
    SimulationDesc normal;
    ASSERT_TRUE(_serializerService->deserializeSimulationFromFiles(normal, newFile));
    EXPECT_TRUE(_descTestDataFactory->compare(content, normal._mainData));
}

TEST_F(SerializerServiceTests, streamedSnapshotRejectsTruncationAndCanBeReadRepeatedly)
{
    auto content = ContentDesc().addObjects({ObjectDesc().id(1000001).type(FluidDesc().energy(17))});
    DescContentSource source(content);
    std::ostringstream encoded(std::ios::binary);
    _serializerService->serializeContentSnapshot(source, encoded);
    auto bytes = encoded.str();
    std::istringstream input(bytes, std::ios::binary);
    auto spool = ContentSpool::fromSnapshot(input);
    EXPECT_EQ(content, spool->readAll());
    EXPECT_EQ(content, spool->readAll());
    bytes.resize(bytes.size() / 2);
    std::istringstream truncated(bytes, std::ios::binary);
    EXPECT_THROW(ContentSpool::fromSnapshot(truncated), std::exception);
}
