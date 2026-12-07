#pragma once

#include <filesystem>
#include <string>
#include <iosfwd>

#include <boost/json/value.hpp>

#include <Base/Definitions.h>
#include <Base/Singleton.h>

#include <Data/Descs.h>
#include <Data/ContentSource.h>
#include <Data/StatisticsHistory.h>

#include "Definitions.h"

struct SimulationFileInfo
{
    std::string version;
    uint64_t timestep = 0;
    IntVector2D worldSize;
};

class SerializerService
{
    MAKE_SINGLETON(SerializerService);

public:
    bool serializeSimulationToFiles(std::filesystem::path const& filename, SimulationDesc const& data) const;
    bool serializeSimulationToFiles(std::filesystem::path const& filename, SimulationDesc const& metadata, ContentDesc const& content) const;
    bool serializeSimulationToFiles(
        std::filesystem::path const& filename, SimulationDesc const& metadata, ContentDesc const& content, StatisticsHistoryData const& statistics) const;
    bool serializeSimulationToFiles(
        std::filesystem::path const& filename, SimulationDesc const& metadata, ContentSource const& content, StatisticsHistoryData const& statistics) const;
    bool deserializeSimulationToSink(SimulationDesc& metadata, ContentSink& sink, std::filesystem::path const& filename) const;
    bool deserializeSimulationStringToSink(SimulationDesc& metadata, ContentSink& sink, std::string const& input) const;
    bool deserializeSimulationFromFiles(SimulationDesc& data, std::filesystem::path const& filename) const;
    bool deserializeSimulationInfoFromFile(SimulationFileInfo& info, std::filesystem::path const& filename) const;  // Reads only the beginning of the file
    bool deleteSimulation(std::filesystem::path const& filename) const;

    bool serializeSimulationToString(std::string& output, SimulationDesc const& input) const;
    bool serializeSimulationToString(std::string& output, SimulationDesc const& metadata, ContentSource const& content,
        StatisticsHistoryData const& statistics) const;
    bool deserializeSimulationFromString(SimulationDesc& output, std::string const& input) const;

    bool serializeGenomeToFile(std::filesystem::path const& filename, GenomeDesc const& genome) const;
    bool deserializeGenomeFromFile(GenomeDesc& genome, std::filesystem::path const& filename) const;

    bool serializeGenomeToString(std::string& output, GenomeDesc const& genome) const;
    bool deserializeGenomeFromString(GenomeDesc& genome, std::string const& input) const;

    bool serializeSimulationParametersToFile(std::filesystem::path const& filename, SimulationParameters const& parameters) const;
    bool deserializeSimulationParametersFromFile(SimulationParameters& parameters, std::filesystem::path const& filename) const;

    bool serializeContentToFile(std::filesystem::path const& filename, ContentDesc const& content) const;
    bool deserializeContentFromFile(ContentDesc& content, std::filesystem::path const& filename) const;

    std::string serializeContentSnapshot(ContentDesc const& content) const;
    void serializeContentSnapshot(ContentDesc const& content, std::ostream& output) const;
    ContentDesc deserializeContentSnapshot(std::string const& snapshot) const;
    ContentDesc deserializeContentSnapshot(std::istream& input) const;
    void serializeContentSnapshot(ContentSource const& content, std::ostream& output) const;
    void deserializeContentSnapshot(ContentSink& sink, std::istream& input) const;
    void serializeObjectRecord(ObjectDesc const& object, std::ostream& output) const;
    ObjectDesc deserializeObjectRecord(std::istream& input) const;
    void serializeEnergyRecord(EnergyDesc const& energy, std::ostream& output) const;
    EnergyDesc deserializeEnergyRecord(std::istream& input) const;
    void serializeCreatureRecord(CreatureDesc const& creature, std::ostream& output) const;
    CreatureDesc deserializeCreatureRecord(std::istream& input) const;
    void serializeGenomeRecord(GenomeDesc const& genome, std::ostream& output) const;
    GenomeDesc deserializeGenomeRecord(std::istream& input) const;


    boost::json::value serializeToJson(ObjectDesc const& object, bool omitDefaultValues = true) const;
    boost::json::value serializeToJson(EnergyDesc const& energy, bool omitDefaultValues = true) const;
    boost::json::value serializeToJson(CreatureDesc const& creature, bool omitDefaultValues = true) const;
    boost::json::value serializeToJson(GenomeDesc const& genome, bool omitDefaultValues = true) const;
    boost::json::value serializeToJson(GeneDesc const& gene, bool omitDefaultValues = true) const;
    boost::json::value serializeToJson(NodeDesc const& node, bool omitDefaultValues = true) const;

    void deserializeFromJson(ObjectDesc& object, boost::json::value const& json, bool patch = false) const;
    void deserializeFromJson(EnergyDesc& energy, boost::json::value const& json, bool patch = false) const;
    void deserializeFromJson(CreatureDesc& creature, boost::json::value const& json, bool patch = false) const;
    void deserializeFromJson(GenomeDesc& genome, boost::json::value const& json, bool patch = false) const;
    void deserializeFromJson(GeneDesc& gene, boost::json::value const& json, bool patch = false) const;
    void deserializeFromJson(NodeDesc& node, boost::json::value const& json, bool patch = false) const;

    boost::json::value getJsonFormatOfObject() const;
    boost::json::value getJsonFormatOfGenome() const;

private:
    void deserializeSimulationToSinkStream(SimulationDesc& metadata, ContentSink& sink, std::istream& stream) const;
    void serializeDescription(ContentDesc const& description, std::ostream& stream) const;
    bool deserializeDescription(ContentDesc& description, std::filesystem::path const& filename) const;
    void deserializeDescription(ContentDesc& description, std::istream& stream) const;

    void serializeSimulation(SimulationDesc const& data, std::ostream& stream) const;
    void serializeSimulation(SimulationDesc const& metadata, ContentDesc const& content, std::ostream& stream) const;
    void serializeSimulation(
        SimulationDesc const& metadata, ContentDesc const& content, StatisticsHistoryData const& statistics, std::ostream& stream) const;
    void deserializeSimulation(SimulationDesc& data, std::istream& stream) const;

    void serializeSettings(SimulationParameters const& parameters, std::ostream& stream) const;
    void deserializeSettings(SimulationParameters& parameters, std::istream& stream) const;

    bool wrapGenome(ContentDesc& output, GenomeDesc const& input) const;
    bool unwrapGenome(GenomeDesc& output, ContentDesc& input) const;
};
