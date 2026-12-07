#include "SimulationRecorder.h"

#include <Data/ContentSource.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <locale>

#include <boost/json.hpp>

#include <Base/ExitScopeGuard.h>
#include <Base/Resources.h>
#include <Engine/Interface/SimulationFacade.h>
#include <Persister/Interface/SerializerService.h>

#include "CommandLineArguments.h"

namespace
{
    bool isWithin(std::filesystem::path const& path, std::filesystem::path const& parent)
    {
        auto relative = path.lexically_relative(parent);
        return !relative.empty() && *relative.begin() != "..";
    }
}

SimulationRecorder::SimulationRecorder(SimulationFacade facade, CommandLineArguments const& arguments, SimulationDesc const& input)
    : _facade(std::move(facade))
    , _directory(std::filesystem::weakly_canonical(arguments.recordingDirectory))
    , _startTimestep(_facade->getCurrentTimestep())
    , _statisticsInterval(arguments.statisticsInterval)
    , _checkpointInterval(arguments.checkpointInterval)
    , _keepCheckpoints(arguments.keepCheckpoints)
{
    if (arguments.recordingDirectory.empty() || _statisticsInterval == 0 || (_checkpointInterval && *_checkpointInterval == 0) || _keepCheckpoints == 0
        || _keepCheckpoints > CommandLineArguments::MAX_RETAINED_CHECKPOINTS || _facade->isSimulationRunning())
    {
        throw std::invalid_argument("Recording requires valid intervals, retention, and a simulation stepped by the CLI.");
    }
    auto finalOutput = std::filesystem::weakly_canonical(arguments.outputFilename);
    if (finalOutput == _directory || finalOutput == _directory / "statistics.jsonl" || isWithin(finalOutput, _directory / "checkpoints"))
    {
        throw std::invalid_argument("The final output filename overlaps the recording statistics or checkpoints.");
    }
    std::filesystem::create_directories(_directory.parent_path());
    if (!std::filesystem::create_directory(_directory))
    {
        throw std::runtime_error("The recording directory already exists. Choose a new directory.");
    }
    _output.open(_directory / "statistics.jsonl", std::ios::out | std::ios::binary);
    _output.imbue(std::locale::classic());
    if (!_output)
    {
        throw std::runtime_error("Could not open the recording statistics file.");
    }
    std::filesystem::create_directory(_directory / "checkpoints");
    if (std::filesystem::exists(finalOutput)
        && (std::filesystem::equivalent(finalOutput, _directory) || std::filesystem::equivalent(finalOutput, _directory / "statistics.jsonl")))
    {
        throw std::invalid_argument("The final output filename aliases the recording directory or statistics.");
    }
    auto ancestor = finalOutput;
    while (!ancestor.empty())
    {
        if (std::filesystem::exists(ancestor) && std::filesystem::equivalent(ancestor, _directory / "checkpoints"))
        {
            throw std::invalid_argument("The final output filename aliases the recording checkpoints.");
        }
        auto parent = ancestor.parent_path();
        if (parent == ancestor)
        {
            break;
        }
        ancestor = std::move(parent);
    }
    _metadata._zoom = input._zoom;
    _metadata._center = input._center;
    _metadata._worldSize = _facade->getWorldSize();
    boost::json::object header{
        {"recordType", "start"},
        {"schemaVersion", 1},
        {"programVersion", Const::ProgramVersion},
        {"input", arguments.inputFilename},
        {"device", _facade->getGpuName()},
        {"timestep", _startTimestep},
        {"timestepSize", input._simulationParameters.timestepSize.value},
        {"worldSize", boost::json::array{_metadata._worldSize.x, _metadata._worldSize.y}},
        {"statisticsInterval", _statisticsInterval},
        {"keepCheckpoints", _keepCheckpoints}};
    header["checkpointInterval"] = _checkpointInterval ? boost::json::value(*_checkpointInterval) : boost::json::value(nullptr);
    _output << boost::json::serialize(header) << '\n';
    writeStatistics(std::chrono::milliseconds(0));
}

uint64_t SimulationRecorder::limitChunk(uint64_t requested) const
{
    auto steps = _facade->getCurrentTimestep() - _startTimestep;
    auto result = std::min(requested, _statisticsInterval - steps % _statisticsInterval);
    if (_checkpointInterval)
    {
        result = std::min(result, *_checkpointInterval - steps % *_checkpointInterval);
    }
    return result;
}

void SimulationRecorder::process(std::chrono::milliseconds elapsed, bool finished)
{
    auto timestep = _facade->getCurrentTimestep();
    auto steps = timestep - _startTimestep;
    if ((finished || steps % _statisticsInterval == 0) && _lastStatisticsTimestep != timestep)
    {
        writeStatistics(elapsed);
    }
    if (_checkpointInterval && steps != 0 && steps % *_checkpointInterval == 0 && _lastCheckpointTimestep != timestep)
    {
        writeCheckpoint(elapsed);
    }
}

void SimulationRecorder::finish(std::chrono::milliseconds elapsed)
{
    process(elapsed, true);
    _output << boost::json::serialize(boost::json::object{
        {"recordType", "end"}, {"timestep", _facade->getCurrentTimestep()}, {"elapsedMs", elapsed.count()}, {"realTimeMs", _facade->getRealTime().count()}})
            << '\n';
    flush();
}

void SimulationRecorder::writeStatistics(std::chrono::milliseconds elapsed)
{
    auto statistics = _facade->getStatisticsEntry();
    auto const& objects = statistics.objectStatistics;
    if (!std::isfinite(objects.totalInternalEnergy))
    {
        throw std::runtime_error("Cannot record non-finite simulation energy.");
    }
    auto timestep = _facade->getCurrentTimestep();
    _output << boost::json::serialize(boost::json::object{
        {"recordType", "statistics"},
        {"timestep", timestep},
        {"elapsedMs", elapsed.count()},
        {"realTimeMs", _facade->getRealTime().count()},
        {"lineageCount", statistics.lineageEntries.size()},
        {"objects",
         boost::json::object{
             {"numSolidObjects", objects.numSolidObjects},
             {"numFluidObjects", objects.numFluidObjects},
             {"numFreeCellObjects", objects.numFreeCellObjects},
             {"numCellObjects", objects.numCellObjects},
             {"numEnergyParticles", objects.numEnergyParticles},
             {"totalInternalEnergy", objects.totalInternalEnergy}}}})
            << '\n';
    for (auto const& lineage : statistics.lineageEntries)
    {
        if (!std::isfinite(lineage.sumMutationRates) || !std::isfinite(lineage.sumCreatureEnergy) || !std::isfinite(lineage.totalMutations)
            || !std::isfinite(lineage.totalAttackedEnergy) || !std::isfinite(lineage.totalMuscleActivity))
        {
            throw std::runtime_error("Cannot record non-finite lineage statistics.");
        }
        _output << boost::json::serialize(boost::json::object{
            {"recordType", "lineage"},
            {"timestep", timestep},
            {"lineageId", lineage.lineageId},
            {"colorBitset", lineage.colorBitset},
            {"numCreatures", lineage.numCreatures},
            {"numGenomes", lineage.numGenomes},
            {"sumCreatureCells", lineage.sumCreatureCells},
            {"sumCreatureGenerations", lineage.sumCreatureGenerations},
            {"sumGenomeNodes", lineage.sumGenomeNodes},
            {"sumMutationRates", lineage.sumMutationRates},
            {"sumCreatureEnergy", lineage.sumCreatureEnergy},
            {"representativeCellId", lineage.representativeCellId},
            {"numCreatedCreatures", lineage.numCreatedCreatures},
            {"totalMutations", lineage.totalMutations},
            {"totalAttackedEnergy", lineage.totalAttackedEnergy},
            {"totalMuscleActivity", lineage.totalMuscleActivity}})
                << '\n';
    }
    _output << boost::json::serialize(
        boost::json::object{{"recordType", "sampleEnd"}, {"timestep", timestep}, {"lineageCount", statistics.lineageEntries.size()}})
            << '\n';
    flush();
    _lastStatisticsTimestep = _facade->getCurrentTimestep();
}

void SimulationRecorder::writeCheckpoint(std::chrono::milliseconds elapsed)
{
    if (_checkpointNumber == std::numeric_limits<uint64_t>::max())
    {
        throw std::overflow_error("The checkpoint sequence is exhausted.");
    }
    auto timestep = _facade->getCurrentTimestep();
    auto name = "checkpoint_" + std::to_string(++_checkpointNumber) + "_t" + std::to_string(timestep) + ".sim";
    auto destination = _directory / "checkpoints" / name;
    auto pending = destination;
    pending += ".pending";
    ExitScopeGuard cleanup(
        [&]
        {
            std::error_code error;
            std::filesystem::remove(pending, error);
        });
    _metadata._timestep = timestep;
    _metadata._realTime = _facade->getRealTime();
    _metadata._simulationParameters = _facade->getSimulationParameters();
    auto const& history = _facade->getStatisticsHistory();
    bool written = false;
    _facade->readContentSource(
        [&](ContentSource const& content)
        {
            std::lock_guard lock(history.getMutex());
            written = SerializerService::get().serializeSimulationToFiles(pending, _metadata, content, history.getDataRef());
        });
    if (!written)
    {
        throw std::runtime_error("Could not write the periodic checkpoint.");
    }
    std::filesystem::rename(pending, destination);
    _checkpoints.push_back(destination);
    while (_checkpoints.size() > _keepCheckpoints)
    {
        std::filesystem::remove(_checkpoints.front());
        _checkpoints.pop_front();
    }
    _lastCheckpointTimestep = timestep;
    _output << boost::json::serialize(
        boost::json::object{{"recordType", "checkpoint"}, {"timestep", timestep}, {"elapsedMs", elapsed.count()}, {"file", "checkpoints/" + name}})
            << '\n';
    flush();
}

void SimulationRecorder::flush()
{
    _output.flush();
    if (!_output)
    {
        throw std::runtime_error("Could not write the recording statistics. The simulation has stopped.");
    }
}
