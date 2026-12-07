#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include <Persister/Interface/SerializerService.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

namespace
{
    void require(bool value, std::string const& message)
    {
        if (!value)
        {
            throw std::runtime_error(message);
        }
    }

    void near(float actual, float expected, std::string const& field)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) < 0.0005f, "Unexpected CLI output " + field);
    }

    SimulationDesc load(std::filesystem::path const& file)
    {
        SimulationDesc result;
        require(SerializerService::get().deserializeSimulationFromFiles(result, file), "Could not read fixture " + file.string());
        return result;
    }

    SimulationDesc fixture()
    {
        SimulationDesc result;
        result._timestep = 100;
        result._realTime = std::chrono::milliseconds(1234);
        result._worldSize = {128, 128};
        auto& parameters = result._simulationParameters;
        parameters.friction.baseValue = 0;
        parameters.innerFriction.value = 0;
        parameters.pressureStrength.value = 0;
        parameters.viscosityStrength.value = 0;
        parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        parameters.numLayers = 1;
        parameters.layerOrderNumbers[0] = 1;
        parameters.layerIds[0] = 1;
        parameters.layerPosition.layerValues[0] = {20, 20};
        parameters.layerVelocity.layerValues[0] = {0.5f, 0.25f};
        parameters.numSources = 1;
        parameters.sourceOrderNumbers[0] = 2;
        parameters.sourceIds[0] = 2;
        parameters.sourcePosition.sourceValues[0] = {40, 40};
        parameters.sourceVelocity.sourceValues[0] = {0.25f, 0.5f};
        result._mainData._objects = {
            ObjectDesc().pos({10, 10}).vel({0.5f, 0.25f}).type(SolidDesc().energy(10)),
            ObjectDesc().pos({30, 30}).type(FluidDesc().energy(20)),
            ObjectDesc().pos({50, 50}).type(FreeCellDesc().energy(30))};
        result._mainData.addCreature(
            {ObjectDesc().pos({70, 70}).type(CellDesc().usableEnergy(100))},
            CreatureDesc().lineageId(7).generation(5),
            GenomeDesc().applyMetaMutations(false).name("CLI fixture genome").genes({GeneDesc().name("Root").nodes({NodeDesc().color(3)})}));
        result._mainData.assignNewEntityIds();
        return result;
    }

    void benchmarkReadback(SimulationDesc const& input, int iterations)
    {
        using namespace AlienMetal;
        require(iterations > 0 && iterations <= 128, "Readback benchmarks require between 1 and 128 iterations");
        require(input._mainData._objects.size() <= 4100, "Readback benchmarks are limited to 4100 objects");
        auto buffers = MetalSceneConverter::toBuffers(input._mainData);
        SceneView view{
            .particles = buffers.particles,
            .connections = buffers.connections,
            .properties = buffers.properties,
            .objectEnergies = buffers.objectEnergies,
            .energies = buffers.energies,
            .cellStates = buffers.cellStates,
            .creatureStates = buffers.creatureStates,
            .neuralStates = buffers.neuralStates,
            .signalCells = buffers.signalCells,
            .signalEntries = buffers.signalEntries,
            .sensorCells = buffers.sensorCells,
            .muscleCells = buffers.muscleCells,
            .genomeStates = buffers.genomeStates,
            .genomeNodes = buffers.genomeNodes,
            .neuralNetworks = buffers.neuralNetworks,
            .genomeGenes = buffers.genomeGenes,
            .genomeEntries = buffers.genomeEntries};
        auto normalized = MetalSceneConverter::updateOwnedScene(input._mainData, view, buffers.energyIds, true);
        auto measure = [&](bool transferOwnership)
        {
            auto current = normalized;
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < iterations; ++i)
            {
                current = transferOwnership ? MetalSceneConverter::updateOwnedScene(std::move(current), view, buffers.energyIds, true)
                                            : MetalSceneConverter::updateOwnedScene(current, view, buffers.energyIds, true);
            }
            auto microseconds = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
            require(current == normalized, "Readback benchmark changed the source state");
            return microseconds;
        };
        measure(false);
        measure(true);
        for (int i = 0; i < 3; ++i)
        {
            auto firstTime = measure(i % 2 != 0);
            auto secondTime = measure(i % 2 == 0);
            auto copyTime = i % 2 == 0 ? firstTime : secondTime;
            auto ownedTime = i % 2 == 0 ? secondTime : firstTime;
            std::cout << "Readback " << input._mainData._objects.size() << " objects x " << iterations << ": copy_us=" << copyTime << " owned_us=" << ownedTime
                      << '\n';
        }
    }

    void verify(SimulationDesc const& input, SimulationDesc const& output, uint64_t steps)
    {
        require(output._timestep == input._timestep + steps, "Incorrect output timestep");
        require(output._worldSize == input._worldSize, "World dimensions changed");
        require(output._realTime >= input._realTime, "Real time moved backward");
        require(output._mainData._objects.size() == input._mainData._objects.size(), "Object population changed");
        require(output._mainData._creatures.size() == 1, "Creature metadata was lost");
        require(output._mainData._genomes == input._mainData._genomes, "Genome metadata changed");
        auto delta = static_cast<float>(steps) * input._simulationParameters.timestepSize.value;
        for (size_t i = 0; i < output._mainData._objects.size(); ++i)
        {
            auto const& before = input._mainData._objects.at(i);
            auto const& after = output._mainData._objects.at(i);
            require(before._id == after._id, "Object identity changed");
            near(after._pos.x, before._pos.x + before._vel.x * delta, "position.x");
            near(after._pos.y, before._pos.y + before._vel.y * delta, "position.y");
            near(after._vel.x, before._vel.x, "velocity.x");
            near(after._vel.y, before._vel.y, "velocity.y");
        }
        auto const& parameters = output._simulationParameters;
        near(parameters.layerPosition.layerValues[0].x, input._simulationParameters.layerPosition.layerValues[0].x + 0.5f * delta, "layer position");
        near(parameters.sourcePosition.sourceValues[0].y, input._simulationParameters.sourcePosition.sourceValues[0].y + 0.5f * delta, "source position");
        near(output._mainData._objects.at(3).getCellRef()._usableEnergy, 100, "cell energy");
        require(!output._statistics.colors.empty(), "Statistics history was not saved");
        require(output._statistics.lineages.contains(7), "Lineage statistics were not saved");
    }
}

int main(int argc, char** argv)
{
    try
    {
        require(argc >= 3, "Expected a fixture command and file arguments");
        auto mode = std::string(argv[1]);
        if ((mode == "write" && argc == 3) || (mode == "write-readback-workload" && (argc == 3 || argc == 4)))
        {
            auto input = fixture();
            if (mode == "write-readback-workload")
            {
                auto count = argc == 4 ? std::stoul(argv[3]) : 256ul;
                require(count > 0 && count <= 4096, "Readback workloads require between 1 and 4096 additional objects");
                auto columns = count <= 256 ? 32ul : 64ul;
                if (count > 256)
                {
                    input._worldSize = {256, 384};
                }
                for (unsigned long i = 0; i < count; ++i)
                {
                    auto x = static_cast<float>(i % columns);
                    auto y = static_cast<float>(i / columns);
                    input._mainData._objects.push_back(ObjectDesc().pos({2.0f + 4 * x, 92.0f + 4 * y}).vel({0.1f, 0}).type(SolidDesc().energy(10)));
                }
                input._mainData.assignNewEntityIds();
            }
            require(SerializerService::get().serializeSimulationToFiles(argv[2], input), "Could not save CLI input fixture");
        }
        else if (mode == "benchmark-readback" && (argc == 3 || argc == 4))
        {
            benchmarkReadback(load(argv[2]), argc == 4 ? std::stoi(argv[3]) : 32);
        }
        else if (mode == "verify" && argc == 5)
        {
            verify(load(argv[2]), load(argv[3]), std::stoull(argv[4]));
        }
        else if (mode == "compare" && argc == 4)
        {
            auto first = load(argv[2]);
            auto second = load(argv[3]);
            require(first._mainData == second._mainData, "Resumed deterministic scene differs from uninterrupted simulation");
            require(first._simulationParameters == second._simulationParameters, "Resumed parameters differ");
            require(first._timestep == second._timestep, "Resumed timestep differs");
        }
        else
        {
            throw std::invalid_argument("Invalid fixture command");
        }
        std::cout << "CLI fixture check passed\n";
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
