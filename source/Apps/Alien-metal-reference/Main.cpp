#include <Apps/ReferenceSnapshot.h>

#include <fstream>
#include <iostream>
#include <stdexcept>

#include <Engine/Interface/TestData/PhysicsReferenceCases.h>
#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalPhysicsSettingsConverter.h>
#include <Engine/Impl/Metal/MetalSceneConverter.h>

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 5)
    {
        std::cerr << "Usage: alien-metal-reference output.json [case-prefix [snapshot-directory | --physics-replay snapshot.content]]\n";
        return 2;
    }
    try
    {
        boost::json::array cases;
        std::string device;
        for (auto const& fixture : PhysicsReference::loadCaptureCases(argc, argv))
        {
            auto birthCase = fixture.name.starts_with("constructor_birth_") || fixture.name.starts_with("constructor_geometry_")
                || fixture.name.starts_with("constructor_offspring_") || fixture.name.starts_with("constructor_genome_");
            auto constructorCase = fixture.name.starts_with("constructor_preparation_") || birthCase;
            auto genomeCase = fixture.name.starts_with("injector_") || constructorCase;
            auto settings = AlienMetal::MetalPhysicsSettingsConverter::convert(fixture.worldSize, fixture.parameters, fixture.initialTimestep);
            settings.enableConstructorPreparation = constructorCase;
            settings.enableSameCreatureConstruction = birthCase;
            settings.enableOffspringConstruction = fixture.name.starts_with("constructor_offspring_");
            settings.enableGenomeMutation = fixture.name.starts_with("constructor_genome_");
            AlienMetal::MetalPhysics physics(settings);
            if (device.empty())
            {
                device = physics.getDeviceName();
            }
            auto buffers = AlienMetal::MetalSceneConverter::toBuffers(fixture.content);
            physics.setParticles(
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.cellStates,
                buffers.creatureStates,
                buffers.neuralNetworks,
                buffers.neuralStates,
                buffers.signalCells,
                buffers.signalEntries,
                buffers.sensorCells,
                buffers.geneNodeCounts,
                buffers.muscleCells,
                buffers.constructorGenes,
                buffers.constructorNodes,
                buffers.genomeGenes,
                buffers.genomeNodes,
                buffers.genomeEntries,
                buffers.genomeStates,
                buffers.objectIds);
            physics.setEnergyParticles(buffers.energies, buffers.energyIds, buffers.nextEntityId);
            auto description = fixture.content;
            boost::json::array snapshots;
            int completed = 0;
            for (auto step : fixture.snapshotSteps)
            {
                physics.step(step - completed);
                completed = step;
                AlienMetal::MetalSceneConverter::updateScene(
                    description,
                    physics.getParticles(),
                    physics.getConnectionStorage(),
                    physics.getParticleProperties(),
                    physics.getObjectEnergies(),
                    physics.getEnergyParticles(),
                    physics.getEnergyIds(),
                    physics.getCellStates(),
                    physics.getCreatureStates(),
                    physics.getNeuralStates(),
                    physics.getSignalCells(),
                    physics.getSignalEntries(),
                    physics.getSensorCells(),
                    physics.getMuscleCells(),
                    true,
                    physics.getGenomeStates(),
                    physics.getGenomeNodes(),
                    physics.getNeuralNetworks(),
                    physics.getGenomeGenes(),
                    physics.getGenomeEntries());
                auto liveDescription = AlienMetal::MetalSceneConverter::getLiveScene(description);
                PhysicsReference::saveCaptureSnapshot(argc, argv, fixture, liveDescription, step);
                boost::json::array sourcePositions;
                for (auto const& position : physics.getSourcePositions())
                {
                    sourcePositions.emplace_back(boost::json::array{position.x, position.y});
                }
                snapshots.emplace_back(boost::json::object{
                    {"step", step},
                    {"timestep", physics.getTimestep()},
                    {"sourcePositions", std::move(sourcePositions)},
                    {"externalEnergy", physics.getExternalEnergy()},
                    {"objects", PhysicsReference::captureState(liveDescription, step == 0, genomeCase, constructorCase, birthCase)},
                    {"creatures", PhysicsReference::captureCreatures(liveDescription, genomeCase)},
                    {"energies", PhysicsReference::captureEnergies(liveDescription)}});
                if (genomeCase)
                {
                    snapshots.back().as_object()["genomes"] = PhysicsReference::captureGenomes(
                        liveDescription,
                        fixture.name.starts_with("constructor_genome_"),
                        (fixture.name.starts_with("constructor_genome_prune_") || fixture.name.starts_with("constructor_genome_graph_")
                         || fixture.name.starts_with("constructor_genome_void_") || fixture.name.starts_with("constructor_genome_cell_type_")
                         || (fixture.name.starts_with("constructor_genome_cell_mode_") || fixture.name.starts_with("constructor_genome_cell_properties_"))),
                        (fixture.name.starts_with("constructor_genome_cell_mode_") || fixture.name.starts_with("constructor_genome_cell_properties_")));
                }
            }
            cases.emplace_back(boost::json::object{
                {"name", fixture.name},
                {"deterministic", fixture.deterministic},
                {"worldSize", boost::json::array{fixture.worldSize.x, fixture.worldSize.y}},
                {"timestepSize", fixture.parameters.timestepSize.value},
                {"particleSplitEnergy", PhysicsReference::captureSplitThresholds(fixture.parameters)},
                {"radiationVelocityPerturbation", SimulationParameters::radiationVelocityPerturbation},
                {"radiation", PhysicsReference::captureRadiationSettings(fixture)},
                {"budget", PhysicsReference::captureBudgetSettings(fixture.parameters)},
                {"transformation", PhysicsReference::captureTransformationSettings(fixture.parameters)},
                {"aging", PhysicsReference::captureAgingSettings(fixture.parameters)},
                {"cellFunctions", PhysicsReference::captureCellFunctionSettings(fixture)},
                {"sources", PhysicsReference::captureSources(fixture)},
                {"snapshots", std::move(snapshots)}});
            std::cout << "Captured Metal reference: " << fixture.name << '\n';
        }
        if (cases.empty())
        {
            throw std::runtime_error("No Metal reference cases match the requested prefix");
        }
        boost::json::object output{{"schemaVersion", 1}, {"backend", "Metal"}, {"device", device}, {"cases", std::move(cases)}};
        std::ofstream stream(argv[1]);
        stream << boost::json::serialize(output) << '\n';
        stream.close();
        if (!stream)
        {
            throw std::runtime_error("Could not write Metal reference output");
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
