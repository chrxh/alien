#include <Apps/ReferenceSnapshot.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

#include <Base/ExitScopeGuard.h>
#include <Base/GlobalSettings.h>

#include <Engine/Impl/SimulationFacadeImpl.h>
#include <Engine/Interface/TestData/PhysicsReferenceCases.h>

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 5)
    {
        std::cerr << "Usage: alien-cuda-reference output.json [case-prefix [snapshot-directory | --physics-replay snapshot.content]]\n";
        return 2;
    }
    try
    {
        GlobalSettings::get().setDebugMode(false);
        auto simulation = std::make_shared<_SimulationFacadeImpl>();
        _SimulationFacadeImpl::set(simulation);
        ExitScopeGuard cleanup([] { _SimulationFacadeImpl::set(nullptr); });
        boost::json::array cases;
        std::string device;
        for (auto const& fixture : PhysicsReference::loadCaptureCases(argc, argv))
        {
            auto birthCase = fixture.name.starts_with("constructor_birth_") || fixture.name.starts_with("constructor_geometry_")
                || fixture.name.starts_with("constructor_offspring_") || fixture.name.starts_with("constructor_genome_");
            auto constructorCase = fixture.name.starts_with("constructor_preparation_") || birthCase;
            auto genomeCase = fixture.name.starts_with("injector_") || constructorCase;
            simulation->newSimulation(fixture.initialTimestep, fixture.worldSize, fixture.parameters);
            if (device.empty())
            {
                device = simulation->getGpuName();
            }
            simulation->setSimulationData(fixture.content);
            boost::json::array snapshots;
            int completed = 0;
            for (auto step : fixture.snapshotSteps)
            {
                if (step > completed)
                {
                    simulation->calcTimesteps(step - completed);
                    completed = step;
                }
                auto description = simulation->getSimulationData();
                PhysicsReference::saveCaptureSnapshot(argc, argv, fixture, description, step);
                snapshots.emplace_back(boost::json::object{
                    {"step", step},
                    {"timestep", simulation->getCurrentTimestep()},
                    {"sourcePositions", PhysicsReference::captureSourcePositions(simulation->getSimulationParameters())},
                    {"externalEnergy", simulation->getSimulationParameters().externalEnergy.value},
                    {"objects", PhysicsReference::captureState(description, step == 0, genomeCase, constructorCase, birthCase)},
                    {"creatures", PhysicsReference::captureCreatures(description, genomeCase)},
                    {"energies", PhysicsReference::captureEnergies(description)}});
                if (genomeCase)
                {
                    snapshots.back().as_object()["genomes"] = PhysicsReference::captureGenomes(description,
                        fixture.name.starts_with("constructor_genome_"), (fixture.name.starts_with("constructor_genome_prune_") || fixture.name.starts_with("constructor_genome_graph_") || fixture.name.starts_with("constructor_genome_void_") || fixture.name.starts_with("constructor_genome_cell_type_") || (fixture.name.starts_with("constructor_genome_cell_mode_") || fixture.name.starts_with("constructor_genome_cell_properties_"))), (fixture.name.starts_with("constructor_genome_cell_mode_") || fixture.name.starts_with("constructor_genome_cell_properties_")));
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
            simulation->closeSimulation();
            std::cout << "Captured CUDA reference: " << fixture.name << '\n';
        }
        if (cases.empty())
        {
            throw std::runtime_error("No CUDA reference cases match the requested prefix");
        }
        boost::json::object output{
            {"schemaVersion", 1},
            {"backend", "CUDA"},
            {"device", device},
            {"cases", std::move(cases)}};
        std::ofstream stream(argv[1]);
        stream << boost::json::serialize(output) << '\n';
        stream.close();
        if (!stream)
        {
            throw std::runtime_error("Could not write CUDA reference output");
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
