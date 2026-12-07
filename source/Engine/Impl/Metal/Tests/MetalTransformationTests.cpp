#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace AlienMetal;

namespace
{
    void require(bool condition, std::string const& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void near(float actual, float expected, float tolerance = 1.0e-4f)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableEnergyTransformation = true;
        return result;
    }

    void conversionPreservesEnergyMotionColorAndInitializesTheCell()
    {
        auto config = settings();
        config.timestepSize = 0.5f;
        config.friction = 0.5f;
        config.enableCellAging = true;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{127.9f, 40}, {0.4f, 0.2f}, 100, 3}}, std::array<UInt64, 1>{77});
        physics.step();
        require(physics.getEnergyParticles().empty(), "The converted energy particle remained alive");
        require(physics.getObjectIds() == std::vector<UInt64>{78}, "Conversion did not allocate a new object ID");
        auto particle = physics.getParticles().at(0);
        auto properties = physics.getParticleProperties().at(0);
        auto energy = physics.getObjectEnergies().at(0);
        near(particle.position.x, 0.1f);
        near(particle.position.y, 40.1f);
        near(particle.velocity.x, 0.4f);
        near(particle.velocity.y, 0.2f);
        require(particle.flags == 0 && particle.connectionCount == 0 && particle.stiffness >= 0 && particle.stiffness <= 1,
            "New free-cell defaults are invalid");
        require(properties.type == FREE_CELL_PARTICLE && properties.color == 3 && properties.creatureIdLow == 0
                && properties.creatureIdHigh == 0 && properties.constructionId == 0,
            "Conversion did not initialize free-cell properties");
        near(energy.energy, 100);
        near(energy.usableEnergy, 0);
        require(energy.age == 0 && energy.flags == 0, "A newborn cell aged or inherited energy flags");
        near(physics.getDensities().at(0), 1);
        require(physics.getForceDecayFlags().at(0) == 0, "A newborn cell inherited force decay");
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0.2f);
        require(physics.getObjectEnergies().at(0).age == 1, "The converted cell did not join the next timestep");
    }

    void convertedCellsDoNotInheritRemovedNeuralSlots()
    {
        auto config = settings();
        config.enableCellDecay = true;
        config.minCellEnergy.fill(1);
        config.cellDeathProbability.fill(1);
        MetalPhysics physics(config);
        NeuralNetworkData custom;
        custom.biases[0] = 0.75f;
        physics.setParticles(std::array{Particle{{20, 20}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{0, 0, 0, 0, 1}}, {}, {}, std::array{custom});
        physics.setEnergyParticles({}, {}, 100);
        require(physics.getSceneView().neuralNetworkIndices[0] != 0, "The custom network did not receive a private slot");
        physics.step();
        require(physics.getParticles().empty(), "The old free cell did not decay");
        physics.setEnergyParticles(std::array{EnergyParticle{{40, 40}, {}, 100, 0}}, std::array<UInt64, 1>{200});
        physics.step();
        auto view = physics.getSceneView();
        require(view.particles.size() == 1 && view.properties[0].type == FREE_CELL_PARTICLE, "Conversion did not reuse the empty object storage");
        require(view.neuralNetworkIndices[0] == 0, "The converted cell inherited a removed private network slot");
        NeuralNetworkData expected;
        require(std::memcmp(&view.getNeuralNetwork(0), &expected, sizeof(expected)) == 0, "Conversion did not preserve the default neural payload");
    }

    void thresholdsAreInclusivePerColorAndOptional()
    {
        auto config = settings();
        config.normalCellEnergy.at(1) = 101;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{
            EnergyParticle{{10, 10}, {}, 100, 0}, EnergyParticle{{20, 10}, {}, 100, 1},
            EnergyParticle{{30, 10}, {}, std::nextafter(100.0f, 0.0f), 0}}, std::array<UInt64, 3>{1, 2, 3});
        physics.step();
        require(physics.getParticles().size() == 1 && physics.getEnergyIds() == std::vector<UInt64>{2, 3}, "Conversion used the wrong color or threshold comparison");
        config.enableEnergyTransformation = false;
        MetalPhysics disabled(config);
        disabled.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {}, 1000, 0}});
        disabled.step();
        require(disabled.getParticles().empty() && disabled.getEnergyParticles().size() == 1, "Disabled conversion created a cell");
    }

    void convertedSplitParentDoesNotDeleteItsNewbornChild()
    {
        auto config = settings();
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{20, 20}, {}, 200, 0}}, std::array<UInt64, 1>{77});
        physics.step();
        require(physics.getObjectIds() == std::vector<UInt64>{79}, "Conversion did not follow split ID allocation");
        require(physics.getEnergyIds() == std::vector<UInt64>{78}, "Parent conversion dropped or converted its newborn child");
        near(physics.getObjectEnergies().at(0).energy, 100);
        near(physics.getEnergyParticles().at(0).energy, 100);
        physics.step();
        require(physics.getParticles().size() == 1 && physics.getEnergyParticles().size() == 2,
            "The original child did not split before the next conversion decision");
    }

    void newbornSourceParticlesWaitUntilTheNextTimestep()
    {
        auto config = settings();
        config.externalEnergy = 100;
        config.externalEnergyInflowForSources.at(0) = 100;
        config.normalCellEnergy.fill(10);
        SourceSettings source;
        source.position = {40, 40};
        source.relativeStrength = 1;
        config.sources = {source};
        MetalPhysics physics(config);
        physics.step();
        require(physics.getParticles().empty() && physics.getEnergyParticles().size() == 10, "Source newborns converted on their birth frame");
        physics.step();
        require(physics.getParticles().size() == 10 && physics.getEnergyParticles().empty(), "Source particles did not convert on the next frame");
    }

    void manyBirthsRebuildTheGridAndGrowingConnectionStorage()
    {
        auto config = settings();
        config.worldWidth = 256;
        config.worldHeight = 256;
        config.enableFusion = true;
        config.enableFluidForces = true;
        config.enableEnergyAbsorption = true;
        config.rigidity = 0.5f;
        config.enableRadiation = true;
        config.enableCellAging = true;
        config.externalEnergyBackflowFactor.fill(0.5f);
        MetalPhysics physics(config);
        std::vector<EnergyParticle> energies;
        for (UInt i = 0; i < 1025; ++i)
        {
            energies.push_back({{float(i % 40) * 4 + 2, float(i / 40) * 4 + 2}, {}, 100, i % COLOR_COUNT});
        }
        physics.setEnergyParticles(energies);
        physics.step();
        require(physics.getParticles().size() == 1025 && physics.getEnergyParticles().empty(), "Multi-block conversion lost a particle");
        require(physics.getConnectionStorage().size() == 1025 * CONNECTION_LIMIT, "Object growth did not reserve connection slots");
        auto graph = physics.analyzeConnections();
        require(graph.incoming.empty() && graph.incomingRanges.size() == 1025, "New cells have incorrect incoming graph ranges");
        auto grid = physics.analyzeGrid();
        require(grid.entryCount == 1025, "Converted objects were not added to the grid");
        for (auto count : grid.neighborCounts)
        {
            require(count == 0, "Conversion initialized the wrong grid position");
        }
        physics.step(4);
        require(physics.getObjectEnergies().at(1024).age == 4 && physics.getParticles().size() == 1025, "Growing object planes were not initialized for later stages");
        require(physics.getRigidityAnalysis().labels.size() == 1025, "Rigidity buffers did not follow object growth");
    }

    void largeGrowthPreservesTheWholeObjectPrefixAcrossReplacementBatches()
    {
        constexpr UInt ORIGINAL_COUNT = 270000;
        auto config = settings();
        config.worldWidth = 2048;
        config.worldHeight = 2048;
        config.enableAngularForces = false;
        MetalPhysics physics(config);
        std::vector<Particle> original;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        original.reserve(ORIGINAL_COUNT);
        properties.reserve(ORIGINAL_COUNT);
        energies.reserve(ORIGINAL_COUNT);
        for (UInt i = 0; i < ORIGINAL_COUNT; ++i)
        {
            original.push_back({{4 + float(i % 512) * 3, 4 + float(i / 512) * 3}, {float(i % 7) * 0.01f, -float(i % 5) * 0.02f}, 0, 0, 0, 0});
            properties.push_back({SOLID_PARTICLE, 0, 0, 0, i % COLOR_COUNT});
            energies.push_back({5 + float(i % 11), 0, 0, 0, 1000000ull + i});
        }
        physics.setParticles(original, {}, properties, energies);
        std::array<NeuralNetworkData, 3> networks;
        {
            auto view = physics.getSceneView();
            networks = {view.getNeuralNetwork(0), view.getNeuralNetwork(ORIGINAL_COUNT / 2), view.getNeuralNetwork(ORIGINAL_COUNT - 1)};
        }
        physics.setEnergyParticles(std::array{EnergyParticle{{1800, 1800}, {}, 100, 3}}, std::array<UInt64, 1>{4000000});
        for (int step = 1; step <= 2; ++step)
        {
            physics.step();
            auto particles = physics.getParticles();
            auto actualEnergies = physics.getObjectEnergies();
            auto actualProperties = physics.getParticleProperties();
            require(particles.size() == ORIGINAL_COUNT + 1 && physics.getEnergyParticles().empty(), "Large growth lost an original or converted object");
            for (UInt i = 0; i < ORIGINAL_COUNT; ++i)
            {
                auto const& before = original.at(i);
                auto const& after = particles.at(i);
                near(after.position.x, before.position.x + before.velocity.x * config.timestepSize * step, 0.001f);
                near(after.position.y, before.position.y + before.velocity.y * config.timestepSize * step, 0.001f);
                require(after.velocity.x == before.velocity.x && after.velocity.y == before.velocity.y, "Large growth changed an existing velocity");
                require(actualEnergies.at(i).id == energies.at(i).id && actualEnergies.at(i).energy == energies.at(i).energy,
                    "Large growth changed an existing ID or energy");
                require(actualProperties.at(i).type == SOLID_PARTICLE && actualProperties.at(i).color == i % COLOR_COUNT,
                    "Large growth changed an existing object type or color");
            }
            auto view = physics.getSceneView();
            for (UInt i = 0; i < networks.size(); ++i)
            {
                auto index = i == 0 ? 0u : i == 1 ? ORIGINAL_COUNT / 2 : ORIGINAL_COUNT - 1;
                auto const& actual = view.getNeuralNetwork(index);
                require(std::equal(std::begin(actual.weights), std::end(actual.weights), std::begin(networks.at(i).weights)),
                    "Large growth changed an existing neural network");
            }
            require(actualEnergies.back().id == 4000001 && actualEnergies.back().energy == 100, "Large growth did not initialize the newborn energy or ID");
            require(actualProperties.back().type == FREE_CELL_PARTICLE, "Large growth did not initialize the converted free cell");
        }
    }

    void exhaustedObjectIdsKeepTheEnergyParticleAlive()
    {
        MetalPhysics physics(settings());
        physics.setEnergyParticles(std::array{EnergyParticle{{20, 20}, {}, 100, 0}},
            std::array<UInt64, 1>{std::numeric_limits<UInt64>::max()});
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getParticles().empty() && physics.getEnergyParticles().size() == 1, "ID exhaustion consumed a conversion candidate");
        near(physics.getEnergyParticles().at(0).energy, 100);
    }

    void growthPreservesExistingPhysicsGraphAndRandomState()
    {
        auto config = settings();
        config.worldWidth = 256;
        config.worldHeight = 256;
        config.enableFusion = true;
        config.enableFluidForces = true;
        config.enableBondBreaking = true;
        config.enableForceDecay = true;
        config.enableRadiation = true;
        config.enableEnergyAbsorption = true;
        config.rigidity = 0.5f;
        config.innerFriction = 0.1f;
        config.friction = 0.02f;
        MetalPhysics growing(config);
        MetalPhysics control(config);
        std::array particles{Particle{{20, 20}, {0.1f, 0.2f}, 0.5f, 0, 0, 1}, Particle{{21, 20}, {-0.1f, 0.1f}, 0.5f, 0, 1, 1}};
        std::array connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
        std::array properties{ParticleProperties{SOLID_PARTICLE, 0, 0, 0}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0}};
        std::array energies{ObjectEnergy{100, 0, 0, 0, 10}, ObjectEnergy{100, 0, 0, 0, 11}};
        growing.setParticles(particles, connections, properties, energies);
        control.setParticles(particles, connections, properties, energies);
        growing.setEnergyParticles(std::array{EnergyParticle{{180, 180}, {}, 100, 3}}, std::array<UInt64, 1>{100});
        for (int i = 0; i < 20; ++i)
        {
            growing.step();
            control.step();
            auto first = growing.getParticles();
            auto second = control.getParticles();
            for (std::size_t j = 0; j < 2; ++j)
            {
                near(first.at(j).position.x, second.at(j).position.x, 1.0e-5f);
                near(first.at(j).position.y, second.at(j).position.y, 1.0e-5f);
                near(first.at(j).velocity.x, second.at(j).velocity.x, 1.0e-5f);
                near(first.at(j).velocity.y, second.at(j).velocity.y, 1.0e-5f);
                require(first.at(j).connectionCount == second.at(j).connectionCount, "Growth reset the existing graph");
            }
            require(growing.getForceDecayFlags().at(0) == control.getForceDecayFlags().at(0), "Growth reset an existing random stream");
        }
        require(growing.getParticles().size() == 3 && growing.getObjectIds().at(2) == 101, "Control comparison did not grow an object");
    }

    void repeatedGrowthAndBatchedStepsProduceIdenticalCells()
    {
        auto config = settings();
        config.normalCellEnergy.fill(10);
        config.externalEnergy = 1000;
        config.externalEnergyInflowForSources.at(0) = 20;
        config.enableCellAging = true;
        SourceSettings source;
        source.position = {40, 40};
        source.relativeStrength = 1;
        config.sources = {source};
        MetalPhysics batched(config);
        MetalPhysics single(config);
        batched.step(20);
        for (int i = 0; i < 20; ++i)
        {
            single.step();
        }
        require(batched.getParticles().size() == 38 && batched.getEnergyParticles().size() == 2, "Repeated growth lost an original or newborn particle");
        require(batched.getObjectIds() == single.getObjectIds() && batched.getEnergyIds() == single.getEnergyIds(), "Growth batching changed entity IDs");
        auto first = batched.getParticles();
        auto second = single.getParticles();
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            near(first.at(i).position.x, second.at(i).position.x, 0);
            near(first.at(i).position.y, second.at(i).position.y, 0);
            near(first.at(i).stiffness, second.at(i).stiffness, 0);
            require(batched.getObjectEnergies().at(i).age == single.getObjectEnergies().at(i).age, "Growth batching changed newborn age");
        }
        near(batched.getExternalEnergy(), 600);
    }

    void objectGrowthPreservesAnAdvancedRadiationRandomStream()
    {
        auto config = settings();
        config.enableRadiation = true;
        config.radiationProbability = 0.5f;
        config.radiationType1Strength.fill(0.01f);
        config.normalCellEnergy.at(0) = 1.0e9f;
        MetalPhysics growing(config);
        MetalPhysics control(config);
        auto upload = [](MetalPhysics& physics)
        {
            physics.setParticles(std::array{Particle{{20, 20}, {}, 0, 0, 0, 0}}, {},
                std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{10000, 0, 0, 5, 77}});
        };
        upload(growing);
        upload(control);
        growing.step(3);
        control.step(3);
        auto energies = growing.getEnergyParticles();
        auto ids = growing.getEnergyIds();
        energies.push_back({{100, 100}, {}, 100, 3});
        ids.push_back(1000);
        growing.setEnergyParticles(energies, ids);
        for (int i = 0; i < 20; ++i)
        {
            growing.step();
            control.step();
            near(growing.getObjectEnergies().at(0).energy, control.getObjectEnergies().at(0).energy, 0);
            auto all = growing.getEnergyParticles();
            std::erase_if(all, [](auto const& energy) { return energy.color != 0; });
            auto original = control.getEnergyParticles();
            require(all.size() == original.size(), "Object growth changed an advanced emitter's random sequence");
            for (std::size_t j = 0; j < all.size(); ++j)
            {
                near(all.at(j).energy, original.at(j).energy, 0);
                near(all.at(j).velocity.x, original.at(j).velocity.x, 0);
                near(all.at(j).velocity.y, original.at(j).velocity.y, 0);
            }
        }
        require(growing.getParticles().size() == 2, "Random-state preservation fixture did not grow an object");
    }

    void mergingPrecedesConversionAndRadiationNewbornsWait()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        MetalPhysics merged(config);
        merged.setEnergyParticles(std::array{EnergyParticle{{40.1f, 40.1f}, {}, 60, 0}, EnergyParticle{{40.2f, 40.1f}, {}, 60, 0}},
            std::array<UInt64, 2>{1, 2});
        merged.step();
        require(merged.getEnergyParticles().empty() && merged.getParticles().size() == 1, "Conversion was tested before merging");
        near(merged.getObjectEnergies().at(0).energy, 120);
        config.enableEnergyMerging = false;
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(1000000);
        MetalPhysics radiation(config);
        radiation.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{1000, 0, 0, 5, 1}});
        radiation.step();
        require(radiation.getParticles().size() == 1 && radiation.getEnergyParticles().size() == 1, "Radiation newborns converted on their birth frame");
        radiation.step();
        require(radiation.getParticles().size() == 2 && radiation.getEnergyParticles().empty(), "Radiation particles did not convert on the next frame");
        near(radiation.getObjectEnergies().at(1).energy, 999);
    }

    void invalidTransformationThresholdsAreRejected()
    {
        for (auto value : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            auto config = settings();
            config.normalCellEnergy.at(3) = value;
            bool rejected = false;
            try
            {
                MetalPhysics physics(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid transformation energy was accepted");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"conversion and newborn defaults", conversionPreservesEnergyMotionColorAndInitializesTheCell},
        {"conversion after private-network removal", convertedCellsDoNotInheritRemovedNeuralSlots},
        {"optional inclusive color thresholds", thresholdsAreInclusivePerColorAndOptional},
        {"converted split parent and retained child", convertedSplitParentDoesNotDeleteItsNewbornChild},
        {"source newborn exclusion", newbornSourceParticlesWaitUntilTheNextTimestep},
        {"multi-block object growth", manyBirthsRebuildTheGridAndGrowingConnectionStorage},
        {"large growth across replacement batches", largeGrowthPreservesTheWholeObjectPrefixAcrossReplacementBatches},
        {"conversion ID exhaustion", exhaustedObjectIdsKeepTheEnergyParticleAlive},
        {"preserved existing physics during growth", growthPreservesExistingPhysicsGraphAndRandomState},
        {"repeated growth and batching", repeatedGrowthAndBatchedStepsProduceIdenticalCells},
        {"preserved advanced radiation stream", objectGrowthPreservesAnAdvancedRadiationRandomStream},
        {"merge ordering and radiation newborn exclusion", mergingPrecedesConversionAndRadiationNewbornsWait},
        {"invalid conversion thresholds", invalidTransformationThresholdsAreRejected}};
    std::size_t passed = 0;
    for (auto const& [name, run] : tests)
    {
        try
        {
            run();
            ++passed;
            std::cout << "PASS: " << name << '\n';
        }
        catch (std::exception const& error)
        {
            std::cerr << "FAIL: " << name << ": " << error.what() << '\n';
        }
    }
    std::cout << passed << '/' << tests.size() << " Metal transformation tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
