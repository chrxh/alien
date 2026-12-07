#include <Engine/Impl/Metal/MetalPhysics.h>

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
        result.enableCellDecay = true;
        result.minCellEnergy.fill(0);
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures;

        explicit Scene(UInt count, UInt type = CELL_PARTICLE)
        {
            if (type == CELL_PARTICLE)
            {
                creatures.push_back({50000, 0, 1, 0, 0, 7, count});
            }
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + 3 * float(i % 24), 20 + 3 * float(i / 24)}, {}, 0, 0, 0, 0});
                properties.push_back({type, type == CELL_PARTICLE ? 50000u : 0u, 0, 0, i % COLOR_COUNT});
                energies.push_back({type == CELL_PARTICLE ? 0.0f : 100.0f, 0, type == CELL_PARTICLE ? 100.0f : 0.0f, 0, UInt64(i + 1)});
                CellStateData cell;
                cell.creatureIndex = type == CELL_PARTICLE ? 0u : UInt(INVALID_INDEX);
                cells.push_back(cell);
            }
        }

        void upload(MetalPhysics& physics) const
        {
            physics.setParticles(particles, {}, properties, energies, cells, creatures);
            physics.setEnergyParticles({}, {}, 100000);
        }
    };

    void lowUsableEnergyMarksCellsBeforeTheirLaterDeath()
    {
        auto config = settings();
        config.minCellEnergy.fill(50);
        config.cellDeathProbability.fill(1);
        Scene scene(1);
        scene.energies.at(0).usableEnergy = 49;
        scene.energies.at(0).energy = 100;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getParticles().size() == 1 && physics.getCellStates().at(0).state == BIOLOGY_DYING,
            "New energy destruction must mark a cell without deleting it in the same timestep");
        physics.step();
        require(physics.getParticles().empty(), "A previously dying cell must be eligible on the following timestep");
        require(physics.getCreatureStates().at(0).numCells == 0, "Cell decay must update family counts");
        near(physics.getEnergyParticles().at(0).energy, 149);
    }

    void energyThresholdsAreStrictAndZeroProbabilityKeepsDyingCells()
    {
        auto config = settings();
        config.minCellEnergy.fill(50);
        Scene scene(2);
        scene.energies.at(0).usableEnergy = 50;
        scene.energies.at(1).usableEnergy = 49;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step(7);
        require(physics.getParticles().size() == 2, "Zero-probability decay must retain the deterministic test population");
        require(physics.getCellStates().at(0).state == BIOLOGY_READY && physics.getCellStates().at(1).state == BIOLOGY_DYING,
            "Only strictly sub-threshold usable energy must mark a cell as dying");
    }

    void cellAgeMarksThenRemovesButFreeCellAgeRemovesImmediately()
    {
        auto config = settings();
        config.enableCellAging = true;
        config.maxCellAge.fill(2);
        config.maxFreeCellAge.fill(2);
        config.cellDeathProbability.fill(1);
        for (UInt type : {CELL_PARTICLE, FREE_CELL_PARTICLE})
        {
            Scene scene(1, type);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step(2);
            require(physics.getParticles().size() == 1, "The maximum age must be a strict boundary");
            physics.step();
            if (type == CELL_PARTICLE)
            {
                require(physics.getParticles().size() == 1 && physics.getCellStates().at(0).state == BIOLOGY_DYING,
                    "Cell age expiration must first mark a dying state");
                physics.step();
            }
            require(physics.getParticles().empty(), "Age-expired objects must be removed at their type-specific stage");
            near(physics.getEnergyParticles().at(0).energy, 100);
        }
    }

    void freeCellEnergyUsesTheRawPoolAndDoesNotDecrementACreature()
    {
        auto config = settings();
        config.minCellEnergy.fill(50);
        config.cellDeathProbability.fill(1);
        Scene scene(3, FREE_CELL_PARTICLE);
        scene.energies.at(0).energy = 49;
        scene.energies.at(1).energy = 50;
        scene.energies.at(2).energy = 51;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step(7);
        require(physics.getObjectIds() == std::vector<UInt64>{2, 3}, "Only strictly low-energy free cells must be removed");
        require(physics.getCreatureStates().empty(), "Free-cell decay must not access a creature counter");
        near(physics.getEnergyParticles().at(0).energy, 49);
    }

    void staticObjectsAndNonpositiveAgeLimitsStayAlive()
    {
        for (UInt type : {CELL_PARTICLE, FREE_CELL_PARTICLE})
        {
            Scene scene(2, type);
            scene.particles.at(0).flags = STATIC_PARTICLE;
            scene.cells.at(0).state = BIOLOGY_DYING;
            scene.energies.at(0).age = 100;
            scene.energies.at(1).age = 100;
            auto config = settings();
            config.enableCellAging = true;
            config.cellDeathProbability.fill(1);
            config.maxCellAge.fill(-1);
            config.maxFreeCellAge.fill(0);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step(7);
            require(physics.getParticles().size() == 2, "Static objects and disabled age limits must not cause age destruction");
            require(physics.getObjectEnergies().at(0).age == 100, "Static age must remain fixed");
        }
    }

    void layersApplyIndependentEnergyAndProbabilityOverridesInOrder()
    {
        auto config = settings();
        config.minCellEnergy.fill(50);
        config.cellDeathProbability.fill(1);
        LayerSettings first;
        first.position = {20, 20};
        first.coreRadius = 5;
        first.fadeoutRadius = 0;
        first.minCellEnergyEnabled = true;
        first.minCellEnergy.fill(80);
        LayerSettings second = first;
        second.minCellEnergy.fill(60);
        second.cellDeathProbabilityEnabled = true;
        second.cellDeathProbability.fill(0);
        config.layers = {first, second};
        Scene scene(2, FREE_CELL_PARTICLE);
        scene.particles.at(0).position = {20, 20};
        scene.particles.at(1).position = {40, 20};
        scene.energies.at(0).energy = 70;
        scene.energies.at(1).energy = 40;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getObjectIds() == std::vector<UInt64>{1}, "The last enabled layer and the base probability must control their own regions");
        config.layers.at(1).minCellEnergyEnabled = false;
        MetalPhysics suppressed(config);
        scene.upload(suppressed);
        suppressed.step(3);
        require(suppressed.getObjectIds() == std::vector<UInt64>{1}, "A zero-probability override must suppress low-energy free-cell decay");
    }

    void previewForcesOnlyTheDyingCellProbabilityBranch()
    {
        auto config = settings();
        config.previewCellDecay = true;
        config.minCellEnergy.fill(50);
        Scene scene(1);
        scene.cells.at(0).state = BIOLOGY_DYING;
        MetalPhysics cell(config);
        scene.upload(cell);
        cell.step();
        require(cell.getParticles().empty(), "Preview mode must remove already dying cells even at zero probability");
        Scene freeScene(1, FREE_CELL_PARTICLE);
        freeScene.energies.at(0).energy = 1;
        MetalPhysics free(config);
        freeScene.upload(free);
        free.step();
        require(free.getParticles().size() == 1, "The preview override must not alter the free-cell probability branch");
    }

    void newlyDyingConstructionStateAllowsAbsorptionOnTheNextFrame()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        config.minCellEnergy.fill(50);
        Scene scene(1);
        scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        scene.energies.at(0).usableEnergy = 49;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles(std::array{EnergyParticle{{20.1f, 20.1f}, {}, 5, 0}}, std::array<UInt64, 1>{100000});
        physics.step();
        require(physics.getCellStates().at(0).state == BIOLOGY_DYING && physics.getEnergyParticles().size() == 1,
            "Destruction must follow the current frame's absorption snapshot");
        require((physics.getObjectEnergies().at(0).flags & ENERGY_UNDER_CONSTRUCTION) == 0,
            "A newly dying cell must release its derived absorption restriction");
        physics.step();
        require(physics.getEnergyParticles().empty(), "The following frame must absorb using the updated state");
        near(physics.getObjectEnergies().at(0).energy, 5);
    }

    void independentDeathDrawsSurviveCompactionAndStepBatching()
    {
        Scene scene(512);
        for (auto& cell : scene.cells)
        {
            cell.state = BIOLOGY_DYING;
        }
        auto config = settings();
        config.cellDeathProbability.fill(0.25f);
        MetalPhysics batched(config);
        MetalPhysics separate(config);
        scene.upload(batched);
        scene.upload(separate);
        batched.step(4);
        for (int i = 0; i < 4; ++i)
        {
            separate.step();
        }
        require(batched.getObjectIds() == separate.getObjectIds(), "Per-object decay streams must survive compaction and batching");
        require(batched.getEnergyIds() == separate.getEnergyIds(), "Death emission IDs must follow the same batched execution");
        auto survivors = float(batched.getParticles().size());
        auto probability = std::pow(0.75f, 4);
        auto expected = 512 * probability;
        auto sigma = std::sqrt(512 * probability * (1 - probability));
        require(std::abs(survivors - expected) < 5 * sigma, "The death cohort must fit its binomial survival law");
        require(batched.getEnergyParticles().size() + batched.getParticles().size() == 512, "Every removed cell must retain its energy identity");
        float total = 0;
        for (auto const& object : batched.getObjectEnergies())
        {
            total += object.energy + object.usableEnergy;
        }
        for (auto const& energy : batched.getEnergyParticles())
        {
            total += energy.energy;
        }
        near(total, 51200);
    }

    void checkLargeCompaction(bool removePrefix)
    {
        constexpr UInt COUNT = 270000;
        Scene scene(COUNT, FREE_CELL_PARTICLE);
        auto config = settings();
        config.worldWidth = 2048;
        config.worldHeight = 2048;
        config.minCellEnergy.fill(50);
        config.cellDeathProbability.fill(1);
        std::vector<NeuralNetworkData> networks(COUNT);
        std::vector<NeuralStateData> neural(COUNT);
        std::vector<Connection> connections;
        std::vector<UInt> survivorIndices(COUNT, INVALID_INDEX);
        auto removed = [removePrefix](UInt index) { return removePrefix ? index < 220000 : index % 17 == 0; };
        UInt survivorCount = 0;
        for (UInt i = 0; i < COUNT; ++i)
        {
            scene.particles.at(i).position = {20 + 2 * float(i % 512), 20 + 2 * float(i / 512)};
            scene.particles.at(i).velocity = {0.125f, 0.25f};
            scene.energies.at(i).energy = removed(i) ? 49 : 100;
            networks.at(i).weights[0] = Int8(i % 64);
            networks.at(i).biases[0] = float(i % 32) * 0.125f;
            neural.at(i).activity.signals[0] = float(i % 16) * 0.125f;
            neural.at(i).activity.memory[0] = float(i % 8) * 0.25f;
            scene.particles.at(i).connectionStart = i;
            scene.particles.at(i).connectionCount = 1;
            connections.push_back({i ^ 1u, 2.0f, 360.0f});
            if (!removed(i))
            {
                survivorIndices.at(i) = survivorCount++;
            }
        }
        MetalPhysics physics(config);
        physics.setParticles(scene.particles, connections, scene.properties, scene.energies, scene.cells, scene.creatures, networks, neural);
        physics.setEnergyParticles({}, {}, COUNT + 1);
        physics.step();
        auto view = physics.getSceneView();
        UInt destination = 0;
        for (UInt i = 0; i < COUNT; ++i)
        {
            if (removed(i))
            {
                continue;
            }
            require(view.objectEnergies[destination].id == i + 1, "Compaction changed the surviving object identity or order");
            require(view.properties[destination].color == scene.properties.at(i).color, "Compaction lost a surviving color");
            near(view.objectEnergies[destination].energy, 100);
            near(view.particles[destination].position.x, scene.particles.at(i).position.x + config.timestepSize * 0.125f);
            near(view.particles[destination].position.y, scene.particles.at(i).position.y + config.timestepSize * 0.25f);
            near(view.particles[destination].velocity.x, 0.125f);
            near(view.particles[destination].velocity.y, 0.25f);
            require(std::memcmp(&view.getNeuralNetwork(destination), &networks.at(i), sizeof(NeuralNetworkData)) == 0,
                "Compaction lost a surviving neural network");
            require(std::memcmp(&view.neuralStates[destination], &neural.at(i), sizeof(NeuralStateData)) == 0,
                "Compaction lost surviving neural activity");
            auto const& particle = view.particles[destination];
            require(particle.connectionStart == destination * CONNECTION_LIMIT, "Compaction changed the canonical connection range");
            require(particle.connectionCount == (removed(i ^ 1u) ? 0u : 1u), "Compaction retained a dead connection or dropped a live one");
            if (particle.connectionCount != 0)
            {
                auto const& connection = view.connections[particle.connectionStart];
                require(connection.particleIndex == survivorIndices.at(i ^ 1u), "Compaction remapped a connection to the wrong object");
                near(connection.distance, 2.0f);
                near(connection.angleFromPrevious, 360.0f);
            }
            for (UInt j = particle.connectionCount; j < CONNECTION_LIMIT; ++j)
            {
                auto const& unused = view.connections[particle.connectionStart + j];
                require(unused.particleIndex == 0 && unused.distance == 0 && unused.angleFromPrevious == 0,
                    "Compaction left stale data in unused connection slots");
            }
            ++destination;
        }
        require(destination == view.particles.size(), "Compaction retained a dead object or dropped a live object");
        require(view.energies.size() == COUNT - destination, "Compaction lost death energy particles");
        physics.step();
        require(physics.getObjectIds().size() == destination, "Compacted objects did not survive the next timestep");
        config.minCellEnergy.fill(150);
        physics.updateSettings(config);
        physics.step();
        auto empty = physics.getSceneView();
        require(empty.particles.empty() && empty.connections.empty(), "Reused compaction scratch did not remove the remaining cohort");
        require(physics.getEnergyParticles().size() == COUNT, "Repeated compaction lost death energy particles");
    }

    void largeCompactionPreservesEverySurvivingPlaneWithSharedScratch()
    {
        checkLargeCompaction(false);
        checkLargeCompaction(true);
    }

    void invalidProbabilitiesAreRejectedAndLayerOpacityScalesMortality()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto config = settings();
            if (variant == 0)
            {
                config.cellDeathProbability.at(0) = -0.1f;
            }
            else if (variant == 1)
            {
                config.cellDeathProbability.at(9) = std::numeric_limits<float>::quiet_NaN();
            }
            else
            {
                config.layers.emplace_back();
                config.layers.at(0).cellDeathProbability.at(3) = 1.1f;
            }
            bool rejected = false;
            try
            {
                MetalPhysics physics(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid mortality probabilities must be rejected");
        }
        Scene scene(512);
        for (auto& cell : scene.cells)
        {
            cell.state = BIOLOGY_DYING;
        }
        auto config = settings();
        LayerSettings layer;
        layer.position = {64, 64};
        layer.coreRadius = 100;
        layer.fadeoutRadius = 0;
        layer.opacity = 0.5f;
        layer.cellDeathProbabilityEnabled = true;
        layer.cellDeathProbability.fill(1);
        config.layers = {layer};
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        auto removed = 512.0f - float(physics.getParticles().size());
        require(std::abs(removed - 256) < 5 * std::sqrt(128.0f), "Layer opacity must blend the mortality probability");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"cell energy mark-before-remove timing", lowUsableEnergyMarksCellsBeforeTheirLaterDeath},
        {"strict usable-energy boundary and zero probability", energyThresholdsAreStrictAndZeroProbabilityKeepsDyingCells},
        {"cell/free-cell age boundaries", cellAgeMarksThenRemovesButFreeCellAgeRemovesImmediately},
        {"free-cell raw-energy decay", freeCellEnergyUsesTheRawPoolAndDoesNotDecrementACreature},
        {"static objects and disabled age limits", staticObjectsAndNonpositiveAgeLimitsStayAlive},
        {"ordered and independent layer overrides", layersApplyIndependentEnergyAndProbabilityOverridesInOrder},
        {"preview-only cell override", previewForcesOnlyTheDyingCellProbabilityBranch},
        {"dying construction absorption", newlyDyingConstructionStateAllowsAbsorptionOnTheNextFrame},
        {"persistent stochastic death streams", independentDeathDrawsSurviveCompactionAndStepBatching},
        {"large shared-scratch compaction preserves surviving planes", largeCompactionPreservesEverySurvivingPlaneWithSharedScratch},
        {"probability validation and opacity", invalidProbabilitiesAreRejectedAndLayerOpacityScalesMortality}};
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
    std::cout << passed << '/' << tests.size() << " Metal decay tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
