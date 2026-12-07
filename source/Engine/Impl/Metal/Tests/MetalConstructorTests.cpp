#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace AlienMetal;

namespace
{
    void require(bool value, std::string const& message)
    {
        if (!value)
        {
            throw std::runtime_error(message);
        }
    }

    void near(float actual, float expected)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= 1.0e-4f * std::max(1.0f, std::abs(expected)),
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableConstructorPreparation = true;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<Connection> connections;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures{{100, 0, 1, 0, 0, 7, 0}};
        std::vector<NeuralStateData> neural;
        std::vector<SignalCellData> signals;
        std::vector<ConstructorGeneData> genes{{0, 1, 1, 0}};
        std::vector<ConstructorNodeData> nodes{ConstructorNodeData{}};

        explicit Scene(UInt count = 1)
        {
            creatures.at(0).geneCount = 1;
            creatures.at(0).numCells = count;
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + float(i % 20) * 3, 40 + float(i / 20) * 3}, {}, 0, 0, 0, 0});
                properties.push_back({CELL_PARTICLE, 100, 0, 0, 0});
                energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
                CellStateData cell;
                cell.flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
                cell.creatureIndex = 0;
                cells.push_back(cell);
                NeuralStateData activity;
                activity.activity.signals[0] = 1;
                neural.push_back(activity);
                signals.emplace_back();
            }
        }

        void upload(MetalPhysics& physics) const
        {
            std::vector<UInt> counts;
            for (auto const& gene : genes)
            {
                counts.push_back(gene.nodeCount);
            }
            physics.setParticles(particles, connections, properties, energies, cells, creatures, {}, neural, signals, {}, {}, counts, {}, genes, nodes);
            physics.setEnergyParticles({}, {}, 100000);
        }
    };

    void reserveAndReadiness()
    {
        Scene scene(5);
        scene.energies.at(0).usableEnergy = 200;
        scene.energies.at(1).usableEnergy = 199;
        scene.cells.at(2).constructorReservedEnergy = 100;
        scene.energies.at(2).usableEnergy = 50;
        scene.cells.at(3).constructorReservedEnergy = 1;
        scene.energies.at(3).usableEnergy = 199;
        scene.cells.at(4).constructorProvideEnergy = 2;
        scene.energies.at(4).usableEnergy = 0;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto cells = physics.getCellStates();
        for (UInt i = 0; i < 5; ++i)
        {
            require(cells.at(i).constructorReady == (i == 1 ? 0u : 1u), "Incorrect constructor readiness or earmarked reserve");
            near(physics.getObjectEnergies().at(i).usableEnergy, scene.energies.at(i).usableEnergy);
        }
    }

    void filtersAndThresholds()
    {
        Scene scene(9);
        for (auto& energy : scene.energies)
        {
            energy.usableEnergy = 200;
        }
        scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        scene.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
        scene.cells.at(2).activationTime = 1;
        scene.particles.at(3).flags = STATIC_PARTICLE;
        scene.cells.at(4).state = BIOLOGY_DYING;
        scene.neural.at(5).activity.signals[0] = -0.1f;
        scene.neural.at(6).activity.signals[0] = std::nextafter(0.1f, 0.0f);
        scene.cells.at(7).flags = 0;
        scene.properties.at(8).type = FREE_CELL_PARTICLE;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto cells = physics.getCellStates();
        for (UInt i = 0; i < 9; ++i)
        {
            require(cells.at(i).constructorReady == (i >= 3 && i <= 5 ? 1u : 0u), "Constructor readiness filtering differs");
        }
    }

    void autoTriggerAndCadence()
    {
        for (bool preview : {false, true})
        {
            Scene scene;
            scene.creatures.at(0).id = 107;
            scene.properties.at(0).creatureIdLow = 107;
            scene.cells.at(0).constructorAutoTriggerInterval = 12;
            scene.neural.at(0).activity.signals[0] = 0;
            scene.energies.at(0).usableEnergy = 200;
            auto config = settings();
            config.previewConstructorPreparation = preview;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            require(physics.getCellStates().at(0).constructorReady == (preview ? 1u : 0u), "Incorrect auto-trigger phase");
            physics.step(5);
            require(physics.getCellStates().at(0).constructorReady == (preview ? 1u : 0u), "Readiness changed outside the execution cadence");
            physics.step();
            require(physics.getCellStates().at(0).constructorReady == (preview ? 0u : 1u), "Incorrect next auto-trigger phase");
        }
    }

    void finishedBranchesAndGenes()
    {
        for (UInt variant = 0; variant < 6; ++variant)
        {
            Scene scene(2);
            scene.cells.at(1).flags = 0;
            scene.cells.at(0).lastConstructedCellId = 2;
            scene.energies.at(0).usableEnergy = 200;
            scene.connections = {{1, 3, 360}, {0, 3, 360}};
            scene.particles.at(0).connectionCount = 1;
            scene.particles.at(1).connectionStart = 1;
            scene.particles.at(1).connectionCount = 1;
            if (variant == 1)
            {
                scene.cells.at(0).constructorSeparation = 1;
                scene.cells.at(0).constructorBranchLimit = INVALID_INDEX;
            }
            if (variant == 2)
            {
                scene.cells.at(0).constructorNumConcatenations = 2;
            }
            if (variant == 3)
            {
                scene.cells.at(0).constructorBranchLimit = 2;
            }
            if (variant == 4)
            {
                scene.cells.at(0).constructorGeneIndex = 1;
            }
            if (variant == 5)
            {
                scene.cells.at(0).lastConstructedCellId = 3;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            require(physics.getCellStates().at(0).constructorReady == (variant == 0 || variant == 4 ? 0u : 1u),
                "Constructor finished-state indices differ");
        }
    }

    void transitiveProvision()
    {
        for (UInt variant = 0; variant < 4; ++variant)
        {
            Scene scene;
            scene.creatures.at(0).geneCount = 2;
            scene.genes = {{0, 1, 1, 0}, {1, 2, 5, 0}};
            scene.nodes = {{1, 1, 3, variant == 2 ? 0x7fffffffu : variant == 3 ? 0xffffffffu : 2u, variant == 0 ? 1u : 0u, 0}, {}, {}};
            scene.cells.at(0).constructorProvideEnergy = 1;
            auto supplied = variant == 0 ? 30u : variant == 1 ? 12u : 6u;
            scene.energies.at(0).usableEnergy = float(supplied + 2) * 100 - 1;
            auto config = settings();
            config.constructorInflowRates.fill(1);
            config.externalEnergy = 1;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            require(physics.getCellStates().at(0).constructorReady == 0, "Transitive child reserve was omitted");
            near(physics.getCellStates().at(0).constructorReservedEnergy, 1);
            physics.step(6);
            require(physics.getCellStates().at(0).constructorReady == 1, "Transitive reservation was not usable on the next execution");
        }
    }

    void proportionalFiniteAndUnlimitedGrants()
    {
        for (float budget : {0.0f, 1000.0f, std::numeric_limits<float>::max()})
        {
            Scene scene(512);
            auto config = settings();
            config.externalEnergy = budget;
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                config.constructorInflowRates.at(color) = float(color + 1);
            }
            double total = 0;
            for (UInt i = 0; i < scene.particles.size(); ++i)
            {
                scene.properties.at(i).color = i % COLOR_COUNT;
                total += double(config.constructorInflowRates.at(i % COLOR_COUNT));
            }
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            auto factor = budget == std::numeric_limits<float>::max() ? 1.0 : std::min(1.0, double(budget) / total);
            auto cells = physics.getCellStates();
            for (UInt i = 0; i < cells.size(); ++i)
            {
                require(cells.at(i).constructorEnergyNeeded == 1, "A starved constructor did not request energy");
                near(cells.at(i).constructorReservedEnergy, float(double(config.constructorInflowRates.at(i % COLOR_COUNT)) * factor));
            }
            near(physics.getExternalEnergy(), budget == std::numeric_limits<float>::max() ? budget : 0);
        }
    }

    void firstOffspringClaimContention()
    {
        Scene scene(128);
        auto config = settings();
        config.constructorInflowRates.fill(10);
        config.constructorInflowOnlyFirstOffspring.fill(1);
        config.externalEnergy = 100;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        auto claimant = physics.getCreatureStates().at(0).constructorInflowCellId;
        require(claimant >= 1 && claimant <= 128, "No constructor acquired the first-offspring claim");
        auto cells = physics.getCellStates();
        for (UInt i = 0; i < cells.size(); ++i)
        {
            near(cells.at(i).constructorReservedEnergy, i + 1 == claimant ? 10.0f : 0.0f);
        }
        physics.step(6);
        near(physics.getCellStates().at(std::size_t(claimant - 1)).constructorReservedEnergy, 20);
        require(physics.getCreatureStates().at(0).constructorInflowCellId == claimant, "Inflow claim changed across executions");
        near(physics.getExternalEnergy(), 80);
    }

    void inflowEligibilityAndClaimBeforeThreshold()
    {
        for (UInt variant = 0; variant < 4; ++variant)
        {
            Scene scene;
            auto config = settings();
            config.constructorInflowRates.fill(10);
            config.constructorInflowOnlyFirstOffspring.fill(1);
            config.constructorInflowThresholds.fill(0.5f);
            config.externalEnergy = 100;
            scene.energies.at(0).usableEnergy = variant == 0 ? 149 : 150;
            if (variant == 1)
            {
                scene.cells.at(0).constructorCurrentOffspring = 1;
            }
            if (variant == 2)
            {
                scene.creatures.at(0).geneCount = 2;
                scene.genes.push_back({1, 1, 1, 0});
                scene.nodes.emplace_back();
                scene.cells.at(0).constructorGeneIndex = 1;
                scene.cells.at(0).constructorCurrentOffspring = 1;
            }
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getCellStates().at(0).constructorReservedEnergy, variant >= 2 ? 10.0f : 0.0f);
            require(physics.getCreatureStates().at(0).constructorInflowCellId == (variant == 1 || variant == 2 ? BIOLOGY_NO_CONSTRUCTED_CELL : 1),
                "First-offspring claim eligibility or pre-threshold ordering differs");
        }
    }

    void leadingRemovalPreservesClaimAndConfiguration()
    {
        Scene scene(129);
        scene.cells.at(0).flags = 0;
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        for (UInt i = 1; i < scene.cells.size(); ++i)
        {
            scene.cells.at(i).constructorAngle = 37;
        }
        auto config = settings();
        config.enableVoids = true;
        config.constructorInflowRates.fill(10);
        config.constructorInflowOnlyFirstOffspring.fill(1);
        config.externalEnergy = 100;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getParticles().size() == 128, "Leading void did not compact");
        auto claimant = physics.getCreatureStates().at(0).constructorInflowCellId;
        require(claimant >= 2 && claimant <= 129, "Invalid inflow claimant before compaction");
        physics.step(6);
        auto energies = physics.getObjectEnergies();
        auto cells = physics.getCellStates();
        for (UInt i = 0; i < cells.size(); ++i)
        {
            near(cells.at(i).constructorAngle, 37);
            near(cells.at(i).constructorReservedEnergy, energies.at(i).id == claimant ? 20.0f : 0.0f);
        }
    }

    void newbornGrowthPreservesConstructorState()
    {
        Scene scene;
        scene.cells.at(0).constructorAngle = 37;
        scene.cells.at(0).constructorReservedEnergy = 7;
        auto config = settings();
        config.enableEnergyTransformation = true;
        config.normalCellEnergy.fill(1);
        MetalPhysics physics(config);
        scene.upload(physics);
        std::vector<EnergyParticle> particles;
        std::vector<std::uint64_t> ids;
        for (UInt i = 0; i < 256; ++i)
        {
            particles.push_back({{80 + float(i % 20), 80 + float(i / 20)}, {}, 1, 0});
            ids.push_back(1000 + i);
        }
        physics.setEnergyParticles(particles, ids, 2000);
        physics.step();
        require(physics.getParticles().size() == 257, "Energy transformation did not grow the object buffers");
        physics.step(6);
        auto cells = physics.getCellStates();
        near(cells.at(0).constructorAngle, 37);
        near(cells.at(0).constructorReservedEnergy, 7);
        for (UInt i = 1; i < cells.size(); ++i)
        {
            require((cells.at(i).flags & BIOLOGY_CONSTRUCTOR) == 0 && cells.at(i).constructorEnergyNeeded == 0,
                "New free cells acquired constructor state during buffer growth");
        }
    }

    void invalidUploadIsTransactional()
    {
        auto config = settings();
        MetalPhysics physics(config);
        Scene scene;
        scene.upload(physics);
        for (UInt variant = 0; variant < 5; ++variant)
        {
            auto invalid = scene;
            if (variant == 0)
            {
                invalid.genes.at(0).nodeStart = INVALID_INDEX;
            }
            if (variant == 1)
            {
                invalid.nodes.at(0).provideEnergy = 2;
            }
            if (variant == 2)
            {
                invalid.creatures.at(0).constructorInflowLock = 1;
            }
            if (variant == 3)
            {
                invalid.cells.at(0).constructorAngle = std::numeric_limits<float>::quiet_NaN();
            }
            if (variant == 4)
            {
                invalid.genes.clear();
            }
            bool rejected = false;
            try
            {
                invalid.upload(physics);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid constructor upload was accepted");
            require(physics.getParticles().size() == 1 && physics.getObjectEnergies().at(0).id == 1,
                "Rejected constructor upload replaced the active scene");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"reserve and readiness", reserveAndReadiness},
        {"source filters and trigger thresholds", filtersAndThresholds},
        {"automatic trigger and cadence", autoTriggerAndCadence},
        {"finished genes and branch indices", finishedBranchesAndGenes},
        {"transitive energy provision", transitiveProvision},
        {"proportional finite and unlimited grants", proportionalFiniteAndUnlimitedGrants},
        {"first-offspring claim contention", firstOffspringClaimContention},
        {"inflow eligibility and pre-threshold claim", inflowEligibilityAndClaimBeforeThreshold},
        {"leading removal preserves claim and configuration", leadingRemovalPreservesClaimAndConfiguration},
        {"newborn growth preserves constructor state", newbornGrowthPreservesConstructorState},
        {"invalid upload is transactional", invalidUploadIsTransactional}};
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
    std::cout << passed << '/' << tests.size() << " Metal constructor preparation tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
