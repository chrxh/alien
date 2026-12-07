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
    void require(bool condition, std::string const& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void near(float actual, float expected, float tolerance = 1.0e-4f)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    struct Scene
    {
        std::vector<Particle> particles{{{20, 20}, {}, 0, 0, 0, 0}, {{22, 20}, {}, 0, 0, 0, 0}};
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties{{CELL_PARTICLE, 50, 0, 0}, {CELL_PARTICLE, 51, 0, 0}};
        std::vector<ObjectEnergy> energies{{0, 0, 100, 0, 1}, {0, 0, 100, 0, 2}};
        std::vector<CellStateData> cells{2};
        std::vector<CreatureStateData> creatures{{50, 19, 1, 35, 0}, {51, 0, 1, 0, 0}};
        std::vector<SignalCellData> signals{2};
        std::vector<NeuralStateData> neural{2};
        std::vector<UInt> genes{1, 1, 2, 1};

        Scene()
        {
            cells.at(0).creatureIndex = 0;
            cells.at(1).creatureIndex = 1;
            cells.at(1).flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
            cells.at(1).constructorCurrentOffspring = 9;
            cells.at(1).lastConstructedCellId = 123;
            cells.at(1).constructorReservedEnergy = 17;
            cells.at(1).constructorNumConcatenations = 7;
            creatures.at(0).genomeId = 60;
            creatures.at(0).generation = 7;
            creatures.at(0).lineageId = 9;
            creatures.at(0).accumulatedMutations = 13.25f;
            creatures.at(0).accumulatedMutationsInLineage = 2.5f;
            creatures.at(0).nextConstructionId = 23;
            creatures.at(0).geneCount = 3;
            creatures.at(1).genomeId = 61;
            creatures.at(1).geneStart = 3;
            creatures.at(1).geneCount = 1;
            signals.at(0).type = SIGNAL_INJECTOR_CELL;
            signals.at(0).injectorGeneIndex = 2;
            neural.at(0).activity.signals[0] = 1;
        }
    };

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableInjectors = true;
        result.injectorRadius.fill(3.5f);
        result.minCellEnergy.fill(0);
        return result;
    }

    void upload(MetalPhysics& physics, Scene const& scene, UInt64 nextId = 1000)
    {
        physics.setParticles(scene.particles, scene.connections, scene.properties, scene.energies, scene.cells, scene.creatures,
            {}, scene.neural, scene.signals, {}, {}, scene.genes);
        physics.setEnergyParticles({}, {}, nextId);
    }

    void clonesShareTheGenomeAndResetConstructorProgress()
    {
        MetalPhysics physics(settings());
        upload(physics, Scene{});
        physics.step();
        auto creatures = physics.getCreatureStates();
        require(creatures.size() == 3, "Injection did not allocate one creature");
        auto const& clone = creatures.at(2);
        require(clone.id == 1000 && clone.ancestorId == 50 && clone.genomeId == 60 && clone.generation == 8
            && clone.mutationState == BIOLOGY_NOT_MUTATED && clone.numCells == 1 && clone.hostConfirmed == 1
            && clone.headUpdateId == 19 && clone.nextConstructionId == 23 && clone.geneCount == 3 && clone.lineageId == 9,
            "Creature clone metadata differs");
        near(clone.accumulatedMutations, 13.25f);
        near(clone.accumulatedMutationsInLineage, 2.5f);
        auto target = physics.getCellStates().at(1);
        require(target.creatureIndex == 2 && target.constructorGeneIndex == 2 && target.constructorCurrentOffspring == 1
            && target.lastConstructedCellId == BIOLOGY_NO_CONSTRUCTED_CELL && target.constructorNodeCount == 2
            && target.constructorNumConcatenations == 7, "Constructor progress was not reset correctly");
        near(target.constructorReservedEnergy, 17);
        require(physics.getParticleProperties().at(1).creatureIdLow == 1000, "Cell identity did not change");
        near(physics.getNeuralStates().at(0).activity.signals[INJECTOR_SUCCESS_CHANNEL], 1);
        near(physics.getObjectEnergies().at(0).usableEnergy, 100);
        require(physics.getEnergyParticles().empty(), "A zero-cost injection emitted radiation");
        require(physics.analyzeSensorDetections().ranges.size() == 3, "Creature-indexed sensor storage did not grow");
    }

    void invalidTargetsAndInactiveInjectorsDoNotAllocate()
    {
        for (UInt variant = 0; variant < 10; ++variant)
        {
            Scene data;
            if (variant == 0)
            {
                data.cells.at(1).flags = 0;
            }
            else if (variant == 1)
            {
                data.particles.at(1).flags = STATIC_PARTICLE;
            }
            else if (variant == 2)
            {
                data.creatures.at(1).resistanceToInjection = 1;
            }
            else if (variant == 3)
            {
                data.cells.at(1).creatureIndex = 0;
                data.properties.at(1).creatureIdLow = 50;
            }
            else if (variant == 4)
            {
                data.particles.at(1).flags = DETACHED_PARTICLE;
            }
            else if (variant == 5)
            {
                data.particles.at(1).position.x = 24;
            }
            else if (variant == 6)
            {
                data.cells.at(0).activationTime = 1;
            }
            else if (variant == 7)
            {
                data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            else if (variant == 8)
            {
                data.cells.at(0).state = BIOLOGY_BEING_ACTIVATED;
            }
            else
            {
                data.neural.at(0).activity.signals[0] = 0.09f;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            require(physics.getCreatureStates().size() == 2, "An invalid injection allocated a creature");
            near(physics.getNeuralStates().at(0).activity.signals[INJECTOR_SUCCESS_CHANNEL], 0);
        }
    }

    void staticAndDyingInjectorsAndUnreadyTargetsRetainCudaEligibility()
    {
        Scene data;
        data.particles.at(0).flags = STATIC_PARTICLE;
        data.cells.at(0).state = BIOLOGY_DYING;
        data.cells.at(1).state = BIOLOGY_UNDER_CONSTRUCTION;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getCreatureStates().size() == 3, "Static/dying injector or unready constructor was incorrectly gated");
    }

    void defensesCountConnectedAntiInjectorsAndUseTheInjectorsColor()
    {
        Scene data;
        data.properties.at(0).color = 3;
        data.signals.at(1).type = SIGNAL_DEFENDER_CELL;
        data.signals.at(1).mode = DEFEND_AGAINST_INJECTOR;
        data.particles.push_back({{23, 20}, {}, 0, STATIC_PARTICLE, 0, 0});
        data.properties.push_back({CELL_PARTICLE, 51, 0, 0, 8});
        data.energies.push_back({0, 0, 100, 0, 3});
        auto cell = data.cells.at(1);
        cell.flags = 0;
        cell.state = BIOLOGY_BEING_ACTIVATED;
        data.cells.push_back(cell);
        data.signals.push_back(data.signals.at(1));
        data.neural.emplace_back();
        data.connections.push_back({2, 1, 360});
        data.particles.at(1).connectionCount = 1;
        auto config = settings();
        config.injectorEnergyCost.fill(2);
        config.defenderInjectorStrength.at(3) = 2;
        config.defenderInjectorStrength.at(8) = 99;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 94);
        require(physics.getEnergyParticles().size() == 1, "A defended successful injection did not emit its cost");
        near(physics.getEnergyParticles().at(0).energy, 6);
    }

    void ownConnectionWallsBlockInjection()
    {
        for (bool foreign : {false, true})
        {
            Scene data;
            for (UInt i = 0; i < 2; ++i)
            {
                data.particles.push_back({{21, 19 + float(i) * 2}, {}, 0, 0, 0, i == 0 ? 1u : 0u});
                data.properties.push_back({CELL_PARTICLE, foreign ? 51u : 50u, 0, 0});
                data.energies.push_back({0, 0, 100, 0, UInt64(i + 3)});
                auto cell = data.cells.at(0);
                cell.creatureIndex = foreign ? 1u : 0u;
                data.cells.push_back(cell);
                data.signals.emplace_back();
                data.neural.emplace_back();
            }
            data.connections.push_back({3, 2, 360});
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            require(physics.getCreatureStates().size() == (foreign ? 3u : 2u), "Connection visibility does not match creature ownership");
        }
    }

    void costBudgetsAndSourcesConserveEnergyAndBirthIds()
    {
        for (UInt variant = 0; variant < 4; ++variant)
        {
            auto config = settings();
            config.injectorEnergyCost.fill(5);
            config.externalEnergy = 7;
            if (variant == 1 || variant == 2)
            {
                config.externalEnergyBackflowFactor.fill(1);
                config.externalEnergyBackflowLimit = variant == 1 ? 100.0f : 7.0f;
            }
            if (variant == 3)
            {
                SourceSettings source;
                source.position = {80, 80};
                source.shape = RECTANGULAR_SOURCE;
                source.rect = {0, 0};
                source.angleEnabled = true;
                source.angle = 90;
                source.relativeStrength = 1;
                config.sources.push_back(source);
            }
            MetalPhysics physics(config);
            upload(physics, Scene{});
            physics.step();
            near(physics.getObjectEnergies().at(0).usableEnergy, 95);
            auto particles = physics.getEnergyParticles();
            require(particles.size() == (variant == 1 ? 0u : 1u), "Incorrect full-backflow particle count");
            near(physics.getExternalEnergy(), variant == 1 ? 12.0f : 7.0f);
            if (!particles.empty())
            {
                require(physics.getEnergyIds().at(0) == 1001, "Cost particle ID must follow its creature clone");
                near(particles.at(0).energy, 5);
                if (variant == 3)
                {
                    near(particles.at(0).position.x, 80);
                    near(particles.at(0).position.y, 80);
                    near(particles.at(0).velocity.y, 0);
                    require(particles.at(0).velocity.x >= 0.5f && particles.at(0).velocity.x <= 1, "Incorrect routed speed");
                }
            }
        }
    }

    void minimumEnergyLayersAndTinyPoolsPreserveAffordabilityAndRollback()
    {
        for (UInt variant = 0; variant < 3; ++variant)
        {
            auto config = settings();
            config.injectorEnergyCost.fill(5);
            Scene data;
            if (variant == 0)
            {
                LayerSettings layer;
                layer.position = {20, 20};
                layer.minCellEnergyEnabled = true;
                layer.minCellEnergy.fill(96);
                config.layers.push_back(layer);
            }
            else if (variant == 1)
            {
                data.energies.at(0).usableEnergy = 0.5f;
                config.injectorEnergyCost.fill(0.25f);
            }
            else
            {
                data.energies.at(0).usableEnergy = 1;
                config.injectorEnergyCost.fill(1);
            }
            MetalPhysics physics(config);
            upload(physics, data);
            physics.step();
            require(physics.getCreatureStates().size() == (variant == 0 ? 2u : 3u), "Incorrect cost affordability gate");
            near(physics.getObjectEnergies().at(0).usableEnergy, variant == 0 ? 100.0f : variant == 1 ? 0.5f : 0.0f);
            require(physics.getEnergyParticles().size() == (variant == 2 ? 1u : 0u), "Tiny-pool debit rollback differs");
        }
    }

    void schedulingGrowthAndBatchingKeepIdsAndConstructorState()
    {
        auto config = settings();
        config.injectorEnergyCost.fill(2);
        MetalPhysics batched(config);
        MetalPhysics separate(config);
        upload(batched, Scene{});
        upload(separate, Scene{});
        batched.step(13);
        for (UInt i = 0; i < 13; ++i)
        {
            separate.step();
        }
        auto first = batched.getCreatureStates();
        auto second = separate.getCreatureStates();
        require(first.size() == 5 && second.size() == first.size(), "Function scheduling did not produce three clones");
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            require(first.at(i).id == second.at(i).id && first.at(i).genomeId == second.at(i).genomeId, "Batching changed creature allocation");
        }
        require(first.at(4).id == 1004 && batched.getEnergyIds() == separate.getEnergyIds(), "Birth counters did not advance across timesteps");
        require(batched.getCellStates().at(1).creatureIndex == 4, "Latest constructor owner was lost during growth");
        auto energies = batched.getEnergyParticles();
        auto other = separate.getEnergyParticles();
        require(energies.size() == 3 && other.size() == 3, "Cost particles disappeared across batches");
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            near(energies.at(i).velocity.x, other.at(i).velocity.x, 0);
            near(energies.at(i).velocity.y, other.at(i).velocity.y, 0);
        }
        near(batched.getObjectEnergies().at(0).usableEnergy, 94);
    }

    void concurrentInjectorsAllocateEveryCloneAndOneCompleteTargetOwner()
    {
        Scene data;
        data.particles.resize(258, data.particles.at(0));
        data.properties.resize(258, data.properties.at(0));
        data.energies.resize(258, data.energies.at(0));
        data.cells.resize(258, data.cells.at(0));
        data.signals.resize(258, data.signals.at(0));
        data.neural.resize(258, data.neural.at(0));
        for (UInt i = 0; i < 257; ++i)
        {
            data.properties.at(i).creatureIdLow = 5000;
            data.cells.at(i).creatureIndex = 0;
            data.energies.at(i).id = i + 1;
            data.signals.at(i).type = SIGNAL_INJECTOR_CELL;
            data.neural.at(i).activity.signals[0] = 1;
        }
        auto target = Scene{};
        data.particles.at(257) = target.particles.at(1);
        data.properties.at(257) = target.properties.at(1);
        data.properties.at(257).creatureIdLow = 5001;
        data.cells.at(257) = target.cells.at(1);
        data.energies.at(257).id = 258;
        data.signals.at(257) = target.signals.at(1);
        data.creatures.at(0).id = 5000;
        data.creatures.at(1).id = 5001;
        MetalPhysics physics(settings());
        upload(physics, data, 10000);
        physics.step();
        auto creatures = physics.getCreatureStates();
        require(creatures.size() == 259, "Concurrent injectors lost clone allocations");
        for (UInt i = 0; i < 257; ++i)
        {
            require(creatures.at(i + 2).id == 10000 + i && creatures.at(i + 2).ancestorId == 5000, "Concurrent clone identity differs");
            near(physics.getNeuralStates().at(i).activity.signals[INJECTOR_SUCCESS_CHANNEL], 1);
        }
        auto winner = physics.getCellStates().at(257).creatureIndex;
        require(winner >= 2 && winner < creatures.size() && physics.getParticleProperties().at(257).creatureIdLow == creatures.at(winner).id,
            "Concurrent target state has a partial creature identity");
        require(physics.analyzeSensorDetections().ranges.size() == creatures.size(), "Sensor indexing retained the old creature count");
    }

    void invalidGenesAndInheritedResistanceDoNotInventConstructorNodes()
    {
        Scene data;
        data.signals.at(0).injectorGeneIndex = 65535;
        data.creatures.at(0).resistanceToInjection = 1;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step(7);
        require(physics.getCreatureStates().size() == 3, "Inherited resistance did not prevent a second injection");
        auto target = physics.getCellStates().at(1);
        require(target.constructorGeneIndex == 65535 && target.constructorNodeCount == 0
            && (target.flags & BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE) == 0, "Invalid gene retained stale constructor nodes");
    }

    void exhaustedIdsRollbackInjectionsAndBudgetCredits()
    {
        auto config = settings();
        config.injectorEnergyCost.fill(5);
        config.externalEnergy = 7;
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics physics(config);
        upload(physics, Scene{}, std::numeric_limits<UInt64>::max());
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getCreatureStates().size() == 2, "Exhausted allocation partially committed a clone");
        require(physics.getCellStates().at(1).creatureIndex == 1 && physics.getEnergyParticles().empty(), "Exhausted allocation changed its target");
        near(physics.getObjectEnergies().at(0).usableEnergy, 100);
        near(physics.getExternalEnergy(), 7);
        config.injectorEnergyCost.fill(0);
        MetalPhysics last(config);
        upload(last, Scene{}, std::numeric_limits<UInt64>::max());
        last.step();
        require(last.getCreatureStates().at(2).id == std::numeric_limits<UInt64>::max(), "The final valid creature ID was not usable");
    }

    void transformationGrowthKeepsCreatureAndCostBirthOrdering()
    {
        auto config = settings();
        config.enableEnergyTransformation = true;
        config.injectorEnergyCost.fill(2);
        MetalPhysics physics(config);
        upload(physics, Scene{});
        physics.setEnergyParticles(std::array{EnergyParticle{{80, 80}, {}, 100, 0}}, std::array<UInt64, 1>{1000});
        physics.step();
        auto ids = physics.getObjectIds();
        require(ids.size() == 3 && ids.at(2) == 1003 && physics.getCreatureStates().at(2).id == 1001,
            "Transformation did not follow creature and cost births");
        require(physics.getEnergyIds() == std::vector<UInt64>{1002}, "Transformation lost the late cost stream");
        physics.step(6);
        require(physics.getCreatureStates().size() == 4, "Object growth lost injector buffers");
    }

    void injectorBirthsPrecedeAttackerCosts()
    {
        Scene data;
        data.particles.push_back({{19, 20}, {}, 0, 0, 0, 0});
        data.properties.push_back(data.properties.at(0));
        data.energies.push_back({0, 0, 100, 0, 3});
        data.cells.push_back(data.cells.at(0));
        data.signals.emplace_back();
        data.signals.back().type = SIGNAL_ATTACKER_CELL;
        data.neural.emplace_back();
        data.neural.back().activity.signals[0] = 1;
        auto config = settings();
        config.injectorEnergyCost.fill(2);
        config.enableAttackers = true;
        config.attackerRadius.fill(0);
        config.attackerEnergyCost.fill(3);
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        require(physics.getCreatureStates().at(2).id == 1000, "The clone did not precede late cost particles");
        require(physics.getEnergyIds() == std::vector<UInt64>{1001, 1002}, "Injector and attacker birth order differs from CUDA");
        auto particles = physics.getEnergyParticles();
        near(particles.at(0).energy, 2);
        near(particles.at(1).energy, 3);
    }

    void sensorsTagTheNewCreatureBeforeAttackersCheckOffspringProtection()
    {
        Scene data;
        for (UInt role = 0; role < 2; ++role)
        {
            data.particles.push_back({role == 0 ? Float2{19, 20} : Float2{20, 19}, {}, 0, 0, 0, 0});
            data.properties.push_back(data.properties.at(0));
            data.energies.push_back({0, 0, 100, 0, UInt64(role + 3)});
            data.cells.push_back(data.cells.at(0));
            data.cells.back().frontAngle = 0;
            data.signals.emplace_back();
            data.signals.back().type = role == 0 ? SIGNAL_SENSOR_CELL : SIGNAL_ATTACKER_CELL;
            data.signals.back().mode = role == 0 ? 0u : ATTACK_CREATURE;
            data.neural.emplace_back();
            data.neural.back().activity.signals[0] = 1;
        }
        std::vector<SensorCellData> sensors(data.particles.size());
        auto config = settings();
        config.enableSensors = true;
        config.enableAttackers = true;
        config.sensorRadius.fill(30);
        config.attackerRadius.fill(3.5f);
        MetalPhysics physics(config);
        physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, data.creatures,
            {}, data.neural, data.signals, {}, sensors, data.genes);
        physics.setEnergyParticles({}, {}, 1000);
        physics.step();
        auto cloneIndex = physics.getCellStates().at(1).creatureIndex;
        require(cloneIndex == 2, "Injection did not happen before sensor execution");
        auto tags = physics.getSensorDetections();
        require(std::ranges::any_of(tags, [&](auto const& tag)
        {
            return tag.targetCreatureIndex == cloneIndex && tag.detectorCreatureIdPart == 50;
        }), "The sensor did not tag the newly cloned creature");
        auto ranges = physics.analyzeSensorDetections().ranges;
        require(ranges.at(cloneIndex).count != 0, "New creature tags were not indexed in the same timestep");
        near(physics.getNeuralStates().at(2).activity.signals[0], 1);
        near(physics.getNeuralStates().at(3).activity.signals[ATTACKER_SUCCESS_CHANNEL], 0);
        near(physics.getObjectEnergies().at(1).usableEnergy, 100);
    }

    void invalidSettingsAndGeneTablesAreRejected()
    {
        auto config = settings();
        config.defenderInjectorStrength.at(0) = -1;
        bool rejected = false;
        try
        {
            MetalPhysics invalid(config);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Negative anti-injector defense was accepted");
        MetalPhysics physics(settings());
        Scene data;
        upload(physics, data);
        data.genes.clear();
        rejected = false;
        try
        {
            upload(physics, data);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected && physics.getCreatureStates().size() == 2, "Invalid gene tables replaced live state");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"clone metadata and constructor reset", clonesShareTheGenomeAndResetConstructorProgress},
        {"target and readiness gates", invalidTargetsAndInactiveInjectorsDoNotAllocate},
        {"static and dying eligibility", staticAndDyingInjectorsAndUnreadyTargetsRetainCudaEligibility},
        {"passive anti-injector defenses", defensesCountConnectedAntiInjectorsAndUseTheInjectorsColor},
        {"connection visibility", ownConnectionWallsBlockInjection},
        {"cost budgets, routing, and IDs", costBudgetsAndSourcesConserveEnergyAndBirthIds},
        {"minimum energy and debit rollback", minimumEnergyLayersAndTinyPoolsPreserveAffordabilityAndRollback},
        {"growth, scheduling, and batching", schedulingGrowthAndBatchingKeepIdsAndConstructorState},
        {"concurrent creature allocation", concurrentInjectorsAllocateEveryCloneAndOneCompleteTargetOwner},
        {"invalid genes and resistant clones", invalidGenesAndInheritedResistanceDoNotInventConstructorNodes},
        {"ID exhaustion rollback", exhaustedIdsRollbackInjectionsAndBudgetCredits},
        {"transformation birth ordering", transformationGrowthKeepsCreatureAndCostBirthOrdering},
        {"injector and attacker birth ordering", injectorBirthsPrecedeAttackerCosts},
        {"sensor tags and offspring protection after injection", sensorsTagTheNewCreatureBeforeAttackersCheckOffspringProtection},
        {"settings and gene table validation", invalidSettingsAndGeneTablesAreRejected}};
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
    std::cout << passed << '/' << tests.size() << " Metal injector tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
