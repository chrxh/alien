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
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableVoids = true;
        result.maxVelocity = 100;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures{{500, 0, 1, 0, 0, 7, 0}};
        std::vector<SignalCellData> signals;
        std::vector<NeuralNetworkData> networks;
        std::vector<NeuralStateData> neural;
        std::vector<SensorCellData> sensors;
        std::vector<MuscleCellData> muscles;

        explicit Scene(UInt count)
        {
            creatures.at(0).numCells = count;
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + 3 * float(i % 20), 20 + 3 * float(i / 20)}, {}, 0, 0, 0, 0});
                properties.push_back({CELL_PARTICLE, 500, 0, 0, i % COLOR_COUNT});
                energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
                CellStateData cell;
                cell.creatureIndex = 0;
                cell.frontAngle = 0;
                cells.push_back(cell);
                signals.emplace_back();
                networks.emplace_back();
                neural.emplace_back();
                sensors.emplace_back();
                muscles.emplace_back();
            }
        }

        void link(UInt index, std::initializer_list<UInt> targets)
        {
            auto& particle = particles.at(index);
            particle.connectionStart = UInt(connections.size());
            particle.connectionCount = UInt(targets.size());
            for (auto target : targets)
            {
                connections.push_back({target, 1, 360.0f / float(targets.size())});
            }
        }

        void upload(MetalPhysics& physics) const
        {
            physics.setParticles(particles, connections, properties, energies, cells, creatures,
                networks, neural, signals, {}, sensors, {}, muscles);
        }
    };

    void voidRedistributionPreservesEnergyAndCompactsEveryPlane()
    {
        Scene scene(3);
        scene.link(0, {1, 2});
        scene.link(1, {0, 2});
        scene.link(2, {0, 1});
        scene.signals.at(1).type = SIGNAL_VOID_CELL;
        scene.energies.at(1).energy = 3;
        scene.cells.at(1).flags = BIOLOGY_CONSTRUCTOR;
        scene.cells.at(1).constructorReservedEnergy = 17;
        scene.muscles.at(2).initialValue = 1.25f;
        scene.neural.at(2).activity.signals[3] = 0.75f;
        scene.sensors.at(2).lastMatchAvailable = 1;
        scene.sensors.at(2).lastMatchCreatureIdPart = 123;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        require(physics.getObjectIds() == std::vector<UInt64>{1, 3}, "Stable compaction must retain surviving IDs");
        near(physics.getObjectEnergies().at(0).usableEnergy, 160);
        near(physics.getObjectEnergies().at(1).usableEnergy, 160);
        require(physics.getEnergyParticles().empty(), "A fully redistributed void must not emit energy");
        require(physics.getCreatureStates().at(0).numCells == 2, "Removal must decrement the creature cell count");
        near(physics.getMuscleCells().at(1).initialValue, 1.25f);
        near(physics.getNeuralStates().at(1).activity.signals[3], 0.75f);
        require(physics.getSensorCells().at(1).lastMatchCreatureIdPart == 123, "Compaction must preserve sensor state");
        auto particles = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        require(particles.at(0).connectionCount == 1 && particles.at(1).connectionCount == 1, "Dead bonds must be removed in both directions");
        require(connections.at(particles.at(0).connectionStart).particleIndex == 1
                && connections.at(particles.at(1).connectionStart).particleIndex == 0,
            "Bond endpoints must use compacted indices");
        near(connections.at(particles.at(0).connectionStart).angleFromPrevious, 360);
        near(connections.at(particles.at(1).connectionStart).angleFromPrevious, 360);
        require(physics.analyzeConnections().incoming.size() == 2, "The incoming connection index must be rebuilt");
        physics.step(7);
        require(physics.getObjectIds() == std::vector<UInt64>{1, 3}, "Subsequent timesteps must use the compacted graph");
    }

    void isolatedDeathEmitsEveryEnergyPoolAndKeepsMoving()
    {
        Scene scene(1);
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.energies.at(0).energy = 5;
        scene.energies.at(0).usableEnergy = 10;
        scene.cells.at(0).flags = BIOLOGY_CONSTRUCTOR;
        scene.cells.at(0).constructorReservedEnergy = 7;
        scene.particles.at(0).velocity = {1, 0.5f};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.setEnergyParticles({}, {}, 1000);
        physics.step();
        require(physics.getParticles().empty() && physics.getCreatureStates().at(0).numCells == 0, "An isolated void must be removed");
        require(physics.getEnergyIds() == std::vector<UInt64>{1000}, "Death energy must allocate one new identity");
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.energy, 22);
        near(energy.position.x, 20.1f);
        near(energy.position.y, 20.05f);
        near(energy.velocity.x, 1);
        near(energy.velocity.y, 0.5f);
        physics.step(7);
        near(physics.getEnergyParticles().at(0).position.x, 20.8f);
        near(physics.getEnergyParticles().at(0).energy, 22);
    }

    void unfinishedAndDelayedVoidsWaitForTheirFunctionSlot()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            Scene scene(1);
            scene.signals.at(0).type = SIGNAL_VOID_CELL;
            scene.cells.at(0).state = variant == 0 ? BIOLOGY_UNDER_CONSTRUCTION : variant == 1 ? BIOLOGY_BEING_ACTIVATED : BIOLOGY_READY;
            scene.cells.at(0).activationTime = variant == 2 ? 2 : 0;
            auto config = settings();
            config.initialTimestep = 1;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step(12);
            require(physics.getParticles().size() == 1, "An unfinished or delayed void must not execute");
            near(physics.getObjectEnergies().at(0).usableEnergy, 100);
        }
    }

    void staticVoidsDonateWithoutBeingDeleted()
    {
        Scene scene(2);
        scene.link(0, {1});
        scene.link(1, {0});
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.particles.at(0).flags = STATIC_PARTICLE;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step(7);
        require(physics.getParticles().size() == 2, "Static void cells must survive the decay stage");
        near(physics.getObjectEnergies().at(0).usableEnergy, 0);
        near(physics.getObjectEnergies().at(1).usableEnergy, 200);
        require(physics.getCellStates().at(0).state == BIOLOGY_INSTANT_DYING, "Void processing must still mark a static source");
    }

    void restorationUsesTheMusclesActualPivotAndClampsItsAvailableAngle()
    {
        for (UInt mode = MUSCLE_AUTO_BENDING; mode <= MUSCLE_AUTO_CRAWLING; ++mode)
        {
            for (bool clamped : {false, true})
            {
                Scene scene(4);
                scene.signals.at(0).type = SIGNAL_VOID_CELL;
                scene.signals.at(2).type = SIGNAL_MUSCLE_CELL;
                scene.muscles.at(2).mode = mode;
                scene.muscles.at(2).initialValue = clamped ? 360 : 120;
                scene.link(0, {2});
                scene.link(1, {2, 3});
                scene.link(2, {1, 0});
                scene.link(3, {1});
                scene.connections.at(scene.particles.at(1).connectionStart).angleFromPrevious = clamped ? 350 : 80;
                scene.connections.at(scene.particles.at(1).connectionStart + 1).angleFromPrevious = clamped ? 10 : 280;
                MetalPhysics physics(settings());
                scene.upload(physics);
                physics.step();
                require(physics.getObjectIds() == std::vector<UInt64>{2, 3, 4}, "Only the void must be removed");
                auto pivot = physics.getParticles().at(0);
                auto connections = physics.getConnectionStorage();
                auto state = physics.getMuscleCells().at(1);
                if (mode <= MUSCLE_ANGLE_BENDING)
                {
                    near(state.initialValue, BIOLOGY_UNSET_FRONT_ANGLE, 0);
                    near(connections.at(pivot.connectionStart).angleFromPrevious, clamped ? 359.9999f : 120);
                    near(connections.at(pivot.connectionStart + 1).angleFromPrevious, clamped ? 0.0001f : 240);
                }
                else
                {
                    near(state.initialValue, clamped ? 360 : 120);
                    near(connections.at(pivot.connectionStart).angleFromPrevious, clamped ? 350 : 80);
                }
            }
        }
    }

    void deathRoutingAndBackflowUseTheSharedLedger()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            Scene scene(1);
            scene.cells.at(0).state = BIOLOGY_INSTANT_DYING;
            scene.energies.at(0).usableEnergy = 10;
            auto config = settings();
            config.externalEnergy = 7;
            config.externalEnergyBackflowFactor.fill(variant == 2 ? 1 : 0.25f);
            config.externalEnergyBackflowLimit = variant == 1 ? 8 : 100;
            SourceSettings source;
            source.position = {80, 80};
            source.shape = RECTANGULAR_SOURCE;
            source.rect = {};
            source.relativeStrength = 1;
            source.angleEnabled = true;
            source.angle = 90;
            config.sources = {source};
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            require(physics.getParticles().empty(), "Instant-dying cells must be removed independently of function cadence");
            auto credit = variant == 2 ? 10.0f : variant == 1 ? 0.0f : 2.5f;
            near(physics.getExternalEnergy(), 7 + credit);
            auto output = physics.getEnergyParticles();
            require(output.size() == (variant == 2 ? 0u : 1u), "Accepted full backflow must avoid allocating an energy particle");
            if (!output.empty())
            {
                near(output.at(0).energy, 10 - credit);
                near(output.at(0).position.x, 80);
                near(output.at(0).position.y, 80);
                near(output.at(0).velocity.y, 0);
            }
        }
    }

    void simultaneousRemovalAndTransformationKeepTheNewborn()
    {
        Scene scene(1);
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.energies.at(0).usableEnergy = 10;
        auto config = settings();
        config.enableEnergyTransformation = true;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles(std::array{EnergyParticle{{80, 80}, {}, 100, 2}}, std::array<UInt64, 1>{2000});
        physics.step();
        require(physics.getObjectIds() == std::vector<UInt64>{2002}, "A same-frame conversion must survive compaction after the removed cell");
        require(physics.getParticleProperties().at(0).type == FREE_CELL_PARTICLE, "The surviving newborn must retain its type");
        require(physics.getCellStates().at(0).creatureIndex == INVALID_INDEX, "The newborn must not inherit a removed cell's creature");
        require(physics.getEnergyIds() == std::vector<UInt64>{2001}, "Death emission IDs must precede transformation IDs");
        near(physics.getEnergyParticles().at(0).energy, 10);
        physics.step(7);
        require(physics.getObjectIds() == std::vector<UInt64>{2002}, "A newborn in reused capacity must remain valid");
    }

    void compactionPreservesNeuralWeightsAcrossSeveralWorkgroups()
    {
        Scene scene(130);
        for (UInt i = 0; i < 130; ++i)
        {
            scene.signals.at(i).type = i % 2 == 0 ? SIGNAL_VOID_CELL : 0;
            std::fill(std::begin(scene.networks.at(i).weights), std::end(scene.networks.at(i).weights), Int8(0));
            scene.networks.at(i).biases[0] = float(i) * 0.01f;
        }
        auto config = settings();
        config.enableNeuralSignals = true;
        config.forceCellFunctionExecution = true;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles({}, {}, 1000);
        physics.step(3);
        require(physics.getParticles().size() == 65 && physics.getCreatureStates().at(0).numCells == 65,
            "Multi-workgroup compaction must retain every survivor");
        auto ids = physics.getObjectIds();
        auto neural = physics.getNeuralStates();
        for (UInt i = 0; i < 65; ++i)
        {
            require(ids.at(i) == 2 * i + 2, "Stable offsets must preserve original object order");
            near(neural.at(i).activity.signals[0], float(2 * i + 1) * 0.01f, 1.0e-6f);
        }
        require(physics.getEnergyParticles().size() == 65, "Each isolated removed cell must retain its complete energy");
    }

    void compactedFunctionListsKeepSensorsAttackersCommunicationAndMusclesActive()
    {
        Scene scene(7);
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.particles.at(0).position = {80, 80};
        scene.signals.at(1).type = SIGNAL_SENSOR_CELL;
        scene.sensors.at(1).mode = SENSOR_ENERGY;
        scene.sensors.at(1).maxRange = 8;
        scene.sensors.at(1).minDensity = 0;
        scene.particles.at(1).position = {20, 20};
        scene.signals.at(2).type = SIGNAL_ATTACKER_CELL;
        scene.signals.at(2).mode = ATTACK_FREE_CELL;
        scene.cells.at(2).activationTime = 2;
        scene.particles.at(2).position = {40, 40};
        scene.properties.at(3) = {FREE_CELL_PARTICLE, 0, 0, 0, 0};
        scene.cells.at(3).creatureIndex = INVALID_INDEX;
        scene.energies.at(3).energy = 100;
        scene.energies.at(3).usableEnergy = 0;
        scene.particles.at(3).position = {41, 40};
        scene.creatures.at(0).numCells = 5;
        scene.creatures.push_back({601, 0, 1, 0, 0, 8, 1});
        scene.properties.at(5).creatureIdLow = 601;
        scene.cells.at(5).creatureIndex = 1;
        scene.signals.at(4).type = SIGNAL_COMMUNICATOR_CELL;
        scene.signals.at(4).mode = COMMUNICATOR_SENDER;
        scene.signals.at(4).senderRange = 10;
        scene.particles.at(4).position = {70, 70};
        scene.signals.at(5).type = SIGNAL_COMMUNICATOR_CELL;
        scene.signals.at(5).mode = COMMUNICATOR_RECEIVER;
        scene.particles.at(5).position = {72, 70};
        scene.signals.at(6).type = SIGNAL_MUSCLE_CELL;
        scene.muscles.at(6).mode = MUSCLE_DIRECT_MOVEMENT;
        scene.particles.at(6).position = {100, 100};
        for (UInt i = 0; i < 7; ++i)
        {
            std::fill(std::begin(scene.networks.at(i).weights), std::end(scene.networks.at(i).weights), Int8(0));
            scene.networks.at(i).biases[0] = 1;
        }
        scene.networks.at(4).biases[4] = 0.625f;
        auto config = settings();
        config.enableCellAging = true;
        config.enableCellStates = true;
        config.enableNeuralSignals = true;
        config.enableSensors = true;
        config.enableAttackers = true;
        config.enableCommunication = true;
        config.enableMuscles = true;
        config.minCellEnergy.fill(0);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles(std::array{EnergyParticle{{22, 20}, {}, 5, 0}}, std::array<UInt64, 1>{1000});
        physics.step(7);
        require(physics.getObjectIds() == std::vector<UInt64>{2, 3, 4, 5, 6, 7}, "The removed leading row must shift every function index");
        auto neural = physics.getNeuralStates();
        require(neural.at(0).activity.signals[3] > 0.0f, "A surviving sensor must execute after its index changes");
        near(physics.getObjectEnergies().at(1).energy, 30);
        near(physics.getObjectEnergies().at(2).energy, 70);
        near(neural.at(4).activity.signals[4], 0.625f);
        near(physics.getParticles().at(5).velocity.y, -0.0012f, 1.0e-8f);
        require(physics.getCreatureStates().at(0).numCells == 4 && physics.getCreatureStates().at(1).numCells == 1, "Function-list rebuilding must retain the surviving family count");
    }

    void dynamicFrictionUsesTheCompactedGraph()
    {
        Scene scene(3);
        scene.link(0, {1, 2});
        scene.link(1, {0, 2});
        scene.link(2, {0, 1});
        scene.signals.at(1).type = SIGNAL_VOID_CELL;
        scene.particles.at(0).velocity = {2, 0};
        scene.particles.at(1).velocity = {0.25f, 0};
        scene.particles.at(2).velocity = {-0.5f, 0};
        auto config = settings();
        config.innerFriction = 0.1f;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        auto energyAndMomentum = [&]()
        {
            auto particles = physics.getParticles();
            auto first = particles.at(0).velocity;
            auto second = particles.at(1).velocity;
            return std::array{first.x + second.x, first.y + second.y,
                first.x * first.x + first.y * first.y + second.x * second.x + second.y * second.y};
        };
        auto before = energyAndMomentum();
        physics.step(3);
        auto after = energyAndMomentum();
        near(after.at(0), before.at(0), 1.0e-5f);
        near(after.at(1), before.at(1), 1.0e-5f);
        require(after.at(2) < before.at(2) - 1.0e-5f, "Friction must still dissipate relative motion after compaction");
        require(physics.analyzeConnections().incoming.size() == 2, "Dynamic friction must use the surviving reciprocal bond");
    }

    void exhaustedIdsPreserveObjectsAndRollBackBackflow()
    {
        Scene scene(2);
        for (auto& cell : scene.cells)
        {
            cell.state = BIOLOGY_INSTANT_DYING;
        }
        auto config = settings();
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles({}, {}, std::numeric_limits<UInt64>::max());
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected, "An incomplete removal emission batch must report ID exhaustion");
        require(physics.getParticles().size() == 2 && physics.getCreatureStates().at(0).numCells == 2,
            "Failed removal allocation must preserve objects and creature counts");
        near(physics.getExternalEnergy(), 0);
        require(physics.getEnergyParticles().empty(), "Failed emission batches must not create partial energy output");
        near(physics.getObjectEnergies().at(0).usableEnergy, 100);
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"void energy and stable plane compaction", voidRedistributionPreservesEnergyAndCompactsEveryPlane},
        {"isolated energy pools and empty object world", isolatedDeathEmitsEveryEnergyPoolAndKeepsMoving},
        {"unfinished and delayed void cadence", unfinishedAndDelayedVoidsWaitForTheirFunctionSlot},
        {"static void donation", staticVoidsDonateWithoutBeingDeleted},
        {"muscle pivot restoration and clamped angle", restorationUsesTheMusclesActualPivotAndClampsItsAvailableAngle},
        {"death routing and backflow", deathRoutingAndBackflowUseTheSharedLedger},
        {"removal and transformation joint allocation", simultaneousRemovalAndTransformationKeepTheNewborn},
        {"neural state across workgroups", compactionPreservesNeuralWeightsAcrossSeveralWorkgroups},
        {"function lists after leading-row removal", compactedFunctionListsKeepSensorsAttackersCommunicationAndMusclesActive},
        {"dynamic friction after graph compaction", dynamicFrictionUsesTheCompactedGraph},
        {"exhausted IDs and removal rollback", exhaustedIdsPreserveObjectsAndRollBackBackflow}};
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
    std::cout << passed << '/' << tests.size() << " Metal void tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
