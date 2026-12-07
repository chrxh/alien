#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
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
        result.enableAttackers = true;
        result.enableSensors = true;
        result.forceCellFunctionExecution = true;
        result.maxVelocity = 100;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<Connection> connections;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures;
        std::vector<NeuralStateData> neural;
        std::vector<NeuralNetworkData> networks;
        std::vector<SignalCellData> signals;
        std::vector<SensorCellData> sensors;

        UInt creature(UInt count = 1)
        {
            auto index = UInt(creatures.size());
            creatures.push_back({UInt64(1000 + index), 0, 1, 0, 0, 7, count});
            return index;
        }

        UInt add(Float2 position, UInt type = CELL_PARTICLE, UInt creature = 0)
        {
            auto index = UInt(particles.size());
            auto id = type == CELL_PARTICLE ? creatures.at(creature).id : 0;
            particles.push_back({position, {}, 0, 0, UInt(connections.size()), 0});
            properties.push_back({type, UInt(id), UInt(id >> 32), 0, 0});
            energies.push_back({type == FREE_CELL_PARTICLE ? 100.0f : 0.0f, 0, type == CELL_PARTICLE ? 100.0f : 0.0f, 0, UInt64(index + 1)});
            CellStateData cell;
            cell.frontAngle = 0;
            cell.creatureIndex = type == CELL_PARTICLE ? creature : UInt(INVALID_INDEX);
            cells.push_back(cell);
            neural.emplace_back();
            networks.emplace_back();
            signals.emplace_back();
            sensors.emplace_back();
            return index;
        }

        void attacker(UInt index, UInt mode)
        {
            signals.at(index).type = SIGNAL_ATTACKER_CELL;
            signals.at(index).mode = mode;
            neural.at(index).activity.signals[0] = 1;
        }

        void upload(MetalPhysics& physics) const
        {
            physics.setParticles(particles, connections, properties, energies, cells, creatures, networks, neural, signals, {}, sensors);
        }
    };

    Scene freePair()
    {
        Scene result;
        result.creature();
        result.add({20, 20});
        result.attacker(0, ATTACK_FREE_CELL);
        result.add({21.5f, 20}, FREE_CELL_PARTICLE);
        return result;
    }

    Scene creaturePair()
    {
        Scene result;
        result.creature(2);
        result.creature();
        result.add({20, 20});
        result.attacker(0, ATTACK_CREATURE);
        result.add({19, 20});
        result.signals.at(1).type = SIGNAL_SENSOR_CELL;
        result.add({21.5f, 20}, CELL_PARTICLE, 1);
        return result;
    }

    void lateCostReservationPreservesEnergyUploadedBeforeAttackers()
    {
        auto config = settings();
        config.attackerEnergyCost.fill(5);
        MetalPhysics physics(config);
        std::vector<EnergyParticle> input(1025);
        std::vector<UInt64> ids;
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            input.at(i) = {{100, 100}, {}, 10, UInt(i % COLOR_COUNT)};
            ids.push_back(10000 + i);
        }
        physics.setEnergyParticles(input, ids, 1000000);
        auto scene = freePair();
        scene.upload(physics);
        physics.step();
        auto expectedIds = ids;
        expectedIds.push_back(1000000);
        require(physics.getEnergyIds() == expectedIds, "Late attacker cost reservation lost existing energy IDs or the emitted cost");
        auto output = physics.getEnergyParticles();
        require(output.size() == input.size() + 1, "Late attacker cost reservation changed the energy population");
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            near(output.at(i).position.x, 100);
            near(output.at(i).position.y, 100);
            near(output.at(i).energy, 10);
            require(output.at(i).color == input.at(i).color, "Late attacker cost reservation lost an existing energy color");
        }
        near(output.back().energy, 5);
    }

    void freeTransferAndEvents()
    {
        auto scene = freePair();
        scene.neural.at(0).activity.signals[4] = 0.3f;
        scene.neural.at(0).activity.memory[0] = -0.4f;
        scene.neural.at(0).eventPosition = {7, 9};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 30);
        near(physics.getObjectEnergies().at(1).energy, 70);
        near(physics.getObjectEnergies().at(0).usableEnergy, 100);
        auto states = physics.getNeuralStates();
        near(states.at(0).activity.signals[0], 1);
        near(states.at(0).activity.signals[ATTACKER_SUCCESS_CHANNEL], 1);
        near(states.at(0).activity.signals[4], 0.3f);
        near(states.at(0).activity.memory[0], -0.4f);
        require(states.at(0).event == CELL_EVENT_ATTACKING && states.at(0).eventCounter == 6, "Successful attackers must publish the attacking event");
        near(states.at(0).eventPosition.x, 7);
        require(states.at(1).event == CELL_EVENT_ATTACKED && states.at(1).eventCounter == 10, "Attacked free cells must receive an event");
        near(states.at(1).eventPosition.x, 20);
        near(physics.getAttackerResults().at(0).transferredEnergy, 30);
        require(physics.getEnergyParticles().empty(), "A zero-cost attack must not emit particles");
    }

    void freeExactWithdrawalRollsBackButPublishesAttack()
    {
        auto scene = freePair();
        auto config = settings();
        config.attackerStrength = 1;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(1).energy, 100);
        near(physics.getObjectEnergies().at(0).energy, 0);
        near(physics.getNeuralStates().at(0).activity.signals[ATTACKER_SUCCESS_CHANNEL], 0);
        require(physics.getNeuralStates().at(1).event == CELL_EVENT_ATTACKED, "The target event precedes the failed free-cell withdrawal");
    }

    void triggerReadinessAndRawThreshold()
    {
        for (int variant = 0; variant < 9; ++variant)
        {
            auto scene = freePair();
            if (variant == 0)
            {
                scene.energies.at(0).energy = 2;
            }
            if (variant == 1)
            {
                scene.particles.at(0).flags = STATIC_PARTICLE;
            }
            if (variant == 2)
            {
                scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            if (variant == 3)
            {
                scene.cells.at(0).state = BIOLOGY_BEING_ACTIVATED;
            }
            if (variant == 4)
            {
                scene.cells.at(0).activationTime = 1;
            }
            if (variant == 5)
            {
                scene.neural.at(0).activity.signals[0] = 0.09999f;
            }
            if (variant == 6)
            {
                scene.neural.at(0).activity.signals[0] = -0.1f;
            }
            if (variant == 7)
            {
                scene.cells.at(0).frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
            }
            if (variant == 8)
            {
                scene.cells.at(0).state = BIOLOGY_DYING;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(1).energy, variant < 6 ? 100 : 70);
            near(physics.getNeuralStates().at(0).activity.signals[0], variant == 5 ? 0.09999f : variant == 6 ? -0.1f : 1);
        }
    }

    void freeTargetFiltersAndPeriodicDistance()
    {
        for (int variant = 0; variant < 6; ++variant)
        {
            auto scene = freePair();
            if (variant == 0)
            {
                scene.signals.at(0).attackColors = 2;
            }
            if (variant == 1)
            {
                scene.particles.at(1).flags = STATIC_PARTICLE;
            }
            if (variant == 2)
            {
                scene.particles.at(1).position.x = 22.01f;
            }
            if (variant == 3)
            {
                scene.particles.at(1).flags = DETACHED_PARTICLE;
            }
            if (variant == 4)
            {
                scene.particles.at(0).position.x = 127;
                scene.particles.at(1).position.x = 1;
            }
            if (variant == 5)
            {
                scene.particles.at(0).flags = DETACHED_PARTICLE;
                scene.particles.at(1).flags = DETACHED_PARTICLE;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(1).energy, variant == 5 ? 70 : 100);
        }
    }

    void creatureAttacksRequireCurrentSensorTags()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto scene = creaturePair();
            auto config = settings();
            if (variant == 1)
            {
                config.enableSensors = false;
            }
            if (variant == 2)
            {
                scene.sensors.at(1).flags &= ~UInt(SENSOR_TAG_FOR_ATTACKERS);
            }
            scene.energies.at(2).energy = 7;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(0).energy, variant == 0 ? 30 : 0);
            near(physics.getObjectEnergies().at(2).usableEnergy, variant == 0 ? 70 : 100);
            near(physics.getObjectEnergies().at(2).energy, 7);
        }
    }

    void repeatedSensorMasksControlVictimColors()
    {
        for (bool addSecondSensor : {false, true})
        {
            auto scene = creaturePair();
            scene.sensors.at(1).restrictToColors = 2;
            scene.properties.at(2).color = 1;
            scene.add({21.5f, 21}, CELL_PARTICLE, 1);
            scene.properties.at(3).color = 2;
            if (addSecondSensor)
            {
                scene.add({19, 21});
                scene.signals.at(4).type = SIGNAL_SENSOR_CELL;
                scene.sensors.at(4).restrictToColors = 4;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(2).usableEnergy, 70);
            near(physics.getObjectEnergies().at(3).usableEnergy, addSecondSensor ? 70 : 100);
            near(physics.getObjectEnergies().at(0).energy, addSecondSensor ? 60 : 30);
        }
    }

    void offspringLineageSizeAndFoodChain()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto scene = creaturePair();
            auto config = settings();
            float expected = 30;
            if (variant == 0)
            {
                scene.creatures.at(1).ancestorId = 1000;
                expected = 0;
            }
            if (variant == 1)
            {
                config.attackerLineageProtection.at(0) = 0.25f;
                config.attackerSizeProtection = 0.5f;
                config.attackerFoodChain.at(0).at(0) = 0.4f;
                scene.creatures.at(1).numCells = 10;
                expected = 4.5f;
            }
            if (variant == 2)
            {
                config.attackerLineageProtection.at(0) = 1;
                scene.creatures.at(1).lineageId = 8;
            }
            if (variant == 3)
            {
                config.attackerLineageProtection.at(0) = 1;
                expected = 0;
            }
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(0).energy, expected);
            near(physics.getObjectEnergies().at(2).usableEnergy, 100 - expected);
        }
    }

    void passiveDefendersUseAttackerColor()
    {
        auto scene = creaturePair();
        scene.properties.at(0).color = 2;
        scene.properties.at(2).color = 3;
        scene.signals.at(2).type = SIGNAL_DEFENDER_CELL;
        scene.add({23, 20}, CELL_PARTICLE, 1);
        scene.signals.at(3).type = SIGNAL_DEFENDER_CELL;
        scene.cells.at(3).state = BIOLOGY_UNDER_CONSTRUCTION;
        scene.particles.at(3).flags = STATIC_PARTICLE;
        scene.particles.at(2).connectionStart = 0;
        scene.particles.at(2).connectionCount = 1;
        scene.connections.push_back({3, 1.5f, 360});
        auto config = settings();
        config.defenderStrength.at(2) = 1;
        config.defenderStrength.at(3) = 99;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 7.5f);
        scene.signals.at(2).mode = DEFEND_AGAINST_INJECTOR;
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 15);
    }

    void depotAndConstructorPoolsDrainBeforeUsableEnergy()
    {
        for (bool drainAll : {false, true})
        {
            auto scene = creaturePair();
            scene.signals.at(2).type = SIGNAL_DEPOT_CELL;
            scene.signals.at(2).depotStored = 15;
            scene.cells.at(2).flags = BIOLOGY_CONSTRUCTOR;
            scene.cells.at(2).constructorReservedEnergy = 5;
            scene.energies.at(2).usableEnergy = 80;
            auto config = settings();
            if (drainAll)
            {
                config.attackerStrength = 1;
            }
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getSignalCells().at(2).depotStored, 0);
            near(physics.getCellStates().at(2).constructorReservedEnergy, 0);
            near(physics.getObjectEnergies().at(2).usableEnergy, drainAll ? 0 : 70);
            near(physics.getObjectEnergies().at(0).energy, drainAll ? 100 : 30);
        }
    }

    void connectionsBlockTheAttackCone()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto scene = freePair();
            scene.creature();
            scene.particles.at(1).position = {22, 20};
            scene.add({21, 19}, variant == 2 ? UInt(SOLID_PARTICLE) : UInt(CELL_PARTICLE), variant == 1 ? 1 : 0);
            scene.add({21, 21}, CELL_PARTICLE, variant == 1 ? 1 : 0);
            scene.particles.at(2).connectionStart = 0;
            scene.particles.at(2).connectionCount = 1;
            scene.particles.at(3).connectionStart = 1;
            scene.particles.at(3).connectionCount = 1;
            scene.connections = {{3, 2, 360}, {2, 2, 360}};
            auto config = settings();
            config.attackerRadius.fill(4);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getObjectEnergies().at(0).energy, variant == 1 ? 30 : 0);
        }
    }

    void costsArePaidEvenWithoutASuccessfulTarget()
    {
        auto scene = freePair();
        scene.particles.at(1).position = {80, 80};
        auto config = settings();
        config.attackerEnergyCost.fill(5);
        config.radiationVelocityPerturbation = 0;
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 95);
        near(physics.getNeuralStates().at(0).activity.signals[ATTACKER_SUCCESS_CHANNEL], 0);
        near(physics.getAttackerResults().at(0).radiatedEnergy, 5);
        require(physics.getEnergyParticles().size() == 1, "A qualifying attack must radiate its cost even without a target");
        near(physics.getEnergyParticles().at(0).energy, 5);
        near(physics.getEnergyParticles().at(0).position.x, 21.5f);
        require(physics.getEnergyIds().at(0) == 1001, "Cost particles must use the shared entity allocator");
    }

    void costAffordabilityAndLayerBlending()
    {
        auto scene = creaturePair();
        scene.creatures.at(1).numCells = 10;
        auto config = settings();
        config.radiationVelocityPerturbation = 0;
        for (int i = 0; i < 2; ++i)
        {
            LayerSettings layer;
            layer.position = {20, 20};
            layer.coreRadius = 10;
            layer.opacity = 0.5f;
            layer.attackerEnergyCostEnabled = true;
            layer.attackerEnergyCost.fill(i == 0 ? 2 : 4);
            layer.minCellEnergyEnabled = true;
            layer.minCellEnergy.fill(i == 0 ? 75 : 60);
            layer.foodChainEnabled = true;
            for (auto& row : layer.foodChain)
            {
                row.fill(i == 0 ? 0.5f : 0.25f);
            }
            layer.attackerSizeProtectionEnabled = true;
            layer.attackerSizeProtection = i == 0 ? 0.25f : 0.5f;
            config.layers.push_back(layer);
        }
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 10.3125f);
        near(physics.getObjectEnergies().at(0).usableEnergy, 97.5f);
        near(physics.getEnergyParticles().at(0).energy, 2.5f);
        config.attackerEnergyCost.fill(101);
        config.layers.clear();
        MetalPhysics unaffordable(config);
        scene.upload(unaffordable);
        unaffordable.step();
        near(unaffordable.getObjectEnergies().at(0).energy, 0);
        near(unaffordable.getObjectEnergies().at(0).usableEnergy, 100);
        near(unaffordable.getNeuralStates().at(0).activity.signals[ATTACKER_SUCCESS_CHANNEL], 0);
        require(unaffordable.getEnergyParticles().empty(), "Unaffordable attacks must neither transfer nor radiate energy");
    }

    void costBackflowAndSourceRouting()
    {
        auto scene = freePair();
        for (int variant = 0; variant < 3; ++variant)
        {
            auto config = settings();
            config.attackerEnergyCost.fill(5);
            config.externalEnergy = 5;
            config.externalEnergyBackflowFactor.fill(variant == 2 ? 1 : 0.25f);
            config.externalEnergyBackflowLimit = variant == 0 ? 6 : 20;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getExternalEnergy(), variant == 0 ? 5 : variant == 1 ? 6.25f : 10);
            if (variant == 2)
            {
                require(physics.getEnergyParticles().empty(), "Full backflow must not create a cost particle");
            }
            else
            {
                near(physics.getEnergyParticles().at(0).energy, variant == 0 ? 5 : 3.75f);
            }
        }
        auto config = settings();
        config.attackerEnergyCost.fill(5);
        SourceSettings source;
        source.position = {80, 80};
        source.shape = RECTANGULAR_SOURCE;
        source.rect = {};
        source.relativeStrength = 1;
        source.angleEnabled = true;
        source.angle = 90;
        config.sources = {source};
        MetalPhysics routed(config);
        scene.upload(routed);
        routed.step();
        auto particle = routed.getEnergyParticles().at(0);
        near(particle.position.x, 80);
        near(particle.position.y, 80);
        require(particle.velocity.x >= 0.5f && particle.velocity.x < 1, "Attack costs must use the active radiation source");
        near(particle.velocity.y, 0);
    }

    void costIdsPrecedeTransformationIds()
    {
        auto scene = freePair();
        scene.particles.at(1).position = {90, 90};
        scene.energies.at(0).age = 1;
        auto config = settings();
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(0.01f);
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        config.enableEnergyTransformation = true;
        config.normalCellEnergy.fill(50);
        config.attackerEnergyCost.fill(5);
        MetalPhysics physics(config);
        scene.upload(physics);
        std::vector<EnergyParticle> energy{{{80, 80}, {}, 120, 0}};
        std::vector<std::uint64_t> ids{2000};
        physics.setEnergyParticles(energy, ids);
        physics.step();
        require(physics.getParticles().size() == 3, "The original split particle must convert into a free cell");
        require(physics.getObjectIds().back() == 2004, "Transformation IDs must follow early radiation, splits, and attack costs");
        auto outputIds = physics.getEnergyIds();
        require(std::set<std::uint64_t>(outputIds.begin(), outputIds.end()) == std::set<std::uint64_t>{2001, 2002, 2003}, "Energy births must have unique IDs in their timestep order");
    }

    void simultaneousAttacksConserveEnergy()
    {
        for (bool creatureTarget : {false, true})
        {
            Scene scene;
            scene.creature(65);
            scene.creature();
            for (UInt i = 0; i < 64; ++i)
            {
                scene.add({20 + float(i % 8) * 0.02f, 20 + float(i / 8) * 0.02f});
                scene.attacker(i, creatureTarget ? UInt(ATTACK_CREATURE) : UInt(ATTACK_FREE_CELL));
            }
            scene.add({21, 20}, creatureTarget ? UInt(CELL_PARTICLE) : UInt(FREE_CELL_PARTICLE), 1);
            if (creatureTarget)
            {
                scene.energies.at(64).usableEnergy = 10000;
                scene.add({19, 20});
                scene.signals.at(65).type = SIGNAL_SENSOR_CELL;
            }
            else
            {
                scene.energies.at(64).energy = 10000;
            }
            auto config = settings();
            config.attackerStrength = 0.001f;
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            auto energies = physics.getObjectEnergies();
            float sum = creatureTarget ? energies.at(64).usableEnergy : energies.at(64).energy;
            for (UInt i = 0; i < 64; ++i)
            {
                require(energies.at(i).energy > 0, "Every concurrent attacker must receive energy");
                sum += energies.at(i).energy;
            }
            near(sum, 10000, 0.02f);
            require(physics.getNeuralStates().at(64).event == CELL_EVENT_ATTACKED, "The shared victim must retain an attacked event");
        }
    }

    void costSchedulingAndRandomStreamsSurviveBatching()
    {
        auto scene = freePair();
        scene.particles.at(1).position = {80, 80};
        scene.networks.at(0).biases[0] = 1;
        auto config = settings();
        config.enableNeuralSignals = true;
        config.attackerEnergyCost.fill(1);
        config.forceCellFunctionExecution = false;
        config.initialTimestep = 1;
        MetalPhysics scheduled(config);
        scene.upload(scheduled);
        scheduled.step(5);
        near(scheduled.getObjectEnergies().at(0).usableEnergy, 100);
        scheduled.step();
        near(scheduled.getObjectEnergies().at(0).usableEnergy, 99);
        config.forceCellFunctionExecution = true;
        config.initialTimestep = 0;
        MetalPhysics batched(config);
        MetalPhysics separate(config);
        scene.upload(batched);
        scene.upload(separate);
        batched.step(20);
        for (int i = 0; i < 20; ++i)
        {
            separate.step();
        }
        near(batched.getObjectEnergies().at(0).usableEnergy, 80);
        require(batched.getEnergyIds() == separate.getEnergyIds() && batched.getEnergyParticles().size() == 20, "Cost births must retain IDs across step batching");
        auto first = batched.getEnergyParticles();
        auto second = separate.getEnergyParticles();
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            near(first.at(i).position.x, second.at(i).position.x, 0);
            near(first.at(i).position.y, second.at(i).position.y, 0);
            near(first.at(i).velocity.x, second.at(i).velocity.x, 0);
            near(first.at(i).velocity.y, second.at(i).velocity.y, 0);
        }
    }

    void costRollbackForLowUsableEnergyAndIdExhaustion()
    {
        auto scene = freePair();
        auto config = settings();
        config.attackerEnergyCost.fill(0.25f);
        config.minCellEnergy.fill(0);
        scene.energies.at(0).usableEnergy = 0.5f;
        MetalPhysics lowEnergy(config);
        scene.upload(lowEnergy);
        lowEnergy.step();
        near(lowEnergy.getObjectEnergies().at(0).usableEnergy, 0.5f);
        near(lowEnergy.getObjectEnergies().at(0).energy, 30);
        require(lowEnergy.getEnergyParticles().empty(), "Cost radiation must revert when the original usable pool is below one");
        scene = freePair();
        scene.particles.at(1).position = {80, 80};
        config = settings();
        config.attackerEnergyCost.fill(5);
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics exhausted(config);
        scene.upload(exhausted);
        exhausted.setEnergyParticles({}, {}, std::numeric_limits<std::uint64_t>::max());
        exhausted.step();
        near(exhausted.getObjectEnergies().at(0).usableEnergy, 95);
        near(exhausted.getExternalEnergy(), 1.25f);
        require(exhausted.getEnergyIds().at(0) == std::numeric_limits<std::uint64_t>::max(), "The last available entity ID must remain usable");
        bool rejected = false;
        try
        {
            exhausted.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected, "Exhausted cost-particle IDs must be reported");
        near(exhausted.getObjectEnergies().at(0).usableEnergy, 95);
        near(exhausted.getExternalEnergy(), 1.25f);
        require(exhausted.getEnergyParticles().size() == 1, "Failed cost allocation must preserve the existing particle population");
    }

    void invalidAttackerUploadsAreAtomic()
    {
        auto scene = freePair();
        MetalPhysics physics(settings());
        scene.upload(physics);
        for (int variant = 0; variant < 3; ++variant)
        {
            auto invalid = scene;
            if (variant == 0)
            {
                invalid.signals.at(0).mode = 2;
            }
            if (variant == 1)
            {
                invalid.signals.at(0).attackColors = 65536;
            }
            if (variant == 2)
            {
                invalid.cells.at(0).constructorReservedEnergy = -1;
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
            require(rejected, "Invalid attacker data must be rejected without replacing the live scene");
        }
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 30);
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"late cost reservation preserves existing energy", lateCostReservationPreservesEnergyUploadedBeforeAttackers},
        {"Free-cell transfer, channels and events", freeTransferAndEvents},
        {"Strict free-cell withdrawal rollback", freeExactWithdrawalRollsBackButPublishesAttack},
        {"Trigger, state and raw-energy gates", triggerReadinessAndRawThreshold},
        {"Free-cell filters and periodic distance", freeTargetFiltersAndPeriodicDistance},
        {"Current sensor tags required for creatures", creatureAttacksRequireCurrentSensorTags},
        {"Repeated sensor masks and victim colors", repeatedSensorMasksControlVictimColors},
        {"Offspring, lineage, size and food chain", offspringLineageSizeAndFoodChain},
        {"Passive defenders and attacker color", passiveDefendersUseAttackerColor},
        {"Depot and constructor withdrawal priority", depotAndConstructorPoolsDrainBeforeUsableEnergy},
        {"Own-connection attack blocking", connectionsBlockTheAttackCone},
        {"Attack cost without a successful target", costsArePaidEvenWithoutASuccessfulTarget},
        {"Cost affordability and layered parameters", costAffordabilityAndLayerBlending},
        {"Cost backflow and active source routing", costBackflowAndSourceRouting},
        {"Attack and transformation birth IDs", costIdsPrecedeTransformationIds},
        {"Concurrent attack energy conservation", simultaneousAttacksConserveEnergy},
        {"Cost scheduling and random-stream batching", costSchedulingAndRandomStreamsSurviveBatching},
        {"Low-energy and ID-exhaustion rollback", costRollbackForLowUsableEnergyAndIdExhaustion},
        {"Atomic invalid attacker uploads", invalidAttackerUploadsAreAtomic}};
    UInt passed = 0;
    for (auto const& [name, test] : tests)
    {
        try
        {
            test();
            ++passed;
            std::cout << "PASS " << name << '\n';
        }
        catch (std::exception const& error)
        {
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        }
    }
    std::cout << passed << '/' << tests.size() << " Metal attacker checks passed\n";
    return passed == tests.size() ? 0 : 1;
}
