#include <Engine/Impl/Metal/MetalPhysics.h>

#include <array>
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

    void near(float actual, float expected, float tolerance = 1.0e-5f)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableMuscles = true;
        result.maxVelocity = 100;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles{{{20, 20}, {}, 0, 0, 0, 1}, {{21, 20}, {}, 0, 0, 1, 2}, {{21, 21}, {}, 0, 0, 3, 1}};
        std::vector<Connection> connections{{1, 1, 360}, {0, 1, 90}, {2, 1, 270}, {1, 1, 360}};
        std::vector<ParticleProperties> properties{3, {CELL_PARTICLE, 500, 0, 0, 0}};
        std::vector<ObjectEnergy> energies{{0, 0, 100, 0, 1}, {0, 0, 100, 0, 2}, {0, 0, 100, 0, 3}};
        std::vector<CellStateData> cells{3};
        std::vector<CreatureStateData> creatures{{500, 0, 1, 0, 0, 7, 3}};
        std::vector<NeuralStateData> neural{3};
        std::vector<SignalCellData> signals{3};
        std::vector<MuscleCellData> muscles{3};

        explicit Scene(UInt mode = MUSCLE_DIRECT_MOVEMENT, float activation = 1)
        {
            for (auto& cell : cells)
            {
                cell.frontAngle = 0;
                cell.creatureIndex = 0;
            }
            signals.at(0).type = SIGNAL_MUSCLE_CELL;
            muscles.at(0).mode = mode;
            muscles.at(0).maxDeviation = mode == MUSCLE_AUTO_CRAWLING || mode == MUSCLE_MANUAL_CRAWLING ? 0.8f : 0.2f;
            neural.at(0).activity.signals[0] = activation;
        }

        void upload(MetalPhysics& physics) const
        {
            physics.setParticles(particles, connections, properties, energies, cells, creatures, {}, neural, signals, {}, {}, {}, muscles);
        }
    };

    void allSixModesChangeTheExpectedGeometryAndVelocity()
    {
        for (UInt mode = 0; mode < MUSCLE_MODE_COUNT; ++mode)
        {
            Scene scene(mode);
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            auto state = physics.getMuscleCells().at(0);
            auto geometry = physics.getConnectionStorage();
            auto particles = physics.getParticles();
            auto result = physics.getMuscleResults().at(0);
            require(result.processed == 1, "A ready muscle must execute");
            near(result.executedActivation, 1);
            if (mode <= MUSCLE_ANGLE_BENDING)
            {
                near(state.initialValue, 90);
                near(geometry.at(1).angleFromPrevious, 89.75f);
                near(geometry.at(2).angleFromPrevious, 270.25f);
                near(geometry.at(1).angleFromPrevious + geometry.at(2).angleFromPrevious, 360);
                if (mode == MUSCLE_ANGLE_BENDING)
                {
                    near(physics.getCellStates().at(0).frontAngle, 0.25f);
                    near(particles.at(0).velocity.y, 0, 1.0e-8f);
                    near(result.activity, 0, 1.0e-8f);
                }
                else
                {
                    near(particles.at(0).velocity.y, -0.00001f, 1.0e-8f);
                    near(particles.at(1).velocity.y, -0.00001f, 1.0e-8f);
                    near(result.activity, 0.00002f, 1.0e-8f);
                }
            }
            else if (mode <= MUSCLE_MANUAL_CRAWLING)
            {
                near(state.initialValue, 1);
                auto distance = mode == MUSCLE_AUTO_CRAWLING ? 0.9875f : 1.0125f;
                near(geometry.at(0).distance, distance);
                near(geometry.at(1).distance, distance);
                near(state.lastActualDistance, 1);
                near(particles.at(0).velocity.x, -0.000002142857f, 1.0e-8f);
                near(particles.at(1).velocity.x, -0.000002142857f, 1.0e-8f);
                if (mode == MUSCLE_MANUAL_CRAWLING)
                {
                    near(state.lastDelta, 0.0125f);
                }
            }
            else
            {
                near(particles.at(0).velocity.x, 0.0006f, 1.0e-8f);
                near(particles.at(1).velocity.x, 0, 1.0e-8f);
                near(state.lastMovement.x, 0.0006f, 1.0e-8f);
                near(result.activity, 0.0006f, 1.0e-8f);
            }
            near(particles.at(2).velocity.x, 0, 1.0e-8f);
            near(particles.at(2).velocity.y, 0, 1.0e-8f);
            near(state.lastMovement.y, 0, 1.0e-8f);
        }
    }

    void adjacentMusclesDoNotReplaceANewMusclesInitialAngle()
    {
        for (UInt mode : {MUSCLE_AUTO_BENDING, MUSCLE_MANUAL_BENDING})
        {
            Scene scene(mode);
            scene.connections = {{1, 1, 360}, {3, 1, 60}, {0, 1, 150}, {2, 1, 150}, {1, 1, 360}, {1, 1, 360}};
            scene.particles.at(1).connectionCount = 3;
            scene.particles.at(2).connectionStart = 4;
            scene.particles.push_back({{21, 19}, {}, 0, STATIC_PARTICLE, 5, 1});
            scene.properties.push_back({CELL_PARTICLE, 500, 0, 0, 0});
            scene.energies.push_back({0, 0, 100, 0, 4});
            scene.cells.push_back(scene.cells.at(0));
            scene.neural.emplace_back();
            scene.signals.emplace_back();
            scene.signals.at(3).type = SIGNAL_MUSCLE_CELL;
            scene.muscles.emplace_back();
            scene.muscles.at(3).initialValue = 90;
            scene.creatures.at(0).numCells = 4;
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getMuscleCells().at(0).initialValue, 150);
            near(physics.getMuscleCells().at(3).initialValue, 90);
            near(physics.getConnectionStorage().at(1).angleFromPrevious, 60);
            near(physics.getConnectionStorage().at(2).angleFromPrevious, 149.75f);
            near(physics.getConnectionStorage().at(3).angleFromPrevious, 150.25f);
        }
    }

    void sixStepCadenceAndBatchingAgree()
    {
        auto config = settings();
        config.initialTimestep = 1;
        Scene scene;
        MetalPhysics batched(config);
        MetalPhysics separate(config);
        scene.upload(batched);
        scene.upload(separate);
        batched.step(5);
        near(batched.getParticles().at(0).velocity.x, 0, 0);
        batched.step(8);
        for (int i = 0; i < 13; ++i)
        {
            separate.step();
        }
        near(batched.getParticles().at(0).velocity.x, 0.0012f, 1.0e-8f);
        near(batched.getParticles().at(0).velocity.x, separate.getParticles().at(0).velocity.x, 0);
        near(batched.getParticles().at(0).position.x, separate.getParticles().at(0).position.x, 0);
    }

    void readinessStaticAndUnknownFrontPreserveTheRightState()
    {
        for (int variant = 0; variant < 7; ++variant)
        {
            Scene scene;
            scene.muscles.at(0).lastMovement = {2, 3};
            switch (variant)
            {
            case 0: scene.particles.at(0).flags = STATIC_PARTICLE; break;
            case 1: scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION; break;
            case 2: scene.cells.at(0).state = BIOLOGY_BEING_ACTIVATED; break;
            case 3: scene.cells.at(0).activationTime = 2; break;
            case 4: scene.cells.at(0).frontAngle = BIOLOGY_UNSET_FRONT_ANGLE; break;
            case 5: scene.cells.at(0).state = BIOLOGY_DYING; break;
            case 6: scene.cells.at(0).state = BIOLOGY_INSTANT_DYING; break;
            }
            auto config = settings();
            config.muscleEnergyCost.fill(5);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            auto state = physics.getMuscleCells().at(0);
            if (variant < 4)
            {
                near(state.lastMovement.x, 2, 0);
                near(state.lastMovement.y, 3, 0);
                near(physics.getParticles().at(0).velocity.x, 0, 0);
            }
            else if (variant == 4)
            {
                near(state.lastMovement.x, 0, 0);
                near(state.lastMovement.y, 0, 0);
                near(physics.getParticles().at(0).velocity.x, 0, 0);
            }
            else
            {
                near(state.lastMovement.x, 0.0006f, 1.0e-8f);
            }
            near(physics.getObjectEnergies().at(0).usableEnergy, variant < 5 ? 100 : 90);
        }
    }

    void limitsChargeOnlyTheExecutedFraction()
    {
        for (bool stopped : {false, true})
        {
            Scene scene(MUSCLE_MANUAL_BENDING);
            scene.muscles.at(0).initialValue = 90;
            scene.connections.at(1).angleFromPrevious = stopped ? 81 : 81.125f;
            scene.connections.at(2).angleFromPrevious = 360 - scene.connections.at(1).angleFromPrevious;
            auto config = settings();
            config.muscleEnergyCost.fill(5);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getConnectionStorage().at(1).angleFromPrevious, 81);
            near(physics.getMuscleCells().at(0).lastDelta, stopped ? 0 : -0.125f);
            near(physics.getMuscleResults().at(0).executedActivation, stopped ? 0 : 0.5f);
            near(physics.getObjectEnergies().at(0).usableEnergy, stopped ? 100 : 95);
            require(physics.getEnergyParticles().size() == (stopped ? 0u : 1u), "A stopped muscle must not radiate");
        }
    }

    void costsScaleForAllModesWithoutAnAffordabilityGate()
    {
        for (UInt mode = 0; mode < MUSCLE_MODE_COUNT; ++mode)
        {
            for (float usable : {100.0f, 2.0f, 0.5f})
            {
                Scene scene(mode, -0.5f);
                scene.energies.at(0).usableEnergy = usable;
                auto config = settings();
                config.muscleEnergyCost.fill(5);
                MetalPhysics physics(config);
                scene.upload(physics);
                physics.step();
                auto amount = usable < 1 ? 0.0f : std::min(usable, 5.0f);
                near(physics.getObjectEnergies().at(0).usableEnergy, usable - amount);
                near(physics.getMuscleResults().at(0).radiatedEnergy, amount);
                require(physics.getEnergyParticles().size() == (amount == 0 ? 0u : 1u), "The usable-energy rollback rule must match CUDA");
                if (amount != 0)
                {
                    near(physics.getEnergyParticles().at(0).energy, amount);
                }
                if (mode == MUSCLE_DIRECT_MOVEMENT)
                {
                    near(physics.getParticles().at(0).velocity.x, -0.0003f, 1.0e-8f);
                }
            }
        }
    }

    void impulseClampingAndStaticNeighborMatchCuda()
    {
        Scene scene(MUSCLE_MANUAL_BENDING);
        scene.particles.at(1).flags = STATIC_PARTICLE;
        auto config = settings();
        config.muscleBendingAcceleration.fill(1.0e9f);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        near(physics.getParticles().at(0).velocity.y, -0.3f);
        near(physics.getParticles().at(1).velocity.y, -0.3f);
        near(physics.getMuscleResults().at(0).activity, 0.6f);
    }

    void invalidBendingAndMissingReciprocalCrawlingDoNotWriteBonds()
    {
        for (UInt mode = 0; mode < MUSCLE_DIRECT_MOVEMENT; ++mode)
        {
            Scene scene(mode);
            scene.connections.at(1).particleIndex = 2;
            scene.particles.at(1).connectionCount = 1;
            auto config = settings();
            config.muscleEnergyCost.fill(5);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            near(physics.getConnectionStorage().at(0).distance, 1);
            near(physics.getConnectionStorage().at(1).angleFromPrevious, 90);
            near(physics.getObjectEnergies().at(0).usableEnergy, 100);
            near(physics.getParticles().at(0).velocity.x, 0, 0);
            near(physics.getParticles().at(0).velocity.y, 0, 0);
        }
    }

    void radiationUsesSourcesAndBackflowCaps()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            Scene scene(MUSCLE_DIRECT_MOVEMENT, 0.5f);
            auto config = settings();
            config.muscleEnergyCost.fill(5);
            config.externalEnergy = 7;
            config.externalEnergyBackflowFactor.fill(variant == 0 ? 0 : variant == 1 ? 0.25f : 1);
            config.externalEnergyBackflowLimit = variant == 3 ? 9 : 100;
            SourceSettings source;
            source.position = {80, 80};
            source.shape = RECTANGULAR_SOURCE;
            source.rect = {};
            source.relativeStrength = 1;
            source.angleEnabled = true;
            source.angle = 90;
            config.sources = {source};
            config.externalEnergyInflowForSources.fill(0);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            auto credit = variant == 1 ? 1.25f : variant == 2 ? 5.0f : 0;
            near(physics.getExternalEnergy(), 7 + credit);
            near(physics.getObjectEnergies().at(0).usableEnergy, 95);
            auto output = physics.getEnergyParticles();
            require(output.size() == (variant == 2 ? 0u : 1u), "Whole accepted credits must remove fully recycled particles");
            if (!output.empty())
            {
                near(output.at(0).energy, 5 - credit);
                near(output.at(0).position.x, 80);
                near(output.at(0).position.y, 80);
                near(output.at(0).velocity.y, 0);
                require(output.at(0).velocity.x >= 0.5f && output.at(0).velocity.x < 1, "Cost radiation must use source routing");
            }
        }
    }

    void muscleBirthsFollowAttackersAndPrecedeTransformations()
    {
        Scene scene;
        scene.properties.at(2).color = 1;
        scene.signals.at(2).type = SIGNAL_ATTACKER_CELL;
        scene.signals.at(2).mode = ATTACK_FREE_CELL;
        scene.neural.at(2).activity.signals[0] = 1;
        scene.energies.at(0).age = 1;
        auto config = settings();
        config.enableAttackers = true;
        config.attackerEnergyCost.fill(3);
        config.muscleEnergyCost.fill(5);
        config.minCellEnergy.fill(0);
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(0.01f);
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        config.enableEnergyTransformation = true;
        config.normalCellEnergy.fill(50);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles(std::array{EnergyParticle{{80, 80}, {}, 120, 0}}, std::array<UInt64, 1>{2000});
        physics.step();
        require(physics.getObjectIds().back() == 2005, "Transformation IDs must follow radiation, splits, attacker costs, and muscle costs");
        auto ids = physics.getEnergyIds();
        require(std::set<UInt64>(ids.begin(), ids.end()) == std::set<UInt64>{2001, 2002, 2003, 2004}, "The joint birth range must have no gaps or duplicates");
        auto output = physics.getEnergyParticles();
        for (std::size_t i = 0; i < ids.size(); ++i)
        {
            if (ids.at(i) == 2003)
            {
                near(output.at(i).energy, 3);
                require(output.at(i).color == 1, "Attacker costs must precede muscle costs");
            }
            if (ids.at(i) == 2004)
            {
                near(output.at(i).energy, 10);
                require(output.at(i).color == 0, "Muscle costs must keep the emitter color");
            }
        }
        near(physics.getMuscleCells().back().initialValue, BIOLOGY_UNSET_FRONT_ANGLE, 0);
        near(physics.getMuscleResults().back().activity, 0, 0);
    }

    void injectedClonesAndTheirCostsPrecedeMuscleRadiation()
    {
        Scene scene;
        scene.creatures.at(0).genomeId = 700;
        scene.creatures.at(0).geneCount = 1;
        scene.creatures.push_back({600, 0, 1, 0, 0, 8, 1});
        scene.creatures.at(1).genomeId = 800;
        scene.creatures.at(1).geneCount = 1;
        scene.signals.at(2).type = SIGNAL_INJECTOR_CELL;
        scene.neural.at(2).activity.signals[0] = 1;
        scene.particles.push_back({{22.5f, 21}, {}, 0, 0, UInt(scene.connections.size()), 0});
        scene.properties.push_back({CELL_PARTICLE, 600, 0, 0, 0});
        scene.energies.push_back({0, 0, 100, 0, 4});
        CellStateData target;
        target.creatureIndex = 1;
        target.flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
        scene.cells.push_back(target);
        scene.signals.emplace_back();
        scene.neural.emplace_back();
        scene.muscles.emplace_back();
        auto config = settings();
        config.enableInjectors = true;
        config.minCellEnergy.fill(0);
        config.injectorEnergyCost.fill(3);
        config.muscleEnergyCost.fill(5);
        MetalPhysics physics(config);
        physics.setParticles(scene.particles, scene.connections, scene.properties, scene.energies, scene.cells, scene.creatures,
            {}, scene.neural, scene.signals, {}, {}, std::array<UInt, 1>{1}, scene.muscles);
        physics.setEnergyParticles({}, {}, 1000);
        physics.step();
        auto creatures = physics.getCreatureStates();
        require(creatures.size() == 3 && creatures.at(2).id == 1000, "Injection must allocate its clone before muscle costs");
        require(physics.getInjectorResults().at(2).succeeded == 1 && physics.getCellStates().at(3).creatureIndex == 2,
            "The constructor must retain the injected clone");
        auto ids = physics.getEnergyIds();
        require(ids == std::vector<UInt64>{1001, 1002}, "Injector radiation must precede muscle radiation");
        auto output = physics.getEnergyParticles();
        near(output.at(0).energy, 3);
        near(output.at(1).energy, 10);
        near(physics.getObjectEnergies().at(0).usableEnergy, 90);
        near(physics.getObjectEnergies().at(2).usableEnergy, 97);
    }

    void invalidSettingsCannotCreateAnEngine()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto config = settings();
            switch (variant)
            {
            case 0: config.muscleEnergyCost.at(0) = -1; break;
            case 1: config.muscleMovementAcceleration.at(9) = std::numeric_limits<float>::quiet_NaN(); break;
            case 2: config.muscleCrawlingAcceleration.at(5) = std::numeric_limits<float>::infinity(); break;
            case 3: config.muscleBendingAcceleration.at(3) = -1; break;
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
            require(rejected, "Invalid muscle settings must be rejected");
        }
    }

    void idExhaustionRollsBackCostsAndBackflow()
    {
        Scene scene;
        auto config = settings();
        config.forceCellFunctionExecution = true;
        config.muscleEnergyCost.fill(5);
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.setEnergyParticles({}, {}, std::numeric_limits<UInt64>::max());
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 90);
        near(physics.getExternalEnergy(), 2.5f);
        require(physics.getEnergyIds().at(0) == std::numeric_limits<UInt64>::max(), "The final entity ID must remain usable");
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected, "Exhausted muscle cost IDs must be reported");
        near(physics.getObjectEnergies().at(0).usableEnergy, 90);
        near(physics.getExternalEnergy(), 2.5f);
        require(physics.getEnergyParticles().size() == 1, "Failed cost allocation must preserve existing particles");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"six modes, geometry, and impulse", allSixModesChangeTheExpectedGeometryAndVelocity},
        {"adjacent initial-angle references", adjacentMusclesDoNotReplaceANewMusclesInitialAngle},
        {"six-step cadence and batching", sixStepCadenceAndBatchingAgree},
        {"readiness, static, dying, and unknown front", readinessStaticAndUnknownFrontPreserveTheRightState},
        {"executed cost fraction at limits", limitsChargeOnlyTheExecutedFraction},
        {"all-mode costs and low usable energy", costsScaleForAllModesWithoutAnAffordabilityGate},
        {"impulse clamp and static neighbor", impulseClampingAndStaticNeighborMatchCuda},
        {"invalid reciprocal topology", invalidBendingAndMissingReciprocalCrawlingDoNotWriteBonds},
        {"source routing and backflow caps", radiationUsesSourcesAndBackflowCaps},
        {"joint birth IDs and transformation growth", muscleBirthsFollowAttackersAndPrecedeTransformations},
        {"injector clone and muscle cost ordering", injectedClonesAndTheirCostsPrecedeMuscleRadiation},
        {"invalid acceleration and cost settings", invalidSettingsCannotCreateAnEngine},
        {"ID exhaustion and debit rollback", idExhaustionRollsBackCostsAndBackflow}};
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
    std::cout << passed << '/' << tests.size() << " Metal muscle tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
