#include <Engine/Impl/Metal/MetalPhysics.h>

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
        result.enableCellAging = true;
        result.enableCellStates = true;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures{{500, 0, 1, 35, 0}};
    };

    Scene scene(UInt count)
    {
        Scene result;
        for (UInt i = 0; i < count; ++i)
        {
            result.particles.push_back({{20 + float(i), 40}, {}, 0, 0, 0, 0});
            result.properties.push_back({CELL_PARTICLE, 500, 0, 0});
            result.energies.push_back({1000, 0, 1000, 0, UInt64(i + 1)});
            CellStateData cell;
            cell.creatureIndex = 0;
            result.cells.push_back(cell);
        }
        return result;
    }

    void upload(MetalPhysics& physics, Scene const& data)
    {
        physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, data.creatures);
    }

    void link(Scene& data, UInt first, std::initializer_list<UInt> neighbors)
    {
        data.particles.at(first).connectionStart = UInt(data.connections.size());
        data.particles.at(first).connectionCount = UInt(neighbors.size());
        for (auto neighbor : neighbors)
        {
            data.connections.push_back({neighbor, 1, 360.0f / float(neighbors.size())});
        }
    }

    void activationAdvancesOneEdgeAndCountsOnlyReadyDelays()
    {
        auto data = scene(2);
        link(data, 0, {1});
        link(data, 1, {0});
        data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        data.cells.at(0).activationTime = 3;
        data.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
        data.cells.at(1).activationTime = 2;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto cells = physics.getCellStates();
        require(cells.at(0).state == BIOLOGY_BEING_ACTIVATED && cells.at(1).state == BIOLOGY_READY, "Activation cascaded within a timestep or skipped its intermediate state");
        require(cells.at(0).activationTime == 3 && cells.at(1).activationTime == 2, "An unfinished cell counted down its activation delay");
        require((physics.getObjectEnergies().at(0).flags & ENERGY_UNDER_CONSTRUCTION) == 0, "Activation did not update energy eligibility");
        physics.step();
        cells = physics.getCellStates();
        require(cells.at(0).state == BIOLOGY_READY && cells.at(0).activationTime == 3 && cells.at(1).activationTime == 1,
            "Activation delay counted at the wrong state boundary");
        physics.step();
        require(physics.getCellStates().at(0).activationTime == 2 && physics.getCellStates().at(1).activationTime == 0,
            "Ready activation delays did not saturate at zero");
    }

    void activationUsesOnlyTheFirstCellNeighbor()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto data = scene(3);
            link(data, 0, variant == 1 ? std::initializer_list<UInt>{2, 1} : std::initializer_list<UInt>{1, 2});
            link(data, 1, {0});
            link(data, 2, {0});
            data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            data.cells.at(2).state = BIOLOGY_BEING_ACTIVATED;
            if (variant == 2)
            {
                data.properties.at(1).type = FREE_CELL_PARTICLE;
                data.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            require(physics.getCellStates().at(0).state == (variant == 1 ? UInt(BIOLOGY_BEING_ACTIVATED) : UInt(BIOLOGY_UNDER_CONSTRUCTION)),
                "Activation used a later connection or a non-cell neighbor");
        }
    }

    void staticCellsOverrideStateWithoutAgingOrDelayCountdown()
    {
        auto data = scene(1);
        data.particles.at(0).flags = STATIC_PARTICLE;
        data.cells.at(0).state = BIOLOGY_INSTANT_DYING;
        data.cells.at(0).lastUpdate = 255;
        data.cells.at(0).activationTime = 7;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto cell = physics.getCellStates().at(0);
        require(cell.state == BIOLOGY_READY && cell.activationTime == 7 && cell.lastUpdate == 0, "Static state override or byte update counter differs from CUDA");
        require(physics.getObjectEnergies().at(0).age == 0, "A static cell aged");
    }

    void staleHeadInformationTriggersDyingAtTheStrictClockBoundary()
    {
        auto data = scene(1);
        data.cells.at(0).lastUpdate = 199;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getCellStates().at(0).state == BIOLOGY_READY && physics.getCellStates().at(0).lastUpdate == 200,
            "Head timeout was checked after incrementing its counter");
        physics.step();
        require(physics.getCellStates().at(0).state == BIOLOGY_DYING && physics.getCellStates().at(0).lastUpdate == 201,
            "A stale cell did not enter the dying state");
    }

    void longActivationWavesKeepAnUnfinishedHeadAlive()
    {
        auto config = settings();
        config.worldWidth = 512;
        auto data = scene(150);
        for (UInt i = 0; i < 150; ++i)
        {
            if (i == 0)
            {
                link(data, i, {i + 1});
            }
            else if (i == 149)
            {
                link(data, i, {i - 1});
            }
            else
            {
                link(data, i, {i + 1, i - 1});
            }
            data.cells.at(i).state = i == 149 ? BIOLOGY_BEING_ACTIVATED : BIOLOGY_UNDER_CONSTRUCTION;
        }
        data.cells.at(0).flags = BIOLOGY_HEAD_CELL;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step(102);
        auto cells = physics.getCellStates();
        require(cells.at(0).state == BIOLOGY_UNDER_CONSTRUCTION, "An ongoing activation wave abandoned its head");
        for (auto const& cell : cells)
        {
            require(cell.state != BIOLOGY_DYING, "An active construction chain lost its head heartbeat");
        }
        physics.step(100);
        require(physics.getCellStates().at(0).state == BIOLOGY_READY && physics.getCellStates().at(0).lastUpdate == 0,
            "The activation wave did not reach the head");
        near(physics.getCellStates().at(0).frontAngle, 35);
    }

    void abandonedHeadsLoseConfirmationAfterACompleteUpdateInterval()
    {
        auto data = scene(1);
        data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        data.cells.at(0).flags = BIOLOGY_HEAD_CELL;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step(2);
        require(physics.getCellStates().at(0).state == BIOLOGY_UNDER_CONSTRUCTION && physics.getCreatureStates().at(0).hostConfirmed == 0,
            "A construction head lost its initial grace interval");
        physics.step(100);
        require(physics.getCellStates().at(0).state == BIOLOGY_DYING, "An abandoned head retained host confirmation");
    }

    void constructorsConfirmOnlyTheirConnectedOffspringCreature()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto config = settings();
            config.initialTimestep = 100;
            auto data = scene(2);
            data.creatures.push_back({600, 0, 0, 70, 0});
            data.properties.at(1).creatureIdLow = 600;
            data.cells.at(1).creatureIndex = 1;
            data.cells.at(1).state = BIOLOGY_UNDER_CONSTRUCTION;
            data.cells.at(1).flags = BIOLOGY_HEAD_CELL;
            data.cells.at(0).flags = variant == 1 ? 0u : UInt(BIOLOGY_CONSTRUCTOR);
            data.cells.at(0).lastConstructedCellId = variant == 2 ? 999 : 2;
            if (variant != 3)
            {
                link(data, 0, {1});
                link(data, 1, {0});
            }
            MetalPhysics physics(config);
            upload(physics, data);
            physics.step(2);
            require(physics.getCellStates().at(1).state == (variant == 0 ? UInt(BIOLOGY_UNDER_CONSTRUCTION) : UInt(BIOLOGY_DYING)),
                "Constructor confirmation ignored availability, identity, or connectivity");
        }
    }

    void eachActiveCreatureAdvancesItsHeadClockExactlyOnce()
    {
        auto data = scene(1025);
        data.creatures.push_back({600, 17, 1, 0, 0});
        for (UInt i = 0; i < 1025; ++i)
        {
            data.cells.at(i).flags = BIOLOGY_HEAD_CELL;
        }
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step(102);
        auto creatures = physics.getCreatureStates();
        require(creatures.at(0).headUpdateId == 2 && creatures.at(1).headUpdateId == 17, "Creature heartbeat counted cells or advanced an empty creature");
        for (auto const& cell : physics.getCellStates())
        {
            require(cell.headUpdateId == 2 && cell.lastUpdate == 0, "A head missed the periodic creature update");
        }
    }

    void headAnglesUseOrderedReferenceAnglesAndStayWithinTheCreature()
    {
        auto config = settings();
        config.initialTimestep = 2;
        auto data = scene(4);
        data.creatures.at(0).headUpdateId = 6;
        link(data, 0, {1, 2});
        link(data, 1, {3, 0});
        link(data, 2, {0});
        link(data, 3, {1});
        data.connections.at(0).angleFromPrevious = 270;
        data.connections.at(1).angleFromPrevious = 90;
        data.connections.at(2).angleFromPrevious = 240;
        data.connections.at(3).angleFromPrevious = 120;
        data.cells.at(0).flags = BIOLOGY_HEAD_CELL;
        data.cells.at(0).headUpdateId = 5;
        data.cells.at(0).frontAngle = 30;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        auto cells = physics.getCellStates();
        near(cells.at(1).frontAngle, -30);
        near(cells.at(2).frontAngle, 120);
        require(cells.at(1).headUpdateId == 5 && cells.at(3).headUpdateId == 0, "Head information propagated more than one edge");
        physics.step();
        near(physics.getCellStates().at(3).frontAngle, 150);
        data.creatures.push_back({600, 6, 1, 0, 0});
        data.cells.at(2).creatureIndex = 1;
        data.properties.at(2).creatureIdLow = 600;
        MetalPhysics separated(config);
        upload(separated, data);
        separated.step();
        require(separated.getCellStates().at(2).headUpdateId == 0, "Head information crossed creature ownership");
    }

    void headAnglesRetainTheMuscleReferenceGeometry()
    {
        for (UInt mode : {MUSCLE_AUTO_BENDING, MUSCLE_MANUAL_BENDING, MUSCLE_ANGLE_BENDING, MUSCLE_AUTO_CRAWLING, MUSCLE_DIRECT_MOVEMENT})
        {
            for (bool initialized : {false, true})
            {
                for (bool reverse : {false, true})
                {
                    auto config = settings();
                    config.initialTimestep = 2;
                    auto data = scene(3);
                    data.creatures.at(0).headUpdateId = 6;
                    link(data, 0, {1, 2});
                    link(data, 1, {0});
                    link(data, 2, {0});
                    data.connections.at(0).angleFromPrevious = 80;
                    data.connections.at(1).angleFromPrevious = 280;
                    auto head = reverse ? 2u : 0u;
                    data.cells.at(head).headUpdateId = 5;
                    data.cells.at(head).frontAngle = 30;
                    data.cells.at(head).flags = BIOLOGY_HEAD_CELL;
                    std::vector<SignalCellData> signals(3);
                    std::vector<MuscleCellData> muscles(3);
                    signals.at(1).type = SIGNAL_MUSCLE_CELL;
                    muscles.at(1).mode = mode;
                    muscles.at(1).initialValue = initialized ? 120 : BIOLOGY_UNSET_FRONT_ANGLE;
                    MetalPhysics physics(config);
                    physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, data.creatures,
                        {}, {}, signals, {}, {}, {}, muscles);
                    physics.step();
                    auto usesReference = initialized && (mode == MUSCLE_AUTO_BENDING || mode == MUSCLE_MANUAL_BENDING);
                    near(physics.getCellStates().at(reverse ? 0u : 2u).frontAngle,
                        reverse ? (usesReference ? 90.0f : 130.0f) : (usesReference ? -30.0f : -70.0f));
                    near(physics.getMuscleCells().at(1).initialValue, muscles.at(1).initialValue, 0);
                }
            }
        }
    }

    void muscleStateSurvivesGrowthAndRejectsInvalidUploads()
    {
        auto config = settings();
        config.enableEnergyTransformation = true;
        auto data = scene(2);
        std::vector<MuscleCellData> muscles(2);
        muscles.at(0).mode = MUSCLE_MANUAL_CRAWLING;
        muscles.at(0).initialValue = 1.25f;
        muscles.at(0).lastDelta = -0.02f;
        muscles.at(0).lastActualDistance = 1.5f;
        muscles.at(0).lastMovement = {0.125f, -0.25f};
        std::vector<SignalCellData> signals(2);
        signals.at(0).type = SIGNAL_MUSCLE_CELL;
        MetalPhysics physics(config);
        auto uploadMuscles = [&](std::vector<MuscleCellData> const& state)
        {
            physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, data.creatures,
                {}, {}, signals, {}, {}, {}, state);
        };
        uploadMuscles(muscles);
        for (int variant = 0; variant < 9; ++variant)
        {
            auto bad = muscles;
            switch (variant)
            {
            case 0: bad.pop_back(); break;
            case 1: bad.at(0).mode = MUSCLE_MODE_COUNT; break;
            case 2: bad.at(0).forward = 2; break;
            case 3: bad.at(0).maxDeviation = std::numeric_limits<float>::quiet_NaN(); break;
            case 4: bad.at(0).ratio = std::numeric_limits<float>::infinity(); break;
            case 5: bad.at(0).initialValue = std::numeric_limits<float>::quiet_NaN(); break;
            case 6: bad.at(0).lastActualDistance = std::numeric_limits<float>::infinity(); break;
            case 7: bad.at(0).lastDelta = std::numeric_limits<float>::quiet_NaN(); break;
            case 8: bad.at(0).lastMovement.y = std::numeric_limits<float>::infinity(); break;
            }
            bool rejected = false;
            try
            {
                uploadMuscles(bad);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid muscle metadata must be rejected");
            near(physics.getMuscleCells().at(0).initialValue, 1.25f, 0);
        }
        physics.setEnergyParticles(std::array{EnergyParticle{{100, 100}, {}, 100, 3}}, std::array<UInt64, 1>{1000});
        physics.step(3);
        auto result = physics.getMuscleCells();
        require(result.size() == 3 && result.at(0).mode == MUSCLE_MANUAL_CRAWLING, "Object growth lost the muscle state plane");
        near(result.at(0).initialValue, 1.25f, 0);
        near(result.at(0).lastDelta, -0.02f, 0);
        near(result.at(0).lastActualDistance, 1.5f, 0);
        near(result.at(0).lastMovement.x, 0.125f, 0);
        near(result.at(0).lastMovement.y, -0.25f, 0);
        require(result.at(2).initialValue == BIOLOGY_UNSET_FRONT_ANGLE && result.at(2).forward == 1,
            "A converted free cell inherited initialized muscle state");
        near(result.at(2).lastDelta, 0, 0);
        near(result.at(2).lastMovement.x, 0, 0);
    }

    void activationChangesAbsorptionOnlyOnTheFollowingTimestep()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        auto data = scene(2);
        data.particles.at(0).position = {40, 40};
        data.particles.at(1).position = {41, 40};
        data.energies.at(0).energy = 0;
        data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        data.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
        link(data, 0, {1});
        link(data, 1, {0});
        MetalPhysics physics(config);
        upload(physics, data);
        physics.setEnergyParticles(std::array{EnergyParticle{{40.1f, 40.1f}, {}, 10, 0}}, std::array<UInt64, 1>{1000});
        physics.step();
        require(physics.getEnergyParticles().size() == 1 && physics.getCellStates().at(0).state == BIOLOGY_BEING_ACTIVATED,
            "Activation affected absorption before its state was applied");
        physics.step();
        require(physics.getEnergyParticles().empty(), "An activated receiver retained its construction absorption restriction");
        near(physics.getObjectEnergies().at(0).energy, 10);
    }

    void growthAndBatchingPreserveCellAndCreatureState()
    {
        auto config = settings();
        config.enableEnergyTransformation = true;
        auto data = scene(1);
        data.cells.at(0).flags = BIOLOGY_HEAD_CELL;
        data.cells.at(0).activationTime = 20;
        MetalPhysics growing(config);
        MetalPhysics control(config);
        upload(growing, data);
        upload(control, data);
        growing.step(3);
        control.step(3);
        growing.setEnergyParticles(std::array{EnergyParticle{{100, 100}, {}, 100, 3}}, std::array<UInt64, 1>{1000});
        growing.step(10);
        for (int i = 0; i < 10; ++i)
        {
            control.step();
        }
        auto cell = growing.getCellStates().at(0);
        auto original = control.getCellStates().at(0);
        require(cell.state == original.state && cell.activationTime == original.activationTime && cell.headUpdateId == original.headUpdateId
                && cell.lastUpdate == original.lastUpdate && cell.frontAngle == original.frontAngle,
            "Object growth reset existing biological state");
        require(growing.getCreatureStates().at(0).headUpdateId == control.getCreatureStates().at(0).headUpdateId, "Growth changed creature head state");
        require(growing.getCellStates().size() == 2 && growing.getCellStates().at(1).creatureIndex == INVALID_INDEX,
            "A converted free cell inherited a creature state");
    }

    void disabledProcessingAndInvalidMetadataPreserveTheUploadContract()
    {
        auto config = settings();
        config.enableCellStates = false;
        auto data = scene(1);
        data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        data.cells.at(0).activationTime = 7;
        data.cells.at(0).lastUpdate = 9;
        MetalPhysics disabled(config);
        upload(disabled, data);
        disabled.step();
        require(disabled.getCellStates().at(0).state == BIOLOGY_UNDER_CONSTRUCTION && disabled.getCellStates().at(0).lastUpdate == 9,
            "Disabled state processing mutated its state buffer");
        MetalPhysics physics(settings());
        upload(physics, data);
        for (int variant = 0; variant < 6; ++variant)
        {
            auto bad = data;
            if (variant == 0)
            {
                bad.cells.at(0).state = BIOLOGY_STATE_COUNT;
            }
            else if (variant == 1)
            {
                bad.cells.at(0).lastUpdate = 256;
            }
            else if (variant == 2)
            {
                bad.cells.at(0).frontAngle = std::numeric_limits<float>::quiet_NaN();
            }
            else if (variant == 3)
            {
                bad.cells.at(0).creatureIndex = 100;
            }
            else if (variant == 4)
            {
                bad.creatures.push_back(bad.creatures.at(0));
            }
            else
            {
                bad.creatures.at(0).id = 600;
            }
            bool rejected = false;
            try
            {
                upload(physics, bad);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected && physics.getCellStates().at(0).lastUpdate == 9, "Invalid metadata partially replaced a live upload");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"activation state and delay ordering", activationAdvancesOneEdgeAndCountsOnlyReadyDelays},
        {"first-cell-neighbor activation", activationUsesOnlyTheFirstCellNeighbor},
        {"static state override and byte clock", staticCellsOverrideStateWithoutAgingOrDelayCountdown},
        {"stale head timeout", staleHeadInformationTriggersDyingAtTheStrictClockBoundary},
        {"long activation chain", longActivationWavesKeepAnUnfinishedHeadAlive},
        {"abandoned construction head", abandonedHeadsLoseConfirmationAfterACompleteUpdateInterval},
        {"constructor offspring confirmation", constructorsConfirmOnlyTheirConnectedOffspringCreature},
        {"per-creature heartbeat", eachActiveCreatureAdvancesItsHeadClockExactlyOnce},
        {"ordered head angles and ownership", headAnglesUseOrderedReferenceAnglesAndStayWithinTheCreature},
        {"muscle reference angles and complementary spans", headAnglesRetainTheMuscleReferenceGeometry},
        {"muscle state validation and object growth", muscleStateSurvivesGrowthAndRejectsInvalidUploads},
        {"activation and absorption cadence", activationChangesAbsorptionOnlyOnTheFollowingTimestep},
        {"growth and batching preserve biology", growthAndBatchingPreserveCellAndCreatureState},
        {"disabled state and atomic upload validation", disabledProcessingAndInvalidMetadataPreserveTheUploadContract}};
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
    std::cout << passed << '/' << tests.size() << " Metal biology tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
