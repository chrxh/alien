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
        result.enableDetonators = true;
        result.enableCellEvents = true;
        result.maxVelocity = 100;
        result.detonatorRadius.fill(4);
        result.detonatorChainProbability.fill(0);
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<SignalCellData> signals;
        std::vector<NeuralStateData> neural;

        explicit Scene(UInt count)
        {
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + 24 * float(i % 4), 20 + 24 * float(i / 4)}, {}, 0, 0, 0, 0});
                properties.push_back({CELL_PARTICLE, 50000, 0, 0, 0});
                energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
                CellStateData cell;
                cell.creatureIndex = 0;
                cells.push_back(cell);
                signals.emplace_back();
                neural.emplace_back();
            }
        }

        void detonator(UInt index, Int countdown = 0, UInt state = DETONATOR_ACTIVATED)
        {
            signals.at(index).type = SIGNAL_DETONATOR_CELL;
            signals.at(index).detonatorCountdown = countdown;
            signals.at(index).detonatorState = state;
        }

        void type(UInt index, UInt value)
        {
            if (value == CELL_PARTICLE)
            {
                return;
            }
            properties.at(index) = {value, 0, 0, 0, 0};
            cells.at(index) = CellStateData{};
            energies.at(index).energy = 100;
            energies.at(index).usableEnergy = 0;
        }

        void upload(MetalPhysics& physics) const
        {
            auto count = UInt(std::ranges::count(properties, UInt(CELL_PARTICLE), &ParticleProperties::type));
            std::vector<CreatureStateData> creatures{{50000, 0, 1, 0, 0, 7, count}};
            physics.setParticles(particles, {}, properties, energies, cells, creatures, {}, neural, signals);
            physics.setEnergyParticles({}, {}, 100000);
        }
    };

    void manualThresholdsAndFunctionCadence()
    {
        Scene scene(5);
        for (UInt i = 0; i < 5; ++i)
        {
            scene.detonator(i, 2, DETONATOR_READY);
        }
        scene.neural.at(0).activity.signals[0] = 0.1f;
        scene.neural.at(1).activity.signals[0] = -0.1f;
        scene.neural.at(2).activity.signals[0] = std::nextafter(0.1f, 0.0f);
        scene.neural.at(3).activity.signals[0] = -std::nextafter(0.1f, 0.0f);
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto signals = physics.getSignalCells();
        for (UInt i = 0; i < 5; ++i)
        {
            require(signals.at(i).detonatorState == (i < 2 ? DETONATOR_ACTIVATED : DETONATOR_READY), "Manual activation must include both threshold endpoints");
            require(signals.at(i).detonatorCountdown == (i < 2 ? 1 : 2), "Only activated countdowns may advance");
        }
        physics.step(5);
        require(physics.getSignalCells().at(0).detonatorCountdown == 1, "Countdowns must wait for their function slot");
        physics.step(7);
        require(physics.getSignalCells().at(0).detonatorState == DETONATOR_EXPLODED, "A zero countdown must explode on its next function slot");
        auto event = physics.getNeuralStates().at(0);
        require(event.event == CELL_EVENT_DETONATION && event.eventCounter == 30, "Detonation must start a thirty-cycle event");
    }

    void activatedCellsBypassOrdinaryReadiness()
    {
        Scene scene(5);
        for (UInt i = 0; i < 5; ++i)
        {
            scene.detonator(i);
            scene.cells.at(i).activationTime = 100;
        }
        scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        scene.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
        scene.cells.at(2).state = BIOLOGY_DYING;
        scene.particles.at(3).flags = STATIC_PARTICLE;
        scene.signals.at(4).detonatorState = DETONATOR_READY;
        scene.neural.at(4).activity.signals[0] = 1;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto signals = physics.getSignalCells();
        for (UInt i = 0; i < 4; ++i)
        {
            require(signals.at(i).detonatorState == DETONATOR_EXPLODED, "Activated detonators must run despite delay, construction state, or static status");
        }
        require(signals.at(4).detonatorState == DETONATOR_READY, "A delayed ready detonator must still use normal readiness filtering");
    }

    void explosionAcceleratesMatterAndPreservesEnergy()
    {
        Scene scene(7);
        scene.detonator(0);
        scene.particles.at(0).position = {20, 40};
        for (UInt i = 1; i <= 4; ++i)
        {
            scene.type(i, i - 1);
            scene.particles.at(i).position = {i % 2 == 0 ? 18.0f : 22.0f, 40};
        }
        scene.particles.at(5).position = {20, 42};
        scene.particles.at(5).flags = STATIC_PARTICLE;
        scene.particles.at(6).position = {20, 38};
        scene.particles.at(6).flags = DETACHED_PARTICLE;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto particles = physics.getParticles();
        for (UInt i = 1; i <= 4; ++i)
        {
            near(particles.at(i).velocity.x, i % 2 == 0 ? -4.0f : 4.0f);
            near(particles.at(i).velocity.y, 0);
        }
        near(particles.at(0).velocity.x, 0);
        near(particles.at(5).velocity.y, 0);
        near(particles.at(6).velocity.y, 0);
        for (auto const& energy : physics.getObjectEnergies())
        {
            near(energy.energy + energy.usableEnergy, 100);
        }
    }

    void blastRadiusAndNearZeroDirectionUseStrictBoundaries()
    {
        Scene scene(4);
        scene.detonator(0);
        scene.particles.at(0).position = {20, 40};
        scene.particles.at(1).position = {20.001f, 40};
        scene.particles.at(2).position = {24, 40};
        scene.particles.at(3).position = {24.001f, 40};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto particles = physics.getParticles();
        near(particles.at(1).velocity.x, 0);
        near(particles.at(2).velocity.x, 2);
        near(particles.at(3).velocity.x, 0);
    }

    void periodicBlastAndShockUseTheirDifferentCudaRangeRules()
    {
        auto config = settings();
        config.detonatorRadius.fill(1);
        Scene scene(2);
        scene.detonator(0);
        scene.particles.at(0).position = {0.1f, 40};
        scene.particles.at(1).position = {127.9f, 40};
        MetalPhysics blast(config);
        scene.upload(blast);
        blast.step();
        near(blast.getParticles().at(1).velocity.x, 0);
        scene.detonator(0, 0, DETONATOR_EXPLODED);
        scene.neural.at(0).event = CELL_EVENT_DETONATION;
        scene.neural.at(0).eventCounter = 30;
        scene.particles.at(1).position = {126.6f, 40};
        MetalPhysics shock(config);
        scene.upload(shock);
        shock.step();
        near(shock.getParticles().at(1).velocity.x, -1.2f * std::sqrt(1.0f / 1.5f));
    }

    void shockRingsPreserveTangentialMotionAndDoNotSlowFastMatter()
    {
        Scene scene(6);
        scene.detonator(0, 0, DETONATOR_EXPLODED);
        scene.neural.at(0).event = CELL_EVENT_DETONATION;
        scene.neural.at(0).eventCounter = 30;
        scene.particles.at(0).position = {20, 40};
        scene.particles.at(1).position = {24, 40};
        scene.particles.at(2).position = {27.5f, 40};
        scene.particles.at(3).position = {27.501f, 40};
        scene.particles.at(4).position = {25, 40};
        scene.particles.at(4).velocity = {2, 0};
        scene.particles.at(5).position = {15, 40};
        scene.particles.at(5).velocity = {2, 3};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto particles = physics.getParticles();
        near(particles.at(1).velocity.x, 0);
        near(particles.at(2).velocity.x, 1.2f * std::sqrt(4.0f / 7.5f));
        near(particles.at(3).velocity.x, 0);
        near(particles.at(4).velocity.x, 2);
        auto delta = Float2{particles.at(5).position.x - 20, particles.at(5).position.y - 40};
        auto distance = std::hypot(delta.x, delta.y);
        auto direction = Float2{delta.x / distance, delta.y / distance};
        auto radial = particles.at(5).velocity.x * direction.x + particles.at(5).velocity.y * direction.y;
        auto tangential = -particles.at(5).velocity.x * direction.y + particles.at(5).velocity.y * direction.x;
        near(radial, 1.2f * std::sqrt(4.0f / distance));
        near(tangential, -2 * direction.y + 3 * direction.x);
    }

    void chainsActivateOnlyEligibleNonstaticDetonators()
    {
        auto config = settings();
        config.detonatorChainProbability.fill(1);
        Scene scene(4);
        for (UInt i = 0; i < 4; ++i)
        {
            scene.detonator(i, 60, DETONATOR_READY);
            scene.particles.at(i).position = {20 + float(i), 40};
        }
        scene.detonator(0);
        scene.cells.at(1).state = BIOLOGY_UNDER_CONSTRUCTION;
        scene.cells.at(1).activationTime = 100;
        scene.particles.at(2).flags = STATIC_PARTICLE;
        scene.detonator(3, 0, DETONATOR_EXPLODED);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        auto signals = physics.getSignalCells();
        require(signals.at(1).detonatorState == DETONATOR_ACTIVATED && signals.at(1).detonatorCountdown == 1,
            "Chain reactions must activate unfinished cells and reset their countdown");
        require(signals.at(2).detonatorState == DETONATOR_READY && signals.at(3).detonatorState == DETONATOR_EXPLODED,
            "Static and exploded targets must not reactivate");
        physics.step(12);
        require(physics.getSignalCells().at(1).detonatorState == DETONATOR_EXPLODED, "A chain-activated unfinished cell must continue its countdown");
    }

    void denseGridTraversalKeepsTheCudaTenRecordLimit()
    {
        Scene scene(25);
        scene.detonator(0);
        scene.particles.at(0).position = {20, 40};
        for (UInt i = 1; i < 25; ++i)
        {
            scene.type(i, FLUID_PARTICLE);
            scene.particles.at(i).position = {22, 40};
        }
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto particles = physics.getParticles();
        auto affected = std::ranges::count_if(particles, [](auto const& particle) { return particle.velocity.x != 0; });
        require(affected == 10, "A dense grid cell must expose at most ten records to a detonator query");
    }

    void removalAndBirthGrowthPreserveDetonatorState()
    {
        auto config = settings();
        config.enableVoids = true;
        Scene scene(3);
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.particles.at(0).position = {100, 100};
        scene.detonator(1, 1);
        scene.particles.at(1).position = {20, 40};
        scene.particles.at(2).position = {22, 40};
        MetalPhysics removal(config);
        scene.upload(removal);
        removal.step(7);
        require(removal.getObjectIds() == std::vector<UInt64>{2, 3}, "Leading-row removal must preserve live detonator identities");
        require(removal.getSignalCells().at(0).detonatorState == DETONATOR_EXPLODED, "Compaction must preserve countdown state");
        near(removal.getParticles().at(1).velocity.x, 4);
        config.enableVoids = false;
        config.enableEnergyTransformation = true;
        config.particleSplitEnergy.fill(100);
        Scene single(1);
        single.detonator(0, 2);
        single.particles.at(0).position = {20, 40};
        MetalPhysics growth(config);
        single.upload(growth);
        std::array<EnergyParticle, 1> photons{{EnergyParticle{{22, 40}, {}, 100, 0}}};
        std::array<UInt64, 1> photonIds{100001};
        growth.setEnergyParticles(photons, photonIds, 100002);
        growth.step(13);
        require(growth.getParticles().size() == 2, "The transformation must grow the object buffers");
        require(growth.getSignalCells().at(0).detonatorState == DETONATOR_EXPLODED, "Resizing must preserve detonator state");
        near(growth.getParticles().at(1).velocity.x, 4);
    }

    void negativeCountdownsAndInvalidSettingsAreHandled()
    {
        Scene scene(3);
        scene.detonator(0, -1);
        scene.detonator(1, -2);
        scene.detonator(2, std::numeric_limits<Int>::min());
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto signals = physics.getSignalCells();
        require(signals.at(0).detonatorState == DETONATOR_EXPLODED && signals.at(1).detonatorCountdown == -2
            && signals.at(2).detonatorCountdown == std::numeric_limits<Int>::min(), "Negative countdown boundaries must not wrap or advance");
        scene.signals.at(0).detonatorState = 3;
        bool rejected = false;
        try
        {
            scene.upload(physics);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected && physics.getSignalCells().at(0).detonatorState == DETONATOR_EXPLODED, "Invalid state uploads must leave the previous scene intact");
        for (UInt variant = 0; variant < 4; ++variant)
        {
            auto config = settings();
            if (variant == 0)
            {
                config.detonatorRadius.at(0) = -1;
            }
            if (variant == 1)
            {
                config.detonatorRadius.at(0) = std::numeric_limits<float>::infinity();
            }
            if (variant == 2)
            {
                config.detonatorChainProbability.at(0) = 1.1f;
            }
            if (variant == 3)
            {
                config.detonatorChainProbability.at(0) = std::numeric_limits<float>::quiet_NaN();
            }
            rejected = false;
            try
            {
                MetalPhysics invalid(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid radius and probability settings must be rejected");
        }
    }

    void queriesKeepThePreMotionGridAndReadLivePositions()
    {
        Scene scene(3);
        scene.detonator(0);
        scene.particles.at(0).position = {20, 40};
        scene.particles.at(1).position = {25.1f, 40};
        scene.particles.at(1).velocity = {-20, 0};
        scene.particles.at(2).position = {21.1f, 40};
        scene.particles.at(2).velocity = {50, 0};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto particles = physics.getParticles();
        near(particles.at(1).position.x, 23.1f);
        near(particles.at(1).velocity.x, -20);
        near(particles.at(2).velocity.x, 50);
    }

    void probabilisticChainsAndBatchedExecutionKeepPersistentStreams()
    {
        auto config = settings();
        config.worldWidth = 1024;
        config.worldHeight = 1024;
        config.detonatorRadius.fill(3);
        config.detonatorChainProbability.fill(0.5f);
        Scene scene(512);
        for (UInt i = 0; i < 256; ++i)
        {
            auto position = Float2{8 + 64 * float(i % 16), 8 + 64 * float(i / 16)};
            scene.particles.at(2 * i).position = position;
            scene.particles.at(2 * i + 1).position = {position.x + 2, position.y};
            scene.detonator(2 * i);
            scene.detonator(2 * i + 1, 60, DETONATOR_READY);
            scene.cells.at(2 * i + 1).state = BIOLOGY_UNDER_CONSTRUCTION;
        }
        MetalPhysics whole(config);
        MetalPhysics chunks(config);
        scene.upload(whole);
        scene.upload(chunks);
        chunks.step();
        auto states = chunks.getSignalCells();
        UInt triggered = 0;
        for (UInt i = 0; i < 256; ++i)
        {
            triggered += states.at(2 * i + 1).detonatorState == DETONATOR_ACTIVATED ? 1u : 0u;
        }
        require(triggered >= 88 && triggered <= 168, "Independent half-probability chain reactions must follow their binomial distribution");
        chunks.step(6);
        chunks.step(6);
        whole.step(13);
        auto first = whole.getSignalCells();
        auto second = chunks.getSignalCells();
        auto firstParticles = whole.getParticles();
        auto secondParticles = chunks.getParticles();
        for (UInt i = 0; i < 512; ++i)
        {
            require(first.at(i).detonatorState == second.at(i).detonatorState
                && first.at(i).detonatorCountdown == second.at(i).detonatorCountdown, "Step batching must preserve chain decisions and countdowns");
            near(firstParticles.at(i).position.x, secondParticles.at(i).position.x);
            near(firstParticles.at(i).velocity.x, secondParticles.at(i).velocity.x);
        }
    }

    void overlappingBlastsAccumulateEveryImpulse()
    {
        auto config = settings();
        config.worldWidth = 512;
        config.worldHeight = 512;
        config.detonatorRadius.fill(3);
        Scene scene(640);
        for (UInt group = 0; group < 128; ++group)
        {
            auto center = Float2{12 + 24 * float(group % 16), 12 + 24 * float(group / 16)};
            for (UInt source = 0; source < 4; ++source)
            {
                auto index = 5 * group + source;
                scene.detonator(index);
                scene.particles.at(index).position = {center.x + (source % 2 == 0 ? -2 : 2), center.y + (source < 2 ? -2 : 2)};
            }
            scene.type(5 * group + 4, FREE_CELL_PARTICLE);
            scene.particles.at(5 * group + 4).position = center;
        }
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        for (auto const& particle : physics.getParticles())
        {
            near(particle.velocity.x, 0);
            near(particle.velocity.y, 0);
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"manual thresholds and cadence", manualThresholdsAndFunctionCadence},
        {"activated readiness bypass", activatedCellsBypassOrdinaryReadiness},
        {"matter impulse and energy", explosionAcceleratesMatterAndPreservesEnergy},
        {"radius and near-zero boundaries", blastRadiusAndNearZeroDirectionUseStrictBoundaries},
        {"periodic blast and shock", periodicBlastAndShockUseTheirDifferentCudaRangeRules},
        {"shock ring and radial flow", shockRingsPreserveTangentialMotionAndDoNotSlowFastMatter},
        {"chain reaction eligibility", chainsActivateOnlyEligibleNonstaticDetonators},
        {"dense grid record limit", denseGridTraversalKeepsTheCudaTenRecordLimit},
        {"compaction and buffer growth", removalAndBirthGrowthPreserveDetonatorState},
        {"pre-motion grid and live positions", queriesKeepThePreMotionGridAndReadLivePositions},
        {"probabilistic chains and batching", probabilisticChainsAndBatchedExecutionKeepPersistentStreams},
        {"overlapping blast accumulation", overlappingBlastsAccumulateEveryImpulse},
        {"negative countdowns and validation", negativeCountdownsAndInvalidSettingsAreHandled}};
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
    std::cout << passed << '/' << tests.size() << " Metal detonator tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
