#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalRandom.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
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
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        {
            throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
        }
    }

    PhysicsSettings settingsWithBreaking(float limit)
    {
        PhysicsSettings settings;
        settings.enableBondBreaking = true;
        settings.maxBindingDistance.fill(limit);
        return settings;
    }

    std::vector<Particle> pairParticles(float distance = 2)
    {
        return {Particle{{10, 10}, {}, 0, 0, 0, 1}, Particle{{10 + distance, 10}, {}, 0, 0, 1, 1}};
    }

    std::vector<Connection> pairConnections()
    {
        return {Connection{1, 1, 360}, Connection{0, 1, 360}};
    }

    void verifyIncomingIndex(MetalPhysics const& physics)
    {
        auto particles = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        auto analysis = physics.analyzeConnections();
        require(analysis.incomingRanges.size() == particles.size(), "Incoming range count differs from the particle count");
        using Entry = std::pair<UInt, UInt>;
        std::vector<std::vector<Entry>> expected(particles.size());
        std::size_t total = 0;
        for (auto const& particle : particles)
        {
            for (UInt j = 0; j < particle.connectionCount; ++j)
            {
                auto current = particle.connectionStart + j;
                auto next = particle.connectionStart + (j + 1) % particle.connectionCount;
                expected.at(connections.at(current).particleIndex).emplace_back(current, next);
                ++total;
            }
        }
        require(analysis.incoming.size() == total, "Incoming index has stale or missing edges");
        UInt offset = 0;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto const& range = analysis.incomingRanges.at(i);
            require(range.start == offset, "Incoming ranges are not an exclusive prefix sum");
            require(range.count == expected.at(i).size(), "Incoming degree differs from the graph");
            std::vector<Entry> actual;
            for (UInt j = 0; j < range.count; ++j)
            {
                auto const& entry = analysis.incoming.at(range.start + j);
                actual.emplace_back(entry.current, entry.next);
            }
            std::ranges::sort(actual);
            std::ranges::sort(expected.at(i));
            require(actual == expected.at(i), "Incoming index refers to the wrong connection or cyclic successor");
            offset += range.count;
        }
    }

    void tearsBothDirectionsAndKeepsCurrentStepForces()
    {
        auto settings = settingsWithBreaking(1.5f);
        auto particles = pairParticles();
        particles.at(0).stiffness = 1;
        particles.at(1).stiffness = 1;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        physics.step();
        auto result = physics.getParticles();
        require(result.at(0).connectionCount == 0 && result.at(1).connectionCount == 0, "Overstretched pair was not removed in both directions");
        require(result.at(0).velocity.x > 0, "Connections were deleted before the current Verlet step finished");
        near(result.at(0).velocity.x + result.at(1).velocity.x, 0);
        auto previousVelocity = result.at(0).velocity.x;
        physics.step();
        near(physics.getParticles().at(0).velocity.x, previousVelocity);
        verifyIncomingIndex(physics);
    }

    void detectsStretchAfterPositionUpdate()
    {
        auto settings = settingsWithBreaking(1.5f);
        auto particles = pairParticles(1.4f);
        particles.at(0).velocity.x = -1;
        particles.at(1).velocity.x = 1;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 0, "Stretch was tested before positions advanced");
    }

    void thresholdIsStrictAndUsesTheSmallerColorLimit()
    {
        auto settings = settingsWithBreaking(10);
        settings.maxBindingDistance.at(2) = 1.5f;
        settings.maxBindingDistance.at(7) = 2;
        std::array props{ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 2}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 7}};
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles(1.5f), pairConnections(), props);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1, "A bond exactly at its limit was removed");
        physics.setParticles(pairParticles(1.75f), pairConnections(), props);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 0 && physics.getParticles().at(1).connectionCount == 0,
            "Bond breaking failed to use the smaller endpoint color threshold");
    }

    void periodicBondsUseShortestDistance()
    {
        auto settings = settingsWithBreaking(1.1f);
        auto particles = pairParticles();
        particles.at(0).position = {127.5f, 10};
        particles.at(1).position = {0.5f, 10};
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1, "A short periodic bond was measured across the full world");
        verifyIncomingIndex(physics);
    }

    void staticBondsCanBreak()
    {
        auto settings = settingsWithBreaking(1);
        auto particles = pairParticles();
        particles.at(0).flags = STATIC_PARTICLE;
        particles.at(1).flags = STATIC_PARTICLE;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 0 && physics.getParticles().at(1).connectionCount == 0,
            "Static particle bonds were exempted from breaking");
    }

    void deletionMergesAnglesAndRebuildsAngularMetadata()
    {
        auto settings = settingsWithBreaking(2);
        settings.initialTimestep = 2;
        std::vector particles{
            Particle{{10, 10}, {}, 1, 0, 0, 4},
            Particle{{11, 10}, {}, 0, 0, 4, 1},
            Particle{{10, 14}, {}, 0, 0, 5, 1},
            Particle{{10, 11}, {}, 0, 0, 6, 1},
            Particle{{6, 10}, {}, 0, 0, 7, 1}};
        std::vector connections{
            Connection{1, 1, 36}, Connection{2, 4, 72}, Connection{3, 1, 108}, Connection{4, 4, 144},
            Connection{0, 1, 360}, Connection{0, 4, 360}, Connection{0, 1, 360}, Connection{0, 4, 360}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        auto state = physics.getParticles();
        auto graph = physics.getConnectionStorage();
        require(state.at(0).connectionCount == 2, "Surviving connections were not compacted");
        require(graph.at(0).particleIndex == 1 && graph.at(1).particleIndex == 3, "Compaction changed surviving connection order");
        near(graph.at(0).angleFromPrevious, 180);
        near(graph.at(1).angleFromPrevious, 180);
        verifyIncomingIndex(physics);

        settings.initialTimestep = physics.getTimestep();
        MetalPhysics reference(settings);
        reference.setParticles(state, graph);
        auto actual = physics.getVerletAccelerations();
        auto expected = reference.getVerletAccelerations();
        require(std::abs(expected.at(0).x) > 0.01f, "Angular metadata fixture has no measurable angular force");
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            near(actual.at(i).x, expected.at(i).x);
            near(actual.at(i).y, expected.at(i).y);
        }
    }

    void removedBondsDoNotReceiveLaterInnerFriction()
    {
        auto settings = settingsWithBreaking(0.5f);
        settings.initialTimestep = 1;
        settings.innerFriction = 0.5f;
        settings.timestepSize = 0.01f;
        auto particles = pairParticles();
        particles.at(0).velocity.x = 1;
        particles.at(1).velocity.x = -1;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        physics.step(3);
        near(physics.getParticles().at(0).velocity.x, 1);
        near(physics.getParticles().at(1).velocity.x, -1);
        verifyIncomingIndex(physics);
    }

    void prefixScanHandlesGraphSize(UInt count)
    {
        auto settings = settingsWithBreaking(1.1f);
        settings.worldWidth = 1024;
        settings.worldHeight = 1024;
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        particles.reserve(count);
        connections.reserve(std::size_t(count) * 2);
        for (UInt i = 0; i < count; ++i)
        {
            auto start = UInt(connections.size());
            if (i > 0)
            {
                connections.push_back({i - 1, 1, i + 1 == count ? 360.0f : 180.0f});
            }
            if (i + 1 < count)
            {
                connections.push_back({i + 1, 1, i == 0 ? 360.0f : 180.0f});
            }
            particles.push_back({
                {float(i % 1024) + (i % 2 == 0 ? 0.25f : 0.5f), float(i / 1024) + 0.25f},
                {}, 0, 0, start, UInt(connections.size()) - start});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        verifyIncomingIndex(physics);
        require(physics.analyzeConnections().incoming.size() < connections.size(), "Prefix scan fixture did not remove any bonds");
        physics.step(2);
        verifyIncomingIndex(physics);
    }

    void prefixScanHandlesHighIncomingDegree()
    {
        auto settings = settingsWithBreaking(1.5f);
        std::vector particles(1025, Particle{{9, 8}, {}, 0, 0, 0, 1});
        std::vector connections(1024, Connection{0, 1, 360});
        particles.at(0) = Particle{{8, 8}, {}, 0, 0, 0, 0};
        for (UInt i = 1; i < particles.size(); ++i)
        {
            particles.at(i).connectionStart = i - 1;
        }
        particles.back().position = {12, 8};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        verifyIncomingIndex(physics);
        require(physics.analyzeConnections().incomingRanges.at(0).count == 1023, "Incoming degree was truncated");
    }

    void disabledBreakingAndUnusedCapacityRemainValid()
    {
        auto settings = settingsWithBreaking(0.1f);
        settings.enableBondBreaking = false;
        auto connections = pairConnections();
        connections.push_back({0, 100, 0});
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles(), connections);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1, "Disabled bond breaking changed the graph");
        require(physics.analyzeConnections().incoming.size() == 2, "Unused capacity was treated as a live connection");
        verifyIncomingIndex(physics);
    }

    void mergedAnglesCanBeUploadedDespiteRoundoff()
    {
        auto settings = settingsWithBreaking(2);
        std::array particles{
            Particle{{10, 10}, {}, 0, 0, 0, 2},
            Particle{{11, 10}, {}, 0, 0, 2, 0},
            Particle{{14, 10}, {}, 0, 0, 2, 0}};
        std::array connections{Connection{1, 1, 180.00006f}, Connection{2, 4, 180}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        auto state = physics.getParticles();
        auto graph = physics.getConnectionStorage();
        require(state.at(0).connectionCount == 1, "Roundoff fixture did not delete a connection");
        require(graph.at(0).angleFromPrevious > 360 && graph.at(0).angleFromPrevious < 360.001f,
            "Roundoff fixture did not exercise an angle just above 360 degrees");
        physics.setParticles(state, graph);
        verifyIncomingIndex(physics);
    }

    void duplicateTargetsAndInvalidColorsAreRejected()
    {
        MetalPhysics physics(settingsWithBreaking(1));
        auto particles = pairParticles();
        particles.at(0).connectionCount = 2;
        particles.at(1).connectionCount = 0;
        std::array connections{Connection{1, 1, 180}, Connection{1, 1, 180}};
        bool rejected = false;
        try
        {
            physics.setParticles(particles, connections);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Duplicate target edges were accepted");
        particles = pairParticles();
        std::array properties{ParticleProperties{SOLID_PARTICLE, 0, 0, 0, COLOR_COUNT}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0}};
        rejected = false;
        try
        {
            physics.setParticles(particles, pairConnections(), properties);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Out-of-range color could index the binding distance array");
        require(physics.getParticles().empty(), "Rejected graph upload changed simulation state");
    }
    PhysicsSettings forceDecaySettings()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.enableForceDecay = true;
        settings.forceDecayProbability = 1;
        settings.maxForce.fill(0);
        settings.pressureStrength = 0;
        settings.viscosityStrength = 0;
        settings.minObjectDistance = 0;
        settings.maxVelocity = 100;
        return settings;
    }

    std::vector<Particle> collisionParticles()
    {
        return {
            Particle{{10.5f, 10}, {-1, 0}, 0, 0, 0, 1},
            Particle{{11.5f, 10}, {}, 0, 0, 1, 1},
            Particle{{10, 10}, {}, 0, STATIC_PARTICLE, 2, 0}};
    }

    void randomGeneratorMatchesPublishedVector()
    {
        auto random = makeRandom(42, 54);
        std::array<UInt, 6> expected{0xa15c02b7u, 0x7b47f409u, 0xba1d3330u, 0x83d2f293u, 0xbfa4784bu, 0xcbed606eu};
        for (auto value : expected)
        {
            require(nextRandom(random) == value, "PCG32 disagrees with the published reference vector");
        }
    }

    void forceDecayIsDeferredUntilTheTimestepEnds()
    {
        auto settings = forceDecaySettings();
        auto particles = collisionParticles();
        particles.at(0).stiffness = 1;
        particles.at(1).stiffness = 1;
        particles.at(1).position.x = 12.5f;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        auto controlSettings = settings;
        controlSettings.enableForceDecay = false;
        MetalPhysics control(controlSettings);
        control.setParticles(particles, pairConnections());
        physics.step();
        control.step();
        auto actual = physics.getParticles();
        auto expected = control.getParticles();
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            near(actual.at(i).position.x, expected.at(i).position.x);
            near(actual.at(i).velocity.x, expected.at(i).velocity.x);
        }
        require(actual.at(0).connectionCount == 0 && actual.at(1).connectionCount == 0, "Force decay failed to remove both bond directions");
        require(expected.at(0).connectionCount == 1, "Disabled force decay removed a bond");
        auto flags = physics.getForceDecayFlags();
        require(flags == std::vector<UInt>{1, 0, 0}, "The wrong force-decay endpoint was selected");
        verifyIncomingIndex(physics);
    }

    void forceThresholdIsStrictAndColorDependent()
    {
        auto settings = forceDecaySettings();
        settings.maxForce.fill(4);
        settings.maxAcceleration = 0;
        MetalPhysics exact(settings);
        exact.setParticles(collisionParticles(), pairConnections());
        exact.step();
        require(exact.getParticles().at(0).connectionCount == 1, "A raw force exactly at the limit caused decay");
        settings.maxForce.at(3) = 3.9f;
        std::array properties{
            ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 3},
            ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0},
            ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0}};
        MetalPhysics colored(settings);
        colored.setParticles(collisionParticles(), pairConnections(), properties);
        colored.step();
        require(colored.getParticles().at(0).connectionCount == 0, "Color threshold or raw force was ignored when acceleration was clamped to zero");
    }

    void layerForceLimitsBlendBeforeDecay()
    {
        auto settings = forceDecaySettings();
        settings.maxForce.fill(8);
        LayerSettings layer;
        layer.position = {10.5f, 10};
        layer.maxForceEnabled = true;
        layer.maxForce.fill(0);
        layer.opacity = 0.5f;
        settings.layers = {layer};
        MetalPhysics exact(settings);
        exact.setParticles(collisionParticles(), pairConnections());
        exact.step();
        require(exact.getParticles().at(0).connectionCount == 1, "Layer opacity was not blended into the force threshold");
        settings.layers.at(0).opacity = 1;
        settings.layers.at(0).position = {127.5f, 10};
        settings.layers.at(0).coreRadius = 12;
        MetalPhysics periodic(settings);
        periodic.setParticles(collisionParticles(), pairConnections());
        periodic.step();
        require(periodic.getParticles().at(0).connectionCount == 0, "A periodic maximum-force layer failed to cause decay");
        settings.layers.at(0).maxForceEnabled = false;
        MetalPhysics disabled(settings);
        disabled.setParticles(collisionParticles(), pairConnections());
        disabled.step();
        require(disabled.getParticles().at(0).connectionCount == 1, "A disabled maximum-force layer changed the threshold");
    }

    void forceFieldsDoNotTriggerRawForceDecay()
    {
        auto settings = forceDecaySettings();
        LayerSettings layer;
        layer.forceFieldEnabled = true;
        layer.forceField = LINEAR_FORCE_FIELD;
        layer.forceAngle = 90;
        layer.forceStrength = 10;
        settings.layers = {layer};
        MetalPhysics physics(settings);
        auto particles = pairParticles(1);
        physics.setParticles(particles, pairConnections());
        physics.step();
        require(physics.getForceDecayFlags() == std::vector<UInt>{0, 0}, "Velocity from a force field was counted as raw SPH force");
        require(physics.getParticles().at(0).connectionCount == 1, "A pure force field caused bond decay");
    }

    void zeroProbabilityAndStaticEndpointsDoNotDecay()
    {
        auto settings = forceDecaySettings();
        settings.forceDecayProbability = 0;
        MetalPhysics zero(settings);
        zero.setParticles(collisionParticles(), pairConnections());
        zero.step(3);
        require(zero.getParticles().at(0).connectionCount == 1, "Zero-probability force decay deleted a bond");
        settings.forceDecayProbability = 1;
        auto particles = collisionParticles();
        particles.at(0).flags = STATIC_PARTICLE;
        MetalPhysics fixed(settings);
        fixed.setParticles(particles, pairConnections());
        fixed.step();
        require(fixed.getForceDecayFlags() == std::vector<UInt>{0, 0, 0}, "Static objects were eligible for force decay");
    }

    struct DecayCohort
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
    };

    DecayCohort decayCohort(UInt groups)
    {
        DecayCohort result;
        for (UInt i = 0; i < groups; ++i)
        {
            auto x = 4.0f * float(i % 64) + 1;
            auto y = 4.0f * float(i / 64) + 1;
            result.particles.push_back({{x + 0.5f, y}, {-1, 0}, 0, 0, 2 * i, 1});
            result.particles.push_back({{x + 1.5f, y}, {}, 0, 0, 2 * i + 1, 1});
            result.particles.push_back({{x, y}, {}, 0, STATIC_PARTICLE, 2 * i + 2, 0});
            result.connections.push_back({3 * i + 1, 1, 360});
            result.connections.push_back({3 * i, 1, 360});
        }
        return result;
    }

    void forceDecayRateMatchesTheConfiguredProbability()
    {
        auto settings = forceDecaySettings();
        settings.worldWidth = 256;
        settings.worldHeight = 256;
        settings.forceDecayProbability = 0.2f;
        auto cohort = decayCohort(4096);
        MetalPhysics physics(settings);
        physics.setParticles(cohort.particles, cohort.connections);
        physics.step();
        auto flags = physics.getForceDecayFlags();
        auto particles = physics.getParticles();
        UInt decays = 0;
        for (UInt i = 0; i < 4096; ++i)
        {
            decays += flags.at(3 * i);
            require(flags.at(3 * i + 1) == 0 && flags.at(3 * i + 2) == 0, "An unforced or static cohort object decayed");
            require(particles.at(3 * i).connectionCount == 1 - flags.at(3 * i)
                && particles.at(3 * i + 1).connectionCount == 1 - flags.at(3 * i), "Cohort decay failed to remove reciprocal edges");
        }
        auto rate = float(decays) / 4096;
        require(rate > 0.18f && rate < 0.22f, "Force-decay frequency differs from the configured 20 percent probability");
        verifyIncomingIndex(physics);
    }

    void seededDecayReplaysAcrossStepBatches()
    {
        auto settings = forceDecaySettings();
        settings.forceDecayProbability = 0.2f;
        auto cohort = decayCohort(256);
        settings.worldWidth = 256;
        MetalPhysics batched(settings);
        MetalPhysics individual(settings);
        batched.setParticles(cohort.particles, cohort.connections);
        individual.setParticles(cohort.particles, cohort.connections);
        batched.step(3);
        individual.step();
        individual.step(2);
        auto expected = batched.getParticles();
        auto actual = individual.getParticles();
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            require(actual.at(i).connectionCount == expected.at(i).connectionCount, "Seeded decay depends on step batching");
            near(actual.at(i).velocity.x, expected.at(i).velocity.x);
        }
        require(batched.getForceDecayFlags() == individual.getForceDecayFlags(), "Seeded event flags differ after replay");
        settings.randomSeed = 123;
        MetalPhysics different(settings);
        different.setParticles(cohort.particles, cohort.connections);
        different.step(3);
        require(different.getForceDecayFlags() != batched.getForceDecayFlags(), "Changing the seed did not change the random stream");
    }

    void forceDecayRejectsInvalidSettings()
    {
        std::vector<std::function<void(PhysicsSettings&)>> changes{
            [](auto& settings) { settings.forceDecayProbability = -1; },
            [](auto& settings) { settings.forceDecayProbability = 1.1f; },
            [](auto& settings) { settings.maxForce.at(0) = -1; },
            [](auto& settings) { settings.maxForce.at(3) = std::numeric_limits<float>::quiet_NaN(); },
            [](auto& settings) { settings.layers.resize(1); settings.layers.at(0).maxForce.at(0) = -1; }};
        for (auto const& change : changes)
        {
            auto settings = forceDecaySettings();
            change(settings);
            bool rejected = false;
            try
            {
                MetalPhysics physics(settings);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid force-decay settings were accepted");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"deferred pair deletion", tearsBothDirectionsAndKeepsCurrentStepForces},
        {"post-position stretch detection", detectsStretchAfterPositionUpdate},
        {"color binding limits", thresholdIsStrictAndUsesTheSmallerColorLimit},
        {"periodic bond length", periodicBondsUseShortestDistance},
        {"static bond deletion", staticBondsCanBreak},
        {"angle merge and reverse index", deletionMergesAnglesAndRebuildsAngularMetadata},
        {"friction after deletion", removedBondsDoNotReceiveLaterInnerFriction},
        {"partial prefix block", [] { prefixScanHandlesGraphSize(513); }},
        {"recursive prefix blocks", [] { prefixScanHandlesGraphSize(262657); }},
        {"high incoming degree", prefixScanHandlesHighIncomingDegree},
        {"disabled breaking and unused capacity", disabledBreakingAndUnusedCapacityRemainValid},
        {"merged angle roundoff", mergedAnglesCanBeUploadedDespiteRoundoff},
        {"graph input validation", duplicateTargetsAndInvalidColorsAreRejected},
        {"published random vector", randomGeneratorMatchesPublishedVector},
        {"deferred force decay", forceDecayIsDeferredUntilTheTimestepEnds},
        {"strict force and color limits", forceThresholdIsStrictAndColorDependent},
        {"layer force limits", layerForceLimitsBlendBeforeDecay},
        {"force fields and raw decay force", forceFieldsDoNotTriggerRawForceDecay},
        {"zero probability and static decay", zeroProbabilityAndStaticEndpointsDoNotDecay},
        {"force decay distribution", forceDecayRateMatchesTheConfiguredProbability},
        {"seeded decay replay", seededDecayReplaysAcrossStepBatches},
        {"invalid force decay settings", forceDecayRejectsInvalidSettings}};
    int failures = 0;
    for (auto const& [name, test] : tests)
    {
        try
        {
            test();
            std::cout << "PASS: " << name << '\n';
        }
        catch (std::exception const& error)
        {
            ++failures;
            std::cerr << "FAIL: " << name << ": " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal graph tests passed\n";
    return failures == 0 ? 0 : 1;
}
