#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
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

    PhysicsSettings fusionSettings()
    {
        PhysicsSettings settings;
        settings.enableFusion = true;
        settings.enableFluidForces = true;
        settings.pressureStrength = 0;
        settings.viscosityStrength = 0;
        settings.minObjectDistance = 0;
        settings.maxVelocity = 100;
        return settings;
    }

    std::vector<Particle> pairParticles()
    {
        return {Particle{{10, 10}, {0.1f, 0}, 0, STICKY_PARTICLE, 0, 0}, Particle{{11, 10}, {-0.1f, 0}, 0, 0, 0, 0}};
    }

    void verifyGraph(MetalPhysics const& physics, bool reciprocal = true)
    {
        auto particles = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        auto incoming = physics.analyzeConnections();
        std::vector<bool> seen(connections.size());
        UInt total = 0;
        UInt incomingTotal = 0;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto const& particle = particles.at(i);
            require(particle.connectionStart == i * CONNECTION_LIMIT && particle.connectionCount <= CONNECTION_LIMIT, "Growing connection capacity was exceeded");
            float angle = 0;
            std::vector<UInt> targets;
            for (UInt j = 0; j < particle.connectionCount; ++j)
            {
                auto const& connection = connections.at(particle.connectionStart + j);
                require(connection.particleIndex < particles.size(), "Fusion produced an invalid target");
                require(std::ranges::find(targets, connection.particleIndex) == targets.end(), "Fusion produced duplicate targets");
                require(std::isfinite(connection.distance) && connection.distance >= 0 && std::isfinite(connection.angleFromPrevious)
                    && connection.angleFromPrevious >= 0, "Fusion produced an invalid bond");
                targets.push_back(connection.particleIndex);
                angle += connection.angleFromPrevious;
                if (reciprocal)
                {
                    auto const& other = particles.at(connection.particleIndex);
                    bool reverse = false;
                    for (UInt k = 0; k < other.connectionCount; ++k)
                    {
                        reverse = reverse || connections.at(other.connectionStart + k).particleIndex == i;
                    }
                    require(reverse, "Fusion produced a one-way bond");
                }
            }
            if (particle.connectionCount != 0)
            {
                near(angle, 360, 1.0e-3f);
            }
            total += particle.connectionCount;
            auto const& range = incoming.incomingRanges.at(i);
            require(range.start == incomingTotal, "Incoming ranges are not an exclusive prefix sum");
            for (UInt j = 0; j < range.count; ++j)
            {
                auto const& entry = incoming.incoming.at(range.start + j);
                require(entry.current < connections.size() && !seen.at(entry.current), "Incoming index duplicated an edge");
                seen.at(entry.current) = true;
                auto owner = entry.current / CONNECTION_LIMIT;
                auto const& source = particles.at(owner);
                auto slot = entry.current - source.connectionStart;
                require(slot < source.connectionCount && connections.at(entry.current).particleIndex == i, "Incoming index has a stale target");
                require(entry.next == source.connectionStart + (slot + 1) % source.connectionCount, "Incoming cyclic successor was not rebuilt");
            }
            incomingTotal += range.count;
        }
        require(total == incomingTotal && total == incoming.incoming.size(), "Growing graph lost incoming edges");
    }

    void fusionUsesPostStepDistanceAndDeferredForces()
    {
        auto settings = fusionSettings();
        auto particles = pairParticles();
        particles.at(0).stiffness = 1;
        particles.at(1).stiffness = 1;
        MetalPhysics physics(settings);
        physics.setParticles(particles);
        physics.step();
        auto result = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        require(result.at(0).connectionCount == 1 && result.at(1).connectionCount == 1, "Sticky pair did not fuse");
        near(connections.at(0).distance, 0.98f);
        near(connections.at(CONNECTION_LIMIT).distance, 0.98f);
        near(result.at(0).velocity.x, 0.1f);
        near(result.at(1).velocity.x, -0.1f);
        require(physics.getGraphUpdateStats().addedConnections == 2, "Fusion edge count is wrong");
        physics.step();
        require(physics.getParticles().at(0).velocity.x < 0.1f, "The new bond did not participate in the next Verlet step");
        verifyGraph(physics);
    }

    void eligibilityUsesVelocityFlagsTypesAndIdentity()
    {
        auto settings = fusionSettings();
        settings.fusionVelocity = 0.2f;
        auto particles = pairParticles();
        std::array properties{ParticleProperties{SOLID_PARTICLE, 0, 0, 0}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0}};
        MetalPhysics exact(settings);
        exact.setParticles(particles, {}, properties);
        exact.step();
        require(exact.getParticles().at(0).connectionCount == 1, "Fusion rejected velocity exactly at the threshold");
        for (int variant = 0; variant < 7; ++variant)
        {
            auto changed = particles;
            auto props = properties;
            auto config = settings;
            switch (variant)
            {
            case 0:
                config.fusionVelocity = 0.201f;
                break;
            case 1:
                changed.at(0).flags = 0;
                break;
            case 2:
                changed.at(1).flags = STATIC_PARTICLE;
                break;
            case 3:
                changed.at(1).flags = DETACHED_PARTICLE;
                break;
            case 4:
                props.at(0).type = FLUID_PARTICLE;
                props.at(1).type = FLUID_PARTICLE;
                break;
            case 5:
                props = {ParticleProperties{CELL_PARTICLE, 1, 0, 0}, ParticleProperties{CELL_PARTICLE, 1, 0, 1}};
                break;
            case 6:
                config.enableFusion = false;
                break;
            }
            MetalPhysics physics(config);
            physics.setParticles(changed, {}, props);
            physics.step();
            require(physics.getParticles().at(0).connectionCount == 0, "An ineligible pair fused");
        }
    }

    void capturesCandidatesBeforeMovementAndTearsLater()
    {
        auto settings = fusionSettings();
        settings.enableBondBreaking = true;
        settings.maxBindingDistance.fill(1.5f);
        auto particles = pairParticles();
        particles.at(1).position.x = 11.59f;
        particles.at(0).velocity.x = -1;
        particles.at(1).velocity.x = 1;
        MetalPhysics physics(settings);
        physics.setParticles(particles);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1, "Fusion eligibility was reevaluated after movement or a new bond tore immediately");
        near(physics.getConnectionStorage().at(0).distance, 1.79f);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 0, "The new overstretched bond did not tear on the next timestep");
        verifyGraph(physics);
    }

    void fusionLayersAllowEitherEndpointToPropose()
    {
        auto settings = fusionSettings();
        settings.fusionVelocity = 1;
        LayerSettings layer;
        layer.position = {11, 10};
        layer.coreRadius = 0.1f;
        layer.fadeoutRadius = 0;
        layer.fusionVelocityEnabled = true;
        layer.fusionVelocity = 0.1f;
        settings.layers = {layer};
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles());
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1, "The higher-index endpoint could not propose through its lower layer threshold");
        settings.layers.at(0).fusionVelocityEnabled = false;
        MetalPhysics disabled(settings);
        disabled.setParticles(pairParticles());
        disabled.step();
        require(disabled.getParticles().at(0).connectionCount == 0, "A disabled fusion-velocity layer changed eligibility");
    }

    void growingStorageRejectsMoreThanSixConnections()
    {
        auto settings = fusionSettings();
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles());
        std::vector particles{Particle{{10, 10}, {}, 0, 0, 0, 7}};
        std::vector<Connection> connections;
        for (UInt i = 1; i <= 7; ++i)
        {
            particles.push_back({{10 + float(i), 10}, {}, 0, 0, 7, 0});
            connections.push_back({i, 1, 360.0f / 7});
        }
        bool rejected = false;
        try
        {
            physics.setParticles(particles, connections);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected && physics.getParticles().size() == 2, "Oversized growing graph overwrote the prior simulation");
    }

    void insertionPreservesReferenceAnglesAndFirstConnection()
    {
        auto settings = fusionSettings();
        std::vector particles{
            Particle{{10, 10}, {}, 0, STICKY_PARTICLE, 0, 2},
            Particle{{11, 10}, {}, 0, 0, 2, 1},
            Particle{{10, 11}, {}, 0, 0, 3, 1},
            Particle{{9, 10}, {-0.2f, 0}, 0, 0, 4, 0}};
        std::vector connections{Connection{1, 1, 240}, Connection{2, 1, 120}, Connection{0, 1, 360}, Connection{0, 1, 360}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        auto result = physics.getParticles();
        auto graph = physics.getConnectionStorage();
        require(result.at(0).connectionCount == 3 && graph.at(0).particleIndex == 1, "Fusion changed the invariant first connection");
        near(graph.at(0).angleFromPrevious, 160);
        near(graph.at(1).angleFromPrevious, 120);
        near(graph.at(2).angleFromPrevious, 80);
        verifyGraph(physics);
    }

    void failedSecondInsertionRollsBackBothEndpoints()
    {
        auto settings = fusionSettings();
        std::vector particles{
            Particle{{10, 10}, {}, 0, STICKY_PARTICLE, 0, 1},
            Particle{{11, 10}, {}, 0, 0, 1, 1},
            Particle{{10, 11}, {0, 0.2f}, 0, 0, 2, 1},
            Particle{{10, 10.5f}, {}, 0, 0, 3, 1}};
        std::vector connections{Connection{1, 1, 360}, Connection{0, 1, 360}, Connection{3, 0.5f, 360}, Connection{2, 0.5f, 360}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        require(physics.getGraphUpdateStats().fusionCandidates == 1 && physics.getGraphUpdateStats().addedConnections == 0, "Collinear second-endpoint insertion was not rejected");
        for (auto const& particle : physics.getParticles())
        {
            require(particle.connectionCount == 1, "Failed insertion left a partial bond");
        }
        verifyGraph(physics);
    }

    void pendingDeletionFollowsAnInsertedConnection()
    {
        auto settings = fusionSettings();
        settings.enableBondBreaking = true;
        settings.maxBindingDistance.fill(100);
        settings.maxBindingDistance.at(1) = 0.5f;
        std::vector particles{
            Particle{{10, 10}, {}, 0, STICKY_PARTICLE, 0, 2},
            Particle{{11, 10}, {}, 0, 0, 2, 1},
            Particle{{10, 11}, {}, 0, 0, 3, 1},
            Particle{{10.7f, 10.7f}, {0.1f, 0.1f}, 0, 0, 4, 0}};
        std::vector connections{Connection{1, 1, 240}, Connection{2, 1, 120}, Connection{0, 1, 360}, Connection{0, 1, 360}};
        std::array properties{
            ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0},
            ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 1}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0, 0}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections, properties);
        physics.step();
        auto graph = physics.getConnectionStorage();
        require(physics.getParticles().at(0).connectionCount == 2 && graph.at(0).particleIndex == 1 && graph.at(1).particleIndex == 3,
            "Pending deletion targeted the wrong bond after insertion shifted its slot");
        near(graph.at(0).angleFromPrevious, 300);
        near(graph.at(1).angleFromPrevious, 60);
        require(physics.getGraphUpdateStats().addedConnections == 2 && physics.getGraphUpdateStats().removedConnections == 2,
            "Simultaneous growth and deletion counts are wrong");
        verifyGraph(physics);
    }

    void denseGrowthIsBoundedAndReportsOverflow()
    {
        auto settings = fusionSettings();
        settings.fusionVelocity = 0;
        std::vector<Particle> particles;
        for (UInt i = 0; i < 80; ++i)
        {
            particles.push_back({{20 + 0.03f * float(i % 10), 20 + 0.03f * float(i / 10)}, {}, 0, STICKY_PARTICLE, 0, 0});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles);
        physics.step();
        auto stats = physics.getGraphUpdateStats();
        require(stats.candidateOverflow && stats.fusionCandidates == 1040, "Fusion candidate overflow was not bounded and reported");
        require(stats.addedConnections > 0, "Dense candidates produced no bonds");
        verifyGraph(physics);
        UInt previous = 0;
        for (int i = 0; i < 5; ++i)
        {
            UInt count = 0;
            for (auto const& particle : physics.getParticles())
            {
                count += particle.connectionCount;
            }
            require(count >= previous, "Growth removed existing bonds");
            previous = count;
            physics.step();
            verifyGraph(physics);
        }
    }

    void bulkFusionRebuildsIncomingPrefixes()
    {
        auto settings = fusionSettings();
        std::vector<Particle> particles;
        for (UInt i = 0; i < 1000; ++i)
        {
            auto x = 4.0f * float(i % 32) + 1;
            auto y = 4.0f * float(i / 32) + 1;
            particles.push_back({{x, y}, {0.1f, 0}, 0, STICKY_PARTICLE, 0, 0});
            particles.push_back({{x + 1, y}, {-0.1f, 0}, 0, 0, 0, 0});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles);
        physics.step();
        require(physics.getGraphUpdateStats().addedConnections == 2000, "Disjoint fusion candidates lost bonds across threadgroups");
        for (auto const& particle : physics.getParticles())
        {
            require(particle.connectionCount == 1, "A disjoint sticky pair did not grow exactly one connection");
        }
        verifyGraph(physics);
    }

    void newConnectionsParticipateInTheNextFrictionCadence()
    {
        auto settings = fusionSettings();
        settings.innerFriction = 0.5f;
        settings.timestepSize = 0.01f;
        auto particles = pairParticles();
        particles.at(0).velocity.x = 1;
        particles.at(1).velocity.x = -1;
        MetalPhysics physics(settings);
        physics.setParticles(particles);
        physics.step(3);
        near(physics.getParticles().at(0).velocity.x, 1);
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0.25f);
        near(physics.getParticles().at(1).velocity.x, -0.25f);
        require(physics.getGraphUpdateStats().frictionDispatches >= 8, "Growing graph did not schedule dynamic friction");
        verifyGraph(physics);
    }

    void dynamicFrictionRetriesConflictingDirectedEdges()
    {
        auto settings = fusionSettings();
        settings.innerFriction = 0.1f;
        settings.timestepSize = 0.0001f;
        std::vector particles{Particle{{10, 10}, {}, 0, 0, 0, 0}};
        std::vector<Connection> connections;
        for (UInt i = 0; i < 64; ++i)
        {
            particles.push_back({{11 + 0.01f * float(i), 10}, {i % 2 ? 1.0f : -1.0f, 0}, 0, 0, i, 1});
            connections.push_back({0, 1, 360});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        auto result = physics.getParticles();
        float momentum = 0;
        float energy = 0;
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            auto velocity = result.at(i).velocity.x;
            momentum += velocity;
            energy += velocity * velocity / 2;
            if (i != 0)
            {
                require(std::abs(velocity - particles.at(i).velocity.x) > 0.001f, "Dynamic friction dropped a conflicting directed edge");
            }
        }
        near(momentum, 0);
        require(energy < 32, "Dynamic friction failed to dissipate energy");
        verifyGraph(physics, false);
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"deferred fusion forces", fusionUsesPostStepDistanceAndDeferredForces},
        {"fusion eligibility", eligibilityUsesVelocityFlagsTypesAndIdentity},
        {"candidate timing and later tearing", capturesCandidatesBeforeMovementAndTearsLater},
        {"layer fusion thresholds", fusionLayersAllowEitherEndpointToPropose},
        {"growing storage capacity", growingStorageRejectsMoreThanSixConnections},
        {"cyclic insertion angles", insertionPreservesReferenceAnglesAndFirstConnection},
        {"two-endpoint rollback", failedSecondInsertionRollsBackBothEndpoints},
        {"deletion after insertion", pendingDeletionFollowsAnInsertedConnection},
        {"bounded dense growth", denseGrowthIsBoundedAndReportsOverflow},
        {"bulk growth prefix scan", bulkFusionRebuildsIncomingPrefixes},
        {"friction after growth", newConnectionsParticipateInTheNextFrictionCadence},
        {"conflicting directed friction", dynamicFrictionRetriesConflictingDirectedEdges}};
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
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal fusion tests passed\n";
    return failures == 0 ? 0 : 1;
}
