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

    PhysicsSettings rigidSettings()
    {
        PhysicsSettings result;
        result.rigidity = 1;
        result.enableAngularForces = false;
        return result;
    }

    std::vector<Particle> expandingPair()
    {
        return {Particle{{10, 10}, {-1, 0}, 1, 0, 0, 1}, Particle{{11, 10}, {1, 0}, 1, 0, 1, 1}};
    }

    std::vector<Connection> pairConnections()
    {
        return {Connection{1, 1, 360}, Connection{0, 1, 360}};
    }

    void removesExpansionAndReportsClusterMeans()
    {
        MetalPhysics physics(rigidSettings());
        physics.setParticles(expandingPair(), pairConnections());
        physics.step();
        auto particles = physics.getParticles();
        near(particles.at(0).velocity.x, 0);
        near(particles.at(1).velocity.x, 0);
        near(particles.at(0).position.x, 9.9f);
        near(particles.at(1).position.x, 11.1f);
        auto analysis = physics.getRigidityAnalysis();
        require(analysis.labels == std::vector<UInt>{0, 0} && analysis.activeClusters == std::vector<UInt>{0}, "Connected solids did not share one rigid cluster");
        auto const& cluster = analysis.clusters.at(0);
        require(cluster.count == 2, "Cluster member count is wrong");
        near(cluster.center.x, 10.5f);
        near(cluster.center.y, 10);
        near(cluster.angularMass, 0.72f);
        near(cluster.angularMomentum, 0);
    }

    void partialRigidityUsesSquaredStiffnessAfterFriction()
    {
        auto settings = rigidSettings();
        settings.rigidity = 0.5f;
        settings.friction = 0.2f;
        auto particles = expandingPair();
        particles.at(0).stiffness = 0.5f;
        particles.at(1).stiffness = 0.5f;
        particles.at(0).velocity.x = 0;
        particles.at(1).velocity.x = 2;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        auto controlSettings = settings;
        controlSettings.rigidity = 0;
        MetalPhysics control(controlSettings);
        control.setParticles(particles, pairConnections());
        physics.step();
        control.step();
        auto expected = control.getParticles();
        auto mean = (expected.at(0).velocity.x + expected.at(1).velocity.x) / 2;
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            near(physics.getParticles().at(i).velocity.x, expected.at(i).velocity.x * 0.875f + mean * 0.125f);
        }
        near(physics.getRigidityAnalysis().clusters.at(0).velocity.x, mean);
    }

    void preservesMomentumAndAngularMomentum()
    {
        auto settings = rigidSettings();
        std::vector particles{
            Particle{{20, 20}, {1, 0.5f}, 1, 0, 0, 2},
            Particle{{22, 20}, {-0.5f, 1}, 1, 0, 2, 2},
            Particle{{21, 22}, {0.25f, -1}, 1, 0, 4, 2}};
        auto diagonal = std::sqrt(5.0f);
        std::vector connections{
            Connection{1, 2, 180}, Connection{2, diagonal, 180}, Connection{0, 2, 180},
            Connection{2, diagonal, 180}, Connection{0, diagonal, 180}, Connection{1, diagonal, 180}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        auto controlSettings = settings;
        controlSettings.rigidity = 0;
        MetalPhysics control(controlSettings);
        control.setParticles(particles, connections);
        physics.step();
        control.step();
        auto expected = control.getParticles();
        auto actual = physics.getParticles();
        auto center = physics.getRigidityAnalysis().clusters.at(0).center;
        auto invariants = [center](std::vector<Particle> const& state) {
            std::array<float, 4> result{};
            for (auto const& particle : state)
            {
                result.at(0) += particle.velocity.x;
                result.at(1) += particle.velocity.y;
                result.at(2) += (particle.position.x - center.x) * particle.velocity.y - (particle.position.y - center.y) * particle.velocity.x;
                result.at(3) += (particle.velocity.x * particle.velocity.x + particle.velocity.y * particle.velocity.y) / 2;
            }
            return result;
        };
        auto before = invariants(expected);
        auto after = invariants(actual);
        for (std::size_t i = 0; i < 3; ++i)
        {
            near(after.at(i), before.at(i));
        }
        require(after.at(3) < before.at(3), "Rigid projection did not remove non-rigid kinetic energy");
    }

    void periodicCentersUseCudaIntegerBoundaryRules()
    {
        auto particles = expandingPair();
        particles.at(0).position.x = 127.5f;
        particles.at(1).position.x = 0.5f;
        MetalPhysics periodic(rigidSettings());
        periodic.setParticles(particles, pairConnections());
        periodic.step();
        auto cluster = periodic.getRigidityAnalysis().clusters.at(0);
        near(cluster.center.x, 0);
        near(cluster.angularMass, 0.72f);
        near(periodic.getParticles().at(0).velocity.x, 0);
        particles.at(0).position.x = 42.5f;
        particles.at(1).position.x = 86;
        particles.at(0).velocity = {};
        particles.at(1).velocity = {};
        auto connections = pairConnections();
        for (auto& connection : connections)
        {
            connection.distance = 43.5f;
        }
        MetalPhysics integerBoundary(rigidSettings());
        integerBoundary.setParticles(particles, connections);
        integerBoundary.step();
        cluster = integerBoundary.getRigidityAnalysis().clusters.at(0);
        require((cluster.boundaries & 1u) == 0, "A fractional world-third boundary changed CUDA's integer rule");
        near(cluster.center.x, 64.25f);
    }

    void nonSolidObjectsDoNotBridgeRigidClusters()
    {
        auto settings = rigidSettings();
        std::vector particles{
            Particle{{20, 20}, {-1, 0}, 1, 0, 0, 1}, Particle{{21, 20}, {}, 1, 0, 1, 2}, Particle{{22, 20}, {1, 0}, 1, 0, 3, 1}};
        std::vector connections{Connection{1, 1, 360}, Connection{0, 1, 180}, Connection{2, 1, 180}, Connection{1, 1, 360}};
        for (auto type : {FLUID_PARTICLE, FREE_CELL_PARTICLE, CELL_PARTICLE})
        {
            std::array properties{ParticleProperties{SOLID_PARTICLE, 0, 0, 0}, ParticleProperties{UInt(type), 0, 0, 0}, ParticleProperties{SOLID_PARTICLE, 0, 0, 0}};
            MetalPhysics physics(settings);
            physics.setParticles(particles, connections, properties);
            physics.step();
            auto analysis = physics.getRigidityAnalysis();
            require(analysis.labels == std::vector<UInt>{0, INVALID_INDEX, 2}, "A non-solid object joined or bridged rigid clusters");
            require(analysis.activeClusters == std::vector<UInt>{0, 2}, "Solid singleton clusters were lost");
        }
    }

    void staticSolidsParticipateLikeCuda()
    {
        auto settings = rigidSettings();
        auto particles = expandingPair();
        particles.at(0).flags = STATIC_PARTICLE;
        MetalPhysics physics(settings);
        physics.setParticles(particles, pairConnections());
        auto controlSettings = settings;
        controlSettings.rigidity = 0;
        MetalPhysics control(controlSettings);
        control.setParticles(particles, pairConnections());
        physics.step();
        control.step();
        auto expected = control.getParticles();
        auto mean = (expected.at(0).velocity.x + expected.at(1).velocity.x) / 2;
        near(physics.getParticles().at(0).velocity.x, mean);
        near(physics.getParticles().at(1).velocity.x, mean);
    }

    void rigidityRespectsCadenceAndUploadReset()
    {
        auto settings = rigidSettings();
        settings.initialTimestep = 1;
        MetalPhysics physics(settings);
        physics.setParticles(expandingPair(), pairConnections());
        physics.step(2);
        require(physics.getRigidityAnalysis().labels.empty(), "Rigidity ran before its third-timestep cadence");
        require(std::abs(physics.getParticles().at(0).velocity.x) > 0.9f, "Rigidity altered a skipped timestep");
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0);
        require(physics.getRigidityAnalysis().timestep == 3, "Rigidity diagnostics have the wrong update timestep");
        physics.setParticles(expandingPair(), pairConnections());
        require(physics.getRigidityAnalysis().labels.empty(), "Upload retained stale rigid-cluster diagnostics");
    }

    void rigidityLayersBlendInOrderAndCanBeDisabled()
    {
        auto settings = rigidSettings();
        settings.rigidity = 0;
        LayerSettings first;
        first.rigidity = 1;
        first.rigidityEnabled = true;
        first.opacity = 0.5f;
        LayerSettings second;
        second.rigidityEnabled = true;
        second.opacity = 0.5f;
        settings.layers = {first, second};
        MetalPhysics physics(settings);
        physics.setParticles(expandingPair(), pairConnections());
        auto controlSettings = settings;
        controlSettings.layers.clear();
        MetalPhysics control(controlSettings);
        control.setParticles(expandingPair(), pairConnections());
        physics.step();
        control.step();
        near(physics.getParticles().at(0).velocity.x, control.getParticles().at(0).velocity.x * 0.75f);
        settings.layers.at(0).rigidityEnabled = false;
        MetalPhysics disabled(settings);
        disabled.setParticles(expandingPair(), pairConnections());
        disabled.step();
        near(disabled.getParticles().at(0).velocity.x, control.getParticles().at(0).velocity.x);
    }

    void largeClusterUsesParallelAngularReduction()
    {
        auto settings = rigidSettings();
        settings.timestepSize = 0.0001f;
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        for (UInt i = 0; i < 65; ++i)
        {
            auto start = UInt(connections.size());
            auto count = i == 0 || i == 64 ? 1u : 2u;
            if (i != 0)
            {
                connections.push_back({i - 1, 0.01f, count == 1 ? 360.0f : 180.0f});
            }
            if (i != 64)
            {
                connections.push_back({i + 1, 0.01f, count == 1 ? 360.0f : 180.0f});
            }
            particles.push_back({{10 + float(i) * 0.01f, 20}, {i % 2 ? -1.0f : 1.0f, 0}, 1, 0, start, count});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step();
        auto analysis = physics.getRigidityAnalysis();
        require(analysis.activeClusters == std::vector<UInt>{0} && analysis.clusters.at(0).count == 65, "The 65-member chain did not form one large cluster");
        for (auto const& particle : physics.getParticles())
        {
            near(particle.velocity.x, 1.0f / 65, 2.0e-4f);
            near(particle.velocity.y, 0);
        }
    }

    void multipleClustersCrossPrefixBlocks()
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        for (UInt i = 0; i < 513; ++i)
        {
            auto first = 2 * i;
            particles.push_back({{10, 10}, {-1, 0}, 1, 0, first, 1});
            particles.push_back({{11, 10}, {1, 0}, 1, 0, first + 1, 1});
            connections.push_back({first + 1, 1, 360});
            connections.push_back({first, 1, 360});
        }
        MetalPhysics physics(rigidSettings());
        physics.setParticles(particles, connections);
        physics.step();
        auto analysis = physics.getRigidityAnalysis();
        auto result = physics.getParticles();
        require(analysis.activeClusters.size() == 513, "Prefix scan merged or dropped disconnected clusters");
        for (UInt i = 0; i < 513; ++i)
        {
            require(analysis.labels.at(2 * i) == 2 * i && analysis.labels.at(2 * i + 1) == 2 * i, "Cluster label crossed a disconnected pair");
            near(result.at(2 * i).velocity.x, 0);
        }
    }

    void branchingClustersPreserveCudaBoundedPropagation()
    {
        std::vector particles{Particle{{20, 20}, {}, 1, 0, 0, 6}};
        std::vector<Connection> connections;
        for (UInt i = 0; i < 6; ++i)
        {
            auto angle = float(i) * 3.14159265358979323846f / 3;
            auto x = std::sin(angle);
            auto y = -std::cos(angle);
            particles.push_back({{20 + x, 20 + y}, {x, y}, 1, 0, 6 + i, 1});
            connections.push_back({i + 1, 1, 60});
        }
        for (UInt i = 0; i < 6; ++i)
        {
            connections.push_back({0, 1, 360});
        }
        MetalPhysics physics(rigidSettings());
        physics.setParticles(particles, connections);
        physics.step();
        auto analysis = physics.getRigidityAnalysis();
        require(analysis.labels == std::vector<UInt>{0, 0, 0, 0, 4, 5, 6}, "Bounded cluster propagation diverged from CUDA's three-pass star behavior");
        require(analysis.clusters.at(0).count == 4, "The bounded star cluster has the wrong member count");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"rigid expansion and means", removesExpansionAndReportsClusterMeans},
        {"partial stiffness and friction", partialRigidityUsesSquaredStiffnessAfterFriction},
        {"momentum and energy", preservesMomentumAndAngularMomentum},
        {"periodic cluster center", periodicCentersUseCudaIntegerBoundaryRules},
        {"non-solid bridges", nonSolidObjectsDoNotBridgeRigidClusters},
        {"static solid participation", staticSolidsParticipateLikeCuda},
        {"cadence and upload reset", rigidityRespectsCadenceAndUploadReset},
        {"rigidity layer blending", rigidityLayersBlendInOrderAndCanBeDisabled},
        {"parallel large cluster", largeClusterUsesParallelAngularReduction},
        {"multiple prefix blocks", multipleClustersCrossPrefixBlocks},
        {"bounded branching propagation", branchingClustersPreserveCudaBoundedPropagation}};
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
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal rigidity tests passed\n";
    return failures == 0 ? 0 : 1;
}
