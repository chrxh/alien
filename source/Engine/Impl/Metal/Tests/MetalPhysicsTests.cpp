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
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        {
            throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
        }
    }

    template <typename Function>
    void rejects(Function const& function)
    {
        try
        {
            function();
        }
        catch (std::invalid_argument const&)
        {
            return;
        }
        throw std::runtime_error("Expected invalid_argument");
    }

    float wrap(float value, float size)
    {
        return value - std::floor(value / size) * size;
    }

    Float2 displacement(Float2 from, Float2 to, PhysicsSettings const& settings)
    {
        return {
            std::remainder(to.x - from.x, float(settings.worldWidth)),
            std::remainder(to.y - from.y, float(settings.worldHeight))};
    }

    std::vector<Float2> referenceAccelerations(
        std::vector<Particle> const& particles, std::vector<Connection> const& connections, PhysicsSettings const& settings)
    {
        std::vector<Float2> result(particles.size(), settings.externalAcceleration);
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto const& particle = particles.at(i);
            for (UInt j = 0; j < particle.connectionCount; ++j)
            {
                auto const& connection = connections.at(particle.connectionStart + j);
                auto const& other = particles.at(connection.particleIndex);
                auto delta = displacement(particle.position, other.position, settings);
                auto distance = std::hypot(delta.x, delta.y);
                auto direction = distance > 1.0e-4f ? Float2{delta.x / distance, delta.y / distance} : Float2{1, 0};
                auto strength = (distance - connection.distance) * (particle.stiffness * particle.stiffness + other.stiffness * other.stiffness) / 6;
                result.at(i).x += direction.x * strength;
                result.at(i).y += direction.y * strength;
            }
        }
        return result;
    }

    void referenceStep(std::vector<Particle>& particles, std::vector<Connection> const& connections, PhysicsSettings const& settings)
    {
        auto initial = referenceAccelerations(particles, connections, settings);
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles.at(i);
            auto acceleration = (particle.flags & STATIC_PARTICLE) == 0 ? initial.at(i) : Float2{};
            auto dt = settings.timestepSize;
            particle.position.x = wrap(particle.position.x + particle.velocity.x * dt + acceleration.x * dt * dt / 2, float(settings.worldWidth));
            particle.position.y = wrap(particle.position.y + particle.velocity.y * dt + acceleration.y * dt * dt / 2, float(settings.worldHeight));
        }
        auto updated = referenceAccelerations(particles, connections, settings);
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto& particle = particles.at(i);
            if ((particle.flags & STATIC_PARTICLE) == 0)
            {
                particle.velocity.x += (initial.at(i).x + updated.at(i).x) * settings.timestepSize / 2;
                particle.velocity.y += (initial.at(i).y + updated.at(i).y) * settings.timestepSize / 2;
            }
        }
    }

    std::vector<UInt> referenceNeighborCounts(std::vector<Particle> const& particles, PhysicsSettings const& settings)
    {
        std::vector<UInt> result(particles.size());
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            for (std::size_t j = 0; j < particles.size(); ++j)
            {
                auto delta = displacement(particles.at(i).position, particles.at(j).position, settings);
                if (i != j && delta.x * delta.x + delta.y * delta.y <= settings.neighborRadius * settings.neighborRadius)
                {
                    ++result.at(i);
                }
            }
        }
        return result;
    }

    void checkGrid(MetalPhysics& physics, PhysicsSettings const& settings)
    {
        auto particles = physics.getParticles();
        auto analysis = physics.analyzeGrid();
        require(analysis.entryCount == particles.size(), "Grid allocator lost or duplicated particles");
        require(analysis.neighborCounts == referenceNeighborCounts(particles, settings), "Spatial grid disagrees with exhaustive neighbor search");
    }

    void emptyWorld()
    {
        MetalPhysics physics({});
        std::cout << "Metal device: " << physics.getDeviceName() << '\n';
        physics.step(3);
        require(physics.getParticles().empty(), "An empty world acquired particles");
        checkGrid(physics, {});
    }

    void ballisticMotion()
    {
        PhysicsSettings settings;
        settings.timestepSize = 0.25f;
        MetalPhysics physics(settings);
        std::array particles{Particle{{3, 4}, {2, -1}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step(8);
        auto result = physics.getParticles().at(0);
        near(result.position.x, 7);
        near(result.position.y, 2);
        near(result.velocity.x, 2);
        near(result.velocity.y, -1);
    }

    void constantAcceleration()
    {
        PhysicsSettings settings;
        settings.timestepSize = 0.125f;
        settings.externalAcceleration = {2, -4};
        MetalPhysics physics(settings);
        std::array particles{Particle{{30, 40}, {3, 1}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step(16);
        auto result = physics.getParticles().at(0);
        near(result.position.x, 40);
        near(result.position.y, 34);
        near(result.velocity.x, 7);
        near(result.velocity.y, -7);
    }

    void staticParticlesRetainPrescribedVelocity()
    {
        PhysicsSettings settings;
        settings.timestepSize = 0.25f;
        settings.externalAcceleration = {10, 20};
        MetalPhysics physics(settings);
        std::array particles{Particle{{30, 40}, {2, -1}, 1, STATIC_PARTICLE, 0, 0}};
        physics.setParticles(particles);
        physics.step(4);
        auto result = physics.getParticles().at(0);
        near(result.position.x, 32);
        near(result.position.y, 39);
        near(result.velocity.x, 2);
        near(result.velocity.y, -1);
    }

    void periodicMotion()
    {
        PhysicsSettings settings;
        settings.worldWidth = 8;
        settings.worldHeight = 6;
        settings.timestepSize = 1;
        MetalPhysics physics(settings);
        std::array particles{Particle{{-0.25f, 12.5f}, {17, -13}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        auto result = physics.getParticles().at(0);
        near(result.position.x, 0.75f);
        near(result.position.y, 5.5f);
    }

    void connectedParticlesMatchReference()
    {
        PhysicsSettings settings;
        settings.worldWidth = 16;
        settings.worldHeight = 16;
        settings.timestepSize = 0.025f;
        MetalPhysics physics(settings);
        std::vector particles{
            Particle{{15.5f, 8}, {0, 0}, 1, 0, 0, 1},
            Particle{{1.5f, 8}, {0, 0}, 1, 0, 1, 1}};
        std::vector connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
        physics.setParticles(particles, connections);
        for (int i = 0; i < 100; ++i)
        {
            referenceStep(particles, connections, settings);
        }
        physics.step(100);
        auto result = physics.getParticles();
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            near(result.at(i).position.x, particles.at(i).position.x, 5.0e-4f);
            near(result.at(i).position.y, particles.at(i).position.y, 5.0e-4f);
            near(result.at(i).velocity.x, particles.at(i).velocity.x, 5.0e-4f);
            near(result.at(i).velocity.y, particles.at(i).velocity.y, 5.0e-4f);
        }
        near(result.at(0).velocity.x + result.at(1).velocity.x, 0);
        require(result.at(0).velocity.x > 0, "Periodic connection took the long route around the world");
    }

    void gridMatchesExhaustiveSearch()
    {
        PhysicsSettings settings;
        settings.worldWidth = 16;
        settings.worldHeight = 12;
        settings.neighborRadius = 2.5f;
        MetalPhysics physics(settings);
        std::vector<Particle> particles;
        for (UInt i = 0; i < 257; ++i)
        {
            particles.push_back(Particle{{float((i * 17) % 160) / 10, float((i * 23) % 120) / 10}, {0.1f, -0.2f}, 0, 0, 0, 0});
        }
        physics.setParticles(particles);
        checkGrid(physics, settings);
        physics.step(3);
        checkGrid(physics, settings);
    }

    void denseGridHasNoChainTruncation()
    {
        PhysicsSettings settings;
        MetalPhysics physics(settings);
        std::vector particles(1025, Particle{{0.25f, 0.25f}, {}, 0, 0, 0, 0});
        physics.setParticles(particles);
        auto result = physics.analyzeGrid();
        require(result.entryCount == particles.size(), "Dense grid allocator failed");
        require(std::ranges::all_of(result.neighborCounts, [](UInt count) { return count == 1024; }), "Dense grid chain was truncated");
    }

    void smallWorldDoesNotDuplicateNeighbors()
    {
        PhysicsSettings settings;
        settings.worldWidth = 2;
        settings.worldHeight = 2;
        settings.neighborRadius = 0.5f;
        MetalPhysics physics(settings);
        std::array particles{Particle{{0.1f, 0.1f}, {}, 0, 0, 0, 0}, Particle{{1.9f, 0.1f}, {}, 0, 0, 0, 0}, Particle{{1, 1}, {}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        checkGrid(physics, settings);
        require(physics.analyzeGrid().neighborCounts == std::vector<UInt>{1, 1, 0}, "Periodic neighbor query failed");
    }

    void resizeAndReset()
    {
        PhysicsSettings settings;
        MetalPhysics physics(settings);
        std::vector particles(4097, Particle{{12, 12}, {1, 0}, 0, 0, 0, 0});
        physics.setParticles(particles);
        physics.step();
        require(physics.getParticles().size() == 4097, "Particle upload was truncated");
        physics.setParticles(std::span<Particle const>(particles).first(1));
        checkGrid(physics, settings);
        physics.setParticles({});
        checkGrid(physics, settings);
    }

    void rejectsInvalidInputWithoutLosingState()
    {
        MetalPhysics physics({});
        std::array particles{Particle{{1, 2}, {3, 4}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        auto invalid = particles;
        invalid.at(0).position.x = std::numeric_limits<float>::quiet_NaN();
        rejects([&] { physics.setParticles(invalid); });
        invalid = particles;
        invalid.at(0).connectionCount = 1;
        rejects([&] { physics.setParticles(invalid); });
        std::array badConnections{Connection{1, 1, 360}};
        rejects([&] { physics.setParticles(particles, badConnections); });
        near(physics.getParticles().at(0).position.x, 1);
        near(physics.getParticles().at(0).velocity.y, 4);
        PhysicsSettings invalidSettings;
        invalidSettings.worldWidth = 0;
        rejects([&] { MetalPhysics invalidPhysics(invalidSettings); });
        invalidSettings = {};
        invalidSettings.timestepSize = 0;
        rejects([&] { MetalPhysics invalidPhysics(invalidSettings); });
    }

    std::vector<Particle> angularParticles()
    {
        return {
            Particle{{8, 8}, {}, 1, 0, 0, 2},
            Particle{{9, 8}, {}, 0, 0, 2, 0},
            Particle{{8, 9}, {}, 0, 0, 2, 0}};
    }

    std::vector<Connection> angularConnections()
    {
        return {Connection{1, 1, 240}, Connection{2, 1, 120}};
    }

    void angularForcesMatchAnalyticResult()
    {
        MetalPhysics physics({});
        physics.setParticles(angularParticles(), angularConnections());
        auto accelerations = physics.getVerletAccelerations();
        near(accelerations.at(0).x, 0.03f, 1.0e-6f);
        near(accelerations.at(0).y, 0.03f, 1.0e-6f);
        near(accelerations.at(1).x, 0, 1.0e-6f);
        near(accelerations.at(1).y, -0.03f, 1.0e-6f);
        near(accelerations.at(2).x, -0.03f, 1.0e-6f);
        near(accelerations.at(2).y, 0, 1.0e-6f);
        Float2 total;
        for (auto const& acceleration : accelerations)
        {
            total.x += acceleration.x;
            total.y += acceleration.y;
        }
        near(total.x, 0, 1.0e-6f);
        near(total.y, 0, 1.0e-6f);
        near(accelerations.at(1).y - accelerations.at(2).x, 0, 1.0e-6f);
        require(physics.getTimestep() == 0, "Force analysis advanced the simulation clock");
    }

    void angularForcesUsePeriodicDirections()
    {
        auto particles = angularParticles();
        particles.at(0).position = {127.5f, 127.5f};
        particles.at(1).position = {0.5f, 127.5f};
        particles.at(2).position = {127.5f, 0.5f};
        MetalPhysics physics({});
        physics.setParticles(particles, angularConnections());
        auto accelerations = physics.getVerletAccelerations();
        near(accelerations.at(0).x, 0.03f, 1.0e-6f);
        near(accelerations.at(0).y, 0.03f, 1.0e-6f);
    }

    void angularForcesRespectCadenceAndDisabledMode()
    {
        PhysicsSettings settings;
        settings.initialTimestep = 1;
        MetalPhysics physics(settings);
        physics.setParticles(angularParticles(), angularConnections());
        for (auto const& acceleration : physics.getVerletAccelerations())
        {
            near(acceleration.x, 0);
            near(acceleration.y, 0);
        }
        settings.initialTimestep = 3;
        settings.enableAngularForces = false;
        MetalPhysics disabled(settings);
        disabled.setParticles(angularParticles(), angularConnections());
        for (auto const& acceleration : disabled.getVerletAccelerations())
        {
            near(acceleration.x, 0);
            near(acceleration.y, 0);
        }
    }

    void angularForcesRemainFiniteForCoincidentConnections()
    {
        auto particles = angularParticles();
        particles.at(1).position = particles.at(0).position;
        particles.at(2).position = particles.at(0).position;
        std::vector connections{Connection{1, 0, 180}, Connection{2, 0, 180}};
        MetalPhysics physics({});
        physics.setParticles(particles, connections);
        for (auto const& acceleration : physics.getVerletAccelerations())
        {
            near(acceleration.x, 0);
            near(acceleration.y, 0);
        }
    }

    void angularStepBatchingPreservesCadence()
    {
        PhysicsSettings settings;
        settings.initialTimestep = 2;
        settings.timestepSize = 0.025f;
        MetalPhysics batch(settings);
        MetalPhysics individual(settings);
        batch.setParticles(angularParticles(), angularConnections());
        individual.setParticles(angularParticles(), angularConnections());
        batch.step(10);
        for (int i = 0; i < 10; ++i)
        {
            individual.step();
        }
        auto actual = batch.getParticles();
        auto expected = individual.getParticles();
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            near(actual.at(i).position.x, expected.at(i).position.x, 1.0e-6f);
            near(actual.at(i).position.y, expected.at(i).position.y, 1.0e-6f);
            near(actual.at(i).velocity.x, expected.at(i).velocity.x, 1.0e-6f);
            near(actual.at(i).velocity.y, expected.at(i).velocity.y, 1.0e-6f);
        }
        require(batch.getTimestep() == 12 && individual.getTimestep() == 12, "Batched steps changed the simulation clock");
        MetalPhysics empty(settings);
        empty.step(10);
        require(empty.getTimestep() == 12, "Empty simulations failed to advance their clock");
    }

    void rejectsOverlappingConnectionOwnership()
    {
        MetalPhysics physics({});
        auto particles = angularParticles();
        auto connections = angularConnections();
        particles.at(1).connectionStart = 0;
        particles.at(1).connectionCount = 1;
        rejects([&] { physics.setParticles(particles, connections); });
        particles = angularParticles();
        connections.at(0).angleFromPrevious = std::numeric_limits<float>::quiet_NaN();
        rejects([&] { physics.setParticles(particles, connections); });
    }

    void globalFrictionLeavesStaticVelocityUnchanged()
    {
        PhysicsSettings settings;
        settings.friction = 0.25f;
        MetalPhysics physics(settings);
        std::array particles{
            Particle{{10, 10}, {2, 1}, 0, 0, 0, 0},
            Particle{{20, 20}, {3, 2}, 0, STATIC_PARTICLE, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        auto result = physics.getParticles();
        near(result.at(0).velocity.x, 1.5f);
        near(result.at(0).velocity.y, 0.75f);
        near(result.at(0).position.x, 10.2f);
        near(result.at(1).velocity.x, 3);
        near(result.at(1).velocity.y, 2);
    }

    void innerFrictionProcessesBothDirectedConnections()
    {
        PhysicsSettings settings;
        settings.innerFriction = 0.5f;
        settings.timestepSize = 0.01f;
        MetalPhysics physics(settings);
        std::array particles{
            Particle{{10, 10}, {1, 0}, 0, 0, 0, 1},
            Particle{{11, 10}, {-1, 0}, 0, 0, 1, 1}};
        std::array connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
        physics.setParticles(particles, connections);
        physics.step();
        auto result = physics.getParticles();
        near(result.at(0).velocity.x, 0.25f);
        near(result.at(1).velocity.x, -0.25f);
    }

    void innerFrictionRespectsCadenceAndStaticEndpoints()
    {
        PhysicsSettings settings;
        settings.initialTimestep = 1;
        settings.innerFriction = 0.5f;
        settings.timestepSize = 0.01f;
        MetalPhysics physics(settings);
        std::array particles{
            Particle{{10, 10}, {1, 0}, 0, 0, 0, 1},
            Particle{{11, 10}, {-1, 0}, 0, 0, 1, 1}};
        std::array connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
        physics.setParticles(particles, connections);
        physics.step(2);
        near(physics.getParticles().at(0).velocity.x, 1);
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0.25f);
        particles.at(1).flags = STATIC_PARTICLE;
        physics.setParticles(particles, connections);
        physics.step(3);
        near(physics.getParticles().at(0).velocity.x, 1);
        near(physics.getParticles().at(1).velocity.x, -1);
    }

    void innerFrictionConservesMomentumAndDissipatesEnergy()
    {
        PhysicsSettings settings;
        settings.innerFriction = 0.6f;
        settings.timestepSize = 0.01f;
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        Float2 momentum;
        float energy = 0;
        for (UInt i = 0; i < 64; ++i)
        {
            auto start = UInt(connections.size());
            for (UInt j = 0; j < 64; ++j)
            {
                if (i != j && (i + 1 == j || j + 1 == i || i + 2 == j || j + 2 == i))
                {
                    connections.push_back({j, float(std::abs(int(i) - int(j))), 0});
                }
            }
            Float2 velocity{std::sin(float(i)), std::cos(float(i))};
            momentum.x += velocity.x;
            momentum.y += velocity.y;
            energy += velocity.x * velocity.x + velocity.y * velocity.y;
            particles.push_back({{10 + float(i), 10}, velocity, 0, 0, start, UInt(connections.size()) - start});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections);
        physics.step(10);
        Float2 actualMomentum;
        float actualEnergy = 0;
        for (auto const& particle : physics.getParticles())
        {
            actualMomentum.x += particle.velocity.x;
            actualMomentum.y += particle.velocity.y;
            actualEnergy += particle.velocity.x * particle.velocity.x + particle.velocity.y * particle.velocity.y;
        }
        near(actualMomentum.x, momentum.x);
        near(actualMomentum.y, momentum.y);
        require(actualEnergy < energy, "Inner friction failed to dissipate kinetic energy");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"empty world", emptyWorld},
        {"ballistic motion", ballisticMotion},
        {"constant acceleration", constantAcceleration},
        {"static particle motion", staticParticlesRetainPrescribedVelocity},
        {"periodic motion", periodicMotion},
        {"connected particles", connectedParticlesMatchReference},
        {"spatial grid reference", gridMatchesExhaustiveSearch},
        {"dense spatial grid", denseGridHasNoChainTruncation},
        {"small periodic world", smallWorldDoesNotDuplicateNeighbors},
        {"resize and reset", resizeAndReset},
        {"invalid input", rejectsInvalidInputWithoutLosingState},
        {"analytic angular forces", angularForcesMatchAnalyticResult},
        {"periodic angular forces", angularForcesUsePeriodicDirections},
        {"angular cadence", angularForcesRespectCadenceAndDisabledMode},
        {"coincident angular connections", angularForcesRemainFiniteForCoincidentConnections},
        {"angular step batching", angularStepBatchingPreservesCadence},
        {"connection ownership", rejectsOverlappingConnectionOwnership},
        {"global friction", globalFrictionLeavesStaticVelocityUnchanged},
        {"directed inner friction", innerFrictionProcessesBothDirectedConnections},
        {"inner friction cadence", innerFrictionRespectsCadenceAndStaticEndpoints},
        {"inner friction invariants", innerFrictionConservesMomentumAndDissipatesEnergy}};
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
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal physics tests passed\n";
    return failures == 0 ? 0 : 1;
}
