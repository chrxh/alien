#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace AlienMetal;

namespace
{
    constexpr float PI = std::numbers::pi_v<float>;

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

    float kernel(float q)
    {
        if (q >= 2)
        {
            return 0;
        }
        return (q < 1 ? 2.0f / 3 - q * q + q * q * q / 2 : std::pow(2 - q, 3) / 6) * 3 / (2 * PI);
    }

    float derivative(float q)
    {
        if (q >= 2)
        {
            return 0;
        }
        return (q < 1 ? -2 * q + 1.5f * q * q : -0.5f * (2 - q) * (2 - q)) * 3 / (2 * PI);
    }

    float mass(UInt type)
    {
        return type == FLUID_PARTICLE ? 0.1f : (type == SOLID_PARTICLE ? 2.0f : 1.0f);
    }

    std::vector<SphResult> referenceSph(
        std::vector<Particle> const& particles,
        std::vector<ParticleProperties> const& properties,
        std::vector<float> const& oldDensities,
        PhysicsSettings const& settings)
    {
        std::vector<SphResult> results(particles.size());
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            auto const& particle = particles.at(i);
            auto const& property = properties.at(i);
            auto& result = results.at(i);
            result.closestStaticParticle = INVALID_INDEX;
            auto closestDistance = std::numeric_limits<float>::infinity();
            auto h = settings.smoothingLength * (property.type == FLUID_PARTICLE ? 2 : 1);
            Float2 pressure;
            Float2 viscosity;
            for (std::size_t j = 0; j < particles.size(); ++j)
            {
                auto const& other = particles.at(j);
                auto const& otherProperty = properties.at(j);
                if ((property.type == FLUID_PARTICLE) != (otherProperty.type == FLUID_PARTICLE)
                    || ((particle.flags ^ other.flags) & DETACHED_PARTICLE) != 0)
                {
                    continue;
                }
                Float2 delta{
                    std::remainder(particle.position.x - other.position.x, float(settings.worldWidth)),
                    std::remainder(particle.position.y - other.position.y, float(settings.worldHeight))};
                auto distance = std::hypot(delta.x, delta.y);
                auto adapted = distance;
                if ((particle.connectionCount < 3 || other.connectionCount < 3) && property.type == CELL_PARTICLE && otherProperty.type == CELL_PARTICLE
                    && property.creatureIdLow == otherProperty.creatureIdLow && property.creatureIdHigh == otherProperty.creatureIdHigh
                    && property.constructionId != otherProperty.constructionId)
                {
                    adapted *= 2;
                }
                if (adapted > 2 * h)
                {
                    continue;
                }
                if ((other.flags & STATIC_PARTICLE) != 0)
                {
                    if (distance < closestDistance)
                    {
                        closestDistance = distance;
                        result.closestStaticParticle = UInt(j);
                    }
                    continue;
                }
                auto otherMass = mass(otherProperty.type);
                result.density += otherMass * kernel(adapted / h) / (h * h);
                if (i == j)
                {
                    continue;
                }
                if ((particle.flags & STATIC_PARTICLE) == 0 && distance < settings.minObjectDistance)
                {
                    result.positionDelta.x += delta.x * settings.minObjectDistance / 5;
                    result.positionDelta.y += delta.y * settings.minObjectDistance / 5;
                }
                if (adapted > 1.0e-4f)
                {
                    auto ownDensity = oldDensities.at(i);
                    auto otherDensity = oldDensities.at(j);
                    auto factor = ownDensity / std::max(1.0e-4f, ownDensity * ownDensity) + otherDensity / (otherDensity * otherDensity);
                    auto kd = derivative(adapted / h) / (h * h * h);
                    pressure.x -= delta.x / adapted * factor * kd * otherMass;
                    pressure.y -= delta.y / adapted * factor * kd * otherMass;
                    auto viscosityScale = adapted * kd / (adapted * adapted + 0.25f) * otherMass / otherDensity;
                    viscosity.x += (particle.velocity.x - other.velocity.x) * viscosityScale;
                    viscosity.y += (particle.velocity.y - other.velocity.y) * viscosityScale;
                }
            }
            result.force = {
                2 * (pressure.x * settings.pressureStrength * result.density + viscosity.x * settings.viscosityStrength),
                2 * (pressure.y * settings.pressureStrength * result.density + viscosity.y * settings.viscosityStrength)};
        }
        return results;
    }

    std::vector<Particle> pairParticles()
    {
        return {Particle{{8, 8}, {}, 0, 0, 0, 0}, Particle{{9, 8}, {}, 0, 0, 0, 0}};
    }

    std::vector<ParticleProperties> properties(UInt first, UInt second)
    {
        return {ParticleProperties{first, 0, 0, 0}, ParticleProperties{second, 0, 0, 0}};
    }

    void densityHasCorrectMassAndSmoothingScale()
    {
        PhysicsSettings settings;
        settings.smoothingLength = 1;
        MetalPhysics physics(settings);
        std::array particles{Particle{{8, 8}, {}, 0, 0, 0, 0}};
        std::array solid{ParticleProperties{SOLID_PARTICLE, 0, 0, 0}};
        physics.setParticles(particles, {}, solid);
        near(physics.analyzeSph().at(0).density, 2 / PI);
        std::array fluid{ParticleProperties{FLUID_PARTICLE, 0, 0, 0}};
        physics.setParticles(particles, {}, fluid);
        near(physics.analyzeSph().at(0).density, 0.1f / (4 * PI));
    }

    void pressureMatchesAnalyticPair()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.smoothingLength = 1;
        settings.viscosityStrength = 0;
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles(), {}, properties(FREE_CELL_PARTICLE, FREE_CELL_PARTICLE));
        auto analysis = physics.analyzeSph();
        auto density = 5 / (4 * PI);
        near(analysis.at(0).density, density);
        near(analysis.at(0).force.x, -3 / (2 * PI) * settings.pressureStrength * density * 2);
        near(analysis.at(0).force.x + analysis.at(1).force.x, 0);
        physics.step();
        auto particles = physics.getParticles();
        auto expectedVelocity = -3 / (2 * PI) * settings.pressureStrength;
        near(particles.at(0).velocity.x, expectedVelocity);
        near(particles.at(0).position.x, 8 + expectedVelocity * settings.timestepSize);
        near(physics.getDensities().at(0), density);
    }

    void viscosityDampsRelativeVelocity()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.smoothingLength = 1;
        settings.pressureStrength = 0;
        auto particles = pairParticles();
        particles.at(0).velocity = {1, 0};
        particles.at(1).velocity = {-1, 0};
        MetalPhysics physics(settings);
        physics.setParticles(particles, {}, properties(FREE_CELL_PARTICLE, FREE_CELL_PARTICLE));
        physics.step();
        auto result = physics.getParticles();
        near(result.at(0).velocity.x, 0.904f);
        near(result.at(1).velocity.x, -0.904f);
    }

    void connectionExcludesPressureButNotDensity()
    {
        PhysicsSettings settings;
        settings.smoothingLength = 1;
        auto particles = pairParticles();
        particles.at(0).connectionCount = 1;
        particles.at(1).connectionStart = 1;
        particles.at(1).connectionCount = 1;
        std::array connections{Connection{1, 1, 360}, Connection{0, 1, 360}};
        MetalPhysics physics(settings);
        physics.setParticles(particles, connections, properties(FREE_CELL_PARTICLE, FREE_CELL_PARTICLE));
        for (auto const& result : physics.analyzeSph())
        {
            near(result.density, 5 / (4 * PI));
            near(result.force.x, 0);
            near(result.force.y, 0);
        }
    }

    void detachedParticlesDoNotInteract()
    {
        PhysicsSettings settings;
        settings.smoothingLength = 1;
        auto particles = pairParticles();
        particles.at(0).flags = DETACHED_PARTICLE;
        MetalPhysics physics(settings);
        physics.setParticles(particles, {}, properties(FREE_CELL_PARTICLE, FREE_CELL_PARTICLE));
        for (auto const& result : physics.analyzeSph())
        {
            near(result.density, 1 / PI);
            near(result.force.x, 0);
        }
    }

    void overlapCorrectionIsSeparateFromForce()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.pressureStrength = 0;
        settings.viscosityStrength = 0;
        auto particles = pairParticles();
        particles.at(1).position.x = 8.1f;
        MetalPhysics physics(settings);
        physics.setParticles(particles, {}, properties(FREE_CELL_PARTICLE, FREE_CELL_PARTICLE));
        auto before = physics.analyzeSph();
        near(before.at(0).positionDelta.x, -0.006f);
        near(before.at(1).positionDelta.x, 0.006f);
        physics.step();
        near(physics.getParticles().at(0).position.x, 7.994f);
        near(physics.getParticles().at(1).position.x, 8.106f);
    }

    void fluidBoundaryHasEqualOppositeReaction()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.smoothingLength = 1;
        settings.viscosityStrength = 0;
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles(), {}, properties(FLUID_PARTICLE, SOLID_PARTICLE));
        physics.step();
        auto result = physics.getParticles();
        auto densities = physics.getDensities();
        auto force = -15 / (128 * PI) * 2 * 2 * 0.3f * settings.pressureStrength;
        near(result.at(0).velocity.x, force * 10);
        near(result.at(1).velocity.x, -force / (2 / PI) * 0.5f);
        near(result.at(0).velocity.x * std::max(0.05f, densities.at(0)) + result.at(1).velocity.x * densities.at(1), 0);
    }

    void staticCollisionRespectsAccelerationLimit()
    {
        PhysicsSettings settings;
        settings.enableFluidForces = true;
        settings.pressureStrength = 0;
        settings.viscosityStrength = 0;
        auto particles = pairParticles();
        particles.at(0).position.x = 8.5f;
        particles.at(0).velocity.x = -1;
        particles.at(1).position.x = 8;
        particles.at(1).flags = STATIC_PARTICLE;
        MetalPhysics physics(settings);
        physics.setParticles(particles, {}, properties(FREE_CELL_PARTICLE, SOLID_PARTICLE));
        physics.step();
        auto result = physics.getParticles();
        near(result.at(0).velocity.x, -0.6f);
        near(result.at(0).position.x, 8.44f);
        near(result.at(1).velocity.x, 0);
        near(result.at(1).position.x, 8);
    }

    void creatureConstructionIdsAdjustRepulsionRange()
    {
        PhysicsSettings settings;
        settings.smoothingLength = 1;
        auto props = properties(CELL_PARTICLE, CELL_PARTICLE);
        props.at(0) = {CELL_PARTICLE, 42, 17, 1};
        props.at(1) = {CELL_PARTICLE, 42, 17, 2};
        MetalPhysics physics(settings);
        physics.setParticles(pairParticles(), {}, props);
        near(physics.analyzeSph().at(0).density, 1 / PI);
        props.at(1).creatureIdHigh = 18;
        physics.setParticles(pairParticles(), {}, props);
        near(physics.analyzeSph().at(0).density, 5 / (4 * PI));
    }

    void exhaustiveReferenceMatchesGridAndDensityHistory()
    {
        PhysicsSettings settings;
        settings.worldWidth = 16;
        settings.worldHeight = 16;
        settings.enableFluidForces = true;
        settings.smoothingLength = 0.8f;
        std::vector<Particle> particles;
        std::vector<ParticleProperties> props;
        for (UInt i = 0; i < 49; ++i)
        {
            auto flags = i % 13 == 0 ? UInt(STATIC_PARTICLE) : 0u;
            flags |= i % 7 == 0 ? UInt(DETACHED_PARTICLE) : 0u;
            particles.push_back({{float((i * 19) % 160) / 10, float((i * 31) % 160) / 10}, {0.03f, -0.02f}, 0, flags, 0, 0});
            props.push_back({i % 4, 42, i % 3, i % 2});
        }
        MetalPhysics physics(settings);
        physics.setParticles(particles, {}, props);
        for (int iteration = 0; iteration < 4; ++iteration)
        {
            auto state = physics.getParticles();
            auto densities = physics.getDensities();
            auto actual = physics.analyzeSph();
            auto expected = referenceSph(state, props, densities, settings);
            for (std::size_t i = 0; i < actual.size(); ++i)
            {
                near(actual.at(i).density, expected.at(i).density);
                near(actual.at(i).force.x, expected.at(i).force.x, 2.0e-4f);
                near(actual.at(i).force.y, expected.at(i).force.y, 2.0e-4f);
                near(actual.at(i).positionDelta.x, expected.at(i).positionDelta.x);
                near(actual.at(i).positionDelta.y, expected.at(i).positionDelta.y);
                require(actual.at(i).closestStaticParticle == expected.at(i).closestStaticParticle, "Closest static particle differs from exhaustive search");
            }
            require(physics.getDensities() == densities, "SPH analysis changed persistent density");
            require(physics.getTimestep() == UInt(iteration), "SPH analysis advanced the timestep");
            physics.step();
        }
    }

    void invalidPropertiesAreRejected()
    {
        MetalPhysics physics({});
        auto particles = pairParticles();
        auto props = properties(FLUID_PARTICLE, 4);
        bool rejected = false;
        try
        {
            physics.setParticles(particles, {}, props);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Unknown particle type was accepted");
        require(physics.getParticles().empty(), "Rejected upload changed the simulation state");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"SPH mass and smoothing", densityHasCorrectMassAndSmoothingScale},
        {"analytic pressure", pressureMatchesAnalyticPair},
        {"viscosity damping", viscosityDampsRelativeVelocity},
        {"connected pressure exclusion", connectionExcludesPressureButNotDensity},
        {"detached particle exclusion", detachedParticlesDoNotInteract},
        {"overlap correction", overlapCorrectionIsSeparateFromForce},
        {"fluid boundary reaction", fluidBoundaryHasEqualOppositeReaction},
        {"static collision", staticCollisionRespectsAccelerationLimit},
        {"construction identity", creatureConstructionIdsAdjustRepulsionRange},
        {"exhaustive SPH reference", exhaustiveReferenceMatchesGridAndDensityHistory},
        {"invalid particle properties", invalidPropertiesAreRejected}};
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
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal SPH tests passed\n";
    return failures == 0 ? 0 : 1;
}
