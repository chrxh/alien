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

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableRadiation = true;
        result.radiationProbability = 1;
        result.radiationType1Strength.fill(1000);
        return result;
    }

    void uploadEmitters(MetalPhysics& physics, int count = 1025)
    {
        std::vector objects(std::size_t(count), Particle{{40, 40}, {0, 0}, 0, 0, 0, 0});
        std::vector properties(std::size_t(count), ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0});
        std::vector<ObjectEnergy> energies;
        for (int i = 0; i < count; ++i)
        {
            energies.push_back({100, 0, 0, 5, std::uint64_t(i + 1)});
        }
        physics.setParticles(objects, {}, properties, energies);
    }

    SourceSettings sourceAt(Float2 position)
    {
        SourceSettings result;
        result.position = position;
        result.relativeStrength = 1;
        return result;
    }

    void circularSamplingClampsRadiusWrapsAndPointsOutward()
    {
        auto config = settings();
        auto source = sourceAt({127.8f, 127.9f});
        source.radius = 0;
        config.sources = {source};
        MetalPhysics physics(config);
        uploadEmitters(physics);
        physics.step();
        auto energies = physics.getEnergyParticles();
        config.sources.clear();
        MetalPhysics control(config);
        uploadEmitters(control);
        control.step();
        auto original = control.getEnergyParticles();
        require(energies.size() == 1025, "Source routing lost radiation particles");
        float radiusSquared = 0;
        int outside = 0;
        for (std::size_t i = 0; i < energies.size(); ++i)
        {
            auto const& energy = energies.at(i);
            require(energy.position.x >= 0 && energy.position.x < 128 && energy.position.y >= 0 && energy.position.y < 128, "Source sample was not wrapped");
            Float2 delta{std::remainder(energy.position.x - source.position.x, 128.0f), std::remainder(energy.position.y - source.position.y, 128.0f)};
            auto r2 = delta.x * delta.x + delta.y * delta.y;
            require(std::abs(delta.x) <= 1.0001f && std::abs(delta.y) <= 1.0001f, "Circular sample left the rejection square");
            outside += r2 > 1.0001f;
            radiusSquared += r2;
            auto speed = std::hypot(energy.velocity.x, energy.velocity.y);
            require(speed >= 0.4999f && speed <= 1.0001f, "Circular source speed is outside the CUDA range");
            near(delta.x * energy.velocity.y - delta.y * energy.velocity.x, 0);
            require(delta.x * energy.velocity.x + delta.y * energy.velocity.y >= -1.0e-4f, "Circular source velocity points inward");
            near(energy.energy, original.at(i).energy, 1.0e-7f);
        }
        require(outside <= 2, "Circular rejection sampling failed too often");
        near(radiusSquared / float(energies.size()), 0.5f, 0.06f);
    }

    void rectangularSamplingUsesRoundedCornerNormals()
    {
        for (auto rect : {Float2{8, 4}, Float2{4, 8}})
        {
            auto config = settings();
            auto source = sourceAt({90, 90});
            source.shape = RECTANGULAR_SOURCE;
            source.rect = rect;
            config.sources = {source};
            MetalPhysics physics(config);
            uploadEmitters(physics);
            physics.step();
            Float2 mean{};
            auto roundSize = std::min(rect.x, rect.y) / 2;
            Float2 core{rect.x / 2 - roundSize, rect.y / 2 - roundSize};
            for (auto const& energy : physics.getEnergyParticles())
            {
                Float2 delta{energy.position.x - source.position.x, energy.position.y - source.position.y};
                require(std::abs(delta.x) <= rect.x / 2 + 1.0e-4f && std::abs(delta.y) <= rect.y / 2 + 1.0e-4f, "Rectangular sample left the source");
                Float2 normal{delta.x - std::clamp(delta.x, -core.x, core.x), delta.y - std::clamp(delta.y, -core.y, core.y)};
                if (std::hypot(normal.x, normal.y) > 1.0e-4f)
                {
                    near(normal.x * energy.velocity.y - normal.y * energy.velocity.x, 0);
                    require(normal.x * energy.velocity.x + normal.y * energy.velocity.y >= 0, "Rectangle source normal points inward");
                }
                mean.x += delta.x;
                mean.y += delta.y;
            }
            near(mean.x / 1025, 0, 0.2f);
            near(mean.y / 1025, 0, 0.2f);
        }
    }

    void fixedAnglesUseTheSourceRange()
    {
        for (auto shape : {UInt(CIRCULAR_SOURCE), UInt(RECTANGULAR_SOURCE)})
        {
            auto config = settings();
            auto source = sourceAt({90, 90});
            source.shape = shape;
            source.angleEnabled = true;
            source.angle = 90;
            config.sources = {source};
            MetalPhysics physics(config);
            uploadEmitters(physics);
            physics.step();
            float total = 0;
            for (auto const& energy : physics.getEnergyParticles())
            {
                require(energy.velocity.x >= 0.4999f && energy.velocity.x <= 1.0001f, "Fixed-angle source speed is incorrect");
                near(energy.velocity.y, 0, 1.0e-5f);
                total += energy.velocity.x;
            }
            near(total / 1025, 0.75f, 0.03f);
        }
    }

    void relativeWeightsLeaveUnassignedRadiationAtEmitters()
    {
        auto config = settings();
        auto first = sourceAt({80, 80});
        auto second = sourceAt({100, 100});
        first.relativeStrength = 0.2f;
        second.relativeStrength = 0.3f;
        config.sources = {first, second};
        MetalPhysics physics(config);
        uploadEmitters(physics);
        physics.step();
        std::array<int, 3> counts{};
        for (auto const& energy : physics.getEnergyParticles())
        {
            if (std::hypot(energy.position.x - 80, energy.position.y - 80) < 2)
            {
                ++counts.at(0);
            }
            else if (std::hypot(energy.position.x - 100, energy.position.y - 100) < 2)
            {
                ++counts.at(1);
            }
            else
            {
                near(std::hypot(energy.position.x - 40, energy.position.y - 40), 1, 1.0e-4f);
                ++counts.at(2);
            }
        }
        near(float(counts.at(0)) / 1025, 0.2f, 0.06f);
        near(float(counts.at(1)) / 1025, 0.3f, 0.07f);
        near(float(counts.at(2)) / 1025, 0.5f, 0.08f);
    }

    void disablingLayersRequireNearZeroWeight()
    {
        for (auto opacity : {1.0f, 0.99995f, 0.9998f, 0.5f})
        {
            auto config = settings();
            config.sources = {sourceAt({90, 90})};
            LayerSettings layer;
            layer.position = {90, 90};
            layer.coreRadius = 2;
            layer.opacity = opacity;
            layer.disableRadiationSources = true;
            config.layers = {layer};
            MetalPhysics physics(config);
            uploadEmitters(physics, 1);
            physics.step();
            auto active = 1 - opacity >= 1.0e-4f;
            require(physics.getActiveSourceFlags() == std::vector<UInt>{active ? 1u : 0u}, "Source layer coverage threshold is incorrect");
            auto energy = physics.getEnergyParticles().at(0);
            auto origin = active ? 90.0f : 40.0f;
            require(std::hypot(energy.position.x - origin, energy.position.y - origin) <= 1.0001f, "Disabled source still received radiation");
        }
    }

    void zeroWeightsDoNotConsumeSelectionRandomness()
    {
        auto config = settings();
        config.radiationType1Strength.fill(0.1f);
        auto source = sourceAt({90, 90});
        source.relativeStrength = 0;
        config.sources = {source};
        MetalPhysics zero(config);
        config.sources.clear();
        MetalPhysics control(config);
        uploadEmitters(zero, 1);
        uploadEmitters(control, 1);
        zero.step(3);
        control.step(3);
        auto a = zero.getEnergyParticles();
        auto b = control.getEnergyParticles();
        require(zero.getEnergyIds() == control.getEnergyIds() && a.size() == b.size(), "Zero-weight source changed radiation births");
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            near(a.at(i).position.x, b.at(i).position.x, 1.0e-7f);
            near(a.at(i).position.y, b.at(i).position.y, 1.0e-7f);
            near(a.at(i).energy, b.at(i).energy, 1.0e-7f);
        }
    }

    void sourceMotionUpdatesCoverageEvenInEmptyWorlds()
    {
        auto config = settings();
        config.timestepSize = 1;
        auto source = sourceAt({127.9f, 10});
        source.velocity = {1, 1.0e-4f};
        config.sources = {source};
        LayerSettings layer;
        layer.position = {0.9f, 10};
        layer.coreRadius = 0.2f;
        layer.fadeoutRadius = 0;
        layer.disableRadiationSources = true;
        config.layers = {layer};
        MetalPhysics physics(config);
        physics.step();
        near(physics.getSourcePositions().at(0).x, 0.9f);
        near(physics.getSourcePositions().at(0).y, 10);
        require(physics.getActiveSourceFlags() == std::vector<UInt>{1}, "Source activity used its future position");
        physics.step();
        require(physics.getActiveSourceFlags() == std::vector<UInt>{0}, "Moving source did not enter a disabling layer");
        physics.step();
        require(physics.getActiveSourceFlags() == std::vector<UInt>{1}, "Moving source did not leave a disabling layer");
        near(physics.getSourcePositions().at(0).x, 2.9f);
        require(physics.getEnergyParticles().empty() && physics.getTimestep() == 3, "Empty source world changed its population or clock");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"circular sampling and wrapping", circularSamplingClampsRadiusWrapsAndPointsOutward},
        {"rectangular rounded normals", rectangularSamplingUsesRoundedCornerNormals},
        {"fixed source angles", fixedAnglesUseTheSourceRange},
        {"unnormalized weights and fallback", relativeWeightsLeaveUnassignedRadiationAtEmitters},
        {"source disabling threshold", disablingLayersRequireNearZeroWeight},
        {"zero-weight random continuity", zeroWeightsDoNotConsumeSelectionRandomness},
        {"source motion and coverage", sourceMotionUpdatesCoverageEvenInEmptyWorlds}};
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
    std::cout << passed << '/' << tests.size() << " Metal source tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
