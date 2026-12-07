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
    void near(float actual, float expected)
    {
        if (!std::isfinite(actual) || std::abs(actual - expected) > 1.0e-4f)
        {
            throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
        }
    }

    void circularFriction()
    {
        PhysicsSettings settings;
        settings.friction = 0.1f;
        LayerSettings layer;
        layer.position = {30, 30};
        layer.coreRadius = 2;
        layer.fadeoutRadius = 3;
        layer.opacity = 0.5f;
        layer.frictionEnabled = true;
        layer.friction = 0.5f;
        settings.layers = {layer};
        MetalPhysics physics(settings);
        std::array particles{
            Particle{{30, 30}, {1, 0}, 0, 0, 0, 0},
            Particle{{33, 30}, {1, 0}, 0, 0, 0, 0},
            Particle{{36, 30}, {1, 0}, 0, 0, 0, 0},
            Particle{{30, 30}, {1, 0}, 0, STATIC_PARTICLE, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        auto result = physics.getParticles();
        near(result.at(0).velocity.x, 0.7f);
        near(result.at(1).velocity.x, 0.81f);
        near(result.at(2).velocity.x, 0.9f);
        near(result.at(3).velocity.x, 1);
    }

    void rectangularCornerFriction()
    {
        PhysicsSettings settings;
        settings.friction = 0.1f;
        LayerSettings layer;
        layer.position = {30, 30};
        layer.shape = RECTANGULAR_LAYER;
        layer.coreRect = {4, 2};
        layer.fadeoutRadius = 3;
        layer.opacity = 0.75f;
        layer.frictionEnabled = true;
        layer.friction = 0.5f;
        settings.layers = {layer};
        MetalPhysics physics(settings);
        std::array particles{Particle{{33, 32}, {1, 0}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        auto weight = 0.25f + std::hypot(1.1f, 1.0f) / 4;
        near(physics.getParticles().at(0).velocity.x, 1 - (0.1f * weight + 0.5f * (1 - weight)));
    }

    void orderedFrictionBlending()
    {
        PhysicsSettings settings;
        settings.friction = 0.1f;
        LayerSettings first;
        first.frictionEnabled = true;
        first.opacity = 0.25f;
        first.friction = 0.3f;
        auto second = first;
        second.opacity = 0.5f;
        second.friction = 0.6f;
        auto disabled = second;
        disabled.opacity = 1;
        disabled.friction = 1;
        disabled.frictionEnabled = false;
        settings.layers = {first, second, disabled};
        MetalPhysics physics(settings);
        std::array particles{Particle{{30, 30}, {1, 0}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0.625f);
    }

    void linearForceAndFrictionOrdering()
    {
        PhysicsSettings settings;
        settings.timestepSize = 0.25f;
        settings.friction = 0.1f;
        LayerSettings layer;
        layer.forceFieldEnabled = true;
        layer.forceField = LINEAR_FORCE_FIELD;
        layer.forceAngle = 90;
        layer.forceStrength = 0.2f;
        settings.layers = {layer};
        MetalPhysics physics(settings);
        std::array particles{
            Particle{{10, 10}, {0, 0}, 0, 0, 0, 0},
            Particle{{10, 10}, {-0.5f, 0}, 0, STATIC_PARTICLE, 0, 0}};
        physics.setParticles(particles);
        physics.step(2);
        auto result = physics.getParticles();
        near(result.at(0).position.x, 10.145f);
        near(result.at(0).velocity.x, 0.342f);
        near(result.at(0).velocity.y, 0);
        near(result.at(1).position.x, 9.75f);
        near(result.at(1).velocity.x, -0.5f);
    }

    void enabledZeroForceBlendsEarlierLayers()
    {
        PhysicsSettings settings;
        LayerSettings first;
        first.opacity = 0.5f;
        first.forceFieldEnabled = true;
        first.forceField = LINEAR_FORCE_FIELD;
        first.forceAngle = 90;
        first.forceStrength = 0.4f;
        auto second = first;
        second.forceField = NO_FORCE_FIELD;
        auto disabled = first;
        disabled.forceFieldEnabled = false;
        disabled.forceStrength = 100;
        settings.layers = {first, second, disabled};
        MetalPhysics physics(settings);
        std::array particles{Particle{{10, 10}, {0, 0}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step();
        near(physics.getParticles().at(0).velocity.x, 0.1f);
    }

    void movingLayersAdvanceInEmptyWorld()
    {
        PhysicsSettings settings;
        settings.initialTimestep = 17;
        settings.timestepSize = 0.25f;
        LayerSettings layer;
        layer.position = {127.9f, 30};
        layer.velocity = {1, 0.00005f};
        settings.layers = {layer};
        MetalPhysics physics(settings);
        physics.step(4);
        near(physics.getLayerPositions().at(0).x, 0.9f);
        near(physics.getLayerPositions().at(0).y, 30);
        if (physics.getTimestep() != 21)
        {
            throw std::runtime_error("Empty-world layer motion changed the simulation clock");
        }
        std::array particles{Particle{{10, 10}, {0, 0}, 0, 0, 0, 0}};
        physics.setParticles(particles);
        physics.step(4);
        near(physics.getLayerPositions().at(0).x, 1.9f);
    }

    void negativeLayerVelocityWraps()
    {
        PhysicsSettings settings;
        LayerSettings layer;
        layer.position = {0.05f, 0.05f};
        layer.velocity = {-1, -1};
        settings.layers = {layer};
        MetalPhysics physics(settings);
        physics.step(2);
        near(physics.getLayerPositions().at(0).x, 127.85f);
        near(physics.getLayerPositions().at(0).y, 127.85f);
    }

    void rejectsInvalidLayers()
    {
        std::vector<std::function<void(LayerSettings&)>> changes{
            [](auto& layer) { layer.opacity = 1.1f; },
            [](auto& layer) { layer.coreRadius = -1; },
            [](auto& layer) { layer.coreRect.y = -1; },
            [](auto& layer) { layer.fadeoutRadius = -1; },
            [](auto& layer) { layer.friction = -0.1f; },
            [](auto& layer) { layer.shape = 2; },
            [](auto& layer) { layer.forceField = 5; },
            [](auto& layer) { layer.position.x = std::numeric_limits<float>::infinity(); },
            [](auto& layer) { layer.noiseSpatialSize = std::numeric_limits<float>::quiet_NaN(); }};
        for (auto const& change : changes)
        {
            PhysicsSettings settings;
            settings.layers.resize(1);
            change(settings.layers.at(0));
            bool rejected = false;
            try
            {
                MetalPhysics physics(settings);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            if (!rejected)
            {
                throw std::runtime_error("Invalid layer settings were accepted");
            }
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"circular friction", circularFriction},
        {"rectangular corner friction", rectangularCornerFriction},
        {"ordered friction blending", orderedFrictionBlending},
        {"force and friction ordering", linearForceAndFrictionOrdering},
        {"enabled zero force", enabledZeroForceBlendsEarlierLayers},
        {"moving layers in empty world", movingLayersAdvanceInEmptyWorld},
        {"negative layer velocity", negativeLayerVelocityWraps},
        {"invalid layer settings", rejectsInvalidLayers}};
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
    std::cout << tests.size() - failures << '/' << tests.size() << " Metal layer tests passed\n";
    return failures == 0 ? 0 : 1;
}
