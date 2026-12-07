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
        result.enableColorTransitions = true;
        result.colorTransitions.at(0) = {1, 3};
        return result;
    }

    void upload(MetalPhysics& physics, UInt age = 1, UInt type = FREE_CELL_PARTICLE, UInt flags = 0, Float2 position = {40, 40}, Float2 velocity = {})
    {
        physics.setParticles(std::array{Particle{position, velocity, 0, flags, 0, 0}}, {},
            std::array{ParticleProperties{type, 0, 0, 0}}, std::array{ObjectEnergy{1000, 0, 0, age, 77}});
    }

    LayerSettings layer(UInt target = 2)
    {
        LayerSettings result;
        result.position = {40, 40};
        result.coreRadius = 5;
        result.fadeoutRadius = 0;
        result.colorTransitionsEnabled = true;
        result.colorTransitions.at(0) = {1, target};
        return result;
    }

    void strictThresholdsResetAgeAndApplyOneRulePerFrame()
    {
        auto config = settings();
        config.colorTransitions.at(0) = {2, 1};
        config.colorTransitions.at(1) = {1, 2};
        MetalPhysics physics(config);
        upload(physics);
        physics.step();
        require(physics.getParticleProperties().at(0).color == 0 && physics.getObjectEnergies().at(0).age == 2, "Age equality triggered a transition");
        physics.step();
        require(physics.getParticleProperties().at(0).color == 1 && physics.getObjectEnergies().at(0).age == 0, "Transition did not reset age or applied a second rule");
        physics.step();
        require(physics.getParticleProperties().at(0).color == 1 && physics.getObjectEnergies().at(0).age == 1, "A new color skipped its duration");
        physics.step();
        require(physics.getParticleProperties().at(0).color == 2 && physics.getObjectEnergies().at(0).age == 0, "Chained color transitions did not advance");
    }

    void staticSolidsAndFluidsKeepTheirAgeAndColor()
    {
        for (auto type : {UInt(SOLID_PARTICLE), UInt(FLUID_PARTICLE), UInt(FREE_CELL_PARTICLE), UInt(CELL_PARTICLE)})
        {
            for (auto flags : {0u, UInt(STATIC_PARTICLE)})
            {
                MetalPhysics physics(settings());
                upload(physics, 1, type, flags);
                physics.step();
                auto eligible = flags == 0 && (type == FREE_CELL_PARTICLE || type == CELL_PARTICLE);
                require(physics.getParticleProperties().at(0).color == (eligible ? 3u : 0u), "Color transition eligibility differs from CUDA");
                require(physics.getObjectEnergies().at(0).age == (eligible ? 0u : 1u), "An ineligible object aged");
            }
        }
    }

    void disabledRulesAndUnsignedAgeBoundariesArePreserved()
    {
        for (int duration : {0, -1, std::numeric_limits<int>::min()})
        {
            auto config = settings();
            config.colorTransitions.at(0).duration = duration;
            MetalPhysics physics(config);
            upload(physics, 5);
            physics.step();
            require(physics.getParticleProperties().at(0).color == 0 && physics.getObjectEnergies().at(0).age == 6, "A nonpositive duration changed color");
        }
        auto config = settings();
        config.colorTransitions.at(0).duration = std::numeric_limits<int>::max();
        MetalPhysics large(config);
        upload(large, UInt(std::numeric_limits<int>::max()) - 1);
        large.step();
        require(large.getParticleProperties().at(0).color == 0, "The maximum signed duration lost strict equality");
        large.step();
        require(large.getParticleProperties().at(0).color == 3 && large.getObjectEnergies().at(0).age == 0, "Unsigned age did not exceed the signed duration");
        MetalPhysics wrapped(settings());
        upload(wrapped, std::numeric_limits<UInt>::max());
        wrapped.step();
        require(wrapped.getParticleProperties().at(0).color == 0 && wrapped.getObjectEnergies().at(0).age == 0, "Age overflow triggered a false transition");
        config = settings();
        config.colorTransitions.at(0).targetColor = 0;
        MetalPhysics same(config);
        upload(same);
        same.step();
        require(same.getObjectEnergies().at(0).age == 0, "A transition to the current color did not reset age");
    }

    void firstFullyCoveredLayerWinsAndDisabledDurationBlocksFallback()
    {
        auto config = settings();
        config.colorTransitions.at(0).targetColor = 1;
        config.layers = {layer(2), layer(3)};
        for (int variant = 0; variant < 4; ++variant)
        {
            auto modified = config;
            if (variant == 1)
            {
                modified.layers.at(0).colorTransitionsEnabled = false;
            }
            else if (variant == 2)
            {
                modified.layers.at(0).opacity = 0.5f;
            }
            else if (variant == 3)
            {
                modified.layers.at(0).colorTransitions.at(0).duration = 0;
            }
            MetalPhysics physics(modified);
            upload(physics);
            physics.step();
            auto expected = variant == 0 ? 2u : (variant == 3 ? 0u : 3u);
            require(physics.getParticleProperties().at(0).color == expected, "Layer transition selection blended or fell through the first match");
        }
    }

    void coverageHonorsPeriodicGeometryOpacityAndFadeout()
    {
        auto config = settings();
        config.colorTransitions.at(0).targetColor = 1;
        auto selected = layer(2);
        selected.position = {127.9f, 40};
        selected.coreRadius = 0.5f;
        config.layers = {selected};
        MetalPhysics periodic(config);
        upload(periodic, 1, FREE_CELL_PARTICLE, 0, {0.1f, 40});
        periodic.step();
        require(periodic.getParticleProperties().at(0).color == 2, "Periodic layer coverage missed a transition");
        for (int variant = 0; variant < 4; ++variant)
        {
            auto modified = settings();
            modified.colorTransitions.at(0).targetColor = 1;
            auto region = layer(2);
            if (variant == 0)
            {
                region.shape = RECTANGULAR_LAYER;
                region.coreRect = {2, 2};
            }
            else if (variant == 1)
            {
                region.opacity = 1 - 0.00005f;
            }
            else if (variant == 2)
            {
                region.opacity = 1 - 0.0002f;
            }
            else
            {
                region.coreRadius = 1;
                region.fadeoutRadius = 5;
            }
            modified.layers = {region};
            MetalPhysics physics(modified);
            upload(physics, 1, FREE_CELL_PARTICLE, 0, variant == 3 ? Float2{41.5f, 40} : Float2{40, 40});
            physics.step();
            require(physics.getParticleProperties().at(0).color == (variant < 2 ? 2u : 1u), "Opacity or fadeout coverage used the wrong transition rule");
        }
    }

    void movingCoverageUsesAdvancedObjectsAndOriginalLayerPositions()
    {
        auto config = settings();
        config.timestepSize = 1;
        config.maxVelocity = 10;
        config.colorTransitions.at(0).duration = std::numeric_limits<int>::max();
        auto region = layer(2);
        region.coreRadius = 1;
        region.velocity = {4, 0};
        config.layers = {region};
        MetalPhysics movingLayer(config);
        upload(movingLayer, 1, FREE_CELL_PARTICLE, 0, {44, 40});
        movingLayer.step();
        require(movingLayer.getParticleProperties().at(0).color == 0, "A layer moved before color lookup");
        movingLayer.step();
        require(movingLayer.getParticleProperties().at(0).color == 2, "The moved layer did not affect the next timestep");
        config.layers.at(0).position = {44, 40};
        config.layers.at(0).velocity = {};
        MetalPhysics movingObject(config);
        upload(movingObject, 1, FREE_CELL_PARTICLE, 0, {40, 40}, {4, 0});
        movingObject.step();
        near(movingObject.getParticles().at(0).position.x, 44);
        require(movingObject.getParticleProperties().at(0).color == 2, "Color lookup used the object's pre-movement position");
    }

    void radiationUsesTheOriginalColorAndObservesTheAgeReset()
    {
        auto config = settings();
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(0.1f);
        MetalPhysics physics(config);
        upload(physics, 2);
        physics.step();
        require(physics.getEnergyParticles().size() == 1 && physics.getEnergyParticles().at(0).color == 0, "Radiation used the post-aging color");
        require(physics.getParticleProperties().at(0).color == 3 && physics.getObjectEnergies().at(0).age == 0, "The donor did not transition after radiation");
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Radiation ignored the reset age on the next timestep");
        physics.step();
        require(physics.getEnergyParticles().size() == 2 && physics.getEnergyParticles().at(1).color == 3, "Later radiation did not use the new color");
    }

    void absorptionUsesTheOriginalReceiverColorThenTheNewColor()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0);
        config.radiationAbsorption.at(0) = 0.25f;
        config.radiationAbsorption.at(3) = 1;
        MetalPhysics physics(config);
        upload(physics);
        physics.setEnergyParticles(std::array{EnergyParticle{{40.1f, 40.1f}, {}, 10, 0}}, std::array<UInt64, 1>{900});
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 1002.5f);
        near(physics.getEnergyParticles().at(0).energy, 7.5f);
        require(physics.getParticleProperties().at(0).color == 3, "Absorption prevented the later color transition");
        physics.setEnergyParticles(std::array{EnergyParticle{{40.1f, 40.1f}, {}, 10, 0}}, std::array<UInt64, 1>{901});
        physics.step();
        require(physics.getEnergyParticles().empty(), "The new receiver color did not enable full absorption");
        near(physics.getObjectEnergies().at(0).energy, 1012.5f);
    }

    void convertedNewbornsWaitAndBatchingKeepsColorAndAge()
    {
        auto config = settings();
        config.enableEnergyTransformation = true;
        MetalPhysics newborn(config);
        newborn.setEnergyParticles(std::array{EnergyParticle{{40, 40}, {}, 100, 0}});
        newborn.step();
        require(newborn.getParticleProperties().at(0).color == 0 && newborn.getObjectEnergies().at(0).age == 0, "A converted newborn aged or changed color immediately");
        newborn.step();
        require(newborn.getParticleProperties().at(0).color == 0 && newborn.getObjectEnergies().at(0).age == 1, "A newborn skipped the strict duration");
        newborn.step();
        require(newborn.getParticleProperties().at(0).color == 3 && newborn.getObjectEnergies().at(0).age == 0, "A converted cell did not enter color aging");
        config.colorTransitions.at(3) = {3, 1};
        MetalPhysics batched(config);
        MetalPhysics single(config);
        std::vector particles(1025, Particle{{40, 40}, {}, 0, 0, 0, 0});
        std::vector properties(1025, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0});
        std::vector<ObjectEnergy> energies;
        for (UInt i = 0; i < 1025; ++i)
        {
            energies.push_back({100, 0, 0, i % 7, UInt64(i + 1)});
        }
        batched.setParticles(particles, {}, properties, energies);
        single.setParticles(particles, {}, properties, energies);
        batched.step(20);
        for (int i = 0; i < 20; ++i)
        {
            single.step();
        }
        auto firstProperties = batched.getParticleProperties();
        auto secondProperties = single.getParticleProperties();
        auto firstEnergies = batched.getObjectEnergies();
        auto secondEnergies = single.getObjectEnergies();
        for (std::size_t i = 0; i < particles.size(); ++i)
        {
            require(firstProperties.at(i).color == 1 && firstProperties.at(i).color == secondProperties.at(i).color
                    && firstEnergies.at(i).age == secondEnergies.at(i).age,
                "Color aging changed across batched steps or threadgroups");
        }
    }

    void disabledTransitionsStillAgeAndInvalidTargetsFail()
    {
        auto config = settings();
        config.enableColorTransitions = false;
        config.layers = {layer()};
        MetalPhysics disabled(config);
        upload(disabled);
        disabled.step();
        require(disabled.getParticleProperties().at(0).color == 0 && disabled.getObjectEnergies().at(0).age == 2, "Disabling transitions also disabled aging");
        for (int invalid = 0; invalid < 2; ++invalid)
        {
            auto bad = config;
            if (invalid == 0)
            {
                bad.colorTransitions.at(0).targetColor = COLOR_COUNT;
            }
            else
            {
                bad.layers.at(0).colorTransitions.at(0).targetColor = std::numeric_limits<UInt>::max();
            }
            bool rejected = false;
            try
            {
                MetalPhysics physics(bad);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "An invalid transition target was accepted");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"strict thresholds and one transition", strictThresholdsResetAgeAndApplyOneRulePerFrame},
        {"aging eligibility", staticSolidsAndFluidsKeepTheirAgeAndColor},
        {"disabled durations and age boundaries", disabledRulesAndUnsignedAgeBoundariesArePreserved},
        {"first covered transition layer", firstFullyCoveredLayerWinsAndDisabledDurationBlocksFallback},
        {"periodic and faded coverage", coverageHonorsPeriodicGeometryOpacityAndFadeout},
        {"moving coverage order", movingCoverageUsesAdvancedObjectsAndOriginalLayerPositions},
        {"radiation color and age ordering", radiationUsesTheOriginalColorAndObservesTheAgeReset},
        {"absorption receiver color ordering", absorptionUsesTheOriginalReceiverColorThenTheNewColor},
        {"newborns and batched aging", convertedNewbornsWaitAndBatchingKeepsColorAndAge},
        {"disabled transitions and invalid targets", disabledTransitionsStillAgeAndInvalidTargetsFail}};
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
    std::cout << passed << '/' << tests.size() << " Metal aging tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
