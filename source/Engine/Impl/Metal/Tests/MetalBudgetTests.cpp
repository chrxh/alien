#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalRandom.h>

#include <array>
#include <algorithm>
#include <bit>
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
        result.enableRadiation = true;
        result.radiationProbability = 1;
        result.radiationType1Strength.fill(1000000);
        return result;
    }

    void upload(MetalPhysics& physics, UInt count, float energy = 100)
    {
        std::vector particles(count, Particle{{40, 40}, {}, 0, 0, 0, 0});
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        for (UInt i = 0; i < count; ++i)
        {
            properties.push_back({FREE_CELL_PARTICLE, 0, 0, 0, i % COLOR_COUNT});
            energies.push_back({energy, 0, 0, 5, UInt64(i + 1)});
        }
        physics.setParticles(particles, {}, properties, energies);
    }

    void backflowUsesColorAndCombinesBothPools()
    {
        auto config = settings();
        config.externalEnergy = 7;
        config.externalEnergyBackflowFactor.at(3) = 0.25f;
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{CELL_PARTICLE, 0, 0, 0, 3}}, std::array{ObjectEnergy{100, 0, 200, 5, 77}});
        physics.step();
        auto object = physics.getObjectEnergies().at(0);
        near(object.energy, 1);
        near(object.usableEnergy, 1);
        near(physics.getExternalEnergy(), 7 + 298 * 0.25f);
        near(physics.getEnergyParticles().at(0).energy, 298 * 0.75f);
        near(object.energy + object.usableEnergy + physics.getEnergyParticles().at(0).energy + physics.getExternalEnergy(), 307);
        config.externalEnergyBackflowFactor.fill(0);
        config.externalEnergyBackflowFactor.at(2) = 1;
        MetalPhysics color(config);
        upload(color, 1);
        color.step();
        near(color.getExternalEnergy(), 7);
        near(color.getEnergyParticles().at(0).energy, 99);
    }

    void fullBackflowReturnsEnergyWithoutAllocatingIds()
    {
        auto config = settings();
        config.externalEnergyBackflowFactor.fill(1);
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}},
            std::array{ObjectEnergy{100, 0, 0, 5, std::numeric_limits<UInt64>::max()}});
        physics.step();
        require(physics.getEnergyParticles().empty(), "Full backflow allocated a particle");
        near(physics.getExternalEnergy(), 99);
        near(physics.getObjectEnergies().at(0).energy, 1);
    }

    void capAcceptsWholeCreditsAndKeepsDoublePrecisionWithinFrame()
    {
        auto config = settings();
        config.externalEnergy = 16777216;
        config.externalEnergyBackflowLimit = 16777218;
        config.externalEnergyBackflowFactor.fill(1);
        MetalPhysics physics(config);
        upload(physics, 3, 2);
        physics.step();
        near(physics.getExternalEnergy(), 16777218, 0);
        require(physics.getEnergyParticles().size() == 1, "Backflow cap clipped or lost whole-credit rejection");
        near(physics.getEnergyParticles().at(0).energy, 1);
        config.externalEnergyBackflowLimit = 16777216;
        MetalPhysics full(config);
        upload(full, 1, 2);
        full.step();
        near(full.getExternalEnergy(), 16777216, 0);
        near(full.getEnergyParticles().at(0).energy, 1);
    }

    void manySmallCreditsAccumulateBeforeFrameRounding()
    {
        auto config = settings();
        config.externalEnergy = 16777216;
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics physics(config);
        upload(physics, 1025, 2);
        physics.step();
        double expected = config.externalEnergy;
        for (auto const& photon : physics.getEnergyParticles())
        {
            near(photon.energy, 0.75f);
            expected += 0.25;
        }
        near(physics.getExternalEnergy(), float(expected), 0);
        require(expected > config.externalEnergy + 250, "Small-credit test emitted too few events");
    }

    void rejectedCreditsPreserveTheCudaAddThenRefundRounding()
    {
        auto config = settings();
        config.externalEnergy = 1;
        config.externalEnergyBackflowLimit = 1;
        config.externalEnergyBackflowFactor.fill(1);
        MetalPhysics physics(config);
        upload(physics, 1, 1.0e30f);
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Rejected backflow changed particle creation");
        near(physics.getExternalEnergy(), 0, 0);
    }

    void subThresholdRadiationStillCreditsThePool()
    {
        auto config = settings();
        config.radiationType1Strength.fill(1.0e-8f);
        config.externalEnergyBackflowFactor.fill(1);
        MetalPhysics physics(config);
        upload(physics, 1);
        auto random = makeRandom(config.randomSeed ^ 1ull ^ 0x9e3779b97f4a7c15ull, 0);
        randomUnit(random);
        randomUnit(random);
        auto loss = 1.0e-8f * 100.0f * randomUnit(random) * 2.0f;
        physics.step();
        require(physics.getEnergyParticles().empty(), "Tiny radiation allocated a particle");
        require(loss > 0 && loss < 1.0e-4f, "Tiny radiation fixture is invalid");
        near(physics.getExternalEnergy(), loss, 1.0e-12f);
    }

    void exhaustedIdsRollbackPoolAndDonorTogether()
    {
        auto config = settings();
        config.externalEnergy = 17;
        config.externalEnergyBackflowFactor.fill(0.25f);
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}},
            std::array{ObjectEnergy{100, 0, 0, 5, std::numeric_limits<UInt64>::max()}});
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getEnergyParticles().empty(), "Exhausted IDs were not rejected");
        near(physics.getExternalEnergy(), 17);
        near(physics.getObjectEnergies().at(0).energy, 100);
    }

    void budgetRoundsBetweenFramesAndPreservesStepBatching()
    {
        auto config = settings();
        config.radiationType1Strength.fill(0.1f);
        config.externalEnergy = 100000;
        config.externalEnergyBackflowFactor.fill(0.3f);
        MetalPhysics batched(config);
        MetalPhysics single(config);
        upload(batched, 1);
        upload(single, 1);
        batched.step(10);
        double expected = config.externalEnergy;
        float previous = 100;
        for (int i = 0; i < 10; ++i)
        {
            auto before = single.getEnergyParticles();
            single.step();
            auto after = single.getEnergyParticles();
            auto random = makeRandom(config.randomSeed ^ 1ull ^ 0x9e3779b97f4a7c15ull, 0);
            for (int frame = 0; frame < i; ++frame)
            {
                for (int draw = 0; draw < 4; ++draw)
                {
                    randomUnit(random);
                }
            }
            randomUnit(random);
            randomUnit(random);
            auto loss = std::max(std::min(0.1f * previous * randomUnit(random) * 2.0f, previous - 1), 0.0f);
            expected = double(float(expected + double(loss * 0.3f)));
            near(single.getExternalEnergy(), float(expected), 0);
            require(after.size() == before.size() + 1, "Budget batching fixture stopped emitting");
            previous = single.getObjectEnergies().at(0).energy;
        }
        near(batched.getExternalEnergy(), single.getExternalEnergy(), 0);
        require(batched.getEnergyIds() == single.getEnergyIds(), "Budget batching changed IDs");
        near(batched.getObjectEnergies().at(0).energy, single.getObjectEnergies().at(0).energy, 0);
    }

    void invalidBudgetSettingsAreRejected()
    {
        auto config = settings();
        auto rejects = [&]
        {
            bool rejected = false;
            try
            {
                MetalPhysics physics(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid external-energy settings were accepted");
        };
        for (float value : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            config.externalEnergy = value;
            rejects();
            config.externalEnergy = 0;
            config.externalEnergyBackflowLimit = value;
            rejects();
            config.externalEnergyBackflowLimit = std::numeric_limits<float>::max();
        }
        for (float value : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()})
        {
            config.externalEnergyBackflowFactor.at(0) = value;
            rejects();
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"backflow color and both pools", backflowUsesColorAndCombinesBothPools},
        {"full backflow without particle IDs", fullBackflowReturnsEnergyWithoutAllocatingIds},
        {"whole-credit cap with double precision", capAcceptsWholeCreditsAndKeepsDoublePrecisionWithinFrame},
        {"small-credit accumulation", manySmallCreditsAccumulateBeforeFrameRounding},
        {"add-then-refund rounding", rejectedCreditsPreserveTheCudaAddThenRefundRounding},
        {"sub-threshold radiation backflow", subThresholdRadiationStillCreditsThePool},
        {"budget and donor rollback", exhaustedIdsRollbackPoolAndDonorTogether},
        {"frame rounding and batching", budgetRoundsBetweenFramesAndPreservesStepBatching},
        {"invalid budget settings", invalidBudgetSettingsAreRejected}};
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
    std::cout << passed << '/' << tests.size() << " Metal budget tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
