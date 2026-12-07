#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalRandom.h>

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
        result.enableCellAging = true;
        result.radiationProbability = 1;
        result.radiationType1Strength.fill(0.1f);
        return result;
    }

    void upload(MetalPhysics& physics, UInt type, ObjectEnergy energy, UInt flags = 0, UInt color = 0, Float2 velocity = {})
    {
        physics.setParticles(std::array{Particle{{40, 40}, velocity, 0, flags, 0, 0}}, {},
            std::array{ParticleProperties{type, 0, 0, 0, color}}, std::array{energy});
    }

    void radiationPreservesPoolsAndMatchesEmissionFormula()
    {
        auto config = settings();
        config.radiationVelocityMultiplier = 1.3f;
        config.radiationType1MinimumAge.fill(3);
        config.radiationType2Strength.fill(0.2f);
        config.radiationType2Threshold.fill(80);
        MetalPhysics physics(config);
        upload(physics, CELL_PARTICLE, ObjectEnergy{60, 0, 100, 5, 77}, 0, 3, {0.4f, 0.2f});
        auto random = makeRandom(config.randomSeed ^ 77ull ^ 0x9e3779b97f4a7c15ull, 0);
        randomUnit(random);
        auto usableLoss = 0.3f * 100 * randomUnit(random) * 2;
        auto rawLoss = 0.1f * 60 * randomUnit(random) * 2;
        auto angle = randomUnit(random) * (2 * std::numbers::pi_v<float>);
        Float2 velocity{0.52f + std::sin(angle) * 0.5f, 0.26f - std::cos(angle) * 0.5f};
        auto speed = std::hypot(velocity.x, velocity.y);
        physics.step();
        auto objects = physics.getObjectEnergies();
        auto energies = physics.getEnergyParticles();
        require(energies.size() == 1 && physics.getEnergyIds() == std::vector<std::uint64_t>{78}, "Radiation did not allocate an energy particle after object IDs");
        near(objects.at(0).usableEnergy, 100 - usableLoss);
        near(objects.at(0).energy, 60 - rawLoss);
        require(objects.at(0).age == 6, "Radiation used or updated the wrong age");
        near(energies.at(0).energy, usableLoss + rawLoss);
        near(energies.at(0).velocity.x, velocity.x);
        near(energies.at(0).velocity.y, velocity.y);
        near(energies.at(0).position.x, 40 + velocity.x / speed * 1.5f - velocity.x);
        near(energies.at(0).position.y, 40 + velocity.y / speed * 1.5f - velocity.y);
        near(objects.at(0).energy + objects.at(0).usableEnergy + energies.at(0).energy, 160);
        require(energies.at(0).color == 3, "Radiation did not preserve object color");
    }

    void radiationExcludesStaticSolidsAndFluids()
    {
        for (auto type : {UInt(SOLID_PARTICLE), UInt(FLUID_PARTICLE), UInt(FREE_CELL_PARTICLE), UInt(CELL_PARTICLE)})
        {
            for (auto flags : {0u, UInt(STATIC_PARTICLE)})
            {
                MetalPhysics physics(settings());
                upload(physics, type, ObjectEnergy{100, ENERGY_DIGESTOR, 100, 5, 77}, flags);
                physics.step();
                auto eligible = flags == 0 && (type == FREE_CELL_PARTICLE || type == CELL_PARTICLE);
                require(physics.getEnergyParticles().size() == (eligible ? 1u : 0u), "Radiation eligibility differs from CUDA");
                auto object = physics.getObjectEnergies().at(0);
                require(object.age == (eligible ? 6u : 5u), "Static or non-cell objects aged");
                if (!eligible)
                {
                    near(object.energy, 100);
                    near(object.usableEnergy, 100);
                }
                if (type == FREE_CELL_PARTICLE)
                {
                    near(object.usableEnergy, 100);
                }
            }
        }
    }

    void radiationAgeAndEnergyThresholdsAreStrict()
    {
        auto config = settings();
        config.radiationType1MinimumAge.fill(5);
        MetalPhysics physics(config);
        upload(physics, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, 5, 77});
        physics.step();
        require(physics.getEnergyParticles().empty(), "Radiation accepted age equal to the minimum");
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Age advancement did not enable radiation");
        config.radiationType1Strength.fill(0);
        config.radiationType2Strength.fill(0.2f);
        config.radiationType2Threshold.fill(80);
        MetalPhysics threshold(config);
        upload(threshold, CELL_PARTICLE, ObjectEnergy{80, 0, 80, 0, 77});
        threshold.step();
        require(threshold.getEnergyParticles().empty(), "Radiation accepted energy equal to the type-two threshold");
        upload(threshold, CELL_PARTICLE, ObjectEnergy{80.01f, 0, 80, 0, 77});
        threshold.step();
        require(threshold.getEnergyParticles().size() == 1, "Type-two radiation incorrectly required mature age");
        near(threshold.getObjectEnergies().at(0).usableEnergy, 80);
        config.radiationType2Strength.fill(0);
        MetalPhysics wrap(config);
        upload(wrap, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, std::numeric_limits<UInt>::max(), 77});
        wrap.step();
        require(wrap.getObjectEnergies().at(0).age == 0, "Object age did not wrap as an unsigned counter");
    }

    void radiationLayersBlendInOrder()
    {
        auto config = settings();
        LayerSettings first;
        first.position = {40, 40};
        first.opacity = 0.5f;
        first.radiationEnabled = true;
        first.radiationStrength.fill(0.3f);
        auto second = first;
        second.radiationStrength.fill(0.6f);
        auto disabled = first;
        disabled.radiationEnabled = false;
        disabled.radiationStrength.fill(0);
        config.layers = {first, second, disabled};
        MetalPhysics physics(config);
        upload(physics, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, 5, 77});
        auto random = makeRandom(config.randomSeed ^ 77ull ^ 0x9e3779b97f4a7c15ull, 0);
        randomUnit(random);
        randomUnit(random);
        auto expected = std::min(0.4f * 100 * randomUnit(random) * 2, 99.0f);
        physics.step();
        near(physics.getEnergyParticles().at(0).energy, expected);
        near(physics.getObjectEnergies().at(0).energy, 100 - expected);
    }

    void newbornRadiationWaitsAndSharesIdsWithSplitting()
    {
        auto config = settings();
        config.radiationType1Strength.fill(1000);
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        MetalPhysics physics(config);
        upload(physics, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, 5, 77});
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Radiation newborn split in its birth timestep");
        near(physics.getEnergyParticles().at(0).energy, 99);
        physics.step();
        require(physics.getEnergyParticles().size() == 2, "Radiation newborn was not processed in the next timestep");
        MetalPhysics simultaneous(config);
        upload(simultaneous, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, 5, 77});
        simultaneous.setEnergyParticles(std::array{EnergyParticle{{80, 80}, {0, 0}, 80, 0}}, std::array<std::uint64_t, 1>{100});
        simultaneous.step();
        require(simultaneous.getEnergyIds() == std::vector<std::uint64_t>{100, 102, 101}, "Radiation and split births reused IDs");
        auto energies = simultaneous.getEnergyParticles();
        near(energies.at(0).energy, 40);
        near(energies.at(1).energy, 40);
        near(energies.at(2).energy, 99);
    }

    void multiBlockRadiationGrowsAndConservesEnergy()
    {
        auto config = settings();
        MetalPhysics physics(config);
        std::vector<Particle> objects;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> states;
        for (int i = 0; i < 1025; ++i)
        {
            objects.push_back({{float(i % 32) * 3 + 2, float(i / 32) * 3 + 2}, {0, 0}, 0, 0, 0, 0});
            properties.push_back({FREE_CELL_PARTICLE, 0, 0, 0});
            states.push_back({100, 0, 0, 5, std::uint64_t(10000 + i)});
        }
        physics.setParticles(objects, {}, properties, states);
        std::size_t previous = 0;
        for (int step = 0; step < 5; ++step)
        {
            physics.step();
            auto energies = physics.getEnergyParticles();
            require(energies.size() > previous + 900, "Radiation prefix scan or growth lost births");
            double total = 0;
            for (auto const& state : physics.getObjectEnergies())
            {
                total += state.energy;
            }
            for (auto const& energy : energies)
            {
                total += energy.energy;
            }
            require(std::abs(total - 102500) < 0.05, "Radiation did not conserve donor plus particle energy");
            auto ids = physics.getEnergyIds();
            std::sort(ids.begin(), ids.end());
            require(ids.front() > 11024 && std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "Radiation growth reused an entity ID");
            previous = energies.size();
        }
    }

    void radiationBatchingPreservesRandomStreams()
    {
        auto config = settings();
        config.radiationProbability = 0.3f;
        MetalPhysics first(config);
        MetalPhysics second(config);
        upload(first, CELL_PARTICLE, ObjectEnergy{100, 0, 100, 5, 77});
        upload(second, CELL_PARTICLE, ObjectEnergy{100, 0, 100, 5, 77});
        first.step(20);
        for (int i = 0; i < 20; ++i)
        {
            second.step();
        }
        require(first.getEnergyIds() == second.getEnergyIds(), "Radiation batching changed IDs");
        auto a = first.getEnergyParticles();
        auto b = second.getEnergyParticles();
        require(!a.empty() && a.size() == b.size(), "Radiation batching changed birth count");
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            near(a.at(i).energy, b.at(i).energy, 1.0e-7f);
            near(a.at(i).position.x, b.at(i).position.x, 1.0e-7f);
            near(a.at(i).position.y, b.at(i).position.y, 1.0e-7f);
        }
        near(first.getObjectEnergies().at(0).usableEnergy, second.getObjectEnergies().at(0).usableEnergy, 1.0e-7f);
    }

    void radiationIdExhaustionDoesNotDebitDonors()
    {
        auto config = settings();
        config.radiationType1Strength.fill(1000);
        MetalPhysics physics(config);
        upload(physics, FREE_CELL_PARTICLE, ObjectEnergy{100, 0, 0, 5, std::numeric_limits<std::uint64_t>::max()});
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getEnergyParticles().empty(), "Radiation reused exhausted IDs");
        near(physics.getObjectEnergies().at(0).energy, 100);
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"radiation formula and both pools", radiationPreservesPoolsAndMatchesEmissionFormula},
        {"radiation eligibility and static ages", radiationExcludesStaticSolidsAndFluids},
        {"strict age and energy thresholds", radiationAgeAndEnergyThresholdsAreStrict},
        {"ordered radiation layers", radiationLayersBlendInOrder},
        {"birth cadence and shared allocator", newbornRadiationWaitsAndSharesIdsWithSplitting},
        {"multi-block growth and conservation", multiBlockRadiationGrowsAndConservesEnergy},
        {"radiation stream batching", radiationBatchingPreservesRandomStreams},
        {"radiation ID exhaustion", radiationIdExhaustionDoesNotDebitDonors}};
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
    std::cout << passed << '/' << tests.size() << " Metal radiation tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
