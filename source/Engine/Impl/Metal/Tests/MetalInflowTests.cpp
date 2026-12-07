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
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings(float rate = 25, float pool = 100)
    {
        PhysicsSettings result;
        result.externalEnergy = pool;
        result.externalEnergyInflowForSources.at(0) = rate;
        SourceSettings source;
        source.position = {40, 40};
        source.relativeStrength = 1;
        result.sources = {source};
        return result;
    }

    void finitePoolCreatesParticlesAndPreservesTheirBirthFrame()
    {
        auto config = settings();
        config.timestepSize = 0.7f;
        MetalPhysics physics(config);
        physics.step();
        near(physics.getExternalEnergy(), 75);
        require(physics.getEnergyIds() == std::vector<UInt64>{1, 2}, "Inflow did not allocate initial IDs");
        auto born = physics.getEnergyParticles();
        for (auto const& particle : born)
        {
            near(particle.energy, 12.5f);
            Float2 delta{particle.position.x - 40, particle.position.y - 40};
            require(std::hypot(delta.x, delta.y) <= 1.0001f, "Inflow moved on its birth frame");
            near(delta.x * particle.velocity.y - delta.y * particle.velocity.x, 0);
        }
        physics.step();
        near(physics.getExternalEnergy(), 50);
        auto advanced = physics.getEnergyParticles();
        require(advanced.size() == 4, "Inflow did not append the second generation");
        for (std::size_t i = 0; i < born.size(); ++i)
        {
            near(advanced.at(i).position.x, born.at(i).position.x + born.at(i).velocity.x * config.timestepSize);
            near(advanced.at(i).position.y, born.at(i).position.y + born.at(i).velocity.y * config.timestepSize);
        }
    }

    void partialGrantsDrainThePoolAndEmptyPoolsStopEmitting()
    {
        auto config = settings(25, 7.5f);
        MetalPhysics physics(config);
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Partial inflow used the requested population");
        near(physics.getEnergyParticles().at(0).energy, 7.5f);
        near(physics.getExternalEnergy(), 0, 0);
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "An empty pool continued emitting");
        MetalPhysics empty(settings(25, 0));
        empty.step();
        require(empty.getEnergyParticles().empty(), "An initially empty pool emitted energy");
    }

    void ratesUseSourceWeightsAndColorsWithoutNormalization()
    {
        auto config = settings(11, 1000);
        config.externalEnergyInflowForSources.at(3) = 45.5f;
        config.sources.at(0).relativeStrength = 0.2f;
        auto second = config.sources.at(0);
        second.position = {90, 90};
        second.relativeStrength = 0.3f;
        second.shape = RECTANGULAR_SOURCE;
        second.rect = {8, 4};
        second.angleEnabled = true;
        second.angle = 90;
        config.sources.push_back(second);
        MetalPhysics physics(config);
        physics.step();
        auto particles = physics.getEnergyParticles();
        require(particles.size() == 4, "Weighted inflow produced the wrong population");
        float requested = 0;
        for (std::size_t source = 0; source < 2; ++source)
        {
            for (std::size_t colorIndex = 0; colorIndex < 2; ++colorIndex)
            {
                auto color = colorIndex == 0 ? 0u : 3u;
                auto amount = config.externalEnergyInflowForSources.at(color) * config.sources.at(source).relativeStrength;
                requested += amount;
                auto const& particle = particles.at(source * 2 + colorIndex);
                require(particle.color == color, "Source inflow lost its color");
                near(particle.energy, amount);
                require(std::abs(particle.position.x - config.sources.at(source).position.x) < 5, "Source inflow used the wrong source");
                if (source == 1)
                {
                    near(particle.velocity.y, 0);
                    require(particle.velocity.x >= 0.5f && particle.velocity.x <= 1, "Fixed inflow angle was ignored");
                }
            }
        }
        near(physics.getExternalEnergy(), 1000 - requested);
    }

    void unlimitedPoolRetainsItsSentinelAndCapsParticleCount()
    {
        auto config = settings(12345, std::numeric_limits<float>::max());
        MetalPhysics physics(config);
        physics.step();
        require(physics.getEnergyParticles().size() == 1000, "Inflow did not cap a source/color request at 1000 particles");
        near(physics.getExternalEnergy(), config.externalEnergy, 0);
        for (auto const& particle : physics.getEnergyParticles())
        {
            near(particle.energy, 12.345f, 1.0e-6f);
        }
        config.externalEnergyInflowForSources.at(0) = 1.0e30f;
        MetalPhysics large(config);
        large.step();
        require(large.getEnergyParticles().size() == 1000, "Large finite inflow differs from the CUDA particle cap");
    }

    void allSourcesAndColorsReceiveIndependentRequests()
    {
        auto config = settings(0, std::numeric_limits<float>::max());
        config.externalEnergyInflowForSources.fill(0.1f);
        config.sources.resize(SOURCE_LIMIT, config.sources.at(0));
        for (UInt i = 0; i < SOURCE_LIMIT; ++i)
        {
            config.sources.at(i).position = {float(i * 3), 40};
        }
        MetalPhysics physics(config);
        physics.step();
        auto particles = physics.getEnergyParticles();
        require(particles.size() == SOURCE_LIMIT * COLOR_COUNT, "Inflow lost a source/color task");
        for (UInt i = 0; i < particles.size(); ++i)
        {
            require(particles.at(i).color == i % COLOR_COUNT, "Inflow task lookup crossed a color range");
            near(particles.at(i).energy, 0.1f);
        }
    }

    void strictCutoffsPreserveCudaDebitAndEmissionRules()
    {
        auto config = settings(0.0001f, 1);
        MetalPhysics exact(config);
        exact.step();
        require(exact.getEnergyParticles().size() == 1, "The exact inflow cutoff was rejected");
        near(exact.getEnergyParticles().at(0).energy, 0.0001f, 0);
        config.externalEnergyInflowForSources.at(0) = std::nextafter(0.0001f, 0.0f);
        MetalPhysics below(config);
        below.step();
        require(below.getEnergyParticles().empty(), "Inflow below the request cutoff emitted a particle");
        near(below.getExternalEnergy(), 1, 0);
        config.externalEnergyInflowForSources.fill(1.0e-6f);
        config.sources.at(0).relativeStrength = 1000;
        MetalPhysics total(config);
        total.step();
        require(total.getEnergyParticles().empty(), "The total-rate cutoff was evaluated after source weighting");
        config = settings(1, 0.00005f);
        MetalPhysics tiny(config);
        tiny.step();
        require(tiny.getEnergyParticles().empty(), "A tiny granted amount created a particle");
        near(tiny.getExternalEnergy(), 0, 0);
    }

    void disablingLayersUseTheSourcePositionBeforeMotion()
    {
        auto config = settings(10);
        config.timestepSize = 1;
        config.sources.at(0).position = {5, 5};
        config.sources.at(0).velocity = {4, 0};
        LayerSettings layer;
        layer.position = {5, 5};
        layer.coreRadius = 1;
        layer.fadeoutRadius = 0;
        layer.disableRadiationSources = true;
        config.layers = {layer};
        MetalPhysics physics(config);
        physics.step();
        require(physics.getEnergyParticles().empty() && physics.getActiveSourceFlags().at(0) == 0, "A covered source emitted energy");
        near(physics.getExternalEnergy(), 100, 0);
        physics.step();
        require(physics.getEnergyParticles().size() == 1 && physics.getActiveSourceFlags().at(0) == 1, "A moving source did not leave the disabling layer");
        auto photon = physics.getEnergyParticles().at(0);
        require(photon.position.x >= 8 && photon.position.x <= 10, "Inflow sampled the advanced source position");
        near(physics.getSourcePositions().at(0).x, 13);
    }

    void sameFrameBackflowCanFundInflowWithoutNewbornInteractions()
    {
        auto config = settings(99, 0);
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(1000000);
        config.externalEnergyBackflowFactor.fill(1);
        config.enableEnergyAbsorption = true;
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        config.particleSplitEnergy.fill(1);
        config.sources.at(0).shape = RECTANGULAR_SOURCE;
        config.sources.at(0).rect = {0, 0};
        config.sources.at(0).angleEnabled = true;
        config.sources.at(0).angle = 90;
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0, 0, 5, 1}});
        physics.step();
        auto photons = physics.getEnergyParticles();
        require(photons.size() == 9, "Same-frame recirculation lost energy or processed newborn particles");
        near(physics.getObjectEnergies().at(0).energy, 1);
        near(physics.getExternalEnergy(), 0, 0);
        for (auto const& photon : photons)
        {
            near(photon.energy, 11);
            near(photon.position.x, 40);
        }
    }

    void radiationSplittingAndInflowShareTheIdRange()
    {
        auto config = settings(25, 0);
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(1000000);
        config.externalEnergyBackflowFactor.fill(0.5f);
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{40, 40}, {}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0, 0, 5, 77}});
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {}, 100, 0}}, std::array<UInt64, 1>{500});
        physics.step();
        auto ids = physics.getEnergyIds();
        std::sort(ids.begin(), ids.end());
        require(ids == std::vector<UInt64>{500, 501, 502, 503, 504}, "Radiation, splitting, and inflow reused or skipped an ID");
        near(physics.getExternalEnergy(), 24.5f);
        double total = physics.getObjectEnergies().at(0).energy + physics.getExternalEnergy();
        for (auto const& photon : physics.getEnergyParticles())
        {
            total += photon.energy;
        }
        near(float(total), 200);
    }

    void idExhaustionDoesNotDebitAnUnpublishedGrant()
    {
        auto config = settings();
        MetalPhysics physics(config);
        physics.setEnergyParticles({}, {}, std::numeric_limits<UInt64>::max());
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getEnergyParticles().empty(), "Inflow published an exhausted ID range");
        near(physics.getExternalEnergy(), 100, 0);
        config.externalEnergyInflowForSources.at(0) = 10;
        MetalPhysics last(config);
        last.setEnergyParticles({}, {}, std::numeric_limits<UInt64>::max());
        last.step();
        require(last.getEnergyIds() == std::vector<UInt64>{std::numeric_limits<UInt64>::max()}, "Inflow rejected the final available ID");
        rejected = false;
        try
        {
            last.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && last.getEnergyIds().size() == 1, "Inflow wrapped the entity ID allocator");
        near(last.getExternalEnergy(), 90, 0);
    }

    void batchingAndGrowthPreserveParticleStreams()
    {
        auto config = settings(25, 1000);
        MetalPhysics batched(config);
        MetalPhysics single(config);
        batched.step(10);
        for (int i = 0; i < 10; ++i)
        {
            single.step();
        }
        require(batched.getEnergyIds() == single.getEnergyIds() && batched.getEnergyIds().size() == 20, "Inflow growth or batching changed IDs");
        near(batched.getExternalEnergy(), 750, 0);
        auto first = batched.getEnergyParticles();
        auto second = single.getEnergyParticles();
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            near(first.at(i).position.x, second.at(i).position.x, 0);
            near(first.at(i).position.y, second.at(i).position.y, 0);
            near(first.at(i).velocity.x, second.at(i).velocity.x, 0);
            near(first.at(i).energy, second.at(i).energy, 0);
        }
    }

    void invalidRatesAndOverflowedRequestsAreRejected()
    {
        for (auto value : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        {
            auto config = settings(value);
            bool rejected = false;
            try
            {
                MetalPhysics physics(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "An invalid source inflow rate was accepted");
        }
        auto config = settings(std::numeric_limits<float>::max());
        config.sources.at(0).relativeStrength = 2;
        bool rejected = false;
        try
        {
            MetalPhysics physics(config);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "An overflowing source inflow request was accepted");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"finite pool and birth cadence", finitePoolCreatesParticlesAndPreservesTheirBirthFrame},
        {"partial and empty grants", partialGrantsDrainThePoolAndEmptyPoolsStopEmitting},
        {"weighted color requests", ratesUseSourceWeightsAndColorsWithoutNormalization},
        {"unlimited pool and particle cap", unlimitedPoolRetainsItsSentinelAndCapsParticleCount},
        {"all source/color tasks", allSourcesAndColorsReceiveIndependentRequests},
        {"inflow cutoffs", strictCutoffsPreserveCudaDebitAndEmissionRules},
        {"moving disabled source", disablingLayersUseTheSourcePositionBeforeMotion},
        {"same-frame energy recirculation", sameFrameBackflowCanFundInflowWithoutNewbornInteractions},
        {"shared birth ID range", radiationSplittingAndInflowShareTheIdRange},
        {"exhausted grant rollback", idExhaustionDoesNotDebitAnUnpublishedGrant},
        {"growth and batching", batchingAndGrowthPreserveParticleStreams},
        {"invalid inflow settings", invalidRatesAndOverflowedRequestsAreRejected}};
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
    std::cout << passed << '/' << tests.size() << " Metal inflow tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
