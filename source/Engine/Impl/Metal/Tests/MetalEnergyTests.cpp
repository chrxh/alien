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
        result.timestepSize = 1;
        result.enableAngularForces = false;
        return result;
    }

    std::vector<Particle> wall(float x = 20, float velocity = 0, UInt flags = STATIC_PARTICLE)
    {
        return {Particle{{x, 18.5f}, {velocity, 0}, 1, flags, 0, 1}, Particle{{x, 21.5f}, {velocity, 0}, 1, flags, 1, 1}};
    }

    std::vector<Connection> wallConnections()
    {
        return {Connection{1, 3, 360}, Connection{0, 3, 360}};
    }

    void ballisticMotionWrapsAndPreservesEnergy()
    {
        auto config = settings();
        config.maxVelocity = 0.1f;
        config.friction = 1;
        config.externalAcceleration = {10, 10};
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{127, 1}, {3, -2}, 7, 9}});
        physics.step(3);
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 8);
        near(energy.position.y, 123);
        near(energy.velocity.x, 3);
        near(energy.velocity.y, -2);
        near(energy.energy, 7);
        require(energy.color == 9 && physics.getTimestep() == 3, "Energy metadata or timestep changed");
        physics.setEnergyParticles({});
        physics.step();
        require(physics.getEnergyParticles().empty(), "Empty upload did not clear energies");
    }

    void reflectsFromEitherSideOfSolidBonds()
    {
        for (auto side : {-1.0f, 1.0f})
        {
            MetalPhysics physics(settings());
            physics.setParticles(wall(), wallConnections());
            physics.setEnergyParticles(std::array{EnergyParticle{{20 + side * 1.5f, 20}, {-side, 0}, 10, 0}});
            physics.step(2);
            auto energy = physics.getEnergyParticles().at(0);
            near(energy.position.x, 20 + side * 0.51f);
            near(energy.position.y, 20);
            near(energy.velocity.x, side);
            near(energy.energy, 10);
        }
    }

    void reflectsAcrossPeriodicBoundary()
    {
        MetalPhysics physics(settings());
        physics.setParticles(wall(0), wallConnections());
        physics.setEnergyParticles(std::array{EnergyParticle{{126.5f, 20}, {1, 0}, 10, 0}});
        physics.step(2);
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 127.49f);
        near(energy.velocity.x, -1);
    }

    void movingWallUsesRelativeVelocity()
    {
        for (auto flags : {0u, UInt(STATIC_PARTICLE)})
        {
            MetalPhysics physics(settings());
            physics.setParticles(wall(20, 0.4f, flags), wallConnections());
            physics.setEnergyParticles(std::array{EnergyParticle{{18.5f, 20}, {1, 0}, 10, 0}});
            physics.step(3);
            auto energy = physics.getEnergyParticles().at(0);
            near(energy.position.x, 20.89f);
            near(energy.velocity.x, -0.2f);
        }
    }

    void movingWallPushesStationaryEnergy()
    {
        MetalPhysics physics(settings());
        physics.setParticles(wall(19.8f, 0.4f, 0), wallConnections());
        physics.setEnergyParticles(std::array{EnergyParticle{{20.5f, 20}, {0, 0}, 10, 0}});
        physics.step(2);
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 20.71f);
        near(energy.velocity.x, 0.8f);
    }

    void diagonalBondReflectsNormalComponent()
    {
        MetalPhysics physics(settings());
        auto particles = wall();
        particles.at(0).position = {19, 19};
        particles.at(1).position = {21, 21};
        physics.setParticles(particles, wallConnections());
        physics.setEnergyParticles(std::array{EnergyParticle{{18.5f, 20}, {1, 0}, 10, 0}});
        physics.step(2);
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 20 - 0.01f / std::sqrt(2.0f));
        near(energy.position.y, 20.5f + 0.01f / std::sqrt(2.0f));
        near(energy.velocity.x, 0);
        near(energy.velocity.y, 1);
    }

    void fastEnergyDoesNotTunnelOrUseObjectVelocityClamp()
    {
        MetalPhysics physics(settings());
        physics.setParticles(wall(), wallConnections());
        physics.setEnergyParticles(std::array{EnergyParticle{{17.5f, 20}, {3, 0}, 10, 0}});
        physics.step();
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 19.49f);
        near(energy.velocity.x, -3);
    }

    void onlyConnectionsBetweenSolidsReflectEnergy()
    {
        for (auto type : {UInt(FLUID_PARTICLE), UInt(FREE_CELL_PARTICLE), UInt(CELL_PARTICLE)})
        {
            MetalPhysics physics(settings());
            std::array properties{ParticleProperties{SOLID_PARTICLE, 0, 0, 0}, ParticleProperties{type, 0, 0, 0}};
            physics.setParticles(wall(), wallConnections(), properties);
            physics.setEnergyParticles(std::array{EnergyParticle{{18.5f, 20}, {1, 0}, 10, 0}});
            physics.step(2);
            near(physics.getEnergyParticles().at(0).position.x, 20.5f);
        }
        MetalPhysics physics(settings());
        auto particles = wall();
        for (auto& particle : particles)
        {
            particle.connectionStart = 0;
            particle.connectionCount = 0;
        }
        physics.setParticles(particles);
        physics.setEnergyParticles(std::array{EnergyParticle{{18.5f, 20}, {1, 0}, 10, 0}});
        physics.step(2);
        near(physics.getEnergyParticles().at(0).position.x, 20.5f);
    }

    void stopsAfterThreeBouncesLikeCuda()
    {
        MetalPhysics physics(settings());
        auto particles = wall();
        auto second = wall(21);
        for (auto& particle : second)
        {
            particle.connectionStart += 2;
        }
        particles.insert(particles.end(), second.begin(), second.end());
        std::vector connections{Connection{1, 3, 360}, Connection{0, 3, 360}, Connection{3, 3, 360}, Connection{2, 3, 360}};
        physics.setParticles(particles, connections);
        physics.setEnergyParticles(std::array{EnergyParticle{{20.5f, 20}, {10, 0}, 10, 0}});
        physics.step();
        auto energy = physics.getEnergyParticles().at(0);
        near(energy.position.x, 20.99f);
        near(energy.velocity.x, -10);
    }

    void handlesMultipleThreadgroupsAndRejectsInvalidInput()
    {
        MetalPhysics physics(settings());
        std::vector<EnergyParticle> energies;
        for (int i = 0; i < 513; ++i)
        {
            energies.push_back({{float(i % 100), float(i / 100)}, {1, 2}, float(i + 1), UInt(i % COLOR_COUNT)});
        }
        physics.setEnergyParticles(energies);
        physics.step();
        auto output = physics.getEnergyParticles();
        require(output.size() == energies.size(), "Energy count changed");
        for (std::size_t i = 0; i < output.size(); ++i)
        {
            near(output.at(i).position.x, energies.at(i).position.x + 1);
            near(output.at(i).position.y, energies.at(i).position.y + 2);
            near(output.at(i).energy, energies.at(i).energy);
        }
        for (auto invalid : {EnergyParticle{{0, 0}, {0, 0}, -1, 0}, EnergyParticle{{0, 0}, {0, 0}, 1, COLOR_COUNT},
            EnergyParticle{{0, 0}, {std::numeric_limits<float>::infinity(), 0}, 1, 0}})
        {
            bool rejected = false;
            try
            {
                physics.setEnergyParticles(std::array{invalid});
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected && physics.getEnergyParticles().size() == energies.size(), "Invalid upload changed energy storage");
        }
    }

    void mergesEnergyAndWeightedMomentumWithStableIds()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{10.1f, 10}, {0.2f, 0}, 2, 3}, EnergyParticle{{10.4f, 10}, {-0.1f, 0}, 6, 4}},
            std::array<std::uint64_t, 2>{900000000001ull, 900000000002ull});
        physics.step();
        auto energies = physics.getEnergyParticles();
        require(energies.size() == 1, "Overlapping energies did not merge");
        near(energies.at(0).energy, 8);
        near(energies.at(0).velocity.x, -0.025f);
        require(energies.at(0).color == 4 && physics.getEnergyIds() == std::vector<std::uint64_t>{900000000002ull}, "Merged target metadata changed");
        auto x = energies.at(0).position.x;
        physics.step(3);
        near(physics.getEnergyParticles().at(0).position.x, x - 0.075f);
        near(physics.getEnergyParticles().at(0).energy, 8);
    }

    void mergeUsesPreMovementGridAndStrictDistance()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{9.9f, 10}, {0, 0}, 2, 0}, EnergyParticle{{10.1f, 10}, {0, 0}, 6, 0}});
        physics.step();
        require(physics.getEnergyParticles().size() == 2, "Merge searched a neighboring old grid cell");
        physics.setEnergyParticles(std::array{EnergyParticle{{9.9f, 10}, {0.3f, 0}, 2, 0}, EnergyParticle{{10.4f, 10}, {0, 0}, 6, 0}});
        physics.step();
        require(physics.getEnergyParticles().size() == 1, "Moving energy did not enter its target's old grid cell");
        physics.setEnergyParticles(std::array{EnergyParticle{{10.1f, 10.1f}, {0, 0}, 2, 0}, EnergyParticle{{10.6f, 10.6f}, {0, 0}, 6, 0}});
        physics.step();
        require(physics.getEnergyParticles().size() == 2, "Merge accepted squared distance equal to 0.5");
        for (auto energy : {0.0f, 1.0e-4f})
        {
            physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, energy, 0}, EnergyParticle{{10, 10}, {0, 0}, 6, 0}});
            physics.step();
            require(physics.getEnergyParticles().size() == 2, "Near-zero energy should not merge or disappear");
        }
    }

    void mergeAcrossWorldBoundaryPreservesEnergy()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{127.9f, 10}, {0.3f, 0}, 2, 0}, EnergyParticle{{0.4f, 10}, {0, 0}, 6, 0}});
        physics.step();
        auto energies = physics.getEnergyParticles();
        require(energies.size() == 1, "Wrapped movement did not merge into the target cell");
        near(energies.at(0).energy, 8);
        near(energies.at(0).velocity.x, 0.075f);
    }

    void compactsAcrossScanBlocksAndRetainsUnmergedIds()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        MetalPhysics physics(config);
        std::vector<EnergyParticle> energies;
        std::vector<std::uint64_t> ids;
        for (int i = 0; i < 300; ++i)
        {
            auto x = float((i % 30) * 3) + 0.1f;
            auto y = float((i / 30) * 3) + 0.1f;
            energies.push_back({{x, y}, {0, 0}, 2, UInt(i % COLOR_COUNT)});
            energies.push_back({{x, y}, {0, 0}, 6, UInt(i % COLOR_COUNT)});
            ids.push_back(std::uint64_t(2 * i + 1));
            ids.push_back(std::uint64_t(2 * i + 2));
        }
        physics.setEnergyParticles(energies, ids);
        physics.step();
        auto output = physics.getEnergyParticles();
        auto outputIds = physics.getEnergyIds();
        require(output.size() == 300 && outputIds.size() == 300, "GPU compaction lost a merge pair");
        for (std::size_t i = 0; i < output.size(); ++i)
        {
            near(output.at(i).energy, 8);
            require(outputIds.at(i) == 2 * i + 2, "Compaction reordered or reassigned survivor IDs");
        }
        physics.step(3);
        require(physics.getEnergyIds() == outputIds, "Compaction reused stale prefix counts after shrinking");
        physics.setEnergyParticles({});
        physics.step();
        require(physics.getEnergyIds().empty(), "Empty energy upload retained old IDs");
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 7, 0}}, std::array<std::uint64_t, 1>{99});
        bool rejected = false;
        try
        {
            physics.setEnergyParticles(std::array{energies.at(0), energies.at(1)}, std::array<std::uint64_t, 2>{1, 1});
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected && physics.getEnergyIds() == std::vector<std::uint64_t>{99}, "Duplicate energy upload partially replaced the simulation");
    }

    void contendedMergesDoNotLoseEnergyOrWeightedMomentum()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        config.timestepSize = 0.001f;
        MetalPhysics physics(config);
        std::vector<EnergyParticle> energies;
        float total = 0;
        Float2 momentum{};
        for (int i = 0; i < 1025; ++i)
        {
            auto energy = float(1 + i % 7);
            Float2 velocity{float(i % 5 - 2) * 0.01f, float(i % 3 - 1) * 0.01f};
            energies.push_back({{10.5f, 10.5f}, velocity, energy, 0});
            total += energy;
            momentum.x += energy * velocity.x;
            momentum.y += energy * velocity.y;
        }
        physics.setEnergyParticles(energies);
        for (int step = 0; step < 8; ++step)
        {
            physics.step();
            auto output = physics.getEnergyParticles();
            require(output.size() < energies.size(), "Dense merge did not make progress");
            float actual = 0;
            Float2 actualMomentum{};
            for (auto const& energy : output)
            {
                actual += energy.energy;
                actualMomentum.x += energy.energy * energy.velocity.x;
                actualMomentum.y += energy.energy * energy.velocity.y;
            }
            near(actual, total, 1.0e-3f);
            near(actualMomentum.x, momentum.x, 3.0e-4f);
            near(actualMomentum.y, momentum.y, 3.0e-4f);
            auto ids = physics.getEnergyIds();
            std::sort(ids.begin(), ids.end());
            require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "Compaction duplicated an energy ID");
        }
    }

    void absorptionRespectsObjectTypesAndCellEligibility()
    {
        struct Variant
        {
            UInt type;
            UInt particleFlags;
            UInt energyFlags;
            bool absorbs;
        };
        for (auto variant : std::array{
            Variant{FREE_CELL_PARTICLE, 0, 0, true}, Variant{CELL_PARTICLE, 0, 0, true},
            Variant{SOLID_PARTICLE, 0, 0, false}, Variant{FLUID_PARTICLE, 0, 0, false},
            Variant{FREE_CELL_PARTICLE, STATIC_PARTICLE, 0, false}, Variant{CELL_PARTICLE, STATIC_PARTICLE, 0, false},
            Variant{CELL_PARTICLE, STATIC_PARTICLE, ENERGY_DIGESTOR, true},
            Variant{CELL_PARTICLE, 0, ENERGY_UNDER_CONSTRUCTION, false},
            Variant{CELL_PARTICLE, STATIC_PARTICLE, ENERGY_DIGESTOR | ENERGY_UNDER_CONSTRUCTION, false}})
        {
            auto config = settings();
            config.enableEnergyAbsorption = true;
            MetalPhysics physics(config);
            physics.setParticles(std::array{Particle{{10.4f, 10.4f}, {0, 0}, 0, variant.particleFlags, 0, 0}}, {},
                std::array{ParticleProperties{variant.type, 0, 0, 0}}, std::array{ObjectEnergy{100, variant.energyFlags}});
            physics.setEnergyParticles(std::array{EnergyParticle{{10.4f, 10.4f}, {0, 0}, 10, 0}});
            physics.step();
            require(physics.getEnergyParticles().size() == (variant.absorbs ? 0u : 1u), "Object absorption eligibility differs from CUDA");
            near(physics.getObjectEnergies().at(0).energy, variant.absorbs ? 110 : 100);
        }
    }

    void partialAbsorptionRemembersEachReceiverAcrossCompaction()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0.25f);
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}, Particle{{11.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}, ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}},
            std::array{ObjectEnergy{100, 0}, ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{9.4f, 10.4f}, {0.5f, 0}, 8, 0}}, std::array<std::uint64_t, 1>{77});
        physics.step();
        near(physics.getEnergyParticles().at(0).energy, 6);
        near(physics.getObjectEnergies().at(0).energy, 102);
        physics.step();
        near(physics.getEnergyParticles().at(0).energy, 6);
        physics.step();
        near(physics.getEnergyParticles().at(0).energy, 4.5f);
        near(physics.getObjectEnergies().at(1).energy, 101.5f);
        physics.step();
        near(physics.getEnergyParticles().at(0).energy, 4.5f);
        require(physics.getEnergyIds() == std::vector<std::uint64_t>{77}, "Partial absorption changed a stable ID");
    }

    void absorptionUsesVelocityLookaheadWithoutTimestepScaling()
    {
        auto config = settings();
        config.timestepSize = 0.1f;
        config.enableEnergyAbsorption = true;
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{9.7f, 10.4f}, {0.5f, 0}, 8, 0}});
        physics.step();
        require(physics.getEnergyParticles().empty(), "Absorption did not use position plus full velocity");
        near(physics.getObjectEnergies().at(0).energy, 108);
    }

    void tinyParticlesAndAbsorptionThresholdMatchCuda()
    {
        for (auto ratio : {0.0f, 1.0e-5f, 1.0e-4f, 0.1f})
        {
            auto config = settings();
            config.enableEnergyAbsorption = true;
            config.radiationAbsorption.fill(ratio);
            MetalPhysics physics(config);
            physics.setParticles(std::array{Particle{{10, 10}, {0, 0}, 0, 0, 0, 0}}, {},
                std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0}});
            physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 0.005f, 0}});
            physics.step();
            require(physics.getEnergyParticles().empty() == (ratio >= 1.0e-4f), "Tiny particle absorption threshold is incorrect");
            near(physics.getObjectEnergies().at(0).energy, ratio >= 1.0e-4f ? 100.005f : 100);
        }
    }

    void absorptionBlendsOrderedLayersAtReceiverColor()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0.99f);
        config.radiationAbsorption.at(3) = 0.2f;
        LayerSettings first;
        first.position = {10.4f, 10.4f};
        first.opacity = 0.5f;
        first.radiationAbsorptionEnabled = true;
        first.radiationAbsorption.fill(0.9f);
        first.radiationAbsorption.at(3) = 0.6f;
        auto second = first;
        second.radiationAbsorption.at(3) = 1;
        auto disabled = first;
        disabled.radiationAbsorptionEnabled = false;
        disabled.radiationAbsorption.fill(0);
        config.layers = {first, second, disabled};
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10.4f, 10.4f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0, 3}}, std::array{ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{10.4f, 10.4f}, {0, 0}, 10, 7}});
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 107);
        near(physics.getEnergyParticles().at(0).energy, 3);
        physics.step(3);
        near(physics.getEnergyParticles().at(0).energy, 3);
    }

    void eligibleMergeSuppressesAbsorptionEvenWhenItFails()
    {
        auto config = settings();
        config.enableEnergyMerging = true;
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0.25f);
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10, 10}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 1.0e-4f, 0}, EnergyParticle{{10, 10}, {0, 0}, 6, 0}});
        physics.step();
        auto energies = physics.getEnergyParticles();
        require(energies.size() == 2, "Failed merge incorrectly allowed the source to be absorbed");
        near(energies.at(0).energy, 1.0e-4f, 1.0e-8f);
        near(energies.at(1).energy, 4.5f);
        near(physics.getObjectEnergies().at(0).energy, 101.5f);
    }

    void contendedAbsorptionConservesEnergy()
    {
        auto config = settings();
        config.enableEnergyAbsorption = true;
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10, 10}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0}});
        std::vector energies(1025, EnergyParticle{{10, 10}, {0, 0}, 1, 0});
        physics.setEnergyParticles(energies);
        std::size_t previous = energies.size();
        for (int step = 0; step < 8; ++step)
        {
            physics.step();
            auto output = physics.getEnergyParticles();
            require(output.size() <= previous && output.size() < energies.size(), "Contended absorption did not delete particles");
            float total = physics.getObjectEnergies().at(0).energy;
            for (auto const& energy : output)
            {
                total += energy.energy;
            }
            near(total, 1125, 1.0e-3f);
            previous = output.size();
        }
    }

    PhysicsSettings splittingSettings()
    {
        auto config = settings();
        config.timestepSize = 0.1f;
        config.enableEnergySplitting = true;
        config.energySplitProbability = 1;
        return config;
    }

    void splittingUsesCudaOffsetsAndWeightedMomentum()
    {
        auto config = splittingSettings();
        MetalPhysics physics(config);
        constexpr std::uint64_t parentId = 900000000001ull;
        constexpr std::uint64_t childId = 900000000100ull;
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0.3f, 0.2f}, 80, 7}},
            std::array<std::uint64_t, 1>{parentId}, childId);
        auto random = makeRandom(config.randomSeed ^ parentId, parentId);
        randomUnit(random);
        auto angle = randomUnit(random) * (2 * std::numbers::pi_v<float>);
        Float2 direction{std::sin(angle), -std::cos(angle)};
        physics.step();
        auto energies = physics.getEnergyParticles();
        require(energies.size() == 2 && physics.getEnergyIds() == std::vector<std::uint64_t>{parentId, childId}, "Split IDs were not allocated from the reserved range");
        for (std::size_t i = 0; i < 2; ++i)
        {
            auto sign = i == 0 ? -1.0f : 1.0f;
            near(energies.at(i).energy, 40);
            near(energies.at(i).position.x, 10.03f + sign * direction.x / 5);
            near(energies.at(i).position.y, 10.02f + sign * direction.y / 5);
            near(energies.at(i).velocity.x, 0.3f + sign * direction.x * (0.5f / 41));
            near(energies.at(i).velocity.y, 0.2f + sign * direction.y * (0.5f / 41));
            require(energies.at(i).color == 7, "Splitting changed particle color");
        }
        near(energies.at(0).velocity.x * 40 + energies.at(1).velocity.x * 40, 24);
        near(energies.at(0).velocity.y * 40 + energies.at(1).velocity.y * 40, 16);
    }

    void splittingWrapsBothChildrenAndUsesStrictColorThresholds()
    {
        auto config = splittingSettings();
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{0, 0}, {0, 0}, 80, 0}});
        physics.step();
        auto energies = physics.getEnergyParticles();
        for (auto const& energy : energies)
        {
            require(energy.position.x >= 0 && energy.position.x < 128 && energy.position.y >= 0 && energy.position.y < 128, "Split position was not wrapped");
        }
        auto deltaX = std::remainder(energies.at(1).position.x - energies.at(0).position.x, 128.0f);
        auto deltaY = std::remainder(energies.at(1).position.y - energies.at(0).position.y, 128.0f);
        near(std::hypot(deltaX, deltaY), 0.4f);
        config.particleSplitEnergy.fill(100);
        config.particleSplitEnergy.at(3) = 50;
        MetalPhysics threshold(config);
        threshold.setEnergyParticles(std::array{
            EnergyParticle{{10, 10}, {0, 0}, 50, 3}, EnergyParticle{{13, 10}, {0, 0}, 100, 7},
            EnergyParticle{{16, 10}, {0, 0}, 50.001f, 3}, EnergyParticle{{19, 10}, {0, 0}, 100.001f, 7}});
        threshold.step();
        energies = threshold.getEnergyParticles();
        require(energies.size() == 6, "Split threshold was not strict or did not use particle color");
        near(energies.at(0).energy, 50);
        near(energies.at(1).energy, 100);
        config.energySplitProbability = 0;
        MetalPhysics disabled(config);
        disabled.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 1000, 0}});
        disabled.step(3);
        require(disabled.getEnergyParticles().size() == 1, "Zero split probability created children");
    }

    void newbornsWaitAndPopulationGrowthKeepsIdsUnique()
    {
        auto config = splittingSettings();
        config.particleSplitEnergy.fill(0);
        MetalPhysics physics(config);
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 80, 0}});
        for (int step = 1; step <= 5; ++step)
        {
            physics.step();
            auto energies = physics.getEnergyParticles();
            require(energies.size() == std::size_t(1u << step), "Newborns split again within their birth timestep");
            for (auto const& energy : energies)
            {
                near(energy.energy, 80.0f / float(energies.size()));
            }
            auto ids = physics.getEnergyIds();
            std::sort(ids.begin(), ids.end());
            require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "Energy buffer growth duplicated IDs");
        }
    }

    void splittingAcrossScanBlocksPreservesEveryParent()
    {
        auto config = splittingSettings();
        MetalPhysics physics(config);
        std::vector<EnergyParticle> input(1025, EnergyParticle{{10, 10}, {0, 0}, 80, 0});
        physics.setEnergyParticles(input);
        physics.step();
        auto energies = physics.getEnergyParticles();
        auto ids = physics.getEnergyIds();
        require(energies.size() == 2050, "Multi-block split population is wrong");
        for (std::size_t i = 0; i < input.size(); ++i)
        {
            require(ids.at(2 * i) == i + 1 && ids.at(2 * i + 1) == 1026 + i, "Split prefix scan lost a parent or reassigned an ID");
            near(energies.at(2 * i).energy, 40);
            near(energies.at(2 * i + 1).energy, 40);
        }
    }

    void largeEnergyGrowthPreservesEveryParentAndItsRandomStream()
    {
        constexpr UInt COUNT = 131072;
        auto config = splittingSettings();
        config.particleSplitEnergy.fill(400);
        std::vector<EnergyParticle> input(COUNT);
        for (UInt i = 0; i < COUNT; ++i)
        {
            input.at(i) = {{10 + float(i % 32), 20 + float((i / 32) % 32)}, {0.3f, 0.2f}, 1000, i % COLOR_COUNT};
        }
        MetalPhysics physics(config);
        physics.setEnergyParticles(input);
        physics.step(2);
        auto output = physics.getEnergyParticles();
        auto ids = physics.getEnergyIds();
        require(output.size() == 4 * COUNT && ids.size() == output.size(), "Large energy growth lost a split family");
        for (UInt i = 0; i < COUNT; ++i)
        {
            auto index = 4 * std::size_t(i);
            require(ids.at(index) == i + 1 && ids.at(index + 1) == 2 * COUNT + 1 + 2 * i
                    && ids.at(index + 2) == COUNT + 1 + i && ids.at(index + 3) == 2 * COUNT + 2 + 2 * i,
                "Large energy growth changed a parent or child identity");
            auto random = makeRandom(config.randomSeed ^ UInt64(i + 1), i + 1);
            auto position = input.at(i).position;
            auto velocity = input.at(i).velocity;
            float energy = 1000;
            for (int step = 0; step < 2; ++step)
            {
                position.x += config.timestepSize * velocity.x;
                position.y += config.timestepSize * velocity.y;
                randomUnit(random);
                auto angle = randomUnit(random) * (2 * std::numbers::pi_v<float>);
                Float2 direction{std::sin(angle), -std::cos(angle)};
                energy *= 0.5f;
                position.x -= direction.x / 5;
                position.y -= direction.y / 5;
                velocity.x -= direction.x * (config.radiationVelocityPerturbation / (energy + 1));
                velocity.y -= direction.y * (config.radiationVelocityPerturbation / (energy + 1));
            }
            near(output.at(index).position.x, position.x);
            near(output.at(index).position.y, position.y);
            near(output.at(index).velocity.x, velocity.x);
            near(output.at(index).velocity.y, velocity.y);
            for (std::size_t child = 0; child < 4; ++child)
            {
                near(output.at(index + child).energy, 250);
                require(output.at(index + child).color == input.at(i).color, "Large energy growth lost a particle color");
            }
        }
        physics.step();
        require(physics.getEnergyIds() == ids, "Large reserved energy storage changed the population without a split");
    }

    void splitChildrenClearHistoryAndAbsorbedParentsDoNotSplit()
    {
        auto config = splittingSettings();
        config.enableEnergyAbsorption = true;
        config.radiationAbsorption.fill(0.25f);
        config.particleSplitEnergy.fill(9);
        MetalPhysics physics(config);
        physics.setParticles(std::array{Particle{{10.5f, 10.5f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}}, std::array{ObjectEnergy{100, 0}});
        physics.setEnergyParticles(std::array{EnergyParticle{{10.5f, 10.5f}, {0, 0}, 20, 0}});
        physics.step();
        require(physics.getEnergyParticles().size() == 2, "Partially absorbed parent did not split");
        near(physics.getObjectEnergies().at(0).energy, 105);
        physics.step();
        auto energies = physics.getEnergyParticles();
        near(energies.at(0).energy, 7.5f);
        near(energies.at(1).energy, 5.625f);
        near(physics.getObjectEnergies().at(0).energy, 106.875f);
        config.radiationAbsorption.fill(1);
        MetalPhysics absorbed(config);
        absorbed.setParticles(std::array{Particle{{10.5f, 10.5f}, {0, 0}, 0, 0, 0, 0}}, {},
            std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}});
        absorbed.setEnergyParticles(std::array{EnergyParticle{{10.5f, 10.5f}, {0, 0}, 20, 0}});
        absorbed.step();
        require(absorbed.getEnergyParticles().empty(), "Absorbed particle split after deletion");
    }

    void randomStreamsSurviveCompactionAndStepBatching()
    {
        auto config = splittingSettings();
        config.energySplitProbability = 0.2f;
        config.particleSplitEnergy.fill(10);
        config.enableEnergyAbsorption = true;
        MetalPhysics batched(config);
        MetalPhysics compacted(config);
        for (auto* physics : {&batched, &compacted})
        {
            physics->setParticles(std::array{Particle{{10.5f, 10.5f}, {0, 0}, 0, 0, 0, 0}}, {},
                std::array{ParticleProperties{FREE_CELL_PARTICLE, 0, 0, 0}});
        }
        batched.setEnergyParticles(std::array{EnergyParticle{{30, 30}, {0.1f, 0}, 80, 0}}, std::array<std::uint64_t, 1>{2}, 100);
        compacted.setEnergyParticles(std::array{EnergyParticle{{10.5f, 10.5f}, {0, 0}, 10, 0}, EnergyParticle{{30, 30}, {0.1f, 0}, 80, 0}},
            std::array<std::uint64_t, 2>{1, 2}, 100);
        batched.step(20);
        for (int step = 0; step < 20; ++step)
        {
            compacted.step();
        }
        auto first = batched.getEnergyParticles();
        auto second = compacted.getEnergyParticles();
        require(first.size() > 1 && first.size() == second.size() && batched.getEnergyIds() == compacted.getEnergyIds(), "Compaction or batching changed split outcomes");
        for (std::size_t i = 0; i < first.size(); ++i)
        {
            near(first.at(i).position.x, second.at(i).position.x, 1.0e-7f);
            near(first.at(i).position.y, second.at(i).position.y, 1.0e-7f);
            near(first.at(i).velocity.x, second.at(i).velocity.x, 1.0e-7f);
            near(first.at(i).velocity.y, second.at(i).velocity.y, 1.0e-7f);
            near(first.at(i).energy, second.at(i).energy, 1.0e-7f);
        }
    }

    void idExhaustionNeverReusesOrWrapsChildIds()
    {
        auto config = splittingSettings();
        config.particleSplitEnergy.fill(0);
        MetalPhysics physics(config);
        auto maximum = std::numeric_limits<std::uint64_t>::max();
        physics.setEnergyParticles(std::array{EnergyParticle{{10, 10}, {0, 0}, 8, 0}}, std::array<std::uint64_t, 1>{maximum - 1});
        physics.step();
        require(physics.getEnergyIds() == std::vector<std::uint64_t>{maximum - 1, maximum}, "Final representable entity ID was not allocated correctly");
        bool rejected = false;
        try
        {
            physics.step();
        }
        catch (std::overflow_error const&)
        {
            rejected = true;
        }
        require(rejected && physics.getEnergyParticles().size() == 2, "Exhausted IDs wrapped or created extra particles");
        for (auto const& energy : physics.getEnergyParticles())
        {
            near(energy.energy, 4);
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"ballistic energy and periodic wrapping", ballisticMotionWrapsAndPreservesEnergy},
        {"reflection from both sides", reflectsFromEitherSideOfSolidBonds},
        {"periodic wall", reflectsAcrossPeriodicBoundary},
        {"moving wall velocity", movingWallUsesRelativeVelocity},
        {"stationary energy pushed by wall", movingWallPushesStationaryEnergy},
        {"diagonal reflection", diagonalBondReflectsNormalComponent},
        {"fast particle collision", fastEnergyDoesNotTunnelOrUseObjectVelocityClamp},
        {"solid bond eligibility", onlyConnectionsBetweenSolidsReflectEnergy},
        {"three bounce limit", stopsAfterThreeBouncesLikeCuda},
        {"parallel energy and validation", handlesMultipleThreadgroupsAndRejectsInvalidInput},
        {"merge momentum and stable IDs", mergesEnergyAndWeightedMomentumWithStableIds},
        {"merge grid and strict eligibility", mergeUsesPreMovementGridAndStrictDistance},
        {"periodic merge", mergeAcrossWorldBoundaryPreservesEnergy},
        {"GPU compaction and resizing", compactsAcrossScanBlocksAndRetainsUnmergedIds},
        {"contended merge conservation", contendedMergesDoNotLoseEnergyOrWeightedMomentum},
        {"absorption eligibility", absorptionRespectsObjectTypesAndCellEligibility},
        {"partial absorption history", partialAbsorptionRemembersEachReceiverAcrossCompaction},
        {"velocity lookahead", absorptionUsesVelocityLookaheadWithoutTimestepScaling},
        {"tiny particle absorption", tinyParticlesAndAbsorptionThresholdMatchCuda},
        {"ordered absorption layers", absorptionBlendsOrderedLayersAtReceiverColor},
        {"merge precedence", eligibleMergeSuppressesAbsorptionEvenWhenItFails},
        {"contended absorption conservation", contendedAbsorptionConservesEnergy},
        {"split offsets and momentum", splittingUsesCudaOffsetsAndWeightedMomentum},
        {"split boundaries and thresholds", splittingWrapsBothChildrenAndUsesStrictColorThresholds},
        {"newborn cadence and growth", newbornsWaitAndPopulationGrowthKeepsIdsUnique},
        {"multi-block splitting", splittingAcrossScanBlocksPreservesEveryParent},
        {"large energy growth and random streams", largeEnergyGrowthPreservesEveryParentAndItsRandomStream},
        {"split absorption history", splitChildrenClearHistoryAndAbsorbedParentsDoNotSplit},
        {"split random state persistence", randomStreamsSurviveCompactionAndStepBatching},
        {"entity ID exhaustion", idExhaustionNeverReusesOrWrapsChildIds}};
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
    std::cout << passed << '/' << tests.size() << " Metal energy tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
