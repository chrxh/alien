#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

#include <gtest/gtest.h>

#include <Engine/Impl/Metal/MetalPhysics.h>
#include <Engine/Impl/Metal/MetalRandom.h>

using namespace AlienMetal;

namespace
{
    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures;
        std::vector<NeuralStateData> neural;
        std::vector<SignalCellData> signals;
        std::vector<SensorCellData> sensors;
        std::vector<MuscleCellData> muscles;
        std::vector<UInt> genes;
        std::vector<std::uint64_t> ids;

        explicit Scene(UInt count)
        {
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + float(i) * 40, 20}, {}, 0, 0, 0, 0});
                properties.push_back({CELL_PARTICLE, 100 + i, 0, 0, i});
                energies.push_back({0, 0, 100, 0, i});
                CellStateData cell;
                cell.creatureIndex = i;
                cell.frontAngle = 0;
                cells.push_back(cell);
                CreatureStateData creature;
                creature.id = 100 + i;
                creature.genomeId = 200 + i;
                creature.geneStart = i;
                creature.geneCount = 1;
                creature.numCells = 1;
                creatures.push_back(creature);
                neural.emplace_back();
                neural.back().activity.signals[0] = 1;
                signals.emplace_back();
                sensors.emplace_back();
                muscles.emplace_back();
                muscles.back().mode = MUSCLE_DIRECT_MOVEMENT;
                genes.push_back(1);
                ids.push_back(i);
            }
        }

        void upload(MetalPhysics& physics, bool explicitIds = true) const
        {
            physics.setParticles(
                particles,
                {},
                properties,
                energies,
                cells,
                creatures,
                {},
                neural,
                signals,
                {},
                sensors,
                genes,
                muscles,
                {},
                {},
                {},
                {},
                {},
                {},
                explicitIds ? std::span<std::uint64_t const>(ids) : std::span<std::uint64_t const>());
            physics.setEnergyParticles({}, {}, 1000);
        }
    };

    PhysicsSettings settings()
    {
        PhysicsSettings config;
        config.enableAngularForces = false;
        config.maxAcceleration = 0;
        config.maxVelocity = 100;
        config.forceCellFunctionExecution = true;
        config.minCellEnergy.fill(0);
        config.radiationVelocityMultiplier = 0;
        config.radiationVelocityPerturbation = 1;
        return config;
    }

    void checkCostVelocities(UInt type, UInt64 salt, bool explicitIds = true)
    {
        Scene scene(type == SIGNAL_INJECTOR_CELL ? 4 : 2);
        auto config = settings();
        for (UInt i = 0; i < 2; ++i)
        {
            scene.signals.at(i).type = type;
            scene.signals.at(i).mode = ATTACK_FREE_CELL;
        }
        if (type == SIGNAL_ATTACKER_CELL)
        {
            config.enableAttackers = true;
            config.enableSensors = true;
            config.attackerEnergyCost.fill(1);
        }
        else if (type == SIGNAL_MUSCLE_CELL)
        {
            config.enableMuscles = true;
            config.muscleEnergyCost.fill(1);
        }
        else
        {
            config.enableInjectors = true;
            config.injectorRadius.fill(3.5f);
            config.injectorEnergyCost.fill(1);
            for (UInt i = 0; i < 2; ++i)
            {
                scene.particles.at(i + 2).position = {scene.particles.at(i).position.x + 2, 20};
                scene.cells.at(i + 2).flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
            }
        }
        MetalPhysics physics(config);
        scene.upload(physics, explicitIds);
        EXPECT_EQ(scene.ids, physics.getObjectIds());
        physics.step();
        auto emitted = physics.getEnergyParticles();
        ASSERT_EQ(2, emitted.size());
        std::ranges::sort(emitted, {}, &EnergyParticle::color);
        for (UInt64 id = 0; id < 2; ++id)
        {
            auto randomId = !explicitIds && id == 0 ? UInt64(1) : id;
            auto random = makeRandom(config.randomSeed ^ randomId ^ salt, randomId);
            auto x = randomUnit(random) - 0.5f;
            auto y = randomUnit(random) - 0.5f;
            EXPECT_FLOAT_EQ(x, emitted.at(id).velocity.x) << "object " << id;
            EXPECT_FLOAT_EQ(y, emitted.at(id).velocity.y) << "object " << id;
        }
        if (explicitIds)
        {
            EXPECT_NE(emitted.at(0).velocity.x, emitted.at(1).velocity.x);
            EXPECT_NE(emitted.at(0).velocity.y, emitted.at(1).velocity.y);
        }
        else
        {
            EXPECT_FLOAT_EQ(emitted.at(0).velocity.x, emitted.at(1).velocity.x);
            EXPECT_FLOAT_EQ(emitted.at(0).velocity.y, emitted.at(1).velocity.y);
        }
    }
}

TEST(MetalObjectIdentityTests, AttackerCostsUseDistinctZeroAndOneIdStreams)
{
    checkCostVelocities(SIGNAL_ATTACKER_CELL, 0x8cb92ba72f3d8dd7ull);
}

TEST(MetalObjectIdentityTests, MuscleCostsUseDistinctZeroAndOneIdStreams)
{
    checkCostVelocities(SIGNAL_MUSCLE_CELL, 0xa24baed4963ee407ull);
}

TEST(MetalObjectIdentityTests, InjectorCostsUseDistinctZeroAndOneIdStreams)
{
    checkCostVelocities(SIGNAL_INJECTOR_CELL, 0x589965cc75374cc3ull);
}

TEST(MetalObjectIdentityTests, ExplicitIdsOverrideDefaultsAndInvalidUploadsPreserveTheScene)
{
    auto config = settings();
    Scene scene(2);
    scene.energies.at(0).id = 55;
    scene.energies.at(1).id = 55;
    MetalPhysics physics(config);
    scene.upload(physics);
    EXPECT_EQ(scene.ids, physics.getObjectIds());
    scene.ids = {5};
    EXPECT_THROW(scene.upload(physics), std::invalid_argument);
    EXPECT_EQ((std::vector<std::uint64_t>{0, 1}), physics.getObjectIds());
    scene.ids = {5, 5};
    EXPECT_THROW(scene.upload(physics), std::invalid_argument);
    EXPECT_EQ((std::vector<std::uint64_t>{0, 1}), physics.getObjectIds());
}

TEST(MetalObjectIdentityTests, OmittedIdsKeepLegacyEnergyIds)
{
    Scene scene(2);
    scene.energies.at(0).id = 11;
    scene.energies.at(1).id = 12;
    MetalPhysics physics(settings());
    scene.upload(physics, false);
    EXPECT_EQ((std::vector<std::uint64_t>{11, 12}), physics.getObjectIds());
}

TEST(MetalObjectIdentityTests, RemovalStreamsFollowIdsAcrossCompaction)
{
    for (UInt64 seed = 0; seed < 12; ++seed)
    {
        auto config = settings();
        config.randomSeed = seed;
        config.enableCellDecay = true;
        config.cellDeathProbability.fill(0.35f);
        Scene scene(2);
        for (auto& cell : scene.cells)
        {
            cell.state = BIOLOGY_DYING;
        }
        std::array<RandomState, 2> random;
        std::vector<std::uint64_t> survivors{0, 1};
        for (UInt64 id = 0; id < 2; ++id)
        {
            random.at(id) = makeRandom(seed ^ id ^ 0x9fb21c651e98df25ull, id);
        }
        MetalPhysics physics(config);
        scene.upload(physics);
        for (int step = 0; step < 4; ++step)
        {
            std::erase_if(
                survivors,
                [&](auto id)
                {
                    auto draw = float(nextRandom(random.at(id)) & 0x7fffffffu) / 2147483647.0f;
                    return draw <= 0.35f;
                });
            physics.step();
            EXPECT_EQ(survivors, physics.getObjectIds()) << "seed " << seed << ", step " << step;
            EXPECT_EQ(2 - survivors.size(), physics.getEnergyParticles().size());
        }
    }
}

TEST(MetalObjectIdentityTests, SensorStreamsFollowIdsWhenUploadOrderChanges)
{
    int distinctScans = 0;
    for (UInt64 seed = 0; seed < 8; ++seed)
    {
        auto config = settings();
        config.randomSeed = seed;
        config.enableSensors = true;
        Scene scene(2);
        for (UInt i = 0; i < 2; ++i)
        {
            scene.signals.at(i).type = SIGNAL_SENSOR_CELL;
            scene.sensors.at(i).mode = SENSOR_ENERGY;
            scene.sensors.at(i).maxRange = 30;
            scene.sensors.at(i).minDensity = 0.5f;
        }
        std::vector<EnergyParticle> energy{{{40, 20}, {}, 64, 0}, {{80, 20}, {}, 64, 0}};
        MetalPhysics original(config);
        scene.upload(original);
        original.setEnergyParticles(energy);
        original.step();
        auto first = original.getNeuralStates();
        auto matches = original.getSensorCells();
        ASSERT_EQ(1, matches.at(0).lastMatchAvailable);
        ASSERT_EQ(1, matches.at(1).lastMatchAvailable);
        if (first.at(0).activity.signals[1] != first.at(1).activity.signals[1])
        {
            ++distinctScans;
        }
        auto reverse = [](auto& values) { std::ranges::reverse(values); };
        reverse(scene.particles);
        reverse(scene.properties);
        reverse(scene.energies);
        reverse(scene.cells);
        reverse(scene.neural);
        reverse(scene.signals);
        reverse(scene.sensors);
        reverse(scene.muscles);
        reverse(scene.ids);
        MetalPhysics reordered(config);
        scene.upload(reordered);
        reordered.setEnergyParticles(energy);
        reordered.step();
        auto second = reordered.getNeuralStates();
        auto secondMatches = reordered.getSensorCells();
        for (size_t i = 0; i < 2; ++i)
        {
            EXPECT_EQ(matches.at(i).lastMatchAvailable, secondMatches.at(1 - i).lastMatchAvailable);
            EXPECT_FLOAT_EQ(matches.at(i).lastMatchPosition.x, secondMatches.at(1 - i).lastMatchPosition.x);
            EXPECT_FLOAT_EQ(matches.at(i).lastMatchPosition.y, secondMatches.at(1 - i).lastMatchPosition.y);
            for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
            {
                EXPECT_FLOAT_EQ(first.at(i).activity.signals[channel], second.at(1 - i).activity.signals[channel]);
            }
        }
    }
    EXPECT_GT(distinctScans, 0);
}

TEST(MetalObjectIdentityTests, OmittedIdsKeepLegacyRandomInitialization)
{
    checkCostVelocities(SIGNAL_ATTACKER_CELL, 0x8cb92ba72f3d8dd7ull, false);
}
