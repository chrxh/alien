#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <Engine/Impl/Metal/MetalPhysics.h>

using namespace AlienMetal;

namespace
{
    void compare(MetalPhysics const& actual, MetalPhysics const& expected)
    {
        EXPECT_EQ(expected.getTimestep(), actual.getTimestep());
        EXPECT_EQ(expected.getObjectIds(), actual.getObjectIds());
        EXPECT_EQ(expected.getEnergyIds(), actual.getEnergyIds());
        auto particles = actual.getParticles();
        auto reference = expected.getParticles();
        ASSERT_EQ(reference.size(), particles.size());
        for (size_t i = 0; i < particles.size(); ++i)
        {
            EXPECT_FLOAT_EQ(reference.at(i).position.x, particles.at(i).position.x);
            EXPECT_FLOAT_EQ(reference.at(i).position.y, particles.at(i).position.y);
            EXPECT_FLOAT_EQ(reference.at(i).velocity.x, particles.at(i).velocity.x);
            EXPECT_FLOAT_EQ(reference.at(i).velocity.y, particles.at(i).velocity.y);
        }
        auto energies = actual.getEnergyParticles();
        auto referenceEnergies = expected.getEnergyParticles();
        ASSERT_EQ(referenceEnergies.size(), energies.size());
        for (size_t i = 0; i < energies.size(); ++i)
        {
            EXPECT_FLOAT_EQ(referenceEnergies.at(i).energy, energies.at(i).energy);
            EXPECT_FLOAT_EQ(referenceEnergies.at(i).position.x, energies.at(i).position.x);
            EXPECT_FLOAT_EQ(referenceEnergies.at(i).position.y, energies.at(i).position.y);
            EXPECT_FLOAT_EQ(referenceEnergies.at(i).velocity.x, energies.at(i).velocity.x);
            EXPECT_FLOAT_EQ(referenceEnergies.at(i).velocity.y, energies.at(i).velocity.y);
            EXPECT_EQ(referenceEnergies.at(i).color, energies.at(i).color);
        }
        auto objects = actual.getObjectEnergies();
        auto referenceObjects = expected.getObjectEnergies();
        ASSERT_EQ(referenceObjects.size(), objects.size());
        for (size_t i = 0; i < objects.size(); ++i)
        {
            EXPECT_FLOAT_EQ(referenceObjects.at(i).energy, objects.at(i).energy);
            EXPECT_FLOAT_EQ(referenceObjects.at(i).usableEnergy, objects.at(i).usableEnergy);
            EXPECT_EQ(referenceObjects.at(i).age, objects.at(i).age);
        }
    }

    void uploadRadiatingCells(MetalPhysics& physics, UInt count)
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        for (UInt i = 0; i < count; ++i)
        {
            particles.push_back({{10.0f + float(i % 16) * 5, 10.0f + float(i / 16) * 5}, {}, 0, 0, 0, 0});
            properties.push_back({CELL_PARTICLE, 0, 0, 0, i % COLOR_COUNT});
            energies.push_back({60, 0, 100, 5, UInt64(i + 1)});
        }
        physics.setParticles(particles, {}, properties, energies);
    }
}

TEST(MetalSettingsTests, changesTimestepAndFrictionWithoutResettingClockOrEntities)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    MetalPhysics physics(config);
    physics.setParticles(std::array{Particle{{10, 10}, {1, 0}, 0, 0, 0, 0}});
    auto ids = physics.getObjectIds();
    physics.step(3);
    config.timestepSize = 0.2f;
    config.friction = 0.5f;
    physics.updateSettings(config);
    EXPECT_EQ(3, physics.getTimestep());
    EXPECT_EQ(ids, physics.getObjectIds());
    physics.step();
    EXPECT_NEAR(10.5f, physics.getParticles().at(0).position.x, 1e-5);
    EXPECT_FLOAT_EQ(0.5f, physics.getParticles().at(0).velocity.x);
    auto invalid = config;
    invalid.friction = 1.1f;
    EXPECT_THROW(physics.updateSettings(invalid), std::invalid_argument);
    physics.step();
    EXPECT_NEAR(10.6f, physics.getParticles().at(0).position.x, 1e-5);
    EXPECT_FLOAT_EQ(0.25f, physics.getParticles().at(0).velocity.x);
}

TEST(MetalSettingsTests, rejectsWorldSeedAndExecutionFeatureChanges)
{
    PhysicsSettings config;
    MetalPhysics physics(config);
    for (int variant = 0; variant < 3; ++variant)
    {
        auto changed = config;
        if (variant == 0)
        {
            changed.worldWidth = 64;
        }
        else if (variant == 1)
        {
            changed.randomSeed = 17;
        }
        else
        {
            changed.enableRadiation = true;
        }
        EXPECT_THROW(physics.updateSettings(changed), std::invalid_argument);
        EXPECT_EQ(0, physics.getTimestep());
    }
    physics.step();
    EXPECT_EQ(1, physics.getTimestep());
}

TEST(MetalSettingsTests, unchangedUpdatesPreserveRadiationAndEnergySplittingRandomStreams)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableRadiation = true;
    config.enableCellAging = true;
    config.enableEnergySplitting = true;
    config.energySplitProbability = 0.5f;
    config.radiationProbability = 0.5f;
    config.radiationType1Strength.fill(0.05f);
    MetalPhysics control(config);
    MetalPhysics updated(config);
    uploadRadiatingCells(control, 64);
    uploadRadiatingCells(updated, 64);
    std::array energies{EnergyParticle{{120, 120}, {0.1f, 0.2f}, 200, 3}};
    std::array<UInt64, 1> ids{65};
    control.setEnergyParticles(energies, ids);
    updated.setEnergyParticles(energies, ids);
    control.step(10);
    for (int i = 0; i < 5; ++i)
    {
        updated.step(2);
        updated.updateSettings(config);
    }
    compare(updated, control);
    control.step();
    updated.step();
    compare(updated, control);
}

TEST(MetalSettingsTests, enablesBackflowAfterUploadWithoutLosingExistingEnergy)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableRadiation = true;
    config.radiationProbability = 1;
    config.radiationType1Strength.fill(0.1f);
    MetalPhysics physics(config);
    uploadRadiatingCells(physics, 256);
    physics.step();
    auto ids = physics.getEnergyIds();
    ASSERT_FALSE(ids.empty());
    double before = 0;
    for (auto const& energy : physics.getObjectEnergies())
    {
        before += energy.energy + energy.usableEnergy;
    }
    config.externalEnergyBackflowFactor.fill(1);
    physics.updateSettings(config);
    physics.step();
    EXPECT_EQ(ids, physics.getEnergyIds());
    EXPECT_GT(physics.getExternalEnergy(), 0);
    double after = physics.getExternalEnergy();
    for (auto const& energy : physics.getObjectEnergies())
    {
        after += energy.energy + energy.usableEnergy;
    }
    EXPECT_NEAR(before, after, 0.02);
}

TEST(MetalSettingsTests, concurrentEmissionKindsPreserveEnergyThroughGrowthRemovalAndBackflowChanges)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.enableRadiation = true;
    config.radiationProbability = 1;
    config.radiationType1Strength.fill(0.01f);
    config.enableMuscles = true;
    config.enableAttackers = true;
    config.enableInjectors = true;
    config.enableInstantCellRemoval = true;
    config.enableCellDecay = true;
    config.cellDeathProbability.fill(1);
    config.minCellEnergy.fill(0);
    config.muscleEnergyCost.fill(2);
    config.attackerEnergyCost.fill(3);
    config.injectorEnergyCost.fill(4);
    config.enableEnergyTransformation = true;
    config.normalCellEnergy.fill(50);
    std::array positions{Float2{10, 10}, Float2{20, 20}, Float2{40, 40}, Float2{41, 40}, Float2{80, 80}};
    std::vector<Particle> particles;
    std::vector<ParticleProperties> properties;
    std::vector<ObjectEnergy> energies;
    std::vector<CellStateData> cells(positions.size());
    std::vector<NeuralStateData> neural(positions.size());
    std::vector<SignalCellData> signals(positions.size());
    std::vector<MuscleCellData> muscles(positions.size());
    std::array creatures{CreatureStateData{500, 0, 1, 0, 0, 7, 3},
        CreatureStateData{600, 0, 1, 0, 0, 8, 1}, CreatureStateData{700, 0, 1, 0, 0, 9, 1}};
    for (size_t i = 0; i < positions.size(); ++i)
    {
        auto creature = i < 3 ? 0u : UInt(i - 2);
        particles.push_back({positions.at(i), {}, 0, 0, 0, 0});
        properties.push_back({CELL_PARTICLE, UInt(creatures.at(creature).id), 0, 0, UInt(i)});
        energies.push_back({60, 0, 100, 5, UInt64(i + 1)});
        cells.at(i).creatureIndex = creature;
        cells.at(i).frontAngle = 0;
        neural.at(i).activity.signals[0] = 1;
    }
    energies.at(1).energy = 0;
    signals.at(0).type = SIGNAL_MUSCLE_CELL;
    muscles.at(0).mode = MUSCLE_DIRECT_MOVEMENT;
    signals.at(1).type = SIGNAL_ATTACKER_CELL;
    signals.at(1).mode = ATTACK_FREE_CELL;
    signals.at(2).type = SIGNAL_INJECTOR_CELL;
    cells.at(3).flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
    cells.at(4).state = BIOLOGY_DYING;
    creatures.at(0).genomeId = 800;
    creatures.at(1).genomeId = 900;
    MetalPhysics physics(config);
    physics.setParticles(particles, {}, properties, energies, cells, creatures, {}, neural, signals, {}, {}, std::array<UInt, 1>{1}, muscles);
    physics.setEnergyParticles(std::array{EnergyParticle{{110, 110}, {}, 150, 5}}, std::array<UInt64, 1>{10000});
    auto totalEnergy = [&]
    {
        double result = physics.getExternalEnergy();
        for (auto const& energy : physics.getObjectEnergies())
        {
            result += double(energy.energy) + energy.usableEnergy;
        }
        for (auto const& energy : physics.getEnergyParticles())
        {
            result += energy.energy;
        }
        return result;
    };
    auto initialEnergy = totalEnergy();
    physics.step();
    EXPECT_EQ(5, physics.getParticles().size());
    EXPECT_EQ(4, physics.getCreatureStates().size());
    EXPECT_EQ(9, physics.getEnergyParticles().size());
    EXPECT_EQ(1, physics.getInjectorResults().at(2).succeeded);
    EXPECT_EQ(1, physics.getMuscleResults().at(0).processed);
    EXPECT_GT(physics.getInjectorResults().at(2).radiatedEnergy, 0);
    EXPECT_GT(physics.getAttackerResults().at(1).radiatedEnergy, 0);
    EXPECT_GT(physics.getMuscleResults().at(0).radiatedEnergy, 0);
    EXPECT_EQ((std::vector<UInt64>{10001, 10002, 10003, 10004, 10005, 10007, 10008, 10009, 10010}), physics.getEnergyIds());
    EXPECT_EQ(10011, physics.getObjectIds().back());
    EXPECT_NEAR(initialEnergy, totalEnergy(), 0.01);
    for (float factor : {0.25f, 0.0f, 1.0f})
    {
        config.externalEnergy = physics.getExternalEnergy();
        config.externalEnergyBackflowFactor.fill(factor);
        physics.updateSettings(config);
        physics.step(10);
        EXPECT_NEAR(initialEnergy, totalEnergy(), 0.02);
        auto ids = physics.getObjectIds();
        auto energyIds = physics.getEnergyIds();
        ids.insert(ids.end(), energyIds.begin(), energyIds.end());
        std::ranges::sort(ids);
        EXPECT_EQ(ids.end(), std::adjacent_find(ids.begin(), ids.end()));
    }
}

TEST(MetalSettingsTests, enablesTransformationWithAnExistingEnergyPopulation)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    MetalPhysics physics(config);
    std::vector<EnergyParticle> energies;
    for (int i = 0; i < 512; ++i)
    {
        energies.push_back({{10.0f + float(i % 32) * 3, 10.0f + float(i / 32) * 3}, {}, 150, UInt(i % COLOR_COUNT)});
    }
    physics.setEnergyParticles(energies);
    config.enableEnergyTransformation = true;
    physics.updateSettings(config);
    physics.step();
    EXPECT_TRUE(physics.getEnergyParticles().empty());
    EXPECT_EQ(512, physics.getParticles().size());
    auto ids = physics.getObjectIds();
    ASSERT_EQ(512, ids.size());
    EXPECT_EQ(513, ids.front());
    double total = 0;
    for (auto const& energy : physics.getObjectEnergies())
    {
        total += energy.energy;
    }
    EXPECT_DOUBLE_EQ(512 * 150, total);
}

TEST(MetalSettingsTests, enablesRigidityForExistingConnectedClusters)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    MetalPhysics physics(config);
    std::vector<Particle> particles;
    std::vector<Connection> connections;
    for (UInt pair = 0; pair < 64; ++pair)
    {
        auto x = 10.0f + float(pair % 16) * 6;
        auto y = 10.0f + float(pair / 16) * 6;
        particles.push_back({{x, y}, {-1, 0}, 1, 0, pair * 2, 1});
        particles.push_back({{x + 1, y}, {1, 0}, 1, 0, pair * 2 + 1, 1});
        connections.push_back({pair * 2 + 1, 1, 360});
        connections.push_back({pair * 2, 1, 360});
    }
    physics.setParticles(particles, connections);
    physics.step(3);
    auto ids = physics.getObjectIds();
    config.rigidity = 1;
    physics.updateSettings(config);
    physics.step();
    EXPECT_EQ(ids, physics.getObjectIds());
    for (auto const& particle : physics.getParticles())
    {
        EXPECT_NEAR(0, particle.velocity.x, 1e-5);
    }
    EXPECT_EQ(64, physics.getRigidityAnalysis().activeClusters.size());
}

TEST(MetalSettingsTests, enablesInnerFrictionForExistingPackedConnections)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    config.initialTimestep = 1;
    config.timestepSize = 0.01f;
    MetalPhysics physics(config);
    physics.setParticles(
        std::array{Particle{{10, 10}, {1, 0}, 0, 0, 0, 1}, Particle{{11, 10}, {-1, 0}, 0, 0, 1, 1}}, std::array{Connection{1, 1, 360}, Connection{0, 1, 360}});
    physics.step(2);
    config.innerFriction = 0.5f;
    physics.updateSettings(config);
    physics.step();
    EXPECT_NEAR(0.25f, physics.getParticles().at(0).velocity.x, 1e-5);
    EXPECT_NEAR(-0.25f, physics.getParticles().at(1).velocity.x, 1e-5);
}

TEST(MetalSettingsTests, growsAndRemovesMovingLayersAndSources)
{
    PhysicsSettings config;
    config.enableAngularForces = false;
    MetalPhysics physics(config);
    physics.setParticles(std::array{Particle{{20, 20}, {1, 0}, 0, 0, 0, 0}});
    LayerSettings layer;
    layer.position = {20, 20};
    layer.velocity = {1, 0};
    layer.frictionEnabled = true;
    layer.friction = 0.5f;
    config.layers.push_back(layer);
    SourceSettings source;
    source.position = {40, 40};
    source.velocity = {0, 1};
    source.relativeStrength = 1;
    config.sources = {source, source};
    config.externalEnergy = 10;
    config.externalEnergyInflowForSources.at(0) = 2;
    physics.updateSettings(config);
    physics.step();
    EXPECT_NEAR(20.1f, physics.getLayerPositions().at(0).x, 1e-5);
    EXPECT_NEAR(40.1f, physics.getSourcePositions().at(1).y, 1e-5);
    EXPECT_FLOAT_EQ(0.5f, physics.getParticles().at(0).velocity.x);
    EXPECT_FALSE(physics.getEnergyParticles().empty());
    EXPECT_LT(physics.getExternalEnergy(), 10);
    auto ids = physics.getEnergyIds();
    config.layers.clear();
    config.sources.clear();
    config.externalEnergy = physics.getExternalEnergy();
    physics.updateSettings(config);
    physics.step();
    EXPECT_TRUE(physics.getLayerPositions().empty());
    EXPECT_TRUE(physics.getSourcePositions().empty());
    EXPECT_EQ(ids, physics.getEnergyIds());
    EXPECT_FLOAT_EQ(0.5f, physics.getParticles().at(0).velocity.x);
}
