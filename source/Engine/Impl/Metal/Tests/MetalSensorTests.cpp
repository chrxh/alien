#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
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

    float distanceSignal(float distance)
    {
        return 1 / (1 + distance / 128);
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableSensors = true;
        result.forceCellFunctionExecution = true;
        result.timestepSize = 1;
        result.maxVelocity = 100;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<Connection> connections;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures;
        std::vector<NeuralStateData> neural;
        std::vector<SignalCellData> signals;
        std::vector<SensorCellData> sensors;

        UInt addCreature(UInt count = 30, UInt lineage = 7)
        {
            auto index = UInt(creatures.size());
            creatures.push_back({UInt64(500 + index), 0, 1, 0, 0, lineage, count});
            return index;
        }

        UInt add(Float2 position, UInt type = CELL_PARTICLE, UInt creature = 0)
        {
            auto index = UInt(particles.size());
            particles.push_back({position, {}, 0, 0, UInt(connections.size()), 0});
            auto id = type == CELL_PARTICLE ? creatures.at(creature).id : 0;
            properties.push_back({type, UInt(id), UInt(id >> 32), 0, 0});
            energies.push_back({0, 0, 100, 0, UInt64(index + 1)});
            CellStateData cell;
            cell.creatureIndex = type == CELL_PARTICLE ? creature : UInt(INVALID_INDEX);
            cell.frontAngle = 0;
            cells.push_back(cell);
            neural.emplace_back();
            signals.emplace_back();
            sensors.emplace_back();
            return index;
        }

        void sensor(UInt index = 0, UInt mode = SENSOR_CREATURE)
        {
            signals.at(index).type = SIGNAL_SENSOR_CELL;
            sensors.at(index).mode = mode;
            sensors.at(index).maxRange = 40;
        }

        void upload(MetalPhysics& physics) const
        {
            physics.setParticles(particles, connections, properties, energies, cells, creatures, {}, neural, signals, {}, sensors);
        }
    };

    Scene pair()
    {
        Scene scene;
        scene.addCreature();
        scene.addCreature();
        scene.add({30, 30});
        scene.add({34, 30}, CELL_PARTICLE, 1);
        scene.sensor();
        return scene;
    }

    void nearCreaturePublishesChannelsAndCache()
    {
        auto scene = pair();
        scene.neural.at(0).activity.signals[4] = 0.7f;
        scene.neural.at(0).activity.memory[0] = -0.4f;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto output = physics.getNeuralStates().at(0).activity;
        near(output.signals[0], 1);
        near(output.signals[1], 0.5f);
        near(output.signals[2], 0.5f);
        near(output.signals[3], distanceSignal(4));
        near(output.signals[4], 0.7f);
        near(output.memory[0], -0.4f);
        auto cache = physics.getSensorCells().at(0);
        require(cache.lastMatchAvailable == 1 && cache.lastMatchCreatureIdPart == 501, "Expected the matched creature cache");
        near(cache.lastMatchPosition.x, 34, 0.001f);
        near(cache.lastMatchPosition.y, 30, 0.001f);
    }

    void filtersAndNoMatchRetention()
    {
        for (int variant = 0; variant < 6; ++variant)
        {
            auto scene = pair();
            auto& sensor = scene.sensors.at(0);
            sensor.lastMatchAvailable = 1;
            if (variant == 0)
            {
                sensor.restrictToColors = 2;
            }
            if (variant == 1)
            {
                sensor.restrictToLineage = 1;
                scene.creatures.at(1).lineageId = 8;
            }
            if (variant == 2)
            {
                sensor.restrictToLineage = 2;
            }
            if (variant == 3)
            {
                sensor.minNumCells = 31;
            }
            if (variant == 4)
            {
                sensor.maxNumCells = 29;
            }
            if (variant == 5)
            {
                scene.properties.at(1).creatureIdLow = 500;
                scene.cells.at(1).creatureIndex = 0;
            }
            for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
            {
                scene.neural.at(0).activity.signals[channel] = float(channel + 1) / 10;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], 0);
            for (UInt channel = 1; channel < NEURAL_SIGNAL_COUNT; ++channel)
            {
                near(physics.getNeuralStates().at(0).activity.signals[channel], float(channel + 1) / 10);
            }
            require(physics.getSensorCells().at(0).lastMatchAvailable == 0, "No match must invalidate the relocation cache");
        }
    }

    void triggersStatesAndFrontAngles()
    {
        for (int variant = 0; variant < 8; ++variant)
        {
            auto scene = pair();
            scene.neural.at(0).activity.signals[0] = 0.05f;
            if (variant == 0)
            {
                scene.sensors.at(0).flags &= ~UInt(SENSOR_AUTO_TRIGGER);
            }
            if (variant == 1)
            {
                scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            if (variant == 2)
            {
                scene.cells.at(0).state = BIOLOGY_BEING_ACTIVATED;
            }
            if (variant == 3)
            {
                scene.cells.at(0).activationTime = 1;
            }
            if (variant == 4)
            {
                scene.cells.at(0).frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
            }
            if (variant == 5)
            {
                scene.sensors.at(0).flags &= ~UInt(SENSOR_AUTO_TRIGGER);
                scene.neural.at(0).activity.signals[0] = -0.1f;
            }
            if (variant == 6)
            {
                scene.particles.at(0).flags = STATIC_PARTICLE;
            }
            if (variant == 7)
            {
                scene.cells.at(0).state = BIOLOGY_DYING;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], variant < 5 ? 0.05f : 1);
        }
    }

    void relocationUsesCachedIdAndInclusiveRange()
    {
        auto scene = pair();
        scene.particles.at(1).position = {50, 30};
        auto& sensor = scene.sensors.at(0);
        sensor.lastMatchAvailable = 1;
        sensor.lastMatchCreatureIdPart = 501;
        sensor.lastMatchPosition = {50, 30};
        sensor.minRange = 20;
        sensor.maxRange = 20;
        sensor.restrictToColors = 0;
        sensor.minNumCells = 50;
        scene.neural.at(0).activity.signals[0] = -1;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 1);
        near(physics.getNeuralStates().at(0).activity.signals[3], distanceSignal(20));
        require(physics.getSensorCells().at(0).lastMatchCreatureIdPart == 501, "Relocation must follow the cached ID rather than normal filters");
    }

    void relocationUsesFirstMatchInEachColumn()
    {
        auto scene = pair();
        scene.particles.at(0).position = {30, 50};
        scene.particles.at(1).position = {50, 40};
        scene.add({50, 48}, CELL_PARTICLE, 1);
        auto& sensor = scene.sensors.at(0);
        sensor.lastMatchAvailable = 1;
        sensor.lastMatchCreatureIdPart = 501;
        sensor.lastMatchPosition = {50, 50};
        scene.neural.at(0).activity.signals[0] = -1;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto quantizedDistance = std::floor(std::sqrt(500.0f) * 64) / 64;
        near(physics.getNeuralStates().at(0).activity.signals[3], distanceSignal(quantizedDistance));
    }

    void ownConnectionsBlockDetection()
    {
        auto scene = pair();
        scene.particles.at(1).position = {30, 26};
        scene.add({28, 28});
        scene.add({32, 28});
        scene.particles.at(2).connectionStart = 0;
        scene.particles.at(2).connectionCount = 1;
        scene.particles.at(3).connectionStart = 1;
        scene.particles.at(3).connectionCount = 1;
        scene.connections = {{3, 4, 360}, {2, 4, 360}};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 0);
    }

    void solidWallsOccludeOtherModes()
    {
        auto scene = pair();
        for (int y = -2; y <= 2; ++y)
        {
            for (int x = -2; x <= 2; ++x)
            {
                if (std::abs(x) == 2 || std::abs(y) == 2)
                {
                    scene.add({30 + float(x), 30 + float(y)}, SOLID_PARTICLE);
                }
            }
        }
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 0);
    }

    void solidsPublishSurfaceDistanceWithoutChangingCache()
    {
        auto scene = pair();
        scene.properties.at(1).type = SOLID_PARTICLE;
        scene.sensor(0, SENSOR_SOLID);
        scene.sensors.at(0).lastMatchAvailable = 1;
        scene.sensors.at(0).lastMatchPosition = {90, 90};
        scene.neural.at(0).activity.signals[0] = 1;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        auto output = physics.getNeuralStates().at(0).activity;
        near(output.signals[0], 1);
        near(output.signals[2], 1);
        auto distance = 128 * (1 / output.signals[3] - 1);
        require(distance >= 3.234f && distance < 3.5f, "Solid sensing must report the surface of the hit neighborhood");
        near(output.signals[1], 0.5f, 0.07f);
        auto cache = physics.getSensorCells().at(0);
        require(cache.lastMatchAvailable == 1, "A solid match retains an existing cache");
        near(cache.lastMatchPosition.x, 90);
        near(cache.lastMatchPosition.y, 90);
    }

    void densitiesUsePositionsBeforeMovement()
    {
        for (UInt mode : {UInt(SENSOR_ENERGY), UInt(SENSOR_FREE_CELL)})
        {
            Scene scene;
            scene.addCreature();
            scene.add({28, 28});
            scene.sensor(0, mode);
            scene.sensors.at(0).maxRange = 3;
            scene.sensors.at(0).minDensity = mode == SENSOR_ENERGY ? 0.5f : 0.01f;
            if (mode == SENSOR_FREE_CELL)
            {
                scene.add({28, 28}, FREE_CELL_PARTICLE);
                scene.particles.at(1).velocity = {40, 0};
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            if (mode == SENSOR_ENERGY)
            {
                std::vector<EnergyParticle> energy{{{28, 28}, {40, 0}, 64, 0}};
                physics.setEnergyParticles(energy);
            }
            physics.step();
            auto output = physics.getNeuralStates().at(0).activity;
            near(output.signals[0], 1);
            near(output.signals[2], mode == SENSOR_ENERGY ? 1 : 0.01f);
            require(output.signals[3] >= distanceSignal(3), "The density match must lie inside the configured radius");
            near(mode == SENSOR_ENERGY ? physics.getEnergyParticles().at(0).position.x : physics.getParticles().at(1).position.x, 68);
        }
    }

    void periodicNearScanAndOldBuckets()
    {
        for (int variant = 0; variant < 2; ++variant)
        {
            auto scene = pair();
            auto expectedDistance = 4.0f;
            if (variant == 0)
            {
                scene.particles.at(0).position.x = 127;
                scene.particles.at(1).position.x = 1;
                expectedDistance = 2;
            }
            else
            {
                scene.particles.at(1).velocity = {20, 0};
                scene.sensors.at(0).maxRange = 10;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            auto output = physics.getNeuralStates().at(0).activity;
            near(output.signals[0], 1);
            near(output.signals[3], distanceSignal(expectedDistance));
            if (variant == 1)
            {
                near(physics.getParticles().at(1).position.x, 54);
                for (auto detection : physics.getSensorDetections())
                {
                    require(detection.targetCreatureIndex == INVALID_INDEX, "A target moved away from the cached match must not receive a nearby tag");
                }
                physics.step();
                near(physics.getNeuralStates().at(0).activity.signals[0], 0);
            }
        }
    }

    void tagsCoverMatchedAndThreeNearestCreatures()
    {
        auto scene = pair();
        for (auto position : {Float2{34, 31}, Float2{35, 30}, Float2{35, 31}, Float2{36, 30}})
        {
            auto creature = scene.addCreature();
            scene.add(position, CELL_PARTICLE, creature);
        }
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        std::set<UInt> targets;
        for (auto detection : physics.getSensorDetections())
        {
            require(detection.targetCreatureIndex != INVALID_INDEX, "Expected all four detection slots");
            require(detection.detectorCreatureIdPart == 500 && detection.restrictToColors == 1023, "Expected detector identity and color mask");
            targets.insert(detection.targetCreatureIndex);
        }
        require(targets == std::set<UInt>{1, 2, 3, 4}, "Expected the matched and three nearest distinct creatures");
    }

    void functionSchedulingAndRandomStreamsSurviveBatching()
    {
        auto scene = pair();
        auto config = settings();
        config.forceCellFunctionExecution = false;
        config.initialTimestep = 1;
        MetalPhysics scheduled(config);
        scene.upload(scheduled);
        scheduled.step(5);
        near(scheduled.getNeuralStates().at(0).activity.signals[0], 0);
        scheduled.step();
        near(scheduled.getNeuralStates().at(0).activity.signals[0], 1);
        scene.sensor(0, SENSOR_ENERGY);
        std::vector<EnergyParticle> energy{{{30, 30}, {}, 64, 0}};
        MetalPhysics batched(settings());
        MetalPhysics separate(settings());
        scene.upload(batched);
        scene.upload(separate);
        batched.setEnergyParticles(energy);
        separate.setEnergyParticles(energy);
        batched.step(25);
        for (int i = 0; i < 25; ++i)
        {
            separate.step();
        }
        for (UInt channel = 0; channel < NEURAL_SIGNAL_COUNT; ++channel)
        {
            near(batched.getNeuralStates().at(0).activity.signals[channel], separate.getNeuralStates().at(0).activity.signals[channel], 0);
        }
        near(batched.getSensorCells().at(0).lastMatchPosition.x, separate.getSensorCells().at(0).lastMatchPosition.x, 0);
        near(batched.getSensorCells().at(0).lastMatchPosition.y, separate.getSensorCells().at(0).lastMatchPosition.y, 0);
    }

    void invalidUploadsAreRejectedAtomically()
    {
        auto original = pair();
        MetalPhysics physics(settings());
        original.upload(physics);
        for (int variant = 0; variant < 6; ++variant)
        {
            auto scene = original;
            if (variant == 0)
            {
                scene.sensors.pop_back();
            }
            if (variant == 1)
            {
                scene.sensors.at(0).mode = 4;
            }
            if (variant == 2)
            {
                scene.sensors.at(0).lastMatchAvailable = 2;
            }
            if (variant == 3)
            {
                scene.sensors.at(0).lastMatchCreatureIdPart = 65536;
            }
            if (variant == 4)
            {
                scene.sensors.at(0).lastMatchPosition.x = std::numeric_limits<float>::quiet_NaN();
            }
            if (variant == 5)
            {
                scene.sensors.at(0).minDensity = std::numeric_limits<float>::infinity();
            }
            bool rejected = false;
            try
            {
                scene.upload(physics);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid sensor metadata must be rejected");
            require(physics.getSensorCells().at(0).mode == SENSOR_CREATURE, "Rejected upload must retain live state");
        }
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 1);
    }

    void farCreatureRaysAndColorRadius()
    {
        auto scene = pair();
        scene.particles.at(0).position = {30, 30};
        scene.particles.at(1).position = {50, 30};
        for (int y = 20; y <= 40; ++y)
        {
            for (int x = 50; x <= 58; ++x)
            {
                scene.add({float(x), float(y)}, CELL_PARTICLE, 1);
            }
        }
        auto config = settings();
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        auto output = physics.getNeuralStates().at(0).activity;
        near(output.signals[0], 1);
        near(output.signals[2], 0.5f);
        require(output.signals[3] <= distanceSignal(20) && output.signals[3] > distanceSignal(30), "Far rays must find the target wall");
        config.sensorRadius.at(0) = 10;
        MetalPhysics restricted(config);
        scene.upload(restricted);
        restricted.step();
        near(restricted.getNeuralStates().at(0).activity.signals[0], 0);
    }

    void radiationBirthsContributeToDensity()
    {
        auto scene = pair();
        scene.particles.at(0).position = {28, 28};
        scene.sensor(0, SENSOR_ENERGY);
        scene.sensors.at(0).maxRange = 3;
        scene.sensors.at(0).minDensity = 0.00001f;
        auto config = settings();
        config.enableRadiation = true;
        config.radiationProbability = 1;
        config.radiationType1Strength.fill(0.1f);
        for (auto& energy : scene.energies)
        {
            energy.age = 1;
        }
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getEnergyParticles().size() == 2, "Both cells must radiate before the density snapshot");
        near(physics.getNeuralStates().at(0).activity.signals[0], 1);
    }

    void multipleSensorGroupsAndGrowthPreserveMetadata()
    {
        Scene scene;
        scene.addCreature();
        for (UInt i = 0; i < 65; ++i)
        {
            auto index = scene.add({20 + float(i % 10) * 2, 20 + float(i / 10) * 2});
            scene.sensor(index, SENSOR_ENERGY);
            scene.sensors.at(index).maxRange = 8;
            scene.sensors.at(index).minDensity = 0;
        }
        auto config = settings();
        config.enableEnergyTransformation = true;
        MetalPhysics physics(config);
        scene.upload(physics);
        std::vector<EnergyParticle> energy{{{90, 90}, {}, 100, 0}};
        physics.setEnergyParticles(energy);
        physics.step();
        require(physics.getParticles().size() == 66 && physics.getSensorCells().size() == 66, "Object growth must resize sensor metadata");
        for (UInt i = 0; i < 65; ++i)
        {
            near(physics.getNeuralStates().at(i).activity.signals[0], 1);
            require(physics.getSensorCells().at(i).lastMatchAvailable == 1, "Each sensor group must publish its own cache");
        }
        require(physics.getSignalCells().at(65).type == 0 && physics.getSensorCells().at(65).lastMatchAvailable == 0,
            "A new free cell must not inherit sensor state");
        physics.step();
        for (UInt i = 0; i < 65; ++i)
        {
            near(physics.getNeuralStates().at(i).activity.signals[0], 1);
        }
    }

    void verifyDetectionIndex(MetalPhysics const& physics)
    {
        auto tags = physics.getSensorDetections();
        auto index = physics.analyzeSensorDetections();
        std::vector<UInt> counts(index.ranges.size());
        std::vector<bool> seen(tags.size());
        for (auto const& tag : tags)
        {
            if (tag.targetCreatureIndex != INVALID_INDEX)
            {
                ++counts.at(tag.targetCreatureIndex);
            }
        }
        UInt start = 0;
        for (std::size_t creature = 0; creature < index.ranges.size(); ++creature)
        {
            auto range = index.ranges.at(creature);
            require(range.start == start && range.count == counts.at(creature), "Sensor detection ranges must partition the live tags");
            for (UInt offset = 0; offset < range.count; ++offset)
            {
                auto record = index.indices.at(range.start + offset);
                require(!seen.at(record) && tags.at(record).targetCreatureIndex == creature, "Every indexed tag must occur once under its target creature");
                seen.at(record) = true;
            }
            start += range.count;
        }
        require(index.indices.size() == start, "The index must contain exactly the live tags");
        for (std::size_t i = 0; i < tags.size(); ++i)
        {
            require(seen.at(i) == (tags.at(i).targetCreatureIndex != INVALID_INDEX), "The index must not omit or invent live tags");
        }
    }

    void denseDetectionIndexAndReset()
    {
        Scene scene;
        for (UInt i = 0; i < 258; ++i)
        {
            scene.addCreature();
        }
        for (UInt i = 0; i < 257; ++i)
        {
            auto object = scene.add({30 + float(i) / 65536, 30}, CELL_PARTICLE, i);
            scene.sensor(object);
            scene.sensors.at(object).restrictToColors = 2;
            scene.sensors.at(object).maxRange = 4;
        }
        scene.add({34, 30}, CELL_PARTICLE, 257);
        scene.properties.at(257).color = 1;
        scene.particles.at(257).velocity = {2, 0};
        MetalPhysics physics(settings());
        scene.upload(physics);
        verifyDetectionIndex(physics);
        require(physics.analyzeSensorDetections().indices.empty(), "Fresh uploads must have an empty tag index");
        physics.step();
        verifyDetectionIndex(physics);
        require(physics.analyzeSensorDetections().ranges.at(257).count == 257, "All concurrent sensors must be indexed under their common target");
        physics.step();
        verifyDetectionIndex(physics);
        require(physics.analyzeSensorDetections().indices.empty(), "The next execution must clear tags for targets that moved out of range");
    }

    void detectionIndexPreservesRepeatedDetectorMasks()
    {
        Scene scene;
        scene.addCreature();
        scene.addCreature();
        scene.add({30, 29});
        scene.add({30, 31});
        scene.sensor(0);
        scene.sensor(1);
        scene.sensors.at(0).restrictToColors = 2;
        scene.sensors.at(1).restrictToColors = 4;
        scene.add({34, 29}, CELL_PARTICLE, 1);
        scene.add({34, 31}, CELL_PARTICLE, 1);
        scene.properties.at(2).color = 1;
        scene.properties.at(3).color = 2;
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        verifyDetectionIndex(physics);
        auto index = physics.analyzeSensorDetections();
        auto tags = physics.getSensorDetections();
        require(index.ranges.at(1).count == 2, "Both sensors must retain their color restrictions in the target index");
        UInt mask = 0;
        for (auto entry : index.indices)
        {
            require(tags.at(entry).detectorCreatureIdPart == 500, "Repeated tags must retain the detecting creature identity");
            mask |= tags.at(entry).restrictToColors;
        }
        require(mask == 6, "Indexing must preserve the union of masks for the same detector and target");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"Near creature outputs and cache", nearCreaturePublishesChannelsAndCache},
        {"Filters and no-match channel retention", filtersAndNoMatchRetention},
        {"Triggers, readiness, static and dying cells", triggersStatesAndFrontAngles},
        {"Cached-ID relocation and inclusive range", relocationUsesCachedIdAndInclusiveRange},
        {"First relocation match in each column", relocationUsesFirstMatchInEachColumn},
        {"Own-connection blocking", ownConnectionsBlockDetection},
        {"Solid-wall occlusion", solidWallsOccludeOtherModes},
        {"Solid surface distance and cache retention", solidsPublishSurfaceDistanceWithoutChangingCache},
        {"Density snapshots before movement", densitiesUsePositionsBeforeMovement},
        {"Periodic scans and old object buckets", periodicNearScanAndOldBuckets},
        {"Matched and nearby attacker tags", tagsCoverMatchedAndThreeNearestCreatures},
        {"Scheduling and random-stream batching", functionSchedulingAndRandomStreamsSurviveBatching},
        {"Atomic invalid-upload rejection", invalidUploadsAreRejectedAtomically},
        {"Far-creature rays and per-color radius", farCreatureRaysAndColorRadius},
        {"Radiation births in the density snapshot", radiationBirthsContributeToDensity},
        {"Multiple sensor groups and object growth", multipleSensorGroupsAndGrowthPreserveMetadata},
        {"Dense detection index and reset", denseDetectionIndexAndReset},
        {"Repeated detector color masks", detectionIndexPreservesRepeatedDetectorMasks}};
    UInt passed = 0;
    for (auto const& [name, test] : tests)
    {
        try
        {
            test();
            ++passed;
            std::cout << "PASS " << name << '\n';
        }
        catch (std::exception const& error)
        {
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        }
    }
    std::cout << passed << '/' << tests.size() << " Metal sensor checks passed\n";
    return passed == tests.size() ? 0 : 1;
}
