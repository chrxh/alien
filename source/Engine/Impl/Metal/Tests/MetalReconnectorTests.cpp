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

    void near(float actual, float expected)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= 1.0e-4f,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableReconnectors = true;
        result.reconnectorRadius.fill(5);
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
        std::vector<SignalCellData> signals;
        std::vector<NeuralStateData> neural;
        std::vector<CreatureStateData> creatures{{50000, 0, 1, 0, 0, 7, 0}, {60000, 0, 1, 0, 0, 8, 0}};

        explicit Scene(UInt count)
        {
            for (UInt i = 0; i < count; ++i)
            {
                particles.push_back({{20 + 3 * float(i % 20), 40 + 3 * float(i / 20)}, {}, 0, 0, 0, 0});
                properties.push_back({CELL_PARTICLE, 50000, 0, 0, 0});
                energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
                CellStateData cell;
                cell.creatureIndex = 0;
                cells.push_back(cell);
                signals.emplace_back();
                neural.emplace_back();
            }
        }

        void type(UInt index, UInt value, UInt family = 0)
        {
            properties.at(index).type = value;
            properties.at(index).creatureIdLow = value == CELL_PARTICLE ? (family == 0 ? 50000 : 60000) : 0;
            cells.at(index).creatureIndex = value == CELL_PARTICLE ? family : UInt(INVALID_INDEX);
            energies.at(index).energy = value == CELL_PARTICLE ? 0 : 100;
            energies.at(index).usableEnergy = value == CELL_PARTICLE ? 100 : 0;
        }

        void reconnector(UInt index = 0, UInt mode = RECONNECT_SOLID, float activation = 1)
        {
            signals.at(index).type = SIGNAL_RECONNECTOR_CELL;
            signals.at(index).mode = mode;
            neural.at(index).activity.signals[0] = activation;
        }

        void link(UInt index, std::initializer_list<UInt> targets)
        {
            auto& particle = particles.at(index);
            particle.connectionStart = UInt(connections.size());
            particle.connectionCount = UInt(targets.size());
            for (auto target : targets)
            {
                auto delta = Float2{particles.at(target).position.x - particle.position.x, particles.at(target).position.y - particle.position.y};
                connections.push_back({target, std::hypot(delta.x, delta.y), 360.0f / float(targets.size())});
            }
        }

        void upload(MetalPhysics& physics) const
        {
            auto families = creatures;
            for (UInt family = 0; family < families.size(); ++family)
            {
                UInt count = 0;
                for (UInt index = 0; index < particles.size(); ++index)
                {
                    count += properties.at(index).type == CELL_PARTICLE && cells.at(index).creatureIndex == family ? 1u : 0u;
                }
                families.at(family).numCells = std::max(families.at(family).numCells, count);
            }
            physics.setParticles(particles, connections, properties, energies, cells, families, {}, neural, signals);
            physics.setEnergyParticles({}, {}, 100000);
        }
    };

    bool connected(MetalPhysics const& physics, UInt source, UInt target)
    {
        auto particles = physics.getParticles();
        auto connections = physics.getConnectionStorage();
        auto object = particles.at(source);
        for (UInt i = 0; i < object.connectionCount; ++i)
        {
            if (connections.at(object.connectionStart + i).particleIndex == target)
            {
                return true;
            }
        }
        return false;
    }

    float success(MetalPhysics const& physics, UInt index = 0)
    {
        return physics.getNeuralStates().at(index).activity.signals[RECONNECTOR_SUCCESS_CHANNEL];
    }

    void modesSelectTheClosestEligibleObject()
    {
        for (UInt mode = 0; mode < 3; ++mode)
        {
            Scene scene(4);
            scene.reconnector(0, mode);
            scene.type(1, FLUID_PARTICLE);
            scene.type(2, mode == RECONNECT_SOLID ? SOLID_PARTICLE : mode == RECONNECT_FREE_CELL ? FREE_CELL_PARTICLE : CELL_PARTICLE, 1);
            scene.particles.at(1).position = {21, 40};
            scene.particles.at(2).position = {22, 40};
            scene.particles.at(3).position = {23, 40};
            if (mode == RECONNECT_CREATURE)
            {
                scene.cells.at(2).state = BIOLOGY_UNDER_CONSTRUCTION;
                scene.cells.at(2).activationTime = 100;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            require(connected(physics, 0, 2) && connected(physics, 2, 0), "Each mode must create a reciprocal bond to its eligible object");
            near(success(physics), 1);
            require(physics.getGraphUpdateStats().addedConnections == 2, "A successful pair must add two directed connections");
        }
    }

    void colorsFilterBeforeDistanceAndCapacityDoesNotChooseAFallback()
    {
        Scene scene(4);
        scene.reconnector(0, RECONNECT_FREE_CELL);
        scene.signals.at(0).reconnectorColors = 1u << 3;
        for (UInt i = 1; i < 4; ++i)
        {
            scene.type(i, FREE_CELL_PARTICLE);
            scene.particles.at(i).position = {20 + float(i), 40};
            scene.properties.at(i).color = i == 1 ? 2 : 3;
        }
        MetalPhysics colors(settings());
        scene.upload(colors);
        colors.step();
        require(connected(colors, 0, 2), "A closer forbidden color must not hide the next eligible target");
        Scene full(9);
        full.reconnector(0, RECONNECT_FREE_CELL);
        full.type(1, FREE_CELL_PARTICLE);
        full.type(2, FREE_CELL_PARTICLE);
        full.particles.at(1).position = {21, 40};
        full.particles.at(2).position = {23, 40};
        full.link(1, {3, 4, 5, 6, 7, 8});
        for (UInt i = 3; i < 9; ++i)
        {
            full.link(i, {1});
        }
        MetalPhysics capacity(settings());
        full.upload(capacity);
        capacity.step();
        require(capacity.getParticles().at(0).connectionCount == 0, "A full closest target must prevent a farther fallback");
        near(success(capacity), 0);
    }

    void creatureSizeAndLineageRestrictionsUseLiveMetadata()
    {
        for (UInt variant = 0; variant < 6; ++variant)
        {
            Scene scene(2);
            scene.reconnector(0, RECONNECT_CREATURE);
            scene.type(1, CELL_PARTICLE, 1);
            scene.particles.at(1).position = {22, 40};
            scene.creatures.at(1).numCells = 17;
            auto& signal = scene.signals.at(0);
            signal.reconnectorMinCells = variant == 0 ? 18 : 17;
            signal.reconnectorMaxCells = variant == 1 ? 16 : 17;
            signal.lineageRestriction = variant == 2 || variant == 3 ? 1 : variant == 4 || variant == 5 ? 2 : 0;
            if (variant == 3 || variant == 4)
            {
                scene.creatures.at(1).lineageId = 7;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            require(connected(physics, 0, 1) == (variant == 3 || variant == 5), "Size and lineage restrictions must apply to the target's creature");
        }
    }

    void manualThresholdsCadenceAndReadinessArePreserved()
    {
        for (UInt variant = 0; variant < 5; ++variant)
        {
            Scene scene(2);
            scene.reconnector();
            scene.type(1, SOLID_PARTICLE);
            scene.particles.at(1).position = {22, 40};
            scene.neural.at(0).activity.signals[RECONNECTOR_SUCCESS_CHANNEL] = 0.75f;
            if (variant == 0)
            {
                scene.neural.at(0).activity.signals[0] = std::nextafter(0.1f, 0.0f);
            }
            if (variant == 1)
            {
                scene.cells.at(0).activationTime = 100;
            }
            if (variant == 2)
            {
                scene.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            if (variant == 3)
            {
                scene.particles.at(0).flags = STATIC_PARTICLE;
                scene.neural.at(0).activity.signals[0] = 0.1f;
            }
            if (variant == 4)
            {
                scene.cells.at(0).state = BIOLOGY_DYING;
            }
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            require(connected(physics, 0, 1) == (variant >= 3), "Only eligible triggered cells may reconnect, including static and dying sources");
            if (variant < 3)
            {
                near(success(physics), 0.75f);
            }
        }
        auto config = settings();
        config.initialTimestep = 1;
        Scene scene(2);
        scene.reconnector();
        scene.type(1, SOLID_PARTICLE);
        scene.particles.at(1).position = {22, 40};
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step(5);
        require(!connected(physics, 0, 1), "Queries must wait for a function slot");
        physics.step();
        require(connected(physics, 0, 1), "The next function slot must execute the query");
    }

    void negativeActivationRemovesOnlyExternalBonds()
    {
        Scene scene(6);
        scene.reconnector(0, RECONNECT_CREATURE, -0.1f);
        scene.signals.at(0).reconnectorColors = 0;
        scene.type(2, CELL_PARTICLE, 1);
        scene.type(3, SOLID_PARTICLE);
        scene.type(4, FREE_CELL_PARTICLE);
        scene.type(5, FLUID_PARTICLE);
        scene.link(0, {1, 2, 3, 4, 5});
        for (UInt i = 1; i < 6; ++i)
        {
            scene.link(i, {0});
        }
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 1 && connected(physics, 0, 1), "Removal must preserve same-creature cell bonds");
        for (UInt i = 2; i < 6; ++i)
        {
            require(!connected(physics, 0, i) && !connected(physics, i, 0), "Foreign and non-cell bonds must be deleted at both ends");
        }
        near(physics.getConnectionStorage().at(physics.getParticles().at(0).connectionStart).angleFromPrevious, 360);
        require(physics.getGraphUpdateStats().removedConnections == 8, "Deletion counts must include both directions");
        near(success(physics), 1);
    }

    void existingAndTwoHopConnectionsAreExcluded()
    {
        Scene scene(4);
        scene.reconnector(0, RECONNECT_FREE_CELL);
        scene.type(2, FREE_CELL_PARTICLE);
        scene.type(3, FREE_CELL_PARTICLE);
        scene.particles.at(1).position = {20, 41};
        scene.particles.at(2).position = {20, 42};
        scene.particles.at(3).position = {23, 40};
        scene.link(0, {1});
        scene.link(1, {0, 2});
        scene.link(2, {1});
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        require(!connected(physics, 0, 2) && connected(physics, 0, 3), "A two-hop neighbor must be excluded before selecting the next target");
    }

    void crossingChecksUseTheAttackerRadiusAndIgnoreForeignCells()
    {
        for (UInt variant = 0; variant < 3; ++variant)
        {
            Scene scene(4);
            scene.reconnector(0, RECONNECT_FREE_CELL);
            scene.type(1, FREE_CELL_PARTICLE);
            scene.particles.at(1).position = {24, 40};
            scene.particles.at(2).position = {22, 39};
            scene.particles.at(3).position = {22, 41};
            if (variant == 2)
            {
                scene.type(2, CELL_PARTICLE, 1);
                scene.type(3, CELL_PARTICLE, 1);
            }
            scene.link(2, {3});
            scene.link(3, {2});
            auto config = settings();
            config.attackerRadius.fill(variant == 1 ? 2 : 3);
            MetalPhysics physics(config);
            scene.upload(physics);
            physics.step();
            require(connected(physics, 0, 1) == (variant != 0), "Own crossing bonds must use the attacker radius; foreign cell bonds must not block");
        }
    }

    void insertionPreservesReferenceAnglesAndReportsQueuedSuccess()
    {
        for (bool collinear : {false, true})
        {
            Scene scene(3);
            scene.reconnector();
            scene.type(2, SOLID_PARTICLE);
            scene.particles.at(1).position = collinear ? Float2{22, 40} : Float2{20, 42};
            scene.particles.at(2).position = collinear ? Float2{24, 40} : Float2{22, 40};
            scene.link(0, {1});
            scene.link(1, {0});
            MetalPhysics physics(settings());
            scene.upload(physics);
            physics.step();
            require(connected(physics, 0, 2) == !collinear, "Collinear insertion must fail without modifying the existing graph");
            near(success(physics), 1);
            auto particle = physics.getParticles().at(0);
            auto storage = physics.getConnectionStorage();
            near(storage.at(particle.connectionStart).angleFromPrevious, collinear ? 360 : 90);
            if (!collinear)
            {
                near(storage.at(particle.connectionStart + 1).angleFromPrevious, 270);
            }
        }
    }

    void failedSecondEndpointRollsBackTheWholePair()
    {
        Scene scene(4);
        scene.reconnector();
        scene.type(2, SOLID_PARTICLE);
        scene.particles.at(1).position = {20, 42};
        scene.particles.at(2).position = {22, 40};
        scene.particles.at(3).position = {20, 40};
        scene.link(0, {1});
        scene.link(1, {0});
        scene.link(2, {3});
        scene.link(3, {2});
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step();
        require(!connected(physics, 0, 2) && physics.getParticles().at(0).connectionCount == 1
            && physics.getParticles().at(2).connectionCount == 1, "A rejected second endpoint must roll back the first endpoint");
        near(success(physics), 1);
        require(physics.getGraphUpdateStats().addedConnections == 0, "A rolled-back pair must not affect graph counts");
    }

    void preMotionGridAndPeriodicRawRangeArePreserved()
    {
        Scene scene(3);
        scene.reconnector(0, RECONNECT_FREE_CELL);
        scene.type(1, FREE_CELL_PARTICLE);
        scene.type(2, FREE_CELL_PARTICLE);
        scene.particles.at(1).position = {25.1f, 40};
        scene.particles.at(1).velocity = {-20, 0};
        scene.particles.at(2).position = {21.1f, 40};
        scene.particles.at(2).velocity = {50, 0};
        auto config = settings();
        config.reconnectorRadius.fill(4);
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getParticles().at(0).connectionCount == 0, "Queries must use pre-motion bins but current object distances");
        Scene periodic(2);
        periodic.reconnector(0, RECONNECT_FREE_CELL);
        periodic.type(1, FREE_CELL_PARTICLE);
        periodic.particles.at(0).position = {0.1f, 40};
        periodic.particles.at(1).position = {127.9f, 40};
        MetalPhysics wrapped(config);
        periodic.upload(wrapped);
        wrapped.step();
        require(!connected(wrapped, 0, 1), "A periodic neighbor outside the raw range gate must remain excluded");
    }

    void compactionAndNewbornGrowthPreserveQueries()
    {
        auto config = settings();
        config.enableVoids = true;
        config.enableCellAging = true;
        config.enableCellStates = true;
        Scene scene(3);
        scene.signals.at(0).type = SIGNAL_VOID_CELL;
        scene.particles.at(0).position = {100, 100};
        scene.reconnector(1);
        scene.signals.at(1).reconnectorColors = 8;
        scene.signals.at(1).reconnectorMinCells = 17;
        scene.signals.at(1).reconnectorMaxCells = 33;
        scene.signals.at(1).lineageRestriction = 2;
        scene.cells.at(1).activationTime = 2;
        scene.particles.at(1).position = {20, 40};
        scene.type(2, SOLID_PARTICLE);
        scene.particles.at(2).position = {22, 40};
        MetalPhysics removal(config);
        scene.upload(removal);
        removal.step(7);
        require(removal.getObjectIds() == std::vector<UInt64>{2, 3} && connected(removal, 0, 1), "Leading-row removal must preserve the reconnector and its query buffers");
        auto state = removal.getSignalCells().at(0);
        require(state.reconnectorColors == 8 && state.reconnectorMinCells == 17 && state.reconnectorMaxCells == 33 && state.lineageRestriction == 2,
            "Compaction must preserve every added reconnector state word");
        config.enableVoids = false;
        config.enableEnergyTransformation = true;
        config.particleSplitEnergy.fill(100);
        Scene single(1);
        single.reconnector(0, RECONNECT_FREE_CELL);
        single.cells.at(0).activationTime = 2;
        MetalPhysics growth(config);
        single.upload(growth);
        std::array<EnergyParticle, 1> photons{{EnergyParticle{{22, 40}, {}, 100, 0}}};
        std::array<UInt64, 1> ids{100001};
        growth.setEnergyParticles(photons, ids, 100002);
        growth.step(7);
        require(growth.getParticles().size() == 2 && connected(growth, 0, 1), "Newborn growth must extend the shared query grid and target buffers");
    }

    void repeatedQueriesGrowTheGraphAndStopAtExistingTargets()
    {
        Scene scene(4);
        scene.reconnector();
        for (UInt i = 1; i < 4; ++i)
        {
            scene.type(i, SOLID_PARTICLE);
        }
        scene.particles.at(1).position = {21, 40};
        scene.particles.at(2).position = {20, 42};
        scene.particles.at(3).position = {17, 40};
        MetalPhysics physics(settings());
        scene.upload(physics);
        physics.step(13);
        require(physics.getParticles().at(0).connectionCount == 3, "Repeated queries must insert successive eligible targets");
        physics.step(6);
        near(success(physics), 0);
        require(physics.getParticles().at(0).connectionCount == 3, "Existing targets must not acquire duplicate edges");
    }

    void independentWorkgroupsCreateAllReciprocalPairs()
    {
        auto config = settings();
        config.worldWidth = 512;
        config.worldHeight = 512;
        Scene scene(256);
        for (UInt pair = 0; pair < 128; ++pair)
        {
            auto center = Float2{12 + 24 * float(pair % 16), 12 + 24 * float(pair / 16)};
            scene.reconnector(2 * pair);
            scene.type(2 * pair + 1, SOLID_PARTICLE);
            scene.particles.at(2 * pair).position = center;
            scene.particles.at(2 * pair + 1).position = {center.x + 2, center.y};
        }
        MetalPhysics physics(config);
        scene.upload(physics);
        physics.step();
        require(physics.getGraphUpdateStats().addedConnections == 256, "Every independent workgroup must commit both directions");
        physics.step(3);
        for (UInt pair = 0; pair < 128; ++pair)
        {
            require(connected(physics, 2 * pair, 2 * pair + 1) && connected(physics, 2 * pair + 1, 2 * pair),
                "New pairs must remain valid after rebuilding incoming adjacency");
            near(success(physics, 2 * pair), 1);
        }
    }

    void invalidSettingsAndUploadsAreRejectedTransactionally()
    {
        for (UInt variant = 0; variant < 3; ++variant)
        {
            auto config = settings();
            config.reconnectorRadius.at(0) = variant == 0 ? -1 : variant == 1 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
            bool rejected = false;
            try
            {
                MetalPhysics invalid(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Nonfinite and negative query radii must be rejected");
        }
        Scene scene(1);
        scene.reconnector();
        MetalPhysics physics(settings());
        scene.upload(physics);
        for (UInt variant = 0; variant < 3; ++variant)
        {
            auto invalid = scene;
            if (variant == 0)
            {
                invalid.signals.at(0).mode = 3;
            }
            if (variant == 1)
            {
                invalid.signals.at(0).reconnectorColors = 65536;
            }
            if (variant == 2)
            {
                invalid.signals.at(0).lineageRestriction = 3;
            }
            bool rejected = false;
            try
            {
                invalid.upload(physics);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            auto actual = physics.getSignalCells().at(0);
            require(rejected && actual.mode == RECONNECT_SOLID && actual.reconnectorColors == 1023 && actual.lineageRestriction == 0,
                "Invalid upload metadata must leave the previous simulation intact");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"mode and target selection", modesSelectTheClosestEligibleObject},
        {"color, distance, and capacity order", colorsFilterBeforeDistanceAndCapacityDoesNotChooseAFallback},
        {"creature size and lineage", creatureSizeAndLineageRestrictionsUseLiveMetadata},
        {"manual thresholds and readiness", manualThresholdsCadenceAndReadinessArePreserved},
        {"external bond removal", negativeActivationRemovesOnlyExternalBonds},
        {"connected and two-hop exclusions", existingAndTwoHopConnectionsAreExcluded},
        {"crossing graph and attacker radius", crossingChecksUseTheAttackerRadiusAndIgnoreForeignCells},
        {"reference angles and queued success", insertionPreservesReferenceAnglesAndReportsQueuedSuccess},
        {"reciprocal insertion rollback", failedSecondEndpointRollsBackTheWholePair},
        {"pre-motion and periodic range", preMotionGridAndPeriodicRawRangeArePreserved},
        {"compaction and newborn growth", compactionAndNewbornGrowthPreserveQueries},
        {"repeated graph growth", repeatedQueriesGrowTheGraphAndStopAtExistingTargets},
        {"independent workgroup pairs", independentWorkgroupsCreateAllReciprocalPairs},
        {"settings and transactional upload", invalidSettingsAndUploadsAreRejectedTransactionally}};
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
    std::cout << passed << '/' << tests.size() << " Metal reconnector tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
