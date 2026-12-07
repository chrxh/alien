#include <Engine/Impl/Metal/MetalPhysics.h>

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
        require(std::isfinite(actual) && std::abs(actual - expected) < 1.0e-4f,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    float encodeDistance(float distance)
    {
        return 1 / (1 + distance / 128);
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableDepots = true;
        result.enableCommunication = true;
        result.forceCellFunctionExecution = true;
        result.maxVelocity = 100;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<CreatureStateData> creatures;
        std::vector<NeuralNetworkData> networks;
        std::vector<NeuralStateData> states;
        std::vector<SignalCellData> signals;
    };

    Scene scene(UInt count)
    {
        Scene result;
        for (UInt i = 0; i < count; ++i)
        {
            auto creatureId = UInt64(1000000000000ull) + i;
            result.particles.push_back({{20 + float(i) * 2, 40}, {}, 0, 0, 0, 0});
            result.properties.push_back({CELL_PARTICLE, UInt(creatureId), UInt(creatureId >> 32), 0});
            result.energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
            CellStateData cell;
            cell.frontAngle = 0;
            result.cells.push_back(cell);
            result.creatures.push_back({creatureId, 0, 1, 0, 0, 7, 0});
            result.networks.emplace_back();
            result.states.emplace_back();
            result.signals.emplace_back();
        }
        return result;
    }

    void sender(Scene& data, UInt index)
    {
        data.signals.at(index).type = SIGNAL_COMMUNICATOR_CELL;
        data.signals.at(index).mode = COMMUNICATOR_SENDER;
        data.signals.at(index).senderRange = 10;
        auto& signal = data.states.at(index).activity.signals;
        signal[0] = 1;
        signal[1] = 0.5f;
        signal[2] = 0.75f;
        signal[3] = 0.5f;
        signal[4] = -0.4f;
    }

    void receiver(Scene& data, UInt index)
    {
        data.signals.at(index).type = SIGNAL_COMMUNICATOR_CELL;
        data.signals.at(index).mode = COMMUNICATOR_RECEIVER;
    }

    Scene pair()
    {
        auto data = scene(2);
        sender(data, 0);
        receiver(data, 1);
        return data;
    }

    void upload(MetalPhysics& physics, Scene const& data)
    {
        physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, data.creatures, data.networks, data.states, data.signals);
    }

    void communicationCopiesPayloadAndTranslatesDistance()
    {
        auto data = pair();
        data.states.at(1).activity.memory[0] = 0.4f;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto output = physics.getNeuralStates().at(1).activity;
        near(output.signals[0], 1);
        near(output.signals[1], 0.5f);
        near(output.signals[2], 0.75f);
        near(output.signals[3], encodeDistance(130));
        near(output.signals[4], -0.4f);
        near(output.memory[0], 0.4f);
        data.states.at(0).activity.signals[3] = -1;
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(1).activity.signals[3], 0);
    }

    void senderFiltersAndLineageRestrictionsMatch()
    {
        for (int variant = 0; variant < 10; ++variant)
        {
            auto data = pair();
            if (variant == 0)
            {
                data.properties.at(0).type = FREE_CELL_PARTICLE;
            }
            if (variant == 1)
            {
                data.properties.at(1).creatureIdLow = data.properties.at(0).creatureIdLow;
                data.properties.at(1).creatureIdHigh = data.properties.at(0).creatureIdHigh;
            }
            if (variant == 2)
            {
                data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            if (variant == 3)
            {
                data.cells.at(0).activationTime = 1;
            }
            if (variant == 4)
            {
                data.states.at(0).activity.signals[0] = 0.0999f;
            }
            if (variant == 5)
            {
                data.cells.at(0).frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
            }
            if (variant == 6)
            {
                data.cells.at(1).frontAngle = BIOLOGY_UNSET_FRONT_ANGLE;
            }
            if (variant == 7)
            {
                data.signals.at(1).receiverColors = 2;
            }
            if (variant == 8)
            {
                data.signals.at(1).lineageRestriction = 1;
                data.creatures.at(1).lineageId = 8;
            }
            if (variant == 9)
            {
                data.signals.at(1).lineageRestriction = 2;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(1).activity.signals[2], 0);
        }
    }

    void unreadyReceiversAndExactTriggersRemainEligible()
    {
        for (auto state : {BIOLOGY_UNDER_CONSTRUCTION, BIOLOGY_BEING_ACTIVATED, BIOLOGY_DYING})
        {
            auto data = pair();
            data.cells.at(1).state = state;
            data.cells.at(1).activationTime = 100;
            data.particles.at(1).flags = STATIC_PARTICLE;
            data.states.at(0).activity.signals[0] = -0.1f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(1).activity.signals[2], 0.75f);
        }
    }

    void onewayUsesTheEncodedFacingDirection()
    {
        for (float angle : {95.0f, 105.0f, -95.0f, -105.0f})
        {
            auto data = pair();
            auto radians = angle * (3.14159265358979323846f / 180);
            data.particles.at(1).position = {20 + std::sin(radians) * 5, 40 - std::cos(radians) * 5};
            data.signals.at(0).flags = COMMUNICATOR_ONEWAY;
            data.states.at(0).activity.signals[1] = 0;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(1).activity.signals[2], std::abs(angle) > 100 ? 0.75f : 0);
        }
    }

    void closestRouteWinsAndExistingCloserSignalsAreKept()
    {
        auto data = scene(3);
        sender(data, 0);
        sender(data, 1);
        receiver(data, 2);
        data.particles.at(1).position = {30, 40};
        data.particles.at(2).position = {25, 40};
        data.states.at(1).activity.signals[2] = -0.5f;
        data.states.at(1).activity.signals[3] = encodeDistance(50);
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(2).activity.signals[2], -0.5f);
        near(physics.getNeuralStates().at(2).activity.signals[3], encodeDistance(55));
        data.states.at(2).activity.signals[3] = encodeDistance(10);
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(2).activity.signals[2], 0);
    }

    void periodicAndZeroRangeSearchUsesIntegerBuckets()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto data = pair();
            data.signals.at(0).senderRange = variant == 0 || variant == 3 ? 1u : 0u;
            data.particles.at(0).position = variant == 0 ? Float2{0.1f, 40} : Float2{20.99f, 40.99f};
            data.particles.at(1).position = variant == 0 ? Float2{127.9f, 40} : variant == 1 ? Float2{20.01f, 40.01f}
                : variant == 2 ? Float2{21.01f, 40.99f} : Float2{21.01f, 41.01f};
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(1).activity.signals[2], variant < 2 ? 0.75f : 0);
        }
    }

    void communicationUsesOldReceiverBucketsAndNewSenderPositions()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto data = pair();
            data.particles.at(0).position = {20.1f, 40};
            data.particles.at(1).position = {variant == 0 || variant == 2 ? 22.1f : 21.1f, 40};
            data.particles.at(1).velocity = {variant == 0 ? -10.0f : variant == 1 ? 10.0f : 0.0f, 0};
            data.particles.at(0).velocity = {variant == 2 ? 10.0f : 0.0f, 0};
            data.signals.at(0).senderRange = 1;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(1).activity.signals[2], variant == 0 ? 0 : 0.75f);
            if (variant == 1)
            {
                near(physics.getNeuralStates().at(1).activity.signals[3], encodeDistance(130));
            }
        }
    }

    void connectionReferenceAndFrontAnglesAreTranslated()
    {
        auto data = scene(3);
        sender(data, 0);
        receiver(data, 1);
        data.particles.at(2).position = {21, 40};
        data.particles.at(0).connectionStart = 0;
        data.particles.at(0).connectionCount = 1;
        data.particles.at(2).connectionStart = 1;
        data.particles.at(2).connectionCount = 1;
        data.connections = {{2, 1, 360}, {0, 1, 360}};
        data.cells.at(0).frontAngle = 30;
        data.cells.at(1).frontAngle = 15;
        data.states.at(0).activity.signals[1] = 0;
        data.states.at(0).activity.signals[3] = 0;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(1).activity.signals[1], 105.0f / 180);
    }

    void manyReceiversAcrossThreadgroupsReceiveWithoutPayloadTearing()
    {
        auto data = scene(1026);
        sender(data, 0);
        data.particles.at(0).position = {20, 20};
        data.signals.at(0).senderRange = 64;
        data.states.at(0).activity.signals[3] = 0;
        for (UInt i = 1; i < 1026; ++i)
        {
            receiver(data, i);
            data.particles.at(i).position = {20.25f + float((i - 1) % 33), 20.25f + float((i - 1) / 33)};
        }
        auto config = settings();
        config.worldWidth = 256;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        auto actual = physics.getNeuralStates();
        for (UInt i = 1; i < 1026; ++i)
        {
            near(actual.at(i).activity.signals[2], 0.75f);
            near(actual.at(i).activity.signals[4], -0.4f);
        }
    }

    void functionCadenceAndHighlightOrderingArePreserved()
    {
        auto data = pair();
        auto config = settings();
        config.forceCellFunctionExecution = false;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(1).activity.signals[2], 0.75f);
        data.states.at(0).activity.signals[2] = -0.5f;
        upload(physics, data);
        physics.step(5);
        near(physics.getNeuralStates().at(1).activity.signals[2], 0);
        physics.step();
        near(physics.getNeuralStates().at(1).activity.signals[2], -0.5f);
        config.enableNeuralSignals = true;
        MetalPhysics neural(config);
        data.networks.at(0).biases[0] = 1;
        data.networks.at(0).biases[1] = 0.5f;
        data.networks.at(0).biases[2] = 0.75f;
        upload(neural, data);
        neural.step();
        require(neural.getNeuralStates().at(1).highlightIntensity == 0, "Communication recomputed neural highlighting");
        near(neural.getNeuralStates().at(1).activity.signals[0], 1);
    }

    void depotStorageAndWithdrawalConserveEnergy()
    {
        auto data = scene(1);
        data.signals.at(0).type = SIGNAL_DEPOT_CELL;
        data.energies.at(0).usableEnergy = 150;
        data.energies.at(0).energy = 7;
        data.states.at(0).activity.signals[0] = 1;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step(2);
        near(physics.getObjectEnergies().at(0).usableEnergy, 146);
        near(physics.getSignalCells().at(0).depotStored, 4);
        near(physics.getObjectEnergies().at(0).energy, 7);
        data.states.at(0).activity.signals[0] = -1;
        data.signals.at(0).depotStored = 3;
        data.energies.at(0).usableEnergy = 90;
        upload(physics, data);
        physics.step(2);
        near(physics.getObjectEnergies().at(0).usableEnergy, 93);
        near(physics.getSignalCells().at(0).depotStored, 0);
    }

    void depotLimitsAndOverfullRecoveryMatchCuda()
    {
        for (int variant = 0; variant < 5; ++variant)
        {
            auto data = scene(1);
            data.signals.at(0).type = SIGNAL_DEPOT_CELL;
            data.states.at(0).activity.signals[0] = 0.1f;
            data.energies.at(0).usableEnergy = variant == 0 ? 100.5f : 200;
            data.signals.at(0).depotLimit = variant == 1 ? 1.25f : variant == 2 || variant == 4 ? 1000 : 200;
            data.signals.at(0).depotStored = variant == 2 ? 499.5f : variant >= 3 ? 600.0f : 0;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto expectedStored = variant == 0 ? 0.5f : variant == 1 ? 1.25f : variant == 3 ? 200.0f : 500.0f;
            auto total = data.energies.at(0).usableEnergy + data.signals.at(0).depotStored;
            near(physics.getSignalCells().at(0).depotStored, expectedStored);
            near(physics.getObjectEnergies().at(0).usableEnergy, total - expectedStored);
        }
    }

    void depotActivationAndColorThresholdsAreRespected()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto data = scene(1);
            data.signals.at(0).type = SIGNAL_DEPOT_CELL;
            data.energies.at(0).usableEnergy = 121;
            data.properties.at(0).color = 3;
            data.states.at(0).activity.signals[0] = variant == 0 ? 0.09999f : 0.1f;
            data.cells.at(0).state = variant == 1 ? UInt(BIOLOGY_UNDER_CONSTRUCTION) : UInt(BIOLOGY_READY);
            data.cells.at(0).activationTime = variant == 2 ? 1u : 0u;
            auto config = settings();
            config.normalCellEnergy.at(3) = 120;
            MetalPhysics physics(config);
            upload(physics, data);
            physics.step();
            near(physics.getSignalCells().at(0).depotStored, variant == 3 ? 1 : 0);
        }
    }

    void growthPreservesDepotsAndCommunicationMetadata()
    {
        auto data = scene(3);
        data.signals.at(0).type = SIGNAL_DEPOT_CELL;
        data.energies.at(0).usableEnergy = 150;
        data.states.at(0).activity.signals[0] = 1;
        sender(data, 1);
        receiver(data, 2);
        auto config = settings();
        config.enableEnergyTransformation = true;
        config.forceCellFunctionExecution = false;
        MetalPhysics physics(config);
        upload(physics, data);
        std::vector<EnergyParticle> photons{{{60, 60}, {}, 100, 0}, {{65, 60}, {}, 100, 0}};
        physics.setEnergyParticles(photons);
        physics.step(7);
        require(physics.getParticles().size() == 5, "Transformation did not grow the scene");
        near(physics.getSignalCells().at(0).depotStored, 4);
        near(physics.getNeuralStates().at(2).activity.signals[2], 0.75f);
        require(physics.getCreatureStates().at(1).lineageId == 7, "Growth lost lineage metadata");
    }

    void invalidDepotAndCommunicatorUploadsAreAtomic()
    {
        auto data = pair();
        MetalPhysics physics(settings());
        upload(physics, data);
        for (int variant = 0; variant < 5; ++variant)
        {
            auto bad = data;
            if (variant == 0)
            {
                bad.signals.at(0).senderRange = 256;
            }
            if (variant == 1)
            {
                bad.signals.at(1).lineageRestriction = 3;
            }
            if (variant == 2)
            {
                bad.signals.at(1).receiverColors = 65536;
            }
            if (variant == 3 || variant == 4)
            {
                bad.signals.at(0).type = SIGNAL_DEPOT_CELL;
                bad.signals.at(0).depotStored = variant == 3 ? -1.0f : std::numeric_limits<float>::quiet_NaN();
            }
            bool rejected = false;
            try
            {
                upload(physics, bad);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected && physics.getSignalCells().at(0).type == SIGNAL_COMMUNICATOR_CELL, "Invalid upload changed live metadata");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"communication payload and distance", communicationCopiesPayloadAndTranslatesDistance},
        {"sender filters and lineage", senderFiltersAndLineageRestrictionsMatch},
        {"unready receivers and exact triggers", unreadyReceiversAndExactTriggersRemainEligible},
        {"one-way direction cone", onewayUsesTheEncodedFacingDirection},
        {"closest route and existing signal", closestRouteWinsAndExistingCloserSignalsAreKept},
        {"periodic and integer bucket ranges", periodicAndZeroRangeSearchUsesIntegerBuckets},
        {"old receiver bucket timing", communicationUsesOldReceiverBucketsAndNewSenderPositions},
        {"connection and front reference angles", connectionReferenceAndFrontAnglesAreTranslated},
        {"multiple receiver threadgroups", manyReceiversAcrossThreadgroupsReceiveWithoutPayloadTearing},
        {"function cadence and highlighting", functionCadenceAndHighlightOrderingArePreserved},
        {"depot storage conservation", depotStorageAndWithdrawalConserveEnergy},
        {"depot caps and overfull recovery", depotLimitsAndOverfullRecoveryMatchCuda},
        {"depot activation and color", depotActivationAndColorThresholdsAreRespected},
        {"metadata and storage growth", growthPreservesDepotsAndCommunicationMetadata},
        {"atomic depot and communicator validation", invalidDepotAndCommunicatorUploadsAreAtomic}};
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
    std::cout << passed << '/' << tests.size() << " Metal communication tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
