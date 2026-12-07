#include <Engine/Impl/Metal/MetalPhysics.h>

#include <algorithm>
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
        result.enableNeuralSignals = true;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<NeuralNetworkData> networks;
        std::vector<NeuralStateData> states;
    };

    Scene scene(UInt count)
    {
        Scene result;
        for (UInt i = 0; i < count; ++i)
        {
            result.particles.push_back({{20 + float(i), 40}, {}, 0, 0, 0, 0});
            result.properties.push_back({CELL_PARTICLE, 10000, 0, 0});
            result.energies.push_back({0, 0, 100, 0, UInt64(i + 1)});
            result.cells.emplace_back();
            result.networks.emplace_back();
            result.states.emplace_back();
        }
        return result;
    }

    void link(Scene& data, UInt index, std::initializer_list<UInt> neighbors)
    {
        data.particles.at(index).connectionStart = UInt(data.connections.size());
        data.particles.at(index).connectionCount = UInt(neighbors.size());
        for (auto neighbor : neighbors)
        {
            data.connections.push_back({neighbor, 1, 360.0f / float(neighbors.size())});
        }
    }

    Scene pair()
    {
        auto result = scene(2);
        link(result, 0, {1});
        link(result, 1, {0});
        return result;
    }

    void upload(MetalPhysics& physics, Scene const& data)
    {
        physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells, {}, data.networks, data.states);
    }

    void signalsSwapSimultaneouslyOnTheSixFrameSchedule()
    {
        auto data = pair();
        for (UInt i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
        {
            data.states.at(0).activity.signals[i] = float(i) * 0.1f;
            data.states.at(1).activity.signals[i] = -float(i + 1) * 0.1f;
        }
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto actual = physics.getNeuralStates();
        for (UInt i = 0; i < NEURAL_SIGNAL_COUNT; ++i)
        {
            near(actual.at(0).activity.signals[i], data.states.at(1).activity.signals[i]);
            near(actual.at(1).activity.signals[i], data.states.at(0).activity.signals[i]);
        }
        physics.step(5);
        near(physics.getNeuralStates().at(0).activity.signals[1], -0.2f);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[1], 0.1f);
    }

    void weightedConnectionsAndQuantizedMatricesCombine()
    {
        auto data = scene(3);
        link(data, 0, {1, 2});
        link(data, 1, {0});
        link(data, 2, {0});
        data.states.at(1).activity.signals[1] = 0.6f;
        data.states.at(2).activity.signals[1] = -0.2f;
        auto& network = data.networks.at(0);
        std::fill(std::begin(network.weights), std::end(network.weights), Int8(0));
        network.connectionWeights[0] = 0.5f;
        network.connectionWeights[1] = -1;
        network.weights[1] = 48;
        network.biases[0] = -0.125f;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 0.625f);
    }

    void allActivationFunctionsAndClampsMatch()
    {
        std::vector<float> values{-2.5f, -1, -0.0001f, 0, std::nextafter(0.0001f, 0.0f), 0.0001f, 0.75f, 2.5f};
        for (UInt function = 0; function < NEURAL_ACTIVATION_COUNT; ++function)
        {
            auto data = scene(1);
            for (UInt row = 0; row < NEURAL_SIGNAL_COUNT; ++row)
            {
                data.networks.at(0).biases[row] = values.at(row);
                data.networks.at(0).activationFunctions[row] = function;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            for (UInt row = 0; row < NEURAL_SIGNAL_COUNT; ++row)
            {
                auto x = values.at(row);
                auto expected = x;
                switch (function)
                {
                case NEURAL_TANH: expected = std::tanh(x); break;
                case NEURAL_BINARY_STEP: expected = x >= 1.0e-4f ? 1.0f : 0.0f; break;
                case NEURAL_ABS: expected = std::abs(x); break;
                case NEURAL_GAUSSIAN: expected = std::exp(-2 * x * x); break;
                case NEURAL_MOD: expected = std::fmod(std::fmod(x + 1, 2) + 2, 2) - 1; break;
                }
                near(physics.getNeuralStates().at(0).activity.signals[row], std::clamp(expected, -2.0f, 2.0f));
            }
        }
    }

    void memoryGateIsStrictAndDoesNotEnterTheMemorySum()
    {
        for (auto gate : {0.1f, std::nextafter(0.1f, 1.0f), -0.5f})
        {
            auto data = pair();
            data.states.at(1).activity.signals[0] = gate;
            for (UInt row = 0; row < NEURAL_MEMORY_COUNT; ++row)
            {
                data.states.at(0).activity.memory[row] = float(row) + 0.5f;
                data.networks.at(0).weights[(row + NEURAL_SIGNAL_COUNT) * NEURAL_INPUT_COUNT] = 127;
                data.networks.at(0).biases[row + NEURAL_SIGNAL_COUNT] = 0.25f;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto actual = physics.getNeuralStates();
            for (UInt row = 0; row < NEURAL_MEMORY_COUNT; ++row)
            {
                auto original = data.states.at(0).activity.memory[row];
                near(actual.at(0).activity.memory[row], gate > 0.1f ? std::min(2.0f, original + 0.25f) : original);
            }
        }
    }

    void telemetryObservesAgingBeforeFrictionAndConversion()
    {
        auto data = scene(1);
        std::fill(std::begin(data.networks.at(0).weights), std::end(data.networks.at(0).weights), Int8(0));
        for (UInt row = 0; row < 4; ++row)
        {
            data.networks.at(0).weights[row * NEURAL_INPUT_COUNT + 12 + row] = 32;
        }
        data.energies.at(0).usableEnergy = 250;
        data.energies.at(0).energy = 1;
        data.energies.at(0).age = 50000;
        data.energies.at(0).flags = ENERGY_DIGESTOR;
        data.states.at(0).event = CELL_EVENT_ATTACKED;
        data.states.at(0).eventCounter = 1;
        data.particles.at(0).velocity = {0.03f, 0.04f};
        auto config = settings();
        config.enableCellAging = true;
        config.enableDigestorConversion = true;
        config.enableCellEvents = true;
        config.friction = 0.5f;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        auto actual = physics.getNeuralStates().at(0);
        near(actual.activity.signals[0], 2);
        near(actual.activity.signals[1], 1);
        near(actual.activity.signals[2], 0.50001f);
        near(actual.activity.signals[3], 1);
        require(actual.highlightIntensity == 255 && actual.eventCounter == 0, "Highlight or event ordering differs");
        near(physics.getParticles().at(0).velocity.x, 0.015f);
        near(physics.getObjectEnergies().at(0).usableEnergy, 250.6f);
    }

    void constructionSkipsSignalsButOtherStatesDoNot()
    {
        for (auto state : {BIOLOGY_UNDER_CONSTRUCTION, BIOLOGY_BEING_ACTIVATED, BIOLOGY_DYING, BIOLOGY_READY})
        {
            auto data = pair();
            data.cells.at(0).state = state;
            data.cells.at(0).activationTime = 100;
            data.particles.at(0).flags = STATIC_PARTICLE;
            data.properties.at(1).creatureIdLow = 20000;
            data.states.at(0).activity.signals[0] = 0.25f;
            data.states.at(0).highlightIntensity = 200;
            data.states.at(1).activity.signals[0] = 0.75f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto actual = physics.getNeuralStates();
            near(actual.at(0).activity.signals[0], state == BIOLOGY_UNDER_CONSTRUCTION ? 0.25f : 0.75f);
            near(actual.at(1).activity.signals[0], state == BIOLOGY_UNDER_CONSTRUCTION ? 0.0f : 0.25f);
            require(actual.at(0).highlightIntensity == (state == BIOLOGY_UNDER_CONSTRUCTION ? 0u : 63u), "Highlight suppression differs");
        }
    }

    void eventCountersAndPositionsFollowFunctionTicks()
    {
        auto data = scene(4);
        for (UInt i = 0; i < 4; ++i)
        {
            data.states.at(i).event = i == 2 ? 1u : UInt(CELL_EVENT_ATTACKED);
            data.states.at(i).eventCounter = i == 3 ? 0u : 1u;
            data.states.at(i).eventPosition = {127.8f, 0.1f};
            data.particles.at(i).velocity = {1, -1};
        }
        data.properties.at(1).type = FREE_CELL_PARTICLE;
        auto config = settings();
        config.enableCellEvents = true;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step(7);
        auto actual = physics.getNeuralStates();
        for (UInt i = 0; i < 4; ++i)
        {
            require(actual.at(i).eventCounter == 0, "Event counter did not expire");
            near(actual.at(i).eventPosition.x, i < 2 ? 0.4f : 127.8f);
            near(actual.at(i).eventPosition.y, i < 2 ? 127.5f : 0.1f);
        }
    }

    void digestorsConvertOnlyWhenActivatedOnFunctionTicks()
    {
        auto data = scene(1);
        data.energies.at(0).energy = 1;
        data.energies.at(0).flags = ENERGY_DIGESTOR;
        data.cells.at(0).state = BIOLOGY_BEING_ACTIVATED;
        data.cells.at(0).activationTime = 1;
        data.cells.at(0).rawEnergyConductivity = 0.5f;
        auto config = settings();
        config.enableDigestorConversion = true;
        config.enableCellAging = true;
        config.enableCellStates = true;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step(6);
        near(physics.getObjectEnergies().at(0).energy, 1);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 0.7f);
        near(physics.getObjectEnergies().at(0).usableEnergy, 100.3f);
    }

    void digestorConversionRespectsColorsConductivityAndAvailableEnergy()
    {
        for (int variant = 0; variant < 4; ++variant)
        {
            auto data = scene(1);
            data.energies.at(0).energy = variant == 2 ? 0.1f : 1.0f;
            data.energies.at(0).flags = variant == 3 ? 0u : UInt(ENERGY_DIGESTOR);
            data.properties.at(0).color = 3;
            data.cells.at(0).rawEnergyConductivity = variant == 0 ? 1.0f : 0.5f;
            auto config = settings();
            config.enableDigestorConversion = true;
            config.maxRawEnergyConversion.at(3) = 0.2f;
            MetalPhysics physics(config);
            upload(physics, data);
            physics.step();
            auto converted = variant == 0 || variant == 3 ? 0.0f : variant == 2 ? 0.1f : 0.6f;
            near(physics.getObjectEnergies().at(0).energy, data.energies.at(0).energy - converted);
            near(physics.getObjectEnergies().at(0).usableEnergy, 100 + converted);
        }
    }

    void growthAndBatchingPreserveNetworksActivityAndEvents()
    {
        auto data = scene(1);
        data.energies.at(0).energy = 1;
        data.energies.at(0).flags = ENERGY_DIGESTOR;
        data.networks.at(0).biases[0] = 0.25f;
        data.states.at(0).event = CELL_EVENT_ATTACKED;
        data.states.at(0).eventCounter = 2;
        auto config = settings();
        config.enableCellEvents = true;
        config.enableDigestorConversion = true;
        config.enableEnergyTransformation = true;
        MetalPhysics batched(config);
        MetalPhysics single(config);
        for (auto physics : {&batched, &single})
        {
            upload(*physics, data);
            std::vector<EnergyParticle> photons{{{60, 60}, {}, 100, 0}, {{65, 60}, {}, 100, 0}, {{70, 60}, {}, 100, 0}};
            physics->setEnergyParticles(photons);
        }
        batched.step(7);
        for (int i = 0; i < 7; ++i)
        {
            single.step();
        }
        require(batched.getParticles().size() == 4 && single.getParticles().size() == 4, "Conversion did not grow the scene");
        for (auto physics : {&batched, &single})
        {
            near(physics->getNeuralStates().at(0).activity.signals[0], 0.25f);
            require(physics->getNeuralStates().at(0).eventCounter == 0, "Growth lost event state");
            near(physics->getObjectEnergies().at(0).usableEnergy, 101);
            require(physics->getNeuralStates().at(1).eventCounter == 0, "Newborn event state was not cleared");
        }
    }

    void multipleThreadgroupsComputeAllCells()
    {
        auto data = scene(1025);
        for (UInt i = 0; i < 1025; ++i)
        {
            data.networks.at(i).biases[0] = float(i % 17) * 0.0625f;
        }
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto actual = physics.getNeuralStates();
        for (UInt i = 0; i < 1025; ++i)
        {
            near(actual.at(i).activity.signals[0], data.networks.at(i).biases[0]);
        }
    }

    void disabledAndForcedFunctionExecutionUseTheSelectedSchedule()
    {
        auto data = scene(1);
        data.states.at(0).activity.signals[0] = 0.75f;
        data.networks.at(0).biases[0] = 0.25f;
        MetalPhysics disabled(PhysicsSettings{});
        upload(disabled, data);
        disabled.step(7);
        near(disabled.getNeuralStates().at(0).activity.signals[0], 0.75f);
        auto config = settings();
        config.initialTimestep = (UInt64(1) << 32) + 1;
        config.forceCellFunctionExecution = true;
        MetalPhysics forced(config);
        upload(forced, data);
        forced.step();
        near(forced.getNeuralStates().at(0).activity.signals[0], 0.25f);
    }

    void neuralDegreeBoundsApplyOnlyToCells()
    {
        auto data = scene(8);
        link(data, 0, {1, 2, 3, 4, 5, 6, 7});
        for (UInt i = 1; i < 8; ++i)
        {
            link(data, i, {0});
        }
        MetalPhysics physics(settings());
        bool rejected = false;
        try
        {
            upload(physics, data);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "A neural cell exceeded the connection-weight table");
        data.properties.at(0).type = SOLID_PARTICLE;
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(1).activity.signals[0], 0);
    }

    void invalidNeuralUploadsAreAtomic()
    {
        auto data = scene(1);
        data.states.at(0).activity.signals[0] = 0.75f;
        MetalPhysics physics(settings());
        upload(physics, data);
        for (int variant = 0; variant < 6; ++variant)
        {
            auto bad = data;
            if (variant == 0)
            {
                bad.networks.at(0).activationFunctions[0] = NEURAL_ACTIVATION_COUNT;
            }
            if (variant == 1)
            {
                bad.networks.at(0).biases[0] = std::numeric_limits<float>::quiet_NaN();
            }
            if (variant == 2)
            {
                bad.states.at(0).activity.memory[0] = std::numeric_limits<float>::infinity();
            }
            if (variant == 3)
            {
                bad.states.at(0).eventCounter = 256;
            }
            if (variant == 4)
            {
                bad.networks.push_back(bad.networks.at(0));
            }
            if (variant == 5)
            {
                bad.states.at(0).highlightIntensity = 256;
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
            require(rejected, "Invalid neural upload was accepted");
            near(physics.getNeuralStates().at(0).activity.signals[0], 0.75f);
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"synchronous signals and cadence", signalsSwapSimultaneouslyOnTheSixFrameSchedule},
        {"weighted quantized neural matrix", weightedConnectionsAndQuantizedMatricesCombine},
        {"activation functions and clamping", allActivationFunctionsAndClampsMatch},
        {"strict memory gate", memoryGateIsStrictAndDoesNotEnterTheMemorySum},
        {"telemetry stage ordering", telemetryObservesAgingBeforeFrictionAndConversion},
        {"state and activation eligibility", constructionSkipsSignalsButOtherStatesDoNot},
        {"event lifetime and periodic motion", eventCountersAndPositionsFollowFunctionTicks},
        {"digestor activation and cadence", digestorsConvertOnlyWhenActivatedOnFunctionTicks},
        {"digestor limits and conservation", digestorConversionRespectsColorsConductivityAndAvailableEnergy},
        {"neural state growth and batching", growthAndBatchingPreserveNetworksActivityAndEvents},
        {"multiple neural threadgroups", multipleThreadgroupsComputeAllCells},
        {"disabled and forced functions", disabledAndForcedFunctionExecutionUseTheSelectedSchedule},
        {"neural connection-weight bounds", neuralDegreeBoundsApplyOnlyToCells},
        {"atomic neural input validation", invalidNeuralUploadsAreAtomic}};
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
    std::cout << passed << '/' << tests.size() << " Metal neural tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
