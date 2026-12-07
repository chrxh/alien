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
        require(std::isfinite(actual) && std::abs(actual - expected) <= 1.0e-4f,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableSignalCellFunctions = true;
        result.forceCellFunctionExecution = true;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
        std::vector<NeuralNetworkData> networks;
        std::vector<NeuralStateData> states;
        std::vector<SignalCellData> signals;
        std::vector<SignalEntryData> entries;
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
            result.signals.emplace_back();
        }
        return result;
    }

    Scene memory(UInt mode)
    {
        auto result = scene(1);
        result.signals.at(0).type = SIGNAL_MEMORY_CELL;
        result.signals.at(0).mode = mode;
        result.entries.resize(MEMORY_ENTRY_LIMIT);
        return result;
    }

    void upload(MetalPhysics& physics, Scene const& data)
    {
        physics.setParticles(data.particles, {}, data.properties, data.energies, data.cells, {}, data.networks, data.states, data.signals, data.entries);
    }

    void squareGeneratorsKeepTheCudaPulseCounter()
    {
        auto data = scene(1);
        data.signals.at(0).type = SIGNAL_GENERATOR_CELL;
        data.signals.at(0).period = 10;
        data.signals.at(0).minimum = -0.5f;
        data.signals.at(0).maximum = 1.5f;
        MetalPhysics physics(settings());
        upload(physics, data);
        for (auto [value, pulses] : std::vector<std::pair<float, UInt>>{{1.5f, 6}, {-0.5f, 2}, {1.5f, 8}})
        {
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], value);
            require(physics.getSignalCells().at(0).numPulses == pulses, "Square pulse counter differs");
        }
        data.signals.at(0).period = 1;
        upload(physics, data);
        physics.step(2);
        near(physics.getNeuralStates().at(0).activity.signals[0], -0.5f);
        require(physics.getSignalCells().at(0).numPulses == 10, "Small periods require one subtraction, not modulo");
    }

    void sawtoothOffsetsAdditionAndClampingMatch()
    {
        auto data = scene(1);
        auto& generator = data.signals.at(0);
        generator.type = SIGNAL_GENERATOR_CELL;
        generator.mode = GENERATOR_SAWTOOTH;
        generator.period = 9;
        generator.timeOffset = 3;
        MetalPhysics physics(settings());
        upload(physics, data);
        for (float value : {-1.0f / 3, -1.0f, 1.0f / 3})
        {
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], value);
        }
        generator.mode = GENERATOR_SQUARE;
        generator.timeOffset = 0;
        generator.flags = SIGNAL_ADDITIVE;
        generator.maximum = 1;
        data.states.at(0).activity.signals[0] = 1.5f;
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 2);
    }

    void generatorUnsignedWrapAndInvalidPeriodsArePreserved()
    {
        auto data = scene(1);
        auto& generator = data.signals.at(0);
        generator.type = SIGNAL_GENERATOR_CELL;
        generator.period = 7;
        generator.timeOffset = -1;
        generator.numPulses = std::numeric_limits<UInt>::max() - 2;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getSignalCells().at(0).numPulses == 3, "Unsigned pulse addition did not wrap");
        for (Int period : {0, -5})
        {
            generator.period = period;
            data.states.at(0).activity.signals[0] = 0.25f;
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], 0.25f);
            require(physics.getSignalCells().at(0).numPulses == generator.numPulses, "Disabled period advanced pulses");
        }
    }

    void eligibilityAndNeuralOrderingMatch()
    {
        for (UInt state : {BIOLOGY_READY, BIOLOGY_UNDER_CONSTRUCTION, BIOLOGY_BEING_ACTIVATED, BIOLOGY_DYING})
        {
            auto data = scene(1);
            data.cells.at(0).state = state;
            data.particles.at(0).flags = STATIC_PARTICLE;
            data.signals.at(0).type = SIGNAL_GENERATOR_CELL;
            data.signals.at(0).flags = SIGNAL_ADDITIVE;
            data.signals.at(0).maximum = 0.5f;
            data.networks.at(0).biases[0] = 0.25f;
            auto config = settings();
            config.enableNeuralSignals = true;
            MetalPhysics physics(config);
            upload(physics, data);
            physics.step();
            auto eligible = state != BIOLOGY_UNDER_CONSTRUCTION && state != BIOLOGY_BEING_ACTIVATED;
            near(physics.getNeuralStates().at(0).activity.signals[0], eligible ? 0.75f : state == BIOLOGY_UNDER_CONSTRUCTION ? 0 : 0.25f);
            require(physics.getSignalCells().at(0).numPulses == (eligible ? 6u : 0u), "Generator readiness differs");
            require(physics.getNeuralStates().at(0).highlightIntensity == (state == BIOLOGY_UNDER_CONSTRUCTION ? 0u : 31u), "Generator changed neural highlighting");
        }
    }

    void integratorsInitializeAndKeepUnselectedHistory()
    {
        auto data = memory(MEMORY_INTEGRATOR);
        data.states.at(0).activity.signals[0] = 0.5f;
        data.states.at(0).activity.signals[1] = 0.5f;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getSignalCells().at(0).entryCount == 1, "Integrator did not allocate one entry");
        near(physics.getSignalEntries().at(0).channels[0], 0.5f);
        data.signals.at(0).entryCount = 1;
        data.signals.at(0).newSignalWeight = 0.25f;
        data.signals.at(0).channelMask = 1;
        data.entries.at(0).channels[0] = 1;
        data.entries.at(0).channels[1] = 1;
        upload(physics, data);
        physics.step();
        near(physics.getNeuralStates().at(0).activity.signals[0], 0.875f);
        near(physics.getNeuralStates().at(0).activity.signals[1], 0.5f);
        physics.step();
        near(physics.getSignalEntries().at(0).channels[1], 0.78125f);
    }

    void delayWarmupAndRingOverwriteAreOrdered()
    {
        auto data = memory(MEMORY_DELAY);
        data.signals.at(0).delay = 2;
        data.states.at(0).activity.signals[0] = 0.25f;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getSignalCells().at(0).initialized == 1 && physics.getSignalCells().at(0).ringIndex == 1, "Delay warmup differs");
        near(physics.getSignalEntries().at(0).channels[0], 0.25f);
        physics.step();
        require(physics.getSignalCells().at(0).initialized == 2 && physics.getSignalCells().at(0).ringIndex == 0, "Delay did not finish warmup");
        data.signals.at(0).entryCount = 2;
        data.signals.at(0).initialized = 2;
        data.signals.at(0).channelMask = 1;
        data.entries.at(0).channels[0] = 0.75f;
        data.entries.at(1).channels[0] = -0.5f;
        upload(physics, data);
        for (float expected : {0.75f, -0.5f, 0.25f})
        {
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], expected);
        }
    }

    void recorderRecordsAndResetsOutOfRangeCounters()
    {
        auto data = memory(MEMORY_RECORDER);
        data.signals.at(0).entryCount = 2;
        data.states.at(0).activity.signals[0] = 0.2f;
        data.states.at(0).activity.signals[1] = 0.75f;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        require(physics.getSignalCells().at(0).written == 1 && physics.getSignalCells().at(0).recorderState == 1, "Recorder did not start immediately");
        near(physics.getSignalEntries().at(0).channels[1], 0.75f);
        physics.step();
        require(physics.getSignalCells().at(0).written == 2 && physics.getSignalCells().at(0).recorderState == 0, "Recorder did not finish");
        data.signals.at(0).written = 255;
        data.signals.at(0).read = 255;
        data.signals.at(0).recorderState = 1;
        upload(physics, data);
        physics.step();
        require(physics.getSignalCells().at(0).written == 1 && physics.getSignalCells().at(0).read == 0, "Recorder counters were not corrected");
    }

    void recorderPlaybackRespectsReadOnlyAndMasks()
    {
        for (bool readOnly : {false, true})
        {
            auto data = memory(MEMORY_RECORDER);
            data.signals.at(0).entryCount = 2;
            data.signals.at(0).written = 2;
            data.signals.at(0).channelMask = 2;
            data.signals.at(0).flags = readOnly ? UInt(SIGNAL_READ_ONLY) : 0u;
            data.states.at(0).activity.signals[0] = readOnly ? 0.5f : -0.5f;
            data.entries.at(0).channels[1] = 0.25f;
            data.entries.at(1).channels[1] = 0.75f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[1], 0.25f);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[1], 0.75f);
            near(physics.getNeuralStates().at(0).activity.signals[0], data.states.at(0).activity.signals[0]);
            require(physics.getSignalCells().at(0).recorderState == 0 && physics.getSignalCells().at(0).read == 0, "Playback did not reset");
        }
    }

    void storageRoundsIndicesAndWritesEveryChannel()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto data = memory(MEMORY_STORAGE);
            data.signals.at(0).entryCount = 3;
            data.signals.at(0).channelMask = 2;
            data.signals.at(0).flags = variant == 1 ? UInt(SIGNAL_READ_ONLY) : 0u;
            data.states.at(0).activity.signals[0] = variant == 0 ? 0.25f : variant == 1 ? -0.25f : -0.75f;
            data.states.at(0).activity.signals[1] = 0.3f;
            data.entries.at(1).channels[1] = 0.5f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            if (variant != 2)
            {
                near(physics.getNeuralStates().at(0).activity.signals[1], 0.5f);
            }
            else
            {
                near(physics.getSignalEntries().at(2).channels[0], -0.75f);
                near(physics.getSignalEntries().at(2).channels[1], 0.3f);
            }
        }
    }

    void zeroDelayAndEmptyRecordersKeepTheirProcessState()
    {
        for (UInt mode : {MEMORY_DELAY, MEMORY_RECORDER, MEMORY_STORAGE})
        {
            auto data = memory(mode);
            data.signals.at(0).delay = 0;
            data.signals.at(0).written = 255;
            data.signals.at(0).read = 255;
            data.states.at(0).activity.signals[0] = 0.75f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getNeuralStates().at(0).activity.signals[0], 0.75f);
            require(physics.getSignalCells().at(0).written == 255, "Inactive memory modified its counters");
        }
    }

    void growthAndBatchingPreserveGeneratorAndMemoryState()
    {
        auto data = scene(2);
        data.signals.at(0).type = SIGNAL_GENERATOR_CELL;
        data.signals.at(1).type = SIGNAL_MEMORY_CELL;
        data.signals.at(1).mode = MEMORY_INTEGRATOR;
        data.states.at(1).activity.signals[0] = 0.25f;
        data.entries.resize(MEMORY_ENTRY_LIMIT);
        auto config = settings();
        config.forceCellFunctionExecution = false;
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
        for (auto physics : {&batched, &single})
        {
            require(physics->getParticles().size() == 5 && physics->getSignalCells().at(0).numPulses == 12, "Growth lost generator state");
            require(physics->getSignalCells().at(1).entryCount == 1, "Growth lost memory metadata");
            near(physics->getSignalEntries().at(0).channels[0], 0.25f);
            require(physics->getSignalCells().at(2).type == 0, "Newborn signal-cell metadata was not cleared");
        }
    }

    void pooledMemoryWorksAcrossThreadgroups()
    {
        auto data = scene(1025);
        data.entries.resize(1025 * MEMORY_ENTRY_LIMIT);
        for (UInt i = 0; i < 1025; ++i)
        {
            data.signals.at(i).type = SIGNAL_MEMORY_CELL;
            data.signals.at(i).mode = MEMORY_INTEGRATOR;
            data.signals.at(i).entryStart = i * MEMORY_ENTRY_LIMIT;
            data.signals.at(i).entryCount = 1;
            data.states.at(i).activity.signals[0] = 0.25f;
            data.entries.at(i * MEMORY_ENTRY_LIMIT).channels[0] = 0.75f;
        }
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        auto actual = physics.getNeuralStates();
        for (UInt i = 0; i < 1025; ++i)
        {
            near(actual.at(i).activity.signals[0], 0.5f);
        }
    }

    void invalidStorageAndOverlappingPoolsAreRejectedAtomically()
    {
        auto data = memory(MEMORY_DELAY);
        MetalPhysics physics(settings());
        upload(physics, data);
        for (int variant = 0; variant < 5; ++variant)
        {
            auto bad = data;
            if (variant == 0)
            {
                bad.signals.at(0).delay = 33;
            }
            if (variant == 1)
            {
                bad.signals.at(0).entryCount = 33;
            }
            if (variant == 2)
            {
                bad.signals.at(0).entryStart = 1;
            }
            if (variant == 3)
            {
                bad.entries.at(0).channels[0] = std::numeric_limits<float>::quiet_NaN();
            }
            if (variant == 4)
            {
                bad.signals.at(0).newSignalWeight = -1;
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
            require(rejected && physics.getSignalCells().at(0).delay == 1, "Invalid memory upload changed live state");
        }
        auto overlapping = scene(2);
        overlapping.entries.resize(MEMORY_ENTRY_LIMIT);
        for (auto& cell : overlapping.signals)
        {
            cell.type = SIGNAL_MEMORY_CELL;
        }
        bool rejected = false;
        try
        {
            upload(physics, overlapping);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Overlapping memory pools were accepted");
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"square output and pulse counters", squareGeneratorsKeepTheCudaPulseCounter},
        {"sawtooth offset and additive clamp", sawtoothOffsetsAdditionAndClampingMatch},
        {"unsigned pulses and disabled periods", generatorUnsignedWrapAndInvalidPeriodsArePreserved},
        {"readiness and neural ordering", eligibilityAndNeuralOrderingMatch},
        {"integrator initialization and masks", integratorsInitializeAndKeepUnselectedHistory},
        {"delay initialization and ring buffer", delayWarmupAndRingOverwriteAreOrdered},
        {"recorder writes and counter correction", recorderRecordsAndResetsOutOfRangeCounters},
        {"recorder playback and read-only masks", recorderPlaybackRespectsReadOnlyAndMasks},
        {"storage indices and writes", storageRoundsIndicesAndWritesEveryChannel},
        {"empty memory and zero delay", zeroDelayAndEmptyRecordersKeepTheirProcessState},
        {"signal state growth and batching", growthAndBatchingPreserveGeneratorAndMemoryState},
        {"multiple pooled memory threadgroups", pooledMemoryWorksAcrossThreadgroups},
        {"atomic storage validation", invalidStorageAndOverlappingPoolsAreRejectedAtomically}};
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
    std::cout << passed << '/' << tests.size() << " Metal signal cell tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
