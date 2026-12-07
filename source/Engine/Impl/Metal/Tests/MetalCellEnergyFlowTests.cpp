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

    void near(float actual, float expected, float tolerance = 1.0e-4f)
    {
        require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance,
            "Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }

    PhysicsSettings settings()
    {
        PhysicsSettings result;
        result.enableCellEnergyFlow = true;
        return result;
    }

    struct Scene
    {
        std::vector<Particle> particles;
        std::vector<Connection> connections;
        std::vector<ParticleProperties> properties;
        std::vector<ObjectEnergy> energies;
        std::vector<CellStateData> cells;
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
        physics.setParticles(data.particles, data.connections, data.properties, data.energies, data.cells);
    }

    void usableEnergyIsCappedAndEqualizes()
    {
        auto data = pair();
        data.energies.at(0).usableEnergy = 200;
        data.energies.at(1).usableEnergy = 0;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 198);
        near(physics.getObjectEnergies().at(1).usableEnergy, 2);
        physics.step(100);
        near(physics.getObjectEnergies().at(0).usableEnergy, 100);
        near(physics.getObjectEnergies().at(1).usableEnergy, 100);
    }

    void minimumChecksTheOriginalBalance()
    {
        for (float source : {49.0f, 50.0f})
        {
            auto data = pair();
            data.energies.at(0).usableEnergy = source;
            data.energies.at(1).usableEnergy = 0;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto flow = source < 50 ? 0.0f : 2.0f;
            near(physics.getObjectEnergies().at(0).usableEnergy, source - flow);
            near(physics.getObjectEnergies().at(1).usableEnergy, flow);
        }
    }

    void constructorsReceivePriorityOnlyWhenReadyAndUnfinished()
    {
        for (int variant = 0; variant < 3; ++variant)
        {
            auto data = pair();
            data.energies.at(0).usableEnergy = 200;
            data.energies.at(1).usableEnergy = 400;
            data.cells.at(1).flags = BIOLOGY_CONSTRUCTOR;
            if (variant != 1)
            {
                data.cells.at(1).flags |= BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
            }
            if (variant == 2)
            {
                data.cells.at(1).state = BIOLOGY_UNDER_CONSTRUCTION;
            }
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getObjectEnergies().at(0).usableEnergy, variant == 0 ? 198 : 202);
            near(physics.getObjectEnergies().at(1).usableEnergy, variant == 0 ? 402 : 398);
        }
    }

    void staticAndUnreadyCellsStillShareUsableEnergy()
    {
        auto data = pair();
        data.particles.at(0).flags = STATIC_PARTICLE;
        data.cells.at(0).state = BIOLOGY_UNDER_CONSTRUCTION;
        data.cells.at(1).state = BIOLOGY_BEING_ACTIVATED;
        data.properties.at(1).creatureIdLow = 20000;
        data.energies.at(0).usableEnergy = 200;
        data.energies.at(1).usableEnergy = 0;
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step();
        near(physics.getObjectEnergies().at(1).usableEnergy, 2);
    }

    void nonCellsDoNotParticipate()
    {
        for (auto type : {SOLID_PARTICLE, FLUID_PARTICLE, FREE_CELL_PARTICLE})
        {
            auto data = pair();
            data.properties.at(1).type = type;
            data.energies.at(0).usableEnergy = 200;
            data.energies.at(1).usableEnergy = 0;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            near(physics.getObjectEnergies().at(0).usableEnergy, 200);
            near(physics.getObjectEnergies().at(1).usableEnergy, 0);
        }
    }

    void connectionSelectionUsesTheFullClock()
    {
        auto data = scene(4);
        link(data, 0, {1, 2, 3});
        for (UInt i = 1; i < 4; ++i)
        {
            link(data, i, {0});
        }
        data.energies.at(0).usableEnergy = 1000;
        auto config = settings();
        config.initialTimestep = (UInt64(1) << 32) + 1;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        auto actual = physics.getObjectEnergies();
        near(actual.at(0).usableEnergy, 998);
        near(actual.at(1).usableEnergy, 100);
        near(actual.at(2).usableEnergy, 100);
        near(actual.at(3).usableEnergy, 102);
    }

    void rawEnergyFlowsIntoReadyDigestorsWithColorLimits()
    {
        auto data = pair();
        data.energies.at(0).energy = 60;
        data.energies.at(1).flags = ENERGY_DIGESTOR;
        data.cells.at(1).rawEnergyConductivity = 0.5f;
        data.properties.at(1).color = 3;
        auto config = settings();
        config.maxRawEnergyConductivity.at(3) = 2;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        near(physics.getObjectEnergies().at(0).energy, 57);
        near(physics.getObjectEnergies().at(1).energy, 3);
    }

    void rawEnergyEligibilityAndThresholdAreStrict()
    {
        for (int variant = 0; variant < 5; ++variant)
        {
            auto data = pair();
            data.energies.at(0).energy = 60;
            data.energies.at(1).flags = variant == 0 ? 0u : UInt(ENERGY_DIGESTOR);
            data.cells.at(1).rawEnergyConductivity = 0.5f;
            if (variant == 1)
            {
                data.cells.at(0).state = BIOLOGY_BEING_ACTIVATED;
            }
            if (variant == 2)
            {
                data.cells.at(1).state = BIOLOGY_DYING;
            }
            auto initial = variant == 3 ? 100.0f : variant == 4 ? 99.5f : 0.0f;
            data.energies.at(1).energy = initial;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto flow = variant == 4 ? 4.5f : 0.0f;
            near(physics.getObjectEnergies().at(0).energy, 60 - flow);
            near(physics.getObjectEnergies().at(1).energy, initial + flow);
        }
    }

    void digestorPairsUseConversionWeightedTargets()
    {
        for (bool pureConductors : {false, true})
        {
            auto data = pair();
            data.energies.at(0).energy = 60;
            data.energies.at(0).flags = ENERGY_DIGESTOR;
            data.energies.at(1).flags = ENERGY_DIGESTOR;
            data.cells.at(0).rawEnergyConductivity = pureConductors ? 1.0f : 0.75f;
            data.cells.at(1).rawEnergyConductivity = pureConductors ? 1.0f : 0.25f;
            MetalPhysics physics(settings());
            upload(physics, data);
            physics.step();
            auto flow = pureConductors ? 18.0f : 9.0f;
            near(physics.getObjectEnergies().at(0).energy, 60 - flow);
            near(physics.getObjectEnergies().at(1).energy, flow);
        }
    }

    void orderedLayersSetTheDonorMinimum()
    {
        auto data = pair();
        data.energies.at(0).usableEnergy = 60;
        data.energies.at(1).usableEnergy = 0;
        auto config = settings();
        LayerSettings first;
        first.position = {20, 40};
        first.coreRadius = 10;
        first.fadeoutRadius = 0;
        first.minCellEnergyEnabled = true;
        first.minCellEnergy.fill(100);
        LayerSettings second = first;
        second.minCellEnergy.fill(20);
        second.opacity = 0.5f;
        config.layers = {first, second};
        MetalPhysics allowed(config);
        upload(allowed, data);
        allowed.step();
        near(allowed.getObjectEnergies().at(1).usableEnergy, 2);
        config.layers = {second, first};
        MetalPhysics blocked(config);
        upload(blocked, data);
        blocked.step();
        near(blocked.getObjectEnergies().at(1).usableEnergy, 0);
    }

    void constructorPriorityTracksBrokenOffspringBonds()
    {
        auto data = scene(3);
        data.particles.at(1).position = {30, 40};
        data.particles.at(2).position = {21, 40};
        link(data, 0, {1, 2});
        link(data, 1, {0});
        link(data, 2, {0});
        data.cells.at(0).flags = BIOLOGY_CONSTRUCTOR | BIOLOGY_CONSTRUCTOR_GENE_AVAILABLE;
        data.cells.at(0).lastConstructedCellId = 2;
        data.energies.at(0).usableEnergy = 400;
        data.energies.at(1).usableEnergy = 200;
        data.energies.at(2).usableEnergy = 200;
        auto config = settings();
        config.enableBondBreaking = true;
        config.maxBindingDistance.fill(2);
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 398);
        require(physics.getParticles().at(0).connectionCount == 1, "The offspring bond was not removed");
        physics.step();
        near(physics.getObjectEnergies().at(0).usableEnergy, 400);
        near(physics.getObjectEnergies().at(2).usableEnergy, 198);
    }

    void contendedGraphsConserveEnergyAcrossThreadgroups()
    {
        auto data = scene(1025);
        for (UInt i = 0; i < 1025; ++i)
        {
            link(data, i, {(i + 1024) % 1025, (i + 1) % 1025});
            data.energies.at(i).usableEnergy = i % 2 == 0 ? 200.0f : 0.0f;
        }
        MetalPhysics physics(settings());
        upload(physics, data);
        physics.step(20);
        double total = 0;
        for (auto const& energy : physics.getObjectEnergies())
        {
            require(std::isfinite(energy.usableEnergy) && energy.usableEnergy >= 0 && energy.usableEnergy <= 200,
                "Contended energy flow produced an invalid balance");
            total += energy.usableEnergy;
        }
        require(std::abs(total - 513 * 200.0) < 0.01, "Contended energy flow lost energy");
    }

    void neighboringTransfersUseOnePreTransferSnapshot()
    {
        auto data = scene(3);
        link(data, 0, {1});
        link(data, 1, {0, 2});
        link(data, 2, {1});
        data.energies.at(0).usableEnergy = 202;
        data.energies.at(1).usableEnergy = 100;
        data.energies.at(2).usableEnergy = 100;
        data.energies.at(0).energy = 60;
        for (UInt i = 1; i < 3; ++i)
        {
            data.energies.at(i).flags = ENERGY_DIGESTOR;
            data.cells.at(i).rawEnergyConductivity = 1;
        }
        auto config = settings();
        config.maxRawEnergyConductivity.fill(1);
        config.initialTimestep = 1;
        MetalPhysics physics(config);
        upload(physics, data);
        physics.step();
        auto actual = physics.getObjectEnergies();
        near(actual.at(0).usableEnergy, 200);
        near(actual.at(1).usableEnergy, 102);
        near(actual.at(2).usableEnergy, 100);
        near(actual.at(0).energy, 57);
        near(actual.at(1).energy, 3);
        near(actual.at(2).energy, 0);
    }

    void invalidInputsAndDisabledFlowPreserveState()
    {
        auto data = pair();
        data.energies.at(0).usableEnergy = 200;
        data.energies.at(1).usableEnergy = 0;
        MetalPhysics disabled(PhysicsSettings{});
        upload(disabled, data);
        disabled.step();
        near(disabled.getObjectEnergies().at(1).usableEnergy, 0);
        MetalPhysics physics(settings());
        upload(physics, data);
        data.cells.at(0).rawEnergyConductivity = std::numeric_limits<float>::quiet_NaN();
        bool rejected = false;
        try
        {
            upload(physics, data);
        }
        catch (std::invalid_argument const&)
        {
            rejected = true;
        }
        require(rejected, "Invalid conductivity was accepted");
        near(physics.getObjectEnergies().at(0).usableEnergy, 200);
        for (int variant = 0; variant < 2; ++variant)
        {
            auto config = settings();
            if (variant == 0)
            {
                config.minCellEnergy.at(0) = -1;
            }
            else
            {
                config.maxRawEnergyConductivity.at(0) = std::numeric_limits<float>::infinity();
            }
            rejected = false;
            try
            {
                MetalPhysics invalid(config);
            }
            catch (std::invalid_argument const&)
            {
                rejected = true;
            }
            require(rejected, "Invalid energy flow settings were accepted");
        }
    }
}

int main()
{
    std::vector<std::pair<std::string, std::function<void()>>> tests{
        {"usable energy cap and equalization", usableEnergyIsCappedAndEqualizes},
        {"original balance minimum", minimumChecksTheOriginalBalance},
        {"constructor priority", constructorsReceivePriorityOnlyWhenReadyAndUnfinished},
        {"static and unready usable energy", staticAndUnreadyCellsStillShareUsableEnergy},
        {"non-cell exclusion", nonCellsDoNotParticipate},
        {"full-clock connection selection", connectionSelectionUsesTheFullClock},
        {"raw energy color conductivity", rawEnergyFlowsIntoReadyDigestorsWithColorLimits},
        {"raw energy eligibility and cutoff", rawEnergyEligibilityAndThresholdAreStrict},
        {"digestor conversion weights", digestorPairsUseConversionWeightedTargets},
        {"ordered minimum energy layers", orderedLayersSetTheDonorMinimum},
        {"constructor priority after bond removal", constructorPriorityTracksBrokenOffspringBonds},
        {"contended graph conservation", contendedGraphsConserveEnergyAcrossThreadgroups},
        {"neighboring transfers use one pre-transfer snapshot", neighboringTransfersUseOnePreTransferSnapshot},
        {"disabled flow and invalid inputs", invalidInputsAndDisabledFlowPreserveState}};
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
    std::cout << passed << '/' << tests.size() << " Metal cell energy flow tests passed\n";
    return passed == tests.size() ? 0 : 1;
}
