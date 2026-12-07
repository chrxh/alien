#include "MetalPhysics.h"
#include "MetalEditData.h"
#include "MetalTopologyEditor.h"
#include "MetalPackedCellStorage.h"
#include "MetalBiologyValidation.h"
#include "MetalGenomeValidation.h"
#include "MetalNeuralValidation.h"
#include "MetalSignalCellValidation.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "MetalBudgetMath.h"
#include "MetalKernelSource.h"
#include "MetalMuscleValidation.h"
#include "MetalRandom.h"
#include "MetalSceneBuffers.h"
#include "MetalSensorValidation.h"

namespace AlienMetal
{
    namespace
    {
        // The caller owns the buffer for as long as it uses the returned pointer.
        void* sharedBufferContents(id<MTLBuffer> buffer)
        {
            @autoreleasepool
            {
                return buffer.contents;
            }
        }

        template <typename T>
        std::span<T const> sharedBufferView(id<MTLBuffer> buffer, size_t count)
        {
            if (count == 0)
            {
                return {};
            }
            auto contents = sharedBufferContents(buffer);
            if (contents == nullptr || count > buffer.length / sizeof(T))
            {
                throw std::logic_error("Metal scene readback exceeds shared buffer storage");
            }
            return {static_cast<T const*>(contents), count};
        }

        std::runtime_error metalError(std::string const& operation, NSError* error)
        {
            return std::runtime_error(operation + ": " + (error != nil ? error.localizedDescription.UTF8String : "Metal returned no result"));
        }

        bool isFinite(Float2 value)
        {
            return std::isfinite(value.x) && std::isfinite(value.y);
        }

        std::pair<std::vector<FrictionPair>, std::vector<IndexRange>>
        makeFrictionBatches(std::span<Particle const> source, std::span<Connection const> sourceConnections, bool enabled)
        {
            std::vector<FrictionPair> pairs;
            std::vector<IndexRange> batches;
            if (enabled)
            {
                std::vector<std::vector<UInt>> usedColors(source.size());
                std::vector<std::vector<FrictionPair>> pairsByColor;
                for (std::size_t i = 0; i < source.size(); ++i)
                {
                    auto const& particle = source[i];
                    for (UInt j = 0; j < particle.connectionCount; ++j)
                    {
                        auto other = sourceConnections[particle.connectionStart + j].particleIndex;
                        if (i == other)
                        {
                            continue;
                        }
                        UInt color = 0;
                        while (std::ranges::find(usedColors.at(i), color) != usedColors.at(i).end()
                               || std::ranges::find(usedColors.at(other), color) != usedColors.at(other).end())
                        {
                            ++color;
                        }
                        if (color == pairsByColor.size())
                        {
                            pairsByColor.emplace_back();
                        }
                        pairsByColor.at(color).push_back({UInt(i), other});
                        usedColors.at(i).push_back(color);
                        usedColors.at(other).push_back(color);
                    }
                }
                for (auto const& batch : pairsByColor)
                {
                    batches.push_back({UInt(pairs.size()), UInt(batch.size())});
                    pairs.insert(pairs.end(), batch.begin(), batch.end());
                }
            }
            return {std::move(pairs), std::move(batches)};
        }

        Parameters makeParameters(PhysicsSettings const& settings)
        {
            auto cells = std::uint64_t(settings.worldWidth) * settings.worldHeight;
            if (settings.worldWidth == 0 || settings.worldHeight == 0 || cells > std::numeric_limits<UInt>::max() || settings.worldWidth > (1u << 24)
                || settings.worldHeight > (1u << 24))
            {
                throw std::invalid_argument("Metal world dimensions must be positive, exactly representable integers with at most UINT32_MAX cells");
            }
            if (!std::isfinite(settings.timestepSize) || settings.timestepSize <= 0 || !isFinite(settings.externalAcceleration)
                || !std::isfinite(settings.neighborRadius) || settings.neighborRadius < 0
                || settings.neighborRadius > float(std::min(settings.worldWidth, settings.worldHeight)) / 4.0f)
            {
                throw std::invalid_argument("Invalid Metal physics settings");
            }
            if (!std::isfinite(settings.smoothingLength) || settings.smoothingLength < 1.0e-4f
                || settings.smoothingLength > float(std::max(settings.worldWidth, settings.worldHeight)) || !std::isfinite(settings.pressureStrength)
                || settings.pressureStrength < 0 || !std::isfinite(settings.viscosityStrength) || settings.viscosityStrength < 0
                || !std::isfinite(settings.minObjectDistance) || settings.minObjectDistance < 0 || !std::isfinite(settings.maxAcceleration)
                || settings.maxAcceleration < 0 || !std::isfinite(settings.maxVelocity) || settings.maxVelocity < 0 || !std::isfinite(settings.friction)
                || settings.friction < 0 || settings.friction > 1 || !std::isfinite(settings.innerFriction) || settings.innerFriction < 0
                || settings.innerFriction > 1)
            {
                throw std::invalid_argument("Invalid Metal fluid settings");
            }
            if (!std::isfinite(settings.forceDecayProbability) || settings.forceDecayProbability < 0 || settings.forceDecayProbability > 1)
            {
                throw std::invalid_argument("Invalid Metal force decay probability");
            }
            if (!std::isfinite(settings.fusionVelocity) || settings.fusionVelocity < 0)
            {
                throw std::invalid_argument("Invalid Metal fusion velocity");
            }
            if (!std::isfinite(settings.rigidity) || settings.rigidity < 0 || settings.rigidity > 1)
            {
                throw std::invalid_argument("Invalid Metal rigidity");
            }
            for (auto limit : settings.maxForce)
            {
                if (!std::isfinite(limit) || limit < 0)
                {
                    throw std::invalid_argument("Invalid Metal maximum force");
                }
            }
            for (auto limit : settings.maxBindingDistance)
            {
                if (!std::isfinite(limit) || limit < 0)
                {
                    throw std::invalid_argument("Invalid Metal maximum binding distance");
                }
            }
            for (auto absorption : settings.radiationAbsorption)
            {
                if (!std::isfinite(absorption) || absorption < 0 || absorption > 1)
                {
                    throw std::invalid_argument("Invalid Metal radiation absorption");
                }
            }
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                auto radius = settings.detonatorRadius.at(color);
                auto probability = settings.detonatorChainProbability.at(color);
                if (!std::isfinite(radius) || radius < 0 || radius > float(std::numeric_limits<Int>::max() / 32) || !std::isfinite(probability)
                    || probability < 0 || probability > 1)
                {
                    throw std::invalid_argument("Invalid Metal detonator radius or chain probability");
                }
                auto reconnectorRadius = settings.reconnectorRadius.at(color);
                if (!std::isfinite(reconnectorRadius) || reconnectorRadius < 0 || reconnectorRadius > float(std::numeric_limits<Int>::max() / 4)
                    || !std::isfinite(settings.attackerRadius.at(color)) || settings.attackerRadius.at(color) < 0
                    || settings.attackerRadius.at(color) > float(std::numeric_limits<Int>::max() / 4))
                {
                    throw std::invalid_argument("Invalid Metal reconnector query radius");
                }
            }
            if (!std::isfinite(settings.energySplitProbability) || settings.energySplitProbability < 0 || settings.energySplitProbability > 1
                || !std::isfinite(settings.radiationVelocityPerturbation) || settings.radiationVelocityPerturbation < 0)
            {
                throw std::invalid_argument("Invalid Metal energy splitting settings");
            }
            for (auto threshold : settings.particleSplitEnergy)
            {
                if (!std::isfinite(threshold) || threshold < 0)
                {
                    throw std::invalid_argument("Invalid Metal particle split threshold");
                }
            }
            for (auto const& values :
                 {settings.muscleEnergyCost, settings.muscleMovementAcceleration, settings.muscleCrawlingAcceleration, settings.muscleBendingAcceleration})
            {
                for (auto value : values)
                {
                    if (!std::isfinite(value) || value < 0)
                    {
                        throw std::invalid_argument("Invalid Metal muscle acceleration or energy cost");
                    }
                }
            }
            for (auto probability : settings.cellDeathProbability)
            {
                if (!std::isfinite(probability) || probability < 0 || probability > 1)
                {
                    throw std::invalid_argument("Invalid Metal cell death probability");
                }
            }
            Parameters result{
                {float(settings.worldWidth), float(settings.worldHeight)},
                settings.externalAcceleration,
                settings.timestepSize,
                settings.neighborRadius,
                0,
                settings.worldWidth,
                settings.worldHeight,
                UInt(cells),
                0,
                0,
                settings.smoothingLength,
                settings.pressureStrength,
                settings.viscosityStrength,
                settings.minObjectDistance,
                settings.maxAcceleration,
                settings.maxVelocity,
                settings.friction,
                settings.innerFriction,
                0,
                0,
                {},
                0,
                0,
                settings.enableFluidForces ? 1u : 0u,
                settings.enableBondBreaking ? 1u : 0u,
                {},
                settings.forceDecayProbability,
                0,
                settings.fusionVelocity,
                0,
                settings.rigidity,
                0,
                {}};
            std::ranges::copy(settings.maxBindingDistance, result.maxBindingDistance);
            std::ranges::copy(settings.maxForce, result.maxForce);
            std::ranges::copy(settings.radiationAbsorption, result.radiationAbsorption);
            return result;
        }

        void validateColorTransitions(std::span<ColorTransition const> transitions)
        {
            for (auto const& transition : transitions)
            {
                if (transition.targetColor >= COLOR_COUNT)
                {
                    throw std::invalid_argument("Invalid Metal color transition target");
                }
            }
        }

        AgingParameters makeAgingParameters(PhysicsSettings const& settings, Parameters const& physics)
        {
            validateColorTransitions(settings.colorTransitions);
            AgingParameters result{physics, {}, settings.enableColorTransitions ? 1u : 0u, settings.enableCellStates ? 1u : 0u};
            std::ranges::copy(settings.colorTransitions, result.colorTransitions);
            return result;
        }

        std::vector<Layer> makeLayers(std::span<LayerSettings const> settings)
        {
            if (settings.size() >= INVALID_INDEX)
            {
                throw std::length_error("Too many Metal parameter layers");
            }
            std::vector<Layer> result;
            for (auto const& layer : settings)
            {
                validateColorTransitions(layer.colorTransitions);
                for (auto value : layer.attackerEnergyCost)
                {
                    if (!std::isfinite(value) || value < 0)
                    {
                        throw std::invalid_argument("Invalid Metal layer attacker energy cost");
                    }
                }
                for (auto const& row : layer.foodChain)
                {
                    for (auto value : row)
                    {
                        if (!std::isfinite(value) || value < 0)
                        {
                            throw std::invalid_argument("Invalid Metal layer food chain");
                        }
                    }
                }
                if (!std::isfinite(layer.attackerSizeProtection) || layer.attackerSizeProtection < 0 || layer.attackerSizeProtection > 1)
                {
                    throw std::invalid_argument("Invalid Metal layer attacker size protection");
                }
                for (auto probability : layer.cellDeathProbability)
                {
                    if (!std::isfinite(probability) || probability < 0 || probability > 1)
                    {
                        throw std::invalid_argument("Invalid Metal layer cell death probability");
                    }
                }
                for (auto minimum : layer.minCellEnergy)
                {
                    if (!std::isfinite(minimum) || minimum < 0)
                    {
                        throw std::invalid_argument("Invalid Metal layer minimum cell energy");
                    }
                }
                for (auto strength : layer.radiationStrength)
                {
                    if (!std::isfinite(strength) || strength < 0)
                    {
                        throw std::invalid_argument("Invalid Metal layer radiation strength");
                    }
                }
                for (auto absorption : layer.radiationAbsorption)
                {
                    if (!std::isfinite(absorption) || absorption < 0 || absorption > 1)
                    {
                        throw std::invalid_argument("Invalid Metal layer radiation absorption");
                    }
                }
                for (auto limit : layer.maxForce)
                {
                    if (!std::isfinite(limit) || limit < 0)
                    {
                        throw std::invalid_argument("Invalid Metal layer maximum force");
                    }
                }
                if (!isFinite(layer.position) || !isFinite(layer.velocity) || !isFinite(layer.coreRect) || layer.coreRect.x < 0 || layer.coreRect.y < 0
                    || !std::isfinite(layer.coreRadius) || layer.coreRadius < 0 || !std::isfinite(layer.fadeoutRadius) || layer.fadeoutRadius < 0
                    || !std::isfinite(layer.opacity) || layer.opacity < 0 || layer.opacity > 1 || layer.shape > RECTANGULAR_LAYER
                    || layer.forceField > PERLIN_FORCE_FIELD || !std::isfinite(layer.forceStrength) || !std::isfinite(layer.forceAngle)
                    || !std::isfinite(layer.noiseSpatialSize) || !std::isfinite(layer.noiseTemporalSize) || !std::isfinite(layer.friction) || layer.friction < 0
                    || layer.friction > 1 || !std::isfinite(layer.fusionVelocity) || layer.fusionVelocity < 0 || !std::isfinite(layer.rigidity)
                    || layer.rigidity < 0 || layer.rigidity > 1)
                {
                    throw std::invalid_argument("Invalid Metal parameter layer");
                }
                result.push_back(
                    {layer.position,
                     layer.velocity,
                     layer.coreRect,
                     layer.coreRadius,
                     layer.fadeoutRadius,
                     layer.opacity,
                     layer.shape,
                     layer.forceField,
                     (layer.forceFieldEnabled ? UInt(FORCE_FIELD_ENABLED) : 0u) | (layer.frictionEnabled ? UInt(LAYER_FRICTION_ENABLED) : 0u)
                         | (layer.maxForceEnabled ? UInt(LAYER_MAX_FORCE_ENABLED) : 0u)
                         | (layer.fusionVelocityEnabled ? UInt(LAYER_FUSION_VELOCITY_ENABLED) : 0u)
                         | (layer.rigidityEnabled ? UInt(LAYER_RIGIDITY_ENABLED) : 0u)
                         | (layer.radiationAbsorptionEnabled ? UInt(LAYER_ABSORPTION_ENABLED) : 0u)
                         | (layer.radiationEnabled ? UInt(LAYER_RADIATION_ENABLED) : 0u) | (layer.disableRadiationSources ? UInt(LAYER_DISABLE_SOURCES) : 0u)
                         | (layer.colorTransitionsEnabled ? UInt(LAYER_COLOR_TRANSITION_ENABLED) : 0u)
                         | (layer.minCellEnergyEnabled ? UInt(LAYER_MIN_CELL_ENERGY_ENABLED) : 0u)
                         | (layer.cellDeathProbabilityEnabled ? UInt(LAYER_CELL_DEATH_PROBABILITY_ENABLED) : 0u)
                         | (layer.attackerEnergyCostEnabled ? UInt(LAYER_ATTACKER_COST_ENABLED) : 0u)
                         | (layer.foodChainEnabled ? UInt(LAYER_FOOD_CHAIN_ENABLED) : 0u)
                         | (layer.attackerSizeProtectionEnabled ? UInt(LAYER_SIZE_PROTECTION_ENABLED) : 0u),
                     layer.forceStrength,
                     layer.forceAngle,
                     layer.noiseSpatialSize,
                     layer.noiseTemporalSize,
                     layer.friction,
                     layer.clockwise ? 1u : 0u,
                     {},
                     layer.fusionVelocity,
                     layer.rigidity,
                     {},
                     {},
                     {},
                     {},
                     {},
                     {},
                     layer.attackerSizeProtection,
                     0,
                     {}});
                std::ranges::copy(layer.maxForce, result.back().maxForce);
                std::ranges::copy(layer.radiationAbsorption, result.back().radiationAbsorption);
                std::ranges::copy(layer.radiationStrength, result.back().radiationStrength);
                std::ranges::copy(layer.colorTransitions, result.back().colorTransitions);
                std::ranges::copy(layer.minCellEnergy, result.back().minCellEnergy);
                std::ranges::copy(layer.cellDeathProbability, result.back().cellDeathProbability);
                std::ranges::copy(layer.attackerEnergyCost, result.back().attackerEnergyCost);
                for (UInt color = 0; color < COLOR_COUNT; ++color)
                {
                    std::ranges::copy(layer.foodChain.at(color), result.back().foodChain + color * COLOR_COUNT);
                }
            }
            return result;
        }

        std::vector<RadiationSource> makeSources(std::span<SourceSettings const> settings)
        {
            if (settings.size() > SOURCE_LIMIT)
            {
                throw std::invalid_argument("Too many Metal radiation sources");
            }
            std::vector<RadiationSource> result;
            for (auto const& source : settings)
            {
                if (!isFinite(source.position) || !isFinite(source.velocity) || !isFinite(source.rect) || source.rect.x < 0 || source.rect.y < 0
                    || !std::isfinite(source.radius) || source.radius < 0 || !std::isfinite(source.relativeStrength) || source.relativeStrength < 0
                    || !std::isfinite(source.angle) || source.shape > RECTANGULAR_SOURCE)
                {
                    throw std::invalid_argument("Invalid Metal radiation source");
                }
                result.push_back(
                    {source.position,
                     source.velocity,
                     source.rect,
                     source.radius,
                     source.relativeStrength,
                     source.angle,
                     source.shape,
                     source.angleEnabled ? 1u : 0u,
                     0});
            }
            return result;
        }

        UInt makeSourceBirthCapacity(PhysicsSettings const& settings)
        {
            float totalInflow = 0;
            for (auto rate : settings.externalEnergyInflowForSources)
            {
                if (!std::isfinite(rate) || rate < 0)
                {
                    throw std::invalid_argument("Invalid Metal source inflow rate");
                }
                totalInflow += rate;
            }
            UInt result = 0;
            for (auto const& source : settings.sources)
            {
                for (auto rate : settings.externalEnergyInflowForSources)
                {
                    auto requested = rate * source.relativeStrength;
                    if (!std::isfinite(requested))
                    {
                        throw std::invalid_argument("Metal source inflow request must be finite");
                    }
                    if (totalInflow >= 1.0e-4f && requested >= 1.0e-4f)
                    {
                        result += UInt(std::clamp(std::ceil(double(requested) / 10.0), 1.0, 1000.0));
                    }
                }
            }
            return result;
        }

        BudgetParameters makeBudgetParameters(PhysicsSettings const& settings)
        {
            if (!std::isfinite(settings.externalEnergy) || settings.externalEnergy < 0 || !std::isfinite(settings.externalEnergyBackflowLimit)
                || settings.externalEnergyBackflowLimit < 0)
            {
                throw std::invalid_argument("Invalid Metal external-energy pool or backflow limit");
            }
            for (auto factor : settings.externalEnergyBackflowFactor)
            {
                if (!std::isfinite(factor) || factor < 0 || factor > 1)
                {
                    throw std::invalid_argument("Invalid Metal external-energy backflow factor");
                }
            }
            BudgetParameters result{{}, settings.externalEnergyBackflowLimit, 0};
            std::ranges::copy(settings.externalEnergyBackflowFactor, result.backflowFactor);
            return result;
        }

        RadiationParameters makeRadiationParameters(PhysicsSettings const& settings, Parameters const& physics)
        {
            if (!std::isfinite(settings.radiationProbability) || settings.radiationProbability < 0 || settings.radiationProbability > 1
                || !std::isfinite(settings.radiationVelocityMultiplier) || settings.radiationVelocityMultiplier < 0)
            {
                throw std::invalid_argument("Invalid Metal radiation settings");
            }
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                for (auto value :
                     {settings.radiationType1Strength.at(color), settings.radiationType2Strength.at(color), settings.radiationType2Threshold.at(color)})
                {
                    if (!std::isfinite(value) || value < 0)
                    {
                        throw std::invalid_argument("Invalid Metal radiation energy parameter");
                    }
                }
            }
            RadiationParameters result{
                physics,
                0,
                settings.randomSeed,
                settings.radiationProbability,
                settings.radiationVelocityMultiplier,
                settings.radiationVelocityPerturbation,
                0,
                {},
                {},
                {},
                {},
                0,
                0};
            std::ranges::copy(settings.radiationType1Strength, result.type1Strength);
            std::ranges::copy(settings.radiationType1MinimumAge, result.type1MinimumAge);
            std::ranges::copy(settings.radiationType2Strength, result.type2Strength);
            std::ranges::copy(settings.radiationType2Threshold, result.type2Threshold);
            return result;
        }
    }

    struct RuntimeSettings
    {
        PhysicsSettings configuration;
        Parameters parameters;
        RadiationParameters radiationParameters{};
        AgingParameters agingParameters{};
        BudgetParameters budgetParameters{};
        bool enableBackflow;
        UInt sourceBirthCapacity;
        std::array<float, COLOR_COUNT> sourceInflowRates;
        bool enableEnergyTransformation;
        std::array<float, COLOR_COUNT> normalCellEnergy;
        bool enableAngularForces;
        bool enableFluidForces;
        bool enableBondBreaking;
        bool enableForceDecay;
        bool enableFusion;
        bool enableRigidity;
        bool enableEnergyMerging;
        bool enableEnergyAbsorption;
        bool enableEnergySplitting;
        bool enableRadiation;
        bool enableCellAging;
        bool enableCellStates;
        bool enableCellEnergyFlow;
        bool enableDigestorConversion;
        bool enableNeuralSignals;
        bool enableCellEvents;
        bool enableSignalCellFunctions;
        bool enableDepots;
        bool enableCommunication;
        bool enableSensors;
        bool enableAttackers;
        bool enableInjectors;
        bool enableMuscles;
        bool enableVoids;
        bool enableDetonators;
        bool enableReconnectors;
        bool enableConstructorPreparation;
        bool enableSameCreatureConstruction;
        bool enableOffspringConstruction;
        bool enableGenomeMutation;
        bool collectStatistics;
        std::array<float, META_MUTATION_COUNT> genomeMetaMutationSigmas;
        float newLineageThreshold;
        std::array<UInt, COLOR_COUNT> customizationTransitions;
        std::array<float, COLOR_COUNT> constructorConnectingDistance;
        bool enableInstantCellRemoval;
        bool forceCellFunctionExecution;
        float energySplitProbability;
        float radiationVelocityPerturbation;
        std::array<float, COLOR_COUNT> particleSplitEnergy;
        ConstructorParameters constructorParameters{};
        ReconnectorParameters reconnectorParameters{};
        DetonatorParameters detonatorParameters{};
        CellDecayParameters cellDecayParameters{};
        MuscleParameters muscleParameters{};
        InjectorParameters injectorParameters{};
        AttackerParameters attackerParameters{};
        SensorParameters sensorParameters{};
        CellFunctionParameters cellFunctionParameters{};
        EnergyFlowParameters energyFlowParameters{};
        UInt sourceCount = 0;
        std::vector<Layer> sourceLayers;
        std::vector<RadiationSource> sourceSettings;

        explicit RuntimeSettings(PhysicsSettings const& settings)
            : configuration(settings)
            , parameters(makeParameters(settings))
            , radiationParameters(makeRadiationParameters(settings, parameters))
            , agingParameters(makeAgingParameters(settings, parameters))
            , budgetParameters(makeBudgetParameters(settings))
            , enableBackflow(std::ranges::any_of(settings.externalEnergyBackflowFactor, [](float factor) { return factor > 0; }))
            , sourceBirthCapacity(makeSourceBirthCapacity(settings))
            , sourceInflowRates(settings.externalEnergyInflowForSources)
            , enableEnergyTransformation(settings.enableEnergyTransformation)
            , normalCellEnergy(settings.normalCellEnergy)
            , enableAngularForces(settings.enableAngularForces)
            , enableFluidForces(settings.enableFluidForces)
            , enableBondBreaking(settings.enableBondBreaking)
            , enableForceDecay(settings.enableForceDecay && settings.enableFluidForces)
            , enableFusion(settings.enableFusion)
            , enableRigidity(settings.rigidity != 0 || std::ranges::any_of(settings.layers, [](auto const& layer) { return layer.rigidity != 0; }))
            , enableEnergyMerging(settings.enableEnergyMerging)
            , enableEnergyAbsorption(settings.enableEnergyAbsorption)
            , enableEnergySplitting(settings.enableEnergySplitting)
            , enableRadiation(settings.enableRadiation)
            , enableCellAging(settings.enableCellAging)
            , enableCellStates(settings.enableCellStates)
            , enableCellEnergyFlow(settings.enableCellEnergyFlow)
            , enableDigestorConversion(settings.enableDigestorConversion)
            , enableNeuralSignals(settings.enableNeuralSignals)
            , enableCellEvents(settings.enableCellEvents)
            , enableSignalCellFunctions(settings.enableSignalCellFunctions)
            , enableDepots(settings.enableDepots)
            , enableCommunication(settings.enableCommunication)
            , enableSensors(settings.enableSensors)
            , enableAttackers(settings.enableAttackers)
            , enableInjectors(settings.enableInjectors)
            , enableMuscles(settings.enableMuscles)
            , enableVoids(settings.enableVoids)
            , enableDetonators(settings.enableDetonators)
            , enableReconnectors(settings.enableReconnectors)
            , enableConstructorPreparation(
                  settings.enableConstructorPreparation || settings.enableSameCreatureConstruction || settings.enableOffspringConstruction
                  || settings.enableGenomeMutation)
            , enableSameCreatureConstruction(settings.enableSameCreatureConstruction || settings.enableOffspringConstruction || settings.enableGenomeMutation)
            , enableOffspringConstruction(settings.enableOffspringConstruction || settings.enableGenomeMutation)
            , enableGenomeMutation(settings.enableGenomeMutation)
            , collectStatistics(settings.collectStatistics)
            , genomeMetaMutationSigmas(settings.genomeMetaMutationSigmas)
            , newLineageThreshold(settings.newLineageThreshold)
            , customizationTransitions(settings.customizationTransitions)
            , constructorConnectingDistance(settings.constructorConnectingDistance)
            , enableInstantCellRemoval(
                  settings.enableInstantCellRemoval || settings.enableVoids || settings.enableCellDecay || settings.enableSameCreatureConstruction
                  || settings.enableOffspringConstruction || settings.enableGenomeMutation)
            , forceCellFunctionExecution(settings.forceCellFunctionExecution)
            , energySplitProbability(settings.energySplitProbability)
            , radiationVelocityPerturbation(settings.radiationVelocityPerturbation)
            , particleSplitEnergy(settings.particleSplitEnergy)
        {
            for (auto sigma : genomeMetaMutationSigmas)
            {
                if (!std::isfinite(sigma) || sigma < 0)
                {
                    throw std::invalid_argument("Invalid Metal meta-mutation sigma");
                }
            }
            for (auto mask : customizationTransitions)
            {
                if ((mask & ~1023u) != 0)
                {
                    throw std::invalid_argument("Invalid Metal customization transition mask");
                }
            }
            std::ranges::copy(settings.normalCellEnergy, constructorParameters.normalEnergy);
            std::ranges::copy(settings.constructorInflowRates, constructorParameters.inflowRates);
            std::ranges::copy(settings.constructorInflowThresholds, constructorParameters.inflowThresholds);
            std::ranges::copy(settings.constructorInflowOnlyFirstOffspring, constructorParameters.onlyFirstOffspring);
            constructorParameters.preview = settings.previewConstructorPreparation ? 1u : 0u;
            constructorParameters.constructionEnabled =
                enableGenomeMutation ? 6u : (enableOffspringConstruction ? 2u : (enableSameCreatureConstruction ? 1u : 0u));
            std::ranges::copy(settings.detonatorRadius, detonatorParameters.radius);
            std::ranges::copy(settings.reconnectorRadius, reconnectorParameters.radius);
            std::ranges::copy(settings.attackerRadius, reconnectorParameters.blockerRadius);
            std::ranges::copy(settings.detonatorChainProbability, detonatorParameters.chainProbability);
            std::ranges::copy(settings.minCellEnergy, cellDecayParameters.minEnergy);
            std::ranges::copy(settings.cellDeathProbability, cellDecayParameters.deathProbability);
            std::ranges::copy(settings.maxCellAge, cellDecayParameters.maxCellAge);
            std::ranges::copy(settings.maxFreeCellAge, cellDecayParameters.maxFreeCellAge);
            cellDecayParameters.flags =
                (settings.enableCellDecay ? UInt(GENERAL_CELL_DECAY) : 0u) | (settings.previewCellDecay ? UInt(PREVIEW_CELL_DECAY) : 0u);
            std::ranges::copy(settings.minCellEnergy, energyFlowParameters.minCellEnergy);
            std::ranges::copy(settings.normalCellEnergy, energyFlowParameters.normalCellEnergy);
            std::ranges::copy(settings.maxRawEnergyConductivity, energyFlowParameters.maxRawEnergyConductivity);
            std::ranges::copy(settings.normalCellEnergy, cellFunctionParameters.normalCellEnergy);
            std::ranges::copy(settings.maxRawEnergyConversion, cellFunctionParameters.maxRawEnergyConversion);
            std::ranges::copy(settings.sensorRadius, sensorParameters.radius);
            std::ranges::copy(settings.muscleMovementAcceleration, muscleParameters.movementAcceleration);
            std::ranges::copy(settings.muscleCrawlingAcceleration, muscleParameters.crawlingAcceleration);
            std::ranges::copy(settings.muscleBendingAcceleration, muscleParameters.bendingAcceleration);
            std::ranges::copy(settings.muscleEnergyCost, muscleParameters.energyCost);
            std::ranges::copy(settings.attackerRadius, attackerParameters.radius);
            std::ranges::copy(settings.attackerEnergyCost, attackerParameters.energyCost);
            std::ranges::copy(settings.minCellEnergy, attackerParameters.minEnergy);
            std::ranges::copy(settings.attackerLineageProtection, attackerParameters.lineageProtection);
            std::ranges::copy(settings.defenderStrength, attackerParameters.defenderStrength);
            std::ranges::copy(settings.injectorRadius, injectorParameters.functions.radius);
            std::ranges::copy(settings.injectorEnergyCost, injectorParameters.functions.energyCost);
            std::ranges::copy(settings.minCellEnergy, injectorParameters.functions.minEnergy);
            std::ranges::copy(settings.defenderInjectorStrength, injectorParameters.functions.defenderStrength);
            injectorParameters.functions.radiationVelocityMultiplier = settings.radiationVelocityMultiplier;
            injectorParameters.functions.radiationVelocityPerturbation = settings.radiationVelocityPerturbation;
            injectorParameters.functions.backflowEnabled = enableBackflow ? 1u : 0u;
            attackerParameters.strength = settings.attackerStrength;
            attackerParameters.sizeProtection = settings.attackerSizeProtection;
            attackerParameters.radiationVelocityMultiplier = settings.radiationVelocityMultiplier;
            attackerParameters.radiationVelocityPerturbation = settings.radiationVelocityPerturbation;
            attackerParameters.backflowEnabled = enableBackflow ? 1u : 0u;
            if (!std::isfinite(settings.attackerStrength) || settings.attackerStrength < 0 || !std::isfinite(settings.attackerSizeProtection)
                || settings.attackerSizeProtection < 0 || settings.attackerSizeProtection > 1)
            {
                throw std::invalid_argument("Invalid Metal attacker strength or size protection");
            }
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                if (!std::isfinite(constructorConnectingDistance.at(color)) || constructorConnectingDistance.at(color) < 0
                    || constructorConnectingDistance.at(color) > float(std::numeric_limits<Int>::max() / 4))
                {
                    throw std::invalid_argument("Invalid Metal constructor connection query radius");
                }
                if (!std::isfinite(settings.constructorInflowRates.at(color)) || settings.constructorInflowRates.at(color) < 0
                    || !std::isfinite(settings.constructorInflowThresholds.at(color)) || settings.constructorInflowThresholds.at(color) < 0
                    || settings.constructorInflowOnlyFirstOffspring.at(color) > 1)
                {
                    throw std::invalid_argument("Invalid Metal constructor inflow settings");
                }
                if (!std::isfinite(settings.attackerRadius.at(color)) || settings.attackerRadius.at(color) < 0
                    || !std::isfinite(settings.attackerEnergyCost.at(color)) || settings.attackerEnergyCost.at(color) < 0
                    || !std::isfinite(settings.attackerLineageProtection.at(color)) || settings.attackerLineageProtection.at(color) < 0
                    || settings.attackerLineageProtection.at(color) > 1 || !std::isfinite(settings.defenderStrength.at(color))
                    || settings.defenderStrength.at(color) < 0)
                {
                    throw std::invalid_argument("Invalid Metal per-color attacker settings");
                }
                if (!std::isfinite(settings.injectorRadius.at(color)) || settings.injectorRadius.at(color) < 0
                    || !std::isfinite(settings.injectorEnergyCost.at(color)) || settings.injectorEnergyCost.at(color) < 0
                    || !std::isfinite(settings.defenderInjectorStrength.at(color)) || settings.defenderInjectorStrength.at(color) < 0)
                {
                    throw std::invalid_argument("Invalid Metal per-color injector settings");
                }
                for (auto value : settings.attackerFoodChain.at(color))
                {
                    if (!std::isfinite(value) || value < 0)
                    {
                        throw std::invalid_argument("Invalid Metal attacker food chain");
                    }
                }
                std::ranges::copy(settings.attackerFoodChain.at(color), attackerParameters.foodChain + color * COLOR_COUNT);
            }
            for (auto radius : settings.sensorRadius)
            {
                if (!std::isfinite(radius) || radius < 0)
                {
                    throw std::invalid_argument("Invalid Metal sensor radius");
                }
            }
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                if (!std::isfinite(settings.minCellEnergy.at(color)) || settings.minCellEnergy.at(color) < 0
                    || !std::isfinite(settings.maxRawEnergyConductivity.at(color)) || settings.maxRawEnergyConductivity.at(color) < 0
                    || !std::isfinite(settings.maxRawEnergyConversion.at(color)) || settings.maxRawEnergyConversion.at(color) < 0)
                {
                    throw std::invalid_argument("Invalid Metal cell energy flow settings");
                }
            }
            sourceLayers = makeLayers(settings.layers);
            sourceSettings = makeSources(settings.sources);
            for (auto threshold : normalCellEnergy)
            {
                if (!std::isfinite(threshold) || threshold < 0)
                {
                    throw std::invalid_argument("Invalid Metal particle transformation threshold");
                }
            }
            sourceCount = UInt(sourceSettings.size());
            radiationParameters.sourceCount = sourceCount;
            radiationParameters.backflowEnabled = enableBackflow ? 1u : 0u;
            parameters.layerCount = UInt(sourceLayers.size());
        }
    };

    struct MetalPhysics::Impl : RuntimeSettings
    {
        struct ScanLevel
        {
            UInt count;
            id<MTLBuffer> offsets;
            id<MTLBuffer> sums;
        };

        UInt objectCapacity = 0;
        std::unordered_map<UInt, LineageEventTotals> lineageEventTotals;
        std::array<UInt, 16> constructorBirthCounts{};
        UInt constructorBirthError = 0;
        id<MTLBuffer> constructorBirthResult;
        id<MTLComputePipelineState> constructSameCreatureCellsPipeline;
        id<MTLComputePipelineState> initializeConstructorBirthStatePipeline;
        id<MTLBuffer> constructorGenes;
        id<MTLBuffer> constructorNodes;
        id<MTLBuffer> genomeStates;
        UInt genomeCount = 0;
        UInt nextLineageId = 1;
        id<MTLBuffer> genomeAllocationResult;
        id<MTLComputePipelineState> mutateConstructorGenomesPipeline;
        id<MTLComputePipelineState> previewGenomeMetaMutationsPipeline;
        id<MTLBuffer> genomeGenes;
        id<MTLBuffer> genomeNodes;
        id<MTLBuffer> genomeEntries;
        UInt genomeGeneCount = 0;
        UInt genomeNodeCount = 0;
        UInt genomeEntryCount = 0;
        id<MTLBuffer> constructorCompleted;
        id<MTLBuffer> constructorRemaining;
        id<MTLBuffer> constructorRequests;
        id<MTLBuffer> constructorReadyIndices;
        id<MTLComputePipelineState> resetConstructorPreparationPipeline;
        id<MTLComputePipelineState> markReadyConstructorFlagsPipeline;
        id<MTLComputePipelineState> gatherReadyConstructorIndicesPipeline;
        id<MTLComputePipelineState> prepareConstructorsPipeline;
        id<MTLComputePipelineState> countConstructorBirthMemoryPipeline;
        id<MTLComputePipelineState> provideConstructorInflowPipeline;
        bool uploadedDetonators = false;
        bool uploadedReconnectors = false;
        id<MTLBuffer> reconnectorTargets;
        id<MTLComputePipelineState> processReconnectorsPipeline;
        id<MTLComputePipelineState> commitReconnectorPairsPipeline;
        id<MTLBuffer> detonatorActions;
        id<MTLBuffer> cellFunctionGridHeads;
        id<MTLBuffer> cellFunctionGridEntries;
        id<MTLBuffer> cellFunctionGridCount;
        id<MTLComputePipelineState> collectDetonatorsPipeline;
        id<MTLComputePipelineState> applyDetonatorEffectsPipeline;
        UInt removalOriginalCount = 0;
        UInt pendingObjectRemovals = 0;
        UInt pendingEntityError = 0;
        id<MTLBuffer> voidExecuted;
        id<MTLBuffer> objectRemovalFlags;
        id<MTLBuffer> objectSurvivorFlags;
        id<MTLBuffer> compactedSensorFlags;
        id<MTLBuffer> compactedCounters;
        id<MTLBuffer> objectCompactionScratch;
        id<MTLBuffer> removalCount;
        id<MTLBuffer> removalRandomStates;
        // Emission proposal stages finish before the next producer starts; packed outputs stay separate until compaction.
        id<MTLBuffer> emissionFlags;
        id<MTLBuffer> emissionProposals;
        id<MTLBuffer> emissionBudgetIndices;
        id<MTLBuffer> removalParticles;
        id<MTLBuffer> removalMetadata;
        id<MTLBuffer> removalRandomOutput;
        id<MTLBuffer> removalResult;
        id<MTLBuffer> removalFinalCount;
        id<MTLComputePipelineState> processVoidsPipeline;
        id<MTLComputePipelineState> restoreVoidMusclesPipeline;
        id<MTLComputePipelineState> proposeRemovalPipeline;
        id<MTLComputePipelineState> commitRemovalPipeline;
        id<MTLComputePipelineState> survivorFlagsPipeline;
        id<MTLComputePipelineState> remapAbsorptionHistoryPipeline;
        id<MTLComputePipelineState> scatterObjectPlanePipeline;
        id<MTLComputePipelineState> restoreCompactedObjectPlanePipeline;
        id<MTLComputePipelineState> compactConnectionsPipeline;
        id<MTLComputePipelineState> restoreCompactedConnectionsPipeline;
        id<MTLComputePipelineState> countCompactedFunctionsPipeline;
        id<MTLComputePipelineState> indexCompactedSensorsPipeline;
        id<MTLComputePipelineState> invalidateCompactedTagsPipeline;
        UInt muscleCount = 0;
        UInt muscleOutputCapacity = 0;
        id<MTLBuffer> muscleResults;
        id<MTLBuffer> muscleRandomStates;
        id<MTLBuffer> muscleCostParticles;
        id<MTLBuffer> muscleCostMetadata;
        id<MTLBuffer> muscleCostRandomOutput;
        id<MTLBuffer> muscleCostResult;
        id<MTLBuffer> muscleFinalCount;
        id<MTLComputePipelineState> processMusclesPipeline;
        id<MTLComputePipelineState> commitMuscleRadiationPipeline;
        UInt injectorCount = 0;
        UInt injectorOutputCapacity = 0;
        UInt creatureCapacity = 0;
        id<MTLBuffer> geneNodeCounts;
        id<MTLBuffer> injectorResults;
        id<MTLBuffer> injectorOwners;
        id<MTLBuffer> injectorCloneFlags;
        id<MTLBuffer> injectorBirthFlags;
        id<MTLBuffer> injectorCostParticles;
        id<MTLBuffer> injectorCostMetadata;
        id<MTLBuffer> injectorCostRandomOutput;
        id<MTLBuffer> injectorRandomStates;
        id<MTLBuffer> injectorResult;
        id<MTLBuffer> injectorFinalCount;
        id<MTLComputePipelineState> proposeInjectionsPipeline;
        id<MTLComputePipelineState> indexInjectorClonesPipeline;
        id<MTLComputePipelineState> indexInjectorBirthsPipeline;
        id<MTLComputePipelineState> commitInjectionsPipeline;
        id<MTLComputePipelineState> applyInjectedConstructorsPipeline;
        UInt attackerCount = 0;
        UInt attackerOutputCapacity = 0;
        id<MTLBuffer> attackerEvents;
        id<MTLBuffer> attackerResults;
        id<MTLBuffer> attackerRandomStates;
        id<MTLBuffer> attackerCostParticles;
        id<MTLBuffer> attackerCostMetadata;
        id<MTLBuffer> attackerCostRandomOutput;
        id<MTLBuffer> attackerCostResult;
        id<MTLBuffer> attackerFinalCount;
        id<MTLComputePipelineState> resetAttackerEventsPipeline;
        id<MTLComputePipelineState> processAttackersPipeline;
        id<MTLComputePipelineState> applyAttackerEventsPipeline;
        id<MTLComputePipelineState> commitAttackerRadiationPipeline;
        UInt sensorCount = 0;
        UInt sensorCapacity = 0;
        UInt sensorGridResetCount = 0;
        id<MTLBuffer> sensorCells;
        id<MTLBuffer> muscleCells;
        id<MTLBuffer> sensorIndices;
        id<MTLBuffer> sensorRandomStates;
        id<MTLBuffer> releasedSensorStateIndices;
        std::vector<UInt> freeSensorStateIndices;
        id<MTLComputePipelineState> collectRemovedPackedCellsPipeline;
        id<MTLComputePipelineState> scatterPackedCellsPipeline;
        id<MTLComputePipelineState> restorePackedCellsPipeline;
        id<MTLBuffer> sensorDetections;
        id<MTLBuffer> sensorDetectionCounts;
        id<MTLBuffer> sensorDetectionRanges;
        id<MTLBuffer> sensorDetectionCursors;
        id<MTLBuffer> sensorDetectionIndices;
        std::vector<ScanLevel> sensorDetectionScanLevels;
        id<MTLComputePipelineState> resetSensorDetectionCountsPipeline;
        id<MTLComputePipelineState> countSensorDetectionsPipeline;
        id<MTLComputePipelineState> makeSensorDetectionRangesPipeline;
        id<MTLComputePipelineState> scatterSensorDetectionsPipeline;
        id<MTLBuffer> sensorDensities;
        id<MTLBuffer> sensorTiles;
        id<MTLBuffer> sensorBlocks;
        id<MTLBuffer> sensorHeads;
        id<MTLBuffer> sensorLinks;
        id<MTLBuffer> sensorGridCount;
        id<MTLComputePipelineState> resetSensorGridPipeline;
        id<MTLComputePipelineState> fillSensorSolidGridPipeline;
        id<MTLComputePipelineState> fillSensorFreeCellDensityPipeline;
        id<MTLComputePipelineState> fillSensorEnergyDensityPipeline;
        id<MTLComputePipelineState> fillSensorRadiationDensityPipeline;
        id<MTLComputePipelineState> resetSensorObjectLinksPipeline;
        id<MTLComputePipelineState> fillSensorObjectGridPipeline;
        id<MTLComputePipelineState> processSensorsPipeline;
        UInt communicationSenders = 0;
        UInt communicationReceivers = 0;
        UInt communicationRange = 0;
        id<MTLComputePipelineState> processDepotsPipeline;
        id<MTLComputePipelineState> snapshotCommunicationBucketsPipeline;
        id<MTLComputePipelineState> receiveCommunicationSignalsPipeline;
        id<MTLBuffer> signalCells;
        id<MTLBuffer> signalEntries;
        UInt signalEntryCount = 0;
        id<MTLComputePipelineState> processGeneratorsPipeline;
        id<MTLComputePipelineState> processMemoryCellsPipeline;
        id<MTLBuffer> neuralNetworks;
        id<MTLBuffer> neuralNetworkIndices;
        id<MTLBuffer> birthNeuralNetworkIndices;
        id<MTLBuffer> releasedNeuralNetworkIndices;
        UInt neuralNetworkCount = 0;
        UInt neuralNetworkCapacity = 0;
        // Slot zero is an immutable default; every other slot has at most one live owner.
        std::vector<UInt> freeNeuralNetworkIndices;
        id<MTLComputePipelineState> collectRemovedNeuralNetworksPipeline;
        id<MTLBuffer> neuralStates;
        id<MTLBuffer> futureNeuralActivity;
        id<MTLComputePipelineState> calculateNeuralSignalsPipeline;
        id<MTLComputePipelineState> applyNeuralSignalsPipeline;
        id<MTLComputePipelineState> updateCellEventsPipeline;
        id<MTLComputePipelineState> convertDigestorEnergyPipeline;
        id<MTLBuffer> cellEnergyFlowProposals;
        id<MTLComputePipelineState> proposeCellEnergyFlowPipeline;
        id<MTLComputePipelineState> commitCellEnergyFlowPipeline;
        bool hasRigidityResult = false;
        std::uint64_t lastRigidityTimestep = 0;
        UInt64 randomSeed;
        GraphUpdateStats graphUpdateStats;
        std::uint64_t timestep;
        bool profileSteps = false;
        double profileGpuSeconds = 0;
        double profileWaitSeconds = 0;
        UInt profileCommandBuffers = 0;
        UInt profileTimedBuffers = 0;
        UInt liveConnectionCount = 0;
        UInt scanBlockWidth = 0;
        UInt rigidityGroupWidth = 0;
        id<MTLDevice> device;
        id<MTLCommandQueue> queue;
        id<MTLComputePipelineState> resetGridPipeline;
        id<MTLComputePipelineState> fillGridPipeline;
        id<MTLComputePipelineState> accelerationPipeline;
        id<MTLComputePipelineState> angularGatherPipeline;
        id<MTLComputePipelineState> positionPipeline;
        id<MTLComputePipelineState> velocityPipeline;
        id<MTLComputePipelineState> neighborPipeline;
        id<MTLComputePipelineState> sphPipeline;
        id<MTLComputePipelineState> sphDisplacementPipeline;
        id<MTLComputePipelineState> boundaryPipeline;
        id<MTLComputePipelineState> fluidVelocityPipeline;
        id<MTLComputePipelineState> innerFrictionPipeline;
        id<MTLComputePipelineState> frictionPipeline;
        id<MTLComputePipelineState> selectionEditPipeline;
        id<MTLComputePipelineState> selectionTransformPipeline;
        id<MTLComputePipelineState> dragForcePipeline;
        id<MTLComputePipelineState> markDeletionPipeline;
        id<MTLComputePipelineState> forceDecayPipeline;
        id<MTLComputePipelineState> fusionDetectionPipeline;
        id<MTLComputePipelineState> fusionCommitPipeline;
        id<MTLComputePipelineState> dynamicFrictionPipeline;
        id<MTLComputePipelineState> clearFrictionPipeline;
        id<MTLComputePipelineState> commitDeletionPipeline;
        id<MTLComputePipelineState> clearIncomingPipeline;
        id<MTLComputePipelineState> countIncomingPipeline;
        id<MTLComputePipelineState> inspectionPipeline;
        id<MTLComputePipelineState> statisticsInitializePipeline;
        id<MTLComputePipelineState> statisticsObjectsPipeline;
        id<MTLComputePipelineState> statisticsEnergiesPipeline;
        id<MTLComputePipelineState> statisticsGenomesPipeline;
        id<MTLBuffer> statisticsCreatures;
        id<MTLBuffer> statisticsCreatureGenomes;
        id<MTLBuffer> statisticsActiveGenomes;
        id<MTLBuffer> statisticsColors;
        id<MTLBuffer> statisticsBlocks;
        id<MTLBuffer> statisticsStatus;
        id<MTLComputePipelineState> scanPipeline;
        id<MTLComputePipelineState> scanAddPipeline;
        id<MTLComputePipelineState> incomingRangePipeline;
        id<MTLComputePipelineState> incomingScatterPipeline;
        id<MTLComputePipelineState> layerForcePipeline;
        id<MTLComputePipelineState> layerAdvancePipeline;
        id<MTLComputePipelineState> rigidityInitPipeline;
        id<MTLComputePipelineState> rigidityPropagationPipeline;
        id<MTLComputePipelineState> rigidityCountPipeline;
        id<MTLComputePipelineState> rigidityScatterPipeline;
        id<MTLComputePipelineState> rigidityTasksPipeline;
        id<MTLComputePipelineState> rigiditySmallPipeline;
        id<MTLComputePipelineState> rigidityMeansPipeline;
        id<MTLComputePipelineState> rigidityAngularPipeline;
        id<MTLComputePipelineState> rigidityApplyPipeline;
        id<MTLComputePipelineState> clearSolidReachPipeline;
        id<MTLComputePipelineState> solidReachPipeline;
        id<MTLComputePipelineState> energyMovementPipeline;
        id<MTLComputePipelineState> energyGridResetPipeline;
        id<MTLComputePipelineState> energyGridFillPipeline;
        id<MTLComputePipelineState> energyMergePipeline;
        id<MTLComputePipelineState> energyCountPipeline;
        id<MTLComputePipelineState> energyCompactPipeline;
        id<MTLComputePipelineState> energyPreparePipeline;
        id<MTLComputePipelineState> objectEnergyResetPipeline;
        id<MTLComputePipelineState> energyAbsorptionPipeline;
        id<MTLComputePipelineState> energySplitProposalPipeline;
        id<MTLComputePipelineState> energySplitCommitPipeline;
        id<MTLComputePipelineState> radiationProposalPipeline;
        id<MTLComputePipelineState> radiationCommitPipeline;
        id<MTLComputePipelineState> radiationAppendPipeline;
        id<MTLComputePipelineState> agePipeline;
        id<MTLComputePipelineState> sourceActivePipeline;
        id<MTLComputePipelineState> sourceAdvancePipeline;
        id<MTLBuffer> particles;
        id<MTLBuffer> connections;
        id<MTLBuffer> initialAccelerations;
        id<MTLBuffer> updatedAccelerations;
        id<MTLBuffer> gridHeads;
        id<MTLBuffer> gridEntries;
        id<MTLBuffer> gridEntryCount;
        id<MTLBuffer> neighborCounts;
        id<MTLBuffer> angularForces;
        id<MTLBuffer> incomingRanges;
        id<MTLBuffer> incomingConnections;
        id<MTLBuffer> properties;
        id<MTLBuffer> densities;
        id<MTLBuffer> sphResults;
        id<MTLBuffer> boundaryForces;
        id<MTLBuffer> frictionPairs;
        std::vector<IndexRange> frictionBatches;
        id<MTLBuffer> deletionFlags;
        id<MTLBuffer> removedConnections;
        id<MTLBuffer> incomingCounts;
        std::vector<ScanLevel> scanLevels;
        id<MTLBuffer> layers;
        id<MTLBuffer> randomStates;
        id<MTLBuffer> forceDecayFlags;
        id<MTLBuffer> fusionCandidates;
        id<MTLBuffer> fusionCounters;
        id<MTLBuffer> addedConnections;
        id<MTLBuffer> connectionLocks;
        id<MTLBuffer> frictionCompleted;
        id<MTLBuffer> frictionRemaining;
        id<MTLBuffer> rigidLabels;
        id<MTLBuffer> rigidCounts;
        id<MTLBuffer> rigidBoundaries;
        id<MTLBuffer> rigidClusters;
        id<MTLBuffer> rigidRanges;
        id<MTLBuffer> rigidMembers;
        id<MTLBuffer> rigidTasks;
        id<MTLBuffer> rigidIndirectArguments;
        id<MTLBuffer> energyParticles;
        id<MTLBuffer> solidReach;
        UInt energyCount = 0;
        UInt energyCapacity = 0;
        id<MTLBuffer> energyMetadata;
        id<MTLBuffer> energyOutput;
        id<MTLBuffer> energyMetadataOutput;
        id<MTLBuffer> energyGrid;
        id<MTLBuffer> energyLocks;
        id<MTLBuffer> energyCounts;
        id<MTLBuffer> energyLiveCount;
        std::vector<ScanLevel> energyScanLevels;
        id<MTLBuffer> mergeSuppressedAbsorption;
        id<MTLBuffer> objectEnergies;
        id<MTLBuffer> objectEnergyLocks;
        id<MTLBuffer> energyRandomStates;
        id<MTLBuffer> energyRandomOutput;
        id<MTLBuffer> energySplitFlags;
        id<MTLBuffer> energySplitDirections;
        id<MTLBuffer> energyChildren;
        id<MTLBuffer> energyChildMetadata;
        id<MTLBuffer> energyChildRandomStates;
        id<MTLBuffer> energySplitResult;
        std::uint64_t nextEntityId = 1;
        std::uint64_t frameFirstId = 1;
        std::uint64_t maxObjectId = 0;
        id<MTLBuffer> radiationRandomStates;
        id<MTLBuffer> radiationLosses;
        id<MTLBuffer> radiationParticles;
        id<MTLBuffer> radiationMetadata;
        id<MTLBuffer> radiationRandomOutput;
        id<MTLBuffer> radiationResult;
        id<MTLBuffer> energyFinalCount;
        id<MTLBuffer> sources;
        id<MTLBuffer> activeSources;
        id<MTLBuffer> budgetState;
        id<MTLComputePipelineState> radiationBudgetGatherPipeline;
        id<MTLComputePipelineState> radiationBackflowPipeline;
        id<MTLComputePipelineState> radiationBudgetRollbackPipeline;
        id<MTLComputePipelineState> inflowGrantPipeline;
        id<MTLComputePipelineState> inflowEmitPipeline;
        id<MTLBuffer> inflowTasks;
        id<MTLBuffer> inflowResult;
        id<MTLBuffer> inflowFinalCount;
        id<MTLBuffer> transformationFlags;
        id<MTLBuffer> transformationResult;
        id<MTLBuffer> cellStates;
        id<MTLBuffer> creatureStates;
        id<MTLBuffer> futureCellStates;
        UInt creatureCount = 0;
        id<MTLComputePipelineState> prepareCreatureHeadsPipeline;
        id<MTLComputePipelineState> confirmConstructorOffspringPipeline;
        id<MTLComputePipelineState> proposeCellStatesPipeline;
        id<MTLComputePipelineState> advanceCreatureHeadsPipeline;
        id<MTLComputePipelineState> applyCellStatesPipeline;
        id<MTLComputePipelineState> applyCellHeadsPipeline;
        id<MTLComputePipelineState> transformationProposalPipeline;
        id<MTLComputePipelineState> transformationCountPipeline;
        id<MTLComputePipelineState> transformationCommitPipeline;

        explicit Impl(PhysicsSettings const& settings)
            : RuntimeSettings(settings)
            , randomSeed(settings.randomSeed)
            , timestep(settings.initialTimestep)
        {
            auto profile = std::getenv("ALIEN_METAL_PROFILE");
            profileSteps = profile && std::string_view(profile) == "1";
            device = MTLCreateSystemDefaultDevice();
            if (device == nil)
            {
                throw std::runtime_error("No Metal GPU is available");
            }
            if (!device.hasUnifiedMemory)
            {
                throw std::runtime_error("The Metal physics prototype currently requires a unified-memory GPU");
            }
            queue = [device newCommandQueue];
            if (queue == nil)
            {
                throw std::runtime_error("Could not create a Metal command queue");
            }
            auto options = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *))
            {
                options.languageVersion = MTLLanguageVersion3_2;
                options.mathMode = MTLMathModeSafe;
            }
            else
            {
                throw std::runtime_error("The Metal backend requires macOS 15 or newer for device-coherent graph updates");
            }
            NSError* error = nil;
            uint32_t executableSize = 0;
            _NSGetExecutablePath(nullptr, &executableSize);
            std::vector<char> executable(executableSize);
            std::filesystem::path libraryPath;
            if (_NSGetExecutablePath(executable.data(), &executableSize) == 0)
            {
                libraryPath = std::filesystem::weakly_canonical(executable.data()).parent_path() / "alien-metal.metallib";
                if (!std::filesystem::is_regular_file(libraryPath) && libraryPath.parent_path().filename() == "MacOS")
                {
                    libraryPath = libraryPath.parent_path().parent_path() / "Resources/alien-metal.metallib";
                }
            }
            id<MTLLibrary> library = nil;
            if (!libraryPath.empty() && std::filesystem::is_regular_file(libraryPath))
            {
                auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libraryPath.c_str()]];
                library = [device newLibraryWithURL:url error:&error];
                if (library != nil && [library newFunctionWithName:[NSString stringWithUTF8String:METAL_LIBRARY_MARKER]] == nil)
                {
                    std::clog << "Precompiled Metal library does not match the current source; compiling current kernels\n";
                    auto source = [NSString stringWithUTF8String:METAL_KERNEL_SOURCE];
                    library = [device newLibraryWithSource:source options:options error:&error];
                }
            }
            else
            {
                auto source = [NSString stringWithUTF8String:METAL_KERNEL_SOURCE];
                library = [device newLibraryWithSource:source options:options error:&error];
            }
            if (library == nil)
            {
                throw metalError("Compile Metal physics kernels", error);
            }
            resetGridPipeline = makePipeline(library, @"resetGrid");
            fillGridPipeline = makePipeline(library, @"fillGrid");
            accelerationPipeline = makePipeline(library, @"calculateAccelerations");
            angularGatherPipeline = makePipeline(library, @"gatherAngularForces");
            positionPipeline = makePipeline(library, @"updatePositions");
            velocityPipeline = makePipeline(library, @"updateVelocities");
            neighborPipeline = makePipeline(library, @"countNeighbors");
            sphPipeline = makePipeline(library, @"calculateSph");
            sphDisplacementPipeline = makePipeline(library, @"applySphDisplacements");
            boundaryPipeline = makePipeline(library, @"calculateBoundaryForces");
            fluidVelocityPipeline = makePipeline(library, @"applyFluidForces");
            innerFrictionPipeline = makePipeline(library, @"applyInnerFriction");
            frictionPipeline = makePipeline(library, @"applyFriction");
            selectionEditPipeline = makePipeline(library, @"editSelectedEntities");
            selectionTransformPipeline = makePipeline(library, @"transformSelectedEntities");
            dragForcePipeline = makePipeline(library, @"applyDragForce");
            markDeletionPipeline = makePipeline(library, @"markConnectionDeletions");
            forceDecayPipeline = makePipeline(library, @"detectForceDecay");
            fusionDetectionPipeline = makePipeline(library, @"detectFusionCandidates");
            fusionCommitPipeline = makePipeline(library, @"commitFusionCandidates");
            dynamicFrictionPipeline = makePipeline(library, @"applyDynamicInnerFriction");
            clearFrictionPipeline = makePipeline(library, @"clearFrictionRemaining");
            commitDeletionPipeline = makePipeline(library, @"commitConnectionDeletions");
            clearIncomingPipeline = makePipeline(library, @"clearIncomingCounts");
            countIncomingPipeline = makePipeline(library, @"countIncomingConnections");
            inspectionPipeline = makePipeline(library, @"findInspectionObjects");
            collectRemovedPackedCellsPipeline = makePipeline(library, @"collectRemovedPackedCells");
            scatterPackedCellsPipeline = makePipeline(library, @"scatterPackedCellIndices");
            restorePackedCellsPipeline = makePipeline(library, @"restorePackedCellIndices");
            statisticsInitializePipeline = makePipeline(library, @"initializeStatistics");
            statisticsObjectsPipeline = makePipeline(library, @"collectObjectStatistics");
            statisticsEnergiesPipeline = makePipeline(library, @"collectEnergyStatistics");
            statisticsGenomesPipeline = makePipeline(library, @"collectGenomeStatistics");
            scanPipeline = makePipeline(library, @"scanConnectionCounts");
            scanAddPipeline = makePipeline(library, @"addConnectionBlockOffsets");
            incomingRangePipeline = makePipeline(library, @"buildIncomingRanges");
            incomingScatterPipeline = makePipeline(library, @"scatterIncomingConnections");
            layerForcePipeline = makePipeline(library, @"applyLayerForces");
            layerAdvancePipeline = makePipeline(library, @"advanceLayers");
            rigidityInitPipeline = makePipeline(library, @"initializeRigidity");
            rigidityPropagationPipeline = makePipeline(library, @"propagateRigidClusters");
            rigidityCountPipeline = makePipeline(library, @"countRigidMembers");
            rigidityScatterPipeline = makePipeline(library, @"scatterRigidMembers");
            rigidityTasksPipeline = makePipeline(library, @"buildRigidTasks");
            rigiditySmallPipeline = makePipeline(library, @"reduceSmallRigidClusters");
            rigidityMeansPipeline = makePipeline(library, @"reduceRigidMeans");
            rigidityAngularPipeline = makePipeline(library, @"reduceRigidAngularProperties");
            rigidityApplyPipeline = makePipeline(library, @"applyRigidity");
            clearSolidReachPipeline = makePipeline(library, @"clearSolidReach");
            solidReachPipeline = makePipeline(library, @"calculateSolidReach");
            energyMovementPipeline = makePipeline(library, @"moveEnergyParticles");
            energyGridResetPipeline = makePipeline(library, @"resetEnergyGrid");
            energyGridFillPipeline = makePipeline(library, @"fillEnergyGrid");
            energyMergePipeline = makePipeline(library, @"mergeEnergyParticles");
            energyCountPipeline = makePipeline(library, @"countLivingEnergies");
            energyCompactPipeline = makePipeline(library, @"compactEnergyParticles");
            energyPreparePipeline = makePipeline(library, @"prepareEnergyInteractions");
            objectEnergyResetPipeline = makePipeline(library, @"resetObjectEnergyLocks");
            energyAbsorptionPipeline = makePipeline(library, @"absorbEnergyParticles");
            energySplitProposalPipeline = makePipeline(library, @"proposeEnergySplits");
            energySplitCommitPipeline = makePipeline(library, @"commitEnergySplits");
            radiationProposalPipeline = makePipeline(library, @"proposeObjectRadiation");
            radiationCommitPipeline = makePipeline(library, @"commitObjectRadiation");
            radiationAppendPipeline = makePipeline(library, @"appendObjectRadiation");
            agePipeline = makePipeline(library, @"advanceObjectAges");
            sourceActivePipeline = makePipeline(library, @"calculateActiveSources");
            sourceAdvancePipeline = makePipeline(library, @"advanceRadiationSources");
            radiationBudgetGatherPipeline = makePipeline(library, @"gatherRadiationBudgetEvents");
            radiationBackflowPipeline = makePipeline(library, @"applyRadiationBackflow");
            radiationBudgetRollbackPipeline = makePipeline(library, @"rollbackRadiationBudget");
            inflowGrantPipeline = makePipeline(library, @"grantSourceInflow");
            inflowEmitPipeline = makePipeline(library, @"emitSourceInflow");
            transformationProposalPipeline = makePipeline(library, @"proposeEnergyTransformations");
            transformationCountPipeline = makePipeline(library, @"countEnergyTransformations");
            transformationCommitPipeline = makePipeline(library, @"commitEnergyTransformations");
            prepareCreatureHeadsPipeline = makePipeline(library, @"prepareCreatureHeadUpdates");
            confirmConstructorOffspringPipeline = makePipeline(library, @"confirmConstructorOffspring");
            proposeCellStatesPipeline = makePipeline(library, @"proposeCellStatesAndHeadUpdates");
            processMusclesPipeline = makePipeline(library, @"processMuscles");
            processVoidsPipeline = makePipeline(library, @"processVoids");
            collectDetonatorsPipeline = makePipeline(library, @"collectDetonators");
            resetConstructorPreparationPipeline = makePipeline(library, @"resetConstructorPreparation");
            markReadyConstructorFlagsPipeline = makePipeline(library, @"markReadyConstructorFlags");
            gatherReadyConstructorIndicesPipeline = makePipeline(library, @"gatherReadyConstructorIndices");
            prepareConstructorsPipeline = makePipeline(library, @"prepareConstructors");
            countConstructorBirthMemoryPipeline = makePipeline(library, @"countConstructorBirthMemory");
            provideConstructorInflowPipeline = makePipeline(library, @"provideConstructorInflow");
            constructSameCreatureCellsPipeline = makePipeline(library, @"constructSameCreatureCells");
            initializeConstructorBirthStatePipeline = makePipeline(library, @"initializeConstructorBirthState");
            mutateConstructorGenomesPipeline = makePipeline(library, @"mutateConstructorGenomes");
            previewGenomeMetaMutationsPipeline = makePipeline(library, @"previewGenomeMetaMutations");
            processReconnectorsPipeline = makePipeline(library, @"processReconnectors");
            commitReconnectorPairsPipeline = makePipeline(library, @"commitReconnectorPairs");
            applyDetonatorEffectsPipeline = makePipeline(library, @"applyDetonatorEffects");
            if (applyDetonatorEffectsPipeline.maxTotalThreadsPerThreadgroup < DETONATOR_THREAD_COUNT)
            {
                throw std::runtime_error("The Metal device cannot execute the detonator threadgroup");
            }
            restoreVoidMusclesPipeline = makePipeline(library, @"restoreVoidMuscleAngles");
            proposeRemovalPipeline = makePipeline(library, @"proposeCellRemoval");
            commitRemovalPipeline = makePipeline(library, @"commitCellRemoval");
            survivorFlagsPipeline = makePipeline(library, @"makeObjectSurvivorFlags");
            remapAbsorptionHistoryPipeline = makePipeline(library, @"remapCompactedAbsorptionHistory");
            scatterObjectPlanePipeline = makePipeline(library, @"scatterObjectPlane");
            restoreCompactedObjectPlanePipeline = makePipeline(library, @"restoreCompactedObjectPlane");
            compactConnectionsPipeline = makePipeline(library, @"compactObjectConnections");
            collectRemovedNeuralNetworksPipeline = makePipeline(library, @"collectRemovedNeuralNetworks");
            restoreCompactedConnectionsPipeline = makePipeline(library, @"restoreCompactedObjectConnections");
            countCompactedFunctionsPipeline = makePipeline(library, @"countCompactedCellFunctions");
            indexCompactedSensorsPipeline = makePipeline(library, @"indexCompactedSensors");
            invalidateCompactedTagsPipeline = makePipeline(library, @"invalidateCompactedSensorTags");
            commitMuscleRadiationPipeline = makePipeline(library, @"commitMuscleRadiation");
            proposeCellEnergyFlowPipeline = makePipeline(library, @"proposeCellEnergyFlow");
            commitCellEnergyFlowPipeline = makePipeline(library, @"commitCellEnergyFlow");
            calculateNeuralSignalsPipeline = makePipeline(library, @"calculateNeuralSignals");
            applyNeuralSignalsPipeline = makePipeline(library, @"applyNeuralSignals");
            updateCellEventsPipeline = makePipeline(library, @"updateCellEvents");
            convertDigestorEnergyPipeline = makePipeline(library, @"convertDigestorEnergy");
            processGeneratorsPipeline = makePipeline(library, @"processGenerators");
            processMemoryCellsPipeline = makePipeline(library, @"processMemoryCells");
            processDepotsPipeline = makePipeline(library, @"processDepots");
            resetSensorGridPipeline = makePipeline(library, @"resetSensorGrid");
            fillSensorSolidGridPipeline = makePipeline(library, @"fillSensorSolidGrid");
            fillSensorFreeCellDensityPipeline = makePipeline(library, @"fillSensorFreeCellDensity");
            fillSensorEnergyDensityPipeline = makePipeline(library, @"fillSensorEnergyDensity");
            fillSensorRadiationDensityPipeline = makePipeline(library, @"fillSensorRadiationDensity");
            resetSensorObjectLinksPipeline = makePipeline(library, @"resetSensorObjectLinks");
            fillSensorObjectGridPipeline = makePipeline(library, @"fillSensorObjectGrid");
            processSensorsPipeline = makePipeline(library, @"processSensors");
            resetSensorDetectionCountsPipeline = makePipeline(library, @"resetSensorDetectionCounts");
            countSensorDetectionsPipeline = makePipeline(library, @"countSensorDetections");
            makeSensorDetectionRangesPipeline = makePipeline(library, @"makeSensorDetectionRanges");
            scatterSensorDetectionsPipeline = makePipeline(library, @"scatterSensorDetections");
            resetAttackerEventsPipeline = makePipeline(library, @"resetAttackerEvents");
            processAttackersPipeline = makePipeline(library, @"processAttackers");
            applyAttackerEventsPipeline = makePipeline(library, @"applyAttackerEvents");
            commitAttackerRadiationPipeline = makePipeline(library, @"commitAttackerRadiation");
            proposeInjectionsPipeline = makePipeline(library, @"proposeInjections");
            indexInjectorClonesPipeline = makePipeline(library, @"indexInjectorClones");
            indexInjectorBirthsPipeline = makePipeline(library, @"indexInjectorBirths");
            commitInjectionsPipeline = makePipeline(library, @"commitInjections");
            applyInjectedConstructorsPipeline = makePipeline(library, @"applyInjectedConstructors");
            if (processSensorsPipeline.maxTotalThreadsPerThreadgroup < SENSOR_RAY_COUNT)
            {
                throw std::runtime_error("The Metal device cannot execute the sensor threadgroup");
            }
            snapshotCommunicationBucketsPipeline = makePipeline(library, @"snapshotCommunicationBuckets");
            receiveCommunicationSignalsPipeline = makePipeline(library, @"receiveCommunicationSignals");
            advanceCreatureHeadsPipeline = makePipeline(library, @"advanceCreatureHeadUpdates");
            applyCellStatesPipeline = makePipeline(library, @"applyCellStates");
            applyCellHeadsPipeline = makePipeline(library, @"applyCellHeadUpdates");
            rigidityGroupWidth = UInt(std::bit_floor(std::min(
                {NSUInteger(SCAN_THREAD_LIMIT), rigidityMeansPipeline.maxTotalThreadsPerThreadgroup, rigidityAngularPipeline.maxTotalThreadsPerThreadgroup})));
            scanBlockWidth = UInt(2 * std::bit_floor(std::min(NSUInteger(SCAN_THREAD_LIMIT), scanPipeline.maxTotalThreadsPerThreadgroup)));
            if (scanBlockWidth < 2)
            {
                throw std::runtime_error("The Metal device cannot execute connection prefix scans");
            }
            gridHeads = makeBuffer(std::size_t(parameters.gridCellCount) * sizeof(UInt));
            gridEntryCount = makeBuffer(sizeof(UInt));
            cellFunctionGridCount = makeBuffer(sizeof(UInt));
            constructorBirthResult = makeBuffer(constructorBirthCounts.size() * sizeof(UInt));
            genomeAllocationResult = makeBuffer(8 * sizeof(UInt));
            energyParticles = makeBuffer(sizeof(EnergyParticle));
            solidReach = makeBuffer(sizeof(UInt));
            radiationResult = makeBuffer(2 * sizeof(UInt));
            energyFinalCount = makeBuffer(sizeof(UInt));
            inflowTasks = makeBuffer(std::size_t(sourceCount) * COLOR_COUNT * sizeof(InflowTask));
            inflowResult = makeBuffer(2 * sizeof(UInt));
            inflowFinalCount = makeBuffer(sizeof(UInt));
            transformationResult = makeBuffer(2 * sizeof(UInt));
            removalResult = makeBuffer(3 * sizeof(UInt));
            removalCount = makeBuffer(sizeof(UInt));
            removalFinalCount = makeBuffer(sizeof(UInt));
            compactedCounters = makeBuffer(8 * sizeof(UInt));
            muscleCostResult = makeBuffer(2 * sizeof(UInt));
            muscleFinalCount = makeBuffer(sizeof(UInt));
            attackerCostResult = makeBuffer(2 * sizeof(UInt));
            attackerFinalCount = makeBuffer(sizeof(UInt));
            injectorResult = makeBuffer(4 * sizeof(UInt));
            injectorFinalCount = makeBuffer(sizeof(UInt));
            budgetState = makeBuffer(sizeof(BudgetState));
            auto initialBudget = budgetFromFloat(settings.externalEnergy);
            *static_cast<BudgetState*>(budgetState.contents) = {initialBudget, initialBudget};
            sources = makeBuffer(std::max(sourceSettings.size() * sizeof(RadiationSource), sizeof(RadiationSource)));
            activeSources = makeBuffer(std::size_t(sourceCount) * sizeof(UInt));
            if (!sourceSettings.empty())
            {
                std::memcpy(sources.contents, sourceSettings.data(), sourceSettings.size() * sizeof(RadiationSource));
                std::fill_n(static_cast<UInt*>(activeSources.contents), sourceCount, 0u);
            }
            energyGrid = makeBuffer(enableEnergyMerging ? std::size_t(parameters.gridCellCount) * sizeof(UInt) : 0);
            layers = makeBuffer(std::max(sourceLayers.size() * sizeof(Layer), sizeof(Layer)));
            if (!sourceLayers.empty())
            {
                std::memcpy(layers.contents, sourceLayers.data(), sourceLayers.size() * sizeof(Layer));
            }
            upload({}, {});
            uploadEnergies({}, {});
        }

        void updateSettings(PhysicsSettings const& settings)
        {
            auto features = [](PhysicsSettings const& value)
            {
                return std::array{
                    value.enableAngularForces,
                    value.enableFluidForces,
                    value.enableBondBreaking,
                    value.enableForceDecay,
                    value.enableFusion,
                    value.enableEnergyMerging,
                    value.enableEnergyAbsorption,
                    value.enableEnergySplitting,
                    value.enableRadiation,
                    value.enableCellAging,
                    value.enableCellStates,
                    value.enableCellEnergyFlow,
                    value.enableDigestorConversion,
                    value.enableNeuralSignals,
                    value.enableCellEvents,
                    value.enableSignalCellFunctions,
                    value.enableDepots,
                    value.enableCommunication,
                    value.enableSensors,
                    value.enableAttackers,
                    value.enableInjectors,
                    value.enableMuscles,
                    value.enableVoids,
                    value.enableDetonators,
                    value.enableReconnectors,
                    value.enableConstructorPreparation,
                    value.enableSameCreatureConstruction,
                    value.enableOffspringConstruction,
                    value.enableGenomeMutation,
                    value.collectStatistics,
                    value.enableInstantCellRemoval,
                    value.enableCellDecay,
                    value.previewSimulation};
            };
            if (settings.worldWidth != configuration.worldWidth || settings.worldHeight != configuration.worldHeight || settings.randomSeed != randomSeed
                || features(settings) != features(configuration))
            {
                throw std::invalid_argument("Live Metal settings cannot change world dimensions, random seed, or engine execution features");
            }
            if (!std::isfinite(settings.newLineageThreshold) || settings.newLineageThreshold < 0)
            {
                throw std::invalid_argument("Invalid Metal mutation lineage threshold");
            }
            RuntimeSettings candidate(settings);
            candidate.parameters.particleCount = parameters.particleCount;
            candidate.parameters.connectionCount = parameters.connectionCount;
            candidate.parameters.fusionCandidateCapacity = parameters.fusionCandidateCapacity;
            auto newLayers = makeBuffer(std::max(candidate.sourceLayers.size() * sizeof(Layer), sizeof(Layer)));
            auto newSources = makeBuffer(std::max(candidate.sourceSettings.size() * sizeof(RadiationSource), sizeof(RadiationSource)));
            auto newActiveSources = makeBuffer(std::size_t(candidate.sourceCount) * sizeof(UInt));
            auto newInflowTasks = makeBuffer(std::size_t(candidate.sourceCount) * COLOR_COUNT * sizeof(InflowTask));
            if (!candidate.sourceLayers.empty())
            {
                std::memcpy(newLayers.contents, candidate.sourceLayers.data(), candidate.sourceLayers.size() * sizeof(Layer));
            }
            if (!candidate.sourceSettings.empty())
            {
                std::memcpy(newSources.contents, candidate.sourceSettings.data(), candidate.sourceSettings.size() * sizeof(RadiationSource));
                std::fill_n(static_cast<UInt*>(newActiveSources.contents), candidate.sourceCount, 0u);
            }
            auto objects = std::span(static_cast<Particle const*>(particles.contents), parameters.particleCount);
            auto links = std::span(static_cast<Connection const*>(connections.contents), parameters.connectionCount);
            auto [pairs, batches] = makeFrictionBatches(objects, links, candidate.parameters.innerFriction != 0 && !usesConnectionSlots());
            auto newFrictionPairs = makeBuffer(pairs.size() * sizeof(FrictionPair));
            if (!pairs.empty())
            {
                std::memcpy(newFrictionPairs.contents, pairs.data(), pairs.size() * sizeof(FrictionPair));
            }
            struct BufferReplacement
            {
                id<MTLBuffer> __strong* target;
                id<MTLBuffer> replacement;
            };
            std::vector<BufferReplacement> replacements;
            auto growScratch = [&](id<MTLBuffer> __strong& buffer, std::size_t size)
            {
                if (buffer.length < size)
                {
                    replacements.push_back({&buffer, makeBuffer(size)});
                }
            };
            if (candidate.enableRigidity)
            {
                auto count = std::size_t(objectCapacity);
                growScratch(rigidLabels, count * sizeof(UInt));
                growScratch(rigidCounts, count * sizeof(UInt));
                growScratch(rigidBoundaries, count * sizeof(UInt));
                growScratch(rigidClusters, count * sizeof(RigidCluster));
                growScratch(rigidRanges, count * sizeof(IndexRange));
                growScratch(rigidMembers, count * sizeof(UInt));
                growScratch(rigidTasks, count * sizeof(UInt));
            }
            if (candidate.enableBackflow && usesEmissionScratch())
            {
                growScratch(emissionBudgetIndices, std::size_t(objectCapacity) * sizeof(UInt));
            }
            if (candidate.enableEnergyTransformation)
            {
                growScratch(transformationFlags, std::size_t(std::max(energyCapacity, energyCount)) * sizeof(UInt));
            }
            auto& pool = *static_cast<BudgetState*>(budgetState.contents);
            auto energy = settings.externalEnergy != budgetToFloat(pool.energy) ? budgetFromFloat(settings.externalEnergy) : pool.energy;
            static_assert(std::is_nothrow_move_assignable_v<RuntimeSettings>);
            static_cast<RuntimeSettings&>(*this) = std::move(candidate);
            layers = newLayers;
            sources = newSources;
            activeSources = newActiveSources;
            inflowTasks = newInflowTasks;
            frictionPairs = newFrictionPairs;
            frictionBatches = std::move(batches);
            for (auto const& replacement : replacements)
            {
                *replacement.target = replacement.replacement;
            }
            pool = {energy, energy};
            hasRigidityResult = false;
        }

        id<MTLComputePipelineState> makePipeline(id<MTLLibrary> library, NSString* name)
        {
            auto function = [library newFunctionWithName:name];
            if (function == nil)
            {
                throw std::runtime_error(std::string("Missing Metal kernel: ") + name.UTF8String);
            }
            NSError* error = nil;
            auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil)
            {
                throw metalError(std::string("Create Metal pipeline ") + name.UTF8String, error);
            }
            return pipeline;
        }

        id<MTLBuffer> makeBuffer(std::size_t size)
        {
            if (size > device.maxBufferLength)
            {
                throw std::length_error("Metal buffer exceeds the device limit");
            }
            auto buffer = [device newBufferWithLength:std::max(size, sizeof(NeuralNetworkData)) options:MTLResourceStorageModeShared];
            if (buffer == nil)
            {
                throw std::runtime_error("Could not allocate a Metal buffer");
            }
            return buffer;
        }

        void upload(
            std::span<Particle const> source,
            std::span<Connection const> sourceConnections,
            std::span<ParticleProperties const> sourceProperties = {},
            std::span<ObjectEnergy const> sourceEnergies = {},
            std::span<CellStateData const> sourceCellStates = {},
            std::span<CreatureStateData const> sourceCreatureStates = {},
            std::span<NeuralNetworkData const> sourceNeuralNetworks = {},
            std::span<NeuralStateData const> sourceNeuralStates = {},
            std::span<SignalCellData const> sourceSignalCells = {},
            std::span<SignalEntryData const> sourceSignalEntries = {},
            std::span<SensorCellData const> sourceSensorCells = {},
            std::span<UInt const> sourceGeneNodeCounts = {},
            std::span<MuscleCellData const> sourceMuscleCells = {},
            std::span<ConstructorGeneData const> sourceConstructorGenes = {},
            std::span<ConstructorNodeData const> sourceConstructorNodes = {},
            std::span<GenomeGeneData const> sourceGenomeGenes = {},
            std::span<GenomeNodeTemplate const> sourceGenomeNodes = {},
            std::span<SignalEntryData const> sourceGenomeEntries = {},
            std::span<GenomeStateData const> sourceGenomeStates = {},
            std::span<std::uint64_t const> sourceObjectIds = {},
            SceneBuffers* owned = nullptr)
        {
            auto uploadPlane = [this]<typename T, typename Allocator>(std::span<T const>& input, std::vector<T, Allocator>* owner, std::size_t minimumBytes = 0)
            {
                auto buffer = makeBuffer(std::max(input.size_bytes(), minimumBytes));
                if (!input.empty())
                {
                    std::memcpy(buffer.contents, input.data(), input.size_bytes());
                    input = {static_cast<T const*>(buffer.contents), input.size()};
                }
                if (owner != nullptr)
                {
                    std::vector<T, Allocator>().swap(*owner);
                }
                return buffer;
            };
            if (!sourceObjectIds.empty())
            {
                if (sourceObjectIds.size() != source.size())
                {
                    throw std::invalid_argument("Metal object ID count must match the object population");
                }
                std::unordered_set<std::uint64_t> uniqueIds;
                uniqueIds.reserve(sourceObjectIds.size());
                for (auto id : sourceObjectIds)
                {
                    if (!uniqueIds.insert(id).second)
                    {
                        throw std::invalid_argument("Duplicate Metal object ID");
                    }
                }
            }
            auto randomObjectId = [&](std::size_t index)
            {
                if (!sourceObjectIds.empty())
                {
                    return sourceObjectIds[index];
                }
                return sourceEnergies.empty() || sourceEnergies[index].id == 0 ? UInt64(index + 1) : sourceEnergies[index].id;
            };
            if (!sourceSensorCells.empty() && sourceSensorCells.size() != source.size())
            {
                throw std::invalid_argument("Metal sensor data counts must match the object population");
            }
            validateSensorCells(sourceSensorCells);
            if (!sourceMuscleCells.empty() && sourceMuscleCells.size() != source.size())
            {
                throw std::invalid_argument("Metal muscle data counts must match the object population");
            }
            validateMuscleCells(sourceMuscleCells);
            if ((!sourceSignalCells.empty() && sourceSignalCells.size() != source.size()) || sourceSignalEntries.size() >= INVALID_INDEX)
            {
                throw std::invalid_argument("Metal signal-cell counts must match the object population");
            }
            validateSignalCells(sourceSignalCells, sourceSignalEntries);
            if ((!sourceNeuralNetworks.empty() && sourceNeuralNetworks.size() != source.size())
                || (!sourceNeuralStates.empty() && sourceNeuralStates.size() != source.size()))
            {
                throw std::invalid_argument("Metal neural data counts must match the object population");
            }
            for (auto const& network : sourceNeuralNetworks)
            {
                for (auto value : network.biases)
                {
                    if (!std::isfinite(value))
                    {
                        throw std::invalid_argument("Invalid Metal neural bias");
                    }
                }
                for (auto value : network.connectionWeights)
                {
                    if (!std::isfinite(value))
                    {
                        throw std::invalid_argument("Invalid Metal neural connection weight");
                    }
                }
                for (auto function : network.activationFunctions)
                {
                    if (function >= NEURAL_ACTIVATION_COUNT)
                    {
                        throw std::invalid_argument("Invalid Metal neural activation function");
                    }
                }
            }
            for (auto const& state : sourceNeuralStates)
            {
                if (!isValidNeuralState(state))
                {
                    throw std::invalid_argument("Invalid Metal neural activity or cell event");
                }
            }
            if ((!sourceCellStates.empty() && sourceCellStates.size() != source.size()) || sourceCreatureStates.size() >= INVALID_INDEX)
            {
                throw std::invalid_argument("Metal cell-state counts must match the object population");
            }
            if (!sourceEnergies.empty() && sourceEnergies.size() != source.size())
            {
                throw std::invalid_argument("Metal object energy count must match the object count");
            }
            for (auto const& energy : sourceEnergies)
            {
                if (!std::isfinite(energy.energy) || energy.energy < 0 || !std::isfinite(energy.usableEnergy) || energy.usableEnergy < 0
                    || (energy.flags & ~(ENERGY_DIGESTOR | ENERGY_UNDER_CONSTRUCTION)) != 0)
                {
                    throw std::invalid_argument("Invalid Metal object energy");
                }
            }
            if (!sourceProperties.empty() && sourceProperties.size() != source.size())
            {
                throw std::invalid_argument("Metal particle property count must match the particle count");
            }
            for (auto const& property : sourceProperties)
            {
                if (property.type > CELL_PARTICLE || property.color >= COLOR_COUNT)
                {
                    throw std::invalid_argument("Invalid Metal particle type");
                }
            }
            std::vector<CreatureStateData> newCreatureData(sourceCreatureStates.begin(), sourceCreatureStates.end());
            std::unordered_map<std::uint64_t, UInt> creatureIndices;
            for (std::size_t i = 0; i < newCreatureData.size(); ++i)
            {
                auto const& creature = newCreatureData.at(i);
                if (!creatureIndices.emplace(creature.id, UInt(i)).second || !isValidCreatureState(creature))
                {
                    throw std::invalid_argument("Invalid or duplicate Metal creature state");
                }
            }
            auto requireGenes = enableInjectors && std::ranges::any_of(sourceSignalCells, [](auto const& cell) { return cell.type == SIGNAL_INJECTOR_CELL; });
            if (sourceGeneNodeCounts.size() >= INVALID_INDEX)
            {
                throw std::length_error("Too many Metal gene records");
            }
            if (requireGenes || !sourceGeneNodeCounts.empty())
            {
                for (auto const& creature : newCreatureData)
                {
                    if (std::uint64_t(creature.geneStart) + creature.geneCount > sourceGeneNodeCounts.size())
                    {
                        throw std::invalid_argument("Metal creature gene range exceeds the uploaded gene table");
                    }
                }
            }
            if (sourceConstructorGenes.size() >= INVALID_INDEX || sourceConstructorNodes.size() >= INVALID_INDEX
                || ((enableConstructorPreparation || !sourceConstructorGenes.empty()) && sourceConstructorGenes.size() != sourceGeneNodeCounts.size()))
            {
                throw std::invalid_argument("Metal constructor and gene tables differ");
            }
            for (std::size_t i = 0; i < sourceConstructorGenes.size(); ++i)
            {
                auto const& gene = sourceConstructorGenes[i];
                if (std::uint64_t(gene.nodeStart) + gene.nodeCount > sourceConstructorNodes.size() || gene.nodeCount != sourceGeneNodeCounts[i]
                    || gene.transitiveCells > 1000000)
                {
                    throw std::invalid_argument("Invalid Metal constructor gene range or cell count");
                }
            }
            for (auto const& node : sourceConstructorNodes)
            {
                if (node.available > 1 || node.geneIndex > 65535 || node.numBranches > 255 || node.provideEnergy > 1 || node.separation > 1)
                {
                    throw std::invalid_argument("Invalid Metal constructor node");
                }
            }
            if (enableConstructorPreparation)
            {
                for (auto const& creature : newCreatureData)
                {
                    if (std::uint64_t(creature.geneStart) + creature.geneCount > sourceConstructorGenes.size())
                    {
                        throw std::invalid_argument("Metal creature exceeds the constructor gene table");
                    }
                }
            }
            validateGenomeTemplates(sourceConstructorGenes, sourceConstructorNodes, sourceGenomeGenes, sourceGenomeNodes, sourceGenomeEntries);
            if (!sourceGenomeStates.empty() || enableGenomeMutation)
            {
                validateGenomeStates(sourceGenomeStates, sourceConstructorGenes, sourceGenomeGenes, sourceGenomeNodes, sourceGenomeEntries);
            }
            if (enableGenomeMutation && sourceGenomeStates.empty() && !sourceCreatureStates.empty())
            {
                throw std::invalid_argument("Metal genome allocation requires complete genome metadata");
            }
            if (enableSameCreatureConstruction)
            {
                if (sourceGenomeGenes.size() != sourceConstructorGenes.size() || sourceGenomeNodes.size() != sourceConstructorNodes.size())
                {
                    throw std::invalid_argument("Metal cell construction requires complete genome templates");
                }
                for (auto const& cell : sourceCellStates)
                {
                    if (!enableOffspringConstruction && (cell.flags & BIOLOGY_CONSTRUCTOR) != 0
                        && (cell.constructorGeneIndex == 0 || cell.constructorSeparation != 0))
                    {
                        throw std::invalid_argument("Metal offspring construction is not implemented");
                    }
                }
            }
            if (!sourceGenomeGenes.empty())
            {
                for (auto const& creature : newCreatureData)
                {
                    if (creature.geneCount != 0
                        && (creature.geneStart >= sourceGenomeGenes.size() || sourceGenomeGenes[creature.geneStart].genomeStart != creature.geneStart
                            || sourceGenomeGenes[creature.geneStart].genomeSize != creature.geneCount))
                    {
                        throw std::invalid_argument("Metal creature and genome template ranges differ");
                    }
                }
            }
            auto newGenomeGenes = uploadPlane(
                sourceGenomeGenes,
                owned != nullptr ? &owned->genomeGenes : nullptr,
                genomeReservationBytes(sourceGenomeGenes.size(), sizeof(GenomeGeneData)));
            auto newGenomeStates = uploadPlane(
                sourceGenomeStates,
                owned != nullptr ? &owned->genomeStates : nullptr,
                genomeReservationBytes(sourceGenomeStates.size(), sizeof(GenomeStateData)));
            auto newGenomeNodes = uploadPlane(
                sourceGenomeNodes,
                owned != nullptr ? &owned->genomeNodes : nullptr,
                genomeReservationBytes(sourceGenomeNodes.size(), sizeof(GenomeNodeTemplate)));
            auto newGenomeEntries = uploadPlane(
                sourceGenomeEntries,
                owned != nullptr ? &owned->genomeEntries : nullptr,
                genomeReservationBytes(sourceGenomeEntries.size(), sizeof(SignalEntryData)));
            auto newConstructorGenes = uploadPlane(
                sourceConstructorGenes,
                owned != nullptr ? &owned->constructorGenes : nullptr,
                genomeReservationBytes(sourceConstructorGenes.size(), sizeof(ConstructorGeneData)));
            auto newConstructorNodes = uploadPlane(
                sourceConstructorNodes,
                owned != nullptr ? &owned->constructorNodes : nullptr,
                genomeReservationBytes(sourceConstructorNodes.size(), sizeof(ConstructorNodeData)));
            auto newConstructorCompleted = makeBuffer(enableConstructorPreparation ? source.size() * sizeof(UInt) : 0);
            auto newConstructorRemaining = makeBuffer(sizeof(UInt));
            auto newConstructorRequests = makeBuffer(CONSTRUCTOR_REQUEST_COUNT * sizeof(UInt));
            auto newGeneNodeCounts = uploadPlane(
                sourceGeneNodeCounts,
                owned != nullptr ? &owned->geneNodeCounts : nullptr,
                genomeReservationBytes(sourceGeneNodeCounts.size(), sizeof(UInt)));
            UploadVector<CellStateData> newCellData(source.size());
            if (!sourceCellStates.empty())
            {
                std::ranges::copy(sourceCellStates, newCellData.begin());
                sourceCellStates = newCellData;
                if (owned != nullptr)
                {
                    UploadVector<CellStateData>().swap(owned->cellStates);
                }
            }
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto& cell = newCellData.at(i);
                if (!isValidCellState(cell) || (cell.constructorOffspringIndex != INVALID_INDEX && cell.constructorOffspringIndex >= newCreatureData.size()))
                {
                    throw std::invalid_argument("Invalid Metal cell state");
                }
                if (sourceProperties.empty() || sourceProperties[i].type != CELL_PARTICLE)
                {
                    continue;
                }
                auto const& property = sourceProperties[i];
                if (enableNeuralSignals && source[i].connectionCount > CONNECTION_LIMIT)
                {
                    throw std::invalid_argument("Metal neural cells support at most six connections");
                }
                auto creatureId = std::uint64_t(property.creatureIdLow) | (std::uint64_t(property.creatureIdHigh) << 32);
                if (sourceCellStates.empty() && !sourceEnergies.empty() && (sourceEnergies[i].flags & ENERGY_UNDER_CONSTRUCTION) != 0)
                {
                    cell.state = BIOLOGY_UNDER_CONSTRUCTION;
                }
                if (cell.creatureIndex == INVALID_INDEX)
                {
                    auto found = creatureIndices.find(creatureId);
                    if (found == creatureIndices.end())
                    {
                        auto index = UInt(newCreatureData.size());
                        creatureIndices.emplace(creatureId, index);
                        newCreatureData.push_back({creatureId, 0, 1, 0, 0});
                        cell.creatureIndex = index;
                    }
                    else
                    {
                        cell.creatureIndex = found->second;
                    }
                }
                if (cell.creatureIndex >= newCreatureData.size() || newCreatureData.at(cell.creatureIndex).id != creatureId)
                {
                    throw std::invalid_argument("Metal cell refers to an invalid creature state");
                }
                if (cell.constructorOffspringIndex != INVALID_INDEX)
                {
                    auto const& offspring = newCreatureData.at(cell.constructorOffspringIndex);
                    auto const& parent = newCreatureData.at(cell.creatureIndex);
                    if (cell.constructorOffspringIndex != cell.creatureIndex && offspring.ancestorId != parent.id)
                    {
                        throw std::invalid_argument("Metal constructor cache refers to an unrelated creature");
                    }
                }
            }
            if (!sourceGenomeStates.empty())
            {
                for (auto const& creature : newCreatureData)
                {
                    if (creature.genomeId == 0 && creature.geneCount == 0)
                    {
                        continue;
                    }
                    auto genome = std::ranges::find(sourceGenomeStates, creature.genomeId, &GenomeStateData::id);
                    if (genome == sourceGenomeStates.end() || genome->geneStart != creature.geneStart || genome->geneCount != creature.geneCount)
                    {
                        throw std::invalid_argument("Metal creature does not match its genome metadata");
                    }
                }
            }
            if (enableInstantCellRemoval)
            {
                std::vector<UInt> memberCounts(newCreatureData.size());
                for (std::size_t i = 0; i < source.size(); ++i)
                {
                    if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE)
                    {
                        ++memberCounts.at(newCellData.at(i).creatureIndex);
                    }
                }
                for (std::size_t i = 0; i < newCreatureData.size(); ++i)
                {
                    if (sourceCreatureStates.empty())
                    {
                        newCreatureData.at(i).numCells = memberCounts.at(i);
                    }
                    else if (newCreatureData.at(i).numCells < memberCounts.at(i))
                    {
                        throw std::invalid_argument("Metal removal requires creature cell counts covering all uploaded members");
                    }
                }
            }
            if (source.size() >= INVALID_INDEX || sourceConnections.size() >= INVALID_INDEX)
            {
                throw std::length_error("Too many particles or connections for Metal indices");
            }
            std::vector<bool> connectionUsed(sourceConnections.size());
            UploadVector<IndexRange> ranges(source.size(), IndexRange{0, 0});
            for (auto const& particle : source)
            {
                if (!isFinite(particle.position) || !isFinite(particle.velocity) || !std::isfinite(particle.stiffness) || particle.stiffness < 0
                    || (particle.flags & ~(STATIC_PARTICLE | DETACHED_PARTICLE | STICKY_PARTICLE)) != 0 || particle.connectionStart > sourceConnections.size()
                    || particle.connectionCount > sourceConnections.size() - particle.connectionStart)
                {
                    throw std::invalid_argument("Invalid Metal particle or connection range");
                }
                for (UInt i = 0; i < particle.connectionCount; ++i)
                {
                    auto connectionIndex = particle.connectionStart + i;
                    if (connectionUsed.at(connectionIndex))
                    {
                        throw std::invalid_argument("Metal particle connection ranges must not overlap");
                    }
                    connectionUsed.at(connectionIndex) = true;
                    for (UInt j = 0; j < i; ++j)
                    {
                        if (sourceConnections[particle.connectionStart + j].particleIndex == sourceConnections[connectionIndex].particleIndex)
                        {
                            throw std::invalid_argument("Metal particles cannot have duplicate connections to the same target");
                        }
                    }
                }
            }
            for (auto const& connection : sourceConnections)
            {
                if (connection.particleIndex >= source.size() || !std::isfinite(connection.distance) || connection.distance < 0
                    || !std::isfinite(connection.angleFromPrevious) || connection.angleFromPrevious < 0)
                {
                    throw std::invalid_argument("Invalid Metal connection");
                }
            }

            UploadVector<Particle> growingParticles;
            UploadVector<Connection> growingConnections;
            if (usesConnectionSlots())
            {
                if (source.size() > (INVALID_INDEX - 1u) / CONNECTION_LIMIT)
                {
                    throw std::length_error("Metal growing connection storage exceeds the index range");
                }
                growingParticles.assign(source.begin(), source.end());
                growingConnections.resize(source.size() * CONNECTION_LIMIT);
                for (std::size_t i = 0; i < source.size(); ++i)
                {
                    auto const& particle = source[i];
                    if (particle.connectionCount > CONNECTION_LIMIT)
                    {
                        throw std::invalid_argument("Metal fusion permits at most six connections per object");
                    }
                    auto start = UInt(i * CONNECTION_LIMIT);
                    if (particle.connectionCount != 0)
                    {
                        std::copy_n(sourceConnections.begin() + particle.connectionStart, particle.connectionCount, growingConnections.begin() + start);
                    }
                    growingParticles.at(i).connectionStart = start;
                }
                source = growingParticles;
                sourceConnections = growingConnections;
                if (owned != nullptr)
                {
                    UploadVector<Particle>().swap(owned->particles);
                    UploadVector<Connection>().swap(owned->connections);
                }
            }

            for (auto const& particle : source)
            {
                for (UInt i = 0; i < particle.connectionCount; ++i)
                {
                    ++ranges.at(sourceConnections[particle.connectionStart + i].particleIndex).count;
                }
            }
            UInt incomingCount = 0;
            for (auto& range : ranges)
            {
                range.start = incomingCount;
                incomingCount += range.count;
            }
            UploadVector<IncomingConnection> incoming(incomingCount);
            UploadVector<UInt> nextOffsets(source.size());
            for (auto const& particle : source)
            {
                for (UInt i = 0; i < particle.connectionCount; ++i)
                {
                    auto current = particle.connectionStart + i;
                    auto next = particle.connectionStart + (i + 1) % particle.connectionCount;
                    auto target = sourceConnections[current].particleIndex;
                    incoming.at(ranges.at(target).start + nextOffsets.at(target)++) = {current, next};
                }
            }
            auto [pairs, batches] = makeFrictionBatches(source, sourceConnections, parameters.innerFriction != 0 && !usesConnectionSlots());

            auto newParticles = uploadPlane(source, owned != nullptr ? &owned->particles : nullptr, 0);
            auto newConnections = uploadPlane(sourceConnections, owned != nullptr ? &owned->connections : nullptr, 0);
            UploadVector<Particle>().swap(growingParticles);
            UploadVector<Connection>().swap(growingConnections);
            auto newInitialAccelerations = makeBuffer(source.size() * sizeof(Float2));
            auto newUpdatedAccelerations = makeBuffer(source.size() * sizeof(Float2));
            auto newGridEntries = makeBuffer(source.size() * sizeof(GridEntry));
            auto newNeighborCounts = makeBuffer(source.size() * sizeof(UInt));
            auto newAngularForces = makeBuffer(sourceConnections.size() * sizeof(AngularForces));
            auto newIncomingRanges = makeBuffer(ranges.size() * sizeof(IndexRange));
            auto newIncomingConnections = makeBuffer((usesConnectionSlots() ? sourceConnections.size() : incoming.size()) * sizeof(IncomingConnection));
            auto newProperties = uploadPlane(sourceProperties, owned != nullptr ? &owned->properties : nullptr, source.size() * sizeof(ParticleProperties));
            auto newObjectEnergies = uploadPlane(sourceEnergies, owned != nullptr ? &owned->objectEnergies : nullptr, source.size() * sizeof(ObjectEnergy));
            auto newCellStates = makeBuffer(newCellData.size() * sizeof(CellStateData));
            auto newCreatureStates = makeBuffer(newCreatureData.size() * sizeof(CreatureStateData));
            auto newFutureCellStates = makeBuffer(enableCellStates ? source.size() * sizeof(FutureCellState) : 0);
            auto newCellEnergyFlowProposals = makeBuffer(enableCellEnergyFlow ? source.size() * sizeof(EnergyFlowProposal) : 0);
            NeuralNetworkData defaultNetwork;
            UInt newNeuralNetworkCount = 1;
            for (auto const& network : sourceNeuralNetworks)
            {
                newNeuralNetworkCount += std::memcmp(&network, &defaultNetwork, sizeof(network)) != 0 ? 1u : 0u;
            }
            auto newNeuralNetworks = makeBuffer(std::size_t(newNeuralNetworkCount) * sizeof(NeuralNetworkData));
            auto newNeuralNetworkIndices = makeBuffer(source.size() * sizeof(UInt));
            auto newNeuralStates = uploadPlane(sourceNeuralStates, owned != nullptr ? &owned->neuralStates : nullptr, source.size() * sizeof(NeuralStateData));
            auto newFutureNeuralActivity = makeBuffer(enableNeuralSignals ? source.size() * sizeof(NeuralActivityData) : 0);
            auto newSignalCells = uploadPlane(sourceSignalCells, owned != nullptr ? &owned->signalCells : nullptr, source.size() * sizeof(SignalCellData));
            auto newSignalEntries = uploadPlane(sourceSignalEntries, owned != nullptr ? &owned->signalEntries : nullptr, 0);
            auto signalDestination = static_cast<SignalCellData*>(newSignalCells.contents);
            UInt newSenders = 0;
            UInt newReceivers = 0;
            UInt newCommunicationRange = 0;
            std::vector<UInt> newSensorIndices;
            UInt newAttackerCount = 0;
            UInt newInjectorCount = 0;
            UInt newMuscleCount = 0;
            bool newDetonators = enableSameCreatureConstruction;
            bool newReconnectors = enableSameCreatureConstruction;
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto cell = sourceSignalCells.empty() ? SignalCellData{} : sourceSignalCells[i];
                newDetonators = newDetonators || (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_DETONATOR_CELL);
                newReconnectors =
                    newReconnectors || (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_RECONNECTOR_CELL);
                std::memcpy(signalDestination + i, &cell, sizeof(cell));
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_ATTACKER_CELL)
                {
                    ++newAttackerCount;
                }
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_INJECTOR_CELL)
                {
                    ++newInjectorCount;
                }
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_MUSCLE_CELL)
                {
                    ++newMuscleCount;
                }
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_SENSOR_CELL)
                {
                    newSensorIndices.push_back(UInt(i));
                }
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && cell.type == SIGNAL_COMMUNICATOR_CELL)
                {
                    if (cell.mode == COMMUNICATOR_SENDER)
                    {
                        ++newSenders;
                        newCommunicationRange = std::max(newCommunicationRange, cell.senderRange);
                    }
                    else
                    {
                        ++newReceivers;
                    }
                }
            }
            auto prepareAttackers = enableAttackers && (newAttackerCount != 0 || enableSameCreatureConstruction);
            auto prepareInjectors = enableInjectors && (newInjectorCount != 0 || enableSameCreatureConstruction);
            auto muscleSize = enableMuscles && (newMuscleCount != 0 || enableSameCreatureConstruction) ? source.size() : 0;
            auto emissionSize = enableRadiation || enableInstantCellRemoval || prepareAttackers || prepareInjectors || muscleSize != 0 ? source.size() : 0;
            auto newEmissionFlags = makeBuffer(emissionSize * sizeof(UInt));
            auto newEmissionProposals = makeBuffer(emissionSize * sizeof(EnergyParticle));
            auto newEmissionBudgetIndices = makeBuffer(enableBackflow ? emissionSize * sizeof(UInt) : 0);
            auto removalSize = enableInstantCellRemoval ? source.size() : 0;
            auto newVoidExecuted = makeBuffer(enableVoids ? source.size() * sizeof(UInt) : 0);
            auto detonatorSize = enableDetonators && newDetonators ? source.size() : 0;
            auto newDetonatorActions = makeBuffer(detonatorSize * sizeof(DetonatorAction));
            auto cellGridSize =
                enableSameCreatureConstruction || (enableDetonators && newDetonators) || (enableReconnectors && newReconnectors) ? source.size() : 0;
            auto newCellFunctionGridEntries = makeBuffer(cellGridSize * sizeof(GridEntry));
            auto newCellFunctionGridHeads = makeBuffer(cellGridSize != 0 ? std::size_t(parameters.gridCellCount) * sizeof(UInt) : 0);
            auto newReconnectorTargets = makeBuffer(enableReconnectors && newReconnectors ? source.size() * sizeof(UInt) : 0);
            auto newRemovalFlags = makeBuffer(removalSize * sizeof(UInt));
            auto newSurvivorFlags = makeBuffer(removalSize * sizeof(UInt));
            auto newCompactedSensorFlags = makeBuffer(removalSize * sizeof(UInt));
            auto newRemovalParticles = makeBuffer(removalSize * sizeof(EnergyParticle));
            auto newRemovalMetadata = makeBuffer(removalSize * sizeof(EnergyMetadata));
            auto newRemovalRandomOutput = makeBuffer(removalSize * sizeof(RandomState));
            auto newRemovalRandomStates = makeBuffer(removalSize * sizeof(RandomState));
            for (std::size_t i = 0; i < removalSize; ++i)
            {
                auto id = randomObjectId(i);
                static_cast<RandomState*>(newRemovalRandomStates.contents)[i] = makeRandom(randomSeed ^ id ^ 0x9fb21c651e98df25ull, id);
            }
            auto newMuscleCells = uploadPlane(sourceMuscleCells, owned != nullptr ? &owned->muscleCells : nullptr, source.size() * sizeof(MuscleCellData));
            auto muscleDestination = static_cast<MuscleCellData*>(newMuscleCells.contents);
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto muscle = sourceMuscleCells.empty() ? MuscleCellData{} : sourceMuscleCells[i];
                std::memcpy(muscleDestination + i, &muscle, sizeof(muscle));
            }
            SensorCellData defaultSensor;
            auto zeroSensor = std::bit_cast<SensorCellData>(std::array<std::byte, sizeof(SensorCellData)>{});
            UInt newSensorSlots = PACKED_CELL_SHARED_SLOTS;
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto const& sensor = sourceSensorCells.empty() ? defaultSensor : sourceSensorCells[i];
                bool active = !sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE
                    && !sourceSignalCells.empty() && sourceSignalCells[i].type == SIGNAL_SENSOR_CELL;
                bool shared = std::memcmp(&sensor, &defaultSensor, sizeof(sensor)) == 0 || std::memcmp(&sensor, &zeroSensor, sizeof(sensor)) == 0;
                newSensorSlots += active || !shared ? 1u : 0u;
            }
            auto sensorDataOffset = (std::uint64_t(PACKED_CELL_HEADER_WORDS) + source.size() + 1) & ~std::uint64_t(1);
            auto newSensorCells = makeBuffer(sensorDataOffset * sizeof(UInt) + std::size_t(newSensorSlots) * sizeof(SensorCellData));
            auto header = static_cast<PackedCellStorageHeader*>(newSensorCells.contents);
            *header = {UInt(sensorDataOffset), newSensorSlots, newSensorSlots, UInt(source.size())};
            auto sensorStateIndices = reinterpret_cast<UInt*>(header + 1);
            auto sensorDestination = reinterpret_cast<SensorCellData*>(static_cast<UInt*>(newSensorCells.contents) + header->dataOffsetWords);
            std::memcpy(sensorDestination + PACKED_CELL_DEFAULT_SLOT, &defaultSensor, sizeof(defaultSensor));
            std::memcpy(sensorDestination + PACKED_CELL_ZERO_SLOT, &zeroSensor, sizeof(zeroSensor));
            auto newSensorRandomStates = makeBuffer(enableSensors ? std::size_t(newSensorSlots) * sizeof(RandomState) : 0);
            UInt sensorSlot = PACKED_CELL_SHARED_SLOTS;
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto const& sensor = sourceSensorCells.empty() ? defaultSensor : sourceSensorCells[i];
                bool active = !sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE
                    && !sourceSignalCells.empty() && sourceSignalCells[i].type == SIGNAL_SENSOR_CELL;
                bool defaultValue = std::memcmp(&sensor, &defaultSensor, sizeof(sensor)) == 0;
                bool zeroValue = std::memcmp(&sensor, &zeroSensor, sizeof(sensor)) == 0;
                if (active || (!defaultValue && !zeroValue))
                {
                    sensorStateIndices[i] = sensorSlot;
                    std::memcpy(sensorDestination + sensorSlot, &sensor, sizeof(sensor));
                    if (enableSensors)
                    {
                        auto id = randomObjectId(i);
                        static_cast<RandomState*>(newSensorRandomStates.contents)[sensorSlot] = makeRandom(randomSeed ^ id ^ 0xd1b54a32d192ed03ull, id);
                    }
                    ++sensorSlot;
                }
                else
                {
                    sensorStateIndices[i] = defaultValue ? UInt(PACKED_CELL_DEFAULT_SLOT) : UInt(PACKED_CELL_ZERO_SLOT);
                }
            }
            if (owned != nullptr)
            {
                UploadVector<SensorCellData>().swap(owned->sensorCells);
            }

            auto newSensorCapacity = newSensorIndices.size();
            auto newSensorIndexBuffer = makeBuffer(newSensorCapacity * sizeof(UInt));
            if (!newSensorIndices.empty())
            {
                std::memcpy(newSensorIndexBuffer.contents, newSensorIndices.data(), newSensorIndices.size() * sizeof(UInt));
            }
            if (newSensorCapacity > (INVALID_INDEX - 1u) / SENSOR_TAG_LIMIT)
            {
                throw std::length_error("Metal sensor tag indexing exceeds the index limit");
            }
            auto newSensorDetections = makeBuffer(newSensorCapacity * SENSOR_TAG_LIMIT * sizeof(SensorDetectionData));
            auto newSensorDetectionCounts = makeBuffer(newCreatureData.size() * sizeof(UInt));
            auto newSensorDetectionRanges = makeBuffer(newCreatureData.size() * sizeof(IndexRange));
            auto newSensorDetectionCursors = makeBuffer(newCreatureData.size() * sizeof(UInt));
            auto newSensorDetectionIndices = makeBuffer(newSensorCapacity * SENSOR_TAG_LIMIT * sizeof(UInt));
            auto newSensorDetectionScanLevels = makeScanLevels(UInt(newCreatureData.size()));
            std::memset(newSensorDetectionRanges.contents, 0, newSensorDetectionRanges.length);
            std::fill_n(
                static_cast<SensorDetectionData*>(newSensorDetections.contents),
                newSensorIndices.size() * SENSOR_TAG_LIMIT,
                SensorDetectionData{INVALID_INDEX, 0, 0, 0});
            auto densityCount = std::size_t(parameters.gridWidth / 8) * (parameters.gridHeight / 8);
            auto tileWordCount = std::size_t((parameters.gridWidth + 24) / 8) * ((parameters.gridHeight + 24) / 8) * 2;
            auto blockCount = std::size_t((parameters.gridWidth + 31) / 32) * ((parameters.gridHeight + 31) / 32);
            auto prepareSensorGrid = (enableSensors && (!newSensorIndices.empty() || enableSameCreatureConstruction)) || prepareAttackers || prepareInjectors;
            auto newSensorDensities = makeBuffer(prepareSensorGrid ? densityCount * sizeof(SensorDensitySlot) : 0);
            auto newSensorTiles = makeBuffer(prepareSensorGrid ? tileWordCount * sizeof(UInt) : 0);
            auto newSensorBlocks = makeBuffer(prepareSensorGrid ? blockCount * sizeof(UInt) : 0);
            auto newSensorHeads = makeBuffer(prepareSensorGrid ? std::size_t(parameters.gridCellCount) * sizeof(UInt) : 0);
            auto newSensorLinks = makeBuffer(prepareSensorGrid ? source.size() * sizeof(UInt) : 0);
            auto newSensorGridCount = makeBuffer(sizeof(UInt));
            auto attackerSize = prepareAttackers ? source.size() : 0;
            auto newAttackerEvents = makeBuffer(attackerSize * sizeof(UInt));
            auto newAttackerResults = makeBuffer(source.size() * sizeof(AttackerResult));
            std::memset(newAttackerResults.contents, 0, newAttackerResults.length);
            auto newAttackerRandom = makeBuffer(attackerSize * sizeof(RandomState));
            for (std::size_t i = 0; i < attackerSize; ++i)
            {
                auto id = randomObjectId(i);
                static_cast<RandomState*>(newAttackerRandom.contents)[i] = makeRandom(randomSeed ^ id ^ 0x8cb92ba72f3d8dd7ull, id);
            }
            auto attackerOutputSize = prepareAttackers ? newAttackerCount : UInt(0);
            auto newAttackerParticles = makeBuffer(attackerOutputSize * sizeof(EnergyParticle));
            auto newAttackerMetadata = makeBuffer(attackerOutputSize * sizeof(EnergyMetadata));
            auto newAttackerRandomOutput = makeBuffer(attackerOutputSize * sizeof(RandomState));
            auto newMuscleResults = makeBuffer(source.size() * sizeof(MuscleResult));
            std::memset(newMuscleResults.contents, 0, newMuscleResults.length);
            auto newMuscleRandom = makeBuffer(muscleSize * sizeof(RandomState));
            for (std::size_t i = 0; i < muscleSize; ++i)
            {
                auto id = randomObjectId(i);
                static_cast<RandomState*>(newMuscleRandom.contents)[i] = makeRandom(randomSeed ^ id ^ 0xa24baed4963ee407ull, id);
            }
            auto muscleOutputSize = enableMuscles ? newMuscleCount : UInt(0);
            auto newMuscleParticles = makeBuffer(muscleOutputSize * sizeof(EnergyParticle));
            auto newMuscleMetadata = makeBuffer(muscleOutputSize * sizeof(EnergyMetadata));
            auto newMuscleRandomOutput = makeBuffer(muscleOutputSize * sizeof(RandomState));
            auto injectorSize = prepareInjectors ? source.size() : 0;
            auto newInjectorResults = makeBuffer(source.size() * sizeof(InjectorResult));
            auto newInjectorOwners = makeBuffer(injectorSize * sizeof(UInt));
            auto newInjectorCloneFlags = makeBuffer(injectorSize * sizeof(UInt));
            auto newInjectorBirthFlags = makeBuffer(injectorSize * sizeof(UInt));
            auto injectorOutputSize = prepareInjectors ? newInjectorCount : UInt(0);
            auto newInjectorCostParticles = makeBuffer(injectorOutputSize * sizeof(EnergyParticle));
            auto newInjectorCostMetadata = makeBuffer(injectorOutputSize * sizeof(EnergyMetadata));
            auto newInjectorCostRandomOutput = makeBuffer(injectorOutputSize * sizeof(RandomState));
            auto newInjectorRandomStates = makeBuffer(injectorSize * sizeof(RandomState));
            std::memset(newInjectorResults.contents, 0, newInjectorResults.length);
            for (std::size_t i = 0; i < injectorSize; ++i)
            {
                auto id = randomObjectId(i);
                static_cast<RandomState*>(newInjectorRandomStates.contents)[i] = makeRandom(randomSeed ^ id ^ 0x589965cc75374cc3ull, id);
            }
            auto networkDestination = static_cast<NeuralNetworkData*>(newNeuralNetworks.contents);
            auto networkIndexDestination = static_cast<UInt*>(newNeuralNetworkIndices.contents);
            std::memcpy(networkDestination, &defaultNetwork, sizeof(defaultNetwork));
            UInt nextNetwork = 1;
            auto neuralDestination = static_cast<NeuralStateData*>(newNeuralStates.contents);
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto network = sourceNeuralNetworks.empty() ? NeuralNetworkData{} : sourceNeuralNetworks[i];
                auto state = sourceNeuralStates.empty() ? NeuralStateData{} : sourceNeuralStates[i];
                networkIndexDestination[i] = 0;
                if (std::memcmp(&network, &defaultNetwork, sizeof(network)) != 0)
                {
                    networkIndexDestination[i] = nextNetwork;
                    std::memcpy(networkDestination + nextNetwork++, &network, sizeof(network));
                }
                std::memcpy(neuralDestination + i, &state, sizeof(state));
            }
            if (owned != nullptr)
            {
                UploadVector<NeuralNetworkData>().swap(owned->neuralNetworks);
            }
            if (!newCellData.empty())
            {
                std::memcpy(newCellStates.contents, newCellData.data(), newCellData.size() * sizeof(CellStateData));
            }
            if (!newCreatureData.empty())
            {
                std::memcpy(newCreatureStates.contents, newCreatureData.data(), newCreatureData.size() * sizeof(CreatureStateData));
            }
            auto newObjectEnergyLocks = makeBuffer(enableEnergyAbsorption ? source.size() * sizeof(UInt) : 0);
            auto radiationSize = enableRadiation ? source.size() : 0;
            auto newRadiationRandom = makeBuffer(radiationSize * sizeof(RandomState));
            auto newRadiationLosses = makeBuffer(radiationSize * sizeof(Float2));
            auto newRadiationParticles = makeBuffer(radiationSize * sizeof(EnergyParticle));
            auto newRadiationMetadata = makeBuffer(radiationSize * sizeof(EnergyMetadata));
            auto newRadiationRandomOutput = makeBuffer(radiationSize * sizeof(RandomState));
            auto newDensities = makeBuffer(source.size() * sizeof(float));
            auto newSphResults = makeBuffer(source.size() * sizeof(SphResult));
            auto newBoundaryForces = makeBuffer(source.size() * sizeof(Float2));
            auto newFrictionPairs = makeBuffer(pairs.size() * sizeof(FrictionPair));
            auto newDeletionFlags = makeBuffer(sourceConnections.size() * sizeof(UInt));
            auto newRemovedConnections = makeBuffer(sizeof(UInt));
            auto newIncomingCounts = makeBuffer(source.size() * sizeof(UInt));
            auto newRandomStates = makeBuffer(source.size() * sizeof(RandomState));
            auto newForceDecayFlags = makeBuffer(source.size() * sizeof(UInt));
            auto candidateCapacity = enableFusion ? UInt(1000 + source.size() / 2) : 0u;
            auto newFusionCandidates = makeBuffer(std::size_t(candidateCapacity) * sizeof(FusionCandidate));
            auto newFusionCounters = makeBuffer(2 * sizeof(UInt));
            auto newAddedConnections = makeBuffer(sizeof(UInt));
            auto newConnectionLocks = makeBuffer(usesConnectionSlots() ? source.size() * sizeof(UInt) : 0);
            auto newFrictionCompleted = makeBuffer(usesConnectionSlots() ? sourceConnections.size() * sizeof(UInt) : 0);
            auto newFrictionRemaining = makeBuffer(sizeof(UInt));
            auto rigidSize = enableRigidity ? source.size() : 0;
            auto newRigidLabels = makeBuffer(rigidSize * sizeof(UInt));
            auto newRigidCounts = makeBuffer(rigidSize * sizeof(UInt));
            auto newRigidBoundaries = makeBuffer(rigidSize * sizeof(UInt));
            auto newRigidClusters = makeBuffer(rigidSize * sizeof(RigidCluster));
            auto newRigidRanges = makeBuffer(rigidSize * sizeof(IndexRange));
            auto newRigidMembers = makeBuffer(rigidSize * sizeof(UInt));
            auto newRigidTasks = makeBuffer(rigidSize * sizeof(UInt));
            auto newRigidIndirectArguments = makeBuffer(3 * sizeof(UInt));
            auto randomDestination = static_cast<RandomState*>(newRandomStates.contents);
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                randomDestination[i] = makeRandom(randomSeed, UInt64(i));
            }
            std::memset(newForceDecayFlags.contents, 0, source.size() * sizeof(UInt));
            auto newScanLevels = makeScanLevels(UInt(source.size()));
            if (!pairs.empty())
            {
                std::memcpy(newFrictionPairs.contents, pairs.data(), pairs.size() * sizeof(FrictionPair));
            }
            if (sourceProperties.empty())
            {
                std::fill_n(static_cast<ParticleProperties*>(newProperties.contents), source.size(), ParticleProperties{SOLID_PARTICLE, 0, 0, 0});
            }
            std::fill_n(static_cast<float*>(newDensities.contents), source.size(), 1.0f);
            if (sourceEnergies.empty())
            {
                std::fill_n(static_cast<ObjectEnergy*>(newObjectEnergies.contents), source.size(), ObjectEnergy{});
            }
            std::uint64_t newMaxObjectId = 0;
            auto objectEnergyDestination = static_cast<ObjectEnergy*>(newObjectEnergies.contents);
            auto radiationRandomDestination = static_cast<RandomState*>(newRadiationRandom.contents);
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                if (!sourceObjectIds.empty())
                {
                    objectEnergyDestination[i].id = sourceObjectIds[i];
                }
                else if (sourceEnergies.empty())
                {
                    objectEnergyDestination[i].id = std::uint64_t(i + 1);
                }
                auto id = objectEnergyDestination[i].id;
                newMaxObjectId = std::max(newMaxObjectId, id);
                if (!sourceProperties.empty() && sourceProperties[i].type == CELL_PARTICLE && !sourceCellStates.empty())
                {
                    objectEnergyDestination[i].flags = (objectEnergyDestination[i].flags & ~UInt(ENERGY_UNDER_CONSTRUCTION))
                        | (newCellData.at(i).state == BIOLOGY_UNDER_CONSTRUCTION ? UInt(ENERGY_UNDER_CONSTRUCTION) : 0u);
                }
                if (enableRadiation)
                {
                    radiationRandomDestination[i] = makeRandom(randomSeed ^ id ^ 0x9e3779b97f4a7c15ull, UInt64(i));
                }
            }
            if (!source.empty())
            {
                auto* destination = static_cast<Particle*>(newParticles.contents);
                for (std::size_t i = 0; i < source.size(); ++i)
                {
                    auto& position = destination[i].position;
                    position.x = std::fmod(position.x, parameters.worldSize.x);
                    position.y = std::fmod(position.y, parameters.worldSize.y);
                    if (position.x < 0)
                    {
                        position.x += parameters.worldSize.x;
                    }
                    if (position.y < 0)
                    {
                        position.y += parameters.worldSize.y;
                    }
                }
            }
            if (!ranges.empty())
            {
                std::memcpy(newIncomingRanges.contents, ranges.data(), ranges.size() * sizeof(IndexRange));
            }
            if (!incoming.empty())
            {
                std::memcpy(newIncomingConnections.contents, incoming.data(), incoming.size() * sizeof(IncomingConnection));
            }
            particles = newParticles;
            connections = newConnections;
            randomStates = newRandomStates;
            forceDecayFlags = newForceDecayFlags;
            fusionCandidates = newFusionCandidates;
            fusionCounters = newFusionCounters;
            addedConnections = newAddedConnections;
            connectionLocks = newConnectionLocks;
            frictionCompleted = newFrictionCompleted;
            frictionRemaining = newFrictionRemaining;
            rigidLabels = newRigidLabels;
            rigidCounts = newRigidCounts;
            rigidBoundaries = newRigidBoundaries;
            rigidClusters = newRigidClusters;
            rigidRanges = newRigidRanges;
            rigidMembers = newRigidMembers;
            rigidTasks = newRigidTasks;
            rigidIndirectArguments = newRigidIndirectArguments;
            hasRigidityResult = false;
            initialAccelerations = newInitialAccelerations;
            updatedAccelerations = newUpdatedAccelerations;
            gridEntries = newGridEntries;
            neighborCounts = newNeighborCounts;
            angularForces = newAngularForces;
            incomingRanges = newIncomingRanges;
            incomingConnections = newIncomingConnections;
            properties = newProperties;
            objectEnergies = newObjectEnergies;
            cellStates = newCellStates;
            creatureStates = newCreatureStates;
            futureCellStates = newFutureCellStates;
            cellEnergyFlowProposals = newCellEnergyFlowProposals;
            neuralNetworks = newNeuralNetworks;
            neuralNetworkIndices = newNeuralNetworkIndices;
            neuralNetworkCount = newNeuralNetworkCount;
            neuralNetworkCapacity = newNeuralNetworkCount;
            std::vector<UInt>().swap(freeNeuralNetworkIndices);
            birthNeuralNetworkIndices = nil;
            releasedNeuralNetworkIndices = nil;
            neuralStates = newNeuralStates;
            futureNeuralActivity = newFutureNeuralActivity;
            signalCells = newSignalCells;
            signalEntries = newSignalEntries;
            signalEntryCount = UInt(sourceSignalEntries.size());
            sensorCells = newSensorCells;
            freeSensorStateIndices.clear();
            releasedSensorStateIndices = nil;
            muscleCells = newMuscleCells;
            voidExecuted = newVoidExecuted;
            uploadedDetonators = newDetonators;
            uploadedReconnectors = newReconnectors;
            reconnectorTargets = newReconnectorTargets;
            detonatorActions = newDetonatorActions;
            cellFunctionGridHeads = newCellFunctionGridHeads;
            cellFunctionGridEntries = newCellFunctionGridEntries;
            objectRemovalFlags = newRemovalFlags;
            objectSurvivorFlags = newSurvivorFlags;
            compactedSensorFlags = newCompactedSensorFlags;
            removalParticles = newRemovalParticles;
            removalMetadata = newRemovalMetadata;
            removalRandomOutput = newRemovalRandomOutput;
            removalRandomStates = newRemovalRandomStates;
            emissionFlags = newEmissionFlags;
            emissionProposals = newEmissionProposals;
            emissionBudgetIndices = newEmissionBudgetIndices;
            sensorIndices = newSensorIndexBuffer;
            sensorRandomStates = newSensorRandomStates;
            sensorDetections = newSensorDetections;
            sensorDetectionCounts = newSensorDetectionCounts;
            sensorDetectionRanges = newSensorDetectionRanges;
            sensorDetectionCursors = newSensorDetectionCursors;
            sensorDetectionIndices = newSensorDetectionIndices;
            sensorDetectionScanLevels = std::move(newSensorDetectionScanLevels);
            sensorDensities = newSensorDensities;
            sensorTiles = newSensorTiles;
            sensorBlocks = newSensorBlocks;
            sensorHeads = newSensorHeads;
            sensorLinks = newSensorLinks;
            sensorGridCount = newSensorGridCount;
            sensorGridResetCount = UInt(std::max({densityCount, tileWordCount, blockCount}));
            sensorCount = UInt(newSensorIndices.size());
            sensorCapacity = UInt(newSensorCapacity);
            muscleCount = newMuscleCount;
            muscleOutputCapacity = muscleOutputSize;
            muscleResults = newMuscleResults;
            muscleRandomStates = newMuscleRandom;
            muscleCostParticles = newMuscleParticles;
            muscleCostMetadata = newMuscleMetadata;
            muscleCostRandomOutput = newMuscleRandomOutput;
            attackerCount = newAttackerCount;
            attackerOutputCapacity = attackerOutputSize;
            attackerEvents = newAttackerEvents;
            attackerResults = newAttackerResults;
            attackerRandomStates = newAttackerRandom;
            attackerCostParticles = newAttackerParticles;
            attackerCostMetadata = newAttackerMetadata;
            attackerCostRandomOutput = newAttackerRandomOutput;
            communicationSenders = newSenders;
            communicationReceivers = newReceivers;
            communicationRange = newCommunicationRange;
            injectorCount = newInjectorCount;
            injectorOutputCapacity = injectorOutputSize;
            geneNodeCounts = newGeneNodeCounts;
            constructorGenes = newConstructorGenes;
            constructorNodes = newConstructorNodes;
            genomeStates = newGenomeStates;
            genomeCount = UInt(sourceGenomeStates.size());
            genomeGenes = newGenomeGenes;
            genomeNodes = newGenomeNodes;
            genomeEntries = newGenomeEntries;
            genomeGeneCount = UInt(sourceGenomeGenes.size());
            genomeNodeCount = UInt(sourceGenomeNodes.size());
            genomeEntryCount = UInt(sourceGenomeEntries.size());
            constructorCompleted = newConstructorCompleted;
            constructorRemaining = newConstructorRemaining;
            constructorRequests = newConstructorRequests;
            constructorReadyIndices = nil;
            creatureCapacity = UInt(newCreatureData.size());
            injectorResults = newInjectorResults;
            injectorOwners = newInjectorOwners;
            injectorCloneFlags = newInjectorCloneFlags;
            injectorBirthFlags = newInjectorBirthFlags;
            injectorCostParticles = newInjectorCostParticles;
            injectorCostMetadata = newInjectorCostMetadata;
            injectorCostRandomOutput = newInjectorCostRandomOutput;
            injectorRandomStates = newInjectorRandomStates;
            creatureCount = UInt(newCreatureData.size());
            objectEnergyLocks = newObjectEnergyLocks;
            radiationRandomStates = newRadiationRandom;
            radiationLosses = newRadiationLosses;
            radiationParticles = newRadiationParticles;
            radiationMetadata = newRadiationMetadata;
            radiationRandomOutput = newRadiationRandomOutput;
            for (auto const& creature : newCreatureData)
            {
                newMaxObjectId = std::max({newMaxObjectId, creature.id, creature.genomeId});
            }
            for (auto const& genome : sourceGenomeStates)
            {
                newMaxObjectId = std::max(newMaxObjectId, genome.id);
            }
            UInt maxLineageId = 0;
            for (auto const& creature : newCreatureData)
            {
                maxLineageId = std::max(maxLineageId, creature.lineageId);
            }
            nextLineageId = maxLineageId + 1u;
            maxObjectId = newMaxObjectId;
            if (nextEntityId != 0 && nextEntityId <= maxObjectId)
            {
                nextEntityId = maxObjectId == std::numeric_limits<std::uint64_t>::max() ? 0 : maxObjectId + 1;
            }
            densities = newDensities;
            sphResults = newSphResults;
            boundaryForces = newBoundaryForces;
            frictionPairs = newFrictionPairs;
            frictionBatches = std::move(batches);
            deletionFlags = newDeletionFlags;
            removedConnections = newRemovedConnections;
            incomingCounts = newIncomingCounts;
            scanLevels = std::move(newScanLevels);
            liveConnectionCount = incomingCount;
            parameters.particleCount = UInt(source.size());
            objectCapacity = parameters.particleCount;
            objectCompactionScratch = nil;
            parameters.connectionCount = UInt(sourceConnections.size());
            parameters.fusionCandidateCapacity = candidateCapacity;
            graphUpdateStats = {};
            profileEmissionScratch();
        }

        void uploadEnergies(std::span<EnergyParticle const> source, std::span<std::uint64_t const> ids, std::optional<std::uint64_t> firstId = {})
        {
            if (source.size() >= INVALID_INDEX)
            {
                throw std::length_error("Too many Metal energy particles");
            }
            if (!ids.empty() && ids.size() != source.size())
            {
                throw std::invalid_argument("Metal energy ID count must match the particle count");
            }
            std::unordered_set<std::uint64_t> uniqueIds;
            std::vector<EnergyMetadata> metadata;
            std::vector<RandomState> random;
            std::uint64_t maxId = maxObjectId;
            metadata.reserve(source.size());
            for (std::size_t i = 0; i < source.size(); ++i)
            {
                auto const& particle = source[i];
                auto id = ids.empty() ? std::uint64_t(i + 1) : ids[i];
                if (!isFinite(particle.position) || !isFinite(particle.velocity) || !std::isfinite(particle.energy) || particle.energy < 0
                    || particle.color >= COLOR_COUNT || !uniqueIds.insert(id).second)
                {
                    throw std::invalid_argument("Invalid or duplicate Metal energy particle");
                }
                metadata.push_back({id, INVALID_INDEX, 1});
                random.push_back(makeRandom(randomSeed ^ id, id));
                maxId = std::max(maxId, id);
            }
            auto newNextId = firstId.value_or(maxId == std::numeric_limits<std::uint64_t>::max() ? 0 : maxId + 1);
            if (newNextId != 0 && newNextId <= maxId)
            {
                throw std::invalid_argument("New Metal entity IDs must exceed every uploaded energy ID");
            }
            auto capacity = enableEnergyMerging || enableEnergyAbsorption || enableEnergySplitting || enableRadiation || enableEnergyTransformation
                    || hasAttackers() || hasInjectors() || hasMuscles() || enableInstantCellRemoval || sourceBirthCapacity != 0
                ? source.size()
                : 0;
            if (enableEnergySplitting)
            {
                if (capacity >= INVALID_INDEX / 2)
                {
                    throw std::length_error("Metal energy splitting exceeds the index limit");
                }
                capacity *= 2;
            }
            if (capacity >= INVALID_INDEX)
            {
                throw std::length_error("Metal energy births exceed the index limit");
            }
            auto newParticles = makeBuffer(std::max(capacity, source.size()) * sizeof(EnergyParticle));
            auto newMetadata = makeBuffer(std::max(capacity, source.size()) * sizeof(EnergyMetadata));
            auto newOutput = makeBuffer(capacity * sizeof(EnergyParticle));
            auto newMetadataOutput = makeBuffer(capacity * sizeof(EnergyMetadata));
            auto newLocks = makeBuffer(capacity * sizeof(UInt));
            auto newCounts = makeBuffer(capacity * sizeof(UInt));
            auto newMergeSuppression = makeBuffer(capacity * sizeof(UInt));
            auto newLiveCount = makeBuffer(sizeof(UInt));
            auto newRandomStates = makeBuffer(std::max(capacity, source.size()) * sizeof(RandomState));
            auto newRandomOutput = makeBuffer(capacity * sizeof(RandomState));
            auto newSplitFlags = makeBuffer(capacity * sizeof(UInt));
            auto newSplitDirections = makeBuffer(enableEnergySplitting ? capacity * sizeof(Float2) : 0);
            auto newChildren = makeBuffer(enableEnergySplitting ? capacity * sizeof(EnergyParticle) : 0);
            auto newChildMetadata = makeBuffer(enableEnergySplitting ? capacity * sizeof(EnergyMetadata) : 0);
            auto newChildRandom = makeBuffer(enableEnergySplitting ? capacity * sizeof(RandomState) : 0);
            auto newSplitResult = makeBuffer(2 * sizeof(UInt));
            auto newTransformationFlags = makeBuffer(enableEnergyTransformation ? capacity * sizeof(UInt) : 0);
            auto newScanLevels = makeScanLevels(UInt(source.size()));
            if (!source.empty())
            {
                std::memcpy(newParticles.contents, source.data(), source.size_bytes());
                std::memcpy(newMetadata.contents, metadata.data(), metadata.size() * sizeof(EnergyMetadata));
                std::memcpy(newRandomStates.contents, random.data(), random.size() * sizeof(RandomState));
            }
            energyParticles = newParticles;
            energyMetadata = newMetadata;
            energyOutput = newOutput;
            energyMetadataOutput = newMetadataOutput;
            energyLocks = newLocks;
            energyCounts = newCounts;
            mergeSuppressedAbsorption = newMergeSuppression;
            energyLiveCount = newLiveCount;
            energyScanLevels = std::move(newScanLevels);
            energyRandomStates = newRandomStates;
            energyRandomOutput = newRandomOutput;
            energySplitFlags = newSplitFlags;
            energySplitDirections = newSplitDirections;
            energyChildren = newChildren;
            energyChildMetadata = newChildMetadata;
            energyChildRandomStates = newChildRandom;
            energySplitResult = newSplitResult;
            transformationFlags = newTransformationFlags;
            energyCount = UInt(source.size());
            energyCapacity = UInt(capacity);
            nextEntityId = newNextId;
        }

        void reserveCreatureCapacity()
        {
            if ((!hasInjectors() && !enableOffspringConstruction) || (!forceCellFunctionExecution && timestep % CELL_FUNCTION_INTERVAL != 0))
            {
                return;
            }
            auto required = std::uint64_t(creatureCount) + injectorCount + (enableOffspringConstruction ? parameters.particleCount : 0u);
            if (required >= INVALID_INDEX || injectorCount > (INVALID_INDEX - 1u) / 2u)
            {
                throw std::length_error("Metal births exceed the creature or allocation index range");
            }
            if (required <= creatureCapacity)
            {
                return;
            }
            auto capacity = UInt(std::min(std::uint64_t(INVALID_INDEX - 1u), std::max(required, std::uint64_t(creatureCapacity) * 2u)));
            auto newCreatures = makeBuffer(std::size_t(capacity) * sizeof(CreatureStateData));
            auto newRanges = makeBuffer(std::size_t(capacity) * sizeof(IndexRange));
            auto newCounts = makeBuffer(std::size_t(capacity) * sizeof(UInt));
            auto newCursors = makeBuffer(std::size_t(capacity) * sizeof(UInt));
            auto commands = makeCommandBuffer();
            auto blit = [commands blitCommandEncoder];
            if (blit == nil)
            {
                throw std::runtime_error("Could not create the Metal creature growth encoder");
            }
            [blit fillBuffer:newRanges range:NSMakeRange(0, newRanges.length) value:0];
            if (creatureCount != 0)
            {
                [blit copyFromBuffer:creatureStates
                         sourceOffset:0
                             toBuffer:newCreatures
                    destinationOffset:0
                                 size:std::size_t(creatureCount) * sizeof(CreatureStateData)];
                [blit copyFromBuffer:sensorDetectionRanges
                         sourceOffset:0
                             toBuffer:newRanges
                    destinationOffset:0
                                 size:std::size_t(creatureCount) * sizeof(IndexRange)];
            }
            [blit endEncoding];
            complete(commands);
            creatureStates = newCreatures;
            sensorDetectionRanges = newRanges;
            sensorDetectionCounts = newCounts;
            sensorDetectionCursors = newCursors;
            creatureCapacity = capacity;
        }

        bool usesConnectionSlots() const { return enableFusion || enableInstantCellRemoval || enableReconnectors || enableSameCreatureConstruction; }

        bool hasInjectors() const { return enableInjectors && (injectorCount != 0 || enableSameCreatureConstruction); }

        bool hasAttackers() const { return enableAttackers && (attackerCount != 0 || enableSameCreatureConstruction); }

        bool hasMuscles() const { return enableMuscles && (muscleCount != 0 || enableSameCreatureConstruction); }

        bool usesEnergyCompaction() const
        {
            return enableEnergyMerging || enableEnergyAbsorption || enableEnergySplitting || enableRadiation || hasAttackers() || hasInjectors()
                || hasMuscles() || enableInstantCellRemoval || enableEnergyTransformation || sourceBirthCapacity != 0;
        }

        std::uint64_t maximumEnergyPopulation() const
        {
            auto objectLimit = std::uint64_t(parameters.particleCount) * (enableSameCreatureConstruction ? 2u : 1u);
            return std::uint64_t(energyCount) * (enableEnergySplitting ? 2 : 1) + (enableRadiation ? objectLimit : 0) + sourceBirthCapacity
                + (hasAttackers() ? objectLimit : 0) + (hasInjectors() ? objectLimit : 0) + (hasMuscles() ? objectLimit : 0)
                + (enableInstantCellRemoval ? objectLimit : 0);
        }

        void reserveEnergyCapacity(std::uint64_t required)
        {
            if (required >= INVALID_INDEX)
            {
                throw std::length_error("Metal energy splitting exceeds the index limit");
            }
            if (required <= energyCapacity)
            {
                return;
            }
            constexpr std::uint64_t MAX_GROWTH_SPARE = 65536;
            constexpr std::size_t REPLACEMENT_BATCH_BYTES = 64 * 1024 * 1024;
            auto spare = std::max(std::uint64_t(1), std::min(std::uint64_t(energyCapacity) / 4, MAX_GROWTH_SPARE));
            auto capacity = UInt(std::min(std::uint64_t(INVALID_INDEX - 1), std::max(required, std::uint64_t(energyCapacity) + spare)));
            struct BufferGrowth
            {
                id<MTLBuffer> __strong* target;
                std::size_t bytes;
                std::size_t copied;
            };
            std::vector<BufferGrowth> growths;
            auto grow = [&](id<MTLBuffer> __strong& buffer, std::size_t stride, UInt copied = 0)
            {
                auto bytes = std::max(std::size_t(capacity) * stride, sizeof(NeuralNetworkData));
                if (bytes > buffer.length)
                {
                    growths.push_back({&buffer, bytes, std::size_t(copied) * stride});
                }
            };
            grow(energyParticles, sizeof(EnergyParticle), energyCount);
            grow(energyMetadata, sizeof(EnergyMetadata), energyCount);
            grow(energyRandomStates, sizeof(RandomState), energyCount);
            grow(energyOutput, sizeof(EnergyParticle));
            grow(energyMetadataOutput, sizeof(EnergyMetadata));
            grow(energyRandomOutput, sizeof(RandomState));
            grow(energyChildren, enableEnergySplitting ? sizeof(EnergyParticle) : 0, enableEnergySplitting ? energyCount : 0);
            grow(energyChildMetadata, enableEnergySplitting ? sizeof(EnergyMetadata) : 0, enableEnergySplitting ? energyCount : 0);
            grow(energyChildRandomStates, enableEnergySplitting ? sizeof(RandomState) : 0, enableEnergySplitting ? energyCount : 0);
            grow(energyCounts, sizeof(UInt));
            grow(energyLocks, sizeof(UInt));
            grow(mergeSuppressedAbsorption, sizeof(UInt));
            grow(energySplitFlags, sizeof(UInt), enableEnergySplitting ? energyCount : 0);
            grow(energySplitDirections, enableEnergySplitting ? sizeof(Float2) : 0);
            grow(transformationFlags, enableEnergyTransformation ? sizeof(UInt) : 0);
            if (profileSteps)
            {
                std::uint64_t addedBytes = 0;
                std::size_t largest = 0;
                for (auto const& growth : growths)
                {
                    addedBytes += growth.bytes - (*growth.target).length;
                    largest = std::max(largest, growth.bytes);
                }
                std::clog << "metal_energy_growth_profile timestep=" << timestep << " old_capacity=" << energyCapacity << " required=" << required
                          << " new_capacity=" << capacity << " buffers=" << growths.size() << " added_mib=" << double(addedBytes) / (1024 * 1024)
                          << " largest_replacement_mib=" << double(largest) / (1024 * 1024) << std::endl;
            }
            std::size_t next = 0;
            while (next < growths.size())
            {
                @autoreleasepool
                {
                    struct BufferReplacement
                    {
                        id<MTLBuffer> __strong* target;
                        id<MTLBuffer> replacement;
                    };
                    std::vector<BufferReplacement> replacements;
                    id<MTLCommandBuffer> commands = nil;
                    id<MTLBlitCommandEncoder> blit = nil;
                    std::size_t batchBytes = 0;
                    do
                    {
                        auto const& growth = growths.at(next);
                        auto replacement = makeBuffer(growth.bytes);
                        if (growth.copied != 0)
                        {
                            if (commands == nil)
                            {
                                commands = makeCommandBuffer();
                                blit = [commands blitCommandEncoder];
                                if (blit == nil)
                                {
                                    throw std::runtime_error("Could not create a Metal energy growth encoder");
                                }
                            }
                            [blit copyFromBuffer:*growth.target sourceOffset:0 toBuffer:replacement destinationOffset:0 size:growth.copied];
                        }
                        replacements.push_back({growth.target, replacement});
                        batchBytes += growth.bytes;
                        ++next;
                    } while (next < growths.size() && growths.at(next).bytes <= REPLACEMENT_BATCH_BYTES
                             && batchBytes <= REPLACEMENT_BATCH_BYTES - growths.at(next).bytes);
                    if (commands != nil)
                    {
                        [blit endEncoding];
                        complete(commands);
                    }
                    for (auto const& replacement : replacements)
                    {
                        *replacement.target = replacement.replacement;
                    }
                }
            }
            energyCapacity = capacity;
        }

        void reserveObjectCapacity(UInt additional)
        {
            auto required = std::uint64_t(parameters.particleCount) + additional;
            if (required <= objectCapacity)
            {
                return;
            }
            auto limit = usesConnectionSlots() ? std::uint64_t((INVALID_INDEX - 1) / CONNECTION_LIMIT) : std::uint64_t(INVALID_INDEX - 1);
            if (required > limit)
            {
                throw std::length_error("Metal object growth exceeds the index limit");
            }
            constexpr std::uint64_t MAX_GROWTH_SPARE = 65536;
            constexpr std::size_t REPLACEMENT_BATCH_BYTES = 64 * 1024 * 1024;
            auto spare = std::max(std::uint64_t(1), std::min(std::uint64_t(objectCapacity) / 4, MAX_GROWTH_SPARE));
            auto capacity = UInt(std::min(limit, std::max(required, std::uint64_t(objectCapacity) + spare)));
            struct BufferGrowth
            {
                id<MTLBuffer> __strong* target;
                std::size_t bytes;
            };
            std::vector<BufferGrowth> growths;
            auto grow = [&](id<MTLBuffer> __strong& buffer, std::size_t size)
            {
                auto bytes = std::max(size, sizeof(NeuralNetworkData));
                if (bytes > buffer.length)
                {
                    growths.push_back({&buffer, bytes});
                }
            };
            auto count = std::size_t(capacity);
            if (usesEmissionScratch())
            {
                grow(emissionFlags, count * sizeof(UInt));
                grow(emissionProposals, count * sizeof(EnergyParticle));
                if (enableBackflow)
                {
                    grow(emissionBudgetIndices, count * sizeof(UInt));
                }
            }
            grow(particles, count * sizeof(Particle));
            grow(properties, count * sizeof(ParticleProperties));
            grow(objectEnergies, count * sizeof(ObjectEnergy));
            grow(cellStates, count * sizeof(CellStateData));
            if (enableConstructorPreparation)
            {
                grow(constructorCompleted, count * sizeof(UInt));
            }
            grow(neuralNetworkIndices, count * sizeof(UInt));
            grow(neuralStates, count * sizeof(NeuralStateData));
            grow(signalCells, count * sizeof(SignalCellData));
            grow(attackerResults, count * sizeof(AttackerResult));
            if (hasAttackers())
            {
                grow(attackerEvents, count * sizeof(UInt));
                grow(attackerRandomStates, count * sizeof(RandomState));
            }
            grow(muscleResults, count * sizeof(MuscleResult));
            if (hasMuscles())
            {
                grow(muscleRandomStates, count * sizeof(RandomState));
            }
            grow(injectorResults, count * sizeof(InjectorResult));
            if (hasInjectors())
            {
                grow(injectorOwners, count * sizeof(UInt));
                grow(injectorCloneFlags, count * sizeof(UInt));
                grow(injectorBirthFlags, count * sizeof(UInt));
                grow(injectorRandomStates, count * sizeof(RandomState));
            }
            grow(muscleCells, count * sizeof(MuscleCellData));
            if (enableVoids)
            {
                grow(voidExecuted, count * sizeof(UInt));
            }
            if (enableInstantCellRemoval)
            {
                grow(objectRemovalFlags, count * sizeof(UInt));
                grow(objectSurvivorFlags, count * sizeof(UInt));
                grow(compactedSensorFlags, count * sizeof(UInt));
                grow(removalRandomStates, count * sizeof(RandomState));
                grow(removalParticles, count * sizeof(EnergyParticle));
                grow(removalMetadata, count * sizeof(EnergyMetadata));
                grow(removalRandomOutput, count * sizeof(RandomState));
            }
            if (enableSensors)
            {
                if (sensorCount != 0 || enableSameCreatureConstruction || hasAttackers() || hasInjectors())
                {
                    grow(sensorLinks, count * sizeof(UInt));
                }
            }
            else if (hasAttackers() || hasInjectors())
            {
                grow(sensorLinks, count * sizeof(UInt));
            }
            if (enableNeuralSignals)
            {
                grow(futureNeuralActivity, count * sizeof(NeuralActivityData));
            }
            if (enableCellEnergyFlow)
            {
                grow(cellEnergyFlowProposals, count * sizeof(EnergyFlowProposal));
            }
            if (enableCellStates)
            {
                grow(futureCellStates, count * sizeof(FutureCellState));
            }
            grow(initialAccelerations, count * sizeof(Float2));
            grow(updatedAccelerations, count * sizeof(Float2));
            grow(gridEntries, count * sizeof(GridEntry));
            if (enableDetonators && uploadedDetonators)
            {
                grow(detonatorActions, count * sizeof(DetonatorAction));
            }
            if (usesCellFunctionGrid())
            {
                grow(cellFunctionGridEntries, count * sizeof(GridEntry));
            }
            if (enableReconnectors && uploadedReconnectors)
            {
                grow(reconnectorTargets, count * sizeof(UInt));
            }
            grow(neighborCounts, count * sizeof(UInt));
            grow(incomingRanges, count * sizeof(IndexRange));
            grow(incomingCounts, count * sizeof(UInt));
            grow(randomStates, count * sizeof(RandomState));
            grow(forceDecayFlags, count * sizeof(UInt));
            grow(densities, count * sizeof(float));
            grow(sphResults, count * sizeof(SphResult));
            grow(boundaryForces, count * sizeof(Float2));
            if (enableEnergyAbsorption)
            {
                grow(objectEnergyLocks, count * sizeof(UInt));
            }
            if (enableRadiation)
            {
                grow(radiationRandomStates, count * sizeof(RandomState));
                grow(radiationLosses, count * sizeof(Float2));
                grow(radiationParticles, count * sizeof(EnergyParticle));
                grow(radiationMetadata, count * sizeof(EnergyMetadata));
                grow(radiationRandomOutput, count * sizeof(RandomState));
            }
            if (usesConnectionSlots())
            {
                auto connectionCapacity = count * CONNECTION_LIMIT;
                grow(connections, connectionCapacity * sizeof(Connection));
                grow(angularForces, connectionCapacity * sizeof(AngularForces));
                grow(incomingConnections, connectionCapacity * sizeof(IncomingConnection));
                grow(deletionFlags, connectionCapacity * sizeof(UInt));
                grow(frictionCompleted, connectionCapacity * sizeof(UInt));
                grow(connectionLocks, count * sizeof(UInt));
                if (enableFusion)
                {
                    grow(fusionCandidates, std::size_t(1000 + capacity / 2) * sizeof(FusionCandidate));
                }
            }
            if (enableRigidity)
            {
                grow(rigidLabels, count * sizeof(UInt));
                grow(rigidCounts, count * sizeof(UInt));
                grow(rigidBoundaries, count * sizeof(UInt));
                grow(rigidClusters, count * sizeof(RigidCluster));
                grow(rigidRanges, count * sizeof(IndexRange));
                grow(rigidMembers, count * sizeof(UInt));
                grow(rigidTasks, count * sizeof(UInt));
            }
            if (profileSteps)
            {
                std::uint64_t addedBytes = 0;
                std::size_t largest = 0;
                for (auto const& growth : growths)
                {
                    addedBytes += growth.bytes - (*growth.target).length;
                    largest = std::max(largest, growth.bytes);
                }
                std::clog << "metal_object_growth_profile timestep=" << timestep << " old_capacity=" << objectCapacity << " new_capacity=" << capacity
                          << " buffers=" << growths.size() << " added_mib=" << double(addedBytes) / (1024 * 1024)
                          << " largest_replacement_mib=" << double(largest) / (1024 * 1024) << std::endl;
            }
            std::size_t next = 0;
            while (next < growths.size())
            {
                @autoreleasepool
                {
                    struct BufferReplacement
                    {
                        id<MTLBuffer> __strong* target;
                        id<MTLBuffer> replacement;
                    };
                    std::vector<BufferReplacement> replacements;
                    auto commands = makeCommandBuffer();
                    auto blit = [commands blitCommandEncoder];
                    if (blit == nil)
                    {
                        throw std::runtime_error("Could not create a Metal object growth encoder");
                    }
                    std::size_t batchBytes = 0;
                    do
                    {
                        auto const& growth = growths.at(next);
                        auto old = *growth.target;
                        auto replacement = makeBuffer(growth.bytes);
                        auto copied = std::min(old.length, replacement.length);
                        if (copied < replacement.length)
                        {
                            [blit fillBuffer:replacement range:NSMakeRange(copied, replacement.length - copied) value:0];
                        }
                        [blit copyFromBuffer:old sourceOffset:0 toBuffer:replacement destinationOffset:0 size:copied];
                        replacements.push_back({growth.target, replacement});
                        batchBytes += growth.bytes;
                        ++next;
                    } while (next < growths.size() && growths.at(next).bytes <= REPLACEMENT_BATCH_BYTES
                             && batchBytes <= REPLACEMENT_BATCH_BYTES - growths.at(next).bytes);
                    [blit endEncoding];
                    complete(commands);
                    for (auto const& replacement : replacements)
                    {
                        *replacement.target = replacement.replacement;
                    }
                }
            }
            reserveSensorStateStorage(capacity, 0);
            objectCapacity = capacity;
            profileEmissionScratch();
        }

        struct CompactPlane
        {
            id<MTLBuffer> __strong* buffer;
            std::size_t stride;
        };

        void reserveCompactCapacity(std::uint64_t required, UInt& currentCapacity, std::uint64_t limit, std::initializer_list<CompactPlane> planes)
        {
            if (required <= currentCapacity)
            {
                return;
            }
            if (required > limit)
            {
                throw std::length_error("Metal compact function storage exceeds the index limit");
            }
            auto available = limit;
            for (auto const& plane : planes)
            {
                available = std::min(available, std::uint64_t((*plane.buffer).length / plane.stride));
            }
            if (required <= available)
            {
                currentCapacity = UInt(available);
                return;
            }
            constexpr std::uint64_t MAX_GROWTH_SPARE = 65536;
            auto spare = std::max(std::uint64_t(1), std::min(std::uint64_t(currentCapacity) / 4, MAX_GROWTH_SPARE));
            auto capacity = UInt(std::min(limit, std::max(required, std::uint64_t(currentCapacity) + spare)));
            struct Replacement
            {
                id<MTLBuffer> __strong* target;
                id<MTLBuffer> buffer;
            };
            std::vector<Replacement> replacements;
            auto commands = makeCommandBuffer();
            auto blit = [commands blitCommandEncoder];
            if (blit == nil)
            {
                throw std::runtime_error("Could not create a Metal compact function growth encoder");
            }
            for (auto const& plane : planes)
            {
                auto source = *plane.buffer;
                auto replacement = makeBuffer(std::size_t(capacity) * plane.stride);
                [blit fillBuffer:replacement range:NSMakeRange(0, replacement.length) value:0];
                if (currentCapacity != 0)
                {
                    [blit copyFromBuffer:source sourceOffset:0 toBuffer:replacement destinationOffset:0
                                   size:std::size_t(currentCapacity) * plane.stride];
                }
                replacements.push_back({plane.buffer, replacement});
            }
            [blit endEncoding];
            complete(commands);
            for (auto const& replacement : replacements)
            {
                *replacement.target = replacement.buffer;
            }
            currentCapacity = capacity;
        }

        void reserveFunctionCapacity(UInt additional)
        {
            reserveCompactCapacity(std::uint64_t(sensorCount) + additional, sensorCapacity,
                std::min(std::uint64_t(objectCapacity), std::uint64_t((INVALID_INDEX - 1u) / SENSOR_TAG_LIMIT)),
                {{&sensorIndices, sizeof(UInt)}, {&sensorDetections, SENSOR_TAG_LIMIT * sizeof(SensorDetectionData)},
                 {&sensorDetectionIndices, SENSOR_TAG_LIMIT * sizeof(UInt)}});
            if (enableAttackers)
            {
                reserveCompactCapacity(std::uint64_t(attackerCount) + additional, attackerOutputCapacity, objectCapacity,
                    {{&attackerCostParticles, sizeof(EnergyParticle)}, {&attackerCostMetadata, sizeof(EnergyMetadata)},
                     {&attackerCostRandomOutput, sizeof(RandomState)}});
            }
            if (enableMuscles)
            {
                reserveCompactCapacity(std::uint64_t(muscleCount) + additional, muscleOutputCapacity, objectCapacity,
                    {{&muscleCostParticles, sizeof(EnergyParticle)}, {&muscleCostMetadata, sizeof(EnergyMetadata)},
                     {&muscleCostRandomOutput, sizeof(RandomState)}});
            }
            if (enableInjectors)
            {
                reserveCompactCapacity(std::uint64_t(injectorCount) + additional, injectorOutputCapacity, objectCapacity,
                    {{&injectorCostParticles, sizeof(EnergyParticle)}, {&injectorCostMetadata, sizeof(EnergyMetadata)},
                     {&injectorCostRandomOutput, sizeof(RandomState)}});
            }
        }

        std::size_t genomeReservationBytes(std::uint64_t count, std::size_t stride) const
        {
            if (count >= INVALID_INDEX)
            {
                throw std::length_error("Metal genome capacity exceeds the index limit");
            }
            auto capacity = count;
            if (enableGenomeMutation && count != 0 && configuration.genomeGrowthReserveBytes != 0)
            {
                auto budget = std::min(std::uint64_t(configuration.genomeGrowthReserveBytes), std::uint64_t(32) * 1024 * 1024);
                auto spare = std::min(std::max(count / 8, std::uint64_t(32)), budget / stride);
                capacity += std::min(spare, std::uint64_t(INVALID_INDEX - 1) - count);
            }
            return std::max(stride, std::size_t(capacity) * stride);
        }

        PhysicsSettings editValidationSettings() const
        {
            auto settings = configuration;
            auto extent = UInt(std::ceil(std::max({128.0f, configuration.neighborRadius * 4, configuration.smoothingLength})));
            settings.worldWidth = extent;
            settings.worldHeight = extent;
            settings.layers.clear();
            settings.sources.clear();
            settings.genomeGrowthReserveBytes = 0;
            return settings;
        }

        static UInt addEditCount(UInt count, std::uint64_t additional)
        {
            if (additional >= INVALID_INDEX || count >= INVALID_INDEX - additional)
            {
                throw std::length_error("Metal edit exceeds the storage index limit");
            }
            return count + UInt(additional);
        }

        void growEditBuffer(id<MTLBuffer> __strong& buffer, std::size_t bytes, std::size_t copied)
        {
            if (bytes <= buffer.length)
            {
                return;
            }
            auto replacement = makeBuffer(bytes);
            std::memset(replacement.contents, 0, replacement.length);
            if (copied != 0)
            {
                if (copied > buffer.length || copied > bytes)
                {
                    throw std::logic_error("Metal edit growth exceeds its source buffer");
                }
                std::memcpy(replacement.contents, buffer.contents, copied);
            }
            buffer = replacement;
        }

        template <typename T>
        void growEditPlane(id<MTLBuffer> __strong& buffer, UInt previous, UInt required)
        {
            growEditBuffer(buffer, std::size_t(required) * sizeof(T), std::size_t(previous) * sizeof(T));
        }

        struct EditOffsets
        {
            UInt creatures;
            UInt genomes;
            UInt genes;
            UInt nodes;
            UInt genomeEntries;
            UInt entries;
        };

        EditOffsets reserveEditMetadata(Impl const& added)
        {
            EditOffsets offsets{creatureCount, genomeCount, genomeGeneCount, genomeNodeCount, genomeEntryCount, signalEntryCount};
            auto creatures = addEditCount(creatureCount, added.creatureCount);
            auto genomes = addEditCount(genomeCount, added.genomeCount);
            auto genes = addEditCount(genomeGeneCount, added.genomeGeneCount);
            auto nodes = addEditCount(genomeNodeCount, added.genomeNodeCount);
            auto entries = addEditCount(genomeEntryCount, added.genomeEntryCount);
            auto signals = addEditCount(signalEntryCount, added.signalEntryCount);
            growEditPlane<CreatureStateData>(creatureStates, creatureCount, creatures);
            if (creatures > creatureCapacity)
            {
                growEditPlane<IndexRange>(sensorDetectionRanges, creatureCount, creatures);
                growEditPlane<UInt>(sensorDetectionCounts, creatureCount, creatures);
                growEditPlane<UInt>(sensorDetectionCursors, creatureCount, creatures);
                creatureCapacity = creatures;
            }
            growEditPlane<GenomeStateData>(genomeStates, genomeCount, genomes);
            growEditPlane<ConstructorGeneData>(constructorGenes, genomeGeneCount, genes);
            growEditPlane<UInt>(geneNodeCounts, genomeGeneCount, genes);
            growEditPlane<GenomeGeneData>(genomeGenes, genomeGeneCount, genes);
            growEditPlane<ConstructorNodeData>(constructorNodes, genomeNodeCount, nodes);
            growEditPlane<GenomeNodeTemplate>(genomeNodes, genomeNodeCount, nodes);
            growEditPlane<SignalEntryData>(genomeEntries, genomeEntryCount, entries);
            growEditPlane<SignalEntryData>(signalEntries, signalEntryCount, signals);
            return offsets;
        }

        template <typename T>
        static void copyEditPlane(id<MTLBuffer> target, UInt offset, id<MTLBuffer> source, UInt count)
        {
            if (count != 0)
            {
                std::memcpy(static_cast<T*>(target.contents) + offset, source.contents, std::size_t(count) * sizeof(T));
            }
        }

        void appendEditMetadata(Impl const& added, EditOffsets offsets)
        {
            copyEditPlane<CreatureStateData>(creatureStates, offsets.creatures, added.creatureStates, added.creatureCount);
            copyEditPlane<GenomeStateData>(genomeStates, offsets.genomes, added.genomeStates, added.genomeCount);
            copyEditPlane<ConstructorGeneData>(constructorGenes, offsets.genes, added.constructorGenes, added.genomeGeneCount);
            copyEditPlane<UInt>(geneNodeCounts, offsets.genes, added.geneNodeCounts, added.genomeGeneCount);
            copyEditPlane<GenomeGeneData>(genomeGenes, offsets.genes, added.genomeGenes, added.genomeGeneCount);
            copyEditPlane<ConstructorNodeData>(constructorNodes, offsets.nodes, added.constructorNodes, added.genomeNodeCount);
            copyEditPlane<GenomeNodeTemplate>(genomeNodes, offsets.nodes, added.genomeNodes, added.genomeNodeCount);
            copyEditPlane<SignalEntryData>(genomeEntries, offsets.genomeEntries, added.genomeEntries, added.genomeEntryCount);
            copyEditPlane<SignalEntryData>(signalEntries, offsets.entries, added.signalEntries, added.signalEntryCount);
            auto creatures = static_cast<CreatureStateData*>(creatureStates.contents);
            for (UInt i = 0; i < added.creatureCount; ++i)
            {
                auto& creature = creatures[offsets.creatures + i];
                creature.geneStart += offsets.genes;
                nextLineageId = std::max(nextLineageId, creature.lineageId + 1);
            }
            auto genomes = static_cast<GenomeStateData*>(genomeStates.contents);
            for (UInt i = 0; i < added.genomeCount; ++i)
            {
                auto& genome = genomes[offsets.genomes + i];
                genome.geneStart += offsets.genes;
                genome.nodeStart += offsets.nodes;
                genome.entryStart += offsets.genomeEntries;
            }
            auto constructors = static_cast<ConstructorGeneData*>(constructorGenes.contents);
            auto genes = static_cast<GenomeGeneData*>(genomeGenes.contents);
            for (UInt i = 0; i < added.genomeGeneCount; ++i)
            {
                constructors[offsets.genes + i].nodeStart += offsets.nodes;
                genes[offsets.genes + i].genomeStart += offsets.genes;
            }
            auto nodes = static_cast<GenomeNodeTemplate*>(genomeNodes.contents);
            for (UInt i = 0; i < added.genomeNodeCount; ++i)
            {
                nodes[offsets.nodes + i].signal.entryStart += offsets.genomeEntries;
            }
            creatureCount += added.creatureCount;
            genomeCount += added.genomeCount;
            genomeGeneCount += added.genomeGeneCount;
            genomeNodeCount += added.genomeNodeCount;
            genomeEntryCount += added.genomeEntryCount;
            signalEntryCount += added.signalEntryCount;
            if (added.nextEntityId == 0)
            {
                nextEntityId = 0;
            }
            else if (nextEntityId != 0)
            {
                nextEntityId = std::max(nextEntityId, added.nextEntityId);
            }
            maxObjectId = std::max(maxObjectId, added.maxObjectId);
        }

        void reserveEditedRoles(UInt sensors, UInt attackers, UInt injectors, UInt muscles)
        {
            reserveCompactCapacity(sensors, sensorCapacity, (INVALID_INDEX - 1u) / SENSOR_TAG_LIMIT,
                {{&sensorIndices, sizeof(UInt)}, {&sensorDetections, SENSOR_TAG_LIMIT * sizeof(SensorDetectionData)},
                 {&sensorDetectionIndices, SENSOR_TAG_LIMIT * sizeof(UInt)}});
            if (enableAttackers)
            {
                reserveCompactCapacity(attackers, attackerOutputCapacity, objectCapacity,
                    {{&attackerCostParticles, sizeof(EnergyParticle)}, {&attackerCostMetadata, sizeof(EnergyMetadata)},
                     {&attackerCostRandomOutput, sizeof(RandomState)}});
            }
            if (enableInjectors)
            {
                reserveCompactCapacity(injectors, injectorOutputCapacity, objectCapacity,
                    {{&injectorCostParticles, sizeof(EnergyParticle)}, {&injectorCostMetadata, sizeof(EnergyMetadata)},
                     {&injectorCostRandomOutput, sizeof(RandomState)}});
            }
            if (enableMuscles)
            {
                reserveCompactCapacity(muscles, muscleOutputCapacity, objectCapacity,
                    {{&muscleCostParticles, sizeof(EnergyParticle)}, {&muscleCostMetadata, sizeof(EnergyMetadata)},
                     {&muscleCostRandomOutput, sizeof(RandomState)}});
            }
        }

        bool importingScene = false;
        ImportSizes importSizes;

        std::vector<UInt> editedSensorOrder() const
        {
            auto indices = static_cast<UInt const*>(sensorIndices.contents);
            return {indices, indices + sensorCount};
        }

        void refreshEditedParticipants(std::span<UInt const> previous = {}, bool preserve = false, UInt resetSensor = INVALID_INDEX)
        {
            auto count = parameters.particleCount;
            auto types = static_cast<ParticleProperties const*>(properties.contents);
            auto signals = static_cast<SignalCellData const*>(signalCells.contents);
            UInt sensors = 0, attackers = 0, injectors = 0, muscles = 0, senders = 0, receivers = 0, range = 0;
            for (UInt i = 0; i < count; ++i)
            {
                if (types[i].type != CELL_PARTICLE)
                {
                    continue;
                }
                auto const& signal = signals[i];
                sensors += signal.type == SIGNAL_SENSOR_CELL;
                attackers += signal.type == SIGNAL_ATTACKER_CELL;
                injectors += signal.type == SIGNAL_INJECTOR_CELL;
                muscles += signal.type == SIGNAL_MUSCLE_CELL;
                if (signal.type == SIGNAL_COMMUNICATOR_CELL)
                {
                    senders += signal.mode == COMMUNICATOR_SENDER;
                    receivers += signal.mode != COMMUNICATOR_SENDER;
                    range = std::max(range, signal.senderRange);
                }
            }
            reserveEditedRoles(sensors, attackers, injectors, muscles);
            std::vector<UInt> next;
            next.reserve(sensors);
            for (UInt i = 0; i < count; ++i)
            {
                if (types[i].type == CELL_PARTICLE && signals[i].type == SIGNAL_SENSOR_CELL)
                {
                    next.push_back(i);
                }
            }
            auto tags = static_cast<SensorDetectionData*>(sensorDetections.contents);
            auto relocate = [&](std::size_t index)
            {
                auto object = next.at(index);
                auto found = std::ranges::lower_bound(previous, object);
                auto destination = tags + index * SENSOR_TAG_LIMIT;
                if (preserve && object != resetSensor && found != previous.end() && *found == object)
                {
                    auto rank = std::size_t(found - previous.begin());
                    if (rank != index)
                    {
                        std::memmove(destination, tags + rank * SENSOR_TAG_LIMIT, SENSOR_TAG_LIMIT * sizeof(SensorDetectionData));
                    }
                }
                else
                {
                    for (UInt j = 0; j < SENSOR_TAG_LIMIT; ++j)
                    {
                        destination[j] = {INVALID_INDEX, 0, 0, 0};
                    }
                }
            };
            if (next.size() >= previous.size())
            {
                for (std::size_t i = next.size(); i != 0; --i)
                {
                    relocate(i - 1);
                }
            }
            else
            {
                for (std::size_t i = 0; i < next.size(); ++i)
                {
                    relocate(i);
                }
            }
            std::copy(next.begin(), next.end(), static_cast<UInt*>(sensorIndices.contents));
            sensorCount = sensors;
            attackerCount = attackers;
            injectorCount = injectors;
            muscleCount = muscles;
            communicationSenders = senders;
            communicationReceivers = receivers;
            communicationRange = range;
            std::memset(sensorDetectionRanges.contents, 0, std::size_t(creatureCount) * sizeof(IndexRange));
            std::memset(sensorDetectionCounts.contents, 0, std::size_t(creatureCount) * sizeof(UInt));
            if (preserve && creatureCount != 0 && sensorCount != 0 && enableSensors)
            {
                auto forced = forceCellFunctionExecution;
                forceCellFunctionExecution = true;
                try
                {
                    auto commands = makeCommandBuffer();
                    encodeSensorDetectionIndex(commands);
                    complete(commands);
                    forceCellFunctionExecution = forced;
                }
                catch (...)
                {
                    forceCellFunctionExecution = forced;
                    throw;
                }
            }
            hasRigidityResult = false;
        }

        id<MTLCommandBuffer> makeCommandBuffer()
        {
            auto commands = [queue commandBuffer];
            if (commands == nil)
            {
                throw std::runtime_error("Could not create a Metal command buffer");
            }
            return commands;
        }

        template <typename Arguments>
        void encodeArguments(
            id<MTLCommandBuffer> commands,
            id<MTLComputePipelineState> pipeline,
            UInt count,
            std::initializer_list<id<MTLBuffer>> buffers,
            Arguments const& arguments)
        {
            if (count == 0)
            {
                return;
            }
            auto encoder = [commands computeCommandEncoder];
            if (encoder == nil)
            {
                throw std::runtime_error("Could not create a Metal compute encoder");
            }
            [encoder setComputePipelineState:pipeline];
            NSUInteger index = 0;
            for (auto buffer : buffers)
            {
                [encoder setBuffer:buffer offset:0 atIndex:index++];
            }
            [encoder setBytes:&arguments length:sizeof(arguments) atIndex:index];
            auto groupSize = std::min(NSUInteger(count), std::min(pipeline.maxTotalThreadsPerThreadgroup, pipeline.threadExecutionWidth * 4));
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(groupSize, 1, 1)];
            [encoder endEncoding];
        }

        void encode(id<MTLCommandBuffer> commands, id<MTLComputePipelineState> pipeline, UInt count, std::initializer_list<id<MTLBuffer>> buffers)
        {
            encodeArguments(commands, pipeline, count, buffers, parameters);
        }

        std::vector<ScanLevel> makeScanLevels(UInt count)
        {
            std::vector<ScanLevel> result;
            while (count > 0)
            {
                auto blocks = UInt((std::uint64_t(count) + scanBlockWidth - 1) / scanBlockWidth);
                result.push_back({count, makeBuffer(std::size_t(count) * sizeof(UInt)), makeBuffer(std::size_t(blocks) * sizeof(UInt))});
                if (blocks == 1)
                {
                    break;
                }
                count = blocks;
            }
            return result;
        }

        void encodePrefixScan(id<MTLCommandBuffer> commands, id<MTLBuffer> counts, std::vector<ScanLevel> const& levels)
        {
            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                auto const& level = levels.at(i);
                auto input = i == 0 ? counts : levels.at(i - 1).sums;
                auto encoder = [commands computeCommandEncoder];
                if (encoder == nil)
                {
                    throw std::runtime_error("Could not create a Metal connection scan encoder");
                }
                [encoder setComputePipelineState:scanPipeline];
                [encoder setBuffer:input offset:0 atIndex:0];
                [encoder setBuffer:level.offsets offset:0 atIndex:1];
                [encoder setBuffer:level.sums offset:0 atIndex:2];
                ScanParameters arguments{level.count, scanBlockWidth};
                [encoder setBytes:&arguments length:sizeof(arguments) atIndex:3];
                auto blocks = (std::uint64_t(level.count) + scanBlockWidth - 1) / scanBlockWidth;
                // Scan barriers require complete threadgroups, including the padded final group.
                [encoder dispatchThreadgroups:MTLSizeMake(blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(scanBlockWidth / 2, 1, 1)];
                [encoder endEncoding];
            }
            for (auto i = levels.size(); i > 1; --i)
            {
                auto const& child = levels.at(i - 2);
                auto const& parent = levels.at(i - 1);
                encodeArguments(commands, scanAddPipeline, child.count, {child.offsets, parent.offsets}, ScanParameters{child.count, scanBlockWidth});
            }
        }

        void encodePrefixScan(id<MTLCommandBuffer> commands, id<MTLBuffer> counts) { encodePrefixScan(commands, counts, scanLevels); }

        void rebuildIncomingConnections()
        {
            auto commands = makeCommandBuffer();
            encode(commands, clearIncomingPipeline, parameters.particleCount, {incomingCounts});
            encode(commands, countIncomingPipeline, parameters.particleCount, {particles, connections, incomingCounts});
            encodePrefixScan(commands, incomingCounts);
            encode(commands, incomingRangePipeline, parameters.particleCount, {incomingCounts, scanLevels.front().offsets, incomingRanges});
            encode(commands, incomingScatterPipeline, parameters.particleCount, {particles, connections, incomingCounts, incomingRanges, incomingConnections});
            complete(commands);
        }

        void rebuildGrid(id<MTLCommandBuffer> commands)
        {
            encode(commands, resetGridPipeline, parameters.gridCellCount, {gridHeads, gridEntryCount});
            encode(commands, fillGridPipeline, parameters.particleCount, {particles, gridHeads, gridEntries, gridEntryCount});
        }

        void encodeAccelerations(id<MTLCommandBuffer> commands, id<MTLBuffer> accelerations)
        {
            parameters.angularForces = enableAngularForces && timestep % 3 == 0 ? 1u : 0u;
            encode(commands, accelerationPipeline, parameters.particleCount, {particles, connections, accelerations, angularForces});
            if (parameters.angularForces != 0)
            {
                encode(commands, angularGatherPipeline, parameters.particleCount, {accelerations, angularForces, incomingRanges, incomingConnections});
            }
        }

        void encodeSph(id<MTLCommandBuffer> commands)
        {
            rebuildGrid(commands);
            encode(commands, sphPipeline, parameters.particleCount, {particles, properties, connections, gridHeads, gridEntries, densities, sphResults});
        }

        void encodeFluidForces(id<MTLCommandBuffer> commands)
        {
            encodeSph(commands);
            if (enableFusion)
            {
                encode(
                    commands,
                    fusionDetectionPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, gridHeads, gridEntries, layers, fusionCandidates, fusionCounters});
            }
            encode(commands, sphDisplacementPipeline, parameters.particleCount, {particles, sphResults});
            encode(
                commands,
                boundaryPipeline,
                parameters.particleCount,
                {particles, properties, connections, gridHeads, gridEntries, densities, sphResults, boundaryForces});
            encodeLayerForces(commands);
            if (enableForceDecay)
            {
                encode(
                    commands,
                    forceDecayPipeline,
                    parameters.particleCount,
                    {particles, properties, sphResults, boundaryForces, layers, randomStates, forceDecayFlags});
            }
            encode(commands, fluidVelocityPipeline, parameters.particleCount, {particles, sphResults, boundaryForces, densities});
        }

        void encodeLayerForces(id<MTLCommandBuffer> commands)
        {
            if (parameters.layerCount != 0)
            {
                parameters.forceFieldTimestep = float(timestep);
                encode(commands, layerForcePipeline, parameters.particleCount, {particles, properties, layers});
            }
        }

        void encodeEnergyReach(id<MTLCommandBuffer> commands)
        {
            if (energyCount == 0)
            {
                return;
            }
            encode(commands, clearSolidReachPipeline, 1, {solidReach});
            encode(commands, solidReachPipeline, parameters.particleCount, {particles, properties, connections, solidReach});
            if (!enableFluidForces)
            {
                rebuildGrid(commands);
            }
            if (enableEnergyMerging || enableEnergyAbsorption || enableEnergySplitting || enableRadiation || enableEnergyTransformation
                || sourceBirthCapacity != 0)
            {
                encodeArguments(
                    commands,
                    energyPreparePipeline,
                    energyCount,
                    {energyLocks, mergeSuppressedAbsorption, energySplitFlags},
                    EnergyParameters{parameters, energyCount, energyCapacity});
            }
            if (enableEnergyAbsorption)
            {
                encode(commands, objectEnergyResetPipeline, parameters.particleCount, {objectEnergyLocks});
            }
            if (enableEnergyMerging)
            {
                encode(commands, energyGridResetPipeline, parameters.gridCellCount, {energyGrid});
                encodeArguments(
                    commands, energyGridFillPipeline, energyCount, {energyParticles, energyGrid}, EnergyParameters{parameters, energyCount, energyCapacity});
            }
        }

        void encodeEnergyMovement(id<MTLCommandBuffer> commands)
        {
            encodeArguments(
                commands,
                energyMovementPipeline,
                energyCount,
                {energyParticles, particles, properties, connections, gridHeads, gridEntries, solidReach},
                EnergyParameters{parameters, energyCount, energyCapacity});
            if (enableEnergyMerging)
            {
                encodeArguments(
                    commands,
                    energyMergePipeline,
                    energyCount,
                    {energyParticles, energyMetadata, energyGrid, energyLocks, mergeSuppressedAbsorption},
                    EnergyParameters{parameters, energyCount, energyCapacity});
            }
            if (enableEnergyAbsorption)
            {
                encodeArguments(
                    commands,
                    energyAbsorptionPipeline,
                    energyCount,
                    {energyParticles,
                     energyMetadata,
                     particles,
                     properties,
                     objectEnergies,
                     gridHeads,
                     gridEntries,
                     layers,
                     energyLocks,
                     objectEnergyLocks,
                     mergeSuppressedAbsorption},
                    EnergyParameters{parameters, energyCount, energyCapacity});
            }
        }

        id<MTLCommandBuffer> encodeEnergyCompaction(id<MTLCommandBuffer> commands)
        {
            if (!enableEnergyMerging && !enableEnergyAbsorption && !enableEnergySplitting && !enableRadiation && !hasAttackers() && !hasInjectors()
                && !hasMuscles() && !enableInstantCellRemoval && !enableEnergyTransformation && sourceBirthCapacity == 0)
            {
                return commands;
            }
            if (maximumEnergyPopulation() > energyCapacity)
            {
                complete(commands);
                std::uint64_t required = energyCount;
                auto addEmissions = [&](id<MTLBuffer> result, UInt limit)
                {
                    UInt emitted = 0;
                    std::memcpy(&emitted, result.contents, sizeof(emitted));
                    if (emitted > limit)
                    {
                        throw std::runtime_error("Metal energy emission count exceeds its producer population");
                    }
                    required += emitted;
                };
                if (enableEnergySplitting)
                {
                    addEmissions(energySplitResult, energyCount);
                }
                if (enableRadiation)
                {
                    addEmissions(radiationResult, parameters.particleCount);
                }
                if (sourceBirthCapacity != 0)
                {
                    addEmissions(inflowResult, sourceBirthCapacity);
                }
                if (hasInjectors())
                {
                    addEmissions(injectorResult, parameters.particleCount);
                }
                if (hasAttackers())
                {
                    addEmissions(attackerCostResult, parameters.particleCount);
                }
                if (hasMuscles())
                {
                    addEmissions(muscleCostResult, parameters.particleCount);
                }
                if (enableInstantCellRemoval)
                {
                    addEmissions(removalResult, parameters.particleCount);
                }
                if (profileSteps)
                {
                    std::clog << "metal_energy_reservation_profile timestep=" << timestep << " live_input=" << energyCount
                              << " required=" << required << " capacity=" << energyCapacity << std::endl;
                }
                reserveEnergyCapacity(required);
                commands = makeCommandBuffer();
            }
            EnergyParameters arguments{parameters, energyCount, energyCapacity};
            if (energyCount != 0)
            {
                if (!enableEnergySplitting)
                {
                    auto blit = [commands blitCommandEncoder];
                    if (blit == nil)
                    {
                        throw std::runtime_error("Could not create a Metal energy count encoder");
                    }
                    [blit fillBuffer:energySplitFlags range:NSMakeRange(0, std::size_t(energyCount) * sizeof(UInt)) value:0];
                    [blit endEncoding];
                }
                encodeArguments(commands, energyCountPipeline, energyCount, {energyMetadata, energyCounts, energySplitFlags, energySplitResult}, arguments);
                encodePrefixScan(commands, energyCounts, energyScanLevels);
                encodeArguments(
                    commands,
                    energyCompactPipeline,
                    energyCount,
                    {energyParticles,
                     energyMetadata,
                     energyCounts,
                     energyScanLevels.front().offsets,
                     energyOutput,
                     energyMetadataOutput,
                     energyLiveCount,
                     energyRandomStates,
                     energyRandomOutput,
                     energyChildren,
                     energyChildMetadata,
                     energyChildRandomStates},
                    arguments);
            }
            if (enableRadiation)
            {
                encode(
                    commands,
                    radiationAppendPipeline,
                    std::max(parameters.particleCount, 1u),
                    {radiationParticles,
                     radiationMetadata,
                     radiationRandomOutput,
                     radiationResult,
                     energyLiveCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     energyFinalCount});
            }
            if (sourceBirthCapacity != 0)
            {
                auto arguments = makeInflowParameters();
                encodeArguments(
                    commands,
                    inflowEmitPipeline,
                    std::max(sourceBirthCapacity, 1u),
                    {sources,
                     inflowTasks,
                     inflowResult,
                     radiationResult,
                     energySplitResult,
                     enableRadiation ? energyFinalCount : energyLiveCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     inflowFinalCount},
                    arguments);
            }
            if (hasInjectors())
            {
                auto precedingCount = sourceBirthCapacity != 0 ? inflowFinalCount : (enableRadiation ? energyFinalCount : energyLiveCount);
                encode(
                    commands,
                    radiationAppendPipeline,
                    std::max(parameters.particleCount, 1u),
                    {injectorCostParticles,
                     injectorCostMetadata,
                     injectorCostRandomOutput,
                     injectorResult,
                     precedingCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     injectorFinalCount});
            }
            if (hasAttackers())
            {
                auto precedingCount = hasInjectors() ? injectorFinalCount
                    : sourceBirthCapacity != 0       ? inflowFinalCount
                                                     : (enableRadiation ? energyFinalCount : energyLiveCount);
                encode(
                    commands,
                    radiationAppendPipeline,
                    std::max(parameters.particleCount, 1u),
                    {attackerCostParticles,
                     attackerCostMetadata,
                     attackerCostRandomOutput,
                     attackerCostResult,
                     precedingCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     attackerFinalCount});
            }
            if (hasMuscles())
            {
                auto precedingCount = hasAttackers() ? attackerFinalCount
                    : hasInjectors()                 ? injectorFinalCount
                    : sourceBirthCapacity != 0       ? inflowFinalCount
                                                     : (enableRadiation ? energyFinalCount : energyLiveCount);
                encode(
                    commands,
                    radiationAppendPipeline,
                    std::max(parameters.particleCount, 1u),
                    {muscleCostParticles,
                     muscleCostMetadata,
                     muscleCostRandomOutput,
                     muscleCostResult,
                     precedingCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     muscleFinalCount});
            }
            if (enableInstantCellRemoval)
            {
                auto precedingCount = hasMuscles() ? muscleFinalCount
                    : hasAttackers()               ? attackerFinalCount
                    : hasInjectors()               ? injectorFinalCount
                    : sourceBirthCapacity != 0     ? inflowFinalCount
                                                   : (enableRadiation ? energyFinalCount : energyLiveCount);
                encode(
                    commands,
                    radiationAppendPipeline,
                    std::max(parameters.particleCount, 1u),
                    {removalParticles,
                     removalMetadata,
                     removalRandomOutput,
                     removalResult,
                     precedingCount,
                     energyOutput,
                     energyMetadataOutput,
                     energyRandomOutput,
                     removalFinalCount});
            }
            return commands;
        }

        InflowParameters makeInflowParameters() const
        {
            InflowParameters result{parameters, frameFirstId, randomSeed, {}, sourceCount, sourceCount * COLOR_COUNT};
            std::ranges::copy(sourceInflowRates, result.rates);
            return result;
        }

        void encodeSourceInflow(id<MTLCommandBuffer> commands)
        {
            if (sourceBirthCapacity != 0)
            {
                encodeArguments(
                    commands,
                    inflowGrantPipeline,
                    1,
                    {sources, activeSources, budgetState, inflowTasks, inflowResult, radiationResult, energySplitResult},
                    makeInflowParameters());
            }
        }

        bool usesEmissionScratch() const
        {
            return enableRadiation || enableInstantCellRemoval || hasAttackers() || hasInjectors() || hasMuscles();
        }

        void profileEmissionScratch() const
        {
            if (profileSteps)
            {
                std::clog << "metal_emission_scratch_profile timestep=" << timestep << " object_capacity=" << objectCapacity
                          << " flags_bytes=" << emissionFlags.length << " proposals_bytes=" << emissionProposals.length
                          << " budget_indices_bytes=" << emissionBudgetIndices.length << std::endl;
            }
        }

        void encodeRadiation(id<MTLCommandBuffer> commands)
        {
            if (!enableRadiation || parameters.particleCount == 0)
            {
                return;
            }
            radiationParameters.physics = parameters;
            radiationParameters.objectCount = parameters.particleCount;
            radiationParameters.nextId = nextEntityId;
            encodeArguments(
                commands,
                radiationProposalPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 objectEnergies,
                 radiationRandomStates,
                 layers,
                 emissionFlags,
                 radiationLosses,
                 emissionProposals,
                 sources,
                 activeSources},
                radiationParameters);
            encodePrefixScan(commands, emissionFlags);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetGatherPipeline, parameters.particleCount, {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices});
                budgetParameters.objectCount = parameters.particleCount;
                encodeArguments(
                    commands,
                    radiationBackflowPipeline,
                    1,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices, emissionProposals, budgetState},
                    budgetParameters);
                encodePrefixScan(commands, emissionFlags);
            }
            encodeArguments(
                commands,
                radiationCommitPipeline,
                parameters.particleCount,
                {objectEnergies,
                 emissionFlags,
                 scanLevels.front().offsets,
                 radiationLosses,
                 emissionProposals,
                 radiationParticles,
                 radiationMetadata,
                 radiationRandomOutput,
                 radiationResult},
                radiationParameters);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetRollbackPipeline, 1, {budgetState, radiationResult});
            }
        }

        void encodeEnergySplitting(id<MTLCommandBuffer> commands)
        {
            if (!enableEnergySplitting || energyCount == 0)
            {
                return;
            }
            EnergySplitParameters arguments{
                {parameters, energyCount, energyCapacity}, nextEntityId, randomSeed, energySplitProbability, radiationVelocityPerturbation, {}};
            std::ranges::copy(particleSplitEnergy, arguments.thresholds);
            encodeArguments(
                commands,
                energySplitProposalPipeline,
                energyCount,
                {energyParticles, energyMetadata, energyRandomStates, energySplitFlags, energySplitDirections},
                arguments);
            encodePrefixScan(commands, energySplitFlags, energyScanLevels);
            encodeArguments(
                commands,
                energySplitCommitPipeline,
                energyCount,
                {energyParticles,
                 energyMetadata,
                 energySplitFlags,
                 energyScanLevels.front().offsets,
                 energySplitDirections,
                 energyChildren,
                 energyChildMetadata,
                 energyChildRandomStates,
                 energySplitResult,
                 radiationResult},
                arguments);
        }

        id<MTLCommandBuffer> encodeEnergyTransformations(id<MTLCommandBuffer> commands)
        {
            if (!enableEnergyTransformation || energyCount == 0)
            {
                return commands;
            }
            TransformationParameters arguments{
                {parameters, energyCount, energyCapacity},
                nextEntityId,
                randomSeed,
                {},
                (usesConnectionSlots() ? 1u : 0u) | (enableRadiation ? 2u : 0u) | (enableRigidity ? 4u : 0u),
                0};
            std::ranges::copy(normalCellEnergy, arguments.thresholds);
            encodeArguments(commands, transformationProposalPipeline, energyCount, {energyParticles, energyMetadata, transformationFlags}, arguments);
            encodePrefixScan(commands, transformationFlags, energyScanLevels);
            encodeArguments(
                commands,
                transformationCountPipeline,
                1,
                {transformationFlags,
                 energyScanLevels.front().offsets,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 attackerCostResult,
                 injectorResult,
                 transformationResult,
                 muscleCostResult,
                 removalResult},
                arguments);
            if (std::uint64_t(parameters.particleCount) + energyCount > objectCapacity)
            {
                complete(commands);
                UInt count = 0;
                std::memcpy(&count, transformationResult.contents, sizeof(count));
                reserveObjectCapacity(count);
                commands = makeCommandBuffer();
            }
            encodeArguments(
                commands,
                transformationCommitPipeline,
                energyCount,
                {energyParticles,
                 energyMetadata,
                 transformationFlags,
                 energyScanLevels.front().offsets,
                 transformationResult,
                 particles,
                 properties,
                 objectEnergies,
                 densities,
                 initialAccelerations,
                 updatedAccelerations,
                 incomingRanges,
                 randomStates,
                 radiationRandomStates,
                 forceDecayFlags,
                 rigidLabels,
                 rigidClusters,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 cellStates,
                 neuralStates,
                 signalCells,
                 sensorCells,
                 attackerCostResult,
                 injectorResult,
                 muscleCells,
                 muscleCostResult,
                 muscleResults,
                 removalResult},
                arguments);
            return commands;
        }

        void finishEnergyCompaction()
        {
            if ((!enableEnergyMerging && !enableEnergyAbsorption && !enableEnergySplitting && !enableRadiation && !hasAttackers() && !hasInjectors()
                 && !hasMuscles() && !enableInstantCellRemoval && !enableEnergyTransformation && sourceBirthCapacity == 0)
                || (energyCount == 0 && !enableRadiation && !hasAttackers() && !hasInjectors() && !hasMuscles() && !enableInstantCellRemoval
                    && sourceBirthCapacity == 0))
            {
                return;
            }
            UInt count = 0;
            auto finalCount = enableInstantCellRemoval ? removalFinalCount
                : hasMuscles()                         ? muscleFinalCount
                : hasAttackers()                       ? attackerFinalCount
                                                       : (hasInjectors() ? injectorFinalCount
                                                                         : (sourceBirthCapacity != 0 ? inflowFinalCount : (enableRadiation ? energyFinalCount : energyLiveCount)));
            std::memcpy(&count, finalCount.contents, sizeof(UInt));
            std::array<UInt, 2> split{};
            std::memcpy(split.data(), energySplitResult.contents, sizeof(split));
            std::array<UInt, 2> radiation{};
            std::memcpy(radiation.data(), radiationResult.contents, sizeof(radiation));
            std::array<UInt, 2> attackRadiation{};
            std::memcpy(attackRadiation.data(), attackerCostResult.contents, sizeof(attackRadiation));
            std::array<UInt, 3> removal{};
            std::memcpy(removal.data(), removalResult.contents, sizeof(removal));
            pendingObjectRemovals = removal.at(2);
            std::array<UInt, 2> muscleRadiation{};
            std::memcpy(muscleRadiation.data(), muscleCostResult.contents, sizeof(muscleRadiation));
            std::array<UInt, 4> injection{};
            std::memcpy(injection.data(), injectorResult.contents, sizeof(injection));
            auto cloneCount = injection.at(1) == 0 ? injection.at(2) : 0u;
            std::array<UInt, 2> inflow{};
            std::memcpy(inflow.data(), inflowResult.contents, sizeof(inflow));
            std::array<UInt, 2> transformed{};
            std::memcpy(transformed.data(), transformationResult.contents, sizeof(transformed));
            if (count > std::uint64_t(energyCount) + split.at(0) + radiation.at(0) + inflow.at(0) + attackRadiation.at(0) + injection.at(0)
                        + muscleRadiation.at(0) + removal.at(0)
                || count > energyCapacity || split.at(0) > energyCount || radiation.at(0) > parameters.particleCount || inflow.at(0) > sourceBirthCapacity
                || attackRadiation.at(0) > parameters.particleCount || injection.at(0) > parameters.particleCount
                || muscleRadiation.at(0) > parameters.particleCount || removal.at(0) > parameters.particleCount || removal.at(2) > parameters.particleCount
                || creatureCount > creatureCapacity || transformed.at(0) > energyCount
                || std::uint64_t(parameters.particleCount) + transformed.at(0) > objectCapacity)
            {
                throw std::runtime_error("Metal energy compaction exceeds the reserved population");
            }
            std::swap(energyParticles, energyOutput);
            std::swap(energyMetadata, energyMetadataOutput);
            std::swap(energyRandomStates, energyRandomOutput);
            auto births = std::uint64_t(split.at(0)) + radiation.at(0) + inflow.at(0) + attackRadiation.at(0) + transformed.at(0) + injection.at(3)
                + muscleRadiation.at(0) + removal.at(0);
            if (transformed.at(0) != 0)
            {
                maxObjectId = std::max(maxObjectId, nextEntityId + births - 1);
                parameters.particleCount += transformed.at(0);
                std::memset(static_cast<UInt*>(neuralNetworkIndices.contents) + parameters.particleCount - transformed.at(0),
                    0, std::size_t(transformed.at(0)) * sizeof(UInt));
                scanLevels = makeScanLevels(parameters.particleCount);
                if (usesConnectionSlots())
                {
                    parameters.connectionCount = parameters.particleCount * CONNECTION_LIMIT;
                    parameters.fusionCandidateCapacity = enableFusion ? 1000 + parameters.particleCount / 2 : 0;
                }
            }
            if (cloneCount != 0)
            {
                maxObjectId = std::max(maxObjectId, nextEntityId + births - 1u);
            }
            nextEntityId += births;
            if (energyCount != count)
            {
                energyScanLevels = makeScanLevels(count);
            }
            energyCount = count;
            if (transformed.at(1) == 2)
            {
                pendingEntityError = 2;
            }
            if (split.at(1) != 0 || radiation.at(1) != 0 || inflow.at(1) != 0 || attackRadiation.at(1) != 0 || injection.at(1) != 0
                || muscleRadiation.at(1) != 0 || removal.at(1) != 0 || transformed.at(1) != 0)
            {
                pendingEntityError = std::max(pendingEntityError, 1u);
            }
        }

        void applyCellEnergyFlow()
        {
            energyFlowParameters.physics = parameters;
            energyFlowParameters.timestep = timestep;
            auto commands = makeCommandBuffer();
            encodeArguments(
                commands,
                proposeCellEnergyFlowPipeline,
                parameters.particleCount,
                {particles, properties, connections, cellStates, objectEnergies, layers, cellEnergyFlowProposals},
                energyFlowParameters);
            encodeArguments(commands, commitCellEnergyFlowPipeline, parameters.particleCount, {objectEnergies, cellEnergyFlowProposals}, energyFlowParameters);
            complete(commands);
        }

        bool executeSensors() const { return enableSensors && sensorCount != 0 && (forceCellFunctionExecution || timestep % CELL_FUNCTION_INTERVAL == 0); }

        bool executeCellQueries() const
        {
            return ((enableSensors && sensorCount != 0) || hasAttackers() || hasInjectors())
                && (forceCellFunctionExecution || timestep % CELL_FUNCTION_INTERVAL == 0);
        }

        void encodeSensorGrids(id<MTLCommandBuffer> commands)
        {
            if (!executeCellQueries())
            {
                return;
            }
            sensorParameters.grid = {parameters, energyCount, 0};
            sensorParameters.sensorCount = sensorCount;
            encodeArguments(commands, resetSensorGridPipeline, sensorGridResetCount, {sensorDensities, sensorTiles, sensorBlocks}, sensorParameters.grid);
            encode(commands, resetGridPipeline, parameters.gridCellCount, {sensorHeads, sensorGridCount});
            encodeArguments(commands, resetSensorObjectLinksPipeline, parameters.particleCount, {sensorLinks}, sensorParameters.grid);
            encodeArguments(commands, fillSensorObjectGridPipeline, parameters.particleCount, {particles, sensorHeads, sensorLinks}, sensorParameters.grid);
            encodeArguments(
                commands, fillSensorSolidGridPipeline, parameters.particleCount, {particles, properties, sensorTiles, sensorBlocks}, sensorParameters.grid);
        }

        void encodeSensorDensities(id<MTLCommandBuffer> commands)
        {
            if (!executeSensors())
            {
                return;
            }
            encodeArguments(
                commands, fillSensorFreeCellDensityPipeline, parameters.particleCount, {particles, properties, sensorDensities}, sensorParameters.grid);
            encodeArguments(commands, fillSensorEnergyDensityPipeline, energyCount, {energyParticles, sensorDensities}, sensorParameters.grid);
            if (enableRadiation)
            {
                encodeArguments(
                    commands,
                    fillSensorRadiationDensityPipeline,
                    parameters.particleCount,
                    {radiationParticles, radiationResult, sensorDensities},
                    sensorParameters.grid);
            }
        }

        void encodeSensors(id<MTLCommandBuffer> commands)
        {
            if (!executeSensors())
            {
                return;
            }
            auto encoder = [commands computeCommandEncoder];
            if (encoder == nil)
            {
                throw std::runtime_error("Could not create the Metal sensor encoder");
            }
            [encoder setComputePipelineState:processSensorsPipeline];
            UInt index = 0;
            for (auto buffer :
                 {particles,
                  properties,
                  connections,
                  cellStates,
                  creatureStates,
                  sensorHeads,
                  sensorLinks,
                  sensorDensities,
                  sensorTiles,
                  sensorBlocks,
                  sensorIndices,
                  sensorCells,
                  neuralStates,
                  sensorRandomStates,
                  sensorDetections})
            {
                [encoder setBuffer:buffer offset:0 atIndex:index++];
            }
            [encoder setBytes:&sensorParameters length:sizeof(sensorParameters) atIndex:index];
            [encoder dispatchThreadgroups:MTLSizeMake(sensorCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(SENSOR_RAY_COUNT, 1, 1)];
            [encoder endEncoding];
        }

        void encodeSensorDetectionIndex(id<MTLCommandBuffer> commands)
        {
            if (!executeCellQueries() || creatureCount == 0)
            {
                return;
            }
            SensorDetectionParameters arguments{sensorCount * SENSOR_TAG_LIMIT, creatureCount};
            encodeArguments(commands, resetSensorDetectionCountsPipeline, creatureCount, {sensorDetectionCounts}, arguments);
            encodeArguments(commands, countSensorDetectionsPipeline, arguments.tagCount, {sensorDetections, sensorDetectionCounts}, arguments);
            encodePrefixScan(commands, sensorDetectionCounts, sensorDetectionScanLevels);
            encodeArguments(
                commands,
                makeSensorDetectionRangesPipeline,
                creatureCount,
                {sensorDetectionCounts, sensorDetectionScanLevels.front().offsets, sensorDetectionRanges, sensorDetectionCursors},
                arguments);
            encodeArguments(
                commands,
                scatterSensorDetectionsPipeline,
                arguments.tagCount,
                {sensorDetections, sensorDetectionRanges, sensorDetectionCursors, sensorDetectionIndices},
                arguments);
        }

        void encodeAttackers(id<MTLCommandBuffer> commands)
        {
            if (!hasAttackers())
            {
                return;
            }
            attackerParameters.physics = parameters;
            attackerParameters.sourceCount = sourceCount;
            encode(commands, resetAttackerEventsPipeline, parameters.particleCount, {attackerEvents});
            encodeArguments(
                commands,
                processAttackersPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 connections,
                 cellStates,
                 creatureStates,
                 signalCells,
                 objectEnergies,
                 neuralStates,
                 sensorHeads,
                 sensorLinks,
                 layers,
                 sensorDetections,
                 sensorDetectionRanges,
                 sensorDetectionIndices,
                 attackerEvents,
                 attackerResults,
                 attackerRandomStates,
                 emissionFlags,
                 emissionProposals,
                 sources,
                 activeSources},
                attackerParameters);
            encode(commands, applyAttackerEventsPipeline, parameters.particleCount, {particles, attackerEvents, attackerResults, neuralStates});
            encodePrefixScan(commands, emissionFlags);
            if (enableBackflow)
            {
                encode(
                    commands,
                    radiationBudgetGatherPipeline,
                    parameters.particleCount,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices});
                budgetParameters.objectCount = parameters.particleCount;
                encodeArguments(
                    commands,
                    radiationBackflowPipeline,
                    1,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices, emissionProposals, budgetState},
                    budgetParameters);
                encodePrefixScan(commands, emissionFlags);
            }
            radiationParameters.physics = parameters;
            radiationParameters.objectCount = parameters.particleCount;
            radiationParameters.nextId = nextEntityId;
            encodeArguments(
                commands,
                commitAttackerRadiationPipeline,
                parameters.particleCount,
                {emissionProposals,
                 emissionFlags,
                 scanLevels.front().offsets,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 injectorResult,
                 attackerResults,
                 objectEnergies,
                 attackerCostParticles,
                 attackerCostMetadata,
                 attackerCostRandomOutput,
                 attackerCostResult},
                radiationParameters);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetRollbackPipeline, 1, {budgetState, attackerCostResult});
            }
        }

        void encodeMuscles(id<MTLCommandBuffer> commands)
        {
            if (!hasMuscles())
            {
                return;
            }
            radiationParameters.physics = parameters;
            radiationParameters.objectCount = parameters.particleCount;
            radiationParameters.nextId = nextEntityId;
            muscleParameters.radiation = radiationParameters;
            encodeArguments(
                commands,
                processMusclesPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 connections,
                 cellStates,
                 signalCells,
                 neuralStates,
                 objectEnergies,
                 muscleCells,
                 muscleResults,
                 muscleRandomStates,
                 emissionFlags,
                 emissionProposals,
                 sources,
                 activeSources},
                muscleParameters);
            encodePrefixScan(commands, emissionFlags);
            if (enableBackflow)
            {
                encode(
                    commands, radiationBudgetGatherPipeline, parameters.particleCount, {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices});
                budgetParameters.objectCount = parameters.particleCount;
                encodeArguments(
                    commands,
                    radiationBackflowPipeline,
                    1,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices, emissionProposals, budgetState},
                    budgetParameters);
                encodePrefixScan(commands, emissionFlags);
            }
            encodeArguments(
                commands,
                commitMuscleRadiationPipeline,
                parameters.particleCount,
                {emissionProposals,
                 emissionFlags,
                 scanLevels.front().offsets,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 injectorResult,
                 muscleResults,
                 objectEnergies,
                 muscleCostParticles,
                 muscleCostMetadata,
                 muscleCostRandomOutput,
                 muscleCostResult,
                 attackerCostResult},
                radiationParameters);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetRollbackPipeline, 1, {budgetState, muscleCostResult});
            }
        }

        void encodeCellRemoval(id<MTLCommandBuffer> commands)
        {
            removalOriginalCount = parameters.particleCount;
            if (!enableInstantCellRemoval || parameters.particleCount == 0)
            {
                return;
            }
            radiationParameters.physics = parameters;
            radiationParameters.objectCount = parameters.particleCount;
            radiationParameters.nextId = nextEntityId;
            cellDecayParameters.radiation = radiationParameters;
            encodeArguments(
                commands,
                proposeRemovalPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 cellStates,
                 signalCells,
                 objectEnergies,
                 removalRandomStates,
                 objectRemovalFlags,
                 emissionFlags,
                 emissionProposals,
                 sources,
                 activeSources,
                 removalCount,
                 layers},
                cellDecayParameters);
            encodePrefixScan(commands, emissionFlags);
            if (enableBackflow)
            {
                encode(
                    commands,
                    radiationBudgetGatherPipeline,
                    parameters.particleCount,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices});
                budgetParameters.objectCount = parameters.particleCount;
                encodeArguments(
                    commands,
                    radiationBackflowPipeline,
                    1,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices, emissionProposals, budgetState},
                    budgetParameters);
                encodePrefixScan(commands, emissionFlags);
            }
            encodeArguments(
                commands,
                commitRemovalPipeline,
                parameters.particleCount,
                {emissionProposals,
                 emissionFlags,
                 scanLevels.front().offsets,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 injectorResult,
                 attackerCostResult,
                 muscleCostResult,
                 objectRemovalFlags,
                 cellStates,
                 creatureStates,
                 removalParticles,
                 removalMetadata,
                 removalRandomOutput,
                 removalResult,
                 removalCount,
                 properties},
                radiationParameters);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetRollbackPipeline, 1, {budgetState, removalResult});
            }
        }

        void compactRemovedObjects()
        {
            if (pendingObjectRemovals == 0)
            {
                return;
            }
            auto originalCount = parameters.particleCount;
            if (pendingObjectRemovals > originalCount)
            {
                throw std::runtime_error("Metal object removal exceeds the object population");
            }
            auto newCount = originalCount - pendingObjectRemovals;
            ObjectCompactionParameters arguments{originalCount, removalOriginalCount, 0, 0};
            auto commands = makeCommandBuffer();
            encodeArguments(commands, survivorFlagsPipeline, originalCount, {objectRemovalFlags, objectSurvivorFlags}, arguments);
            encodePrefixScan(commands, objectSurvivorFlags);
            auto objectOffsets = scanLevels.front().offsets;
            ObjectCompactionParameters energyArguments{energyCount, originalCount, 0, 0};
            encodeArguments(commands, remapAbsorptionHistoryPipeline, energyCount,
                {energyMetadata, objectSurvivorFlags, objectOffsets}, energyArguments);
            auto releasedBytes = std::size_t(pendingObjectRemovals) * sizeof(UInt);
            if (releasedNeuralNetworkIndices.length < releasedBytes)
            {
                releasedNeuralNetworkIndices = makeBuffer(releasedBytes);
            }
            encodeArguments(commands, collectRemovedNeuralNetworksPipeline, originalCount,
                {neuralNetworkIndices, objectSurvivorFlags, objectOffsets, releasedNeuralNetworkIndices}, arguments);
            if (releasedSensorStateIndices.length < releasedBytes)
            {
                releasedSensorStateIndices = makeBuffer(releasedBytes);
            }
            encodeArguments(commands, collectRemovedPackedCellsPipeline, originalCount,
                {sensorCells, objectSurvivorFlags, objectOffsets, releasedSensorStateIndices}, arguments);
            struct CompactionPlane
            {
                id<MTLBuffer> __strong* target;
                std::size_t stride;
                bool packed;
            };
            std::vector<CompactionPlane> planes;
            auto scatter = [&](id<MTLBuffer> __strong& buffer, std::size_t stride, bool packed = false)
            {
                if (buffer.length < std::size_t(originalCount) * stride + (packed ? sizeof(PackedCellStorageHeader) : 0) || stride % sizeof(UInt) != 0)
                {
                    throw std::runtime_error("Metal object compaction has an invalid plane size");
                }
                planes.push_back({&buffer, stride, packed});
            };
            scatter(properties, sizeof(ParticleProperties));
            scatter(objectEnergies, sizeof(ObjectEnergy));
            scatter(cellStates, sizeof(CellStateData));
            scatter(neuralNetworkIndices, sizeof(UInt));
            scatter(neuralStates, sizeof(NeuralStateData));
            scatter(signalCells, sizeof(SignalCellData));
            scatter(sensorCells, sizeof(UInt), true);
            scatter(muscleCells, sizeof(MuscleCellData));
            scatter(attackerResults, sizeof(AttackerResult));
            scatter(injectorResults, sizeof(InjectorResult));
            scatter(muscleResults, sizeof(MuscleResult));
            scatter(randomStates, sizeof(RandomState));
            scatter(removalRandomStates, sizeof(RandomState));
            scatter(forceDecayFlags, sizeof(UInt));
            scatter(densities, sizeof(float));
            scatter(sphResults, sizeof(SphResult));
            scatter(boundaryForces, sizeof(Float2));
            scatter(initialAccelerations, sizeof(Float2));
            scatter(updatedAccelerations, sizeof(Float2));
            if (enableRadiation)
            {
                scatter(radiationRandomStates, sizeof(RandomState));
            }
            if (hasAttackers())
            {
                scatter(attackerRandomStates, sizeof(RandomState));
            }
            if (hasInjectors())
            {
                scatter(injectorRandomStates, sizeof(RandomState));
            }
            if (hasMuscles())
            {
                scatter(muscleRandomStates, sizeof(RandomState));
            }
            std::size_t scratchBytes = 0;
            std::uint64_t planeBytes = 0;
            for (auto const& plane : planes)
            {
                scratchBytes = std::max(scratchBytes, std::size_t(originalCount) * plane.stride);
                planeBytes += (*plane.target).length;
            }
            constexpr std::size_t MAX_COMPACTION_SCRATCH_BYTES = 16 * 1024 * 1024;
            constexpr std::size_t CONNECTION_COMPACTION_STRIDE = sizeof(Particle) + CONNECTION_LIMIT * sizeof(Connection);
            scratchBytes = std::min(std::max(scratchBytes, std::size_t(originalCount) * CONNECTION_COMPACTION_STRIDE), MAX_COMPACTION_SCRATCH_BYTES);
            if (objectCompactionScratch.length < scratchBytes)
            {
                objectCompactionScratch = makeBuffer(scratchBytes);
            }
            auto scratch = objectCompactionScratch;
            if (profileSteps)
            {
                std::clog << "metal_object_compaction_profile timestep=" << timestep << " removed=" << pendingObjectRemovals
                          << " plane_mib=" << double(planeBytes) / (1024 * 1024)
                          << " scratch_mib=" << double(scratch.length) / (1024 * 1024) << std::endl;
            }
            for (auto const& plane : planes)
            {
                if (newCount == 0)
                {
                    break;
                }
                auto buffer = *plane.target;
                auto planeArguments = arguments;
                planeArguments.strideWords = UInt(plane.stride / sizeof(UInt));
                auto chunkCapacity = UInt(scratch.length / plane.stride);
                for (UInt start = 0; start < originalCount;)
                {
                    auto count = std::min(chunkCapacity, originalCount - start);
                    planeArguments.count = start + count;
                    planeArguments.sourceStart = start;
                    encodeArguments(commands, plane.packed ? scatterPackedCellsPipeline : scatterObjectPlanePipeline, count,
                        {buffer, scratch, objectSurvivorFlags, objectOffsets}, planeArguments);
                    // Stable compaction only writes toward the front. Capture this source chunk before restoring it, then advance.
                    encodeArguments(commands, plane.packed ? restorePackedCellsPipeline : restoreCompactedObjectPlanePipeline, count,
                        {scratch, buffer, objectSurvivorFlags, objectOffsets}, planeArguments);
                    start += count;
                }
            }
            std::memset(compactedCounters.contents, 0, 8 * sizeof(UInt));
            auto connectionChunkCapacity = UInt(scratch.length / CONNECTION_COMPACTION_STRIDE);
            // Fixed connection slots and stable offsets keep each restored chunk before unread source objects.
            for (UInt start = 0; start < originalCount && newCount != 0;)
            {
                auto count = std::min(connectionChunkCapacity, originalCount - start);
                auto chunkArguments = arguments;
                chunkArguments.count = start + count;
                chunkArguments.sourceStart = start;
                chunkArguments.strideWords = UInt(std::size_t(connectionChunkCapacity) * sizeof(Particle) / sizeof(UInt));
                encodeArguments(
                    commands,
                    compactConnectionsPipeline,
                    count,
                    {particles, connections, scratch, objectSurvivorFlags, objectOffsets, compactedCounters},
                    chunkArguments);
                encodeArguments(
                    commands,
                    restoreCompactedConnectionsPipeline,
                    count,
                    {scratch, particles, connections, objectSurvivorFlags, objectOffsets},
                    chunkArguments);
                start += count;
            }
            complete(commands);
            auto releasedNetworks = static_cast<UInt const*>(releasedNeuralNetworkIndices.contents);
            for (UInt i = 0; i < pendingObjectRemovals; ++i)
            {
                auto index = releasedNetworks[i];
                if (index >= neuralNetworkCount)
                {
                    throw std::runtime_error("Metal removal released an invalid neural network slot");
                }
                if (index != 0)
                {
                    freeNeuralNetworkIndices.push_back(index);
                }
            }
            auto releasedSensors = static_cast<UInt const*>(releasedSensorStateIndices.contents);
            auto sensorHeader = static_cast<PackedCellStorageHeader const*>(sensorCells.contents);
            for (UInt i = 0; i < pendingObjectRemovals; ++i)
            {
                auto slot = releasedSensors[i];
                if (slot >= sensorHeader->slotCount)
                {
                    throw std::runtime_error("Metal removal released an invalid sensor slot");
                }
                if (slot >= PACKED_CELL_SHARED_SLOTS)
                {
                    freeSensorStateIndices.push_back(slot);
                }
            }
            parameters.particleCount = newCount;
            parameters.connectionCount = newCount * CONNECTION_LIMIT;
            parameters.fusionCandidateCapacity = enableFusion ? 1000 + newCount / 2 : 0;
            scanLevels = makeScanLevels(newCount);
            commands = makeCommandBuffer();
            arguments = {newCount, originalCount, 0, 0};
            encodeArguments(
                commands,
                countCompactedFunctionsPipeline,
                newCount,
                {properties, signalCells, compactedSensorFlags, compactedCounters, injectorResults, objectSurvivorFlags, objectOffsets},
                arguments);
            if (newCount != 0)
            {
                encodePrefixScan(commands, compactedSensorFlags);
                encodeArguments(
                    commands, indexCompactedSensorsPipeline, newCount, {compactedSensorFlags, scanLevels.front().offsets, sensorIndices}, arguments);
            }
            ObjectCompactionParameters tagArguments{sensorCount * SENSOR_TAG_LIMIT, 0, 0, 0};
            encodeArguments(commands, invalidateCompactedTagsPipeline, tagArguments.count, {sensorDetections}, tagArguments);
            complete(commands);
            std::array<UInt, 8> counts{};
            std::memcpy(counts.data(), compactedCounters.contents, sizeof(counts));
            if (std::ranges::any_of(counts.begin(), counts.begin() + 6, [newCount](UInt count) { return count > newCount; })
                || counts.at(7) > liveConnectionCount)
            {
                throw std::runtime_error("Metal compacted metadata exceeds the surviving population");
            }
            sensorCount = counts.at(0);
            attackerCount = counts.at(1);
            injectorCount = counts.at(2);
            muscleCount = counts.at(3);
            communicationSenders = counts.at(4);
            communicationReceivers = counts.at(5);
            communicationRange = counts.at(6);
            graphUpdateStats.removedConnections += liveConnectionCount - counts.at(7);
            liveConnectionCount = counts.at(7);
            std::memset(sensorDetectionRanges.contents, 0, sensorDetectionRanges.length);
            std::memset(sensorDetectionCounts.contents, 0, sensorDetectionCounts.length);
            hasRigidityResult = false;
            if (newCount != 0)
            {
                rebuildIncomingConnections();
            }
            pendingObjectRemovals = 0;
        }

        void encodeInjectors(id<MTLCommandBuffer> commands)
        {
            if (!hasInjectors())
            {
                return;
            }
            injectorParameters.functions.physics = parameters;
            injectorParameters.functions.sourceCount = sourceCount;
            injectorParameters.nextId = nextEntityId;
            injectorParameters.randomSeed = randomSeed;
            injectorParameters.creatureCount = creatureCount;
            injectorParameters.creatureCapacity = creatureCapacity;
            encode(commands, resetAttackerEventsPipeline, parameters.particleCount, {injectorOwners});
            encodeArguments(
                commands,
                proposeInjectionsPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 connections,
                 cellStates,
                 creatureStates,
                 signalCells,
                 objectEnergies,
                 neuralStates,
                 sensorHeads,
                 sensorLinks,
                 layers,
                 injectorRandomStates,
                 injectorResults,
                 injectorCloneFlags,
                 emissionFlags,
                 emissionProposals,
                 sources,
                 activeSources},
                injectorParameters);
            encodePrefixScan(commands, injectorCloneFlags);
            encodeArguments(
                commands,
                indexInjectorClonesPipeline,
                parameters.particleCount,
                {injectorCloneFlags, scanLevels.front().offsets, injectorResults, injectorResult},
                injectorParameters);
            encodePrefixScan(commands, emissionFlags);
            if (enableBackflow)
            {
                encode(
                    commands,
                    radiationBudgetGatherPipeline,
                    parameters.particleCount,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices});
                budgetParameters.objectCount = parameters.particleCount;
                encodeArguments(
                    commands,
                    radiationBackflowPipeline,
                    1,
                    {emissionFlags, scanLevels.front().offsets, emissionBudgetIndices, emissionProposals, budgetState},
                    budgetParameters);
                encodePrefixScan(commands, emissionFlags);
            }
            encode(
                commands,
                indexInjectorBirthsPipeline,
                parameters.particleCount,
                {emissionFlags, scanLevels.front().offsets, injectorResults, injectorBirthFlags});
            encodePrefixScan(commands, injectorBirthFlags);
            encodeArguments(
                commands,
                commitInjectionsPipeline,
                parameters.particleCount,
                {injectorBirthFlags,
                 scanLevels.front().offsets,
                 radiationResult,
                 energySplitResult,
                 inflowResult,
                 attackerCostResult,
                 injectorResults,
                 objectEnergies,
                 neuralStates,
                 creatureStates,
                 emissionProposals,
                 injectorCostParticles,
                 injectorCostMetadata,
                 injectorCostRandomOutput,
                 injectorOwners,
                 injectorResult},
                injectorParameters);
            if (enableBackflow)
            {
                encode(commands, radiationBudgetRollbackPipeline, 1, {budgetState, injectorResult});
            }
            encode(
                commands,
                applyInjectedConstructorsPipeline,
                parameters.particleCount,
                {properties, cellStates, creatureStates, signalCells, injectorResults, injectorOwners, injectorResult, geneNodeCounts});
        }

        void encodeCommunicationBuckets(id<MTLCommandBuffer> commands)
        {
            if (enableCommunication && communicationSenders != 0 && communicationReceivers != 0
                && (forceCellFunctionExecution || timestep % CELL_FUNCTION_INTERVAL == 0))
            {
                cellFunctionParameters.physics = parameters;
                cellFunctionParameters.communicationRange = communicationRange;
                cellFunctionParameters.padding = 0;
                encodeArguments(commands, snapshotCommunicationBucketsPipeline, parameters.particleCount, {particles, signalCells}, cellFunctionParameters);
            }
        }

        bool executeDetonators() const
        {
            return enableDetonators && uploadedDetonators && parameters.particleCount != 0
                && (forceCellFunctionExecution || timestep % CELL_FUNCTION_INTERVAL == 0);
        }

        bool usesCellFunctionGrid() const
        {
            return enableSameCreatureConstruction || (enableDetonators && uploadedDetonators) || (enableReconnectors && uploadedReconnectors);
        }

        bool executeReconnectors() const
        {
            return enableReconnectors && uploadedReconnectors && parameters.particleCount != 0
                && (forceCellFunctionExecution || timestep % CELL_FUNCTION_INTERVAL == 0);
        }

        void encodeReconnectors(id<MTLCommandBuffer> commands)
        {
            if (!executeReconnectors())
            {
                return;
            }
            reconnectorParameters.physics = parameters;
            reconnectorParameters.creatureCount = creatureCount;
            encodeArguments(
                commands,
                processReconnectorsPipeline,
                parameters.particleCount,
                {particles,
                 properties,
                 connections,
                 cellStates,
                 creatureStates,
                 signalCells,
                 neuralStates,
                 cellFunctionGridHeads,
                 cellFunctionGridEntries,
                 reconnectorTargets,
                 connectionLocks,
                 deletionFlags},
                reconnectorParameters);
        }

        void encodeDetonatorEffects(id<MTLCommandBuffer> commands)
        {
            if (!executeDetonators())
            {
                return;
            }
            detonatorParameters.physics = parameters;
            auto encoder = [commands computeCommandEncoder];
            if (encoder == nil)
            {
                throw std::runtime_error("Could not create the Metal detonator encoder");
            }
            [encoder setComputePipelineState:applyDetonatorEffectsPipeline];
            UInt index = 0;
            for (auto buffer :
                 {particles, properties, signalCells, neuralStates, cellFunctionGridHeads, cellFunctionGridEntries, detonatorActions, randomStates})
            {
                [encoder setBuffer:buffer offset:0 atIndex:index++];
            }
            [encoder setBytes:&detonatorParameters length:sizeof(detonatorParameters) atIndex:index];
            [encoder dispatchThreadgroups:MTLSizeMake(parameters.particleCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(DETONATOR_THREAD_COUNT, 1, 1)];
            [encoder endEncoding];
        }

        void gatherReadyConstructors(UInt ready)
        {
            if (ready == 0)
            {
                return;
            }
            auto bytes = (std::size_t(objectCapacity) + 1) * sizeof(UInt);
            if (constructorReadyIndices.length < bytes)
            {
                constructorReadyIndices = makeBuffer(bytes);
            }
            auto commands = makeCommandBuffer();
            encode(commands, markReadyConstructorFlagsPipeline, parameters.particleCount, {properties, cellStates, constructorCompleted});
            // Stable offsets retain the source order used by shared constructor and mutation state.
            encodePrefixScan(commands, constructorCompleted);
            encode(
                commands,
                gatherReadyConstructorIndicesPipeline,
                parameters.particleCount,
                {constructorCompleted, scanLevels.front().offsets, constructorReadyIndices});
            complete(commands);
            if (*static_cast<UInt const*>(constructorReadyIndices.contents) != ready)
            {
                throw std::logic_error("Metal ready constructor indices do not match the preparation count");
            }
        }

        void allocateConstructorGenomes(UInt ready)
        {
            if (!enableGenomeMutation || ready == 0)
            {
                return;
            }
            if (!std::isfinite(newLineageThreshold) || newLineageThreshold < 0)
            {
                throw std::invalid_argument("Invalid Metal mutation lineage threshold");
            }
            auto cells = static_cast<CellStateData const*>(cellStates.contents);
            auto creatures = static_cast<CreatureStateData const*>(creatureStates.contents);
            auto genomes = std::span(static_cast<GenomeStateData const*>(genomeStates.contents), genomeCount);
            std::vector<bool> selected(creatureCount);
            std::vector<GenomeMutationJob> jobs;
            auto random = static_cast<RandomState const*>(randomStates.contents);
            for (auto i : std::span(static_cast<UInt const*>(constructorReadyIndices.contents) + 1, ready))
            {
                auto const& cell = cells[i];
                if (cell.constructorReady == 0 || (cell.constructorGeneIndex != 0 && cell.constructorSeparation == 0) || cell.creatureIndex >= creatureCount
                    || selected.at(cell.creatureIndex))
                {
                    continue;
                }
                selected.at(cell.creatureIndex) = true;
                auto const& creature = creatures[cell.creatureIndex];
                if (creature.mutationState != BIOLOGY_NOT_MUTATED)
                {
                    continue;
                }
                auto found = std::ranges::find(genomes, creature.genomeId, &GenomeStateData::id);
                if (found == genomes.end() || found->geneStart != creature.geneStart || found->geneCount != creature.geneCount)
                {
                    throw std::runtime_error("Metal constructor refers to unknown genome metadata");
                }
                jobs.push_back({i, UInt(found - genomes.begin()), found->rates, random[i].state, random[i].increment});
            }
            auto mutationJobs = makeBuffer(std::max(std::size_t(1), jobs.size()) * sizeof(GenomeMutationJob));
            if (!jobs.empty())
            {
                std::memcpy(mutationJobs.contents, jobs.data(), jobs.size() * sizeof(GenomeMutationJob));
                if (std::ranges::any_of(genomeMetaMutationSigmas, [](float sigma) { return sigma > 0; }))
                {
                    GenomeMetaMutationParameters meta{UInt(jobs.size()), {}};
                    std::ranges::copy(genomeMetaMutationSigmas, meta.sigmas);
                    auto preview = makeCommandBuffer();
                    encodeArguments(preview, previewGenomeMetaMutationsPipeline, meta.count, {mutationJobs, genomeStates}, meta);
                    complete(preview);
                }
            }
            std::uint64_t newGenomes = genomeCount;
            std::uint64_t newGenes = genomeGeneCount;
            std::uint64_t newNodes = genomeNodeCount;
            std::uint64_t newEntries = genomeEntryCount;
            std::uint64_t sectionNodeCapacity = 0;
            std::uint64_t sectionGeneCapacity = 0;
            for (auto const& job : std::span(static_cast<GenomeMutationJob const*>(mutationJobs.contents), jobs.size()))
            {
                auto source = genomes[job.genomeIndex];
                source.rates = job.rates;
                auto found = &source;
                ++newGenomes;
                newGenes += found->geneCount;
                auto precedingNodes = newNodes;
                auto precedingEntries = newEntries;
                newNodes += found->nodeCount;
                newEntries += found->entryCount;
                if (found->rates.structural[0] > 0 || found->rates.structural[1] > 0)
                {
                    auto ranges = static_cast<ConstructorGeneData const*>(constructorGenes.contents);
                    for (UInt gene = 0; gene < found->geneCount; ++gene)
                    {
                        auto count = ranges[found->geneStart + gene].nodeCount;
                        auto additional = std::uint64_t(maximumMutatedGeneNodes(count, found->rates)) - count;
                        newNodes += additional;
                        newEntries += additional * MEMORY_ENTRY_LIMIT;
                    }
                }
                if (std::ranges::any_of(std::span(found->rates.structural, 4), [](float rate) { return rate > 0; }))
                {
                    newEntries += std::uint64_t(found->geneCount) * 2 * MEMORY_ENTRY_LIMIT;
                }
                if (found->rates.voidCell > 0 || found->rates.cellType > 0)
                {
                    auto ranges = static_cast<ConstructorGeneData const*>(constructorGenes.contents);
                    auto templates = static_cast<GenomeNodeTemplate const*>(genomeNodes.contents);
                    for (UInt gene = 0; gene < found->geneCount; ++gene)
                    {
                        auto range = ranges[found->geneStart + gene];
                        for (UInt node = 0; node < range.nodeCount; ++node)
                        {
                            auto type = templates[range.nodeStart + node].signal.type;
                            auto restore = found->rates.voidCell > 0 && node > 0 && node + 1u < range.nodeCount && type == SIGNAL_VOID_CELL;
                            auto change = found->rates.cellType > 0 && type != SIGNAL_VOID_CELL && type != SIGNAL_MEMORY_CELL;
                            if (restore || change)
                            {
                                newEntries += MEMORY_ENTRY_LIMIT;
                            }
                        }
                    }
                }
                if (found->rates.structural[4] > 0)
                {
                    std::uint64_t maximumNodes = 0;
                    auto ranges = static_cast<ConstructorGeneData const*>(constructorGenes.contents);
                    for (UInt gene = 0; gene < found->geneCount; ++gene)
                    {
                        maximumNodes += std::max(UInt(GENOME_MAX_MUTATED_NODES), ranges[found->geneStart + gene].nodeCount);
                    }
                    auto before = newNodes - precedingNodes;
                    newNodes += std::min(before * 2, maximumNodes) - before;
                    newEntries += newEntries - precedingEntries;
                    newEntries += std::uint64_t(found->geneCount) * 2 * MEMORY_ENTRY_LIMIT;
                }
                if (found->rates.structural[5] > 0)
                {
                    newEntries += std::uint64_t(found->geneCount) * 2 * MEMORY_ENTRY_LIMIT;
                }
                if (found->rates.structural[4] > 0 || found->rates.structural[5] > 0)
                {
                    sectionNodeCapacity = std::max(sectionNodeCapacity, newNodes - precedingNodes);
                    sectionGeneCapacity = std::max(sectionGeneCapacity, std::uint64_t(found->geneCount));
                    newEntries = std::min(newEntries, precedingEntries + (newNodes - precedingNodes) * MEMORY_ENTRY_LIMIT);
                }
                if (found->rates.structural[6] > 0 || found->rates.structural[7] > 0)
                {
                    auto ranges = static_cast<ConstructorGeneData const*>(constructorGenes.contents);
                    auto constructors = static_cast<ConstructorNodeData const*>(constructorNodes.contents);
                    std::vector<UInt> counts;
                    if (found->rates.structural[6] > 0)
                    {
                        counts.reserve(found->geneCount);
                        for (UInt gene = 0; gene < found->geneCount; ++gene)
                        {
                            counts.push_back(ranges[found->geneStart + gene].nodeCount);
                        }
                    }
                    auto before = newNodes - precedingNodes;
                    UInt repeatFactor = 1;
                    auto after =
                        maximumRepeatedGenomeNodes(counts, std::span(constructors + found->nodeStart, found->nodeCount), found->rates, before, &repeatFactor);
                    newNodes += after - before;
                    auto entries = (newEntries - precedingEntries) * repeatFactor + std::uint64_t(found->geneCount) * 2 * MEMORY_ENTRY_LIMIT;
                    newEntries = precedingEntries + std::min(entries, after * MEMORY_ENTRY_LIMIT);
                }
                auto addedGenes = maximumAddedGenomeGenes(found->geneCount, found->rates);
                auto maximumGenes = maximumExpandedGenomeGenes(found->geneCount, found->rates);
                newGenes += maximumGenes - found->geneCount;
                newNodes += addedGenes;
                newEntries += std::uint64_t(addedGenes) * MEMORY_ENTRY_LIMIT;
                if (found->rates.structural[9] > 0)
                {
                    newNodes += newNodes - precedingNodes;
                    newEntries += newEntries - precedingEntries;
                }
                if (found->rates.structural[11] > 0 && maximumGenes > 1)
                {
                    sectionNodeCapacity = std::max(sectionNodeCapacity, newNodes - precedingNodes);
                }
            }
            if (std::max({newGenomes, newGenes, newNodes, newEntries}) >= INVALID_INDEX)
            {
                throw std::length_error("Metal genome allocation exceeds the index limit");
            }
            UInt64 preceding = 0;
            for (auto buffer : {energySplitResult, radiationResult, inflowResult})
            {
                preceding += *static_cast<UInt const*>(buffer.contents);
            }
            auto first = nextEntityId != 0 && preceding <= std::numeric_limits<UInt64>::max() - nextEntityId ? nextEntityId + preceding : 0;
            auto count = newGenomes - genomeCount;
            if (count != 0 && (first == 0 || count - 1 > std::numeric_limits<UInt64>::max() - first))
            {
                throw std::runtime_error("Metal genome allocation exhausted entity IDs");
            }
            if (profileSteps)
            {
                std::uint64_t growthBytes = 0;
                auto accountGrowth = [&](id<MTLBuffer> buffer, std::uint64_t required, std::size_t size)
                {
                    if (required * size > buffer.length)
                    {
                        growthBytes += genomeReservationBytes(required, size);
                    }
                };
                accountGrowth(genomeStates, newGenomes, sizeof(GenomeStateData));
                accountGrowth(constructorGenes, newGenes, sizeof(ConstructorGeneData));
                accountGrowth(geneNodeCounts, newGenes, sizeof(UInt));
                accountGrowth(genomeGenes, newGenes, sizeof(GenomeGeneData));
                accountGrowth(constructorNodes, newNodes, sizeof(ConstructorNodeData));
                accountGrowth(genomeNodes, newNodes, sizeof(GenomeNodeTemplate));
                accountGrowth(genomeEntries, newEntries, sizeof(SignalEntryData));
                auto scratchBytes = std::max({std::uint64_t(1), newGenes * 3 + newNodes, newGenes * 4, sectionGeneCapacity * 9}) * sizeof(UInt)
                    + std::max(std::uint64_t(1), newEntries - genomeEntryCount) * sizeof(SignalEntryData)
                    + std::max(std::uint64_t(1), sectionNodeCapacity) * (sizeof(GenomeNodeTemplate) + sizeof(ConstructorNodeData));
                std::clog << "metal_genome_allocation_profile timestep=" << timestep << " parents=" << count << " node_capacity=" << newNodes
                          << " entry_capacity=" << newEntries << " growth_mib=" << double(growthBytes) / (1024 * 1024)
                          << " scratch_mib=" << double(scratchBytes) / (1024 * 1024) << std::endl;
            }
            auto grow = [&](id<MTLBuffer> __strong& buffer, std::uint64_t required, UInt previous, std::size_t size)
            {
                if (required * size <= buffer.length)
                {
                    return;
                }
                @autoreleasepool
                {
                    auto bytes = std::max(std::size_t(size), genomeReservationBytes(required, size));
                    if (bytes > buffer.length)
                    {
                        auto replacement = makeBuffer(std::size_t(bytes));
                        if (previous != 0)
                        {
                            auto growth = makeCommandBuffer();
                            auto blit = [growth blitCommandEncoder];
                            if (blit == nil)
                            {
                                throw std::runtime_error("Could not create the Metal genome growth encoder");
                            }
                            [blit copyFromBuffer:buffer sourceOffset:0 toBuffer:replacement destinationOffset:0 size:std::size_t(previous) * size];
                            [blit endEncoding];
                            complete(growth);
                        }
                        buffer = replacement;
                    }
                }
            };
            grow(genomeStates, newGenomes, genomeCount, sizeof(GenomeStateData));
            grow(constructorGenes, newGenes, genomeGeneCount, sizeof(ConstructorGeneData));
            grow(geneNodeCounts, newGenes, genomeGeneCount, sizeof(UInt));
            grow(genomeGenes, newGenes, genomeGeneCount, sizeof(GenomeGeneData));
            grow(constructorNodes, newNodes, genomeNodeCount, sizeof(ConstructorNodeData));
            grow(genomeNodes, newNodes, genomeNodeCount, sizeof(GenomeNodeTemplate));
            grow(genomeEntries, newEntries, genomeEntryCount, sizeof(SignalEntryData));
            auto commands = makeCommandBuffer();
            GenomeAllocationParameters arguments{
                parameters.particleCount,
                creatureCount,
                genomeCount,
                UInt(newGenomes),
                genomeGeneCount,
                UInt(newGenes),
                genomeNodeCount,
                UInt(newNodes),
                genomeEntryCount,
                UInt(newEntries),
                first,
                newLineageThreshold,
                nextLineageId,
                {},
                UInt(sectionNodeCapacity)};
            std::ranges::copy(customizationTransitions, arguments.customizationTransitions);
            std::memset(genomeAllocationResult.contents, 0, 8 * sizeof(UInt));
            auto graphScratch = makeBuffer(std::max({std::uint64_t(1), newGenes * 3 + newNodes, newGenes * 4, sectionGeneCapacity * 9}) * sizeof(UInt));
            auto mutableEntries = makeBuffer(std::max(std::uint64_t(1), newEntries - genomeEntryCount) * sizeof(SignalEntryData));
            auto sectionNodes = makeBuffer(std::max(std::uint64_t(1), sectionNodeCapacity) * sizeof(GenomeNodeTemplate));
            auto sectionConstructors = makeBuffer(std::max(std::uint64_t(1), sectionNodeCapacity) * sizeof(ConstructorNodeData));
            encodeArguments(
                commands,
                mutateConstructorGenomesPipeline,
                1,
                {cellStates,
                 creatureStates,
                 constructorGenes,
                 constructorNodes,
                 geneNodeCounts,
                 genomeGenes,
                 genomeNodes,
                 genomeEntries,
                 genomeStates,
                 genomeAllocationResult,
                 randomStates,
                 graphScratch,
                 mutableEntries,
                 sectionNodes,
                 sectionConstructors,
                 mutationJobs,
                 constructorReadyIndices},
                arguments);
            std::vector<float> previousMutations;
            if (collectStatistics)
            {
                previousMutations.reserve(creatureCount);
                for (UInt i = 0; i < creatureCount; ++i)
                {
                    previousMutations.push_back(creatures[i].accumulatedMutations);
                }
            }
            complete(commands);
            if (collectStatistics)
            {
                for (UInt i = 0; i < creatureCount; ++i)
                {
                    auto delta = creatures[i].accumulatedMutations - previousMutations.at(i);
                    auto& totals = lineageEventTotals[creatures[i].lineageId];
                    totals.lineageId = creatures[i].lineageId;
                    totals.totalMutations += delta;
                }
            }
            std::array<UInt, 8> result{};
            std::memcpy(result.data(), genomeAllocationResult.contents, sizeof(result));
            if (result.at(4) != 0)
            {
                throw std::runtime_error("Metal genome allocation failed with error " + std::to_string(result.at(4)));
            }
            nextLineageId += result.at(5);
            genomeCount += result.at(0);
            genomeGeneCount += result.at(1);
            genomeNodeCount += result.at(2);
            genomeEntryCount += result.at(3);
            if (result.at(0) != 0)
            {
                maxObjectId = std::max(maxObjectId, first + result.at(0) - 1u);
                nextEntityId += result.at(0);
            }
        }

        void reserveSensorStateStorage(UInt objectCount, UInt additional)
        {
            auto previous = *static_cast<PackedCellStorageHeader const*>(sensorCells.contents);
            auto required = std::uint64_t(previous.slotCount) + (additional > freeSensorStateIndices.size()
                ? additional - freeSensorStateIndices.size() : 0);
            if (required >= INVALID_INDEX)
            {
                throw std::length_error("Metal sensor state growth exceeds the index limit");
            }
            auto objects = std::max(objectCount, previous.objectCapacity);
            auto slots = previous.slotCapacity;
            if (required > slots)
            {
                auto spare = std::max(std::uint64_t(1), std::min(std::uint64_t(slots) / 4, std::uint64_t(65536)));
                slots = UInt(std::min(std::uint64_t(INVALID_INDEX - 1), std::max(required, std::uint64_t(slots) + spare)));
            }
            if (objects == previous.objectCapacity && slots == previous.slotCapacity)
            {
                return;
            }
            auto offset = (std::uint64_t(PACKED_CELL_HEADER_WORDS) + objects + 1) & ~std::uint64_t(1);
            auto bytes = offset * sizeof(UInt) + std::size_t(slots) * sizeof(SensorCellData);
            if (offset > INVALID_INDEX)
            {
                throw std::length_error("Metal sensor index storage exceeds the index limit");
            }
            auto replacement = makeBuffer(bytes);
            auto header = static_cast<PackedCellStorageHeader*>(replacement.contents);
            *header = {UInt(offset), previous.slotCount, slots, objects};
            auto randomReplacement = sensorRandomStates;
            if (enableSensors && slots > previous.slotCapacity)
            {
                randomReplacement = makeBuffer(std::size_t(slots) * sizeof(RandomState));
            }
            auto commands = makeCommandBuffer();
            auto blit = [commands blitCommandEncoder];
            if (blit == nil)
            {
                throw std::runtime_error("Could not create a Metal sensor storage growth encoder");
            }
            auto indicesBytes = std::size_t(parameters.particleCount) * sizeof(UInt);
            if (indicesBytes != 0)
            {
                [blit copyFromBuffer:sensorCells sourceOffset:sizeof(PackedCellStorageHeader)
                    toBuffer:replacement destinationOffset:sizeof(PackedCellStorageHeader) size:indicesBytes];
            }
            [blit copyFromBuffer:sensorCells sourceOffset:std::size_t(previous.dataOffsetWords) * sizeof(UInt)
                toBuffer:replacement destinationOffset:offset * sizeof(UInt) size:std::size_t(previous.slotCount) * sizeof(SensorCellData)];
            if (randomReplacement != sensorRandomStates)
            {
                [blit copyFromBuffer:sensorRandomStates sourceOffset:0 toBuffer:randomReplacement destinationOffset:0
                    size:std::size_t(previous.slotCount) * sizeof(RandomState)];
            }
            [blit endEncoding];
            complete(commands);
            sensorCells = replacement;
            sensorRandomStates = randomReplacement;
        }

        void reserveBirthSensorStates(UInt count)
        {
            reserveSensorStateStorage(objectCapacity, count);
            auto header = static_cast<PackedCellStorageHeader*>(sensorCells.contents);
            auto indices = reinterpret_cast<UInt*>(header + 1);
            for (UInt i = 0; i < count; ++i)
            {
                UInt slot;
                if (freeSensorStateIndices.empty())
                {
                    slot = header->slotCount++;
                }
                else
                {
                    slot = freeSensorStateIndices.back();
                    freeSensorStateIndices.pop_back();
                }
                indices[parameters.particleCount + i] = slot;
            }
        }

        void releaseUnusedBirthSensorStates(UInt reserved, UInt born)
        {
            auto header = static_cast<PackedCellStorageHeader*>(sensorCells.contents);
            auto indices = reinterpret_cast<UInt*>(header + 1);
            auto values = reinterpret_cast<SensorCellData const*>(static_cast<UInt const*>(sensorCells.contents) + header->dataOffsetWords);
            auto signals = static_cast<SignalCellData const*>(signalCells.contents);
            SensorCellData defaults;
            auto zero = std::bit_cast<SensorCellData>(std::array<std::byte, sizeof(SensorCellData)>{});
            for (UInt i = 0; i < reserved; ++i)
            {
                auto object = parameters.particleCount + i;
                auto slot = indices[object];
                if (slot < PACKED_CELL_SHARED_SLOTS || slot >= header->slotCount)
                {
                    throw std::runtime_error("Metal constructor has an invalid sensor slot");
                }
                UInt shared = INVALID_INDEX;
                if (i >= born)
                {
                    shared = PACKED_CELL_DEFAULT_SLOT;
                }
                else if (signals[object].type != SIGNAL_SENSOR_CELL)
                {
                    if (std::memcmp(values + slot, &defaults, sizeof(defaults)) == 0)
                    {
                        shared = PACKED_CELL_DEFAULT_SLOT;
                    }
                    else if (std::memcmp(values + slot, &zero, sizeof(zero)) == 0)
                    {
                        shared = PACKED_CELL_ZERO_SLOT;
                    }
                }
                if (shared != INVALID_INDEX)
                {
                    indices[object] = shared;
                    freeSensorStateIndices.push_back(slot);
                }
            }
        }

        void reserveBirthNeuralNetworks(UInt count)
        {
            auto additional = std::size_t(count) > freeNeuralNetworkIndices.size() ? std::size_t(count) - freeNeuralNetworkIndices.size() : 0;
            auto required = std::uint64_t(neuralNetworkCount) + additional;
            if (required >= INVALID_INDEX)
            {
                throw std::length_error("Metal neural network growth exceeds the index limit");
            }
            if (required > neuralNetworkCapacity)
            {
                auto spare = std::max(std::uint64_t(1), std::min(std::uint64_t(neuralNetworkCapacity) / 4, std::uint64_t(65536)));
                auto capacity = UInt(std::min(std::uint64_t(INVALID_INDEX - 1), std::max(required, std::uint64_t(neuralNetworkCapacity) + spare)));
                auto replacement = makeBuffer(std::size_t(capacity) * sizeof(NeuralNetworkData));
                auto commands = makeCommandBuffer();
                auto blit = [commands blitCommandEncoder];
                if (blit == nil)
                {
                    throw std::runtime_error("Could not create a Metal neural network growth encoder");
                }
                [blit copyFromBuffer:neuralNetworks sourceOffset:0 toBuffer:replacement destinationOffset:0
                               size:std::size_t(neuralNetworkCount) * sizeof(NeuralNetworkData)];
                [blit endEncoding];
                complete(commands);
                neuralNetworks = replacement;
                neuralNetworkCapacity = capacity;
            }
            if (birthNeuralNetworkIndices.length < std::size_t(count) * sizeof(UInt))
            {
                birthNeuralNetworkIndices = makeBuffer(std::size_t(count) * sizeof(UInt));
            }
            auto indices = static_cast<UInt*>(birthNeuralNetworkIndices.contents);
            for (UInt i = 0; i < count; ++i)
            {
                if (freeNeuralNetworkIndices.empty())
                {
                    indices[i] = neuralNetworkCount++;
                }
                else
                {
                    indices[i] = freeNeuralNetworkIndices.back();
                    freeNeuralNetworkIndices.pop_back();
                }
            }
        }

        void constructCells(UInt ready, UInt memoryCount)
        {
            if (ready == 0)
            {
                return;
            }
            reserveObjectCapacity(ready);
            reserveFunctionCapacity(ready);
            auto requiredEntries = std::uint64_t(signalEntryCount) + std::uint64_t(memoryCount) * MEMORY_ENTRY_LIMIT;
            if (requiredEntries >= INVALID_INDEX)
            {
                throw std::length_error("Metal constructor memory exceeds the index limit");
            }
            if (requiredEntries * sizeof(SignalEntryData) > signalEntries.length)
            {
                auto replacement = makeBuffer(std::size_t(requiredEntries) * sizeof(SignalEntryData));
                auto growth = makeCommandBuffer();
                auto blit = [growth blitCommandEncoder];
                if (blit == nil)
                {
                    throw std::runtime_error("Could not create a Metal constructor memory growth encoder");
                }
                if (signalEntryCount != 0)
                {
                    [blit copyFromBuffer:signalEntries
                             sourceOffset:0
                                 toBuffer:replacement
                        destinationOffset:0
                                     size:std::size_t(signalEntryCount) * sizeof(SignalEntryData)];
                }
                [blit endEncoding];
                complete(growth);
                signalEntries = replacement;
            }
            UInt64 preceding = 0;
            for (auto buffer : {energySplitResult, radiationResult, inflowResult})
            {
                preceding += *static_cast<UInt const*>(buffer.contents);
            }
            auto first = nextEntityId != 0 && preceding <= std::numeric_limits<UInt64>::max() - nextEntityId ? nextEntityId + preceding : 0;
            ConstructorBirthParameters arguments{};
            arguments.functions = constructorParameters;
            arguments.firstId = first;
            arguments.randomSeed = randomSeed;
            std::ranges::copy(constructorConnectingDistance, arguments.connectingDistance);
            arguments.objectCapacity = objectCapacity;
            arguments.entryStart = signalEntryCount;
            arguments.entryCapacity = UInt(requiredEntries);
            arguments.sensorCount = sensorCount;
            arguments.creatureCapacity = creatureCapacity;
            arguments.featureFlags = (enableRadiation ? UInt(BIRTH_RADIATION) : 0u) | (enableSensors ? UInt(BIRTH_SENSORS) : 0u)
                | (hasAttackers() ? UInt(BIRTH_ATTACKERS) : 0u) | (hasInjectors() ? UInt(BIRTH_INJECTORS) : 0u) | (hasMuscles() ? UInt(BIRTH_MUSCLES) : 0u)
                | (enableInstantCellRemoval ? UInt(BIRTH_REMOVAL) : 0u) | (enableVoids ? UInt(BIRTH_VOIDS) : 0u)
                | (enableReconnectors && uploadedReconnectors ? UInt(BIRTH_RECONNECTORS) : 0u);
            std::memset(constructorBirthResult.contents, 0, sizeof(constructorBirthCounts));
            reserveBirthNeuralNetworks(ready);
            reserveBirthSensorStates(ready);
            auto commands = makeCommandBuffer();
            encodeArguments(
                commands,
                constructSameCreatureCellsPipeline,
                1,
                {particles,
                 properties,
                 connections,
                 cellStates,
                 creatureStates,
                 objectEnergies,
                 neuralNetworks,
                 neuralStates,
                 signalCells,
                 signalEntries,
                 sensorCells,
                 muscleCells,
                 randomStates,
                 constructorGenes,
                 genomeGenes,
                 genomeNodes,
                 genomeEntries,
                 cellFunctionGridHeads,
                 cellFunctionGridEntries,
                 deletionFlags,
                 constructorBirthResult,
                 addedConnections,
                 sensorIndices,
                 sensorDetections,
                 constructorRequests,
                 constructorReadyIndices,
                 neuralNetworkIndices,
                 birthNeuralNetworkIndices},
                arguments);
            complete(commands);
            std::memcpy(constructorBirthCounts.data(), constructorBirthResult.contents, sizeof(constructorBirthCounts));
            if (constructorBirthCounts.at(0) > ready)
            {
                throw std::runtime_error("Metal construction exceeds reserved neural network slots");
            }
            releaseUnusedBirthSensorStates(ready, constructorBirthCounts.at(0));
            auto birthNetworks = static_cast<UInt const*>(birthNeuralNetworkIndices.contents);
            for (UInt i = constructorBirthCounts.at(0); i < ready; ++i)
            {
                freeNeuralNetworkIndices.push_back(birthNetworks[i]);
            }
            constructorBirthError = constructorBirthCounts.at(2);
            auto consumed = constructorBirthCounts.at(13);
            if (consumed != 0)
            {
                maxObjectId = std::max(maxObjectId, first + consumed - 1u);
                nextEntityId += consumed;
            }
            signalEntryCount += constructorBirthCounts.at(1);
            if (collectStatistics)
            {
                auto creatures = static_cast<CreatureStateData const*>(creatureStates.contents);
                for (UInt i = creatureCount; i < creatureCount + constructorBirthCounts.at(10); ++i)
                {
                    auto& totals = lineageEventTotals[creatures[i].lineageId];
                    totals.lineageId = creatures[i].lineageId;
                    ++totals.numCreatedCreatures;
                }
            }
            creatureCount += constructorBirthCounts.at(10);
            sensorDetectionScanLevels = makeScanLevels(creatureCount);
            commands = makeCommandBuffer();
            encodeArguments(
                commands,
                initializeConstructorBirthStatePipeline,
                constructorBirthCounts.at(0),
                {objectEnergies,
                 signalCells,
                 randomStates,
                 removalRandomStates,
                 radiationRandomStates,
                 sensorRandomStates,
                 attackerRandomStates,
                 injectorRandomStates,
                 muscleRandomStates,
                 attackerResults,
                 injectorResults,
                 muscleResults,
                 densities,
                 sphResults,
                 boundaryForces,
                 initialAccelerations,
                 updatedAccelerations,
                 forceDecayFlags,
                 connectionLocks,
                 voidExecuted,
                 reconnectorTargets,
                 sensorCells},
                arguments);
            complete(commands);
        }

        void publishConstructedCells()
        {
            parameters.particleCount += constructorBirthCounts.at(0);
            parameters.connectionCount = parameters.particleCount * CONNECTION_LIMIT;
            parameters.fusionCandidateCapacity = enableFusion ? 1000 + parameters.particleCount / 2 : 0;
            scanLevels = makeScanLevels(parameters.particleCount);
            sensorCount += constructorBirthCounts.at(3);
            attackerCount += constructorBirthCounts.at(4);
            injectorCount += constructorBirthCounts.at(5);
            muscleCount += constructorBirthCounts.at(6);
            communicationSenders += constructorBirthCounts.at(7);
            communicationReceivers += constructorBirthCounts.at(8);
            communicationRange = std::max(communicationRange, constructorBirthCounts.at(9));
        }

        id<MTLCommandBuffer> encodeConstructorPreparation(id<MTLCommandBuffer> commands)
        {
            if (!enableConstructorPreparation || parameters.particleCount == 0)
            {
                return commands;
            }
            constructorParameters.biology = {parameters, timestep, creatureCount, 0};
            std::memset(constructorRequests.contents, 0, CONSTRUCTOR_REQUEST_COUNT * sizeof(UInt));
            encode(commands, resetConstructorPreparationPipeline, parameters.particleCount, {cellStates, constructorCompleted});
            auto previous = parameters.particleCount;
            for (;;)
            {
                encode(commands, clearFrictionPipeline, 1, {constructorRemaining});
                encodeArguments(
                    commands,
                    prepareConstructorsPipeline,
                    parameters.particleCount,
                    {particles,
                     properties,
                     connections,
                     cellStates,
                     creatureStates,
                     objectEnergies,
                     neuralStates,
                     constructorGenes,
                     constructorNodes,
                     constructorCompleted,
                     constructorRemaining,
                     constructorRequests,
                     genomeNodes},
                    constructorParameters);
                complete(commands);
                UInt remaining = 0;
                std::memcpy(&remaining, constructorRemaining.contents, sizeof(UInt));
                if (remaining == 0)
                {
                    break;
                }
                if (remaining >= previous)
                {
                    throw std::runtime_error("Metal constructor inflow claims failed to make progress");
                }
                previous = remaining;
                commands = makeCommandBuffer();
            }
            std::array<UInt, CONSTRUCTOR_REQUEST_COUNT> requests{};
            std::memcpy(requests.data(), constructorRequests.contents, sizeof(requests));
            if (enableSameCreatureConstruction)
            {
                if (requests.at(CONSTRUCTOR_UNSUPPORTED_COUNT) != 0)
                {
                    throw std::runtime_error("Metal offspring construction requires enabled cloning and an already mutated parent genome");
                }
                gatherReadyConstructors(requests.at(CONSTRUCTOR_READY_COUNT));
                allocateConstructorGenomes(requests.at(CONSTRUCTOR_READY_COUNT));
                if (enableGenomeMutation && requests.at(CONSTRUCTOR_READY_COUNT) != 0)
                {
                    static_cast<UInt*>(constructorRequests.contents)[CONSTRUCTOR_READY_MEMORY_COUNT] = 0;
                    auto capacity = makeCommandBuffer();
                    encodeArguments(
                        capacity,
                        countConstructorBirthMemoryPipeline,
                        parameters.particleCount,
                        {particles, connections, properties, objectEnergies, cellStates, creatureStates, constructorGenes, genomeNodes, constructorRequests},
                        constructorParameters);
                    complete(capacity);
                    std::memcpy(requests.data(), constructorRequests.contents, sizeof(requests));
                }
                constructCells(requests.at(CONSTRUCTOR_READY_COUNT), requests.at(CONSTRUCTOR_READY_MEMORY_COUNT));
                std::memcpy(requests.data(), constructorRequests.contents, sizeof(requests));
            }
            double total = 0;
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                total += float(requests.at(color)) * constructorParameters.inflowRates[color];
            }
            auto ledger = static_cast<BudgetState*>(budgetState.contents);
            auto pool = std::bit_cast<double>(ledger->energy);
            auto unlimited = pool == double(std::numeric_limits<float>::max());
            auto factor = total > 0 && pool > 0 ? (unlimited ? 1.0 : std::min(1.0, pool / total)) : 0.0;
            auto grants = constructorParameters;
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                grants.inflowRates[color] = float(double(constructorParameters.inflowRates[color]) * factor);
            }
            if (factor > 0 && !unlimited)
            {
                ledger->energy = std::bit_cast<UInt64>(std::max(0.0, pool - total));
            }
            commands = makeCommandBuffer();
            encodeArguments(commands, provideConstructorInflowPipeline, parameters.particleCount, {cellStates, properties}, grants);
            return commands;
        }

        id<MTLCommandBuffer> encodeCellFunctions(id<MTLCommandBuffer> commands)
        {
            if (parameters.particleCount == 0 || (!forceCellFunctionExecution && timestep % CELL_FUNCTION_INTERVAL != 0))
            {
                return commands;
            }
            cellFunctionParameters.physics = parameters;
            cellFunctionParameters.communicationRange = communicationRange;
            cellFunctionParameters.padding = 0;
            auto detailedFunctions = !configuration.previewSimulation || configuration.detailedPreviewSimulation;
            if (enableNeuralSignals && detailedFunctions)
            {
                encodeArguments(
                    commands,
                    calculateNeuralSignalsPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, cellStates, objectEnergies, neuralNetworks, neuralStates, futureNeuralActivity, neuralNetworkIndices},
                    cellFunctionParameters);
                encodeArguments(
                    commands,
                    applyNeuralSignalsPipeline,
                    parameters.particleCount,
                    {properties, cellStates, neuralStates, futureNeuralActivity},
                    cellFunctionParameters);
            }
            if (executeDetonators())
            {
                detonatorParameters.physics = parameters;
                encodeArguments(
                    commands,
                    collectDetonatorsPipeline,
                    parameters.particleCount,
                    {properties, cellStates, signalCells, neuralStates, detonatorActions},
                    detonatorParameters);
            }
            if (enableCellEvents)
            {
                encodeArguments(commands, updateCellEventsPipeline, parameters.particleCount, {particles, properties, neuralStates}, cellFunctionParameters);
            }
            if (enableSignalCellFunctions && detailedFunctions)
            {
                encodeArguments(
                    commands, processGeneratorsPipeline, parameters.particleCount, {properties, cellStates, signalCells, neuralStates}, cellFunctionParameters);
            }
            commands = encodeConstructorPreparation(commands);
            encodeInjectors(commands);
            if (hasInjectors())
            {
                complete(commands);
                std::array<UInt, 4> counts{};
                std::memcpy(counts.data(), injectorResult.contents, sizeof(counts));
                auto added = counts.at(1) == 0 ? counts.at(2) : 0u;
                if (std::uint64_t(creatureCount) + added > creatureCapacity)
                {
                    throw std::runtime_error("Metal injection exceeds reserved creature storage");
                }
                if (added != 0)
                {
                    creatureCount += added;
                    sensorDetectionScanLevels = makeScanLevels(creatureCount);
                }
                commands = makeCommandBuffer();
            }
            encodeSensors(commands);
            encodeSensorDetectionIndex(commands);
            encodeAttackers(commands);
            if (enableDepots)
            {
                encodeArguments(
                    commands,
                    processDepotsPipeline,
                    parameters.particleCount,
                    {properties, cellStates, signalCells, objectEnergies, neuralStates},
                    cellFunctionParameters);
            }
            if (detailedFunctions)
            {
                encodeMuscles(commands);
            }
            if (collectStatistics && (hasAttackers() || hasMuscles()))
            {
                complete(commands);
                auto cells = static_cast<CellStateData const*>(cellStates.contents);
                auto creatures = static_cast<CreatureStateData const*>(creatureStates.contents);
                auto attacks = static_cast<AttackerResult const*>(attackerResults.contents);
                auto muscles = static_cast<MuscleResult const*>(muscleResults.contents);
                for (UInt i = 0; i < parameters.particleCount; ++i)
                {
                    if (cells[i].creatureIndex >= creatureCount)
                    {
                        continue;
                    }
                    auto attackedEnergy = hasAttackers() ? attacks[i].transferredEnergy : 0.0f;
                    auto activity = hasMuscles() && detailedFunctions ? muscles[i].activity : 0.0f;
                    if (attackedEnergy != 0 || activity != 0)
                    {
                        auto lineageId = creatures[cells[i].creatureIndex].lineageId;
                        auto& totals = lineageEventTotals[lineageId];
                        totals.lineageId = lineageId;
                        totals.totalAttackedEnergy += attackedEnergy;
                        totals.totalMuscleActivity += activity;
                    }
                }
                commands = makeCommandBuffer();
            }
            encodeReconnectors(commands);
            encodeDetonatorEffects(commands);
            if (enableDigestorConversion)
            {
                encodeArguments(
                    commands, convertDigestorEnergyPipeline, parameters.particleCount, {properties, cellStates, objectEnergies}, cellFunctionParameters);
            }
            if (enableSignalCellFunctions && !configuration.previewSimulation)
            {
                encodeArguments(
                    commands,
                    processMemoryCellsPipeline,
                    parameters.particleCount,
                    {properties, cellStates, signalCells, signalEntries, neuralStates},
                    cellFunctionParameters);
            }
            if (enableCommunication && communicationSenders != 0 && communicationReceivers != 0)
            {
                rebuildGrid(commands);
                encodeArguments(
                    commands,
                    receiveCommunicationSignalsPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, cellStates, creatureStates, signalCells, neuralStates, gridHeads, gridEntries},
                    cellFunctionParameters);
            }
            if (enableVoids && detailedFunctions)
            {
                encodeArguments(
                    commands,
                    processVoidsPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, cellStates, signalCells, objectEnergies, voidExecuted},
                    cellFunctionParameters);
                encodeArguments(
                    commands,
                    restoreVoidMusclesPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, signalCells, muscleCells, voidExecuted},
                    cellFunctionParameters);
            }
            if (constructorBirthCounts.at(0) != 0)
            {
                complete(commands);
                publishConstructedCells();
                commands = makeCommandBuffer();
            }
            return commands;
        }

        void encodeCellBiology(id<MTLCommandBuffer> commands)
        {
            if (!enableCellStates || parameters.particleCount == 0)
            {
                return;
            }
            BiologyParameters arguments{parameters, timestep, creatureCount, 0};
            if (timestep % BIOLOGY_UPDATE_INTERVAL == 0)
            {
                encodeArguments(commands, prepareCreatureHeadsPipeline, creatureCount, {creatureStates}, arguments);
                encodeArguments(
                    commands,
                    confirmConstructorOffspringPipeline,
                    parameters.particleCount,
                    {particles, properties, connections, objectEnergies, cellStates, creatureStates},
                    arguments);
            }
            encodeArguments(
                commands,
                proposeCellStatesPipeline,
                parameters.particleCount,
                {particles, properties, connections, cellStates, creatureStates, futureCellStates, signalCells, muscleCells},
                arguments);
            if (timestep % BIOLOGY_UPDATE_INTERVAL == 0)
            {
                encodeArguments(commands, advanceCreatureHeadsPipeline, creatureCount, {creatureStates}, arguments);
            }
            encodeArguments(
                commands,
                applyCellStatesPipeline,
                parameters.particleCount,
                {properties, cellStates, futureCellStates, creatureStates, objectEnergies},
                arguments);
            encodeArguments(commands, applyCellHeadsPipeline, parameters.particleCount, {properties, cellStates, futureCellStates, creatureStates}, arguments);
        }

        void encodeFriction(id<MTLCommandBuffer> commands)
        {
            if (!usesConnectionSlots() && timestep % 3 == 0)
            {
                for (auto const& batch : frictionBatches)
                {
                    parameters.frictionPairStart = batch.start;
                    parameters.frictionPairCount = batch.count;
                    encode(commands, innerFrictionPipeline, batch.count, {particles, frictionPairs, connections});
                }
            }
            if (parameters.friction != 0 || parameters.layerCount != 0)
            {
                encode(commands, frictionPipeline, parameters.particleCount, {particles, layers});
            }
        }

        void applyDynamicInnerFriction()
        {
            std::memset(frictionCompleted.contents, 0, std::size_t(parameters.connectionCount) * sizeof(UInt));
            auto previousRemaining = parameters.connectionCount;
            for (;;)
            {
                auto commands = makeCommandBuffer();
                for (UInt i = 0; i < 8; ++i)
                {
                    encode(commands, clearFrictionPipeline, 1, {frictionRemaining});
                    encode(
                        commands,
                        dynamicFrictionPipeline,
                        parameters.connectionCount,
                        {particles, connections, connectionLocks, frictionCompleted, frictionRemaining});
                }
                complete(commands);
                graphUpdateStats.frictionDispatches += 8;
                UInt remaining = 0;
                std::memcpy(&remaining, frictionRemaining.contents, sizeof(UInt));
                if (remaining == 0)
                {
                    return;
                }
                if (remaining >= previousRemaining)
                {
                    throw std::runtime_error("Metal dynamic friction failed to make progress");
                }
                previousRemaining = remaining;
            }
        }

        void encodeRigidGroups(id<MTLCommandBuffer> commands, id<MTLComputePipelineState> pipeline, std::initializer_list<id<MTLBuffer>> buffers)
        {
            auto encoder = [commands computeCommandEncoder];
            if (encoder == nil)
            {
                throw std::runtime_error("Could not create a Metal rigidity reduction encoder");
            }
            [encoder setComputePipelineState:pipeline];
            NSUInteger index = 0;
            for (auto buffer : buffers)
            {
                [encoder setBuffer:buffer offset:0 atIndex:index++];
            }
            [encoder setBytes:&parameters length:sizeof(parameters) atIndex:index];
            [encoder dispatchThreadgroupsWithIndirectBuffer:rigidIndirectArguments
                                       indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(rigidityGroupWidth, 1, 1)];
            [encoder endEncoding];
        }

        void encodeRigidity(id<MTLCommandBuffer> commands)
        {
            if (!enableRigidity || timestep % 3 != 0 || parameters.particleCount == 0)
            {
                return;
            }
            encode(
                commands,
                rigidityInitPipeline,
                parameters.particleCount,
                {properties, rigidLabels, rigidCounts, rigidBoundaries, rigidClusters, rigidIndirectArguments});
            for (UInt i = 0; i < 3; ++i)
            {
                encode(commands, rigidityPropagationPipeline, parameters.particleCount, {particles, properties, connections, rigidLabels});
            }
            encode(commands, rigidityCountPipeline, parameters.particleCount, {particles, rigidLabels, rigidCounts, rigidBoundaries});
            encodePrefixScan(commands, rigidCounts);
            encode(commands, incomingRangePipeline, parameters.particleCount, {rigidCounts, scanLevels.front().offsets, rigidRanges});
            encode(commands, rigidityScatterPipeline, parameters.particleCount, {rigidLabels, rigidCounts, rigidRanges, rigidMembers});
            encode(commands, rigidityTasksPipeline, parameters.particleCount, {rigidRanges, rigidTasks, rigidIndirectArguments});
            encode(commands, rigiditySmallPipeline, parameters.particleCount, {particles, rigidRanges, rigidMembers, rigidBoundaries, rigidClusters});
            encodeRigidGroups(commands, rigidityMeansPipeline, {particles, rigidRanges, rigidMembers, rigidTasks, rigidBoundaries, rigidClusters});
            encodeRigidGroups(commands, rigidityAngularPipeline, {particles, rigidRanges, rigidMembers, rigidTasks, rigidClusters});
            encode(commands, rigidityApplyPipeline, parameters.particleCount, {particles, rigidLabels, rigidClusters, layers});
            hasRigidityResult = true;
            lastRigidityTimestep = timestep;
        }

        void complete(id<MTLCommandBuffer> commands)
        {
            auto start = profileSteps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted)
            {
                throw metalError("Execute Metal physics kernels", commands.error);
            }
            if (profileSteps)
            {
                profileWaitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                ++profileCommandBuffers;
                auto gpuStart = commands.GPUStartTime;
                auto gpuEnd = commands.GPUEndTime;
                if (gpuStart > 0 && gpuEnd >= gpuStart)
                {
                    profileGpuSeconds += gpuEnd - gpuStart;
                    ++profileTimedBuffers;
                }
            }
        }
    };

    MetalPhysics::MetalPhysics(PhysicsSettings const& settings)
    {
        @autoreleasepool
        {
            _impl = std::make_unique<Impl>(settings);
        }
    }

    MetalPhysics::~MetalPhysics() = default;

    std::string MetalPhysics::getDeviceName() const
    {
        return _impl->device.name.UTF8String;
    }

    std::string MetalPhysics::getDefaultDeviceName()
    {
        @autoreleasepool
        {
            auto device = MTLCreateSystemDefaultDevice();
            if (device == nil)
            {
                throw std::runtime_error("No Metal device is available");
            }
            return device.name.UTF8String;
        }
    }

    void MetalPhysics::updateSettings(PhysicsSettings const& settings)
    {
        @autoreleasepool
        {
            _impl->updateSettings(settings);
        }
    }

    void MetalPhysics::setTimestep(std::uint64_t value)
    {
        _impl->timestep = value;
    }

    std::vector<LineageEventTotals> MetalPhysics::getLineageEventTotals() const
    {
        std::vector<LineageEventTotals> result;
        result.reserve(_impl->lineageEventTotals.size());
        for (auto const& [lineageId, totals] : _impl->lineageEventTotals)
        {
            result.push_back(totals);
        }
        std::ranges::sort(result, {}, &LineageEventTotals::lineageId);
        return result;
    }

    std::uint64_t MetalPhysics::getTimestep() const
    {
        return _impl->timestep;
    }

    void MetalPhysics::setParticles(
        std::span<Particle const> particles,
        std::span<Connection const> connections,
        std::span<ParticleProperties const> properties,
        std::span<ObjectEnergy const> objectEnergies,
        std::span<CellStateData const> cellStates,
        std::span<CreatureStateData const> creatureStates,
        std::span<NeuralNetworkData const> neuralNetworks,
        std::span<NeuralStateData const> neuralStates,
        std::span<SignalCellData const> signalCells,
        std::span<SignalEntryData const> signalEntries,
        std::span<SensorCellData const> sensorCells,
        std::span<UInt const> geneNodeCounts,
        std::span<MuscleCellData const> muscleCells,
        std::span<ConstructorGeneData const> constructorGenes,
        std::span<ConstructorNodeData const> constructorNodes,
        std::span<GenomeGeneData const> genomeGenes,
        std::span<GenomeNodeTemplate const> genomeNodes,
        std::span<SignalEntryData const> genomeEntries,
        std::span<GenomeStateData const> genomeStates,
        std::span<std::uint64_t const> objectIds)
    {
        @autoreleasepool
        {
            _impl->upload(
                particles,
                connections,
                properties,
                objectEnergies,
                cellStates,
                creatureStates,
                neuralNetworks,
                neuralStates,
                signalCells,
                signalEntries,
                sensorCells,
                geneNodeCounts,
                muscleCells,
                constructorGenes,
                constructorNodes,
                genomeGenes,
                genomeNodes,
                genomeEntries,
                genomeStates,
                objectIds);
        }
    }

    void MetalPhysics::appendScene(SceneBuffers buffers)
    {
        appendSceneImpl(std::move(buffers), false, {});
    }

    void MetalPhysics::appendImportedScene(SceneBuffers buffers, std::span<UInt const> creatures)
    {
        if (!_impl->importingScene)
        {
            throw std::logic_error("No Metal scene import is active");
        }
        appendSceneImpl(std::move(buffers), true, creatures);
    }

    void MetalPhysics::appendSceneImpl(SceneBuffers buffers, bool reuseMetadata, std::span<UInt const> creatureIndices)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto oldSensors = reuseMetadata ? std::vector<UInt>{} : state.editedSensorOrder();
            std::vector<Float2> positions;
            positions.reserve(buffers.particles.size());
            for (auto const& particle : buffers.particles)
            {
                positions.push_back(particle.position);
            }
            std::vector<Float2> energyPositions;
            energyPositions.reserve(buffers.energies.size());
            for (auto const& energy : buffers.energies)
            {
                energyPositions.push_back(energy.position);
            }
            MetalPhysics staging(state.editValidationSettings());
            staging.setScene(std::move(buffers));
            auto& added = *staging._impl;
            auto count = added.parameters.particleCount;
            auto first = state.parameters.particleCount;
            auto nextCount = Impl::addEditCount(first, count);
            auto nextEnergies = Impl::addEditCount(state.energyCount, added.energyCount);
            if (!state.usesConnectionSlots() || nextCount > (INVALID_INDEX - 1u) / CONNECTION_LIMIT)
            {
                throw std::invalid_argument("Incremental Metal creation requires mutable connection slots within the index limit");
            }
            auto checkIds = [&]<typename Existing, typename Incoming>(id<MTLBuffer> oldBuffer, UInt oldCount, id<MTLBuffer> newBuffer, UInt newCount)
            {
                std::unordered_set<UInt64> ids;
                auto incoming = static_cast<Incoming const*>(newBuffer.contents);
                for (UInt i = 0; i < newCount; ++i)
                {
                    if (state.nextEntityId == 0 || incoming[i].id < state.nextEntityId)
                    {
                        ids.insert(incoming[i].id);
                    }
                }
                if (!ids.empty())
                {
                    auto existing = static_cast<Existing const*>(oldBuffer.contents);
                    for (UInt i = 0; i < oldCount; ++i)
                    {
                        if (ids.contains(existing[i].id))
                        {
                            throw std::invalid_argument("Incremental Metal creation contains an existing entity ID");
                        }
                    }
                }
            };
            if (!reuseMetadata)
            {
                checkIds.template operator()<ObjectEnergy, ObjectEnergy>(state.objectEnergies, first, added.objectEnergies, count);
                checkIds.template operator()<EnergyMetadata, EnergyMetadata>(state.energyMetadata, state.energyCount, added.energyMetadata, added.energyCount);
                checkIds.template operator()<EnergyMetadata, ObjectEnergy>(state.energyMetadata, state.energyCount, added.objectEnergies, count);
                checkIds.template operator()<ObjectEnergy, EnergyMetadata>(state.objectEnergies, first, added.energyMetadata, added.energyCount);
                checkIds.template operator()<CreatureStateData, CreatureStateData>(state.creatureStates, state.creatureCount, added.creatureStates, added.creatureCount);
                checkIds.template operator()<GenomeStateData, GenomeStateData>(state.genomeStates, state.genomeCount, added.genomeStates, added.genomeCount);
            }
            else
            {
                if (creatureIndices.size() != added.creatureCount || nextCount > state.importSizes.objects || nextEnergies > state.importSizes.energies)
                {
                    throw std::invalid_argument("The Metal import chunk exceeds its validated counts");
                }
                auto old = static_cast<CreatureStateData const*>(state.creatureStates.contents);
                auto incoming = static_cast<CreatureStateData const*>(added.creatureStates.contents);
                for (UInt i = 0; i < added.creatureCount; ++i)
                {
                    auto destination = creatureIndices[i];
                    if (destination >= state.creatureCount || old[destination].id != incoming[i].id || old[destination].genomeId != incoming[i].genomeId)
                    {
                        throw std::invalid_argument("The Metal import chunk has inconsistent creature metadata");
                    }
                }
            }
            state.reserveObjectCapacity(count);
            state.reserveEnergyCapacity(nextEnergies);
            Impl::EditOffsets offsets{};
            if (reuseMetadata)
            {
                offsets.entries = state.signalEntryCount;
                state.growEditPlane<SignalEntryData>(state.signalEntries, state.signalEntryCount,
                    Impl::addEditCount(state.signalEntryCount, added.signalEntryCount));
            }
            else
            {
                offsets = state.reserveEditMetadata(added);
            }
            auto source = staging.getSceneView();
            UInt networks = 0;
            UInt sensors = 0;
            for (UInt i = 0; i < count; ++i)
            {
                networks += source.neuralNetworkIndices[i] != 0;
                sensors += source.sensorCellIndices[i] >= PACKED_CELL_SHARED_SLOTS;
            }
            state.reserveEditedRoles(Impl::addEditCount(state.sensorCount, added.sensorCount), Impl::addEditCount(state.attackerCount, added.attackerCount),
                Impl::addEditCount(state.injectorCount, added.injectorCount), Impl::addEditCount(state.muscleCount, added.muscleCount));
            state.reserveSensorStateStorage(state.objectCapacity, sensors);
            state.reserveBirthNeuralNetworks(networks);
            auto neuralSlots = static_cast<UInt const*>(state.birthNeuralNetworkIndices.contents);
            auto sensorHeader = static_cast<PackedCellStorageHeader*>(state.sensorCells.contents);
            auto sensorSlots = reinterpret_cast<UInt*>(sensorHeader + 1);
            auto sensorData = reinterpret_cast<SensorCellData*>(static_cast<UInt*>(state.sensorCells.contents) + sensorHeader->dataOffsetWords);
            auto sensorRandom = static_cast<RandomState*>(state.sensorRandomStates.contents);
            auto oldSensorHeader = static_cast<PackedCellStorageHeader const*>(added.sensorCells.contents);
            auto oldSensorRandom = static_cast<RandomState const*>(added.sensorRandomStates.contents);
            auto particleData = static_cast<Particle*>(state.particles.contents);
            auto connectionData = static_cast<Connection*>(state.connections.contents);
            auto properties = static_cast<ParticleProperties*>(state.properties.contents);
            auto energies = static_cast<ObjectEnergy*>(state.objectEnergies.contents);
            auto cells = static_cast<CellStateData*>(state.cellStates.contents);
            auto neural = static_cast<NeuralStateData*>(state.neuralStates.contents);
            auto neuralIndices = static_cast<UInt*>(state.neuralNetworkIndices.contents);
            auto neuralData = static_cast<NeuralNetworkData*>(state.neuralNetworks.contents);
            auto signals = static_cast<SignalCellData*>(state.signalCells.contents);
            auto muscles = static_cast<MuscleCellData*>(state.muscleCells.contents);
            if (reuseMetadata)
            {
                Impl::copyEditPlane<SignalEntryData>(state.signalEntries, offsets.entries, added.signalEntries, added.signalEntryCount);
                state.signalEntryCount += added.signalEntryCount;
                if (state.nextEntityId != 0)
                {
                    state.nextEntityId = added.nextEntityId == 0 ? 0 : std::max(state.nextEntityId, added.nextEntityId);
                }
                state.maxObjectId = std::max(state.maxObjectId, added.maxObjectId);
            }
            else
            {
                state.appendEditMetadata(added, offsets);
            }
            UInt network = 0;
            for (UInt i = 0; i < count; ++i)
            {
                auto destination = first + i;
                auto particle = source.particles[i];
                auto wrap = [](float v, float size) { auto value = std::fmod(v, size); return value < 0 ? value + size : value; };
                particle.position = {wrap(positions.at(i).x, state.parameters.worldSize.x), wrap(positions.at(i).y, state.parameters.worldSize.y)};
                particle.connectionStart = destination * CONNECTION_LIMIT;
                particleData[destination] = particle;
                std::fill_n(connectionData + particle.connectionStart, CONNECTION_LIMIT, Connection{});
                for (UInt j = 0; j < particle.connectionCount; ++j)
                {
                    auto connection = source.connections[source.particles[i].connectionStart + j];
                    connection.particleIndex += first;
                    connectionData[particle.connectionStart + j] = connection;
                }
                properties[destination] = source.properties[i];
                energies[destination] = source.objectEnergies[i];
                cells[destination] = source.cellStates[i];
                if (cells[destination].creatureIndex != INVALID_INDEX)
                {
                    cells[destination].creatureIndex = reuseMetadata ? creatureIndices[cells[destination].creatureIndex] : cells[destination].creatureIndex + offsets.creatures;
                }
                if (cells[destination].constructorOffspringIndex != INVALID_INDEX)
                {
                    cells[destination].constructorOffspringIndex = reuseMetadata ? creatureIndices[cells[destination].constructorOffspringIndex] : cells[destination].constructorOffspringIndex + offsets.creatures;
                }
                neural[destination] = source.neuralStates[i];
                auto slot = source.neuralNetworkIndices[i] == 0 ? 0 : neuralSlots[network++];
                neuralIndices[destination] = slot;
                if (slot != 0)
                {
                    neuralData[slot] = source.getNeuralNetwork(i);
                }
                auto sensor = source.sensorCellIndices[i];
                if (sensor >= PACKED_CELL_SHARED_SLOTS)
                {
                    auto target = state.freeSensorStateIndices.empty() ? sensorHeader->slotCount++ : state.freeSensorStateIndices.back();
                    if (!state.freeSensorStateIndices.empty())
                    {
                        state.freeSensorStateIndices.pop_back();
                    }
                    sensorData[target] = source.getSensorCell(i);
                    if (state.enableSensors && sensor < oldSensorHeader->slotCount)
                    {
                        sensorRandom[target] = oldSensorRandom[sensor];
                    }
                    sensor = target;
                }
                sensorSlots[destination] = sensor;
                signals[destination] = source.signalCells[i];
                signals[destination].entryStart += offsets.entries;
                muscles[destination] = source.muscleCells[i];
                auto initialize = [&](id<MTLBuffer> target, id<MTLBuffer> original)
                {
                    if (target.length >= std::size_t(destination + 1) * sizeof(RandomState) && original.length >= std::size_t(i + 1) * sizeof(RandomState))
                    {
                        static_cast<RandomState*>(target.contents)[destination] = static_cast<RandomState const*>(original.contents)[i];
                    }
                };
                initialize(state.randomStates, added.randomStates);
                initialize(state.radiationRandomStates, added.radiationRandomStates);
                initialize(state.removalRandomStates, added.removalRandomStates);
                initialize(state.attackerRandomStates, added.attackerRandomStates);
                initialize(state.injectorRandomStates, added.injectorRandomStates);
                initialize(state.muscleRandomStates, added.muscleRandomStates);
                static_cast<RandomState*>(state.randomStates.contents)[destination] = makeRandom(state.randomSeed, destination);
                if (state.enableRadiation)
                {
                    auto id = energies[destination].id;
                    static_cast<RandomState*>(state.radiationRandomStates.contents)[destination] =
                        makeRandom(state.randomSeed ^ id ^ 0x9e3779b97f4a7c15ull, destination);
                }
                auto clearResult = [&]<typename T>(id<MTLBuffer> buffer)
                {
                    if (buffer.length >= std::size_t(destination + 1) * sizeof(T))
                    {
                        static_cast<T*>(buffer.contents)[destination] = {};
                    }
                };
                clearResult.template operator()<AttackerResult>(state.attackerResults);
                clearResult.template operator()<InjectorResult>(state.injectorResults);
                clearResult.template operator()<MuscleResult>(state.muscleResults);
                static_cast<float*>(state.densities.contents)[destination] = 1;
                static_cast<UInt*>(state.forceDecayFlags.contents)[destination] = 0;
                state.liveConnectionCount += particle.connectionCount;
            }
            Impl::copyEditPlane<EnergyParticle>(state.energyParticles, state.energyCount, added.energyParticles, added.energyCount);
            Impl::copyEditPlane<EnergyMetadata>(state.energyMetadata, state.energyCount, added.energyMetadata, added.energyCount);
            Impl::copyEditPlane<RandomState>(state.energyRandomStates, state.energyCount, added.energyRandomStates, added.energyCount);
            auto energyData = static_cast<EnergyParticle*>(state.energyParticles.contents);
            for (UInt i = 0; i < added.energyCount; ++i)
            {
                auto wrap = [](float value, float size) { auto result = std::fmod(value, size); return result < 0 ? result + size : result; };
                energyData[state.energyCount + i].position = {wrap(energyPositions.at(i).x, state.parameters.worldSize.x),
                    wrap(energyPositions.at(i).y, state.parameters.worldSize.y)};
            }
            state.parameters.particleCount = nextCount;
            state.parameters.connectionCount = nextCount * CONNECTION_LIMIT;
            state.parameters.fusionCandidateCapacity = state.enableFusion ? 1000 + nextCount / 2 : 0;
            state.energyCount = nextEnergies;
            if (reuseMetadata)
            {
                auto indices = static_cast<UInt*>(state.sensorIndices.contents);
                for (UInt i = 0; i < count; ++i)
                {
                    if (source.properties[i].type == CELL_PARTICLE && source.signalCells[i].type == SIGNAL_SENSOR_CELL)
                    {
                        indices[state.sensorCount++] = first + i;
                    }
                }
                state.attackerCount += added.attackerCount;
                state.injectorCount += added.injectorCount;
                state.muscleCount += added.muscleCount;
            }
            else
            {
                state.scanLevels = state.makeScanLevels(nextCount);
                state.energyScanLevels = state.makeScanLevels(nextEnergies);
                state.sensorDetectionScanLevels = state.makeScanLevels(state.creatureCount);
                state.refreshEditedParticipants(oldSensors, true);
                if (nextCount != 0)
                {
                    state.rebuildIncomingConnections();
                }
            }
            if (state.profileSteps)
            {
                std::clog << "metal_incremental_creation objects=" << count << " energies=" << added.energyCount
                          << " genomes=" << added.genomeCount << " full_scene_rebuild=0\n";
            }
        }
    }

    void MetalPhysics::reserveSceneImport(ImportSizes sizes)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            if (state.parameters.particleCount != 0 || state.energyCount != 0 || state.importingScene)
            {
                throw std::logic_error("A Metal scene import requires empty object and energy storage");
            }
            state.reserveObjectCapacity(sizes.objects);
            state.reserveEnergyCapacity(sizes.energies);
            state.reserveEditedRoles(sizes.sensors, sizes.attackers, sizes.injectors, sizes.muscles);
            state.reserveSensorStateStorage(state.objectCapacity, sizes.sensorStates);
            auto networks = Impl::addEditCount(state.neuralNetworkCount, sizes.networks);
            state.growEditPlane<NeuralNetworkData>(state.neuralNetworks, state.neuralNetworkCount, networks);
            state.neuralNetworkCapacity = std::max(state.neuralNetworkCapacity, networks);
            state.growEditPlane<SignalEntryData>(state.signalEntries, state.signalEntryCount, sizes.entries);
            state.scanLevels = state.makeScanLevels(sizes.objects);
            state.energyScanLevels = state.makeScanLevels(sizes.energies);
            state.sensorDetectionScanLevels = state.makeScanLevels(state.creatureCount);
            state.importSizes = sizes;
            state.importingScene = true;
        }
    }

    void MetalPhysics::setImportedConnections(UInt first, std::span<UInt const> counts, std::span<Connection const> connections)
    {
        auto& state = *_impl;
        if (!state.importingScene || std::uint64_t(first) + counts.size() > state.parameters.particleCount
            || connections.size() != counts.size() * CONNECTION_LIMIT)
        {
            throw std::invalid_argument("The Metal import connection batch has invalid dimensions");
        }
        auto target = static_cast<Connection*>(state.connections.contents);
        auto particles = static_cast<Particle*>(state.particles.contents);
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            if (counts[i] > CONNECTION_LIMIT)
            {
                throw std::invalid_argument("The Metal import connection count exceeds the limit");
            }
            for (UInt j = 0; j < counts[i]; ++j)
            {
                auto const& value = connections[i * CONNECTION_LIMIT + j];
                if (value.particleIndex >= state.parameters.particleCount || !std::isfinite(value.distance) || value.distance < 0
                    || !std::isfinite(value.angleFromPrevious) || value.angleFromPrevious < 0)
                {
                    throw std::invalid_argument("The Metal import contains an invalid connection");
                }
            }
        }
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            auto& particle = particles[first + i];
            particle.connectionStart = (first + UInt(i)) * CONNECTION_LIMIT;
            particle.connectionCount = counts[i];
            std::copy_n(connections.data() + i * CONNECTION_LIMIT, CONNECTION_LIMIT, target + particle.connectionStart);
        }
    }

    void MetalPhysics::finishSceneImport()
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            if (!state.importingScene || state.parameters.particleCount != state.importSizes.objects || state.energyCount != state.importSizes.energies)
            {
                throw std::runtime_error("The Metal scene import is incomplete");
            }
            state.refreshEditedParticipants();
            state.liveConnectionCount = 0;
            auto particles = static_cast<Particle const*>(state.particles.contents);
            for (UInt i = 0; i < state.parameters.particleCount; ++i)
            {
                state.liveConnectionCount += particles[i].connectionCount;
            }
            state.rebuildIncomingConnections();
            state.importingScene = false;
        }
    }

    void MetalPhysics::patchObject(std::uint64_t id, SceneBuffers buffers, bool updateCreature)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto oldSensors = state.editedSensorOrder();
            auto current = getSceneView();
            auto found = std::ranges::find(current.objectEnergies, id, &ObjectEnergy::id);
            if (found == current.objectEnergies.end())
            {
                return;
            }
            auto index = UInt(found - current.objectEnergies.begin());
            if (buffers.particles.size() != 1)
            {
                throw std::invalid_argument("Metal cell editing requires exactly one object");
            }
            auto position = buffers.particles.at(0).position;
            MetalPhysics staging(state.editValidationSettings());
            staging.setScene(std::move(buffers));
            auto& added = *staging._impl;
            auto source = staging.getSceneView();
            if (source.particles.size() != 1 || source.objectEnergies[0].id != id || added.energyCount != 0 || added.creatureCount > 1)
            {
                throw std::invalid_argument("Metal cell editing has an invalid object or metadata context");
            }
            UInt targetCreature = INVALID_INDEX;
            bool newCreature = false;
            bool newGenome = false;
            UInt genomeIndex = INVALID_INDEX;
            auto creatureData = static_cast<CreatureStateData*>(state.creatureStates.contents);
            if (source.properties[0].type == CELL_PARTICLE)
            {
                auto const& incoming = source.creatureStates[source.cellStates[0].creatureIndex];
                for (UInt i = 0; i < state.creatureCount; ++i)
                {
                    if (creatureData[i].id == incoming.id)
                    {
                        targetCreature = i;
                        break;
                    }
                }
                newCreature = targetCreature == INVALID_INDEX;
                if (newCreature)
                {
                    targetCreature = state.creatureCount;
                    auto genomes = static_cast<GenomeStateData const*>(state.genomeStates.contents);
                    for (UInt i = 0; i < state.genomeCount; ++i)
                    {
                        if (genomes[i].id == incoming.genomeId)
                        {
                            genomeIndex = i;
                            break;
                        }
                    }
                    newGenome = genomeIndex == INVALID_INDEX;
                    if (newGenome && added.genomeCount != 1)
                    {
                        throw std::invalid_argument("A new Metal creature requires its genome");
                    }
                }
                else
                {
                    if (creatureData[targetCreature].genomeId != incoming.genomeId)
                    {
                        throw std::invalid_argument("Metal cell inspection cannot replace an existing creature genome");
                    }
                    UInt members = current.properties[index].type == CELL_PARTICLE
                        && current.cellStates[index].creatureIndex == targetCreature ? 0 : 1;
                    for (UInt i = 0; i < state.parameters.particleCount; ++i)
                    {
                        members += current.properties[i].type == CELL_PARTICLE && current.cellStates[i].creatureIndex == targetCreature;
                    }
                    if (updateCreature && incoming.numCells < members)
                    {
                        throw std::invalid_argument("Metal creature cell count is smaller than its live membership");
                    }
                }
            }
            auto nextCreatureCount = Impl::addEditCount(state.creatureCount, newCreature ? 1 : 0);
            auto creatureScan = newCreature ? state.makeScanLevels(nextCreatureCount) : decltype(state.sensorDetectionScanLevels){};
            Impl::EditOffsets offsets{state.creatureCount, state.genomeCount, state.genomeGeneCount, state.genomeNodeCount, state.genomeEntryCount, state.signalEntryCount};
            if (newCreature && newGenome)
            {
                offsets = state.reserveEditMetadata(added);
            }
            else if (newCreature)
            {
                state.growEditPlane<CreatureStateData>(state.creatureStates, state.creatureCount, nextCreatureCount);
                state.growEditPlane<IndexRange>(state.sensorDetectionRanges, state.creatureCount, nextCreatureCount);
                state.growEditPlane<UInt>(state.sensorDetectionCounts, state.creatureCount, nextCreatureCount);
                state.growEditPlane<UInt>(state.sensorDetectionCursors, state.creatureCount, nextCreatureCount);
                state.creatureCapacity = std::max(state.creatureCapacity, nextCreatureCount);
            }
            auto signal = source.signalCells[0];
            auto oldSignal = current.signalCells[index];
            bool reuseMemory = signal.type == SIGNAL_MEMORY_CELL && oldSignal.type == SIGNAL_MEMORY_CELL;
            if (signal.type == SIGNAL_MEMORY_CELL && !reuseMemory && !(newCreature && newGenome))
            {
                auto required = Impl::addEditCount(state.signalEntryCount, added.signalEntryCount);
                state.growEditPlane<SignalEntryData>(state.signalEntries, state.signalEntryCount, required);
            }
            auto sensorSlot = current.sensorCellIndices[index];
            auto privateSensor = source.sensorCellIndices[0] >= PACKED_CELL_SHARED_SLOTS;
            if (privateSensor && sensorSlot < PACKED_CELL_SHARED_SLOTS)
            {
                state.reserveSensorStateStorage(state.objectCapacity, 1);
            }
            auto networkSlot = current.neuralNetworkIndices[index];
            auto privateNetwork = source.neuralNetworkIndices[0] != 0;
            if (privateNetwork && networkSlot == 0)
            {
                state.reserveBirthNeuralNetworks(1);
                networkSlot = *static_cast<UInt const*>(state.birthNeuralNetworkIndices.contents);
            }
            auto oldRole = current.properties[index].type == CELL_PARTICLE ? oldSignal.type : INVALID_INDEX;
            auto newRole = source.properties[0].type == CELL_PARTICLE ? signal.type : INVALID_INDEX;
            state.reserveEditedRoles(state.sensorCount + (newRole == SIGNAL_SENSOR_CELL && oldRole != newRole),
                state.attackerCount + (newRole == SIGNAL_ATTACKER_CELL && oldRole != newRole),
                state.injectorCount + (newRole == SIGNAL_INJECTOR_CELL && oldRole != newRole),
                state.muscleCount + (newRole == SIGNAL_MUSCLE_CELL && oldRole != newRole));
            state.freeNeuralNetworkIndices.reserve(state.freeNeuralNetworkIndices.size() + 1);
            state.freeSensorStateIndices.reserve(state.freeSensorStateIndices.size() + 1);
            auto oldParticle = static_cast<Particle*>(state.particles.contents)[index];
            auto oldNetworkSlot = static_cast<UInt*>(state.neuralNetworkIndices.contents)[index];
            if (newCreature && newGenome)
            {
                state.appendEditMetadata(added, offsets);
            }
            else if (newCreature)
            {
                auto value = source.creatureStates[source.cellStates[0].creatureIndex];
                auto genome = static_cast<GenomeStateData const*>(state.genomeStates.contents)[genomeIndex];
                value.geneStart = genome.geneStart;
                value.geneCount = genome.geneCount;
                value.resistanceToInjection = genome.resistanceToInjection;
                static_cast<CreatureStateData*>(state.creatureStates.contents)[targetCreature] = value;
                state.creatureCount = nextCreatureCount;
            }
            else if (targetCreature != INVALID_INDEX && updateCreature)
            {
                auto& target = static_cast<CreatureStateData*>(state.creatureStates.contents)[targetCreature];
                auto incoming = source.creatureStates[source.cellStates[0].creatureIndex];
                incoming.id = target.id;
                incoming.genomeId = target.genomeId;
                incoming.geneStart = target.geneStart;
                incoming.geneCount = target.geneCount;
                incoming.resistanceToInjection = target.resistanceToInjection;
                incoming.frontAngle = target.frontAngle;
                incoming.active = target.active;
                incoming.hostConfirmed = target.hostConfirmed;
                incoming.constructorInflowCellId = BIOLOGY_NO_CONSTRUCTED_CELL;
                target = incoming;
            }
            auto particle = source.particles[0];
            auto wrap = [](float value, float size) { auto v = std::fmod(value, size); return v < 0 ? v + size : v; };
            particle.position = {wrap(position.x, state.parameters.worldSize.x), wrap(position.y, state.parameters.worldSize.y)};
            particle.flags = (particle.flags & ~UInt(DETACHED_PARTICLE)) | (oldParticle.flags & DETACHED_PARTICLE);
            particle.connectionStart = oldParticle.connectionStart;
            particle.connectionCount = oldParticle.connectionCount;
            static_cast<Particle*>(state.particles.contents)[index] = particle;
            static_cast<ParticleProperties*>(state.properties.contents)[index] = source.properties[0];
            static_cast<ObjectEnergy*>(state.objectEnergies.contents)[index] = source.objectEnergies[0];
            auto cell = source.cellStates[0];
            cell.creatureIndex = targetCreature;
            static_cast<CellStateData*>(state.cellStates.contents)[index] = cell;
            static_cast<NeuralStateData*>(state.neuralStates.contents)[index] = source.neuralStates[0];
            if (!privateNetwork)
            {
                networkSlot = 0;
            }
            if (oldNetworkSlot != 0 && oldNetworkSlot != networkSlot)
            {
                state.freeNeuralNetworkIndices.push_back(oldNetworkSlot);
            }
            static_cast<UInt*>(state.neuralNetworkIndices.contents)[index] = networkSlot;
            if (networkSlot != 0)
            {
                static_cast<NeuralNetworkData*>(state.neuralNetworks.contents)[networkSlot] = source.getNeuralNetwork(0);
            }
            auto header = static_cast<PackedCellStorageHeader*>(state.sensorCells.contents);
            auto indices = reinterpret_cast<UInt*>(header + 1);
            auto oldSlot = indices[index];
            if (privateSensor)
            {
                if (oldSlot >= PACKED_CELL_SHARED_SLOTS)
                {
                    sensorSlot = oldSlot;
                }
                else if (state.freeSensorStateIndices.empty())
                {
                    sensorSlot = header->slotCount++;
                }
                else
                {
                    sensorSlot = state.freeSensorStateIndices.back();
                    state.freeSensorStateIndices.pop_back();
                }
                auto values = reinterpret_cast<SensorCellData*>(static_cast<UInt*>(state.sensorCells.contents) + header->dataOffsetWords);
                values[sensorSlot] = source.getSensorCell(0);
                if (state.enableSensors && oldSlot < PACKED_CELL_SHARED_SLOTS)
                {
                    static_cast<RandomState*>(state.sensorRandomStates.contents)[sensorSlot] = makeRandom(state.randomSeed ^ id ^ 0xd1b54a32d192ed03ull, id);
                }
            }
            else
            {
                sensorSlot = source.sensorCellIndices[0];
                if (oldSlot >= PACKED_CELL_SHARED_SLOTS)
                {
                    state.freeSensorStateIndices.push_back(oldSlot);
                }
            }
            indices[index] = sensorSlot;
            if (signal.type == SIGNAL_MEMORY_CELL)
            {
                auto start = reuseMemory ? oldSignal.entryStart : offsets.entries;
                Impl::copyEditPlane<SignalEntryData>(state.signalEntries, start, added.signalEntries, added.signalEntryCount);
                signal.entryStart = start;
                if (!reuseMemory && !(newCreature && newGenome))
                {
                    state.signalEntryCount += added.signalEntryCount;
                }
            }
            static_cast<SignalCellData*>(state.signalCells.contents)[index] = signal;
            static_cast<MuscleCellData*>(state.muscleCells.contents)[index] = source.muscleCells[0];
            if (newCreature)
            {
                state.sensorDetectionScanLevels = std::move(creatureScan);
            }
            if (state.nextEntityId != 0)
            {
                state.nextEntityId = added.nextEntityId == 0 ? 0 : std::max(state.nextEntityId, added.nextEntityId);
            }
            state.refreshEditedParticipants(oldSensors, true, index);
            if (state.profileSteps)
            {
                std::clog << "metal_incremental_inspector objects=1 full_scene_rebuild=0\n";
            }
        }
    }

    void MetalPhysics::injectGenome(SceneBuffers buffers, std::span<UInt const> creatures)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            for (std::size_t i = 0; i < creatures.size(); ++i)
            {
                if (creatures[i] >= state.creatureCount || (i != 0 && creatures[i - 1] >= creatures[i]))
                {
                    throw std::invalid_argument("Metal genome injection requires valid unique ordered creatures");
                }
            }
            MetalPhysics staging(state.editValidationSettings());
            staging.setScene(std::move(buffers));
            auto& added = *staging._impl;
            if (added.genomeCount != 1 || added.parameters.particleCount != 0 || added.creatureCount != 0 || added.energyCount != 0)
            {
                throw std::invalid_argument("Metal injection requires exactly one genome and no entities");
            }
            auto id = static_cast<GenomeStateData const*>(added.genomeStates.contents)->id;
            auto existing = static_cast<GenomeStateData const*>(state.genomeStates.contents);
            for (UInt i = 0; i < state.genomeCount; ++i)
            {
                if (existing[i].id == id)
                {
                    throw std::invalid_argument("Metal injection genome ID already exists");
                }
            }
            if (creatures.empty())
            {
                return;
            }
            auto offsets = state.reserveEditMetadata(added);
            state.appendEditMetadata(added, offsets);
            auto genome = static_cast<GenomeStateData const*>(state.genomeStates.contents)[offsets.genomes];
            auto targets = static_cast<CreatureStateData*>(state.creatureStates.contents);
            for (auto index : creatures)
            {
                targets[index].genomeId = genome.id;
                targets[index].geneStart = genome.geneStart;
                targets[index].geneCount = genome.geneCount;
                targets[index].resistanceToInjection = genome.resistanceToInjection;
            }
            if (state.profileSteps)
            {
                std::clog << "metal_incremental_injection creatures=" << creatures.size() << " genomes=1 full_scene_rebuild=0\n";
            }
        }
    }

    void MetalPhysics::setScene(SceneBuffers buffers)
    {
        @autoreleasepool
        {
            _impl->upload(
                buffers.particles,
                buffers.connections,
                buffers.properties,
                buffers.objectEnergies,
                buffers.cellStates,
                buffers.creatureStates,
                buffers.neuralNetworks,
                buffers.neuralStates,
                buffers.signalCells,
                buffers.signalEntries,
                buffers.sensorCells,
                buffers.geneNodeCounts,
                buffers.muscleCells,
                buffers.constructorGenes,
                buffers.constructorNodes,
                buffers.genomeGenes,
                buffers.genomeNodes,
                buffers.genomeEntries,
                buffers.genomeStates,
                buffers.objectIds,
                &buffers);
            _impl->uploadEnergies(buffers.energies, buffers.energyIds, buffers.nextEntityId);
        }
    }

    void MetalPhysics::step(UInt numSteps)
    {
        if (_impl->parameters.particleCount == 0 && _impl->parameters.layerCount == 0 && _impl->energyCount == 0 && _impl->sourceCount == 0)
        {
            _impl->timestep += numSteps;
            return;
        }
        for (UInt i = 0; i < numSteps; ++i)
        {
            @autoreleasepool
            {
                auto& state = *_impl;
                auto start = state.profileSteps ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                state.profileGpuSeconds = 0;
                state.profileWaitSeconds = 0;
                state.profileCommandBuffers = 0;
                state.profileTimedBuffers = 0;
                state.frameFirstId = state.nextEntityId;
                state.constructorBirthCounts = {};
                state.constructorBirthError = 0;
                state.reserveCreatureCapacity();
                if (state.usesEnergyCompaction())
                {
                    state.reserveEnergyCapacity(state.energyCount);
                }
                std::memset(state.energySplitResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.radiationResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.inflowResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.transformationResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.attackerCostResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.muscleCostResult.contents, 0, 2 * sizeof(UInt));
                std::memset(state.removalResult.contents, 0, 3 * sizeof(UInt));
                std::memset(state.removalCount.contents, 0, sizeof(UInt));
                state.pendingObjectRemovals = 0;
                state.pendingEntityError = 0;
                std::memset(state.injectorResult.contents, 0, 4 * sizeof(UInt));
                std::memset(state.energyLiveCount.contents, 0, sizeof(UInt));
                state.graphUpdateStats = {};
                std::memset(state.fusionCounters.contents, 0, 2 * sizeof(UInt));
                std::memset(state.addedConnections.contents, 0, sizeof(UInt));
                if (state.usesConnectionSlots())
                {
                    std::memset(state.connectionLocks.contents, 0, std::size_t(state.parameters.particleCount) * sizeof(UInt));
                }
                auto commands = state.makeCommandBuffer();
                if (state.usesCellFunctionGrid())
                {
                    state.encode(commands, state.resetGridPipeline, state.parameters.gridCellCount, {state.cellFunctionGridHeads, state.cellFunctionGridCount});
                    state.encode(
                        commands,
                        state.fillGridPipeline,
                        state.parameters.particleCount,
                        {state.particles, state.cellFunctionGridHeads, state.cellFunctionGridEntries, state.cellFunctionGridCount});
                }
                state.encodeCommunicationBuckets(commands);
                state.encodeSensorGrids(commands);
                state.encodeArguments(
                    commands,
                    state.sourceActivePipeline,
                    state.sourceCount,
                    {state.sources, state.layers, state.activeSources},
                    SourceParameters{state.parameters, state.sourceCount, 0});
                state.encodeRadiation(commands);
                state.encodeEnergyReach(commands);
                if (state.enableFluidForces)
                {
                    state.encodeFluidForces(commands);
                }
                else
                {
                    state.encodeLayerForces(commands);
                }
                state.encodeSensorDensities(commands);
                state.encodeEnergyMovement(commands);
                state.encodeAccelerations(commands, state.initialAccelerations);
                state.encode(commands, state.positionPipeline, state.parameters.particleCount, {state.particles, state.initialAccelerations});
                state.encodeEnergySplitting(commands);
                auto updateConnections = state.enableFusion || state.executeReconnectors() || state.enableSameCreatureConstruction
                    ? state.parameters.particleCount != 0
                    : (state.enableBondBreaking || state.enableForceDecay) && state.liveConnectionCount != 0;
                if (updateConnections)
                {
                    std::memset(state.removedConnections.contents, 0, sizeof(UInt));
                    state.encode(
                        commands,
                        state.markDeletionPipeline,
                        state.parameters.particleCount,
                        {state.particles, state.connections, state.properties, state.deletionFlags, state.forceDecayFlags});
                }
                state.encodeAccelerations(commands, state.updatedAccelerations);
                state.encode(
                    commands,
                    state.velocityPipeline,
                    state.parameters.particleCount,
                    {state.particles, state.initialAccelerations, state.updatedAccelerations});
                if (state.enableCellEnergyFlow && (!state.configuration.previewSimulation || state.configuration.detailedPreviewSimulation)
                    && state.parameters.particleCount != 0 && state.liveConnectionCount != 0)
                {
                    state.complete(commands);
                    state.applyCellEnergyFlow();
                    commands = state.makeCommandBuffer();
                }
                state.encodeSourceInflow(commands);
                if (state.enableCellAging)
                {
                    state.agingParameters.physics = state.parameters;
                    state.encodeArguments(
                        commands,
                        state.agePipeline,
                        state.parameters.particleCount,
                        {state.particles, state.properties, state.objectEnergies, state.layers, state.cellStates},
                        state.agingParameters);
                }
                state.encodeCellBiology(commands);
                commands = state.encodeCellFunctions(commands);
                if (state.usesConnectionSlots() && state.parameters.innerFriction != 0 && state.timestep % 3 == 0
                    && (state.liveConnectionCount != 0 || state.constructorBirthCounts.at(0) != 0))
                {
                    state.complete(commands);
                    state.applyDynamicInnerFriction();
                    commands = state.makeCommandBuffer();
                }
                state.encodeFriction(commands);
                state.encodeRigidity(commands);
                if (state.enableFusion && state.enableFluidForces)
                {
                    state.encode(
                        commands,
                        state.fusionCommitPipeline,
                        state.parameters.fusionCandidateCapacity,
                        {state.particles,
                         state.connections,
                         state.deletionFlags,
                         state.connectionLocks,
                         state.fusionCandidates,
                         state.fusionCounters,
                         state.addedConnections});
                }
                if (state.executeReconnectors())
                {
                    state.encode(
                        commands,
                        state.commitReconnectorPairsPipeline,
                        state.parameters.particleCount,
                        {state.particles, state.connections, state.deletionFlags, state.connectionLocks, state.reconnectorTargets, state.addedConnections});
                }
                if (updateConnections)
                {
                    state.encode(
                        commands,
                        state.commitDeletionPipeline,
                        state.parameters.particleCount,
                        {state.particles, state.connections, state.deletionFlags, state.removedConnections});
                }
                state.encodeCellRemoval(commands);
                state.encode(commands, state.layerAdvancePipeline, state.parameters.layerCount, {state.layers});
                commands = state.encodeEnergyTransformations(commands);
                commands = state.encodeEnergyCompaction(commands);
                state.encodeArguments(
                    commands, state.sourceAdvancePipeline, state.sourceCount, {state.sources}, SourceParameters{state.parameters, state.sourceCount, 0});
                state.complete(commands);
                auto& pool = *static_cast<BudgetState*>(state.budgetState.contents);
                pool.energy = budgetFromFloat(budgetToFloat(pool.energy));
                state.finishEnergyCompaction();
                if (updateConnections)
                {
                    UInt removed = 0;
                    UInt added = 0;
                    std::memcpy(&removed, state.removedConnections.contents, sizeof(UInt));
                    std::memcpy(&added, state.addedConnections.contents, sizeof(UInt));
                    std::array<UInt, 2> fusionCounts{};
                    std::memcpy(fusionCounts.data(), state.fusionCounters.contents, sizeof(fusionCounts));
                    state.graphUpdateStats.addedConnections = added;
                    state.graphUpdateStats.removedConnections = removed;
                    state.graphUpdateStats.fusionCandidates = fusionCounts.at(0);
                    state.graphUpdateStats.candidateOverflow = fusionCounts.at(1) != 0;
                    if (std::uint64_t(state.liveConnectionCount) + added > state.parameters.connectionCount
                        || removed > std::uint64_t(state.liveConnectionCount) + added)
                    {
                        throw std::runtime_error("Metal graph updates exceed the allocated connection storage");
                    }
                    if (removed != 0 || added != 0)
                    {
                        state.rebuildIncomingConnections();
                        state.liveConnectionCount = state.liveConnectionCount + added - removed;
                    }
                }
                state.compactRemovedObjects();
                if (state.pendingEntityError == 2)
                {
                    throw std::length_error("Metal object growth exceeds the index limit");
                }
                if (state.pendingEntityError != 0)
                {
                    throw std::overflow_error("Metal energy particle IDs are exhausted");
                }
                if (state.constructorBirthError != 0)
                {
                    throw std::runtime_error("Metal constructor birth failed with error " + std::to_string(state.constructorBirthError));
                }
                ++state.timestep;
                if (state.profileSteps)
                {
                    std::clog << "metal_gpu_profile timestep=" << state.timestep << " gpu_ms=" << state.profileGpuSeconds * 1000
                              << " submit_wait_ms=" << state.profileWaitSeconds * 1000
                              << " physics_ms=" << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                              << " command_buffers=" << state.profileCommandBuffers << " timed_buffers=" << state.profileTimedBuffers
                              << " objects=" << state.parameters.particleCount << " energies=" << state.energyCount << " energy_capacity=" << state.energyCapacity
                              << " energy_scan_count=" << (state.energyScanLevels.empty() ? 0 : state.energyScanLevels.front().count) << " genomes=" << state.genomeCount
                              << " genome_nodes=" << state.genomeNodeCount
                              << " neural_slots=" << state.neuralNetworkCount << " neural_capacity=" << state.neuralNetworkCapacity
                              << " neural_free_slots=" << state.freeNeuralNetworkIndices.size()
                              << " neural_payload_mib=" << double(state.neuralNetworks.length) / (1024 * 1024)
                              << " neural_index_mib=" << double(state.neuralNetworkIndices.length) / (1024 * 1024)
                              << " sensor_slots=" << static_cast<PackedCellStorageHeader const*>(state.sensorCells.contents)->slotCount
                              << " sensor_storage_mib=" << double(state.sensorCells.length) / (1024 * 1024)
                              << " sensor_random_mib=" << double(state.sensorRandomStates.length) / (1024 * 1024)
                              << " metal_allocated_mib=" << double(state.device.currentAllocatedSize) / (1024 * 1024) << '\n';
                }
            }
        }
    }

    void MetalPhysics::setEnergyParticles(std::span<EnergyParticle const> particles, std::span<std::uint64_t const> ids, std::optional<std::uint64_t> nextId)
    {
        @autoreleasepool
        {
            _impl->uploadEnergies(particles, ids, nextId);
        }
    }

    std::vector<std::uint64_t> MetalPhysics::getEnergyIds() const
    {
        std::vector<std::uint64_t> result;
        auto metadata = static_cast<EnergyMetadata const*>(sharedBufferContents(_impl->energyMetadata));
        for (UInt i = 0; i < _impl->energyCount; ++i)
        {
            result.push_back(metadata[i].id);
        }
        return result;
    }

    std::vector<UInt> MetalPhysics::getInspectionObjectIndices(std::span<std::uint64_t const> requestedIds) const
    {
        if (requestedIds.size() >= INVALID_INDEX)
        {
            throw std::length_error("Too many Metal inspection IDs");
        }
        if (requestedIds.empty() || _impl->parameters.particleCount == 0)
        {
            return {};
        }
        @autoreleasepool
        {
            auto& state = *_impl;
            auto requests = state.makeBuffer(requestedIds.size_bytes());
            std::memcpy(sharedBufferContents(requests), requestedIds.data(), requestedIds.size_bytes());
            auto status = state.makeBuffer(2 * sizeof(UInt));
            auto capacity = UInt(std::min(std::uint64_t(state.parameters.particleCount), std::max(std::uint64_t(64), std::uint64_t(requestedIds.size()) * 8)));
            while (true)
            {
                auto output = state.makeBuffer(std::size_t(capacity) * sizeof(UInt));
                std::memset(sharedBufferContents(status), 0, 2 * sizeof(UInt));
                std::array<UInt, 4> arguments{state.parameters.particleCount, state.parameters.connectionCount, UInt(requestedIds.size()), capacity};
                auto commands = state.makeCommandBuffer();
                state.encodeArguments(commands, state.inspectionPipeline, state.parameters.particleCount,
                    {state.particles, state.objectEnergies, state.connections, requests, status, output}, arguments);
                state.complete(commands);
                auto counts = static_cast<UInt const*>(sharedBufferContents(status));
                if (counts[1] != 0 || counts[0] > state.parameters.particleCount)
                {
                    throw std::invalid_argument("Metal inspection encountered an invalid live graph");
                }
                if (counts[0] > capacity)
                {
                    capacity = counts[0];
                    continue;
                }
                auto indices = sharedBufferView<UInt>(output, counts[0]);
                std::vector<UInt> result(indices.begin(), indices.end());
                std::ranges::sort(result);
                return result;
            }
        }
    }

    void MetalPhysics::editSelectedEntities(std::span<UInt const> objects, std::span<UInt const> energies, SelectionEditData edit)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto validate = [](std::span<UInt const> indices, UInt count)
            {
                if (indices.size() > count)
                {
                    throw std::invalid_argument("Metal selection edit exceeds the live entity count");
                }
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    if (indices[i] >= count || (i != 0 && indices[i - 1] >= indices[i]))
                    {
                        throw std::invalid_argument("Metal selection edit indices must be valid, unique, and ordered");
                    }
                }
            };
            validate(objects, state.parameters.particleCount);
            validate(energies, state.energyCount);
            if (edit.operation > SELECTION_EDIT_VELOCITY
                || (edit.operation == SELECTION_EDIT_COLOR && edit.value >= COLOR_COUNT)
                || (edit.operation != SELECTION_EDIT_COLOR && edit.operation != SELECTION_EDIT_VELOCITY && edit.value > 1)
                || (edit.operation == SELECTION_EDIT_VELOCITY && (!std::isfinite(edit.velocity.x) || !std::isfinite(edit.velocity.y))))
            {
                throw std::invalid_argument("Invalid Metal selection edit");
            }
            if (objects.empty() && energies.empty())
            {
                return;
            }
            edit.objectCount = UInt(objects.size());
            edit.energyCount = UInt(energies.size());
            auto objectIndices = state.makeBuffer(objects.size_bytes());
            auto energyIndices = state.makeBuffer(energies.size_bytes());
            if (!objects.empty())
            {
                std::memcpy(objectIndices.contents, objects.data(), objects.size_bytes());
            }
            if (!energies.empty())
            {
                std::memcpy(energyIndices.contents, energies.data(), energies.size_bytes());
            }
            auto commands = state.makeCommandBuffer();
            state.encodeArguments(commands, state.selectionEditPipeline, std::max(edit.objectCount, edit.energyCount),
                {state.particles, state.properties, state.densities, state.energyParticles, objectIndices, energyIndices}, edit);
            state.complete(commands);
        }
    }

    void MetalPhysics::transformEntities(
        std::span<SelectionPosition const> objects, std::span<SelectionPosition const> energies, SelectionTransform transform)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto finite = [](Float2 v) { return std::isfinite(v.x) && std::isfinite(v.y); };
            auto validate = [&](std::span<SelectionPosition const> selected, UInt count)
            {
                if (selected.size() > count)
                {
                    throw std::invalid_argument("Metal transformation exceeds the live entity count");
                }
                for (std::size_t i = 0; i < selected.size(); ++i)
                {
                    if (selected[i].index >= count || !finite(selected[i].position) || (i != 0 && selected[i - 1].index >= selected[i].index))
                    {
                        throw std::invalid_argument("Metal transformation requires finite positions and ordered unique live indices");
                    }
                }
            };
            validate(objects, state.parameters.particleCount);
            validate(energies, state.energyCount);
            if (!finite(transform.center) || !finite(transform.translation) || !finite(transform.velocity)
                || !std::isfinite(transform.angle) || !std::isfinite(transform.angularVelocity))
            {
                throw std::invalid_argument("Metal transformation values must be finite");
            }
            transform.objectCount = UInt(objects.size());
            transform.energyCount = UInt(energies.size());
            transform.worldSize = state.parameters.worldSize;
            auto objectPositions = state.makeBuffer(objects.size_bytes());
            auto energyPositions = state.makeBuffer(energies.size_bytes());
            if (!objects.empty())
            {
                std::memcpy(objectPositions.contents, objects.data(), objects.size_bytes());
            }
            if (!energies.empty())
            {
                std::memcpy(energyPositions.contents, energies.data(), energies.size_bytes());
            }
            auto commands = state.makeCommandBuffer();
            state.encodeArguments(commands, state.selectionTransformPipeline, std::max(transform.objectCount, transform.energyCount),
                {state.particles, state.energyParticles, objectPositions, energyPositions}, transform);
            state.complete(commands);
        }
    }

    void MetalPhysics::applyForce(DragForce force)
    {
        @autoreleasepool
        {
            auto finite = [](Float2 v) { return std::isfinite(v.x) && std::isfinite(v.y); };
            if (!finite(force.start) || !finite(force.end) || !finite(force.force) || !std::isfinite(force.radius) || force.radius < 0)
            {
                throw std::invalid_argument("Metal dragging requires finite coordinates, force, and a nonnegative radius");
            }
            auto& state = *_impl;
            force.worldSize = state.parameters.worldSize;
            force.objectCount = state.parameters.particleCount;
            force.energyCount = state.energyCount;
            auto commands = state.makeCommandBuffer();
            state.encodeArguments(commands, state.dragForcePipeline, std::max(force.objectCount, force.energyCount),
                {state.particles, state.energyParticles}, force);
            state.complete(commands);
        }
    }

    void MetalPhysics::changeEnergy(std::uint64_t id, EnergyParticle particle)
    {
        auto& state = *_impl;
        if (!std::isfinite(particle.position.x) || !std::isfinite(particle.position.y) || !std::isfinite(particle.energy)
            || particle.energy < 0 || particle.color >= COLOR_COUNT)
        {
            throw std::invalid_argument("Energy editing requires finite positions, nonnegative energy, and a valid color");
        }
        auto metadata = static_cast<EnergyMetadata const*>(state.energyMetadata.contents);
        auto energies = static_cast<EnergyParticle*>(state.energyParticles.contents);
        for (UInt i = 0; i < state.energyCount; ++i)
        {
            if (metadata[i].id == id)
            {
                auto wrap = [](float value, float size) { auto v = std::fmod(value, size); return v < 0 ? v + size : v; };
                energies[i].position = {wrap(particle.position.x, state.parameters.worldSize.x), wrap(particle.position.y, state.parameters.worldSize.y)};
                energies[i].energy = particle.energy;
                energies[i].color = particle.color;
                return;
            }
        }
    }

    std::uint64_t MetalPhysics::getNextEntityId() const
    {
        return _impl->nextEntityId;
    }

    void MetalPhysics::preserveEditRuntime(MetalPhysics const& previous)
    {
        auto& state = *_impl;
        auto const& old = *previous._impl;
        if (state.parameters.particleCount < old.parameters.particleCount || state.energyCount < old.energyCount)
        {
            throw std::invalid_argument("A structural edit must preserve the original entity prefix");
        }
        auto particles = static_cast<Particle*>(state.particles.contents);
        auto oldParticles = static_cast<Particle const*>(old.particles.contents);
        auto objects = static_cast<ObjectEnergy const*>(state.objectEnergies.contents);
        auto oldObjects = static_cast<ObjectEnergy const*>(old.objectEnergies.contents);
        for (UInt i = 0; i < old.parameters.particleCount; ++i)
        {
            if (objects[i].id != oldObjects[i].id)
            {
                throw std::invalid_argument("A structural edit reordered original objects");
            }
        }
        for (UInt i = 0; i < old.parameters.particleCount; ++i)
        {
            particles[i].flags = (particles[i].flags & ~UInt(DETACHED_PARTICLE)) | (oldParticles[i].flags & DETACHED_PARTICLE);
        }
        auto energies = static_cast<EnergyMetadata*>(state.energyMetadata.contents);
        auto oldEnergies = static_cast<EnergyMetadata const*>(old.energyMetadata.contents);
        auto particlesForEnergy = static_cast<EnergyParticle*>(state.energyParticles.contents);
        auto energyRandom = static_cast<RandomState*>(state.energyRandomStates.contents);
        auto oldEnergyRandom = static_cast<RandomState const*>(old.energyRandomStates.contents);
        std::unordered_map<UInt64, UInt> energyIndices;
        for (UInt i = 0; i < state.energyCount; ++i)
        {
            energyIndices.emplace(energies[i].id, i);
        }
        std::vector<EnergyParticle> orderedParticles;
        std::vector<EnergyMetadata> orderedMetadata;
        std::vector<RandomState> orderedRandom;
        orderedParticles.reserve(state.energyCount);
        orderedMetadata.reserve(state.energyCount);
        orderedRandom.reserve(state.energyCount);
        std::vector<bool> retained(state.energyCount);
        for (UInt i = 0; i < old.energyCount; ++i)
        {
            auto found = energyIndices.find(oldEnergies[i].id);
            if (found == energyIndices.end())
            {
                throw std::invalid_argument("A structural edit removed an original energy particle");
            }
            auto index = found->second;
            retained.at(index) = true;
            orderedParticles.push_back(particlesForEnergy[index]);
            orderedMetadata.push_back(oldEnergies[i]);
            orderedRandom.push_back(oldEnergyRandom[i]);
        }
        for (UInt i = 0; i < state.energyCount; ++i)
        {
            if (!retained.at(i))
            {
                orderedParticles.push_back(particlesForEnergy[i]);
                orderedMetadata.push_back(energies[i]);
                orderedRandom.push_back(energyRandom[i]);
            }
        }
        if (state.energyCount != 0)
        {
            std::memcpy(particlesForEnergy, orderedParticles.data(), orderedParticles.size() * sizeof(EnergyParticle));
            std::memcpy(energies, orderedMetadata.data(), orderedMetadata.size() * sizeof(EnergyMetadata));
            std::memcpy(energyRandom, orderedRandom.data(), orderedRandom.size() * sizeof(RandomState));
        }
        auto copy = [](id<MTLBuffer> target, id<MTLBuffer> source, std::size_t size)
        {
            if (size != 0 && target.length >= size && source.length >= size)
            {
                std::memcpy(target.contents, source.contents, size);
            }
        };
        auto objectRandomBytes = std::size_t(old.parameters.particleCount) * sizeof(RandomState);
        copy(state.randomStates, old.randomStates, objectRandomBytes);
        copy(state.radiationRandomStates, old.radiationRandomStates, objectRandomBytes);
        copy(state.removalRandomStates, old.removalRandomStates, objectRandomBytes);
        copy(state.attackerRandomStates, old.attackerRandomStates, objectRandomBytes);
        copy(state.injectorRandomStates, old.injectorRandomStates, objectRandomBytes);
        copy(state.muscleRandomStates, old.muscleRandomStates, objectRandomBytes);
        copy(state.densities, old.densities, std::size_t(old.parameters.particleCount) * sizeof(float));
        auto before = previous.getSceneView();
        auto after = getSceneView();
        std::unordered_map<UInt64, CreatureStateData const*> oldCreatures;
        for (auto const& creature : before.creatureStates)
        {
            oldCreatures.emplace(creature.id, &creature);
        }
        auto creatures = static_cast<CreatureStateData*>(state.creatureStates.contents);
        for (UInt i = 0; i < state.creatureCount; ++i)
        {
            if (auto found = oldCreatures.find(creatures[i].id); found != oldCreatures.end())
            {
                creatures[i].frontAngle = found->second->frontAngle;
                creatures[i].constructorInflowCellId = found->second->constructorInflowCellId;
                creatures[i].constructorInflowLock = found->second->constructorInflowLock;
            }
        }
        std::unordered_map<UInt64, UInt64> oldGenomeAncestors;
        for (auto const& genome : before.genomeStates)
        {
            oldGenomeAncestors.emplace(genome.id, genome.ancestorId);
        }
        auto genomes = static_cast<GenomeStateData*>(state.genomeStates.contents);
        for (UInt i = 0; i < state.genomeCount; ++i)
        {
            if (auto found = oldGenomeAncestors.find(genomes[i].id); found != oldGenomeAncestors.end())
            {
                genomes[i].ancestorId = found->second;
            }
        }
        auto sensorRandom = static_cast<RandomState*>(state.sensorRandomStates.contents);
        auto oldSensorRandom = static_cast<RandomState const*>(old.sensorRandomStates.contents);
        if (state.enableSensors && old.enableSensors)
        {
            for (UInt i = 0; i < old.parameters.particleCount; ++i)
            {
                auto source = before.sensorCellIndices[i];
                auto target = after.sensorCellIndices[i];
                if (source >= PACKED_CELL_SHARED_SLOTS && target >= PACKED_CELL_SHARED_SLOTS
                    && before.signalCells[i].type == SIGNAL_SENSOR_CELL && after.signalCells[i].type == SIGNAL_SENSOR_CELL)
                {
                    sensorRandom[target] = oldSensorRandom[source];
                }
            }
        }
        state.nextEntityId = old.nextEntityId == 0 || state.nextEntityId == 0 ? 0 : std::max(state.nextEntityId, old.nextEntityId);
        state.maxObjectId = std::max(state.maxObjectId, old.maxObjectId);
        state.nextLineageId = std::max(state.nextLineageId, old.nextLineageId);
    }

    void MetalPhysics::editTopology(std::span<UInt const> selection, TopologyEdit const& edit)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            if (!state.usesConnectionSlots() || !std::isfinite(edit.start.x) || !std::isfinite(edit.start.y)
                || !std::isfinite(edit.end.x) || !std::isfinite(edit.end.y))
            {
                throw std::invalid_argument("Metal topology editing requires mutable connection slots and finite cut coordinates");
            }
            if (state.parameters.particleCount == 0 && selection.empty())
            {
                return;
            }
            MetalTopologyEditor editor(
                {static_cast<Particle*>(state.particles.contents), state.parameters.particleCount},
                {static_cast<Connection*>(state.connections.contents), state.connections.length / sizeof(Connection)},
                {static_cast<ParticleProperties const*>(state.properties.contents), state.parameters.particleCount},
                selection, state.parameters.worldSize, state.configuration.maxBindingDistance);
            editor.apply(edit);
            UInt count = 0;
            auto objects = static_cast<Particle const*>(state.particles.contents);
            for (UInt i = 0; i < state.parameters.particleCount; ++i)
            {
                count += objects[i].connectionCount;
            }
            state.liveConnectionCount = count;
            state.rebuildIncomingConnections();
        }
    }

    void MetalPhysics::removeEntities(std::span<UInt const> objects, std::span<UInt const> energies)
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto validate = [](std::span<UInt const> indices, UInt count)
            {
                if (indices.size() > count)
                {
                    throw std::invalid_argument("Metal removal exceeds the live entity count");
                }
                for (std::size_t i = 0; i < indices.size(); ++i)
                {
                    if (indices[i] >= count || (i != 0 && indices[i - 1] >= indices[i]))
                    {
                        throw std::invalid_argument("Metal removal indices must be valid, unique, and ordered");
                    }
                }
            };
            validate(objects, state.parameters.particleCount);
            validate(energies, state.energyCount);
            if (objects.empty() && energies.empty())
            {
                return;
            }
            auto originalCount = state.parameters.particleCount;
            auto energyCount = state.energyCount - UInt(energies.size());
            auto energyScan = energies.empty() ? decltype(state.energyScanLevels){} : state.makeScanLevels(energyCount);
            if (!objects.empty())
            {
                std::memset(state.objectRemovalFlags.contents, 0, std::size_t(originalCount) * sizeof(UInt));
                auto flags = static_cast<UInt*>(state.objectRemovalFlags.contents);
                for (auto index : objects)
                {
                    flags[index] = 1;
                }
                state.removalOriginalCount = originalCount;
                state.pendingObjectRemovals = UInt(objects.size());
                state.compactRemovedObjects();
            }
            auto particles = static_cast<EnergyParticle*>(state.energyParticles.contents);
            auto metadata = static_cast<EnergyMetadata*>(state.energyMetadata.contents);
            auto random = static_cast<RandomState*>(state.energyRandomStates.contents);
            std::size_t removed = 0;
            UInt destination = 0;
            for (UInt source = 0; source < state.energyCount; ++source)
            {
                if (removed < energies.size() && energies[removed] == source)
                {
                    ++removed;
                    continue;
                }
                particles[destination] = particles[source];
                metadata[destination] = metadata[source];
                random[destination] = random[source];
                ++destination;
            }
            if (!energies.empty())
            {
                state.energyScanLevels = std::move(energyScan);
                state.energyCount = energyCount;
            }
        }
    }

    StatisticsReadback MetalPhysics::getStatisticsReadback() const
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto view = getSceneView();
            StatisticsReadback result;
            std::unordered_map<UInt64, UInt> genomes;
            genomes.reserve(view.genomeStates.size());
            for (std::size_t i = 0; i < view.genomeStates.size(); ++i)
            {
                genomes.emplace(view.genomeStates[i].id, UInt(i));
            }
            result.creatureGenomeIndices.reserve(view.creatureStates.size());
            for (auto const& creature : view.creatureStates)
            {
                auto found = genomes.find(creature.genomeId);
                result.creatureGenomeIndices.push_back(found == genomes.end() ? UInt(INVALID_INDEX) : found->second);
            }
            auto blockCount = [](id<MTLComputePipelineState> pipeline, UInt count) -> UInt
            {
                if (count == 0)
                {
                    return 0;
                }
                auto width = std::min(NSUInteger(count), std::min(pipeline.maxTotalThreadsPerThreadgroup, pipeline.threadExecutionWidth * 4));
                return UInt((std::uint64_t(count) + width - 1) / width);
            };
            auto objectBlocks = blockCount(state.statisticsObjectsPipeline, state.parameters.particleCount);
            auto energyBlocks = blockCount(state.statisticsEnergiesPipeline, state.energyCount);
            auto ensure = [&](id<MTLBuffer> __strong& buffer, std::size_t bytes)
            {
                bytes = std::max(bytes, std::size_t(4));
                if (buffer == nil || buffer.length < bytes)
                {
                    buffer = state.makeBuffer(bytes);
                }
            };
            ensure(state.statisticsCreatures, view.creatureStates.size() * sizeof(StatisticsCreatureData));
            ensure(state.statisticsCreatureGenomes, result.creatureGenomeIndices.size() * sizeof(UInt));
            ensure(state.statisticsActiveGenomes, view.genomeStates.size() * sizeof(UInt));
            ensure(state.statisticsColors, view.genomeStates.size() * sizeof(UInt));
            ensure(state.statisticsBlocks, (std::size_t(objectBlocks) + energyBlocks) * sizeof(StatisticsBlockData));
            ensure(state.statisticsStatus, sizeof(UInt));
            if (!result.creatureGenomeIndices.empty())
            {
                std::memcpy(sharedBufferContents(state.statisticsCreatureGenomes), result.creatureGenomeIndices.data(),
                    result.creatureGenomeIndices.size() * sizeof(UInt));
            }
            std::memset(sharedBufferContents(state.statisticsStatus), 0, sizeof(UInt));
            auto commands = state.makeCommandBuffer();
            std::array<UInt, 2> initialize{state.creatureCount, state.genomeCount};
            state.encodeArguments(commands, state.statisticsInitializePipeline, std::max(state.creatureCount, state.genomeCount),
                {state.statisticsCreatures, state.statisticsActiveGenomes, state.statisticsColors}, initialize);
            std::array<UInt, 3> objects{state.parameters.particleCount, state.creatureCount, state.genomeCount};
            state.encodeArguments(commands, state.statisticsObjectsPipeline, state.parameters.particleCount,
                {state.properties, state.objectEnergies, state.cellStates, state.signalCells, state.statisticsCreatures,
                    state.statisticsCreatureGenomes, state.statisticsActiveGenomes, state.statisticsBlocks, state.statisticsStatus}, objects);
            std::array<UInt, 2> energies{state.energyCount, objectBlocks};
            state.encodeArguments(commands, state.statisticsEnergiesPipeline, state.energyCount,
                {state.energyParticles, state.statisticsBlocks, state.statisticsStatus}, energies);
            std::array<UInt, 2> genomeArguments{state.genomeCount, state.genomeNodeCount};
            state.encodeArguments(commands, state.statisticsGenomesPipeline, state.genomeCount,
                {state.genomeStates, state.genomeNodes, state.statisticsActiveGenomes, state.statisticsColors, state.statisticsStatus}, genomeArguments);
            state.complete(commands);
            auto status = *static_cast<UInt const*>(sharedBufferContents(state.statisticsStatus));
            if ((status & (STATISTICS_INVALID_TYPE | STATISTICS_INVALID_CREATURE | STATISTICS_INVALID_GENOME | STATISTICS_INVALID_COLOR)) != 0)
            {
                throw std::invalid_argument("Metal GPU statistics encountered invalid live metadata: " + std::to_string(status));
            }
            result.requiresCpuEnergy = (status & STATISTICS_CPU_ENERGY) != 0;
            result.hasZeroCellId = (status & STATISTICS_ZERO_CELL_ID) != 0;
            for (auto const& block : sharedBufferView<StatisticsBlockData>(state.statisticsBlocks, std::size_t(objectBlocks) + energyBlocks))
            {
                for (std::size_t i = 0; i < result.typeCounts.size(); ++i)
                {
                    result.typeCounts.at(i) += block.typeCounts[i];
                }
                UInt64 carry = 0;
                for (std::size_t i = 0; i < result.energy.size(); ++i)
                {
                    auto sum = UInt64(result.energy.at(i)) + block.energy[i] + carry;
                    result.energy.at(i) = UInt(sum);
                    carry = sum >> 32;
                }
                if (carry != 0)
                {
                    throw std::overflow_error("Metal GPU statistics energy accumulator overflowed");
                }
            }
            auto creatures = sharedBufferView<StatisticsCreatureData>(state.statisticsCreatures, state.creatureCount);
            result.creatures.assign(creatures.begin(), creatures.end());
            auto colors = sharedBufferView<UInt>(state.statisticsColors, state.genomeCount);
            result.genomeColors.assign(colors.begin(), colors.end());
            if (state.profileSteps)
            {
                auto bytes = std::size_t(objectBlocks + energyBlocks) * sizeof(StatisticsBlockData)
                    + creatures.size_bytes() + colors.size_bytes() + sizeof(UInt);
                std::clog << "metal_statistics_profile objects=" << state.parameters.particleCount
                          << " creatures=" << state.creatureCount << " genomes=" << state.genomeCount
                          << " readback_bytes=" << bytes << " cpu_energy_fallback=" << result.requiresCpuEnergy << '\n';
            }
            return result;
        }
    }

    std::vector<EnergyParticle> MetalPhysics::getEnergyParticles() const
    {
        std::vector<EnergyParticle> result(_impl->energyCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->energyParticles), result.size() * sizeof(EnergyParticle));
        }
        return result;
    }

    float MetalPhysics::getExternalEnergy() const
    {
        return budgetToFloat(static_cast<BudgetState const*>(sharedBufferContents(_impl->budgetState))->energy);
    }

    std::vector<ObjectEnergy> MetalPhysics::getObjectEnergies() const
    {
        std::vector<ObjectEnergy> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->objectEnergies), result.size() * sizeof(ObjectEnergy));
        }
        return result;
    }

    SceneView MetalPhysics::getSceneView() const
    {
        auto count = _impl->parameters.particleCount;
        auto sensorHeader = static_cast<PackedCellStorageHeader const*>(sharedBufferContents(_impl->sensorCells));
        auto sensorBytes = std::uint64_t(sensorHeader->dataOffsetWords) * sizeof(UInt)
            + std::uint64_t(sensorHeader->slotCapacity) * sizeof(SensorCellData);
        if (sensorHeader->slotCount < PACKED_CELL_SHARED_SLOTS || sensorHeader->slotCount > sensorHeader->slotCapacity
            || sensorHeader->objectCapacity < count
            || std::uint64_t(sensorHeader->dataOffsetWords) < std::uint64_t(PACKED_CELL_HEADER_WORDS) + sensorHeader->objectCapacity
            || sensorHeader->dataOffsetWords % 2 != 0 || sensorBytes > _impl->sensorCells.length)
        {
            throw std::logic_error("Invalid Metal packed sensor storage layout");
        }
        auto sensorValues = reinterpret_cast<SensorCellData const*>(static_cast<UInt const*>(sharedBufferContents(_impl->sensorCells))
            + sensorHeader->dataOffsetWords);
        return {
            .particles = sharedBufferView<Particle>(_impl->particles, count),
            .connections = sharedBufferView<Connection>(_impl->connections, _impl->parameters.connectionCount),
            .properties = sharedBufferView<ParticleProperties>(_impl->properties, count),
            .objectEnergies = sharedBufferView<ObjectEnergy>(_impl->objectEnergies, count),
            .energies = sharedBufferView<EnergyParticle>(_impl->energyParticles, _impl->energyCount),
            .cellStates = sharedBufferView<CellStateData>(_impl->cellStates, count),
            .creatureStates = sharedBufferView<CreatureStateData>(_impl->creatureStates, _impl->creatureCount),
            .neuralStates = sharedBufferView<NeuralStateData>(_impl->neuralStates, count),
            .signalCells = sharedBufferView<SignalCellData>(_impl->signalCells, count),
            .signalEntries = sharedBufferView<SignalEntryData>(_impl->signalEntries, _impl->signalEntryCount),
            .sensorCells = {sensorValues, count == 0 ? 0 : sensorHeader->slotCount},
            .muscleCells = sharedBufferView<MuscleCellData>(_impl->muscleCells, count),
            .genomeStates = sharedBufferView<GenomeStateData>(_impl->genomeStates, _impl->genomeCount),
            .genomeNodes = sharedBufferView<GenomeNodeTemplate>(_impl->genomeNodes, _impl->genomeNodeCount),
            .neuralNetworks = sharedBufferView<NeuralNetworkData>(_impl->neuralNetworks, count == 0 ? 0 : _impl->neuralNetworkCount),
            .neuralNetworkIndices = sharedBufferView<UInt>(_impl->neuralNetworkIndices, count),
            .genomeGenes = sharedBufferView<GenomeGeneData>(_impl->genomeGenes, _impl->genomeGeneCount),
            .genomeEntries = sharedBufferView<SignalEntryData>(_impl->genomeEntries, _impl->genomeEntryCount),
            .genomeConstructors = sharedBufferView<ConstructorNodeData>(_impl->constructorNodes, _impl->genomeNodeCount),
            .sensorCellIndices = {reinterpret_cast<UInt const*>(sensorHeader + 1), count}};
    }

    std::vector<Particle> MetalPhysics::getParticles() const
    {
        std::vector<Particle> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->particles), result.size() * sizeof(Particle));
        }
        return result;
    }

    std::vector<ParticleProperties> MetalPhysics::getParticleProperties() const
    {
        std::vector<ParticleProperties> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->properties), result.size() * sizeof(ParticleProperties));
        }
        return result;
    }

    std::vector<std::uint64_t> MetalPhysics::getObjectIds() const
    {
        std::vector<std::uint64_t> result;
        auto energies = static_cast<ObjectEnergy const*>(sharedBufferContents(_impl->objectEnergies));
        for (UInt i = 0; i < _impl->parameters.particleCount; ++i)
        {
            result.push_back(energies[i].id);
        }
        return result;
    }

    std::vector<CellStateData> MetalPhysics::getCellStates() const
    {
        std::vector<CellStateData> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->cellStates), result.size() * sizeof(CellStateData));
        }
        return result;
    }

    std::vector<CreatureStateData> MetalPhysics::getCreatureStates() const
    {
        std::vector<CreatureStateData> result(_impl->creatureCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->creatureStates), result.size() * sizeof(CreatureStateData));
        }
        return result;
    }

    std::vector<NeuralStateData> MetalPhysics::getNeuralStates() const
    {
        std::vector<NeuralStateData> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->neuralStates), result.size() * sizeof(NeuralStateData));
        }
        return result;
    }

    std::vector<SignalCellData> MetalPhysics::getSignalCells() const
    {
        std::vector<SignalCellData> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->signalCells), result.size() * sizeof(SignalCellData));
        }
        return result;
    }

    std::vector<SignalEntryData> MetalPhysics::getSignalEntries() const
    {
        std::vector<SignalEntryData> result(_impl->signalEntryCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->signalEntries), result.size() * sizeof(SignalEntryData));
        }
        return result;
    }

    std::vector<MuscleResult> MetalPhysics::getMuscleResults() const
    {
        std::vector<MuscleResult> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->muscleResults), result.size() * sizeof(MuscleResult));
        }
        return result;
    }

    std::vector<MuscleCellData> MetalPhysics::getMuscleCells() const
    {
        std::vector<MuscleCellData> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->muscleCells), result.size() * sizeof(MuscleCellData));
        }
        return result;
    }

    std::vector<NeuralNetworkData> MetalPhysics::getNeuralNetworks() const
    {
        std::vector<NeuralNetworkData> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            auto view = getSceneView();
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                std::memcpy(&result.at(i), &view.getNeuralNetwork(i), sizeof(NeuralNetworkData));
            }
        }
        return result;
    }

    std::vector<GenomeStateData> MetalPhysics::getGenomeStates() const
    {
        std::vector<GenomeStateData> result(_impl->genomeCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->genomeStates), result.size() * sizeof(GenomeStateData));
        }
        return result;
    }

    std::vector<GenomeGeneData> MetalPhysics::getGenomeGenes() const
    {
        std::vector<GenomeGeneData> result(_impl->genomeGeneCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->genomeGenes), result.size() * sizeof(GenomeGeneData));
        }
        return result;
    }

    std::vector<GenomeNodeTemplate> MetalPhysics::getGenomeNodes() const
    {
        std::vector<GenomeNodeTemplate> result(_impl->genomeNodeCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->genomeNodes), result.size() * sizeof(GenomeNodeTemplate));
        }
        return result;
    }

    std::vector<SignalEntryData> MetalPhysics::getGenomeEntries() const
    {
        std::vector<SignalEntryData> result(_impl->genomeEntryCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->genomeEntries), result.size() * sizeof(SignalEntryData));
        }
        return result;
    }

    std::vector<SensorCellData> MetalPhysics::getSensorCells() const
    {
        auto view = getSceneView();
        std::vector<SensorCellData> result;
        result.reserve(view.particles.size());
        for (std::size_t i = 0; i < view.particles.size(); ++i)
        {
            result.push_back(view.getSensorCell(i));
        }
        return result;
    }

    RandomState MetalPhysics::getSensorRandomState(UInt objectIndex) const
    {
        auto view = getSceneView();
        if (!_impl->enableSensors || objectIndex >= view.sensorCellIndices.size())
        {
            throw std::invalid_argument("Metal sensor random state requires an enabled private sensor slot");
        }
        auto slot = view.sensorCellIndices[objectIndex];
        if (slot < PACKED_CELL_SHARED_SLOTS || slot >= view.sensorCells.size())
        {
            throw std::invalid_argument("Metal sensor random state requires a valid private sensor slot");
        }
        return static_cast<RandomState const*>(sharedBufferContents(_impl->sensorRandomStates))[slot];
    }

    std::vector<SensorDetectionData> MetalPhysics::getSensorDetections() const
    {
        std::vector<SensorDetectionData> result(std::size_t(_impl->sensorCount) * SENSOR_TAG_LIMIT);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->sensorDetections), result.size() * sizeof(SensorDetectionData));
        }
        return result;
    }

    SensorDetectionAnalysis MetalPhysics::analyzeSensorDetections() const
    {
        SensorDetectionAnalysis result;
        result.ranges.resize(_impl->creatureCount);
        if (!result.ranges.empty())
        {
            std::memcpy(result.ranges.data(), sharedBufferContents(_impl->sensorDetectionRanges), result.ranges.size() * sizeof(IndexRange));
            auto last = result.ranges.back();
            auto count = std::uint64_t(last.start) + last.count;
            if (count > std::uint64_t(_impl->sensorCount) * SENSOR_TAG_LIMIT)
            {
                throw std::runtime_error("Metal sensor detection index exceeds its reserved population");
            }
            result.indices.resize(std::size_t(count));
            if (!result.indices.empty())
            {
                std::memcpy(result.indices.data(), sharedBufferContents(_impl->sensorDetectionIndices), result.indices.size() * sizeof(UInt));
            }
        }
        return result;
    }

    std::vector<AttackerResult> MetalPhysics::getAttackerResults() const
    {
        std::vector<AttackerResult> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->attackerResults), result.size() * sizeof(AttackerResult));
        }
        return result;
    }

    std::vector<InjectorResult> MetalPhysics::getInjectorResults() const
    {
        std::vector<InjectorResult> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->injectorResults), result.size() * sizeof(InjectorResult));
        }
        return result;
    }

    std::vector<Float2> MetalPhysics::getLayerPositions() const
    {
        std::vector<Float2> result;
        auto layers = static_cast<Layer const*>(sharedBufferContents(_impl->layers));
        for (UInt i = 0; i < _impl->parameters.layerCount; ++i)
        {
            result.push_back(layers[i].position);
        }
        return result;
    }

    std::vector<Float2> MetalPhysics::getSourcePositions() const
    {
        std::vector<Float2> result;
        auto sources = static_cast<RadiationSource const*>(sharedBufferContents(_impl->sources));
        for (UInt i = 0; i < _impl->sourceCount; ++i)
        {
            result.push_back(sources[i].position);
        }
        return result;
    }

    std::vector<UInt> MetalPhysics::getActiveSourceFlags() const
    {
        std::vector<UInt> result(_impl->sourceCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->activeSources), result.size() * sizeof(UInt));
        }
        return result;
    }

    std::vector<UInt> MetalPhysics::getForceDecayFlags() const
    {
        std::vector<UInt> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->forceDecayFlags), result.size() * sizeof(UInt));
        }
        return result;
    }

    GraphUpdateStats MetalPhysics::getGraphUpdateStats() const
    {
        return _impl->graphUpdateStats;
    }

    RigidityAnalysis MetalPhysics::getRigidityAnalysis() const
    {
        RigidityAnalysis result;
        if (!_impl->hasRigidityResult)
        {
            return result;
        }
        result.timestep = _impl->lastRigidityTimestep;
        result.labels.resize(_impl->parameters.particleCount);
        result.clusters.resize(_impl->parameters.particleCount);
        std::memcpy(result.labels.data(), sharedBufferContents(_impl->rigidLabels), result.labels.size() * sizeof(UInt));
        std::memcpy(result.clusters.data(), sharedBufferContents(_impl->rigidClusters), result.clusters.size() * sizeof(RigidCluster));
        for (UInt i = 0; i < result.clusters.size(); ++i)
        {
            if (result.clusters.at(i).count != 0)
            {
                result.activeClusters.push_back(i);
            }
        }
        return result;
    }

    std::vector<Connection> MetalPhysics::getConnectionStorage() const
    {
        std::vector<Connection> result(_impl->parameters.connectionCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->connections), result.size() * sizeof(Connection));
        }
        return result;
    }

    ConnectionAnalysis MetalPhysics::analyzeConnections() const
    {
        ConnectionAnalysis result;
        result.incomingRanges.resize(_impl->parameters.particleCount);
        result.incoming.resize(_impl->liveConnectionCount);
        if (!result.incomingRanges.empty())
        {
            std::memcpy(result.incomingRanges.data(), sharedBufferContents(_impl->incomingRanges), result.incomingRanges.size() * sizeof(IndexRange));
        }
        if (!result.incoming.empty())
        {
            std::memcpy(result.incoming.data(), sharedBufferContents(_impl->incomingConnections), result.incoming.size() * sizeof(IncomingConnection));
        }
        return result;
    }

    std::vector<Float2> MetalPhysics::getVerletAccelerations()
    {
        std::vector<Float2> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            @autoreleasepool
            {
                auto commands = _impl->makeCommandBuffer();
                _impl->encodeAccelerations(commands, _impl->initialAccelerations);
                _impl->complete(commands);
                std::memcpy(result.data(), sharedBufferContents(_impl->initialAccelerations), result.size() * sizeof(Float2));
            }
        }
        return result;
    }

    std::vector<float> MetalPhysics::getDensities() const
    {
        std::vector<float> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            std::memcpy(result.data(), sharedBufferContents(_impl->densities), result.size() * sizeof(float));
        }
        return result;
    }

    std::vector<SphResult> MetalPhysics::analyzeSph()
    {
        std::vector<SphResult> result(_impl->parameters.particleCount);
        if (!result.empty())
        {
            @autoreleasepool
            {
                auto commands = _impl->makeCommandBuffer();
                _impl->encodeSph(commands);
                _impl->complete(commands);
                std::memcpy(result.data(), sharedBufferContents(_impl->sphResults), result.size() * sizeof(SphResult));
            }
        }
        return result;
    }

    GridAnalysis MetalPhysics::analyzeGrid()
    {
        @autoreleasepool
        {
            auto& state = *_impl;
            auto commands = state.makeCommandBuffer();
            state.rebuildGrid(commands);
            state.encode(
                commands, state.neighborPipeline, state.parameters.particleCount, {state.particles, state.gridHeads, state.gridEntries, state.neighborCounts});
            state.complete(commands);
            GridAnalysis result;
            std::memcpy(&result.entryCount, state.gridEntryCount.contents, sizeof(UInt));
            result.neighborCounts.resize(state.parameters.particleCount);
            if (!result.neighborCounts.empty())
            {
                std::memcpy(result.neighborCounts.data(), state.neighborCounts.contents, result.neighborCounts.size() * sizeof(UInt));
            }
            return result;
        }
    }
}
