#include "MetalPhysicsSettingsConverter.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace AlienMetal
{
    static_assert(Const::GeneStiffness_Min == 0.05f && Const::GeneStiffness_Max == 1.0f);
    static_assert(CIRCULAR_LAYER == UInt(LayerShapeType_Circular) && RECTANGULAR_LAYER == UInt(LayerShapeType_Rectangular));
    static_assert(NO_FORCE_FIELD == UInt(ForceField_None) && RADIAL_FORCE_FIELD == UInt(ForceField_Radial));
    static_assert(CENTRAL_FORCE_FIELD == UInt(ForceField_Central) && LINEAR_FORCE_FIELD == UInt(ForceField_Linear));
    static_assert(PERLIN_FORCE_FIELD == UInt(ForceField_PerlinNoise));
    static_assert(CONNECTION_LIMIT == UInt(MAX_OBJECT_CONNECTIONS));
    static_assert(SOURCE_LIMIT == UInt(MAX_SOURCES));
    static_assert(CIRCULAR_SOURCE == UInt(SourceShapeType_Circular) && RECTANGULAR_SOURCE == UInt(SourceShapeType_Rectangular));

    PhysicsSettings MetalPhysicsSettingsConverter::convert(IntVector2D const& worldSize, SimulationParameters const& parameters, std::uint64_t initialTimestep)
    {
        if (worldSize.x <= 0 || worldSize.y <= 0 || parameters.numLayers < 0 || parameters.numLayers > MAX_LAYERS
            || parameters.numSources < 0 || parameters.numSources > MAX_SOURCES)
        {
            throw std::invalid_argument("Invalid ALIEN world size or parameter layer/source count");
        }
        PhysicsSettings result;
        result.worldWidth = UInt(worldSize.x);
        result.worldHeight = UInt(worldSize.y);
        result.initialTimestep = initialTimestep;
        result.newLineageThreshold = parameters.newLineageThreshold.value;
        result.genomeMetaMutationSigmas = {
            parameters.neuronsMetaMutationsSigma.value,
            parameters.connectionsMetaMutationsSigma.value,
            parameters.cellTypePropertiesMetaMutationsSigma.value,
            parameters.geometryMetaMutationsSigma.value,
            parameters.cellTypeModeMetaMutationsSigma.value,
            parameters.cellTypeMetaMutationsSigma.value,
            parameters.customizationMetaMutationsSigma.value,
            parameters.voidMetaMutationsSigma.value,
            parameters.extendGeneMetaMutationsSigma.value,
            parameters.addNodeMetaMutationsSigma.value,
            parameters.trimGeneMetaMutationsSigma.value,
            parameters.deleteNodeMetaMutationsSigma.value,
            parameters.copyNodeSectionMetaMutationsSigma.value,
            parameters.moveNodeSectionMetaMutationsSigma.value,
            parameters.rollOutGeneMetaMutationsSigma.value,
            parameters.compactGeneMetaMutationsSigma.value,
            parameters.addGeneMetaMutationsSigma.value,
            parameters.duplicateGeneMetaMutationsSigma.value,
            parameters.deleteGeneMetaMutationsSigma.value,
            parameters.swapGeneMetaMutationsSigma.value,
            parameters.constructorMetaMutationsSigma.value};
        for (UInt source = 0; source < COLOR_COUNT; ++source)
        {
            UInt mask = 0;
            for (UInt target = 0; target < COLOR_COUNT; ++target)
            {
                if (parameters.customizationTransitionMatrix.value[source][target])
                {
                    mask |= 1u << target;
                }
            }
            result.customizationTransitions.at(source) = mask;
        }
        result.timestepSize = parameters.timestepSize.value;
        result.smoothingLength = parameters.smoothingLength.value;
        result.pressureStrength = parameters.pressureStrength.value;
        result.viscosityStrength = parameters.viscosityStrength.value;
        result.minObjectDistance = parameters.minObjectDistance.value;
        result.maxVelocity = parameters.maxVelocity.value;
        result.maxAcceleration = SimulationParameters::maxAcceleration;
        result.friction = parameters.friction.baseValue;
        result.innerFriction = parameters.innerFriction.value;
        result.rigidity = parameters.rigidity.baseValue;
        result.enableAngularForces = true;
        result.enableFluidForces = true;
        result.enableBondBreaking = true;
        result.enableForceDecay = true;
        result.enableFusion = true;
        result.enableEnergyMerging = true;
        result.enableEnergyAbsorption = true;
        result.enableEnergySplitting = true;
        result.enableRadiation = true;
        result.enableCellAging = true;
        result.enableCellStates = true;
        result.enableCellEnergyFlow = true;
        result.enableDigestorConversion = true;
        result.enableNeuralSignals = true;
        result.enableCellEvents = true;
        result.enableSignalCellFunctions = true;
        result.enableDepots = true;
        result.enableCommunication = true;
        result.enableSensors = true;
        result.enableAttackers = true;
        result.enableInjectors = true;
        result.enableMuscles = true;
        result.enableVoids = true;
        result.enableDetonators = true;
        result.enableReconnectors = true;
        result.enableInstantCellRemoval = true;
        result.enableCellDecay = true;
        result.attackerStrength = parameters.attackerStrength.value;
        result.attackerSizeProtection = parameters.attackerSizeProtection.baseValue;
        result.enableEnergyTransformation = parameters.particleTransformationAllowed.value;
        result.enableColorTransitions = parameters.colorTransitionRulesToggle.value;
        result.radiationProbability = SimulationParameters::radiationProbability;
        result.radiationVelocityMultiplier = SimulationParameters::radiationVelocityMultiplier;
        result.radiationVelocityPerturbation = SimulationParameters::radiationVelocityPerturbation;
        result.fusionVelocity = parameters.objectFusionVelocity.baseValue;
        result.forceDecayProbability = SimulationParameters::maxForceDecayProbability;
        result.externalEnergy = parameters.externalEnergy.value;
        result.externalEnergyBackflowLimit = parameters.externalEnergyBackflowLimit.value;
        for (UInt color = 0; color < COLOR_COUNT; ++color)
        {
            result.sensorRadius.at(color) = parameters.sensorRadius.value[color];
            result.detonatorRadius.at(color) = parameters.detonatorRadius.value[color];
            result.reconnectorRadius.at(color) = parameters.reconnectorRadius.value[color];
            result.detonatorChainProbability.at(color) = parameters.detonatorChainExplosionProbability.value[color];
            result.cellDeathProbability.at(color) = parameters.cellDeathProbability.baseValue[color];
            result.maxCellAge.at(color) = parameters.maxCellAge.value[color];
            result.maxFreeCellAge.at(color) = parameters.freeCellMaxAge.value[color];
            result.muscleEnergyCost.at(color) = parameters.muscleEnergyCost.value[color];
            result.muscleMovementAcceleration.at(color) = parameters.muscleMovementAcceleration.value[color];
            result.muscleCrawlingAcceleration.at(color) = parameters.muscleCrawlingAcceleration.value[color];
            result.muscleBendingAcceleration.at(color) = parameters.muscleBendingAcceleration.value[color];
            result.injectorRadius.at(color) = parameters.injectorRadius.value[color];
            result.injectorEnergyCost.at(color) = parameters.injectorEnergyCost.value[color];
            result.defenderInjectorStrength.at(color) = parameters.defenderAntiInjectorStrength.value[color];
            result.attackerRadius.at(color) = parameters.attackerRadius.value[color];
            result.attackerEnergyCost.at(color) = parameters.attackerEnergyCost.baseValue[color];
            result.attackerLineageProtection.at(color) = parameters.attackerRelatedLineageProtection.value[color];
            result.defenderStrength.at(color) = parameters.defenderAntiAttackerStrength.value[color];
            for (UInt target = 0; target < COLOR_COUNT; ++target)
            {
                result.attackerFoodChain.at(color).at(target) = parameters.attackerFoodChainColorMatrix.baseValue[color][target];
            }
            result.maxBindingDistance.at(color) = parameters.maxBindingDistance.value[color];
            result.maxForce.at(color) = parameters.maxForce.baseValue[color];
            result.radiationAbsorption.at(color) = parameters.radiationAbsorption.baseValue[color];
            result.particleSplitEnergy.at(color) = parameters.particleSplitEnergy.value[color];
            result.radiationType1Strength.at(color) = parameters.radiationType1_strength.baseValue[color];
            result.radiationType1MinimumAge.at(color) = UInt(parameters.radiationType1_minimumAge.value[color]);
            result.radiationType2Strength.at(color) = parameters.radiationType2_strength.value[color];
            result.radiationType2Threshold.at(color) = parameters.radiationType2_energyThreshold.value[color];
            result.externalEnergyBackflowFactor.at(color) = parameters.externalEnergyBackflowFactor.value[color];
            result.externalEnergyInflowForSources.at(color) = parameters.externalEnergyInflowForSources.value[color];
            result.normalCellEnergy.at(color) = parameters.normalCellEnergy.value[color];
            result.constructorInflowRates.at(color) = parameters.externalEnergyInflowForConstructor.value[color];
            result.constructorConnectingDistance.at(color) = parameters.constructorConnectingCellDistance.value[color];
            result.constructorInflowThresholds.at(color) = parameters.externalEnergyInflowThresholdFactor.value[color];
            result.constructorInflowOnlyFirstOffspring.at(color) = parameters.externalEnergyInflowOnlyForFirstOffspring.value[color] ? 1u : 0u;
            result.minCellEnergy.at(color) = parameters.minCellEnergy.baseValue[color];
            result.maxRawEnergyConductivity.at(color) = parameters.maxRawEnergyConductivity.value[color];
            result.maxRawEnergyConversion.at(color) = parameters.maxRawEnergyConversion.value[color];
            result.colorTransitions.at(color) = {parameters.colorTransitionRules.baseValue[color].duration,
                UInt(parameters.colorTransitionRules.baseValue[color].targetColor)};
        }
        for (int i = 0; i < parameters.numLayers; ++i)
        {
            LayerSettings layer;
            auto const& position = parameters.layerPosition.layerValues[i];
            auto const& velocity = parameters.layerVelocity.layerValues[i];
            auto const& rect = parameters.layerCoreRect.layerValues[i];
            layer.position = {position.x, position.y};
            layer.velocity = {velocity.x, velocity.y};
            layer.coreRect = {rect.x, rect.y};
            layer.coreRadius = parameters.layerCoreRadius.layerValues[i];
            layer.fadeoutRadius = parameters.layerFadeoutRadius.layerValues[i];
            layer.opacity = parameters.layerOpacity.layerValues[i];
            layer.shape = UInt(parameters.layerShape.layerValues[i]);
            layer.forceField = UInt(parameters.layerForceFieldType.layerValues[i].value);
            layer.forceFieldEnabled = parameters.layerForceFieldType.layerValues[i].enabled;
            layer.frictionEnabled = parameters.friction.layerValues[i].enabled;
            layer.friction = parameters.friction.layerValues[i].value;
            layer.maxForceEnabled = parameters.maxForce.layerValues[i].enabled;
            layer.fusionVelocityEnabled = parameters.objectFusionVelocity.layerValues[i].enabled;
            layer.fusionVelocity = parameters.objectFusionVelocity.layerValues[i].value;
            layer.rigidityEnabled = parameters.rigidity.layerValues[i].enabled;
            layer.rigidity = parameters.rigidity.layerValues[i].value;
            layer.radiationAbsorptionEnabled = parameters.radiationAbsorption.layerValues[i].enabled;
            layer.radiationEnabled = parameters.radiationType1_strength.layerValues[i].enabled;
            layer.disableRadiationSources = parameters.disableRadiationSources.layerValues[i];
            layer.colorTransitionsEnabled = parameters.colorTransitionRules.layerValues[i].enabled;
            layer.minCellEnergyEnabled = parameters.minCellEnergy.layerValues[i].enabled;
            layer.cellDeathProbabilityEnabled = parameters.cellDeathProbability.layerValues[i].enabled;
            layer.attackerEnergyCostEnabled = parameters.attackerEnergyCost.layerValues[i].enabled;
            layer.foodChainEnabled = parameters.attackerFoodChainColorMatrix.layerValues[i].enabled;
            layer.attackerSizeProtectionEnabled = parameters.attackerSizeProtection.layerValues[i].enabled;
            layer.attackerSizeProtection = parameters.attackerSizeProtection.layerValues[i].value;
            for (UInt color = 0; color < COLOR_COUNT; ++color)
            {
                layer.maxForce.at(color) = parameters.maxForce.layerValues[i].value[color];
                layer.radiationAbsorption.at(color) = parameters.radiationAbsorption.layerValues[i].value[color];
                layer.radiationStrength.at(color) = parameters.radiationType1_strength.layerValues[i].value[color];
                layer.minCellEnergy.at(color) = parameters.minCellEnergy.layerValues[i].value[color];
                layer.cellDeathProbability.at(color) = parameters.cellDeathProbability.layerValues[i].value[color];
                layer.attackerEnergyCost.at(color) = parameters.attackerEnergyCost.layerValues[i].value[color];
                for (UInt target = 0; target < COLOR_COUNT; ++target)
                {
                    layer.foodChain.at(color).at(target) = parameters.attackerFoodChainColorMatrix.layerValues[i].value[color][target];
                }
                layer.colorTransitions.at(color) = {parameters.colorTransitionRules.layerValues[i].value[color].duration,
                    UInt(parameters.colorTransitionRules.layerValues[i].value[color].targetColor)};
            }
            layer.clockwise = parameters.layerRadialForceFieldOrientation.layerValues[i] == Orientation_Clockwise;
            layer.noiseSpatialSize = parameters.layerPerlinNoiseForceFieldSpatialSize.layerValues[i];
            layer.noiseTemporalSize = parameters.layerPerlinNoiseForceFieldTemporalSize.layerValues[i];
            switch (layer.forceField)
            {
            case RADIAL_FORCE_FIELD:
                layer.forceStrength = parameters.layerRadialForceFieldStrength.layerValues[i];
                layer.forceAngle = parameters.layerRadialForceFieldDriftAngle.layerValues[i];
                break;
            case CENTRAL_FORCE_FIELD:
                layer.forceStrength = parameters.layerCentralForceFieldStrength.layerValues[i];
                break;
            case LINEAR_FORCE_FIELD:
                layer.forceStrength = parameters.layerLinearForceFieldStrength.layerValues[i];
                layer.forceAngle = parameters.layerLinearForceFieldAngle.layerValues[i];
                break;
            case PERLIN_FORCE_FIELD:
                layer.forceStrength = parameters.layerPerlinNoiseForceFieldStrength.layerValues[i];
                break;
            default:
                break;
            }
            result.layers.push_back(layer);
        }
        for (int i = 0; i < parameters.numSources; ++i)
        {
            SourceSettings source;
            auto const& position = parameters.sourcePosition.sourceValues[i];
            auto const& velocity = parameters.sourceVelocity.sourceValues[i];
            auto const& rect = parameters.sourceRectangularRect.sourceValues[i];
            source.position = {position.x, position.y};
            source.velocity = {velocity.x, velocity.y};
            source.rect = {rect.x, rect.y};
            source.radius = parameters.sourceCircularRadius.sourceValues[i];
            source.relativeStrength = parameters.sourceRelativeStrength.sourceValues[i].value;
            source.angle = parameters.sourceRadiationAngle.sourceValues[i].value;
            source.angleEnabled = parameters.sourceRadiationAngle.sourceValues[i].enabled;
            source.shape = UInt(parameters.sourceShapeType.sourceValues[i]);
            result.sources.push_back(source);
        }
        return result;
    }
}
