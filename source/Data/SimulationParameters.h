#pragma once

#include <cstdint>
#include <cstring>

#include <Base/MathTypes.h>

#include "CellTypeConstants.h"
#include "SimulationParametersTypes.h"

struct ParametersSpec;

/**
 * NOTE: header is also included in kernel code
 */
struct SimulationParameters
{
    int numLayers = 0;
    int numSources = 0;
    int layerOrderNumbers[MAX_LAYERS] = {};
    int sourceOrderNumbers[MAX_SOURCES] = {};

    int layerIds[MAX_LAYERS] = {};
    int sourceIds[MAX_SOURCES] = {};

    // General
    BaseParameter<Char64> projectName = {"<unnamed simulation>"};
    LayerParameter<Char64> layerName = {{"<unnamed>"}};
    SourceParameter<Char64> sourceName = {{"<unnamed>"}};
    LayerParameter<float> layerOpacity = {{1.0f}};
    PinnableSourceParameter<float> sourceRelativeStrength = {{{.value = 0.0f, .pinned = false}}};

    // Visualization
    BaseLayerParameter<FloatColorRGB> backgroundColor = {.baseValue = {0.0f, 0.0f, 0.106f}, .layerValues = {{.enabled = true}}};
    BaseParameter<ColorVector<FloatColorRGB>> customizationColors = {getDefaultCustomizationColorVector()};
    BaseParameter<ColorVector<CellColoring>> objectColoring = {ColorVector<CellColoring>::uniform(CellColoring_Customization)};
    BaseParameter<CellType> highlightedCellType = {CellType_Base};
    BaseParameter<float> glow = {0.3f};
    BaseParameter<bool> hardwareRayTracing = {true};
    BaseParameter<float> fluidIllumination = {0.25f};
    BaseParameter<bool> borderlessRendering = {false};
    BaseParameter<bool> gridLines = {false};
    BaseParameter<bool> markReferenceDomain = {true};
    SourceParameter<bool> sourceShowRadiationCenter = {true};
    SourceParameter<FloatColorRGB> sourceLightColor = {{{1.0f, 1.0f, 1.0f}}};
    SourceParameter<float> sourceLightBrightness = {{0.25f}};
    SourceParameter<float> sourceLightRange = {{150.0f}};
    SourceParameter<float> sourceShadowStrength = {{1.0f}};
    LayerParameter<bool> layerShowForceField = {{true}};

    // External energy control
    BaseParameter<float> externalEnergy = {0.0f};
    BaseParameter<ColorVector<float>> externalEnergyInflowForConstructor = {ColorVector<float>::uniform(50.0f)};
    BaseParameter<ColorVector<float>> externalEnergyInflowThresholdFactor = {ColorVector<float>::uniform(0.0f)};
    BaseParameter<ColorVector<bool>> externalEnergyInflowOnlyForFirstOffspring = {ColorVector<bool>::uniform(false)};
    BaseParameter<ColorVector<float>> externalEnergyInflowForSpawningPoints = {ColorVector<float>::uniform(50.0f)};
    BaseParameter<ColorVector<float>> externalEnergyInflowForSources = {ColorVector<float>::uniform(100.0f)};
    BaseParameter<ColorVector<float>> externalEnergyBackflowFactor = {ColorVector<float>::uniform(0.0f)};
    BaseParameter<float> externalEnergyBackflowLimit = {Infinity<float>::value};

    // Location
    LayerParameter<RealVector2D> layerPosition;
    LayerParameter<RealVector2D> layerVelocity;
    LayerParameter<LayerShapeType> layerShape = {{LayerShapeType_Circular}};
    LayerParameter<float> layerCoreRadius = {{100.0f}};
    LayerParameter<RealVector2D> layerCoreRect = {{{100.0f, 100.0f}}};
    LayerParameter<float> layerFadeoutRadius = {{100.0f}};
    SourceParameter<SourceShapeType> sourceShapeType = {{SourceShapeType_Circular}};
    SourceParameter<float> sourceCircularRadius = {{1.0f}};
    SourceParameter<RealVector2D> sourceRectangularRect = {{{30.0f, 60.0f}}};
    SourceParameter<RealVector2D> sourcePosition;
    SourceParameter<RealVector2D> sourceVelocity;

    // Force field
    EnableableLayerParameter<ForceField> layerForceFieldType = {.layerValues = {{ForceField_None, false}}};
    LayerParameter<Orientation> layerRadialForceFieldOrientation = {{Orientation_Clockwise}};
    LayerParameter<float> layerRadialForceFieldStrength = {{0.001f}};
    LayerParameter<float> layerRadialForceFieldDriftAngle = {{0.0f}};
    LayerParameter<float> layerCentralForceFieldStrength = {{0.05f}};
    LayerParameter<float> layerLinearForceFieldAngle = {{0}};
    LayerParameter<float> layerLinearForceFieldStrength = {{0.0001f}};
    LayerParameter<float> layerPerlinNoiseForceFieldStrength = {{0.001f}};
    LayerParameter<float> layerPerlinNoiseForceFieldSpatialSize = {{100.0f}};
    LayerParameter<float> layerPerlinNoiseForceFieldTemporalSize = {{10000.0f}};

    // Physics: Motion
    BaseParameter<float> timestepSize = {1.0f};
    BaseParameter<float> smoothingLength = {0.8f};    // For MotionType_Fluid
    BaseParameter<float> viscosityStrength = {0.1f};  // For MotionType_Fluid
    BaseParameter<float> pressureStrength = {0.1f};   // For MotionType_Fluid
    BaseLayerParameter<float> friction = {.baseValue = 0.001f};
    BaseParameter<float> innerFriction = {0.6f};
    BaseLayerParameter<float> rigidity = {.baseValue = 0.0f};

    // Physics: Thresholds
    BaseParameter<float> maxVelocity = {2.0f};
    BaseLayerParameter<ColorVector<float>> maxForce = {.baseValue = ColorVector<float>::uniform(0.8f)};
    BaseParameter<float> minObjectDistance = {0.3f};
    BaseParameter<ColorVector<float>> maxBindingDistance = {ColorVector<float>::uniform(3.6f)};
    BaseLayerParameter<float> objectFusionVelocity = {.baseValue = 0.1f};
    static float constexpr maxAcceleration = 0.4f;
    static float constexpr maxForceDecayProbability = 0.2f;

    // Radiation
    PinBaseParameter relativeStrengthBasePin = {false};
    LayerParameter<bool> disableRadiationSources = {{false}};
    BaseLayerParameter<ColorVector<float>> radiationAbsorption = {.baseValue = ColorVector<float>::uniform(1.0f)};
    BaseLayerParameter<ColorVector<float>> radiationType1_strength = {.baseValue = ColorVector<float>::uniform(0.0f)};
    BaseParameter<ColorVector<int>> radiationType1_minimumAge = {ColorVector<int>::uniform(0)};
    BaseParameter<ColorVector<float>> radiationType2_strength = {ColorVector<float>::uniform(0.0f)};
    BaseParameter<ColorVector<float>> radiationType2_energyThreshold = {ColorVector<float>::uniform(500.0f)};
    BaseParameter<ColorVector<float>> particleSplitEnergy = {ColorVector<float>::uniform(50.0f)};
    EnableableSourceParameter<float> sourceRadiationAngle = {{{.value = 0.0f, .enabled = false}}};
    static float constexpr radiationProbability = 0.03f;
    static float constexpr radiationVelocityMultiplier = 1.0f;
    static float constexpr radiationVelocityPerturbation = 0.5f;

    // Cell life cycle
    BaseParameter<ColorVector<int>> maxCellAge = {ColorVector<int>::uniform(Infinity<int>::value)};
    BaseParameter<ColorVector<int>> freeCellMaxAge = {ColorVector<int>::uniform(Infinity<int>::value)};
    BaseLayerParameter<ColorVector<float>> minCellEnergy = {.baseValue = ColorVector<float>::uniform(50.0f)};
    BaseParameter<ColorVector<float>> normalCellEnergy = {ColorVector<float>::uniform(100.0f)};
    BaseLayerParameter<ColorVector<float>> cellDeathProbability = {.baseValue = ColorVector<float>::uniform(0.001f)};
    BaseParameter<bool> particleTransformationAllowed = {false};

    // Cell constructor
    BaseParameter<ColorVector<float>> constructorConnectingCellDistance = {ColorVector<float>::uniform(3.5f)};

    // Spawning points
    BaseParameter<int> spawningPointGenomeUptakeInterval = {10000};

    // Mutations
    BaseParameter<float> newLineageThreshold = {0.25f};

    // Meta mutations: properties
    BaseParameter<float> neuronsMetaMutationsSigma = {0};
    BaseParameter<float> connectionsMetaMutationsSigma = {0};
    BaseParameter<float> cellTypePropertiesMetaMutationsSigma = {0};
    BaseParameter<float> constructorMetaMutationsSigma = {0};
    BaseParameter<float> geometryMetaMutationsSigma = {0};

    // Meta mutations: cell identity
    BaseParameter<float> cellTypeMetaMutationsSigma = {0};
    BaseParameter<float> cellTypeModeMetaMutationsSigma = {0};
    BaseParameter<float> voidMetaMutationsSigma = {0};
    BaseParameter<float> customizationMetaMutationsSigma = {0};
    BaseParameter<ColorMatrix<bool>> customizationTransitionMatrix = {getDefaultCustomizationTransitionMatrix()};

    // Meta mutations: gene structure
    BaseParameter<float> addNodeMetaMutationsSigma = {0};
    BaseParameter<float> deleteNodeMetaMutationsSigma = {0};
    BaseParameter<float> extendGeneMetaMutationsSigma = {0};
    BaseParameter<float> trimGeneMetaMutationsSigma = {0};
    BaseParameter<float> copyNodeSectionMetaMutationsSigma = {0};
    BaseParameter<float> moveNodeSectionMetaMutationsSigma = {0};
    BaseParameter<float> rollOutGeneMetaMutationsSigma = {0};
    BaseParameter<float> compactGeneMetaMutationsSigma = {0};

    // Meta mutations: genome structure
    BaseParameter<float> addGeneMetaMutationsSigma = {0};
    BaseParameter<float> duplicateGeneMetaMutationsSigma = {0};
    BaseParameter<float> deleteGeneMetaMutationsSigma = {0};
    BaseParameter<float> swapGeneMetaMutationsSigma = {0};

    // Cell type: Attacker
    BaseLayerParameter<ColorVector<float>> attackerEnergyCost = {.baseValue = ColorVector<float>::uniform(0.0f)};
    BaseLayerParameter<ColorMatrix<float>> attackerFoodChainColorMatrix = {.baseValue = ColorMatrix<float>::uniform(1.0f)};
    BaseParameter<ColorVector<float>> attackerRelatedLineageProtection = {ColorVector<float>::uniform(0.0f)};
    BaseLayerParameter<float> attackerSizeProtection = {.baseValue = 0.0f};
    BaseParameter<ColorVector<int>> attackerMinCreatureSize = {ColorVector<int>::uniform(0)};
    BaseParameter<ColorVector<int>> attackerMaxCreatureSize = {ColorVector<int>::uniform(Infinity<int>::value)};
    BaseParameter<ColorVector<float>> attackerSizeTolerance = {ColorVector<float>::uniform(0.0f)};
    BaseParameter<ColorVector<bool>> attackerOnlyFullyGrownCreatures = {ColorVector<bool>::uniform(false)};
    BaseParameter<float> attackerStrength = {0.05f};
    BaseParameter<ColorVector<float>> attackerRadius = {ColorVector<float>::uniform(2.0f)};
    static float constexpr attackerMaxRawEnergyThreshold = 2.0f;
    static float constexpr attackerCreatureSensorRange = 5.0f;

    // Cell type: Digestor
    BaseParameter<ColorVector<float>> maxRawEnergyConductivity = {ColorVector<float>::uniform(3.0f)};
    BaseParameter<ColorVector<float>> maxRawEnergyConversion = {ColorVector<float>::uniform(0.1f)};
    static float constexpr maxRawEnergyThresholdForConduction = 100.0f;

    // Cell type: Defender
    BaseParameter<ColorVector<float>> defenderAntiAttackerStrength = {ColorVector<float>::uniform(0.5f)};
    BaseParameter<ColorVector<float>> defenderAntiInjectorStrength = {ColorVector<float>::uniform(0.5f)};

    // Cell type: Injector
    BaseParameter<ColorVector<float>> injectorEnergyCost = {ColorVector<float>::uniform(250.0f)};
    BaseParameter<ColorVector<float>> injectorRadius = {ColorVector<float>::uniform(3.0f)};

    // Cell type: Muscle
    BaseParameter<ColorVector<float>> muscleEnergyCost = {ColorVector<float>::uniform(0.0f)};
    BaseParameter<ColorVector<float>> muscleMovementAcceleration = {ColorVector<float>::uniform(1.0f)};
    BaseParameter<ColorVector<float>> muscleCrawlingAcceleration = {ColorVector<float>::uniform(1.0f)};
    BaseParameter<ColorVector<float>> muscleBendingAcceleration = {ColorVector<float>::uniform(1.0f)};
    static int constexpr muscleActivationCountdown = 10;

    // Cell type: Sensor
    BaseParameter<ColorVector<float>> sensorRadius = {ColorVector<float>::uniform(255.0f)};

    // Cell type: Depot
    static float constexpr depotEnergyTransferUnit = 2.0f;
    static float constexpr depotStorageLimit = 500.0f;

    // Cell type: Reconnector
    BaseParameter<ColorVector<float>> reconnectorRadius = {ColorVector<float>::uniform(2.0f)};

    // Cell type: Detonator
    BaseParameter<ColorVector<float>> detonatorRadius = {ColorVector<float>::uniform(10.0f)};
    BaseParameter<ColorVector<float>> detonatorChainExplosionProbability = {ColorVector<float>::uniform(0.2f)};

    // Expert settings: Cell color transition rules
    ExpertToggle colorTransitionRulesToggle = {false};
    BaseLayerParameter<ColorVector<ColorTransitionRule>> colorTransitionRules;

    bool operator==(SimulationParameters const&) const = default;

    static ParametersSpec const& getSpec();
};
