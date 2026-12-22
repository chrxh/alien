#include "SimulationParameters.h"

#include <Fonts/IconsFontAwesome5.h>

#include "LocationAccessService.h"
#include "RadiationStrengthService.h"
#include "SimulationParametersSpecification.h"

ParametersSpec const& SimulationParameters::getSpec()
{
    static std::optional<ParametersSpec> spec;
    if (!spec.has_value()) {
        std::vector<std::pair<std::string, std::vector<ParameterSpec>>> cellTypeStrings;
        for (int i = 0; i < CellType_Count; ++i) {
            cellTypeStrings.emplace_back(std::make_pair(Const::CellTypeStrings.at(i), std::vector<ParameterSpec>()));
        }

        auto radiationStrengthGetter = [](SimulationParameters const& parameters, int orderNumber) {
            auto strength = RadiationStrengthService::get().getRadiationStrengths(parameters);
            if (orderNumber == 0) {
                return strength.values.at(0);
            } else {
                auto sourceIndex = LocationAccessService::get().findLocationArrayIndex(parameters, orderNumber);
                return parameters.sourceRelativeStrength.sourceValues[sourceIndex].value;
            }
        };

        auto radiationStrengthSetter = [](float value, SimulationParameters& parameters, int orderNumber) {
            auto const& strengthService = RadiationStrengthService::get();
            auto strength = strengthService.getRadiationStrengths(parameters);
            auto editedStrength = strength;
            int strengthIndex = orderNumber == 0 ? 0 : LocationAccessService::get().findLocationArrayIndex(parameters, orderNumber) + 1;
            editedStrength.values.at(strengthIndex) = value;
            strengthService.adaptRadiationStrengths(editedStrength, strength, strengthIndex);
            strengthService.applyRadiationStrengths(parameters, editedStrength);
        };

        std::string const coloringTooltip =
            "Here, one can set how the objects are to be colored during rendering. The brightness always follows the energy of the "
            "object.\n\n" ICON_FA_CHEVRON_RIGHT
            " Energy: No own color is used, so the objects are displayed in grayscale. The more energy an object has, the brighter it "
            "is.\n\n" ICON_FA_CHEVRON_RIGHT " Customization: Each object is displayed in its customization color.\n\n" ICON_FA_CHEVRON_RIGHT
            " Lineage + Customization: Like 'Customization', but the hue is shifted slightly depending on the lineage. Creatures of the same lineage "
            "therefore keep a common basic color and can still be distinguished.\n\n" ICON_FA_CHEVRON_RIGHT
            " Lineage: Each lineage is assigned its own color.\n\n" ICON_FA_CHEVRON_RIGHT
            " Creature: Each creature is assigned its own color.\n\nThe last three options evaluate the creature of a cell. All other objects are "
            "displayed in their customization color.";

        auto metaMutationDescription = [](std::string const& mutationName) {
            return "Standard deviation of the Gaussian change of the probability of the " + mutationName
                + " mutations stored in a genome. It only acts on genomes for which 'Apply meta-mutations' is enabled, and is applied once per offspring.";
        };

        spec = ParametersSpec().groups({
            ParameterGroupSpec().name("General").parameters({
                ParameterSpec()
                    .name("Project name")
                    .reference(Char64Spec().member(&SimulationParameters::projectName))
                    .description("Name of the project. It is stored together with the simulation."),
                ParameterSpec()
                    .name("Layer name")
                    .reference(Char64Spec().member(&SimulationParameters::layerName))
                    .description("Name of this layer. A layer can locally override the base parameters and exert force fields."),
                ParameterSpec()
                    .name("Source name")
                    .reference(Char64Spec().member(&SimulationParameters::sourceName))
                    .description("Name of this radiation source."),
                ParameterSpec()
                    .name("Opacity")
                    .reference(FloatSpec().member(&SimulationParameters::layerOpacity).min(0.0f).max(1.0f))
                    .description("Layers can overwrite basic parameters and exert force fields. The opacity is specified with this parameter between "
                                 "0 and 1. A value of 1 means that parameters in the core area of the layer can be completely overwritten, while a value "
                                 "of 0 means that the layer has no effect."),
                ParameterSpec()
                    .name("Relative strength")
                    .reference(FloatSpec()
                                   .member(&SimulationParameters::sourceRelativeStrength)
                                   .getterSetter(FloatGetterSetter{radiationStrengthGetter, radiationStrengthSetter})
                                   .min(0.0f)
                                   .max(1.0f))
                    .description(
                        "Energy that cells release, for example through radiation, energy costs or decay, is emitted as energy particles. A part of them "
                        "is created directly next to the cell, the rest in the radiation sources. This parameter determines the fraction that is created "
                        "in this radiation source. It also scales the external energy inflow for this source. The relative strengths of all radiation "
                        "sources and of the base add up to 1."),
            }),
            ParameterGroupSpec()
                .name("Visualization")
                .parameters({
                    ParameterSpec()
                        .name("Background color")
                        .reference(ColorSpec().member(&SimulationParameters::backgroundColor))
                        .description("Color of the empty background of the world. A layer is only tinted with its background color if it is "
                                     "activated. Otherwise, the layer leaves the background unchanged apart from the height map of its force field."),
                    ParameterSpec()
                        .name("Customization colors")
                        .reference(ColorSpec().member(&SimulationParameters::customizationColors))
                        .description("Defines the 10 customization colors. They are used to render the objects and appear in all color selections."),
                    ParameterSpec()
                        .name("Object coloring")
                        .reference(AlternativeSpec()
                                       .member(&SimulationParameters::objectColoring)
                                       .alternatives({
                                           {"Energy", {}},
                                           {"Customization", {}},
                                           {"Lineage + Customization", {}},
                                           {"Lineage", {}},
                                           {"Creature", {}},
                                       }))
                        .description(coloringTooltip),
                    ParameterSpec()
                        .name("Glow")
                        .reference(FloatSpec().member(&SimulationParameters::glow).min(0.0f).max(1.0f))
                        .description("Controls the bloom effect intensity. At 0, no glow is applied. At 1, maximum glow is applied."),
                    ParameterSpec()
                        .name("Hardware ray tracing")
                        .reference(BoolSpec().member(&SimulationParameters::hardwareRayTracing))
                        .description("If activated and supported by the GPU, the simulation is rendered with hardware ray tracing. The cells and the "
                                     "radiation sources then light the fluids and cast shadows. If deactivated, the simulation is rasterized, which "
                                     "requires less GPU time."),
                    ParameterSpec()
                        .name("Fluid illumination")
                        .reference(FloatSpec().member(&SimulationParameters::fluidIllumination).min(0.0f).max(1.0f))
                        .description("With hardware ray tracing, the cells light the surrounding fluids in their colors. This parameter controls the "
                                     "strength of this light. At 0, the fluids are not lit by the cells. At 1, they are lit most strongly."),
                    ParameterSpec()
                        .name("Borderless rendering")
                        .reference(BoolSpec().member(&SimulationParameters::borderlessRendering))
                        .description("If activated, the simulation is rendered periodically in the view port."),
                    ParameterSpec()
                        .name("Grid lines")
                        .reference(BoolSpec().member(&SimulationParameters::gridLines))
                        .description("This option draws a suitable grid in the background depending on the zoom level."),
                    ParameterSpec()
                        .name("Mark reference domain")
                        .reference(BoolSpec().member(&SimulationParameters::markReferenceDomain))
                        .description("This option draws a frame around the reference domain of the world. It is helpful with borderless rendering, where the "
                                     "world is repeated periodically in the view port."),
                    ParameterSpec()
                        .name("Show radiation center")
                        .reference(BoolSpec().member(&SimulationParameters::sourceShowRadiationCenter))
                        .description("If activated, the area of the radiation source is highlighted in the background."),
                    ParameterSpec()
                        .name("Light color")
                        .reference(ColorSpec().member(&SimulationParameters::sourceLightColor))
                        .description("Color of the light of the radiation source. The highlighted area of the radiation source takes this color as well."),
                    ParameterSpec()
                        .name("Light brightness")
                        .reference(FloatSpec().member(&SimulationParameters::sourceLightBrightness).min(0.0f).max(1.0f))
                        .description("With hardware ray tracing, the area of the radiation source shines. Its light illuminates the objects and fluids "
                                     "around it and appears as columns of light in a faint haze. The objects on the way cast shadows, which become softer "
                                     "the farther they fall. This parameter sets the brightness that the light approaches close to the source. At 0, the "
                                     "source does not shine."),
                    ParameterSpec()
                        .name("Light range")
                        .reference(FloatSpec().member(&SimulationParameters::sourceLightRange).min(1.0f).max(1000.0f).format("%.0f"))
                        .description("Distance from the area of the radiation source up to which its light reaches. The light fades out smoothly "
                                     "towards this distance."),
                    ParameterSpec()
                        .name("Shadow strength")
                        .reference(FloatSpec().member(&SimulationParameters::sourceShadowStrength).min(0.0f).max(1.0f))
                        .description("With hardware ray tracing, this parameter sets how much of the light of the radiation source is blocked by the "
                                     "objects and fluids on its way. At 1, the light does not penetrate them and they cast full shadows. At 0, the "
                                     "light penetrates them completely and they cast no shadows. In between, the corresponding share of the light "
                                     "passes through unshaded."),
                    ParameterSpec()
                        .name("Show force field")
                        .reference(BoolSpec().member(&SimulationParameters::layerShowForceField))
                        .description("If activated, the background color of the layer is darkened according to the height map of its force field. The "
                                     "higher the value in the height map, the darker the background."),
                }),
            ParameterGroupSpec()
                .name("Guided energy supply")
                .parameters({
                    ParameterSpec()
                        .name("External energy amount")
                        .reference(
                            FloatSpec().member(&SimulationParameters::externalEnergy).min(0.0f).max(100000000.0f).format("%.0f").logarithmic(true).infinity(true))
                        .description("This parameter can be used to set the amount of energy of an external energy pool. This energy can then be "
                                     "transferred to constructor cells and radiation sources (see the inflow settings).\n\nWarning: Too much external energy "
                                     "can result in a massive production of cells and slow down or even crash the simulation."),
                    ParameterSpec()
                        .name("Inflow for constructors")
                        .reference(FloatSpec().member(&SimulationParameters::externalEnergyInflowForConstructor).min(0.0f).max(50.0f).format("%.1f"))
                        .description(
                            "The maximum amount of energy that is transferred from the external energy pool to a constructor cell each time it tries to build "
                            "a new cell.\n\nIf the external energy pool cannot satisfy all requesting constructor cells, the available energy is distributed "
                            "proportionally."),
                    ParameterSpec()
                        .name("Inflow threshold factor")
                        .reference(
                            FloatSpec().member(&SimulationParameters::externalEnergyInflowThresholdFactor).min(0.0f).max(1.0f).format("%.5f").logarithmic(true))
                        .description(
                            "Here one can specify the fraction of energy that constructor cells must provide by themselves before constructing with external "
                            "energy inflow.\n\nFor example, a value of 0.6 means that a constructor cell needs energy amounting to at least 60% of the "
                            "energy required to build the new cell by itself. Otherwise, no external energy inflow is requested."),
                    ParameterSpec()
                        .name("Inflow only for first offspring")
                        .reference(BoolSpec().member(&SimulationParameters::externalEnergyInflowOnlyForFirstOffspring))
                        .description("If activated, external energy can only be transferred to constructor cells that have not yet produced any offspring. "
                                     "This option can be used to limit the external energy supply. Constructors that build parts of their own creature are "
                                     "not restricted.\n\nThe setting is evaluated for the customization color of the cell with the constructor."),
                    ParameterSpec()
                        .name("Inflow for spawning points")
                        .reference(FloatSpec().member(&SimulationParameters::externalEnergyInflowForSpawningPoints).min(0.0f).max(50.0f).format("%.1f"))
                        .description(
                            "The maximum amount of energy that is transferred from the external energy pool to the seed of a spawning point each time it "
                            "needs energy. The value of the spawning point's color applies. A separating seed collects the energy for its whole creature "
                            "before it starts building.\n\nIf the external "
                            "energy pool cannot satisfy all requesting constructor cells and seeds, the available energy is distributed proportionally."),
                    ParameterSpec()
                        .name("Inflow for sources")
                        .reference(
                            FloatSpec().member(&SimulationParameters::externalEnergyInflowForSources).min(0.0f).max(10000.0f).format("%.1f").logarithmic(true))
                        .description("The absolute amount of energy that is transferred from the external energy pool to the radiation sources in each time "
                                     "step. Each color entry defines the energy that is emitted in the corresponding color.\n\nEach radiation source receives "
                                     "these amounts multiplied by its relative strength and emits them as energy particles. If the external energy pool does "
                                     "not contain enough energy, only the remaining energy is distributed."),
                    ParameterSpec()
                        .name("Backflow")
                        .reference(FloatSpec().member(&SimulationParameters::externalEnergyBackflowFactor).min(0.0f).max(1.0f))
                        .description("The proportion of energy that flows back from the simulation to the external energy pool. Each time an object releases "
                                     "energy, for example through radiation, energy costs or decay, this fraction is taken. The remaining fraction stays in "
                                     "the simulation as a new energy particle."),
                    ParameterSpec()
                        .name("Backflow limit")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::externalEnergyBackflowLimit)
                                .min(0.0f)
                                .max(1e8f)
                                .format("%.0f")
                                .logarithmic(true)
                                .infinity(true))
                        .description("Energy from the simulation can only flow back into the external energy pool as long as the amount of external energy is "
                                     "below this value."),
                }),
            ParameterGroupSpec()
                .name("Location")
                .parameters({
                    ParameterSpec()
                        .name("Position (x,y)")
                        .reference(Float2Spec()
                                       .member(&SimulationParameters::layerPosition)
                                       .min(RealVector2D{0.0f, 0.0f})
                                       .max(WorldSize())
                                       .format("%.2f")
                                       .mousePicker(true))
                        .description("Center of the layer in world coordinates."),
                    ParameterSpec()
                        .name("Velocity (x,y)")
                        .reference(Float2Spec()
                                       .member(&SimulationParameters::layerVelocity)
                                       .min(RealVector2D{-4.0f, -4.0f})
                                       .max(RealVector2D{4.0f, 4.0f})
                                       .format("%.3f"))
                        .description("Velocity by which the layer moves through the world per time step."),
                    ParameterSpec()
                        .name("Position (x,y)")
                        .reference(Float2Spec()
                                       .member(&SimulationParameters::sourcePosition)
                                       .min(RealVector2D{0.0f, 0.0f})
                                       .max(WorldSize())
                                       .format("%.2f")
                                       .mousePicker(true))
                        .description("Center of the radiation source in world coordinates."),
                    ParameterSpec()
                        .name("Velocity (x,y)")
                        .reference(Float2Spec()
                                       .member(&SimulationParameters::sourceVelocity)
                                       .min(RealVector2D{-4.0f, -4.0f})
                                       .max(RealVector2D{4.0f, 4.0f})
                                       .format("%.3f"))
                        .description("Velocity by which the radiation source moves through the world per time step."),
                }),
            ParameterGroupSpec().name("Shape").parameters({
                ParameterSpec()
                    .name("Shape")
                    .reference(
                        AlternativeSpec()
                            .member(&SimulationParameters::layerShape)
                            .alternatives(
                                {{"Circular",
                                  {ParameterSpec()
                                       .name("Core radius")
                                       .reference(FloatSpec().member(&SimulationParameters::layerCoreRadius).min(0.0f).max(MaxWorldRadiusSize()).format("%.2f"))
                                       .description("Radius of the core area in which the layer takes full effect.")}},
                                 {"Rectangular",
                                  {ParameterSpec()
                                       .name("Core size (width,height)")
                                       .reference(Float2Spec()
                                                      .member(&SimulationParameters::layerCoreRect)
                                                      .min(RealVector2D{0.0f, 0.0f})
                                                      .max(WorldSize())
                                                      .format("%.2f"))
                                       .description("Width and height of the core area in which the layer takes full effect.")}}}))
                    .description("Geometric shape of the layer.\n" ICON_FA_CHEVRON_RIGHT
                                 " Circular: the core is a disc around the center.\n" ICON_FA_CHEVRON_RIGHT
                                 " Rectangular: the core is a rectangle around the center."),
                ParameterSpec()
                    .name("Fade-out radius")
                    .reference(FloatSpec().member(&SimulationParameters::layerFadeoutRadius).min(0.0f).max(MaxWorldRadiusSize()).format("%.2f"))
                    .description("Width of the border area around the core in which the effect of the layer fades out to zero."),
                ParameterSpec()
                    .name("Shape")
                    .reference(
                        AlternativeSpec()
                            .member(&SimulationParameters::sourceShapeType)
                            .alternatives(
                                {{"Circular",
                                  {
                                      ParameterSpec()
                                          .name("Radius")
                                          .reference(
                                              FloatSpec().member(&SimulationParameters::sourceCircularRadius).min(0.0f).max(MaxWorldRadiusSize()).format("%.2f"))
                                          .description("Radius of the area in which the energy particles are created."),
                                  }},
                                 {"Rectangular",
                                  {
                                      ParameterSpec()
                                          .name("Size (width, height)")
                                          .reference(Float2Spec()
                                                         .member(&SimulationParameters::sourceRectangularRect)
                                                         .min(RealVector2D{0.0f, 0.0f})
                                                         .max(WorldSize())
                                                         .format("%.2f"))
                                          .description("Width and height of the area in which the energy particles are created."),
                                  }}}))
                    .description("Geometric shape of the area in which the energy particles of this source are created.\n" ICON_FA_CHEVRON_RIGHT
                                 " Circular: a disc around the center.\n" ICON_FA_CHEVRON_RIGHT " Rectangular: a rectangle around the center."),
            }),
            ParameterGroupSpec()
                .name("Force field")
                .parameters({
                    ParameterSpec()
                        .name("Field type")
                        .reference(
                            AlternativeSpec()
                                .member(&SimulationParameters::layerForceFieldType)
                                .alternatives(
                                    {{"None", {}},
                                     {"Radial",
                                      {
                                          ParameterSpec()
                                              .name("Orientation")
                                              .reference(AlternativeSpec()
                                                             .member(&SimulationParameters::layerRadialForceFieldOrientation)
                                                             .alternatives({{"Clockwise", {}}, {"Counter clockwise", {}}}))
                                              .description("Direction of rotation of the radial force field.\n" ICON_FA_CHEVRON_RIGHT
                                                           " Clockwise\n" ICON_FA_CHEVRON_RIGHT " Counter clockwise"),
                                          ParameterSpec()
                                              .name("Strength")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerRadialForceFieldStrength)
                                                      .min(0.0f)
                                                      .max(0.5f)
                                                      .format("%.6f")
                                                      .logarithmic(true))
                                              .description("Strength of the rotational force around the center of the layer."),
                                          ParameterSpec()
                                              .name("Drift angle")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerRadialForceFieldDriftAngle)
                                                      .min(-180.00f)
                                                      .max(180.0f)
                                                      .format("%.1f"))
                                              .description("Rotates the force away from the tangential direction. At 0 the objects only circle around the "
                                                           "center, other values additionally pull them inwards or outwards."),
                                      }},
                                     {"Central",
                                      {
                                          ParameterSpec()
                                              .name("Strength")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerCentralForceFieldStrength)
                                                      .min(0.0f)
                                                      .max(0.5f)
                                                      .logarithmic(true)
                                                      .format("%.6f"))
                                              .description("Strength of the force towards the center of the layer. The force is weak directly at the center, "
                                                           "reaches its maximum a short distance away and decreases again further out."),
                                      }},
                                     {"Linear",
                                      {
                                          ParameterSpec()
                                              .name("Angle")
                                              .reference(
                                                  FloatSpec().member(&SimulationParameters::layerLinearForceFieldAngle).min(-180.0f).max(180.0f).format("%.1f"))
                                              .description("Direction in which the force acts."),
                                          ParameterSpec()
                                              .name("Strength")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerLinearForceFieldStrength)
                                                      .min(0.0f)
                                                      .max(0.5f)
                                                      .logarithmic(true)
                                                      .format("%.6f"))
                                              .description("Strength of the force. It is the same everywhere in the core area of the layer."),
                                      }},
                                     {"Perlin noise",
                                      {
                                          ParameterSpec()
                                              .name("Strength")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerPerlinNoiseForceFieldStrength)
                                                      .min(0.0f)
                                                      .max(0.5f)
                                                      .logarithmic(true)
                                                      .format("%.6f"))
                                              .description("Strength of the force that is derived from the noise field."),
                                          ParameterSpec()
                                              .name("Spatial structure size")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerPerlinNoiseForceFieldSpatialSize)
                                                      .min(0.1f)
                                                      .max(1000.0f)
                                                      .logarithmic(true)
                                                      .format("%.0f"))
                                              .description("Size of the spatial structures of the noise field. Larger values produce larger vortices."),
                                          ParameterSpec()
                                              .name("Temporal structure size")
                                              .reference(
                                                  FloatSpec()
                                                      .member(&SimulationParameters::layerPerlinNoiseForceFieldTemporalSize)
                                                      .min(1.0f)
                                                      .max(1000000.0f)
                                                      .logarithmic(true)
                                                      .format("%.0f"))
                                              .description("Number of time steps after which the noise field is completely renewed. Larger values let it "
                                                           "change more slowly."),
                                      }}}))
                        .description("Force field that the layer exerts on all objects and energy particles inside it.\n" ICON_FA_CHEVRON_RIGHT
                                     " None: no force field.\n" ICON_FA_CHEVRON_RIGHT
                                     " Radial: the objects circle around the center of the layer.\n" ICON_FA_CHEVRON_RIGHT
                                     " Central: the objects are drawn towards the center of the layer.\n" ICON_FA_CHEVRON_RIGHT
                                     " Linear: a constant force acts in one direction.\n" ICON_FA_CHEVRON_RIGHT
                                     " Perlin noise: a noise field generates a turbulent flow that changes over time."),
                }),
            ParameterGroupSpec()
                .name("Physics: Motion")
                .parameters({
                    ParameterSpec()
                        .name("Time step size")
                        .reference(FloatSpec().member(&SimulationParameters::timestepSize).min(0.01f).max(1.0f))
                        .description(
                            "The time duration calculated in a single simulation step. Smaller values increase the accuracy of the simulation while larger "
                            "values can lead to numerical instabilities."),
                    ParameterSpec()
                        .name("Smoothing length")
                        .reference(FloatSpec().member(&SimulationParameters::smoothingLength).min(0.0f).max(3.0f))
                        .description("The smoothing length determines the region of influence of the neighboring particles for the calculation of "
                                     "density, pressure and viscosity. Values that are too small lead to numerical instabilities, while values "
                                     "that are too large cause the particles to drift apart."),
                    ParameterSpec()
                        .name("Pressure")
                        .reference(FloatSpec().member(&SimulationParameters::pressureStrength).min(0.0f).max(0.3f))
                        .description("Strength of the pressure that pushes neighboring objects apart."),
                    ParameterSpec()
                        .name("Viscosity")
                        .reference(FloatSpec().member(&SimulationParameters::viscosityStrength).min(0.0f).max(0.3f))
                        .description("Strength of the viscosity. Larger values lead to a smoother movement."),
                    ParameterSpec()
                        .name("Friction")
                        .reference(FloatSpec().member(&SimulationParameters::friction).min(0.0f).max(1.0f).logarithmic(true).format("%.4f"))
                        .description("This specifies the fraction of the velocity that is slowed down per time step."),
                    ParameterSpec()
                        .name("Inner friction")
                        .reference(FloatSpec().member(&SimulationParameters::innerFriction).min(0.0f).max(1.0f).logarithmic(true).format("%.4f"))
                        .description("Fraction of the relative velocity along a connection by which two connected objects are slowed down per time step.")
                        .visible(false),
                    ParameterSpec()
                        .name("Rigidity of solids")
                        .reference(FloatSpec().member(&SimulationParameters::rigidity).min(0.0f).max(1.0f).format("%.2f"))
                        .description(
                            "A higher value will cause connected objects in solids to move more uniformly as a rigid body."),
                }),
            ParameterGroupSpec()
                .name("Physics: Thresholds")
                .parameters({
                    ParameterSpec()
                        .name("Maximum velocity")
                        .reference(FloatSpec().member(&SimulationParameters::maxVelocity).min(0.0f).max(6.0f))
                        .description("Maximum velocity that an object can reach."),
                    ParameterSpec()
                        .name("Maximum force")
                        .reference(FloatSpec().member(&SimulationParameters::maxForce).min(0.0f).max(3.0f))
                        .description("Maximum force that can act on an object without breaking its connections. If the force is exceeded, the object "
                                     "loses all its connections with a certain probability."),
                    ParameterSpec()
                        .name("Minimum distance")
                        .reference(FloatSpec().member(&SimulationParameters::minObjectDistance).min(0.0f).max(1.0f))
                        .description("Minimum distance between two objects. Objects that come closer are pushed apart."),
                    ParameterSpec()
                        .name("Maximum distance")
                        .reference(FloatSpec().member(&SimulationParameters::maxBindingDistance).min(0.0f).max(5.0f))
                        .description("Maximum length of a connection between two objects. Longer connections break."),
                    ParameterSpec()
                        .name("Fusion velocity")
                        .reference(FloatSpec().member(&SimulationParameters::objectFusionVelocity).min(0.0f).max(2.0f))
                        .description("Minimum relative velocity of two colliding objects at which they form a new connection. At least one of the two objects "
                                     "must be sticky and both must have a free connection slot."),
                }),
            ParameterGroupSpec()
                .name("Radiation")
                .parameters({
                    ParameterSpec()
                        .name("Relative strength")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::relativeStrengthBasePin)
                                .getterSetter(FloatGetterSetter{radiationStrengthGetter, radiationStrengthSetter})
                                .min(0.0f)
                                .max(1.0f))
                        .description(
                            "Energy that cells release, for example through radiation, energy costs or decay, is emitted as energy particles. A part of "
                            "them is created directly next to the cell, the rest in the radiation sources. This parameter determines the fraction that is "
                            "created next to the cell. Together with the relative strengths of all radiation sources it adds up to 1."),
                    ParameterSpec()
                        .name("Disable radiation sources")
                        .reference(BoolSpec().member(&SimulationParameters::disableRadiationSources))
                        .description("If activated, all radiation sources within this layer are deactivated."),
                    ParameterSpec()
                        .name("Absorption factor")
                        .reference(FloatSpec().member(&SimulationParameters::radiationAbsorption).min(0.0f).max(1.0f).logarithmic(true).format("%.4f"))
                        .description("The fraction of energy that a cell can absorb from an incoming energy particle can be specified here."),
                    ParameterSpec()
                        .name("Radiation type I: Strength")
                        .reference(FloatSpec().member(&SimulationParameters::radiationType1_strength).min(0.0f).max(0.01f).logarithmic(true).format("%.6f"))
                        .description("Fraction of its energy that a cell emits on average per time step in the form of energy particles as soon as its "
                                     "age exceeds the minimum age of radiation type I."),
                    ParameterSpec()
                        .name("Radiation type I: Minimum age")
                        .reference(IntSpec().member(&SimulationParameters::radiationType1_minimumAge).min(0).max(10000000).logarithmic(true).infinity(true))
                        .description("Age in time steps from which a cell emits energy particles through radiation type I."),
                    ParameterSpec()
                        .name("Radiation type II: Strength")
                        .reference(FloatSpec().member(&SimulationParameters::radiationType2_strength).min(0.0f).max(0.01f).logarithmic(true).format("%.6f"))
                        .description("Fraction of its energy that a cell emits on average per time step in the form of energy particles as long as its "
                                     "energy exceeds the threshold of radiation type II."),
                    ParameterSpec()
                        .name("Radiation type II: Threshold")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::radiationType2_energyThreshold)
                                .min(0.0f)
                                .max(100000.0f)
                                .logarithmic(true)
                                .infinity(true)
                                .format("%.1f"))
                        .description("Energy above which a cell emits energy particles through radiation type II. Usable and raw energy are considered "
                                     "separately."),
                    ParameterSpec()
                        .name("Minimum split energy")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::particleSplitEnergy)
                                .min(1.0f)
                                .max(10000.0f)
                                .logarithmic(true)
                                .infinity(true)
                                .format("%.0f"))
                        .description(
                            "The minimum energy of an energy particle after which it can split into two particles, whereby it receives a small momentum. The "
                            "splitting does not occur immediately, but only after a certain time."),
                    ParameterSpec()
                        .name("Radiation angle")
                        .reference(FloatSpec().member(&SimulationParameters::sourceRadiationAngle).min(-180.0f).max(180.0f).format("%.1f"))
                        .description(
                            "If activated, all energy particles of this source fly in this direction. Otherwise they fly away from the center of the source."),
                }),
            ParameterGroupSpec()
                .name("Cell life cycle")
                .parameters({
                    ParameterSpec()
                        .name("Maximum age")
                        .reference(IntSpec().member(&SimulationParameters::maxCellAge).min(1).max(1e7).logarithmic(true).infinity(true))
                        .description("Defines the maximum age of a cell. If a cell exceeds this age, it changes to the state 'Dying' and then disintegrates "
                                     "with the decay rate of dying cells."),
                    ParameterSpec()
                        .name("Maximum free cell age")
                        .reference(IntSpec().member(&SimulationParameters::freeCellMaxAge).min(1).max(1e7).logarithmic(true).infinity(true))
                        .description("Maximum age of free cells (cells that arise from energy particles). Older free cells disintegrate into energy "
                                     "particles."),
                    ParameterSpec()
                        .name("Minimum energy")
                        .reference(FloatSpec().member(&SimulationParameters::minCellEnergy).min(10.0f).max(200.0f).format("%.1f"))
                        .description("Minimum energy a cell needs to exist. If its usable energy falls below this value, the cell changes to the state "
                                     "'Dying'. Free cells with less energy disintegrate with the decay rate of dying cells."),
                    ParameterSpec()
                        .name("Normal energy")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::normalCellEnergy)
                                .min(10.0f)
                                .max(200.0f)
                                .format("%.1f")
                                .greaterThan(&SimulationParameters::minCellEnergy))
                        .description(
                            "The normal energy value of a cell is defined here. This is used as a reference value in various contexts: "
                            "\n\n" ICON_FA_CHEVRON_RIGHT
                            " Energy flow: A cell that does not need energy itself passes everything above the normal value on to a connected cell that is "
                            "still building.\n\n" ICON_FA_CHEVRON_RIGHT
                            " Depot cells: Only the energy above the normal value can be moved into the storage of the depot.\n\n" ICON_FA_CHEVRON_RIGHT
                            " Constructor: Creating new cells costs energy. The creation of new cells is executed only when the "
                            "residual energy of the constructor does not fall below the normal value.\n\n" ICON_FA_CHEVRON_RIGHT
                            " If the transformation of energy particles into free cells is activated, an energy particle transforms into a free cell as "
                            "soon as its energy reaches the normal value."),
                    ParameterSpec()
                        .name("Decay rate of dying cells")
                        .reference(FloatSpec().member(&SimulationParameters::cellDeathProbability).min(1e-6f).max(1e-1f).format("%.6f").logarithmic(true))
                        .description(
                            "The probability per time step with which a cell will disintegrate (i.e. transform into an energy particle) when it is in the "
                            "state 'Dying'. This can occur when one of the following conditions is satisfied:\n\n" ICON_FA_CHEVRON_RIGHT
                            " The cell has too low energy.\n\n" ICON_FA_CHEVRON_RIGHT " The cell has exceeded its maximum age.\n\n" ICON_FA_CHEVRON_RIGHT
                            " The cell has lost the connection to the head cell of its creature.\n\nFree cells with too low energy disintegrate with the "
                            "same probability."),
                    ParameterSpec()
                        .name("Energy to cell free transformation")
                        .reference(BoolSpec().member(&SimulationParameters::particleTransformationAllowed))
                        .description("If activated, an energy particle transforms into a free cell as soon as its energy reaches the normal energy value."),
                }),
            ParameterGroupSpec()
                .name("Cell construction")
                .parameters({
                    ParameterSpec()
                        .name("Connection distance")
                        .reference(FloatSpec().member(&SimulationParameters::constructorConnectingCellDistance).min(0.1f).max(4.0f))
                        .description("When a constructor starts building a new branch, it checks whether the connection to the first new cell would cross "
                                     "existing connections of objects within this distance. In this case, the construction is postponed."),
                }),
            ParameterGroupSpec()
                .name("Spawning points")
                .parameters({
                    ParameterSpec()
                        .name("Genome uptake interval")
                        .reference(IntSpec().member(&SimulationParameters::spawningPointGenomeUptakeInterval).min(10000).max(1e7).logarithmic(true).infinity(true))
                        .description("Number of time steps after which each spawning point in the mode Collecting adds the genome of a randomly chosen "
                                     "creature whose genome has no other colors than those of its color filter."),
                }),
            ParameterGroupSpec()
                .name("Mutations")
                .parameters({
                    ParameterSpec()
                        .name("New lineage threshold")
                        .reference(
                            FloatSpec()
                                .member(&SimulationParameters::newLineageThreshold)
                                .min(0.0f)
                                .max(10000.0f)
                                .infinity(true)
                                .logarithmic(true)
                                .format("%.5f"))
                        .description("As soon as the accumulated mutations of a creature exceed this value, the creature is given a new lineage id and the "
                                     "counter is reset."),
                }),
            ParameterGroupSpec()
                .name("Meta-mutations: Properties")
                .parameters({
                    ParameterSpec()
                        .name("Neuron sigma")
                        .reference(FloatSpec().member(&SimulationParameters::neuronsMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("neuron")),
                    ParameterSpec()
                        .name("Connection sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::connectionsMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("connection")),
                    ParameterSpec()
                        .name("Cell type property sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::cellTypePropertiesMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("cell type property")),
                    ParameterSpec()
                        .name("Constructor sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::constructorMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("constructor")),
                    ParameterSpec()
                        .name("Geometry sigma")
                        .reference(FloatSpec().member(&SimulationParameters::geometryMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("geometry")),
                }),
            ParameterGroupSpec()
                .name("Meta-mutations: Cell identity")
                .parameters({
                    ParameterSpec()
                        .name("Cell type sigma")
                        .reference(FloatSpec().member(&SimulationParameters::cellTypeMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("cell type")),
                    ParameterSpec()
                        .name("Cell type mode sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::cellTypeModeMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("cell type mode")),
                    ParameterSpec()
                        .name("Void sigma")
                        .reference(FloatSpec().member(&SimulationParameters::voidMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("void")),
                    ParameterSpec()
                        .name("Customization sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::customizationMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("customization")),
                    ParameterSpec()
                        .name("Customization transition matrix")
                        .reference(BoolSpec().member(&SimulationParameters::customizationTransitionMatrix))
                        .description("Determines which customizations a customization mutation may produce. Row = old customization, column = new one."),
                }),
            ParameterGroupSpec()
                .name("Meta-mutations: Gene structure")
                .parameters({
                    ParameterSpec()
                        .name("Add node sigma")
                        .reference(FloatSpec().member(&SimulationParameters::addNodeMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("add node")),
                    ParameterSpec()
                        .name("Delete node sigma")
                        .reference(FloatSpec().member(&SimulationParameters::deleteNodeMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("delete node")),
                    ParameterSpec()
                        .name("Extend gene sigma")
                        .reference(FloatSpec().member(&SimulationParameters::extendGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("extend gene")),
                    ParameterSpec()
                        .name("Trim gene sigma")
                        .reference(FloatSpec().member(&SimulationParameters::trimGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("trim gene")),
                    ParameterSpec()
                        .name("Copy node section sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::copyNodeSectionMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("copy node section")),
                    ParameterSpec()
                        .name("Move node section sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::moveNodeSectionMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("move node section")),
                    ParameterSpec()
                        .name("Roll out gene sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::rollOutGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("roll out gene")),
                    ParameterSpec()
                        .name("Compact gene sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::compactGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("compact gene")),
                }),
            ParameterGroupSpec()
                .name("Meta-mutations: Genome structure")
                .parameters({
                    ParameterSpec()
                        .name("Add gene sigma")
                        .reference(FloatSpec().member(&SimulationParameters::addGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("add gene")),
                    ParameterSpec()
                        .name("Duplicate gene sigma")
                        .reference(
                            FloatSpec().member(&SimulationParameters::duplicateGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("duplicate gene")),
                    ParameterSpec()
                        .name("Delete gene sigma")
                        .reference(FloatSpec().member(&SimulationParameters::deleteGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("delete gene")),
                    ParameterSpec()
                        .name("Swap gene sigma")
                        .reference(FloatSpec().member(&SimulationParameters::swapGeneMetaMutationsSigma).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description(metaMutationDescription("swap gene")),
                }),
            ParameterGroupSpec()
                .name("Cell type: Attacker")
                .parameters({
                    ParameterSpec()
                        .name("Energy cost")
                        .reference(FloatSpec().member(&SimulationParameters::attackerEnergyCost).min(0.0f).max(1.0f).logarithmic(true).format("%.5f"))
                        .description("Amount of energy that an attacker cell loses per attack attempt in the form of emitted energy particles."),
                    ParameterSpec()
                        .name("Food chain color matrix")
                        .reference(FloatSpec().member(&SimulationParameters::attackerFoodChainColorMatrix).min(0.0f).max(1.0f).format("%.2f"))
                        .description(
                            "This matrix can be used to determine how well one cell can attack another cell. The color of the attacking cell corresponds to "
                            "the row number and the color of the attacked cell to the column number. A value of 0 means that the attacked cell cannot be "
                            "digested, i.e. no energy can be obtained. A value of 1 means that the maximum energy can be obtained in the digestion process."
                            "\n\nExample: If a zero is entered in row 2 and column 3, it means that cells with the second customization color cannot attack "
                            "cells with the third one."),
                    ParameterSpec()
                        .name("Attack strength")
                        .reference(FloatSpec().member(&SimulationParameters::attackerStrength).min(0.0f).max(0.5f).logarithmic(true))
                        .description("Fraction of the energy of a target that an attacker cell drains per time step. The amount is further reduced by "
                                     "defender cells, the food chain color matrix and the protection parameters."),
                    ParameterSpec()
                        .name("Same lineage protection")
                        .reference(FloatSpec().member(&SimulationParameters::attackerRelatedLineageProtection).min(0.0f).max(1.0f))
                        .description("Fraction by which the stolen energy is reduced when the attacked creature belongs to the same lineage."),
                    ParameterSpec()
                        .name("Size protection")
                        .reference(FloatSpec().member(&SimulationParameters::attackerSizeProtection).min(0.0f).max(1.0f).format("%.2f"))
                        .description(
                            "If the attacked creature consists of more cells than the attacking creature, the obtained energy is reduced by this fraction. "
                            "This compensates for the systematic advantage smaller creatures would otherwise have."),
                    ParameterSpec()
                        .name("Attack radius")
                        .reference(FloatSpec().member(&SimulationParameters::attackerRadius).min(0.0f).max(4.0f))
                        .description("The maximum distance over which an attacker cell can attack another cell."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Digestor")
                .parameters({
                    ParameterSpec()
                        .name("Max raw energy conductivity")
                        .reference(FloatSpec().member(&SimulationParameters::maxRawEnergyConductivity).min(0.0f).max(6.0f).format("%.3f"))
                        .description("Upper limit for the raw energy that a digestor cell can take in from a connected cell or pass on to a connected "
                                     "digestor cell. It scales the digestor property 'Energy conductivity'."),
                    ParameterSpec()
                        .name("Max raw energy conversion")
                        .reference(FloatSpec().member(&SimulationParameters::maxRawEnergyConversion).min(0.0f).max(1.0f).format("%.3f"))
                        .description("Upper limit for the raw energy that a digestor cell can convert into usable energy per time step. It scales the "
                                     "digestor property 'Energy conversion'."),
                    ParameterSpec()
                        .name("Digestion rules")
                        .reference(DigestionRulesSpec().member(&SimulationParameters::digestionRules))
                        .description(
                            "Rules that restrict what digestor cells can digest. Digestor cells without a rule for their color convert raw energy of all "
                            "colors into usable energy. The other ones apply a random rule for their color whose reactants are "
                            "available.\n\n" ICON_FA_CHEVRON_RIGHT " Digestor: Color of the digestor cells that can apply the rule.\n" ICON_FA_CHEVRON_RIGHT
                            " Reactant, Second reactant: Colors of the raw energy that is converted. The second reactant is optional.\n" ICON_FA_CHEVRON_RIGHT
                            " Ratio: Proportions of both reactants in the converted raw energy.\n" ICON_FA_CHEVRON_RIGHT
                            " Efficiency: Fraction of the converted raw energy that becomes usable energy. The rest becomes byproduct "
                            "energy.\n" ICON_FA_CHEVRON_RIGHT " Byproduct: Color of the free cells in which the byproduct energy is released."),
                    ParameterSpec()
                        .name("Minimum byproduct energy")
                        .reference(FloatSpec().member(&SimulationParameters::minByproductEnergy).min(1.0f).max(500.0f).format("%.1f"))
                        .description("Byproduct energy that a digestor cell collects before it can release it as a free cell. The release also "
                                     "requires the 'Minimum energy' of the byproduct color, below which free cells decay."),
                    ParameterSpec()
                        .name("Byproduct release probability")
                        .reference(FloatSpec().member(&SimulationParameters::byproductReleaseProbability).min(0.0f).max(1.0f).format("%.5f").logarithmic(true))
                        .description("Probability per time step that a digestor cell with enough byproduct energy releases it as a free cell. The free "
                                     "cell leaves the cell through the largest gap between its connections, provided that no other connection blocks "
                                     "the way."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Defender")
                .parameters({
                    ParameterSpec()
                        .name("Anti-attacker strength")
                        .reference(FloatSpec().member(&SimulationParameters::defenderAntiAttackerStrength).min(0.0f).max(5.0f))
                        .description("If an attacked cell is a defender cell in anti-attacker mode or is connected to such cells, the stolen energy is "
                                     "divided by (1 + this value) for each of these defender cells."),
                    ParameterSpec()
                        .name("Anti-injector strength")
                        .reference(FloatSpec().member(&SimulationParameters::defenderAntiInjectorStrength).min(0.0f).max(5.0f))
                        .description("If the target cell of an injector is connected to defender cells in anti-injector mode, the energy cost of the "
                                     "injection increases by this fraction for each of these defender cells."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Injector")
                .parameters({
                    ParameterSpec()
                        .name("Energy cost")
                        .reference(FloatSpec().member(&SimulationParameters::injectorEnergyCost).min(0.0f).max(1000.0f).logarithmic(true))
                        .description("Amount of energy an injector cell loses per successful injection in the form of emitted energy particles. Every defender "
                                     "cell in anti-injector mode that is connected to the target increases the cost."),
                    ParameterSpec()
                        .name("Injection radius")
                        .reference(FloatSpec().member(&SimulationParameters::injectorRadius).min(0.1f).max(4.0f))
                        .description("The maximum distance over which an injector cell can infect another cell."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Muscle")
                .parameters({
                    ParameterSpec()
                        .name("Energy cost")
                        .reference(FloatSpec().member(&SimulationParameters::muscleEnergyCost).min(0.0f).max(5.0f).format("%.5f").logarithmic(true))
                        .description("Determines how much energy a muscle cell loses in the form of emitted energy particles when it acts. The amount "
                                     "scales with the absolute value of the activation. A bending or crawling muscle only pays for the part of the movement "
                                     "that its angle or distance limit allows."),
                    ParameterSpec()
                        .name("Movement acceleration")
                        .reference(FloatSpec().member(&SimulationParameters::muscleMovementAcceleration).min(0.0f).max(20.0f).logarithmic(true))
                        .description("Strength of the acceleration of a muscle cell that moves itself directly. It scales with the activation. This "
                                     "parameter applies only to muscle cells in 'Direct movement' mode."),
                    ParameterSpec()
                        .name("Crawling acceleration")
                        .reference(FloatSpec().member(&SimulationParameters::muscleCrawlingAcceleration).min(0.0f).max(20.0f).logarithmic(true))
                        .description("Strength of the acceleration that a muscle cell generates while it changes the length of its connection. This "
                                     "parameter applies only to muscle cells in 'Auto crawling' or 'Manual crawling' mode."),
                    ParameterSpec()
                        .name("Bending acceleration")
                        .reference(FloatSpec().member(&SimulationParameters::muscleBendingAcceleration).min(0.0f).max(20.0f).logarithmic(true))
                        .description("Strength of the acceleration that a muscle cell generates during a bending action. This parameter applies only to "
                                     "muscle cells in 'Auto bending' or 'Manual bending' mode."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Sensor")
                .parameters({
                    ParameterSpec()
                        .name("Radius")
                        .reference(FloatSpec().member(&SimulationParameters::sensorRadius).min(10.0f).max(800.0f))
                        .description("Upper limit for the radius in which a sensor cell can scan. The scan range of an individual sensor cell is additionally "
                                     "restricted by its own maximum range."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Reconnector")
                .parameters({
                    ParameterSpec()
                        .name("Radius")
                        .reference(FloatSpec().member(&SimulationParameters::reconnectorRadius).min(0.0f).max(3.0f))
                        .description("The maximum distance at which a reconnector cell can establish connections to other objects."),
                }),
            ParameterGroupSpec()
                .name("Cell type: Detonator")
                .parameters({
                    ParameterSpec()
                        .name("Blast radius")
                        .reference(FloatSpec().member(&SimulationParameters::detonatorRadius).min(0.0f).max(10.0f))
                        .description("Radius within which the explosion of a detonator cell pushes away surrounding objects. The subsequent shock wave "
                                     "reaches eight times further."),
                    ParameterSpec()
                        .name("Chain explosion probability")
                        .reference(FloatSpec().member(&SimulationParameters::detonatorChainExplosionProbability).min(0.0f).max(1.0f))
                        .description(
                            "The probability that the explosion of one detonator will trigger the explosion of other detonators within the blast radius."),
                }),
            ParameterGroupSpec()
                .name("Object color transition rules")
                .expertToggle(&SimulationParameters::colorTransitionRulesToggle)
                .description("If activated, rules can be defined that let the customization color of cells and free cells change over time.")
                .parameters({
                    ParameterSpec()
                        .name("Target color and duration")
                        .reference(ColorTransitionRulesSpec().member(&SimulationParameters::colorTransitionRules))
                        .description(
                            "Rules can be defined that describe how the colors of cells will change over time. For this purpose, a subsequent "
                            "color can be defined for each customization color. In addition, durations must be specified that define how many time steps the "
                            "corresponding color is kept. The age of the cell is reset with each color change."),
                }),
        });
    }
    return spec.value();
}
