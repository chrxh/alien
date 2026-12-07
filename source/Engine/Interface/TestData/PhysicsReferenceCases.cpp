#include "PhysicsReferenceCases.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>

#include <Base/Math.h>
#include <Data/DistanceSignal.h>

namespace PhysicsReference
{
    namespace
    {
        std::vector<CellTypeGenomeDesc> cellModeProfiles()
        {
            std::vector<CellTypeGenomeDesc> result{
                BaseGenomeDesc(),
                DepotGenomeDesc().storageLimit(987),
                InjectorGenomeDesc().geneIndex(0),
                DetonatorGenomeDesc().countdown(77),
                DigestorGenomeDesc().rawEnergyConductivity(0.23f)};
            for (SensorModeGenomeDesc const& mode :
                 {SensorModeGenomeDesc(DetectEnergyGenomeDesc().minDensity(0.73f)),
                  SensorModeGenomeDesc(DetectSolidGenomeDesc()),
                  SensorModeGenomeDesc(DetectFreeCellGenomeDesc().minDensity(0.67f).restrictToColors(5)),
                  SensorModeGenomeDesc(
                      DetectCreatureGenomeDesc().minNumCells(3).maxNumCells(19).restrictToColors(9).restrictToLineage(LineageRestriction_RelatedLineage))})
            {
                result.push_back(SensorGenomeDesc().autoTrigger(false).tagForAttackers(false).minRange(7).maxRange(91).mode(mode));
            }
            result.push_back(GeneratorGenomeDesc().additive(true).minValue(-0.37f).maxValue(0.91f).timeOffset(17).mode(SquareSignalGenomeDesc().period(31)));
            result.push_back(GeneratorGenomeDesc().additive(true).minValue(-0.37f).maxValue(0.91f).timeOffset(17).mode(SawtoothSignalGenomeDesc().period(53)));
            result.push_back(AttackerGenomeDesc().mode(AttackFreeCellGenomeDesc().restrictToColors(7)));
            result.push_back(AttackerGenomeDesc().mode(AttackCreatureGenomeDesc()));
            for (MuscleModeGenomeDesc const& mode :
                 {MuscleModeGenomeDesc(AutoBendingGenomeDesc().maxAngleDeviation(0.63f).forwardBackwardRatio(0.31f)),
                  MuscleModeGenomeDesc(ManualBendingGenomeDesc().maxAngleDeviation(0.63f).forwardBackwardRatio(0.31f)),
                  MuscleModeGenomeDesc(AngleBendingGenomeDesc().maxAngleDeviation(0.63f).attractionRepulsionRatio(0.31f)),
                  MuscleModeGenomeDesc(AutoCrawlingGenomeDesc().maxDistanceDeviation(0.63f).forwardBackwardRatio(0.31f)),
                  MuscleModeGenomeDesc(ManualCrawlingGenomeDesc().maxDistanceDeviation(0.63f).forwardBackwardRatio(0.31f)),
                  MuscleModeGenomeDesc(DirectMovementGenomeDesc())})
            {
                result.push_back(MuscleGenomeDesc().mode(mode));
            }
            result.push_back(DefenderGenomeDesc().mode(DefenderMode_DefendAgainstAttacker));
            result.push_back(DefenderGenomeDesc().mode(DefenderMode_DefendAgainstInjector));
            result.push_back(ReconnectorGenomeDesc().mode(ReconnectSolidGenomeDesc()));
            result.push_back(ReconnectorGenomeDesc().mode(ReconnectFreeCellGenomeDesc().restrictToColors(11)));
            result.push_back(ReconnectorGenomeDesc().mode(
                ReconnectCreatureGenomeDesc().minNumCells(4).maxNumCells(23).restrictToColors(17).restrictToLineage(LineageRestriction_UnrelatedLineage)));
            for (MemoryModeGenomeDesc const& mode :
                 {MemoryModeGenomeDesc(SignalDelayGenomeDesc().delay(3)),
                  MemoryModeGenomeDesc(SignalRecorderGenomeDesc().readOnly(false).numWrittenSignalEntries(1)),
                  MemoryModeGenomeDesc(SignalStorageGenomeDesc().readOnly(false)),
                  MemoryModeGenomeDesc(SignalIntegratorGenomeDesc().newSignalWeight(0.81f))})
            {
                result.push_back(MemoryGenomeDesc().mode(mode).channelBitMask(0x1357).signalEntries(
                    {SignalEntryGenomeDesc().channels({0.25f, -0.5f, 0.75f, 1, -1, 0.125f, 0.5f, -0.25f})}));
            }
            result.push_back(CommunicatorGenomeDesc().mode(SenderGenomeDesc().range(7).oneway(false)));
            result.push_back(CommunicatorGenomeDesc().mode(ReceiverGenomeDesc().restrictToColors(13).restrictToLineage(LineageRestriction_RelatedLineage)));
            return result;
        }

        boost::json::object captureGenomeCellMode(CellTypeGenomeDesc const& cell)
        {
            return std::visit([](auto const& descriptor)
            {
                using Type = std::decay_t<decltype(descriptor)>;
                boost::json::object result{{"mode", nullptr}, {"common", boost::json::array{}}, {"parameters", boost::json::array{}}};
                if constexpr (std::is_same_v<Type, SensorGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._autoTrigger, descriptor._tagForAttackers, descriptor._minRange, descriptor._maxRange};
                }
                else if constexpr (std::is_same_v<Type, GeneratorGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._additive, descriptor._minValue, descriptor._maxValue, descriptor._timeOffset};
                }
                else if constexpr (std::is_same_v<Type, MemoryGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._channelBitMask};
                }
                else if constexpr (std::is_same_v<Type, DepotGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._storageLimit};
                }
                else if constexpr (std::is_same_v<Type, InjectorGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._geneIndex};
                }
                else if constexpr (std::is_same_v<Type, DetonatorGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._countdown};
                }
                else if constexpr (std::is_same_v<Type, DigestorGenomeDesc>)
                {
                    result["common"] = boost::json::array{descriptor._rawEnergyConductivity};
                }
                if constexpr (requires { descriptor.getMode(); })
                {
                    result["mode"] = descriptor.getMode();
                    result["parameters"] = std::visit([](auto const& mode) -> boost::json::array
                    {
                        if constexpr (requires { mode._minDensity; })
                        {
                            if constexpr (requires { mode._restrictToColors; })
                            {
                                return {mode._minDensity, mode._restrictToColors};
                            }
                            return {mode._minDensity};
                        }
                        else if constexpr (requires { mode._minNumCells; })
                        {
                            return {mode._minNumCells.value_or(0), mode._maxNumCells.value_or(0), mode._restrictToColors, mode._restrictToLineage};
                        }
                        else if constexpr (requires { mode._period; })
                        {
                            return {mode._period};
                        }
                        else if constexpr (requires { mode._maxAngleDeviation; })
                        {
                            if constexpr (requires { mode._forwardBackwardRatio; })
                            {
                                return {mode._maxAngleDeviation, mode._forwardBackwardRatio};
                            }
                            else
                            {
                                return {mode._maxAngleDeviation, mode._attractionRepulsionRatio};
                            }
                        }
                        else if constexpr (requires { mode._maxDistanceDeviation; })
                        {
                            return {mode._maxDistanceDeviation, mode._forwardBackwardRatio};
                        }
                        else if constexpr (requires { mode._delay; })
                        {
                            return {mode._delay};
                        }
                        else if constexpr (requires { mode._numWrittenSignalEntries; })
                        {
                            return {mode._readOnly, mode._numWrittenSignalEntries};
                        }
                        else if constexpr (requires { mode._readOnly; })
                        {
                            return {mode._readOnly};
                        }
                        else if constexpr (requires { mode._newSignalWeight; })
                        {
                            return {mode._newSignalWeight};
                        }
                        else if constexpr (requires { mode._range; })
                        {
                            return {mode._range, mode._oneway};
                        }
                        else if constexpr (requires { mode._restrictToColors; })
                        {
                            if constexpr (requires { mode._restrictToLineage; })
                            {
                                return {mode._restrictToColors, mode._restrictToLineage};
                            }
                            return {mode._restrictToColors};
                        }
                        return {};
                    }, descriptor._mode);
                }
                else if constexpr (std::is_same_v<Type, DefenderGenomeDesc>)
                {
                    result["mode"] = descriptor._mode;
                }
                return result;
            }, cell);
        }

        Case makeCase(std::string const& name)
        {
            Case result;
            result.name = name;
            result.parameters.timestepSize.value = 0.1f;
            result.parameters.pressureStrength.value = 0;
            result.parameters.viscosityStrength.value = 0;
            result.parameters.friction.baseValue = 0;
            result.parameters.innerFriction.value = 0;
            result.parameters.minObjectDistance.value = 0;
            result.parameters.maxVelocity.value = 100;
            result.parameters.maxForce.baseValue = ColorVector<float>::uniform(1000000);
            result.parameters.maxBindingDistance.value = ColorVector<float>::uniform(100);
            result.parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
            result.parameters.radiationType2_strength.value = ColorVector<float>::uniform(0);
            return result;
        }

        void canonicalizeMetadataIds(ContentDesc& content)
        {
            std::uint64_t maximum = 0;
            for (auto const& object : content._objects)
            {
                maximum = std::max(maximum, object._id);
            }
            for (auto const& energy : content._energies)
            {
                maximum = std::max(maximum, energy._id);
            }
            auto next = [&]
            {
                if (maximum == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error("Reference metadata IDs are exhausted");
                }
                return ++maximum;
            };
            std::unordered_map<std::uint64_t, std::uint64_t> genomes;
            for (auto& genome : content._genomes)
            {
                auto id = next();
                genomes.emplace(genome._id, id);
                genome._id = id;
            }
            std::unordered_map<std::uint64_t, std::uint64_t> creatures;
            for (auto& creature : content._creatures)
            {
                auto id = next();
                creatures.emplace(creature._id, id);
                creature._id = id;
                creature._genomeId = genomes.at(creature._genomeId);
            }
            for (auto& creature : content._creatures)
            {
                if (creature._ancestorId && creatures.contains(*creature._ancestorId))
                {
                    creature._ancestorId = creatures.at(*creature._ancestorId);
                }
            }
            for (auto& object : content._objects)
            {
                if (object.getObjectType() == ObjectType_Cell)
                {
                    auto& cell = object.getCellRef();
                    cell._creatureId = creatures.at(cell._creatureId);
                    if (cell.getCellType() == CellType_Sensor)
                    {
                        auto& sensor = std::get<SensorDesc>(cell._cellType);
                        if (sensor._lastMatch)
                        {
                            for (auto const& [oldId, newId] : creatures)
                            {
                                if ((oldId & 65535u) == sensor._lastMatch->_creatureIdPart)
                                {
                                    sensor._lastMatch->_creatureIdPart = std::uint16_t(newId);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        ContentDesc pair(float firstX, float secondX, bool connected, bool fluid)
        {
            auto type = fluid ? ObjectTypeDesc(FluidDesc()) : ObjectTypeDesc(SolidDesc());
            auto result = ContentDesc().objects({
                ObjectDesc().id(1).pos({firstX, 30}).stiffness(connected ? 1.0f : 0.0f).type(type),
                ObjectDesc().id(2).pos({secondX, 30}).stiffness(connected ? 1.0f : 0.0f).type(type)});
            if (connected)
            {
                result._objects.at(0)._connections = {ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)};
                result._objects.at(1)._connections = {ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)};
            }
            return result;
        }
    }

    std::vector<Case> createCases()
    {
        std::vector<Case> result;
        auto ballistic = makeCase("ballistic");
        ballistic.parameters.timestepSize.value = 0.25f;
        ballistic.content = ContentDesc().objects({ObjectDesc().id(1).pos({3, 4}).vel({2, -1}).type(SolidDesc())});
        ballistic.snapshotSteps = {0, 1, 8};
        result.push_back(ballistic);

        auto spring = makeCase("spring_pair");
        spring.parameters.timestepSize.value = 0.025f;
        spring.content = pair(30, 32, true, false);
        spring.snapshotSteps = {0, 1, 10, 100};
        result.push_back(spring);
        auto periodic = spring;
        periodic.name = "periodic_spring";
        periodic.content = pair(127.5f, 1.5f, true, false);
        result.push_back(periodic);

        auto angular = makeCase("angular");
        angular.parameters.timestepSize.value = 0.025f;
        angular.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({30, 30}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(240),
                ConnectionDesc().objectId(3).distance(1).angleFromPrevious(120)}),
            ObjectDesc().id(2).pos({31, 30}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(3).pos({30, 31}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)})});
        angular.snapshotSteps = {0, 1, 3, 30};
        result.push_back(angular);

        auto pressure = makeCase("pressure_pair");
        pressure.parameters.smoothingLength.value = 1;
        pressure.parameters.pressureStrength.value = 0.1f;
        pressure.content = pair(30, 31, false, true);
        pressure.snapshotSteps = {0, 1, 5, 10};
        result.push_back(pressure);
        auto viscosity = makeCase("viscosity_pair");
        viscosity.parameters.smoothingLength.value = 1;
        viscosity.parameters.viscosityStrength.value = 0.1f;
        viscosity.parameters.timestepSize.value = 0.05f;
        viscosity.content = pair(30, 31, false, true);
        viscosity.content._objects.at(0)._vel = {0.2f, 0};
        viscosity.content._objects.at(1)._vel = {-0.2f, 0};
        viscosity.snapshotSteps = {0, 1, 5, 10};
        result.push_back(viscosity);

        auto boundary = pressure;
        boundary.name = "fluid_boundary";
        boundary.content._objects.at(1)._type = SolidDesc();
        result.push_back(boundary);

        auto collision = makeCase("static_collision");
        collision.content = pair(30.5f, 30, false, false);
        collision.content._objects.at(0)._vel = {-1, 0};
        collision.content._objects.at(1)._isStatic = true;
        collision.snapshotSteps = {0, 1, 2, 3};
        result.push_back(collision);

        auto overlap = makeCase("overlap");
        overlap.parameters.minObjectDistance.value = 0.3f;
        overlap.content = pair(30, 30.1f, false, false);
        overlap.snapshotSteps = {0, 1, 3, 10};
        result.push_back(overlap);

        auto breaking = makeCase("bond_break");
        breaking.parameters.maxBindingDistance.value = ColorVector<float>::uniform(1.5f);
        breaking.content = pair(30, 32, true, false);
        breaking.content._objects.at(0)._color = 3;
        breaking.content._objects.at(1)._color = 4;
        result.push_back(breaking);

        auto cyclic = makeCase("cyclic_bond_break");
        cyclic.initialTimestep = 2;
        cyclic.parameters.maxBindingDistance.value = ColorVector<float>::uniform(2);
        cyclic.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({30, 30}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(36),
                ConnectionDesc().objectId(3).distance(4).angleFromPrevious(72),
                ConnectionDesc().objectId(4).distance(1).angleFromPrevious(108),
                ConnectionDesc().objectId(5).distance(4).angleFromPrevious(144)}),
            ObjectDesc().id(2).pos({31, 30}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(3).pos({30, 34}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(4).angleFromPrevious(360)}),
            ObjectDesc().id(4).pos({30, 31}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(5).pos({26, 30}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(4).angleFromPrevious(360)})});
        result.push_back(cyclic);

        auto friction = makeCase("global_friction");
        friction.parameters.friction.baseValue = 0.25f;
        friction.content = ContentDesc().objects({ObjectDesc().id(1).pos({30, 30}).vel({2, 1}).type(SolidDesc())});
        friction.snapshotSteps = {0, 1, 4, 8};
        result.push_back(friction);
        auto inner = makeCase("inner_friction");
        inner.parameters.innerFriction.value = 0.5f;
        inner.parameters.timestepSize.value = 0.01f;
        inner.content = pair(30, 31, true, false);
        inner.content._objects.at(0)._stiffness = 0;
        inner.content._objects.at(1)._stiffness = 0;
        inner.content._objects.at(0)._vel = {1, 0};
        inner.content._objects.at(1)._vel = {-1, 0};
        inner.snapshotSteps = {0, 1, 3, 4, 10};
        inner.deterministic = false;
        result.push_back(inner);

        auto circular = makeCase("layer_friction_circular");
        circular.parameters.friction.baseValue = 0.1f;
        circular.parameters.numLayers = 1;
        circular.parameters.layerPosition.layerValues[0] = {30, 30};
        circular.parameters.layerCoreRadius.layerValues[0] = 2;
        circular.parameters.layerFadeoutRadius.layerValues[0] = 3;
        circular.parameters.layerOpacity.layerValues[0] = 0.5f;
        circular.parameters.friction.layerValues[0] = {.value = 0.5f, .enabled = true};
        circular.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({30, 30}).vel({1, 0}).type(SolidDesc()),
            ObjectDesc().id(2).pos({32, 30}).vel({1, 0}).type(SolidDesc()),
            ObjectDesc().id(3).pos({34, 30}).vel({1, 0}).type(SolidDesc()),
            ObjectDesc().id(4).pos({36, 30}).vel({1, 0}).type(SolidDesc())});
        circular.snapshotSteps = {0, 1, 3, 10};
        result.push_back(circular);
        auto rectangular = circular;
        rectangular.name = "layer_friction_rectangular";
        rectangular.parameters.layerShape.layerValues[0] = LayerShapeType_Rectangular;
        rectangular.parameters.layerCoreRect.layerValues[0] = {4, 2};
        rectangular.parameters.layerOpacity.layerValues[0] = 0.75f;
        rectangular.content._objects.at(2)._pos = {33, 32};
        result.push_back(rectangular);
        auto layerOrder = circular;
        layerOrder.name = "layer_friction_order";
        layerOrder.parameters.numLayers = 2;
        layerOrder.parameters.layerCoreRadius.layerValues[0] = 20;
        layerOrder.parameters.layerOpacity.layerValues[0] = 0.25f;
        layerOrder.parameters.friction.layerValues[0].value = 0.3f;
        layerOrder.parameters.layerPosition.layerValues[1] = {30, 30};
        layerOrder.parameters.layerCoreRadius.layerValues[1] = 20;
        layerOrder.parameters.layerOpacity.layerValues[1] = 0.5f;
        layerOrder.parameters.friction.layerValues[1] = {.value = 0.6f, .enabled = true};
        result.push_back(layerOrder);

        auto moving = circular;
        moving.name = "moving_friction_layer";
        moving.parameters.friction.baseValue = 0;
        moving.parameters.layerPosition.layerValues[0] = {127.9f, 30};
        moving.parameters.layerVelocity.layerValues[0] = {1, -0.2f};
        moving.parameters.layerCoreRadius.layerValues[0] = 0.5f;
        moving.parameters.layerFadeoutRadius.layerValues[0] = 1;
        moving.parameters.layerOpacity.layerValues[0] = 0.9f;
        moving.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({0.5f, 30}).vel({0.1f, 0}).type(SolidDesc()),
            ObjectDesc().id(2).pos({125.5f, 30}).vel({0.1f, 0}).type(SolidDesc())});
        moving.snapshotSteps = {0, 1, 5, 20};
        result.push_back(moving);

        auto linear = makeCase("force_linear");
        linear.parameters.numLayers = 1;
        linear.parameters.layerPosition.layerValues[0] = {30, 30};
        linear.parameters.layerCoreRadius.layerValues[0] = 30;
        linear.parameters.layerOpacity.layerValues[0] = 0.75f;
        linear.parameters.layerForceFieldType.layerValues[0] = {.value = ForceField_Linear, .enabled = true};
        linear.parameters.layerLinearForceFieldAngle.layerValues[0] = 30;
        linear.parameters.layerLinearForceFieldStrength.layerValues[0] = 0.025f;
        linear.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({23.3f, 24.2f}).type(SolidDesc()),
            ObjectDesc().id(2).pos({35.7f, 36.1f}).type(FluidDesc()),
            ObjectDesc().id(3).pos({27, 35}).vel({0.1f, 0.2f}).isStatic(true).type(SolidDesc())});
        linear.snapshotSteps = {0, 1, 5, 20};
        result.push_back(linear);
        auto central = linear;
        central.name = "force_central_periodic";
        central.parameters.layerForceFieldType.layerValues[0].value = ForceField_Central;
        central.parameters.layerPosition.layerValues[0] = {127.9f, 30};
        central.parameters.layerCoreRadius.layerValues[0] = 100;
        central.parameters.layerCentralForceFieldStrength.layerValues[0] = 0.5f;
        central.content._objects.at(0)._pos = {1, 30};
        result.push_back(central);
        auto radial = linear;
        radial.name = "force_radial_clockwise";
        radial.parameters.layerForceFieldType.layerValues[0].value = ForceField_Radial;
        radial.parameters.layerRadialForceFieldStrength.layerValues[0] = 0.05f;
        radial.parameters.layerRadialForceFieldDriftAngle.layerValues[0] = 25;
        result.push_back(radial);
        radial.name = "force_radial_counterclockwise";
        radial.parameters.layerRadialForceFieldOrientation.layerValues[0] = Orientation_CounterClockwise;
        radial.parameters.layerRadialForceFieldDriftAngle.layerValues[0] = -10;
        result.push_back(radial);
        auto noise = linear;
        noise.name = "force_perlin";
        noise.initialTimestep = 3;
        noise.parameters.layerForceFieldType.layerValues[0].value = ForceField_PerlinNoise;
        noise.parameters.layerPerlinNoiseForceFieldSpatialSize.layerValues[0] = 3;
        noise.parameters.layerPerlinNoiseForceFieldTemporalSize.layerValues[0] = 2.5f;
        noise.parameters.layerPerlinNoiseForceFieldStrength.layerValues[0] = 0.04f;
        noise.snapshotSteps = {0, 1, 5, 10};
        result.push_back(noise);
        noise.name = "force_perlin_clamped_scales";
        noise.initialTimestep = 12345;
        noise.parameters.layerPerlinNoiseForceFieldSpatialSize.layerValues[0] = 0;
        noise.parameters.layerPerlinNoiseForceFieldTemporalSize.layerValues[0] = 0;
        noise.parameters.layerPerlinNoiseForceFieldStrength.layerValues[0] = 0.001f;
        result.push_back(noise);

        auto blend = linear;
        blend.name = "force_layer_blending";
        blend.parameters.numLayers = 4;
        blend.parameters.layerOpacity.layerValues[0] = 0.25f;
        for (int i = 1; i < 4; ++i)
        {
            blend.parameters.layerPosition.layerValues[i] = {30, 30};
            blend.parameters.layerCoreRadius.layerValues[i] = 100;
            blend.parameters.layerForceFieldType.layerValues[i].enabled = true;
        }
        blend.parameters.layerOpacity.layerValues[1] = 0.5f;
        blend.parameters.layerForceFieldType.layerValues[1].value = ForceField_Central;
        blend.parameters.layerCentralForceFieldStrength.layerValues[1] = 0.3f;
        blend.parameters.layerOpacity.layerValues[2] = 0.1f;
        blend.parameters.layerForceFieldType.layerValues[2].value = ForceField_None;
        blend.parameters.layerForceFieldType.layerValues[3] = {.value = ForceField_Linear, .enabled = false};
        blend.parameters.layerLinearForceFieldStrength.layerValues[3] = 100;
        result.push_back(blend);
        auto movingForce = central;
        movingForce.name = "moving_force_layer";
        movingForce.parameters.layerVelocity.layerValues[0] = {1, -0.5f};
        result.push_back(movingForce);

        auto forceSph = viscosity;
        forceSph.name = "force_sph_order";
        forceSph.parameters.numLayers = 1;
        forceSph.parameters.layerPosition.layerValues[0] = {29, 30};
        forceSph.parameters.layerCoreRadius.layerValues[0] = 0;
        forceSph.parameters.layerFadeoutRadius.layerValues[0] = 2;
        forceSph.parameters.layerForceFieldType.layerValues[0] = {.value = ForceField_Linear, .enabled = true};
        forceSph.parameters.layerLinearForceFieldAngle.layerValues[0] = 90;
        forceSph.parameters.layerLinearForceFieldStrength.layerValues[0] = 0.1f;
        result.push_back(forceSph);
        auto limited = linear;
        limited.name = "force_velocity_limit";
        limited.parameters.maxVelocity.value = 0.5f;
        limited.parameters.layerLinearForceFieldStrength.layerValues[0] = 5;
        limited.content._objects.at(0)._vel = {0.4f, 0};
        result.push_back(limited);

        auto decay = makeCase("force_decay_cohort");
        decay.parameters.maxForce.baseValue = ColorVector<float>::uniform(0);
        decay.deterministic = false;
        decay.snapshotSteps = {0, 1, 3};
        for (int i = 0; i < 256; ++i)
        {
            auto x = 4.0f * float(i % 32) + 1;
            auto y = 4.0f * float(i / 32) + 1;
            auto id = std::uint64_t(3 * i + 1);
            decay.content._objects.push_back(ObjectDesc().id(id).pos({x + 0.5f, y}).vel({-1, 0}).stiffness(0).type(SolidDesc())
                .connections({ConnectionDesc().objectId(id + 1).distance(1).angleFromPrevious(360)}));
            decay.content._objects.push_back(ObjectDesc().id(id + 1).pos({x + 1.5f, y}).stiffness(0).type(SolidDesc())
                .connections({ConnectionDesc().objectId(id).distance(1).angleFromPrevious(360)}));
            decay.content._objects.push_back(ObjectDesc().id(id + 2).pos({x, y}).isStatic(true).type(SolidDesc()));
        }
        result.push_back(decay);
        auto decayThreshold = makeCase("force_decay_threshold");
        decayThreshold.parameters.maxForce.baseValue = ColorVector<float>::uniform(8);
        decayThreshold.parameters.numLayers = 1;
        decayThreshold.parameters.layerPosition.layerValues[0] = {1, 1};
        decayThreshold.parameters.layerOpacity.layerValues[0] = 0.5f;
        decayThreshold.parameters.maxForce.layerValues[0] = {.value = ColorVector<float>::uniform(0), .enabled = true};
        decayThreshold.content._objects.assign(decay.content._objects.begin(), decay.content._objects.begin() + 3);
        decayThreshold.snapshotSteps = {0, 1, 3};
        result.push_back(decayThreshold);
        auto fieldExemption = makeCase("force_decay_field_exemption");
        fieldExemption.parameters.maxForce.baseValue = ColorVector<float>::uniform(0);
        fieldExemption.parameters.numLayers = 1;
        fieldExemption.parameters.layerForceFieldType.layerValues[0] = {.value = ForceField_Linear, .enabled = true};
        fieldExemption.parameters.layerLinearForceFieldStrength.layerValues[0] = 0.1f;
        fieldExemption.parameters.layerLinearForceFieldAngle.layerValues[0] = 90;
        fieldExemption.content = pair(30, 31, true, false);
        for (auto& object : fieldExemption.content._objects)
        {
            object._stiffness = 0;
        }
        fieldExemption.snapshotSteps = {0, 1, 5, 10};
        result.push_back(fieldExemption);

        auto fusion = makeCase("fusion_pair");
        fusion.content = pair(30, 31, false, false);
        fusion.content._objects.at(0)._sticky = true;
        fusion.content._objects.at(0)._vel = {0.1f, 0};
        fusion.content._objects.at(1)._vel = {-0.1f, 0};
        fusion.content._objects.at(0)._stiffness = 1;
        fusion.content._objects.at(1)._stiffness = 1;
        fusion.snapshotSteps = {0, 1, 5, 10};
        result.push_back(fusion);
        auto periodicFusion = fusion;
        periodicFusion.name = "fusion_periodic";
        periodicFusion.content._objects.at(0)._pos = {127.6f, 30};
        periodicFusion.content._objects.at(1)._pos = {0.6f, 30};
        result.push_back(periodicFusion);
        auto fusionLayer = fusion;
        fusionLayer.name = "fusion_velocity_layer";
        fusionLayer.parameters.objectFusionVelocity.baseValue = 1;
        fusionLayer.parameters.numLayers = 1;
        fusionLayer.parameters.layerPosition.layerValues[0] = {31, 30};
        fusionLayer.parameters.layerCoreRadius.layerValues[0] = 0.1f;
        fusionLayer.parameters.layerFadeoutRadius.layerValues[0] = 0;
        fusionLayer.parameters.objectFusionVelocity.layerValues[0] = {.value = 0.1f, .enabled = true};
        result.push_back(fusionLayer);
        auto insertion = makeCase("fusion_angle_insertion");
        insertion.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({10, 10}).stiffness(0).sticky(true).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(240),
                ConnectionDesc().objectId(3).distance(1).angleFromPrevious(120)}),
            ObjectDesc().id(2).pos({11, 10}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(3).pos({10, 11}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(4).pos({10.7f, 10.7f}).vel({0.1f, 0.1f}).stiffness(0).type(SolidDesc())});
        insertion.snapshotSteps = {0, 1, 3};
        result.push_back(insertion);
        auto pendingDeletion = insertion;
        pendingDeletion.name = "fusion_pending_deletion";
        pendingDeletion.parameters.maxBindingDistance.value[1] = 0.5f;
        pendingDeletion.content._objects.at(2)._color = 1;
        result.push_back(pendingDeletion);
        auto rollback = makeCase("fusion_rollback");
        rollback.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({10, 10}).stiffness(0).sticky(true).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(2).pos({11, 10}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(3).pos({10, 11}).vel({0, 0.2f}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(4).distance(0.5f).angleFromPrevious(360)}),
            ObjectDesc().id(4).pos({10, 10.5f}).stiffness(0).type(SolidDesc()).connections({
                ConnectionDesc().objectId(3).distance(0.5f).angleFromPrevious(360)})});
        result.push_back(rollback);
        auto fusionFriction = fusion;
        fusionFriction.name = "fusion_inner_friction";
        fusionFriction.parameters.timestepSize.value = 0.01f;
        fusionFriction.parameters.innerFriction.value = 0.5f;
        fusionFriction.content._objects.at(0)._vel = {1, 0};
        fusionFriction.content._objects.at(1)._vel = {-1, 0};
        fusionFriction.content._objects.at(0)._stiffness = 0;
        fusionFriction.content._objects.at(1)._stiffness = 0;
        fusionFriction.deterministic = false;
        fusionFriction.snapshotSteps = {0, 1, 3, 4, 10};
        result.push_back(fusionFriction);

        auto rigid = makeCase("rigidity_pair");
        rigid.parameters.rigidity.baseValue = 1;
        rigid.content = pair(30, 31, true, false);
        rigid.content._objects.at(0)._vel = {-1, 0};
        rigid.content._objects.at(1)._vel = {1, 0};
        rigid.snapshotSteps = {0, 1, 4, 10};
        result.push_back(rigid);
        auto partialRigid = rigid;
        partialRigid.name = "rigidity_partial_stiffness";
        partialRigid.parameters.rigidity.baseValue = 0.5f;
        partialRigid.parameters.friction.baseValue = 0.2f;
        partialRigid.content._objects.at(0)._stiffness = 0.5f;
        partialRigid.content._objects.at(1)._stiffness = 0.5f;
        partialRigid.content._objects.at(0)._vel = {0, 0};
        partialRigid.content._objects.at(1)._vel = {2, 0};
        result.push_back(partialRigid);
        auto periodicRigid = rigid;
        periodicRigid.name = "rigidity_periodic";
        periodicRigid.content._objects.at(0)._pos = {127.5f, 30};
        periodicRigid.content._objects.at(1)._pos = {0.5f, 30};
        result.push_back(periodicRigid);
        auto layeredRigid = rigid;
        layeredRigid.name = "rigidity_layer_blending";
        layeredRigid.parameters.rigidity.baseValue = 0;
        layeredRigid.parameters.numLayers = 2;
        for (int i = 0; i < 2; ++i)
        {
            layeredRigid.parameters.layerPosition.layerValues[i] = {30, 30};
            layeredRigid.parameters.layerOpacity.layerValues[i] = 0.5f;
            layeredRigid.parameters.rigidity.layerValues[i] = {.value = i == 0 ? 1.0f : 0.0f, .enabled = true};
        }
        result.push_back(layeredRigid);
        auto spatialRigid = layeredRigid;
        spatialRigid.name = "rigidity_spatial_layer";
        spatialRigid.parameters.numLayers = 1;
        spatialRigid.parameters.layerOpacity.layerValues[0] = 1;
        spatialRigid.parameters.layerCoreRadius.layerValues[0] = 0.3f;
        spatialRigid.parameters.layerFadeoutRadius.layerValues[0] = 0.1f;
        result.push_back(spatialRigid);
        auto staticRigid = rigid;
        staticRigid.name = "rigidity_static_solid";
        staticRigid.content._objects.at(0)._isStatic = true;
        result.push_back(staticRigid);
        auto rigidTriangle = makeCase("rigidity_triangle_spin");
        rigidTriangle.parameters.rigidity.baseValue = 1;
        rigidTriangle.parameters.timestepSize.value = 0.025f;
        auto diagonal = std::sqrt(5.0f);
        rigidTriangle.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({20, 20}).vel({1, 0.5f}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(2).angleFromPrevious(180),
                ConnectionDesc().objectId(3).distance(diagonal).angleFromPrevious(180)}),
            ObjectDesc().id(2).pos({22, 20}).vel({-0.5f, 1}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(2).angleFromPrevious(180),
                ConnectionDesc().objectId(3).distance(diagonal).angleFromPrevious(180)}),
            ObjectDesc().id(3).pos({21, 22}).vel({0.25f, -1}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(diagonal).angleFromPrevious(180),
                ConnectionDesc().objectId(2).distance(diagonal).angleFromPrevious(180)})});
        rigidTriangle.snapshotSteps = {0, 1, 4, 10};
        result.push_back(rigidTriangle);
        auto rigidBridge = makeCase("rigidity_non_solid_bridge");
        rigidBridge.parameters.rigidity.baseValue = 1;
        rigidBridge.content = ContentDesc().objects({
            ObjectDesc().id(1).pos({30, 30}).vel({-1, 0}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(2).pos({31, 30}).stiffness(1).type(FluidDesc()).connections({
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(180),
                ConnectionDesc().objectId(3).distance(1).angleFromPrevious(180)}),
            ObjectDesc().id(3).pos({32, 30}).vel({1, 0}).stiffness(1).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)})});
        result.push_back(rigidBridge);
        auto rigidChain = makeCase("rigidity_large_chain");
        rigidChain.parameters.rigidity.baseValue = 1;
        rigidChain.parameters.timestepSize.value = 0.0001f;
        for (int i = 0; i < 65; ++i)
        {
            auto id = std::uint64_t(i + 1);
            auto object = ObjectDesc().id(id).pos({30 + float(i) * 0.01f, 30}).vel({i % 2 ? -1.0f : 1.0f, 0}).stiffness(1).type(SolidDesc());
            if (i != 0)
            {
                object._connections.push_back(ConnectionDesc().objectId(id - 1).distance(0.01f).angleFromPrevious(i == 64 ? 360.0f : 180.0f));
            }
            if (i != 64)
            {
                object._connections.push_back(ConnectionDesc().objectId(id + 1).distance(0.01f).angleFromPrevious(i == 0 ? 360.0f : 180.0f));
            }
            rigidChain.content._objects.push_back(object);
        }
        result.push_back(rigidChain);
        auto rigidFusion = fusion;
        rigidFusion.name = "rigidity_fusion_order";
        rigidFusion.parameters.rigidity.baseValue = 1;
        result.push_back(rigidFusion);
        auto rigidBreaking = rigid;
        rigidBreaking.name = "rigidity_pending_break";
        rigidBreaking.parameters.maxBindingDistance.value = ColorVector<float>::uniform(0.5f);
        result.push_back(rigidBreaking);
        auto rigidBranching = makeCase("rigidity_branching");
        rigidBranching.parameters.rigidity.baseValue = 1;
        auto center = ObjectDesc().id(1).pos({20, 20}).stiffness(1).type(SolidDesc());
        for (int i = 0; i < 6; ++i)
        {
            center._connections.push_back(ConnectionDesc().objectId(std::uint64_t(i + 2)).distance(1).angleFromPrevious(60));
        }
        rigidBranching.content._objects.push_back(center);
        for (int i = 0; i < 6; ++i)
        {
            auto angle = float(i) * 3.14159265358979323846f / 3;
            auto x = std::sin(angle);
            auto y = -std::cos(angle);
            rigidBranching.content._objects.push_back(ObjectDesc().id(std::uint64_t(i + 2)).pos({20 + x, 20 + y}).vel({x, y}).stiffness(1).type(SolidDesc())
                .connections({ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}));
        }
        rigidBranching.deterministic = false;
        rigidBranching.snapshotSteps = {0, 1};
        result.push_back(rigidBranching);
        auto energyBallistic = makeCase("energy_ballistic");
        energyBallistic.parameters.timestepSize.value = 1;
        energyBallistic.parameters.particleTransformationAllowed.value = false;
        energyBallistic.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e9f);
        energyBallistic.content._energies = {EnergyDesc().id(1001).pos({127, 1}).vel({3, -2}).energy(10).color(7)};
        energyBallistic.snapshotSteps = {0, 1, 3};
        result.push_back(energyBallistic);
        auto energyWall = energyBallistic;
        energyWall.name = "energy_wall_left";
        energyWall.content._objects = {
            ObjectDesc().id(1).pos({20, 18.5f}).isStatic(true).type(SolidDesc()).connections({
                ConnectionDesc().objectId(2).distance(3).angleFromPrevious(360)}),
            ObjectDesc().id(2).pos({20, 21.5f}).isStatic(true).type(SolidDesc()).connections({
                ConnectionDesc().objectId(1).distance(3).angleFromPrevious(360)})};
        energyWall.content._energies = {EnergyDesc().id(1001).pos({18.5f, 20}).vel({1, 0}).energy(10)};
        energyWall.snapshotSteps = {0, 1, 2, 3};
        result.push_back(energyWall);
        auto energyRight = energyWall;
        energyRight.name = "energy_wall_right";
        energyRight.content._energies.at(0)._pos.x = 21.5f;
        energyRight.content._energies.at(0)._vel.x = -1;
        result.push_back(energyRight);
        for (auto fromRight : {false, true})
        {
            auto boundary = fromRight ? energyRight : energyWall;
            boundary.name = fromRight ? "energy_periodic_right" : "energy_periodic_left";
            for (auto& object : boundary.content._objects)
            {
                object._pos.x = 0;
            }
            boundary.content._energies.at(0)._pos.x = fromRight ? 1.5f : 126.5f;
            result.push_back(boundary);
        }
        for (auto isStatic : {false, true})
        {
            auto moving = energyWall;
            moving.name = isStatic ? "energy_moving_static_wall" : "energy_moving_wall";
            for (auto& object : moving.content._objects)
            {
                object._isStatic = isStatic;
                object._vel.x = 0.4f;
            }
            result.push_back(moving);
        }
        auto pushed = result.back();
        pushed.name = "energy_pushed";
        for (auto& object : pushed.content._objects)
        {
            object._isStatic = false;
            object._pos.x = 19.8f;
        }
        pushed.content._energies.at(0)._pos.x = 20.5f;
        pushed.content._energies.at(0)._vel.x = 0;
        result.push_back(pushed);
        auto energyDiagonal = energyWall;
        energyDiagonal.name = "energy_diagonal";
        energyDiagonal.content._objects.at(0)._pos = {19, 19};
        energyDiagonal.content._objects.at(1)._pos = {21, 21};
        result.push_back(energyDiagonal);
        auto fast = energyWall;
        fast.name = "energy_fast";
        fast.content._energies.at(0)._pos.x = 17.5f;
        fast.content._energies.at(0)._vel.x = 3;
        result.push_back(fast);
        auto unconnected = energyWall;
        unconnected.name = "energy_unconnected_solids";
        for (auto& object : unconnected.content._objects)
        {
            object._connections.clear();
        }
        result.push_back(unconnected);
        auto mixed = energyWall;
        mixed.name = "energy_non_solid_bond";
        mixed.content._objects.at(1)._type = FluidDesc();
        result.push_back(mixed);
        auto repeated = energyWall;
        repeated.name = "energy_three_bounces";
        auto secondWall = energyWall.content._objects;
        for (auto& object : secondWall)
        {
            object._id += 2;
            object._pos.x = 21;
            object._connections.at(0)._objectId += 2;
            repeated.content._objects.push_back(object);
        }
        repeated.content._energies.at(0)._pos.x = 20.5f;
        repeated.content._energies.at(0)._vel.x = 10;
        result.push_back(repeated);
        auto mergeStationary = energyBallistic;
        mergeStationary.name = "energy_merge_stationary";
        mergeStationary.content._energies = {
            EnergyDesc().id(1001).pos({10.1f, 10.1f}).energy(2).color(3),
            EnergyDesc().id(1002).pos({10.4f, 10.1f}).energy(6).color(4)};
        mergeStationary.deterministic = false;
        mergeStationary.snapshotSteps = {0, 1, 5};
        result.push_back(mergeStationary);
        auto mergeMoving = mergeStationary;
        mergeMoving.name = "energy_merge_moving";
        mergeMoving.content._energies.at(0)._pos.x = 9.9f;
        mergeMoving.content._energies.at(0)._vel.x = 0.3f;
        result.push_back(mergeMoving);
        auto mergePeriodic = mergeMoving;
        mergePeriodic.name = "energy_merge_periodic";
        mergePeriodic.content._energies.at(0)._pos.x = 127.9f;
        mergePeriodic.content._energies.at(1)._pos.x = 0.4f;
        result.push_back(mergePeriodic);
        auto mergeCohort = mergeStationary;
        mergeCohort.name = "energy_merge_cohort";
        mergeCohort.content._energies.clear();
        for (int i = 0; i < 300; ++i)
        {
            auto x = float(i % 30) * 3 + 0.1f;
            auto y = float(i / 30) * 3 + 0.1f;
            mergeCohort.content._energies.push_back(EnergyDesc().id(std::uint64_t(1001 + 2 * i)).pos({x, y}).energy(2).color(i % MAX_COLORS));
            mergeCohort.content._energies.push_back(EnergyDesc().id(std::uint64_t(1002 + 2 * i)).pos({x, y}).energy(6).color(i % MAX_COLORS));
        }
        result.push_back(mergeCohort);
        auto mergeThreshold = mergeStationary;
        mergeThreshold.name = "energy_merge_distance_threshold";
        mergeThreshold.deterministic = true;
        mergeThreshold.content._energies.at(1)._pos = {10.6f, 10.6f};
        result.push_back(mergeThreshold);
        auto mergeNeighbor = mergeStationary;
        mergeNeighbor.name = "energy_merge_neighbor_cell";
        mergeNeighbor.deterministic = true;
        mergeNeighbor.content._energies.at(0)._pos.x = 9.9f;
        result.push_back(mergeNeighbor);
        auto mergeNearZero = mergeStationary;
        mergeNearZero.name = "energy_merge_near_zero";
        mergeNearZero.deterministic = true;
        mergeNearZero.content._energies.at(0)._energy = 1.0e-4f;
        mergeNearZero.content._energies.at(1)._energy = 0;
        result.push_back(mergeNearZero);
        auto absorptionFree = energyBallistic;
        absorptionFree.name = "energy_absorption_free";
        absorptionFree.content._objects = {ObjectDesc().id(1).pos({10.4f, 10.4f}).stiffness(0).type(FreeCellDesc().energy(100))};
        absorptionFree.content._energies = {EnergyDesc().id(1001).pos({10.4f, 10.4f}).energy(10)};
        absorptionFree.snapshotSteps = {0, 1, 4};
        result.push_back(absorptionFree);
        auto absorptionCell = absorptionFree;
        absorptionCell.name = "energy_absorption_cell";
        absorptionCell.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({10.4f, 10.4f}).stiffness(0).type(CellDesc().usableEnergy(1000))});
        absorptionCell.content._energies = absorptionFree.content._energies;
        result.push_back(absorptionCell);
        for (auto isCell : {false, true})
        {
            auto fixed = isCell ? absorptionCell : absorptionFree;
            fixed.name = isCell ? "energy_absorption_static_cell" : "energy_absorption_static_free";
            fixed.content._objects.at(0)._isStatic = true;
            result.push_back(fixed);
        }
        auto absorptionDigestor = absorptionCell;
        absorptionDigestor.name = "energy_absorption_static_digestor";
        absorptionDigestor.content._objects.at(0)._isStatic = true;
        absorptionDigestor.content._objects.at(0).getCellRef()._cellType = DigestorDesc().rawEnergyConductivity(1);
        result.push_back(absorptionDigestor);
        auto absorptionConstruction = absorptionCell;
        absorptionConstruction.name = "energy_absorption_under_construction";
        absorptionConstruction.content._objects.at(0).getCellRef()._cellState = CellState_UnderConstruction;
        absorptionConstruction.snapshotSteps = {0, 1};
        result.push_back(absorptionConstruction);
        auto absorptionPartial = absorptionFree;
        absorptionPartial.name = "energy_absorption_partial";
        absorptionPartial.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(0.25f);
        result.push_back(absorptionPartial);
        auto absorptionReceivers = absorptionPartial;
        absorptionReceivers.name = "energy_absorption_two_receivers";
        absorptionReceivers.content._objects.push_back(ObjectDesc().id(2).pos({11.4f, 10.4f}).stiffness(0).type(FreeCellDesc().energy(100)));
        absorptionReceivers.content._energies.at(0)._pos.x = 9.4f;
        absorptionReceivers.content._energies.at(0)._vel.x = 0.5f;
        absorptionReceivers.snapshotSteps = {0, 1, 2, 3, 4};
        result.push_back(absorptionReceivers);
        auto absorptionLookahead = absorptionFree;
        absorptionLookahead.name = "energy_absorption_velocity_lookahead";
        absorptionLookahead.parameters.timestepSize.value = 0.1f;
        absorptionLookahead.content._energies.at(0)._pos.x = 9.7f;
        absorptionLookahead.content._energies.at(0)._vel.x = 0.5f;
        result.push_back(absorptionLookahead);
        auto absorptionPeriodic = absorptionLookahead;
        absorptionPeriodic.name = "energy_absorption_periodic";
        absorptionPeriodic.content._objects.at(0)._pos.x = 0.4f;
        absorptionPeriodic.content._energies.at(0)._pos.x = 127.7f;
        result.push_back(absorptionPeriodic);
        auto absorptionTiny = absorptionFree;
        absorptionTiny.name = "energy_absorption_tiny";
        absorptionTiny.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(1.0e-4f);
        absorptionTiny.content._energies.at(0)._energy = 0.005f;
        result.push_back(absorptionTiny);
        auto absorptionDisabled = absorptionTiny;
        absorptionDisabled.name = "energy_absorption_disabled";
        absorptionDisabled.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(1.0e-5f);
        result.push_back(absorptionDisabled);
        auto absorptionLayers = absorptionFree;
        absorptionLayers.name = "energy_absorption_layers";
        absorptionLayers.content._objects.at(0)._color = 3;
        absorptionLayers.content._energies.at(0)._color = 7;
        absorptionLayers.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(0.99f);
        absorptionLayers.parameters.radiationAbsorption.baseValue[3] = 0.2f;
        absorptionLayers.parameters.numLayers = 3;
        for (int i = 0; i < 3; ++i)
        {
            absorptionLayers.parameters.layerPosition.layerValues[i] = {10.4f, 10.4f};
            absorptionLayers.parameters.layerCoreRadius.layerValues[i] = 10;
            absorptionLayers.parameters.layerOpacity.layerValues[i] = 0.5f;
            absorptionLayers.parameters.radiationAbsorption.layerValues[i] = {.value = ColorVector<float>::uniform(0.9f), .enabled = i < 2};
        }
        absorptionLayers.parameters.radiationAbsorption.layerValues[0].value[3] = 0.6f;
        absorptionLayers.parameters.radiationAbsorption.layerValues[1].value[3] = 1;
        result.push_back(absorptionLayers);
        auto splitCohort = energyBallistic;
        splitCohort.name = "energy_split_cohort";
        splitCohort.worldSize = {256, 256};
        splitCohort.parameters.timestepSize.value = 0.1f;
        splitCohort.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(50);
        splitCohort.content._energies.clear();
        for (int i = 0; i < 4096; ++i)
        {
            splitCohort.content._energies.push_back(EnergyDesc().id(std::uint64_t(1001 + i))
                .pos({2.0f + float(i % 64) * 3, 2.0f + float(i / 64) * 3}).energy(80).color(i % MAX_COLORS));
        }
        splitCohort.deterministic = false;
        splitCohort.snapshotSteps = {0, 1, 25};
        result.push_back(splitCohort);
        auto splitColor = splitCohort;
        splitColor.name = "energy_split_color_cohort";
        splitColor.parameters.particleSplitEnergy.value[1] = 80;
        for (int i = 0; i < 4096; ++i)
        {
            splitColor.content._energies.at(i)._color = i % 2;
        }
        result.push_back(splitColor);
        auto splitThreshold = energyBallistic;
        splitThreshold.name = "energy_split_threshold";
        splitThreshold.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(50);
        splitThreshold.parameters.particleSplitEnergy.value[1] = 80;
        splitThreshold.content._energies = {
            EnergyDesc().id(1001).pos({10, 10}).energy(50).color(0), EnergyDesc().id(1002).pos({13, 10}).energy(80).color(1)};
        splitThreshold.snapshotSteps = {0, 1, 25};
        result.push_back(splitThreshold);
        auto radiationFree = makeCase("radiation_free_cohort");
        radiationFree.worldSize = {512, 512};
        radiationFree.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(0);
        radiationFree.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e9f);
        radiationFree.parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0.001f);
        radiationFree.radiationCohortStrength = 0.001f;
        radiationFree.deterministic = false;
        radiationFree.snapshotSteps = {0, 1, 10};
        for (int i = 0; i < 4096; ++i)
        {
            radiationFree.content._objects.push_back(ObjectDesc().id(std::uint64_t(1001 + i))
                .pos({4.0f + float(i % 64) * 8, 4.0f + float(i / 64) * 8}).stiffness(0).color(i % MAX_COLORS)
                .type(FreeCellDesc().energy(1000).age(1)));
        }
        result.push_back(radiationFree);
        auto radiationCell = radiationFree;
        radiationCell.name = "radiation_cell_cohort";
        radiationCell.parameters.radiationType2_strength.value = ColorVector<float>::uniform(0.001f);
        radiationCell.parameters.radiationType2_energyThreshold.value = ColorVector<float>::uniform(100);
        auto cells = radiationCell.content._objects;
        for (auto& object : cells)
        {
            object._type = CellDesc().usableEnergy(1000).rawEnergy(50).age(1);
        }
        radiationCell.content = ContentDesc().addCreature(cells);
        result.push_back(radiationCell);
        auto radiationLayers = radiationFree;
        radiationLayers.name = "radiation_layer_cohort";
        radiationLayers.parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(0);
        radiationLayers.parameters.numLayers = 1;
        radiationLayers.parameters.layerPosition.layerValues[0] = {256, 256};
        radiationLayers.parameters.layerCoreRadius.layerValues[0] = 1000;
        radiationLayers.parameters.layerOpacity.layerValues[0] = 0.5f;
        radiationLayers.parameters.radiationType1_strength.layerValues[0] = {.value = ColorVector<float>::uniform(0.002f), .enabled = true};
        result.push_back(radiationLayers);
        auto radiationAge = makeCase("radiation_minimum_age");
        radiationAge.parameters.radiationType1_strength.baseValue = ColorVector<float>::uniform(1000);
        radiationAge.parameters.radiationType1_minimumAge.value = ColorVector<int>::uniform(5);
        radiationAge.content._objects = {ObjectDesc().id(1).pos({30, 30}).stiffness(0).type(FreeCellDesc().energy(1000).age(0))};
        radiationAge.snapshotSteps = {0, 1, 6};
        result.push_back(radiationAge);
        auto radiationStatic = radiationAge;
        radiationStatic.name = "radiation_ineligible_types";
        radiationStatic.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 20}).isStatic(true)
            .type(CellDesc().usableEnergy(1000).rawEnergy(50).age(5))});
        radiationStatic.content._objects.push_back(ObjectDesc().id(2).pos({30, 20}).isStatic(true).type(FreeCellDesc().energy(1000).age(5)));
        radiationStatic.content._objects.push_back(ObjectDesc().id(3).pos({40, 20}).type(SolidDesc().energy(1000)));
        radiationStatic.content._objects.push_back(ObjectDesc().id(4).pos({50, 20}).type(FluidDesc().energy(1000)));
        radiationStatic.parameters.radiationType1_minimumAge.value = ColorVector<int>::uniform(0);
        radiationStatic.parameters.radiationType2_strength.value = ColorVector<float>::uniform(1000);
        radiationStatic.parameters.radiationType2_energyThreshold.value = ColorVector<float>::uniform(0);
        radiationStatic.snapshotSteps = {0, 1, 10};
        result.push_back(radiationStatic);
        auto sourceCircle = radiationFree;
        sourceCircle.name = "source_circular_cohort";
        sourceCircle.snapshotSteps = {0, 1};
        sourceCircle.parameters.numSources = 1;
        sourceCircle.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
        sourceCircle.parameters.sourcePosition.sourceValues[0] = {128, 128};
        sourceCircle.parameters.sourceCircularRadius.sourceValues[0] = 4;
        sourceCircle.parameters.sourceRelativeStrength.sourceValues[0].value = 1;
        result.push_back(sourceCircle);
        auto sourceRect = sourceCircle;
        sourceRect.name = "source_rectangular_cohort";
        sourceRect.parameters.sourcePosition.sourceValues[0] = {256, 128};
        sourceRect.parameters.sourceShapeType.sourceValues[0] = SourceShapeType_Rectangular;
        sourceRect.parameters.sourceRectangularRect.sourceValues[0] = {16, 8};
        result.push_back(sourceRect);
        auto sourceAngle = sourceRect;
        sourceAngle.name = "source_fixed_angle_cohort";
        sourceAngle.parameters.sourcePosition.sourceValues[0] = {384, 128};
        sourceAngle.parameters.sourceRectangularRect.sourceValues[0] = {8, 16};
        sourceAngle.parameters.sourceRadiationAngle.sourceValues[0] = {.value = 33, .enabled = true};
        result.push_back(sourceAngle);
        auto sourceWeights = sourceCircle;
        sourceWeights.name = "source_weighted_fallback_cohort";
        sourceWeights.parameters.sourceRelativeStrength.sourceValues[0].value = 0.2f;
        sourceWeights.parameters.numSources = 2;
        sourceWeights.parameters.sourcePosition.sourceValues[1] = {256, 256};
        sourceWeights.parameters.sourceShapeType.sourceValues[1] = SourceShapeType_Rectangular;
        sourceWeights.parameters.sourceRectangularRect.sourceValues[1] = {4, 4};
        sourceWeights.parameters.sourceRelativeStrength.sourceValues[1].value = 0.3f;
        result.push_back(sourceWeights);
        auto sourceDisabled = sourceCircle;
        sourceDisabled.name = "source_disabled_cohort";
        sourceDisabled.parameters.numLayers = 1;
        sourceDisabled.parameters.layerPosition.layerValues[0] = {128, 128};
        sourceDisabled.parameters.layerCoreRadius.layerValues[0] = 1;
        sourceDisabled.parameters.layerOpacity.layerValues[0] = 1;
        sourceDisabled.parameters.disableRadiationSources.layerValues[0] = true;
        sourceDisabled.expectedSourceActivity = {false};
        result.push_back(sourceDisabled);
        auto sourceMotion = makeCase("source_motion");
        sourceMotion.parameters.timestepSize.value = 1;
        sourceMotion.parameters.numSources = 1;
        sourceMotion.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
        sourceMotion.parameters.sourcePosition.sourceValues[0] = {127.9f, 10};
        sourceMotion.parameters.sourceVelocity.sourceValues[0] = {1, 1.0e-4f};
        sourceMotion.snapshotSteps = {0, 1, 2, 5};
        result.push_back(sourceMotion);
        auto backflow = radiationFree;
        backflow.name = "backflow_color_cohort";
        backflow.snapshotSteps = {0, 1};
        backflow.parameters.externalEnergy.value = 7;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            backflow.parameters.externalEnergyBackflowFactor.value[color] = float(color) / float(MAX_COLORS - 1);
        }
        result.push_back(backflow);
        auto backflowFull = backflow;
        backflowFull.name = "backflow_full_cohort";
        backflowFull.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(1);
        result.push_back(backflowFull);
        auto backflowCapped = backflowFull;
        backflowCapped.name = "backflow_capped_cohort";
        backflowCapped.parameters.externalEnergyBackflowLimit.value = 500;
        result.push_back(backflowCapped);
        auto backflowBlocked = backflowFull;
        backflowBlocked.name = "backflow_blocked_cohort";
        backflowBlocked.parameters.externalEnergyBackflowLimit.value = 0;
        backflowBlocked.parameters.externalEnergy.value = 0;
        result.push_back(backflowBlocked);
        auto inflow = makeCase("inflow_finite_cohort");
        inflow.deterministic = false;
        inflow.snapshotSteps = {0, 1};
        inflow.parameters.externalEnergy.value = 100000;
        inflow.parameters.numSources = 2;
        inflow.parameters.sourcePosition.sourceValues[0] = {32, 32};
        inflow.parameters.sourceCircularRadius.sourceValues[0] = 4;
        inflow.parameters.sourceRelativeStrength.sourceValues[0].value = 0.2f;
        inflow.parameters.sourcePosition.sourceValues[1] = {96, 96};
        inflow.parameters.sourceShapeType.sourceValues[1] = SourceShapeType_Rectangular;
        inflow.parameters.sourceRectangularRect.sourceValues[1] = {8, 16};
        inflow.parameters.sourceRadiationAngle.sourceValues[1] = {.value = 90, .enabled = true};
        inflow.parameters.sourceRelativeStrength.sourceValues[1].value = 0.3f;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            inflow.parameters.externalEnergyInflowForSources.value[color] = float((color + 1) * 100);
        }
        result.push_back(inflow);
        auto inflowUnlimited = inflow;
        inflowUnlimited.name = "inflow_unlimited_cohort";
        inflowUnlimited.parameters.externalEnergy.value = Infinity<float>::value;
        inflowUnlimited.parameters.numSources = 1;
        inflowUnlimited.parameters.sourceRelativeStrength.sourceValues[0].value = 1;
        inflowUnlimited.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
        inflowUnlimited.parameters.externalEnergyInflowForSources.value[0] = 25000;
        result.push_back(inflowUnlimited);
        auto inflowStarved = inflow;
        inflowStarved.name = "inflow_starved_cohort";
        inflowStarved.parameters.externalEnergy.value = 25;
        inflowStarved.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
        inflowStarved.parameters.externalEnergyInflowForSources.value[3] = 40;
        inflowStarved.parameters.sourceRelativeStrength.sourceValues[0].value = 0.5f;
        inflowStarved.parameters.sourceRelativeStrength.sourceValues[1].value = 0.5f;
        result.push_back(inflowStarved);
        auto inflowDisabled = inflowUnlimited;
        inflowDisabled.name = "inflow_disabled_cohort";
        inflowDisabled.parameters.numLayers = 1;
        inflowDisabled.parameters.layerPosition.layerValues[0] = {32, 32};
        inflowDisabled.parameters.layerCoreRadius.layerValues[0] = 1;
        inflowDisabled.parameters.disableRadiationSources.layerValues[0] = true;
        inflowDisabled.expectedSourceActivity = {false};
        result.push_back(inflowDisabled);
        auto inflowTiny = inflowUnlimited;
        inflowTiny.name = "inflow_tiny_grant_cohort";
        inflowTiny.parameters.externalEnergy.value = 0.00005f;
        inflowTiny.parameters.externalEnergyInflowForSources.value[0] = 1;
        result.push_back(inflowTiny);
        auto inflowCutoff = inflowTiny;
        inflowCutoff.name = "inflow_request_cutoff_cohort";
        inflowCutoff.parameters.externalEnergy.value = 100;
        inflowCutoff.parameters.externalEnergyInflowForSources.value[0] = 0.0001f;
        inflowCutoff.parameters.externalEnergyInflowForSources.value[1] = 0.00009999f;
        result.push_back(inflowCutoff);
        auto inflowTotalCutoff = inflowCutoff;
        inflowTotalCutoff.name = "inflow_total_cutoff_cohort";
        inflowTotalCutoff.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(1.0e-6f);
        inflowTotalCutoff.parameters.sourceRelativeStrength.sourceValues[0].value = 1000;
        result.push_back(inflowTotalCutoff);
        auto inflowZeroWeight = inflowUnlimited;
        inflowZeroWeight.name = "inflow_zero_weight_cohort";
        inflowZeroWeight.parameters.externalEnergy.value = 100;
        inflowZeroWeight.parameters.sourceRelativeStrength.sourceValues[0].value = 0;
        result.push_back(inflowZeroWeight);
        auto inflowMotion = inflowUnlimited;
        inflowMotion.name = "inflow_motion_cohort";
        inflowMotion.parameters.timestepSize.value = 1;
        inflowMotion.parameters.sourcePosition.sourceValues[0] = {127.9f, 32};
        inflowMotion.parameters.sourceVelocity.sourceValues[0] = {1, 0};
        result.push_back(inflowMotion);
        auto inflowPrecision = inflowUnlimited;
        inflowPrecision.name = "inflow_double_budget_cohort";
        inflowPrecision.parameters.externalEnergy.value = 16777216;
        inflowPrecision.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0.25f);
        result.push_back(inflowPrecision);
        auto transformation = makeCase("transformation_free_cohort");
        transformation.deterministic = false;
        transformation.worldSize = {512, 512};
        transformation.parameters.particleTransformationAllowed.value = true;
        transformation.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e9f);
        transformation.parameters.friction.baseValue = 0.02f;
        transformation.snapshotSteps = {0, 1, 2, 5};
        for (int i = 0; i < 4096; ++i)
        {
            transformation.content._energies.push_back(EnergyDesc().id(std::uint64_t(1001 + i))
                .pos({4.0f + float(i % 64) * 8, 4.0f + float(i / 64) * 8}).vel({0.2f, 0.1f}).energy(100).color(i % MAX_COLORS));
        }
        result.push_back(transformation);
        auto transformationColor = transformation;
        transformationColor.name = "transformation_color_cohort";
        for (int color = 1; color < MAX_COLORS; color += 2)
        {
            transformationColor.parameters.normalCellEnergy.value[color] = 101;
        }
        result.push_back(transformationColor);
        auto transformationDisabled = transformation;
        transformationDisabled.name = "transformation_disabled_cohort";
        transformationDisabled.parameters.particleTransformationAllowed.value = false;
        result.push_back(transformationDisabled);
        auto transformationPeriodic = transformation;
        transformationPeriodic.name = "transformation_periodic_single";
        transformationPeriodic.worldSize = {128, 128};
        transformationPeriodic.content._energies = {EnergyDesc().id(1).pos({127.99f, 0.01f}).vel({0.4f, -0.2f}).energy(100).color(3)};
        result.push_back(transformationPeriodic);
        auto transformationBelow = transformationPeriodic;
        transformationBelow.name = "transformation_below_single";
        transformationBelow.content._energies.at(0)._energy = std::nextafter(100.0f, 0.0f);
        result.push_back(transformationBelow);
        auto transformationGraph = transformationPeriodic;
        transformationGraph.name = "transformation_existing_graph";
        transformationGraph.content = pair(20, 21, true, false);
        transformationGraph.content._energies = {EnergyDesc().id(100).pos({100, 100}).vel({0.2f, 0.1f}).energy(100).color(3)};
        transformationGraph.parameters.rigidity.baseValue = 0.5f;
        result.push_back(transformationGraph);
        auto aging = makeCase("aging_base_rules");
        aging.parameters.colorTransitionRulesToggle.value = true;
        aging.parameters.colorTransitionRules.baseValue[0] = {2, 1};
        aging.parameters.colorTransitionRules.baseValue[1] = {1, 2};
        aging.parameters.colorTransitionRules.baseValue[2] = {0, 2};
        aging.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
        aging.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(0);
        aging.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
        aging.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        aging.content._objects = {ObjectDesc().id(1).pos({20, 40}).type(FreeCellDesc().energy(1000).age(0))};
        aging.snapshotSteps = {0, 1, 2, 3, 4, 5, 6};
        result.push_back(aging);
        auto agingDisabled = aging;
        agingDisabled.name = "aging_disabled";
        agingDisabled.parameters.colorTransitionRulesToggle.value = false;
        result.push_back(agingDisabled);
        auto agingTypes = aging;
        agingTypes.name = "aging_object_types";
        agingTypes.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).isStatic(true).type(CellDesc().usableEnergy(1000).age(2)),
            ObjectDesc().id(2).pos({30, 40}).type(CellDesc().usableEnergy(1000).age(2))});
        agingTypes.content._objects.push_back(ObjectDesc().id(3).pos({40, 40}).isStatic(true).type(FreeCellDesc().energy(1000).age(2)));
        agingTypes.content._objects.push_back(ObjectDesc().id(4).pos({50, 40}).type(FreeCellDesc().energy(1000).age(2)));
        agingTypes.content._objects.push_back(ObjectDesc().id(5).pos({60, 40}).type(SolidDesc().energy(1000)));
        agingTypes.content._objects.push_back(ObjectDesc().id(6).pos({70, 40}).type(FluidDesc().energy(1000)));
        result.push_back(agingTypes);
        auto agingLayers = aging;
        agingLayers.name = "aging_first_layer";
        agingLayers.content._objects.at(0).getFreeCellRef()._age = 2;
        agingLayers.parameters.numLayers = 2;
        for (int i = 0; i < 2; ++i)
        {
            agingLayers.parameters.layerPosition.layerValues[i] = {20, 40};
            agingLayers.parameters.layerCoreRadius.layerValues[i] = 5;
            agingLayers.parameters.layerOpacity.layerValues[i] = 1;
            agingLayers.parameters.colorTransitionRules.layerValues[i].enabled = true;
            agingLayers.parameters.colorTransitionRules.layerValues[i].value[0] = {1, 2 + i};
        }
        result.push_back(agingLayers);
        auto agingBlocked = agingLayers;
        agingBlocked.name = "aging_disabled_layer_rule";
        agingBlocked.parameters.colorTransitionRules.layerValues[0].value[0].duration = 0;
        result.push_back(agingBlocked);
        auto agingPartial = agingLayers;
        agingPartial.name = "aging_partial_layer";
        agingPartial.parameters.layerOpacity.layerValues[0] = 0.5f;
        result.push_back(agingPartial);
        auto agingPeriodic = agingLayers;
        agingPeriodic.name = "aging_rect_periodic";
        agingPeriodic.parameters.numLayers = 1;
        agingPeriodic.parameters.layerShape.layerValues[0] = LayerShapeType_Rectangular;
        agingPeriodic.parameters.layerPosition.layerValues[0] = {127.9f, 40};
        agingPeriodic.parameters.layerCoreRect.layerValues[0] = {2, 2};
        agingPeriodic.content._objects.at(0)._pos = {0.1f, 40};
        result.push_back(agingPeriodic);
        auto agingLayerMotion = agingLayers;
        agingLayerMotion.name = "aging_moving_layer";
        agingLayerMotion.parameters.timestepSize.value = 1;
        agingLayerMotion.parameters.numLayers = 1;
        agingLayerMotion.parameters.colorTransitionRules.baseValue[0].duration = 0;
        agingLayerMotion.parameters.layerPosition.layerValues[0] = {40, 40};
        agingLayerMotion.parameters.layerVelocity.layerValues[0] = {4, 0};
        agingLayerMotion.parameters.layerCoreRadius.layerValues[0] = 1;
        agingLayerMotion.content._objects.at(0)._pos = {44, 40};
        result.push_back(agingLayerMotion);
        auto agingObjectMotion = agingLayerMotion;
        agingObjectMotion.name = "aging_moving_object";
        agingObjectMotion.parameters.layerPosition.layerValues[0] = {44, 40};
        agingObjectMotion.parameters.layerVelocity.layerValues[0] = {0, 0};
        agingObjectMotion.content._objects.at(0)._pos = {40, 40};
        agingObjectMotion.content._objects.at(0)._vel = {4, 0};
        result.push_back(agingObjectMotion);
        auto agingUnsigned = aging;
        agingUnsigned.name = "aging_unsigned_boundaries";
        agingUnsigned.parameters.colorTransitionRules.baseValue[0] = {0x7fffffff, 1};
        agingUnsigned.parameters.colorTransitionRules.baseValue[1].duration = 0;
        agingUnsigned.content._objects = {
            ObjectDesc().id(1).pos({20, 40}).type(FreeCellDesc().energy(1000).age(0x7ffffffe)),
            ObjectDesc().id(2).pos({30, 40}).color(3).type(FreeCellDesc().energy(1000).age(-1))};
        result.push_back(agingUnsigned);
        auto agingSameColor = aging;
        agingSameColor.name = "aging_same_color_reset";
        agingSameColor.parameters.colorTransitionRules.baseValue[0] = {1, 0};
        result.push_back(agingSameColor);
        auto agingNonpositive = aging;
        agingNonpositive.name = "aging_nonpositive_duration";
        agingNonpositive.parameters.colorTransitionRules.baseValue[0].duration = 0;
        agingNonpositive.parameters.colorTransitionRules.baseValue[1].duration = -1;
        agingNonpositive.content._objects = {
            ObjectDesc().id(1).pos({20, 40}).type(FreeCellDesc().energy(1000).age(5)),
            ObjectDesc().id(2).pos({30, 40}).color(1).type(FreeCellDesc().energy(1000).age(5))};
        result.push_back(agingNonpositive);
        auto biology = makeCase("biology_activation_pair");
        biology.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
        biology.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        biology.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
        biology.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(0);
        biology.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().cellState(CellState_UnderConstruction).activationTime(3).usableEnergy(1000)),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().cellState(CellState_BeingActivated).activationTime(2).usableEnergy(1000))});
        biology.content.addConnection(1, 2);
        biology.snapshotSteps = {0, 1, 2, 3};
        result.push_back(biology);
        auto biologyFirst = biology;
        biologyFirst.name = "biology_first_neighbor";
        biologyFirst.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().cellState(CellState_UnderConstruction).usableEnergy(1000)),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().usableEnergy(1000)),
            ObjectDesc().id(3).pos({20, 41}).stiffness(0).type(CellDesc().cellState(CellState_BeingActivated).usableEnergy(1000))});
        biologyFirst.content.addConnection(1, 2);
        biologyFirst.content.addConnection(1, 3);
        result.push_back(biologyFirst);
        auto biologyStatic = biology;
        biologyStatic.name = "biology_static_states";
        biologyStatic.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).isStatic(true).type(CellDesc().cellState(CellState_UnderConstruction).lastUpdate(255).activationTime(7).usableEnergy(1000)),
            ObjectDesc().id(2).pos({30, 40}).isStatic(true).type(CellDesc().cellState(CellState_InstantDying).usableEnergy(1000)),
            ObjectDesc().id(3).pos({40, 40}).isStatic(true).type(CellDesc().cellState(CellState_Dying).usableEnergy(1000))});
        result.push_back(biologyStatic);
        auto biologyStale = biology;
        biologyStale.name = "biology_stale_timeout";
        biologyStale.initialTimestep = 2;
        biologyStale.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().lastUpdate(199).usableEnergy(1000))});
        result.push_back(biologyStale);
        auto biologyAbandoned = biology;
        biologyAbandoned.name = "biology_abandoned_head";
        biologyAbandoned.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0)
            .type(CellDesc().headCell(true).cellState(CellState_UnderConstruction).usableEnergy(1000))}, CreatureDesc(), GenomeDesc().frontAngle(35));
        biologyAbandoned.snapshotSteps = {0, 1, 2, 100, 101, 102};
        result.push_back(biologyAbandoned);
        auto biologyChain = biology;
        biologyChain.name = "biology_activation_chain";
        biologyChain.worldSize = {512, 128};
        std::vector<ObjectDesc> chain;
        for (int i = 0; i < 150; ++i)
        {
            chain.push_back(ObjectDesc().id(std::uint64_t(i + 1)).pos({20 + float(i) * 2, 40}).stiffness(0)
                .type(CellDesc().headCell(i == 0).cellState(i == 149 ? CellState_BeingActivated : CellState_UnderConstruction).usableEnergy(1000)));
        }
        biologyChain.content = ContentDesc().addCreature(chain, CreatureDesc(), GenomeDesc().frontAngle(35));
        for (int i = 148; i >= 0; --i)
        {
            biologyChain.content.addConnection(std::uint64_t(i + 1), std::uint64_t(i + 2));
        }
        biologyChain.snapshotSteps = {0, 1, 2, 100, 102, 150, 202};
        result.push_back(biologyChain);
        auto biologyAngles = biology;
        biologyAngles.name = "biology_head_angles";
        biologyAngles.initialTimestep = 2;
        biologyAngles.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true).headUpdateId(5).frontAngle(30).usableEnergy(1000))
                .connections({ConnectionDesc().objectId(2).distance(1).angleFromPrevious(270), ConnectionDesc().objectId(3).distance(1).angleFromPrevious(90)}),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().usableEnergy(1000))
                .connections({ConnectionDesc().objectId(4).distance(1).angleFromPrevious(240), ConnectionDesc().objectId(1).distance(1).angleFromPrevious(120)}),
            ObjectDesc().id(3).pos({20, 41}).stiffness(0).type(CellDesc().usableEnergy(1000)).connections({ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
            ObjectDesc().id(4).pos({22, 40}).stiffness(0).type(CellDesc().usableEnergy(1000)).connections({ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)})},
            CreatureDesc().headUpdateId(6), GenomeDesc().frontAngle(70));
        biologyAngles.snapshotSteps = {0, 1, 2, 5};
        result.push_back(biologyAngles);
        auto muscleState = biology;
        muscleState.name = "muscle_state_roundtrip";
        muscleState.initialTimestep = 2;
        muscleState.content = ContentDesc();
        std::vector<MuscleModeDesc> muscleModes{
            AutoBendingDesc().maxAngleDeviation(0.3f).forwardBackwardRatio(0.4f).initialAngle(135).forward(false),
            ManualBendingDesc().maxAngleDeviation(0.4f).forwardBackwardRatio(0.6f).initialAngle(155).lastAngleDelta(-0.3f),
            AngleBendingDesc().maxAngleDeviation(0.5f).attractionRepulsionRatio(0.7f).initialAngle(175),
            AutoCrawlingDesc().maxDistanceDeviation(0.6f).forwardBackwardRatio(0.2f).initialDistance(1.25f).lastActualDistance(1.3f).forward(false),
            ManualCrawlingDesc().maxDistanceDeviation(0.7f).forwardBackwardRatio(0.3f).initialDistance(1.75f).lastActualDistance(1.8f).lastDistanceDelta(-0.02f),
            DirectMovementDesc(), AutoBendingDesc(), ManualBendingDesc(), AngleBendingDesc(), AutoCrawlingDesc(), ManualCrawlingDesc(), DirectMovementDesc()};
        for (std::size_t i = 0; i < muscleModes.size(); ++i)
        {
            muscleState.content.addCreature({ObjectDesc().id(i + 1).pos({20 + float(i) * 4, 40}).stiffness(0).isStatic(i % 2 != 0)
                .type(CellDesc().activationTime(1000).usableEnergy(1000).cellType(
                    MuscleDesc().mode(muscleModes.at(i)).lastMovementX(0.1f * float(i)).lastMovementY(-0.2f * float(i))))});
        }
        muscleState.snapshotSteps = {0, 1, 7};
        result.push_back(muscleState);
        for (int mode = 0; mode < 4; ++mode)
        {
            for (bool reverse : {false, true})
            {
                auto fixture = biology;
                fixture.name = "muscle_head_reference_" + std::to_string(mode) + (reverse ? "_complement" : "_original");
                fixture.initialTimestep = 2;
                MuscleModeDesc bending = mode == 0 ? MuscleModeDesc(AutoBendingDesc().initialAngle(120))
                    : mode == 1 ? MuscleModeDesc(ManualBendingDesc().initialAngle(120))
                    : mode == 2 ? MuscleModeDesc(AngleBendingDesc().initialAngle(120)) : MuscleModeDesc(AutoBendingDesc());
                fixture.content = ContentDesc().addCreature({
                    ObjectDesc().id(1).pos({20, 40}).stiffness(0)
                        .type(CellDesc().headCell(!reverse).headUpdateId(reverse ? 0 : 5).frontAngle(30).usableEnergy(1000))
                        .connections({ConnectionDesc().objectId(2).distance(1).angleFromPrevious(80),
                            ConnectionDesc().objectId(3).distance(1).angleFromPrevious(280)}),
                    ObjectDesc().id(2).pos({21, 40}).stiffness(0)
                        .type(CellDesc().activationTime(1000).usableEnergy(1000).cellType(MuscleDesc().mode(bending)))
                        .connections({ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)}),
                    ObjectDesc().id(3).pos({20, 41}).stiffness(0)
                        .type(CellDesc().headCell(reverse).headUpdateId(reverse ? 5 : 0).frontAngle(30).usableEnergy(1000))
                        .connections({ConnectionDesc().objectId(1).distance(1).angleFromPrevious(360)})},
                    CreatureDesc().headUpdateId(6), GenomeDesc().frontAngle(30));
                fixture.snapshotSteps = {0, 1, 2, 5};
                result.push_back(fixture);
            }
        }

        auto biologyBoundary = biologyAngles;
        biologyBoundary.name = "biology_creature_boundary";
        auto other = biologyBoundary.content._objects.at(2);
        biologyBoundary.content._objects.erase(biologyBoundary.content._objects.begin() + 2);
        biologyBoundary.content.addCreature({other}, CreatureDesc().headUpdateId(6), GenomeDesc().frontAngle(-70));
        result.push_back(biologyBoundary);
        auto biologyConstructor = biology;
        biologyConstructor.name = "biology_constructor_confirmation";
        biologyConstructor.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0)
            .type(CellDesc().headCell(true).activationTime(10000).usableEnergy(1000)
                .constructor(ConstructorDesc().autoTriggerInterval(std::nullopt).lastConstructedCellId(2)))}, CreatureDesc(), GenomeDesc());
        biologyConstructor.content.addCreature({ObjectDesc().id(2).pos({21, 40}).stiffness(0)
            .type(CellDesc().headCell(true).cellState(CellState_UnderConstruction).usableEnergy(1000))}, CreatureDesc(), GenomeDesc().frontAngle(70));
        biologyConstructor.content.addConnection(1, 2);
        biologyConstructor.snapshotSteps = {0, 2, 101, 102, 202};
        result.push_back(biologyConstructor);
        auto biologyDisconnected = biologyConstructor;
        biologyDisconnected.name = "biology_disconnected_constructor";
        for (auto& object : biologyDisconnected.content._objects)
        {
            object._connections.clear();
        }
        result.push_back(biologyDisconnected);
        auto biologyCross = biology;
        biologyCross.name = "biology_activation_across_creatures";
        biologyCross.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0)
            .type(CellDesc().cellState(CellState_UnderConstruction).usableEnergy(1000))});
        biologyCross.content.addCreature({ObjectDesc().id(2).pos({21, 40}).stiffness(0)
            .type(CellDesc().cellState(CellState_BeingActivated).usableEnergy(1000))});
        biologyCross.content.addConnection(1, 2);
        result.push_back(biologyCross);
        auto biologyCounter = biology;
        biologyCounter.name = "biology_per_creature_clock";
        std::vector<ObjectDesc> heads;
        for (int i = 0; i < 256; ++i)
        {
            heads.push_back(ObjectDesc().id(std::uint64_t(i + 1)).pos({4 + float(i % 16) * 4, 4 + float(i / 16) * 4}).isStatic(true)
                .type(CellDesc().headCell(true).activationTime(10).usableEnergy(1000)));
        }
        biologyCounter.content = ContentDesc().addCreature(heads, CreatureDesc(), GenomeDesc().frontAngle(-25));
        biologyCounter.snapshotSteps = {0, 1, 2, 101, 102};
        result.push_back(biologyCounter);
        auto flow = makeCase("cell_energy_usable");
        flow.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
        flow.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        flow.parameters.maxRawEnergyConversion.value = ColorVector<float>::uniform(0);
        flow.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true).usableEnergy(200)),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().headCell(true).usableEnergy(0))});
        flow.content.addConnection(1, 2);
        flow.snapshotSteps = {0, 1, 3, 50, 101};
        result.push_back(flow);
        auto minimumFlow = flow;
        minimumFlow.name = "cell_energy_minimum";
        minimumFlow.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(50);
        for (auto& object : minimumFlow.content._objects)
        {
            object._isStatic = true;
        }
        minimumFlow.content._objects.at(0).getCellRef()._usableEnergy = 50;
        minimumFlow.snapshotSteps = {0, 1, 3};
        result.push_back(minimumFlow);
        auto priorityFlow = flow;
        priorityFlow.name = "cell_energy_constructor_priority";
        priorityFlow.content._genomes.at(0)._genes = {GeneDesc().nodes({NodeDesc()})};
        priorityFlow.content._objects.at(1).getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt);
        priorityFlow.content._objects.at(1).getCellRef()._usableEnergy = 400;
        priorityFlow.snapshotSteps = {0, 1, 3, 10};
        result.push_back(priorityFlow);
        auto finishedFlow = priorityFlow;
        finishedFlow.name = "cell_energy_finished_constructor";
        finishedFlow.content._genomes.at(0)._genes.clear();
        result.push_back(finishedFlow);
        auto layerFlow = minimumFlow;
        layerFlow.name = "cell_energy_minimum_layers";
        layerFlow.content._objects.at(0).getCellRef()._usableEnergy = 60;
        layerFlow.parameters.numLayers = 2;
        for (int i = 0; i < 2; ++i)
        {
            layerFlow.parameters.layerPosition.layerValues[i] = {20, 40};
            layerFlow.parameters.layerCoreRadius.layerValues[i] = 10;
            layerFlow.parameters.layerFadeoutRadius.layerValues[i] = 0;
            layerFlow.parameters.layerOpacity.layerValues[i] = i == 0 ? 1.0f : 0.5f;
            layerFlow.parameters.minCellEnergy.layerValues[i].enabled = true;
            layerFlow.parameters.minCellEnergy.layerValues[i].value = ColorVector<float>::uniform(i == 0 ? 100.0f : 20.0f);
        }
        result.push_back(layerFlow);
        auto rawFlow = flow;
        rawFlow.name = "cell_energy_raw_to_digestor";
        rawFlow.content._objects.at(0).getCellRef()._rawEnergy = 60;
        rawFlow.content._objects.at(0).getCellRef()._usableEnergy = 100;
        rawFlow.content._objects.at(1).getCellRef()._usableEnergy = 100;
        rawFlow.content._objects.at(1).getCellRef()._cellType = DigestorDesc().rawEnergyConductivity(0.5f);
        rawFlow.snapshotSteps = {0, 1, 3, 10};
        result.push_back(rawFlow);
        auto digestorFlow = rawFlow;
        digestorFlow.name = "cell_energy_digestor_pair";
        digestorFlow.content._objects.at(0).getCellRef()._cellType = DigestorDesc().rawEnergyConductivity(0.75f);
        digestorFlow.content._objects.at(1).getCellRef()._cellType = DigestorDesc().rawEnergyConductivity(0.25f);
        digestorFlow.snapshotSteps = {0, 1, 3};
        result.push_back(digestorFlow);
        auto cutoffFlow = rawFlow;
        cutoffFlow.name = "cell_energy_raw_cutoff";
        cutoffFlow.content._objects.at(1).getCellRef()._rawEnergy = 99.5f;
        cutoffFlow.snapshotSteps = {0, 1, 3};
        result.push_back(cutoffFlow);
        auto bondFlow = priorityFlow;
        bondFlow.name = "cell_energy_constructor_broken_bond";
        bondFlow.parameters.maxBindingDistance.value = ColorVector<float>::uniform(2);
        bondFlow.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true).usableEnergy(400)
                .constructor(ConstructorDesc().autoTriggerInterval(std::nullopt).lastConstructedCellId(2))),
            ObjectDesc().id(2).pos({30, 40}).stiffness(0).type(CellDesc().headCell(true).usableEnergy(200)),
            ObjectDesc().id(3).pos({21, 40}).stiffness(0).type(CellDesc().headCell(true).usableEnergy(200))},
            CreatureDesc(), GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
        bondFlow.content.addConnection(1, 2);
        bondFlow.content.addConnection(1, 3);
        bondFlow.snapshotSteps = {0, 1, 2, 3};
        result.push_back(bondFlow);
        auto flowCohort = flow;
        flowCohort.name = "cell_energy_flow_cohort";
        flowCohort.deterministic = false;
        flowCohort.worldSize = {2048, 128};
        flowCohort.parameters.maxBindingDistance.value = ColorVector<float>::uniform(1000000);
        std::vector<ObjectDesc> flowCells;
        for (int i = 0; i < 1025; ++i)
        {
            flowCells.push_back(ObjectDesc().id(i + 1).pos({20.0f + float(i), 40}).stiffness(0)
                .type(CellDesc().headCell(true).usableEnergy(i % 2 == 0 ? 200.0f : 0.0f)));
        }
        flowCohort.content = ContentDesc().addCreature(flowCells);
        for (int i = 0; i < 1025; ++i)
        {
            flowCohort.content.addConnection(i + 1, (i + 1) % 1025 + 1);
        }
        flowCohort.snapshotSteps = {0, 1, 20, 100};
        result.push_back(flowCohort);
        auto neuralPair = flow;
        neuralPair.name = "neural_identity_pair";
        neuralPair.content._objects.at(0).getCellRef()._usableEnergy = 100;
        neuralPair.content._objects.at(1).getCellRef()._usableEnergy = 100;
        for (int channel = 0; channel < STANDARD_NEURONS_PER_CELL; ++channel)
        {
            neuralPair.content._objects.at(0).getCellRef()._neuralActivity._signals.at(channel) = float(channel) * 0.1f;
            neuralPair.content._objects.at(1).getCellRef()._neuralActivity._signals.at(channel) = -float(channel + 1) * 0.1f;
        }
        neuralPair.snapshotSteps = {0, 1, 5, 6, 7, 13};
        result.push_back(neuralPair);
        auto weightedNeural = neuralPair;
        weightedNeural.name = "neural_weighted_matrix";
        weightedNeural.content.addCreature({ObjectDesc().id(3).pos({20, 41}).stiffness(0)
            .type(CellDesc().headCell(true).neuralActivity({0.3f, -0.2f, 0.1f, 0.6f, -0.4f, 0.2f, -0.1f, 0.5f}))});
        weightedNeural.content.addConnection(1, 3);
        auto& weightedNetwork = weightedNeural.content._objects.at(0).getCellRef()._neuralNetwork;
        weightedNetwork._connectionWeights.at(0) = 0.5f;
        weightedNetwork._connectionWeights.at(1) = -1;
        weightedNetwork.weight(0, 1, 1.5f).weight(1, 0, -0.75f).weight(2, 8, 0.5f).bias(0, -0.125f);
        weightedNeural.snapshotSteps = {0, 1, 7};
        result.push_back(weightedNeural);
        auto activations = flow;
        activations.name = "neural_activation_functions";
        std::vector<ObjectDesc> activationCells;
        for (int function = 0; function < ActivationFunction_Count; ++function)
        {
            NeuralNetDesc network;
            auto values = std::vector<float>{-2.5f, -1, -0.0001f, 0, 0.00005f, 0.0001f, 0.75f, 2.5f};
            for (int row = 0; row < STANDARD_NEURONS_PER_CELL; ++row)
            {
                network._biases.at(row) = values.at(row);
                network._activationFunctions.at(row) = ActivationFunction(function);
            }
            activationCells.push_back(ObjectDesc().id(function + 1).pos({20.0f + 3 * float(function), 40}).isStatic(true)
                .type(CellDesc().headCell(true).neuralNetwork(network)));
        }
        activations.content = ContentDesc().addCreature(activationCells);
        activations.snapshotSteps = {0, 1, 7};
        result.push_back(activations);
        for (int variant = 0; variant < 3; ++variant)
        {
            auto memory = neuralPair;
            memory.name = variant == 0 ? "neural_memory_gate_closed" : variant == 1 ? "neural_memory_gate_open" : "neural_memory_gate_negative";
            auto& first = memory.content._objects.at(0).getCellRef();
            auto& second = memory.content._objects.at(1).getCellRef();
            second._neuralActivity._signals.at(0) = variant == 0 ? 0.1f : variant == 1 ? 0.10001f : -0.5f;
            for (int row = 0; row < MEMORY_NEURONS_PER_CELL; ++row)
            {
                first._neuralActivity._memory.at(row) = float(row) + 0.5f;
                first._neuralNetwork.weight(row + STANDARD_NEURONS_PER_CELL, 0, 3.96875f).bias(row + STANDARD_NEURONS_PER_CELL, 0.25f);
            }
            memory.snapshotSteps = {0, 1, 7};
            result.push_back(memory);
        }
        auto telemetry = flow;
        telemetry.name = "neural_telemetry_and_digestor_order";
        NeuralNetDesc telemetryNetwork;
        std::fill(telemetryNetwork._weights.begin(), telemetryNetwork._weights.end(), NeuralNetWeight(0));
        for (int row = 0; row < TELEMETRY_INPUTS_PER_CELL; ++row)
        {
            telemetryNetwork.weight(row, NEURAL_NET_OUTPUTS + row, 1);
        }
        telemetry.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).vel({0.03f, 0.04f}).stiffness(0).color(3)
            .type(CellDesc().headCell(true).usableEnergy(125).rawEnergy(10).age(50000).cellType(DigestorDesc().rawEnergyConductivity(0.5f))
                .neuralNetwork(telemetryNetwork).event(CellEvent_Attacked).eventCounter(2).eventPos({127.8f, 0.1f}))});
        telemetry.parameters.friction.baseValue = 0.5f;
        telemetry.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
        telemetry.parameters.normalCellEnergy.value[3] = 50;
        telemetry.parameters.maxRawEnergyConversion.value[3] = 0.2f;
        telemetry.snapshotSteps = {0, 1, 6, 7, 13};
        result.push_back(telemetry);
        auto eligibility = neuralPair;
        eligibility.name = "neural_construction_and_activation";
        eligibility.content._objects.at(0).getCellRef()._activationTime = 20;
        eligibility.content._objects.at(1).getCellRef()._cellState = CellState_UnderConstruction;
        eligibility.content._objects.at(1).getCellRef()._headCell = false;
        result.push_back(eligibility);
        auto nonCellNeural = flow;
        nonCellNeural.name = "neural_non_cell_neighbors";
        nonCellNeural.content = ContentDesc().addCreature({ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true))});
        nonCellNeural.content.addCreature({ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().headCell(true).neuralActivity({0.75f, 0, 0, 0, 0, 0, 0, 0}))});
        nonCellNeural.content._objects.push_back(ObjectDesc().id(3).pos({20, 41}).stiffness(0).type(SolidDesc()));
        nonCellNeural.content._objects.push_back(ObjectDesc().id(4).pos({19, 40}).stiffness(0).type(FreeCellDesc()));
        for (int id = 2; id <= 4; ++id)
        {
            nonCellNeural.content.addConnection(1, id);
        }
        nonCellNeural.content._objects.at(0).getCellRef()._neuralNetwork._connectionWeights = {1, 1, 1, 1, 1, 1};
        nonCellNeural.snapshotSteps = {0, 1, 7};
        result.push_back(nonCellNeural);
        auto neuralBond = bondFlow;
        neuralBond.name = "neural_broken_bond_slots";
        neuralBond.content._objects.at(0).getCellRef()._constructor.reset();
        for (int i = 0; i < 3; ++i)
        {
            neuralBond.content._objects.at(i).getCellRef()._usableEnergy = 100;
        }
        neuralBond.content._objects.at(1).getCellRef()._neuralNetwork.bias(0, 0.4f);
        neuralBond.content._objects.at(2).getCellRef()._neuralNetwork.bias(0, 0.3f);
        neuralBond.snapshotSteps = {0, 1, 6, 7, 13};
        result.push_back(neuralBond);
        auto events = flow;
        events.name = "neural_event_lifetime";
        events.content._objects.at(0).getCellRef()._usableEnergy = 100;
        events.content._objects.at(1).getCellRef()._usableEnergy = 100;
        events.content._objects.at(0).getCellRef().event(CellEvent_Attacked).eventCounter(2).eventPos({127.8f, 0.1f});
        events.content._objects.at(0)._vel = {1, -1};
        events.content._objects.at(1).getCellRef().event(CellEvent_Attacking).eventCounter(1).eventPos({25, 25});
        events.snapshotSteps = {0, 1, 6, 7, 13};
        result.push_back(events);
        auto digestors = flow;
        digestors.name = "digestor_color_conversion";
        std::vector<ObjectDesc> digestorCells;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            digestorCells.push_back(ObjectDesc().id(color + 1).pos({20.0f + 3 * float(color), 40}).color(color)
                .type(CellDesc().headCell(true).rawEnergy(1).cellType(DigestorDesc().rawEnergyConductivity(float(color) / 9))));
            digestors.parameters.maxRawEnergyConversion.value[color] = 0.05f * float(color + 1);
        }
        digestors.content = ContentDesc().addCreature(digestorCells);
        digestors.snapshotSteps = {0, 1, 6, 7, 13, 25};
        result.push_back(digestors);
        auto activationDigestors = flow;
        activationDigestors.name = "digestor_activation_timing";
        activationDigestors.content = ContentDesc().addCreature({
            ObjectDesc().id(1).pos({20, 40}).type(CellDesc().cellState(CellState_UnderConstruction).rawEnergy(1).cellType(DigestorDesc())),
            ObjectDesc().id(2).pos({23, 40}).type(CellDesc().cellState(CellState_BeingActivated).activationTime(1).rawEnergy(1).cellType(DigestorDesc())),
            ObjectDesc().id(3).pos({26, 40}).type(CellDesc().headCell(true).activationTime(1).rawEnergy(1).cellType(DigestorDesc())),
            ObjectDesc().id(4).pos({29, 40}).type(CellDesc().headCell(true).activationTime(7).rawEnergy(1).cellType(DigestorDesc()))});
        activationDigestors.parameters.maxRawEnergyConversion.value = ColorVector<float>::uniform(0.1f);
        activationDigestors.snapshotSteps = {0, 1, 2, 6, 7, 13};
        result.push_back(activationDigestors);
        auto conductionDigestor = rawFlow;
        conductionDigestor.name = "digestor_conduction_before_conversion";
        conductionDigestor.parameters.maxRawEnergyConversion.value = ColorVector<float>::uniform(0.1f);
        conductionDigestor.snapshotSteps = {0, 1, 6, 7, 13};
        result.push_back(conductionDigestor);
        auto staticDigestor = activationDigestors;
        staticDigestor.name = "digestor_static_and_dying";
        staticDigestor.content._objects.at(0)._isStatic = true;
        staticDigestor.content._objects.at(1)._isStatic = true;
        staticDigestor.content._objects.at(1).getCellRef()._cellState = CellState_Ready;
        staticDigestor.content._objects.at(2).getCellRef()._cellState = CellState_Dying;
        staticDigestor.content._objects.at(2).getCellRef()._activationTime = 0;
        result.push_back(staticDigestor);
        auto neuralCohort = flow;
        neuralCohort.name = "neural_network_cohort";
        neuralCohort.worldSize = {2048, 128};
        neuralCohort.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
        std::vector<ObjectDesc> neuralCells;
        for (int i = 0; i < 1025; ++i)
        {
            NeuralNetDesc network;
            for (int row = 0; row < NEURAL_NET_OUTPUTS; ++row)
            {
                for (int column = 0; column < NEURAL_NET_INPUTS; ++column)
                {
                    network._weights.at(row * NEURAL_NET_INPUTS + column) = NeuralNetWeight::fromRawValue(std::uint8_t(i * 17 + row * 7 + column));
                }
                network._biases.at(row) = 0.037f * float(i % 7 - 3);
                network._activationFunctions.at(row) = ActivationFunction(row % ActivationFunction_Count);
            }
            neuralCells.push_back(ObjectDesc().id(i + 1).pos({20.0f + float(i), 40}).vel({0.001f * float(i % 20), 0})
                .type(CellDesc().headCell(true).usableEnergy(100.0f + float(i % 10)).age(i % 100).neuralNetwork(network)
                    .neuralActivity(NeuralActivityDesc().memory({0.3f, -0.2f, 0.1f, -0.4f}))));
        }
        neuralCohort.content = ContentDesc().addCreature(neuralCells);
        neuralCohort.snapshotSteps = {0, 1, 7};
        result.push_back(neuralCohort);
        auto signalCase = [&](std::string const& name, std::vector<ObjectDesc> const& objects)
        {
            auto fixture = flow;
            fixture.name = name;
            fixture.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
            fixture.content = ContentDesc().addCreature(objects);
            fixture.snapshotSteps = {0, 1, 6, 7, 13, 25};
            return fixture;
        };
        auto signalObject = [](int id, CellTypeDesc const& type, float action = 0.25f)
        {
            NeuralNetDesc network;
            network.bias(0, action).bias(1, 0.5f);
            return ObjectDesc().id(id).pos({20.0f + 3 * float(id), 40}).stiffness(0)
                .type(CellDesc().headCell(true).cellType(type).neuralNetwork(network));
        };
        auto storedSignals = [](int count)
        {
            std::vector<SignalEntryDesc> entries;
            for (int i = 0; i < count; ++i)
            {
                entries.push_back(SignalEntryDesc().channels({0.25f * float(i + 1), 0.5f * float(i), -0.25f, 0.125f, 0, 0, 0, 0}));
            }
            return entries;
        };
        std::vector<ObjectDesc> squareCells;
        auto periods = std::vector<int>{10, 7, 1, 0, -1, std::numeric_limits<int>::max()};
        for (int i = 0; i < int(periods.size()); ++i)
        {
            squareCells.push_back(signalObject(i + 1, GeneratorDesc().mode(SquareSignalDesc().period(periods.at(i)))
                .minValue(-0.5f).maxValue(1.5f).timeOffset(i == 1 ? -1 : 0).numPulses(i == 1 || i == 5 ? -3 : 0)));
        }
        result.push_back(signalCase("generator_square_periods", squareCells));
        std::vector<ObjectDesc> sawCells;
        for (int i = 0; i < 4; ++i)
        {
            sawCells.push_back(signalObject(i + 1, GeneratorDesc().mode(SawtoothSignalDesc().period(i == 2 ? 1 : 9 + 2 * i))
                .timeOffset(i == 3 ? -1 : 3).numPulses(i == 3 ? -3 : 0)));
        }
        result.push_back(signalCase("generator_sawtooth_offsets", sawCells));
        result.push_back(signalCase("generator_additive_clamp", {
            signalObject(1, GeneratorDesc().mode(SquareSignalDesc().period(12)).additive(true).maxValue(1.5f), 0.75f),
            signalObject(2, GeneratorDesc().mode(SawtoothSignalDesc().period(9)).additive(true), -0.5f)}));
        std::vector<ObjectDesc> waitingGenerators;
        for (int i = 0; i < 4; ++i)
        {
            auto object = signalObject(i + 1, GeneratorDesc());
            object.getCellRef()._activationTime = i == 0 ? 0 : 1;
            object.getCellRef()._cellState = i == 0 ? CellState_UnderConstruction : i == 1 ? CellState_BeingActivated : CellState_Ready;
            object.getCellRef()._headCell = i != 0;
            object._isStatic = i == 3;
            waitingGenerators.push_back(object);
        }
        result.push_back(signalCase("generator_activation_timing", waitingGenerators));
        auto generatorNetwork = signalCase("generator_network_order", {
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true).cellType(GeneratorDesc().mode(SquareSignalDesc().period(10)))
                .neuralActivity({0.4f, 0, 0, 0, 0, 0, 0, 0})),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().headCell(true).neuralActivity({0.6f, 0, 0, 0, 0, 0, 0, 0}))});
        generatorNetwork.content.addConnection(1, 2);
        result.push_back(generatorNetwork);
        result.push_back(signalCase("memory_integrator_initialize", {
            signalObject(1, MemoryDesc().mode(SignalIntegratorDesc())),
            signalObject(2, MemoryDesc().mode(SignalIntegratorDesc()).signalEntries(storedSignals(2)))}));
        std::vector<ObjectDesc> integrators;
        for (int i = 0; i < 3; ++i)
        {
            auto weight = i == 0 ? 0.0f : i == 1 ? 0.25f : 1.0f;
            integrators.push_back(signalObject(i + 1, MemoryDesc().mode(SignalIntegratorDesc().newSignalWeight(weight))
                .signalEntries(storedSignals(1)).channelBitMask(2)));
        }
        result.push_back(signalCase("memory_integrator_weighted_masks", integrators));
        auto coldDelay = signalCase("memory_delay_initialize", {
            signalObject(1, MemoryDesc().mode(SignalDelayDesc().delay(2))),
            signalObject(2, MemoryDesc().mode(SignalDelayDesc().delay(32)))});
        coldDelay.snapshotSteps = {0, 1, 7, 13, 25, 187, 193, 199};
        result.push_back(coldDelay);
        result.push_back(signalCase("memory_delay_warm_ring", {
            signalObject(1, MemoryDesc().mode(SignalDelayDesc().delay(2).numSignalEntriesInitialized(2).ringBufferIndex(1))
                .signalEntries(storedSignals(2)).channelBitMask(3))}));
        result.push_back(signalCase("memory_delay_disabled", {
            signalObject(1, MemoryDesc().mode(SignalDelayDesc().delay(0).ringBufferIndex(1)).signalEntries(storedSignals(2)))}));
        result.push_back(signalCase("memory_recorder_record", {
            signalObject(1, MemoryDesc().mode(SignalRecorderDesc().readOnly(false)).signalEntries(storedSignals(2)), 0.1f),
            signalObject(2, MemoryDesc().mode(SignalRecorderDesc().readOnly(false)).signalEntries(storedSignals(2)), 0.10001f),
            signalObject(3, MemoryDesc().mode(SignalRecorderDesc().readOnly(false)).signalEntries(storedSignals(2)), -0.1f)}));
        result.push_back(signalCase("memory_recorder_playback", {
            signalObject(1, MemoryDesc().mode(SignalRecorderDesc().readOnly(true).numWrittenSignalEntries(2)).signalEntries(storedSignals(2)).channelBitMask(2), 0.5f),
            signalObject(2, MemoryDesc().mode(SignalRecorderDesc().readOnly(false).numWrittenSignalEntries(2)).signalEntries(storedSignals(2)).channelBitMask(2), -0.5f)}));
        result.push_back(signalCase("memory_recorder_counter_correction", {
            signalObject(1, MemoryDesc().mode(SignalRecorderDesc().readOnly(false).state(SignalRecorderState_Recording)
                .numWrittenSignalEntries(255).numReadSignalEntries(255)).signalEntries(storedSignals(2))),
            signalObject(2, MemoryDesc().mode(SignalRecorderDesc().state(SignalRecorderState_Reading)
                .numWrittenSignalEntries(255).numReadSignalEntries(255)).signalEntries(storedSignals(2))),
            signalObject(3, MemoryDesc().mode(SignalRecorderDesc().state(SignalRecorderState_Recording)
                .numWrittenSignalEntries(255).numReadSignalEntries(255)))}));
        result.push_back(signalCase("memory_storage_read", {
            signalObject(1, MemoryDesc().mode(SignalStorageDesc().readOnly(false)).signalEntries(storedSignals(3)).channelBitMask(2), 0.25f),
            signalObject(2, MemoryDesc().mode(SignalStorageDesc().readOnly(true)).signalEntries(storedSignals(3)).channelBitMask(2), -0.25f),
            signalObject(3, MemoryDesc().mode(SignalStorageDesc().readOnly(false)).signalEntries(storedSignals(3)).channelBitMask(2), 2),
            signalObject(4, MemoryDesc().mode(SignalStorageDesc().readOnly(true)).signalEntries(storedSignals(3)).channelBitMask(2), -2)}));
        result.push_back(signalCase("memory_storage_write", {
            signalObject(1, MemoryDesc().mode(SignalStorageDesc().readOnly(false)).signalEntries(storedSignals(3)).channelBitMask(2), -0.25f),
            signalObject(2, MemoryDesc().mode(SignalStorageDesc().readOnly(false)).signalEntries(storedSignals(3)).channelBitMask(2), -2)}));
        auto signalChain = signalCase("signal_generator_delay_chain", {
            ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(CellDesc().headCell(true).cellType(GeneratorDesc().mode(SquareSignalDesc().period(10)))),
            ObjectDesc().id(2).pos({21, 40}).stiffness(0).type(CellDesc().headCell(true).cellType(MemoryDesc().mode(SignalDelayDesc().delay(2)))),
            ObjectDesc().id(3).pos({22, 40}).stiffness(0).type(CellDesc().headCell(true))});
        signalChain.content.addConnection(1, 2);
        signalChain.content.addConnection(2, 3);
        result.push_back(signalChain);
        std::vector<ObjectDesc> signalCohortCells;
        for (int i = 0; i < 1025; ++i)
        {
            CellTypeDesc type;
            if (i % 3 == 0)
            {
                type = GeneratorDesc().mode(i % 2 == 0 ? GeneratorModeDesc(SquareSignalDesc().period(i % 15 + 1))
                                                       : GeneratorModeDesc(SawtoothSignalDesc().period(i % 15 + 1))).numPulses(i % 31);
            }
            else
            {
                MemoryModeDesc mode;
                switch (i % 4)
                {
                case 0: mode = SignalDelayDesc().delay(2); break;
                case 1: mode = SignalRecorderDesc().readOnly(i % 2 == 0).numWrittenSignalEntries(2); break;
                case 2: mode = SignalStorageDesc().readOnly(i % 2 == 0); break;
                case 3: mode = SignalIntegratorDesc().newSignalWeight(0.25f); break;
                }
                type = MemoryDesc().mode(mode).signalEntries(storedSignals(2)).channelBitMask(0xfff5);
            }
            auto object = signalObject(i + 1, type, float(i % 11) * 0.0625f - 0.3f);
            object._pos = {20.0f + float(i), 40};
            signalCohortCells.push_back(object);
        }
        auto signalCohort = signalCase("signal_cell_cohort", signalCohortCells);
        signalCohort.worldSize = {2048, 128};
        signalCohort.snapshotSteps = {0, 1, 7, 13};
        result.push_back(signalCohort);
        auto networkActor = [](int id, RealVector2D position, CellTypeDesc const& type, std::vector<float> const& values)
        {
            NeuralNetDesc network;
            std::fill(network._weights.begin(), network._weights.end(), NeuralNetWeight(0));
            for (int channel = 0; channel < STANDARD_NEURONS_PER_CELL; ++channel)
            {
                network._biases.at(channel) = values.at(channel);
            }
            return ObjectDesc().id(id).pos(position).stiffness(0).type(CellDesc().frontAngle(0).cellType(type)
                .neuralNetwork(network).neuralActivity(NeuralActivityDesc().signals(values)));
        };
        auto communicationCase = [&](std::string const& name)
        {
            auto fixture = flow;
            fixture.name = name;
            fixture.content.clear();
            fixture.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
            fixture.snapshotSteps = {0, 1, 7, 13};
            return fixture;
        };
        auto addActor = [](Case& fixture, ObjectDesc const& object, int lineage = 7)
        {
            fixture.content.addCreature({object}, CreatureDesc().lineageId(lineage));
        };
        auto senderType = [](int range = 10, bool oneway = false)
        {
            return CommunicatorDesc().mode(SenderDesc().range(range).oneway(oneway));
        };
        auto receiverType = [](int colors = 1023, LineageRestriction lineage = LineageRestriction_No)
        {
            return CommunicatorDesc().mode(ReceiverDesc().restrictToColors(colors).restrictToLineage(lineage));
        };
        auto payload = std::vector<float>{1, 0.5f, 0.75f, 0.5f, -0.4f, 0.2f, -0.3f, 0.6f};
        auto idle = std::vector<float>(8, 0);
        auto muscleType = [](int mode) -> MuscleModeDesc
        {
            switch (mode)
            {
            case 0: return AutoBendingDesc();
            case 1: return ManualBendingDesc();
            case 2: return AngleBendingDesc();
            case 3: return AutoCrawlingDesc();
            case 4: return ManualCrawlingDesc();
            default: return DirectMovementDesc();
            }
        };
        auto addMuscleJoint = [&](Case& fixture, int mode, float activation, float angle, float front, RealVector2D origin, float usable = 100.0f)
        {
            auto start = fixture.content._objects.size();
            auto id = int(start + 1);
            auto input = idle;
            input.at(0) = activation;
            input.at(1) = angle;
            auto muscle = networkActor(id, origin, MuscleDesc().mode(muscleType(mode)).lastMovementX(2).lastMovementY(3), input);
            auto pivotPosition = RealVector2D{std::fmod(origin.x + 1, float(fixture.worldSize.x)), origin.y};
            auto supportPosition = RealVector2D{pivotPosition.x, origin.y + 1};
            auto pivot = networkActor(id + 1, pivotPosition, BaseDesc(), idle);
            auto support = networkActor(id + 2, supportPosition, BaseDesc(), idle);
            muscle.getCellRef()._frontAngle = front == VALUE_NOT_SET_FLOAT ? std::nullopt : std::optional<float>(front);
            muscle.getCellRef()._usableEnergy = usable;
            pivot.getCellRef()._usableEnergy = usable;
            support.getCellRef()._usableEnergy = usable;
            muscle._connections = {ConnectionDesc().objectId(id + 1).distance(1).angleFromPrevious(360)};
            pivot._connections = {ConnectionDesc().objectId(id).distance(1).angleFromPrevious(90),
                ConnectionDesc().objectId(id + 2).distance(1).angleFromPrevious(270)};
            support._connections = {ConnectionDesc().objectId(id + 1).distance(1).angleFromPrevious(360)};
            muscle._color = pivot._color = support._color = int((start / 3) % MAX_COLORS);
            fixture.content.addCreature({muscle, pivot, support}, CreatureDesc().lineageId(7));
            return start;
        };
        for (int mode = 0; mode < MuscleMode_Count; ++mode)
        {
            auto fixture = communicationCase("muscle_execution_mode_" + std::to_string(mode));
            fixture.snapshotSteps = {0, 1, 6, 7, 13, 25};
            for (int profile = 0; profile < 10; ++profile)
            {
                auto activation = profile == 1 ? -0.5f : profile == 3 ? 0.75f : profile == 4 ? 0.0f : profile == 8 ? 2.0f : 1.0f;
                auto target = profile == 2 ? 0.25f : profile == 3 ? -0.6f : profile == 8 ? -2.0f : 0.0f;
                auto front = profile == 2 ? -60.0f : profile == 3 ? 45.0f : profile == 7 ? VALUE_NOT_SET_FLOAT : 0.0f;
                auto position = profile == 9 ? RealVector2D{127.5f, 80} : RealVector2D{20.0f + 7 * float(profile), 40};
                auto start = addMuscleJoint(fixture, mode, activation, target, front, position);
                if (profile == 5)
                {
                    fixture.content._objects.at(start)._isStatic = true;
                }
                if (profile == 6)
                {
                    fixture.content._objects.at(start).getCellRef()._activationTime = 2;
                }
                fixture.parameters.muscleMovementAcceleration.value[profile] = 1.0f + 0.25f * float(profile);
                fixture.parameters.muscleCrawlingAcceleration.value[profile] = 1.0f + 0.5f * float(profile);
                fixture.parameters.muscleBendingAcceleration.value[profile] = 1.0f + 0.75f * float(profile);
            }
            result.push_back(fixture);
            auto cadence = fixture;
            cadence.name = "muscle_cadence_mode_" + std::to_string(mode);
            cadence.initialTimestep = 1;
            cadence.snapshotSteps = {0, 1, 5, 6, 12};
            result.push_back(cadence);
            auto cost = communicationCase("muscle_cost_mode_" + std::to_string(mode));
            cost.parameters.muscleEnergyCost.value = ColorVector<float>::uniform(5);
            cost.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(1);
            cost.snapshotSteps = {0, 1};
            for (int profile = 0; profile < 3; ++profile)
            {
                addMuscleJoint(cost, mode, -0.5f, 0, 0, {20.0f + float(profile) * 8, 40}, profile == 0 ? 100.0f : profile == 1 ? 2.0f : 0.5f);
            }
            result.push_back(cost);
            if (mode < MuscleMode_DirectMovement)
            {
                auto limit = communicationCase("muscle_limits_mode_" + std::to_string(mode));
                limit.parameters.muscleEnergyCost.value = ColorVector<float>::uniform(5);
                limit.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(1);
                limit.snapshotSteps = {0, 1};
                for (int profile = 0; profile < 3; ++profile)
                {
                    auto start = addMuscleJoint(limit, mode, mode == MuscleMode_ManualCrawling ? -1.0f : 1.0f, 0, 0, {20.0f + float(profile) * 8, 40});
                    auto& muscle = std::get<MuscleDesc>(limit.content._objects.at(start).getCellRef()._cellType);
                    std::visit([](auto& data)
                    {
                        using Mode = std::decay_t<decltype(data)>;
                        if constexpr (std::is_same_v<Mode, AutoBendingDesc> || std::is_same_v<Mode, ManualBendingDesc> || std::is_same_v<Mode, AngleBendingDesc>)
                        {
                            data._initialAngle = 90;
                        }
                        else if constexpr (std::is_same_v<Mode, AutoCrawlingDesc> || std::is_same_v<Mode, ManualCrawlingDesc>)
                        {
                            data._initialDistance = 1;
                        }
                    }, muscle._mode);
                    if (profile != 0)
                    {
                        if (mode <= MuscleMode_AngleBending)
                        {
                            auto angle = profile == 1 ? 81.125f : 81.0f;
                            limit.content._objects.at(start + 1)._connections.at(0)._angleFromPrevious = angle;
                            limit.content._objects.at(start + 1)._connections.at(1)._angleFromPrevious = 360 - angle;
                        }
                        else
                        {
                            auto distance = profile == 2 ? 0.4f : mode == MuscleMode_AutoCrawling ? 0.40625f : 0.42125f;
                            limit.content._objects.at(start)._connections.at(0)._distance = distance;
                            limit.content._objects.at(start + 1)._connections.at(0)._distance = distance;
                        }
                    }
                }
                result.push_back(limit);
            }
            if (mode <= MuscleMode_AngleBending)
            {
                auto triangle = communicationCase("muscle_triangle_mode_" + std::to_string(mode));
                addMuscleJoint(triangle, mode, 1, 0, 0, {20, 40});
                triangle.content._objects.at(0)._connections.at(0)._angleFromPrevious = 180;
                triangle.content._objects.at(0)._connections.push_back(ConnectionDesc().objectId(3).distance(1).angleFromPrevious(180));
                triangle.content._objects.at(2)._connections.at(0)._angleFromPrevious = 180;
                triangle.content._objects.at(2)._connections.push_back(ConnectionDesc().objectId(1).distance(1).angleFromPrevious(180));
                triangle.snapshotSteps = {0, 1, 7};
                result.push_back(triangle);
            }
        }
        for (int mode : {MuscleMode_AutoBending, MuscleMode_ManualBending})
        {
            auto adjacent = communicationCase("muscle_adjacent_initial_reference_" + std::to_string(mode));
            addMuscleJoint(adjacent, mode, 1, 0, 0, {20, 40});
            auto oldMuscle = networkActor(4, {21, 39}, MuscleDesc().mode(AutoBendingDesc().initialAngle(90)), idle).isStatic(true);
            oldMuscle.getCellRef()._creatureId = adjacent.content._objects.at(0).getCellRef()._creatureId;
            oldMuscle.getCellRef()._usableEnergy = 100;
            oldMuscle._connections = {ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)};
            adjacent.content._objects.push_back(oldMuscle);
            adjacent.content._creatures.at(0)._numCells = 4;
            adjacent.content._objects.at(1)._connections = {
                ConnectionDesc().objectId(4).distance(1).angleFromPrevious(60),
                ConnectionDesc().objectId(1).distance(1).angleFromPrevious(150),
                ConnectionDesc().objectId(3).distance(1).angleFromPrevious(150)};
            adjacent.snapshotSteps = {0, 1, 6, 7, 13};
            result.push_back(adjacent);
        }
        auto voidCase = [&](std::string const& name)
        {
            auto fixture = communicationCase(name);
            fixture.parameters.radiationAbsorption.baseValue = ColorVector<float>::uniform(0);
            fixture.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1000000);
            fixture.snapshotSteps = {0, 1, 7};
            return fixture;
        };
        auto voidActor = [&](int id, RealVector2D position)
        {
            auto object = networkActor(id, position, VoidDesc(), idle);
            object.getCellRef()._usableEnergy = 100;
            return object;
        };
        auto triangleVoid = voidCase("void_triangle_redistribution");
        triangleVoid.content = ContentDesc().addCreature({
            networkActor(1, {20, 40}, BaseDesc(), idle).type(CellDesc().usableEnergy(100)),
            voidActor(2, {21, 40}),
            networkActor(3, {21, 41}, BaseDesc(), idle).type(CellDesc().usableEnergy(100))});
        triangleVoid.content.addConnection(1, 2).addConnection(2, 3).addConnection(1, 3);
        result.push_back(triangleVoid);
        auto reservedVoid = triangleVoid;
        reservedVoid.name = "void_constructor_reserve";
        reservedVoid.content._objects.at(1).getCellRef()._rawEnergy = 3;
        reservedVoid.content._objects.at(1).getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).reservedEnergy(17);
        result.push_back(reservedVoid);
        auto isolatedVoid = voidCase("void_isolated");
        isolatedVoid.content = ContentDesc().addCreature({voidActor(1, {20, 40})});
        result.push_back(isolatedVoid);
        auto zeroVoid = isolatedVoid;
        zeroVoid.name = "void_zero_energy";
        zeroVoid.content._objects.at(0).getCellRef()._usableEnergy = 0;
        result.push_back(zeroVoid);
        auto staticVoid = voidCase("void_static");
        staticVoid.content = ContentDesc().addCreature({voidActor(1, {20, 40}).isStatic(true),
            networkActor(2, {21, 40}, BaseDesc(), idle).type(CellDesc().usableEnergy(100))});
        staticVoid.content.addConnection(1, 2);
        staticVoid.snapshotSteps = {0, 1, 6, 7};
        result.push_back(staticVoid);
        auto unfinishedVoid = isolatedVoid;
        unfinishedVoid.name = "void_under_construction";
        unfinishedVoid.content._objects.at(0).getCellRef()._cellState = CellState_UnderConstruction;
        result.push_back(unfinishedVoid);
        auto delayedVoid = isolatedVoid;
        delayedVoid.name = "void_activation_delay";
        delayedVoid.content._objects.at(0).getCellRef()._activationTime = 1000;
        result.push_back(delayedVoid);
        auto timedVoid = isolatedVoid;
        timedVoid.name = "void_activation_timing";
        timedVoid.content._objects.at(0).getCellRef()._activationTime = 2;
        timedVoid.snapshotSteps = {0, 1, 6, 7};
        result.push_back(timedVoid);
        auto neighborTypes = voidCase("void_neighbor_types");
        auto blockedVoid = voidActor(5, {20, 39});
        blockedVoid.getCellRef()._cellState = CellState_UnderConstruction;
        blockedVoid.getCellRef()._activationTime = 1000;
        neighborTypes.content = ContentDesc().addCreature({voidActor(1, {20, 40}),
            networkActor(2, {21, 40}, BaseDesc(), idle).type(CellDesc().usableEnergy(100)), blockedVoid});
        neighborTypes.content._objects.push_back(ObjectDesc().id(3).pos({21, 41}).stiffness(0).type(FreeCellDesc().energy(100)));
        neighborTypes.content._objects.push_back(ObjectDesc().id(4).pos({20, 41}).stiffness(0).type(SolidDesc()));
        for (int neighbor = 2; neighbor <= 5; ++neighbor)
        {
            neighborTypes.content.addConnection(1, neighbor);
        }
        result.push_back(neighborTypes);
        auto noReceiver = voidCase("void_no_nonvoid_receiver");
        blockedVoid._id = 2;
        noReceiver.content = ContentDesc().addCreature({voidActor(1, {20, 40}), blockedVoid});
        noReceiver.content.addConnection(1, 2);
        result.push_back(noReceiver);
        auto movingVoid = isolatedVoid;
        movingVoid.name = "void_isolated_moving";
        movingVoid.content._objects.at(0)._vel = {1, 0.5f};
        movingVoid.parameters.friction.baseValue = 0.25f;
        result.push_back(movingVoid);
        for (auto const& [name, factor, cap] : std::vector<std::tuple<std::string, float, float>>{
            {"void_full_backflow", 1, 1000}, {"void_partial_backflow", 0.25f, 1000}, {"void_backflow_cap", 0.25f, 10}})
        {
            auto fixture = isolatedVoid;
            fixture.name = name;
            fixture.parameters.externalEnergy.value = 7;
            fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(factor);
            fixture.parameters.externalEnergyBackflowLimit.value = cap;
            result.push_back(fixture);
        }
        auto depotDeath = voidCase("instant_removal_depot");
        auto depot = networkActor(1, {20, 40}, DepotDesc().storedUsableEnergy(17), idle);
        depot.getCellRef()._cellState = CellState_InstantDying;
        depot.getCellRef()._rawEnergy = 5;
        depot.getCellRef()._usableEnergy = 10;
        depot.getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).reservedEnergy(7);
        depotDeath.content = ContentDesc().addCreature({depot});
        result.push_back(depotDeath);
        auto staticDeath = depotDeath;
        staticDeath.name = "instant_removal_static";
        staticDeath.content._objects.at(0)._isStatic = true;
        result.push_back(staticDeath);
        for (int mode = 0; mode <= MuscleMode_AngleBending; ++mode)
        {
            for (bool clamped : {false, true})
            {
                auto fixture = voidCase("void_muscle_restore_" + std::to_string(mode) + (clamped ? "_clamped" : "_full"));
                auto initial = clamped ? 360.0f : 120.0f;
                auto type = mode == 0 ? MuscleModeDesc(AutoBendingDesc().initialAngle(initial))
                    : mode == 1 ? MuscleModeDesc(ManualBendingDesc().initialAngle(initial)) : MuscleModeDesc(AngleBendingDesc().initialAngle(initial));
                auto muscle = networkActor(3, {21, 40}, MuscleDesc().mode(type), idle).isStatic(true);
                muscle.getCellRef()._usableEnergy = 100;
                fixture.content = ContentDesc().addCreature({voidActor(1, {22, 40}),
                    networkActor(2, {20, 40}, BaseDesc(), idle).type(CellDesc().usableEnergy(100)), muscle,
                    networkActor(4, {20, 41}, BaseDesc(), idle).type(CellDesc().usableEnergy(100))});
                fixture.content._objects.at(0)._connections = {ConnectionDesc().objectId(3).distance(1).angleFromPrevious(360)};
                fixture.content._objects.at(1)._connections = {
                    ConnectionDesc().objectId(3).distance(1).angleFromPrevious(clamped ? 350 : 80),
                    ConnectionDesc().objectId(4).distance(1).angleFromPrevious(clamped ? 10 : 280)};
                fixture.content._objects.at(2)._connections = {
                    ConnectionDesc().objectId(2).distance(1).angleFromPrevious(180), ConnectionDesc().objectId(1).distance(1).angleFromPrevious(180)};
                fixture.content._objects.at(3)._connections = {ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)};
                result.push_back(fixture);
                if (mode == 0 && !clamped)
                {
                    auto crawling = fixture;
                    crawling.name = "void_muscle_crawling_reference";
                    crawling.content._objects.at(2).getCellRef()._cellType = MuscleDesc().mode(AutoCrawlingDesc().initialDistance(1.25f));
                    result.push_back(crawling);
                }
            }
        }
        auto voidPivot = voidCase("void_muscle_pivot");
        auto isolatedMuscle = networkActor(2, {21, 40}, MuscleDesc().mode(AutoBendingDesc().initialAngle(180)), idle).isStatic(true);
        isolatedMuscle.getCellRef()._usableEnergy = 100;
        voidPivot.content = ContentDesc().addCreature({voidActor(1, {20, 40}), isolatedMuscle});
        voidPivot.content.addConnection(1, 2);
        result.push_back(voidPivot);

        auto decayCase = [&](std::string const& name, bool freeCell = false)
        {
            auto fixture = voidCase(name);
            fixture.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(0);
            fixture.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
            fixture.parameters.maxCellAge.value = ColorVector<int>::uniform(0);
            fixture.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(0);
            if (freeCell)
            {
                fixture.content = ContentDesc().objects({ObjectDesc().id(1).pos({20, 40}).stiffness(0).type(FreeCellDesc().energy(100))});
            }
            else
            {
                fixture.content = ContentDesc().addCreature({networkActor(1, {20, 40}, BaseDesc(), idle).type(CellDesc().usableEnergy(100))});
            }
            fixture.snapshotSteps = {0, 1, 2, 3, 4, 7};
            return fixture;
        };
        for (bool freeCell : {false, true})
        {
            auto prefix = std::string(freeCell ? "decay_free_" : "decay_cell_");
            auto low = decayCase(prefix + "low_energy", freeCell);
            low.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(50);
            low.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(1);
            if (freeCell)
            {
                low.content._objects.at(0).getFreeCellRef()._energy = 49;
            }
            else
            {
                low.content._objects.at(0).getCellRef()._usableEnergy = 49;
            }
            result.push_back(low);
            auto equal = low;
            equal.name = prefix + "energy_equal";
            if (freeCell)
            {
                equal.content._objects.at(0).getFreeCellRef()._energy = 50;
            }
            else
            {
                equal.content._objects.at(0).getCellRef()._usableEnergy = 50;
            }
            result.push_back(equal);
            auto zero = low;
            zero.name = prefix + "probability_zero";
            zero.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
            if (!freeCell)
            {
                zero.content._objects.at(0).getCellRef()._cellState = CellState_Dying;
            }
            result.push_back(zero);
            auto age = decayCase(prefix + "age", freeCell);
            age.parameters.maxCellAge.value = ColorVector<int>::uniform(2);
            age.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(2);
            age.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(freeCell ? 0 : 1);
            result.push_back(age);
            auto disabled = age;
            disabled.name = prefix + "age_disabled";
            disabled.parameters.maxCellAge.value = ColorVector<int>::uniform(-1);
            disabled.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(0);
            if (freeCell)
            {
                disabled.content._objects.at(0).getFreeCellRef()._age = 100;
            }
            else
            {
                disabled.content._objects.at(0).getCellRef()._age = 100;
            }
            result.push_back(disabled);
            auto fixed = low;
            fixed.name = prefix + "static";
            fixed.content._objects.at(0)._isStatic = true;
            fixed.parameters.maxCellAge.value = ColorVector<int>::uniform(1);
            fixed.parameters.freeCellMaxAge.value = ColorVector<int>::uniform(1);
            if (freeCell)
            {
                fixed.content._objects.at(0).getFreeCellRef()._age = 100;
            }
            else
            {
                fixed.content._objects.at(0).getCellRef()._age = 100;
                fixed.content._objects.at(0).getCellRef()._cellState = CellState_Dying;
            }
            result.push_back(fixed);
            auto layerMinimum = equal;
            layerMinimum.name = prefix + "layer_minimum";
            layerMinimum.parameters.numLayers = 1;
            layerMinimum.parameters.layerPosition.layerValues[0] = {20, 40};
            layerMinimum.parameters.layerCoreRadius.layerValues[0] = 4;
            layerMinimum.parameters.layerFadeoutRadius.layerValues[0] = 0;
            layerMinimum.parameters.layerOpacity.layerValues[0] = 1;
            layerMinimum.parameters.minCellEnergy.layerValues[0] = {.value = ColorVector<float>::uniform(80), .enabled = true};
            if (freeCell)
            {
                layerMinimum.content._objects.at(0).getFreeCellRef()._energy = 70;
            }
            else
            {
                layerMinimum.content._objects.at(0).getCellRef()._usableEnergy = 70;
            }
            result.push_back(layerMinimum);
            auto layerProbability = layerMinimum;
            layerProbability.name = prefix + "layer_probability";
            layerProbability.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
            layerProbability.parameters.cellDeathProbability.layerValues[0] = {.value = ColorVector<float>::uniform(1), .enabled = true};
            if (!freeCell)
            {
                layerProbability.content._objects.at(0).getCellRef()._cellState = CellState_Dying;
            }
            result.push_back(layerProbability);
        }
        auto dying = decayCase("decay_cell_dying");
        dying.content._objects.at(0).getCellRef()._cellState = CellState_Dying;
        dying.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(1);
        result.push_back(dying);
        auto disabledLayer = dying;
        disabledLayer.name = "decay_cell_layer_disabled";
        disabledLayer.parameters.numLayers = 1;
        disabledLayer.parameters.layerPosition.layerValues[0] = {20, 40};
        disabledLayer.parameters.layerCoreRadius.layerValues[0] = 4;
        disabledLayer.parameters.layerFadeoutRadius.layerValues[0] = 0;
        disabledLayer.parameters.layerOpacity.layerValues[0] = 1;
        disabledLayer.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(0);
        disabledLayer.parameters.cellDeathProbability.layerValues[0] = {.value = ColorVector<float>::uniform(1), .enabled = false};
        result.push_back(disabledLayer);
        auto orderedLayers = disabledLayer;
        orderedLayers.name = "decay_layer_order";
        orderedLayers.parameters.numLayers = 2;
        orderedLayers.parameters.cellDeathProbability.layerValues[0].enabled = true;
        orderedLayers.parameters.layerPosition.layerValues[1] = {20, 40};
        orderedLayers.parameters.layerCoreRadius.layerValues[1] = 4;
        orderedLayers.parameters.layerFadeoutRadius.layerValues[1] = 0;
        orderedLayers.parameters.layerOpacity.layerValues[1] = 1;
        orderedLayers.parameters.cellDeathProbability.layerValues[1] = {.value = ColorVector<float>::uniform(0), .enabled = true};
        result.push_back(orderedLayers);
        auto rectangularDecay = decayCase("decay_layer_rectangular", true);
        rectangularDecay.content._objects.at(0).getFreeCellRef()._energy = 49;
        rectangularDecay.parameters.numLayers = 1;
        rectangularDecay.parameters.layerPosition.layerValues[0] = {20, 40};
        rectangularDecay.parameters.layerShape.layerValues[0] = LayerShapeType_Rectangular;
        rectangularDecay.parameters.layerCoreRect.layerValues[0] = {20, 20};
        rectangularDecay.parameters.layerFadeoutRadius.layerValues[0] = 0;
        rectangularDecay.parameters.layerOpacity.layerValues[0] = 1;
        rectangularDecay.parameters.minCellEnergy.layerValues[0] = {.value = ColorVector<float>::uniform(50), .enabled = true};
        rectangularDecay.parameters.cellDeathProbability.layerValues[0] = {.value = ColorVector<float>::uniform(1), .enabled = true};
        result.push_back(rectangularDecay);
        auto periodicDecay = disabledLayer;
        periodicDecay.name = "decay_layer_periodic";
        periodicDecay.content._objects.at(0)._pos = {0.1f, 40};
        periodicDecay.parameters.layerPosition.layerValues[0] = {127.9f, 40};
        periodicDecay.parameters.layerCoreRadius.layerValues[0] = 2;
        periodicDecay.parameters.cellDeathProbability.layerValues[0].enabled = true;
        result.push_back(periodicDecay);
        auto movingDecay = periodicDecay;
        movingDecay.name = "decay_layer_motion";
        movingDecay.content._objects.at(0)._pos = {20, 40};
        movingDecay.parameters.timestepSize.value = 1;
        movingDecay.parameters.layerPosition.layerValues[0] = {24, 40};
        movingDecay.parameters.layerVelocity.layerValues[0] = {-2, 0};
        movingDecay.parameters.layerCoreRadius.layerValues[0] = 1;
        result.push_back(movingDecay);
        for (bool freeCell : {false, true})
        {
            for (auto const& profile : {std::string("uniform"), std::string("colors"), std::string("layer"), std::string("recycled")})
            {
                auto fixture = decayCase("decay_stochastic_" + std::string(freeCell ? "free_" : "cell_") + profile, freeCell);
                fixture.worldSize = {256, 256};
                fixture.deterministic = false;
                fixture.parameters.minCellEnergy.baseValue = ColorVector<float>::uniform(freeCell ? 101 : 0);
                fixture.parameters.cellDeathProbability.baseValue = ColorVector<float>::uniform(profile == "layer" ? 0 : 0.25f);
                fixture.parameters.particleTransformationAllowed.value = false;
                fixture.parameters.externalEnergy.value = 0;
                fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(profile == "recycled" ? 1 : 0);
                fixture.parameters.externalEnergyBackflowLimit.value = 1000000;
                if (profile == "colors")
                {
                    for (int color = 0; color < MAX_COLORS; ++color)
                    {
                        fixture.parameters.cellDeathProbability.baseValue[color] = float(color) / float(MAX_COLORS - 1);
                    }
                }
                if (profile == "layer")
                {
                    fixture.parameters.numLayers = 1;
                    fixture.parameters.layerPosition.layerValues[0] = {128, 128};
                    fixture.parameters.layerVelocity.layerValues[0] = {0, 0};
                    fixture.parameters.layerCoreRadius.layerValues[0] = 300;
                    fixture.parameters.layerCoreRect.layerValues[0] = {0, 0};
                    fixture.parameters.layerFadeoutRadius.layerValues[0] = 0;
                    fixture.parameters.layerOpacity.layerValues[0] = 0.5f;
                    fixture.parameters.minCellEnergy.layerValues[0] = {.value = ColorVector<float>::uniform(0), .enabled = false};
                    fixture.parameters.cellDeathProbability.layerValues[0] = {.value = ColorVector<float>::uniform(1), .enabled = true};
                }
                std::vector<ObjectDesc> objects;
                for (int i = 0; i < 1024; ++i)
                {
                    auto object = ObjectDesc().id(i + 1).color(i % MAX_COLORS).pos({20 + float(i % 32) * 6, 20 + float(i / 32) * 6}).stiffness(0);
                    if (freeCell)
                    {
                        object.type(FreeCellDesc().energy(100));
                    }
                    else
                    {
                        object.type(CellDesc().headCell(false).frontAngle(0).cellState(CellState_Dying).usableEnergy(100));
                    }
                    objects.push_back(object);
                }
                fixture.content = freeCell ? ContentDesc().objects(objects)
                    : ContentDesc().addCreature(objects, CreatureDesc().lineageId(7), GenomeDesc());
                fixture.snapshotSteps = {0, 1, 2, 5};
                result.push_back(std::move(fixture));
            }
        }
        auto detonatorCase = [&](std::string const& name, int countdown = 0, DetonatorState state = DetonatorState_Activated, float trigger = 0)
        {
            auto fixture = decayCase(name);
            fixture.parameters.detonatorRadius.value = ColorVector<float>::uniform(4);
            fixture.parameters.detonatorChainExplosionProbability.value = ColorVector<float>::uniform(0);
            auto input = idle;
            input.at(0) = trigger;
            fixture.content = ContentDesc().addCreature({networkActor(1, {20, 40}, DetonatorDesc().state(state).countdown(countdown), input)});
            fixture.snapshotSteps = {0, 1, 6, 7, 12, 13, 19};
            return fixture;
        };
        auto idleDetonator = detonatorCase("detonator_idle", 14, DetonatorState_Ready);
        result.push_back(idleDetonator);
        result.push_back(detonatorCase("detonator_activation", 2, DetonatorState_Ready, 0.1f));
        result.push_back(detonatorCase("detonator_negative_trigger", 0, DetonatorState_Ready, -0.1f));
        auto thresholds = detonatorCase("detonator_trigger_thresholds");
        thresholds.parameters.detonatorRadius.value = ColorVector<float>::uniform(1);
        std::vector<ObjectDesc> thresholdObjects;
        std::array<float, 6> triggerValues{0.1f, -0.1f, std::nextafter(0.1f, 0.0f), -std::nextafter(0.1f, 0.0f), 0, 1};
        for (int i = 0; i < 6; ++i)
        {
            auto input = idle;
            input.at(0) = triggerValues.at(i);
            thresholdObjects.push_back(networkActor(i + 1, {20 + 12 * float(i), 40}, DetonatorDesc().state(DetonatorState_Ready).countdown(0), input));
        }
        thresholds.content = ContentDesc().addCreature(thresholdObjects);
        result.push_back(thresholds);
        auto countdowns = detonatorCase("detonator_countdown_boundaries");
        countdowns.parameters.detonatorRadius.value = ColorVector<float>::uniform(1);
        countdowns.content = ContentDesc();
        std::array<int, 4> countdownValues{-1, -2, std::numeric_limits<int>::min(), 1};
        std::vector<ObjectDesc> countdownObjects;
        for (int i = 0; i < 4; ++i)
        {
            countdownObjects.push_back(networkActor(i + 1, {20 + 24 * float(i), 40},
                DetonatorDesc().state(DetonatorState_Activated).countdown(countdownValues.at(i)), idle));
        }
        countdowns.content = ContentDesc().addCreature(countdownObjects);
        result.push_back(countdowns);
        auto readiness = detonatorCase("detonator_readiness");
        readiness.parameters.detonatorRadius.value = ColorVector<float>::uniform(1);
        std::vector<ObjectDesc> readinessObjects;
        for (int i = 0; i < 8; ++i)
        {
            auto input = idle;
            input.at(0) = 1;
            auto object = networkActor(i + 1, {20 + 12 * float(i % 4), 40 + 24 * float(i / 4)},
                DetonatorDesc().state(i < 4 ? DetonatorState_Ready : DetonatorState_Activated).countdown(0), input);
            object.getCellRef()._cellState = CellState(i % 4);
            object.getCellRef()._activationTime = 100;
            readinessObjects.push_back(object);
        }
        readiness.content = ContentDesc().addCreature(readinessObjects);
        result.push_back(readiness);
        auto staticDetonator = detonatorCase("detonator_static_emitter");
        staticDetonator.content._objects.at(0)._isStatic = true;
        result.push_back(staticDetonator);
        auto matterBlast = detonatorCase("detonator_matter_impulse");
        matterBlast.content._objects.push_back(ObjectDesc().id(2).pos({18, 40}).stiffness(0).type(FluidDesc()));
        matterBlast.content._objects.push_back(ObjectDesc().id(3).pos({20, 42}).stiffness(0).type(FreeCellDesc()));
        matterBlast.content._objects.push_back(ObjectDesc().id(4).pos({20, 38}).stiffness(0).type(SolidDesc()));
        matterBlast.content._objects.push_back(ObjectDesc().id(5).pos({20, 43}).stiffness(0).isStatic(true).type(SolidDesc()));
        matterBlast.content._objects.push_back(networkActor(6, {22, 40}, BaseDesc(), idle));
        matterBlast.content._objects.back().getCellRef()._creatureId = matterBlast.content._creatures.at(0)._id;
        matterBlast.content._creatures.at(0)._numCells = 2;
        result.push_back(matterBlast);
        auto blastBoundaries = detonatorCase("detonator_blast_boundaries");
        for (auto const& [id, x] : std::vector<std::pair<int, float>>{{2, 20.001f}, {3, 24}, {4, 24.001f}})
        {
            blastBoundaries.content._objects.push_back(ObjectDesc().id(id).pos({x, 40}).stiffness(0).type(FreeCellDesc()));
        }
        blastBoundaries.snapshotSteps = {0, 1};
        result.push_back(blastBoundaries);
        auto periodicBlast = detonatorCase("detonator_raw_periodic_blast");
        periodicBlast.parameters.detonatorRadius.value = ColorVector<float>::uniform(1);
        periodicBlast.content._objects.at(0)._pos = {0.1f, 40};
        periodicBlast.content._objects.push_back(ObjectDesc().id(2).pos({127.9f, 40}).stiffness(0).type(FreeCellDesc()));
        result.push_back(periodicBlast);
        auto shockCase = [&](std::string const& name)
        {
            auto fixture = detonatorCase(name, 0, DetonatorState_Exploded);
            fixture.content._objects.at(0).getCellRef()._event = CellEvent_Detonation;
            fixture.content._objects.at(0).getCellRef()._eventCounter = 30;
            return fixture;
        };
        auto periodicShock = shockCase("detonator_periodic_shock");
        periodicShock.parameters.detonatorRadius.value = ColorVector<float>::uniform(1);
        periodicShock.content._objects.at(0)._pos = {0.1f, 40};
        periodicShock.content._objects.push_back(ObjectDesc().id(2).pos({126.6f, 40}).stiffness(0).type(FreeCellDesc()));
        result.push_back(periodicShock);
        auto shockBoundaries = shockCase("detonator_shock_boundaries");
        for (auto const& [id, x] : std::vector<std::pair<int, float>>{{2, 24}, {3, 27.5f}, {4, 27.501f}})
        {
            shockBoundaries.content._objects.push_back(ObjectDesc().id(id).pos({x, 40}).stiffness(0).type(FreeCellDesc()));
        }
        shockBoundaries.snapshotSteps = {0, 1};
        result.push_back(shockBoundaries);
        auto shockFlow = shockCase("detonator_shock_flow");
        shockFlow.content._objects.push_back(ObjectDesc().id(2).pos({15, 40}).vel({2, 3}).stiffness(0).type(FreeCellDesc()));
        shockFlow.content._objects.push_back(ObjectDesc().id(3).pos({25, 40}).vel({2, 0}).stiffness(0).type(FreeCellDesc()));
        shockFlow.content._objects.push_back(ObjectDesc().id(4).pos({20, 45}).stiffness(0).isStatic(true).type(SolidDesc()));
        result.push_back(shockFlow);
        auto lifetime = shockCase("detonator_shock_lifetime");
        lifetime.snapshotSteps = {0, 1, 7, 13, 43, 49, 55, 175, 181};
        result.push_back(lifetime);
        auto zeroChain = detonatorCase("detonator_chain_zero");
        zeroChain.content._objects.push_back(networkActor(2, {22, 40}, DetonatorDesc().countdown(60), idle));
        zeroChain.content._objects.back().getCellRef()._creatureId = zeroChain.content._creatures.at(0)._id;
        zeroChain.content._creatures.at(0)._numCells = 2;
        result.push_back(zeroChain);
        auto unfinishedChain = zeroChain;
        unfinishedChain.name = "detonator_chain_unfinished";
        unfinishedChain.parameters.detonatorChainExplosionProbability.value = ColorVector<float>::uniform(1);
        unfinishedChain.content._objects.at(1).getCellRef()._cellState = CellState_UnderConstruction;
        unfinishedChain.content._objects.at(1).getCellRef()._activationTime = 100;
        auto staticTarget = networkActor(3, {21, 40}, DetonatorDesc().countdown(60), idle).isStatic(true);
        staticTarget.getCellRef()._creatureId = unfinishedChain.content._creatures.at(0)._id;
        unfinishedChain.content._objects.push_back(staticTarget);
        unfinishedChain.content._creatures.at(0)._numCells = 3;
        result.push_back(unfinishedChain);
        auto colors = detonatorCase("detonator_color_parameters");
        colors.content._objects.at(0)._color = 3;
        colors.parameters.detonatorRadius.value[3] = 2;
        colors.parameters.detonatorRadius.value[7] = 4;
        colors.content._objects.push_back(ObjectDesc().id(2).pos({21.5f, 40}).stiffness(0).type(FreeCellDesc()));
        auto secondDetonator = networkActor(3, {80, 40}, DetonatorDesc().state(DetonatorState_Activated).countdown(0), idle).color(7);
        secondDetonator.getCellRef()._creatureId = colors.content._creatures.at(0)._id;
        colors.content._objects.push_back(secondDetonator);
        colors.content._objects.push_back(ObjectDesc().id(4).pos({83, 40}).stiffness(0).type(FreeCellDesc()));
        colors.content._creatures.at(0)._numCells = 2;
        result.push_back(colors);
        auto afterRemoval = detonatorCase("detonator_after_void_removal", 1);
        afterRemoval.content._objects.at(0)._id = 2;
        auto leadingVoid = voidActor(1, {100, 100});
        leadingVoid.getCellRef()._creatureId = afterRemoval.content._creatures.at(0)._id;
        afterRemoval.content._objects.insert(afterRemoval.content._objects.begin(), leadingVoid);
        afterRemoval.content._creatures.at(0)._numCells = 2;
        afterRemoval.content._objects.push_back(ObjectDesc().id(3).pos({22, 40}).stiffness(0).type(FreeCellDesc()));
        result.push_back(afterRemoval);
        for (auto const& profile : {std::string("uniform"), std::string("colors"), std::string("static")})
        {
            auto fixture = detonatorCase("detonator_concurrent_chain_" + profile);
            fixture.worldSize = {1024, 1024};
            fixture.deterministic = false;
            fixture.parameters.timestepSize.value = 0.01f;
            fixture.parameters.detonatorRadius.value = ColorVector<float>::uniform(2);
            fixture.parameters.detonatorChainExplosionProbability.value = ColorVector<float>::uniform(profile == "static" ? 0.5f : 0.25f);
            if (profile == "colors")
            {
                for (int color = 0; color < MAX_COLORS; ++color)
                {
                    fixture.parameters.detonatorChainExplosionProbability.value[color] = float(color) / float(MAX_COLORS - 1);
                }
            }
            std::vector<ObjectDesc> objects;
            for (int i = 0; i < 512; ++i)
            {
                auto position = RealVector2D{12 + 24 * float(i % 32), 12 + 24 * float(i / 32)};
                objects.push_back(ObjectDesc().id(2 * i + 1).pos(position).stiffness(0).color(i % MAX_COLORS)
                    .type(CellDesc().frontAngle(0).cellType(DetonatorDesc().state(DetonatorState_Activated).countdown(0))));
                objects.push_back(ObjectDesc().id(2 * i + 2).pos({position.x + 1, position.y}).stiffness(0).color((i + 5) % MAX_COLORS)
                    .isStatic(profile == "static" && i % 2 != 0).type(CellDesc().frontAngle(0).cellType(DetonatorDesc().countdown(60))));
            }
            fixture.content = ContentDesc().addCreature(objects, CreatureDesc().lineageId(7), GenomeDesc());
            fixture.snapshotSteps = {0, 1, 7, 13};
            result.push_back(std::move(fixture));
        }
        auto detonatorOverlap = detonatorCase("detonator_concurrent_overlap");
        detonatorOverlap.worldSize = {1024, 1024};
        detonatorOverlap.deterministic = false;
        detonatorOverlap.parameters.detonatorRadius.value = ColorVector<float>::uniform(3);
        std::vector<ObjectDesc> overlappingCells;
        std::vector<ObjectDesc> overlappingTargets;
        for (int i = 0; i < 256; ++i)
        {
            auto position = RealVector2D{12 + 24 * float(i % 32), 12 + 24 * float(i / 32)};
            for (int source = 0; source < 4; ++source)
            {
                overlappingCells.push_back(ObjectDesc().id(5 * i + source + 1)
                    .pos({position.x + (source % 2 == 0 ? -2 : 2), position.y + (source < 2 ? -2 : 2)}).stiffness(0)
                    .type(CellDesc().frontAngle(0).cellType(DetonatorDesc().state(DetonatorState_Activated).countdown(0))));
            }
            overlappingTargets.push_back(ObjectDesc().id(5 * i + 5).pos(position).stiffness(0).type(FreeCellDesc().energy(100)));
        }
        detonatorOverlap.content = ContentDesc().addCreature(overlappingCells, CreatureDesc().lineageId(7), GenomeDesc());
        detonatorOverlap.content._objects.insert(detonatorOverlap.content._objects.end(), overlappingTargets.begin(), overlappingTargets.end());
        detonatorOverlap.snapshotSteps = {0, 1};
        result.push_back(std::move(detonatorOverlap));
        {
            auto makeReconnector = [&](std::string const& name, ReconnectorModeDesc const& mode = ReconnectSolidDesc(), float trigger = 1)
            {
                auto fixture = decayCase(name);
                fixture.parameters.reconnectorRadius.value = ColorVector<float>::uniform(5);
                fixture.parameters.attackerRadius.value = ColorVector<float>::uniform(2);
                auto input = idle;
                input.at(0) = trigger;
                fixture.content = ContentDesc().addCreature({networkActor(1, {20, 40}, ReconnectorDesc().mode(mode), input)}, CreatureDesc().lineageId(7));
                fixture.snapshotSteps = {0, 1, 7, 13};
                return fixture;
            };
            auto appendOwn = [&](Case& fixture, ObjectDesc object)
            {
                object.getCellRef()._creatureId = fixture.content._creatures.at(0)._id;
                fixture.content._objects.push_back(object);
                ++fixture.content._creatures.at(0)._numCells;
            };
            auto appendTarget = [&](Case& fixture, int type, RealVector2D position = {22, 40}, int id = 2)
            {
                if (type == ObjectType_Cell)
                {
                    fixture.content.addCreature({networkActor(id, position, BaseDesc(), idle)}, CreatureDesc().lineageId(8));
                }
                else
                {
                    auto object = ObjectDesc().id(id).pos(position).stiffness(0);
                    if (type == ObjectType_Solid)
                    {
                        object.type(SolidDesc());
                    }
                    else if (type == ObjectType_Fluid)
                    {
                        object.type(FluidDesc());
                    }
                    else
                    {
                        object.type(FreeCellDesc());
                    }
                    fixture.content._objects.push_back(object);
                }
            };
            for (int mode = 0; mode < 3; ++mode)
            {
                auto type = mode == 0 ? ReconnectorModeDesc(ReconnectSolidDesc()) : mode == 1 ? ReconnectorModeDesc(ReconnectFreeCellDesc())
                    : ReconnectorModeDesc(ReconnectCreatureDesc());
                auto fixture = makeReconnector("reconnector_mode_" + std::to_string(mode), type);
                appendTarget(fixture, mode == 0 ? ObjectType_Solid : mode == 1 ? ObjectType_FreeCell : ObjectType_Cell);
                appendTarget(fixture, ObjectType_Fluid, {21, 40}, 3);
                result.push_back(fixture);
                auto ignored = makeReconnector("reconnector_ignore_type_" + std::to_string(mode), type);
                appendTarget(ignored, mode == 0 ? ObjectType_Fluid : mode == 1 ? ObjectType_Solid : ObjectType_FreeCell);
                result.push_back(ignored);
            }
            auto own = makeReconnector("reconnector_own_creature", ReconnectCreatureDesc());
            appendOwn(own, networkActor(2, {22, 40}, BaseDesc(), idle));
            result.push_back(own);
            for (bool allowed : {false, true})
            {
                auto fixture = makeReconnector(allowed ? "reconnector_color_allowed" : "reconnector_color_denied",
                    ReconnectFreeCellDesc().restrictToColors(1 << (allowed ? 3 : 2)));
                appendTarget(fixture, ObjectType_FreeCell);
                fixture.content._objects.back()._color = 3;
                result.push_back(fixture);
            }
            auto colorClosest = makeReconnector("reconnector_color_closest", ReconnectFreeCellDesc().restrictToColors(1 << 3));
            appendTarget(colorClosest, ObjectType_FreeCell, {21, 40}, 2);
            colorClosest.content._objects.back()._color = 2;
            appendTarget(colorClosest, ObjectType_FreeCell, {23, 40}, 3);
            colorClosest.content._objects.back()._color = 3;
            result.push_back(colorClosest);
            for (auto const& name : {"no_trigger", "negative_empty", "out_of_range", "exact_range", "static_source", "static_target",
                     "under_construction", "activation_delay", "dying_source", "cadence", "color_radius"})
            {
                auto label = std::string(name);
                auto fixture = makeReconnector("reconnector_" + label, ReconnectSolidDesc(), label == "no_trigger" ? std::nextafter(0.1f, 0.0f)
                    : label == "negative_empty" ? -0.1f : 0.1f);
                appendTarget(fixture, ObjectType_Solid, {label == "out_of_range" ? 25.001f : label == "exact_range" ? 25.0f : 22.0f, 40});
                auto& source = fixture.content._objects.at(0);
                source._isStatic = label == "static_source";
                fixture.content._objects.at(1)._isStatic = label == "static_target";
                if (label == "under_construction")
                {
                    source.getCellRef()._cellState = CellState_UnderConstruction;
                }
                if (label == "activation_delay")
                {
                    source.getCellRef()._activationTime = 100;
                }
                if (label == "dying_source")
                {
                    source.getCellRef()._cellState = CellState_Dying;
                }
                if (label == "cadence")
                {
                    fixture.initialTimestep = 1;
                    fixture.snapshotSteps = {0, 1, 5, 6, 7};
                }
                if (label == "color_radius")
                {
                    fixture.parameters.reconnectorRadius.value = ColorVector<float>::uniform(1);
                    fixture.parameters.reconnectorRadius.value[3] = 4;
                    source._color = 3;
                    fixture.content._objects.at(1)._pos = {23, 40};
                }
                result.push_back(std::move(fixture));
            }
            for (auto const& name : {"min_allowed", "min_denied", "max_allowed", "max_denied", "related_allowed", "related_denied", "unrelated_allowed", "unrelated_denied"})
            {
                auto label = std::string(name);
                ReconnectCreatureDesc mode;
                if (label.starts_with("min_"))
                {
                    mode.minNumCells(label == "min_allowed" ? 3 : 4);
                }
                if (label.starts_with("max_"))
                {
                    mode.maxNumCells(label == "max_allowed" ? 3 : 2);
                }
                if (label.starts_with("related_"))
                {
                    mode.restrictToLineage(LineageRestriction_RelatedLineage);
                }
                if (label.starts_with("unrelated_"))
                {
                    mode.restrictToLineage(LineageRestriction_UnrelatedLineage);
                }
                auto fixture = makeReconnector("reconnector_" + label, mode);
                auto lineage = label == "related_allowed" || label == "unrelated_denied" ? 7 : 8;
                fixture.content.addCreature({networkActor(2, {22, 40}, BaseDesc(), idle), networkActor(3, {80, 80}, BaseDesc(), idle),
                    networkActor(4, {90, 90}, BaseDesc(), idle)}, CreatureDesc().lineageId(lineage));
                result.push_back(std::move(fixture));
            }
            auto fullSource = makeReconnector("reconnector_source_full");
            for (int i = 2; i <= 7; ++i)
            {
                appendOwn(fullSource, networkActor(i, {40 + 3 * float(i), 60}, BaseDesc(), idle));
                fullSource.content.addConnection(1, i);
            }
            appendTarget(fullSource, ObjectType_Solid, {22, 40}, 8);
            result.push_back(fullSource);
            auto fullTarget = makeReconnector("reconnector_closest_full", ReconnectFreeCellDesc());
            appendTarget(fullTarget, ObjectType_FreeCell, {21, 40}, 2);
            appendTarget(fullTarget, ObjectType_FreeCell, {23, 40}, 3);
            for (int i = 4; i <= 9; ++i)
            {
                appendOwn(fullTarget, networkActor(i, {40 + 3 * float(i), 60}, BaseDesc(), idle));
                fullTarget.content.addConnection(2, i);
            }
            result.push_back(fullTarget);
            auto removal = makeReconnector("reconnector_remove_mixed", ReconnectCreatureDesc().restrictToColors(0), -0.1f);
            appendOwn(removal, networkActor(2, {20, 42}, BaseDesc(), idle));
            appendTarget(removal, ObjectType_Cell, {22, 40}, 3);
            appendTarget(removal, ObjectType_Solid, {20, 38}, 4);
            appendTarget(removal, ObjectType_FreeCell, {18, 40}, 5);
            appendTarget(removal, ObjectType_Fluid, {18, 38}, 6);
            for (int i = 2; i <= 6; ++i)
            {
                removal.content.addConnection(1, i);
            }
            result.push_back(removal);
            auto twoHop = makeReconnector("reconnector_two_hop", ReconnectFreeCellDesc());
            appendOwn(twoHop, networkActor(2, {20, 41}, BaseDesc(), idle));
            appendTarget(twoHop, ObjectType_FreeCell, {20, 42}, 3);
            appendTarget(twoHop, ObjectType_FreeCell, {23, 40}, 4);
            twoHop.content.addConnection(1, 2).addConnection(2, 3);
            result.push_back(twoHop);
            auto existing = makeReconnector("reconnector_existing");
            appendTarget(existing, ObjectType_Solid);
            existing.content.addConnection(1, 2);
            result.push_back(existing);
            for (bool collinear : {false, true})
            {
                auto fixture = makeReconnector(collinear ? "reconnector_collinear_rejection" : "reconnector_angle_insertion");
                appendOwn(fixture, networkActor(2, collinear ? RealVector2D{22, 40} : RealVector2D{20, 42}, BaseDesc(), idle));
                appendTarget(fixture, ObjectType_Solid, collinear ? RealVector2D{24, 40} : RealVector2D{22, 40}, 3);
                fixture.content.addConnection(1, 2);
                result.push_back(std::move(fixture));
            }
            auto rollback = makeReconnector("reconnector_second_endpoint_rejection");
            appendOwn(rollback, networkActor(2, {20, 42}, BaseDesc(), idle));
            appendTarget(rollback, ObjectType_Solid, {22, 40}, 3);
            appendOwn(rollback, networkActor(4, {20, 40}, BaseDesc(), idle));
            rollback.content.addConnection(1, 2).addConnection(3, 4);
            result.push_back(rollback);
            for (int variant = 0; variant < 3; ++variant)
            {
                auto fixture = makeReconnector(variant == 0 ? "reconnector_blocked" : variant == 1 ? "reconnector_blocker_radius_short" : "reconnector_foreign_blockers",
                    ReconnectFreeCellDesc());
                fixture.parameters.attackerRadius.value = ColorVector<float>::uniform(variant == 1 ? 2 : 3);
                appendTarget(fixture, ObjectType_FreeCell, {24, 40}, 2);
                auto first = networkActor(3, {22, 39}, BaseDesc(), idle);
                auto second = networkActor(4, {22, 41}, BaseDesc(), idle);
                if (variant == 2)
                {
                    fixture.content.addCreature({first, second}, CreatureDesc().lineageId(8));
                }
                else
                {
                    appendOwn(fixture, first);
                    appendOwn(fixture, second);
                }
                fixture.content.addConnection(3, 4);
                result.push_back(std::move(fixture));
            }
            auto periodic = makeReconnector("reconnector_periodic_raw_gate", ReconnectFreeCellDesc());
            periodic.content._objects.at(0)._pos = {0.1f, 40};
            appendTarget(periodic, ObjectType_FreeCell, {127.9f, 40});
            result.push_back(periodic);
            auto moving = makeReconnector("reconnector_moving_grid", ReconnectFreeCellDesc());
            moving.parameters.reconnectorRadius.value = ColorVector<float>::uniform(4);
            appendTarget(moving, ObjectType_FreeCell, {25.1f, 40}, 2);
            moving.content._objects.back()._vel = {-20, 0};
            appendTarget(moving, ObjectType_FreeCell, {21.1f, 40}, 3);
            moving.content._objects.back()._vel = {50, 0};
            moving.snapshotSteps = {0, 1};
            result.push_back(moving);
            auto repeated = makeReconnector("reconnector_repeated");
            appendTarget(repeated, ObjectType_Solid, {21, 40}, 2);
            appendTarget(repeated, ObjectType_Solid, {20, 42}, 3);
            appendTarget(repeated, ObjectType_Solid, {17, 40}, 4);
            repeated.snapshotSteps = {0, 1, 7, 13, 19};
            result.push_back(repeated);
            auto afterVoid = makeReconnector("reconnector_after_void_removal");
            afterVoid.content._objects.at(0)._id = 2;
            afterVoid.content._objects.at(0).getCellRef()._activationTime = 2;
            auto sourceVoid = voidActor(1, {100, 100});
            sourceVoid.getCellRef()._creatureId = afterVoid.content._creatures.at(0)._id;
            afterVoid.content._objects.insert(afterVoid.content._objects.begin(), sourceVoid);
            ++afterVoid.content._creatures.at(0)._numCells;
            appendTarget(afterVoid, ObjectType_Solid, {22, 40}, 3);
            result.push_back(afterVoid);
        }
        {
            auto makeConstructor = [&](std::string const& suffix)
            {
                auto fixture = decayCase("constructor_preparation_" + suffix);
                fixture.parameters.externalEnergy.value = 500;
                fixture.parameters.externalEnergyInflowForConstructor.value = ColorVector<float>::uniform(5);
                fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0);
                fixture.parameters.externalEnergyInflowOnlyForFirstOffspring.value = ColorVector<bool>::uniform(false);
                auto active = idle;
                active.at(0) = 1;
                auto object = networkActor(1, {20, 40}, BaseDesc(), active);
                object.getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt);
                fixture.content = ContentDesc().addCreature({object}, CreatureDesc().id(10007).lineageId(7).mutationState(MutationState_Mutated),
                    GenomeDesc().genes({GeneDesc().nodes({NodeDesc()})}));
                fixture.snapshotSteps = {0, 1, 7, 13};
                return fixture;
            };
            for (std::string const suffix : {"basic", "negative_trigger", "no_trigger", "static", "dying", "unfinished", "activating", "delayed",
                "reserved", "threshold_allowed", "threshold_denied", "rate_zero", "pool_zero", "pool_unlimited", "first_allowed", "later_offspring",
                "nonroot_later_offspring", "invalid_gene", "empty_gene", "empty_genome", "zero_branches", "separation", "automatic", "color"})
            {
                auto fixture = makeConstructor(suffix);
                auto& object = fixture.content._objects.at(0);
                auto& cell = object.getCellRef();
                auto& constructor = *cell._constructor;
                auto& genome = fixture.content._genomes.at(0);
                if (suffix == "negative_trigger" || suffix == "no_trigger")
                {
                    auto trigger = suffix == "negative_trigger" ? -0.1f : std::nextafter(0.1f, 0.0f);
                    cell._neuralNetwork._biases.at(0) = trigger;
                    cell._neuralActivity._signals.at(0) = trigger;
                }
                if (suffix == "static")
                {
                    object._isStatic = true;
                }
                if (suffix == "dying")
                {
                    cell._cellState = CellState_Dying;
                }
                if (suffix == "unfinished")
                {
                    cell._cellState = CellState_UnderConstruction;
                }
                if (suffix == "activating")
                {
                    cell._cellState = CellState_BeingActivated;
                }
                if (suffix == "delayed" || suffix == "activating" || suffix == "unfinished")
                {
                    cell._activationTime = 100;
                }
                if (suffix == "reserved")
                {
                    constructor._reservedEnergy = 20;
                    cell._usableEnergy = 90;
                }
                if (suffix == "threshold_allowed" || suffix == "threshold_denied")
                {
                    fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0.5f);
                    cell._usableEnergy = suffix == "threshold_allowed" ? 150 : 149;
                }
                if (suffix == "rate_zero")
                {
                    fixture.parameters.externalEnergyInflowForConstructor.value = ColorVector<float>::uniform(0);
                }
                if (suffix == "pool_zero")
                {
                    fixture.parameters.externalEnergy.value = 0;
                }
                if (suffix == "pool_unlimited")
                {
                    fixture.parameters.externalEnergy.value = std::numeric_limits<float>::max();
                }
                if (suffix == "first_allowed" || suffix == "later_offspring" || suffix == "nonroot_later_offspring")
                {
                    fixture.parameters.externalEnergyInflowOnlyForFirstOffspring.value = ColorVector<bool>::uniform(true);
                    constructor._currentOffspring = suffix == "first_allowed" ? 0 : 1;
                    if (suffix == "nonroot_later_offspring")
                    {
                        constructor._geneIndex = 1;
                        genome._genes.push_back(GeneDesc().nodes({NodeDesc()}));
                    }
                }
                if (suffix == "invalid_gene")
                {
                    constructor._geneIndex = 3;
                }
                if (suffix == "empty_gene")
                {
                    genome._genes.at(0)._nodes.clear();
                }
                if (suffix == "empty_genome")
                {
                    genome._genes.clear();
                }
                if (suffix == "zero_branches" || suffix == "separation")
                {
                    constructor._numBranches = 0;
                }
                if (suffix == "separation")
                {
                    constructor._separation = true;
                }
                if (suffix == "automatic")
                {
                    constructor._autoTriggerInterval = 12;
                    cell._neuralNetwork._biases.at(0) = 0;
                    cell._neuralActivity._signals.at(0) = 0;
                }
                if (suffix == "color")
                {
                    object._color = 3;
                    cell._usableEnergy = 40;
                    fixture.parameters.normalCellEnergy.value[3] = 40;
                    fixture.parameters.externalEnergyInflowForConstructor.value[3] = 7;
                }
                result.push_back(std::move(fixture));
            }
            for (std::string const suffix : {"finished", "next_concatenation", "next_branch", "disconnected_child"})
            {
                auto fixture = makeConstructor(suffix);
                auto child = networkActor(2, {23, 40}, BaseDesc(), idle);
                child.getCellRef()._creatureId = fixture.content._creatures.at(0)._id;
                fixture.content._objects.push_back(child);
                ++fixture.content._creatures.at(0)._numCells;
                auto& constructor = *fixture.content._objects.at(0).getCellRef()._constructor;
                constructor._lastConstructedCellId = 2;
                if (suffix != "disconnected_child")
                {
                    fixture.content.addConnection(1, 2);
                }
                if (suffix == "next_concatenation")
                {
                    constructor._numConcatenations = 2;
                }
                if (suffix == "next_branch")
                {
                    constructor._numBranches = 2;
                }
                result.push_back(std::move(fixture));
            }
            for (std::string const suffix : {"transitive_allowed", "transitive_denied", "supply_cap", "infinite_supply"})
            {
                auto fixture = makeConstructor(suffix);
                auto child = ConstructorGenomeDesc().geneIndex(1).provideEnergy(ProvideEnergyGenome_TransitiveCells).numBranches(2).numConcatenations(3);
                auto grandchild = ConstructorGenomeDesc().geneIndex(2);
                fixture.content._genomes.at(0)._genes = {GeneDesc().nodes({NodeDesc().constructor(child)}),
                    GeneDesc().nodes({NodeDesc().constructor(grandchild), NodeDesc()}), GeneDesc().nodes({NodeDesc(), NodeDesc(), NodeDesc()})};
                auto& cell = fixture.content._objects.at(0).getCellRef();
                cell._constructor->_provideEnergy = ProvideEnergy_TransitiveCells;
                cell._usableEnergy = suffix == "transitive_denied" ? 2200 : 2500;
                fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0.75f);
                if (suffix == "supply_cap")
                {
                    auto& nested = *fixture.content._genomes.at(0)._genes.at(0)._nodes.at(0)._constructor;
                    nested._numBranches = 255;
                    nested._numConcatenations = std::numeric_limits<int>::max() - 1;
                    cell._usableEnergy = 60000000;
                    fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0.5f);
                }
                if (suffix == "infinite_supply")
                {
                    fixture.content._genomes.at(0)._genes.at(0)._nodes.at(0)._constructor->_numConcatenations = std::numeric_limits<int>::max();
                    cell._usableEnergy = 1000;
                    fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0.5f);
                }
                result.push_back(std::move(fixture));
            }
            for (bool unlimited : {false, true})
            {
                auto fixture = makeConstructor(unlimited ? "cohort_unlimited" : "cohort_finite");
                auto prototype = fixture.content._objects.at(0);
                fixture.content._objects.clear();
                fixture.content._creatures.at(0)._numCells = 512;
                fixture.worldSize = {256, 256};
                fixture.parameters.externalEnergy.value = unlimited ? std::numeric_limits<float>::max() : 1000;
                for (int color = 0; color < MAX_COLORS; ++color)
                {
                    fixture.parameters.externalEnergyInflowForConstructor.value[color] = float(color + 1);
                }
                for (int i = 0; i < 512; ++i)
                {
                    auto object = prototype;
                    object._id = i + 1;
                    object._pos = {20.0f + float(i % 32) * 6, 20.0f + float(i / 32) * 6};
                    object._color = i % MAX_COLORS;
                    fixture.content._objects.push_back(std::move(object));
                }
                result.push_back(std::move(fixture));
            }
        }
        auto depotLimits = communicationCase("depot_transfer_limits");
        for (int i = 0; i < 8; ++i)
        {
            auto stored = i == 3 ? 499.5f : i == 4 || i == 5 ? 600.0f : i == 6 ? 3.0f : 0.0f;
            auto limit = i == 2 ? 1.25f : i == 3 || i == 5 ? 1000.0f : 200.0f;
            auto values = idle;
            values.at(0) = i == 6 ? -0.1f : i == 7 ? 0.09999f : 0.1f;
            auto object = networkActor(i + 1, {20.0f + 3 * float(i), 40}, DepotDesc().storageLimit(limit).storedUsableEnergy(stored), values);
            object.getCellRef()._usableEnergy = i == 0 ? 100.0f : i == 1 ? 100.5f : i == 6 ? 90.0f : 200.0f;
            object.getCellRef()._rawEnergy = 7;
            addActor(depotLimits, object);
        }
        result.push_back(depotLimits);
        auto depotActivation = communicationCase("depot_activation_timing");
        for (int i = 0; i < 5; ++i)
        {
            auto values = idle;
            values.at(0) = 1;
            auto object = networkActor(i + 1, {20.0f + 3 * float(i), 40}, DepotDesc(), values);
            object.getCellRef()._usableEnergy = 150;
            object.getCellRef()._cellState = i == 0 ? CellState_UnderConstruction : i == 1 ? CellState_BeingActivated : i == 4 ? CellState_Dying : CellState_Ready;
            object.getCellRef()._activationTime = i == 0 || i == 4 ? 0 : 1;
            object._isStatic = i == 3;
            addActor(depotActivation, object);
        }
        result.push_back(depotActivation);
        auto depotTelemetry = communicationCase("depot_neural_energy_order");
        auto depotObject = networkActor(1, {20, 40}, DepotDesc(), idle);
        depotObject.getCellRef()._usableEnergy = 150;
        depotObject.getCellRef()._neuralNetwork.weight(0, NEURAL_NET_OUTPUTS + TelemetryInputs::Energy, 1).bias(0, -1);
        addActor(depotTelemetry, depotObject);
        result.push_back(depotTelemetry);
        auto depotSharing = communicationCase("depot_sharing_order");
        auto depositing = idle;
        depositing.at(0) = 1;
        auto donor = networkActor(1, {20, 40}, BaseDesc(), idle);
        donor.getCellRef()._usableEnergy = 200;
        addActor(depotSharing, donor);
        addActor(depotSharing, networkActor(2, {21, 40}, DepotDesc(), depositing));
        depotSharing.content.addConnection(1, 2);
        result.push_back(depotSharing);
        auto basicCommunication = communicationCase("communication_basic_routes");
        addActor(basicCommunication, networkActor(1, {20, 40}, senderType(), payload));
        addActor(basicCommunication, networkActor(2, {22, 40}, receiverType(), idle));
        addActor(basicCommunication, networkActor(3, {20, 44}, receiverType(), idle));
        result.push_back(basicCommunication);
        auto infiniteCommunication = basicCommunication;
        infiniteCommunication.name = "communication_infinite_routes";
        infiniteCommunication.content._objects.at(0).getCellRef()._neuralNetwork.bias(3, -0.5f);
        infiniteCommunication.content._objects.at(0).getCellRef()._neuralActivity._signals.at(3) = -0.5f;
        infiniteCommunication.content._objects.at(2).getCellRef()._neuralNetwork.bias(3, DistanceSignal::encode(10));
        infiniteCommunication.content._objects.at(2).getCellRef()._neuralActivity._signals.at(3) = DistanceSignal::encode(10);
        result.push_back(infiniteCommunication);
        auto closestCommunication = communicationCase("communication_closest_priority");
        addActor(closestCommunication, networkActor(1, {20, 40}, senderType(), payload));
        auto alternate = payload;
        alternate.at(2) = -0.5f;
        alternate.at(3) = DistanceSignal::encode(50);
        alternate.at(4) = 0.6f;
        addActor(closestCommunication, networkActor(2, {30, 40}, senderType(), alternate));
        addActor(closestCommunication, networkActor(3, {25, 40}, receiverType(), idle));
        result.push_back(closestCommunication);
        auto existingCommunication = closestCommunication;
        existingCommunication.name = "communication_existing_closer";
        existingCommunication.content._objects.at(2).getCellRef()._neuralNetwork.bias(3, DistanceSignal::encode(10));
        existingCommunication.content._objects.at(2).getCellRef()._neuralActivity._signals.at(3) = DistanceSignal::encode(10);
        result.push_back(existingCommunication);
        auto lineageCommunication = communicationCase("communication_color_lineage");
        addActor(lineageCommunication, networkActor(1, {20, 40}, senderType(), payload).color(2), 7);
        addActor(lineageCommunication, networkActor(2, {20, 42}, senderType(), alternate).color(3), 8);
        addActor(lineageCommunication, networkActor(3, {22, 40}, receiverType(1 << 2, LineageRestriction_RelatedLineage), idle), 7);
        addActor(lineageCommunication, networkActor(4, {22, 42}, receiverType(1 << 3, LineageRestriction_RelatedLineage), idle), 7);
        addActor(lineageCommunication, networkActor(5, {22, 44}, receiverType(1 << 3, LineageRestriction_UnrelatedLineage), idle), 7);
        addActor(lineageCommunication, networkActor(6, {22, 46}, receiverType(0), idle), 7);
        result.push_back(lineageCommunication);
        auto sameCreatureCommunication = communicationCase("communication_same_creature");
        sameCreatureCommunication.content.addCreature({networkActor(1, {20, 40}, senderType(), payload), networkActor(2, {22, 40}, receiverType(), idle)});
        result.push_back(sameCreatureCommunication);
        auto waitingCommunication = basicCommunication;
        waitingCommunication.name = "communication_sender_readiness";
        waitingCommunication.content._objects.at(0).getCellRef()._activationTime = 7;
        result.push_back(waitingCommunication);
        auto unreadyCommunication = basicCommunication;
        unreadyCommunication.name = "communication_unready_receiver";
        unreadyCommunication.content._objects.at(1).getCellRef()._cellState = CellState_UnderConstruction;
        unreadyCommunication.content._objects.at(1).getCellRef()._activationTime = 100;
        result.push_back(unreadyCommunication);
        auto frontCommunication = communicationCase("communication_front_initialization");
        auto missingSender = networkActor(1, {20, 40}, senderType(), payload);
        missingSender.getCellRef()._frontAngle.reset();
        addActor(frontCommunication, missingSender);
        addActor(frontCommunication, networkActor(2, {22, 40}, receiverType(), idle));
        addActor(frontCommunication, networkActor(3, {70, 40}, senderType(), payload));
        auto missingReceiver = networkActor(4, {72, 40}, receiverType(), idle);
        missingReceiver.getCellRef()._frontAngle.reset();
        addActor(frontCommunication, missingReceiver);
        result.push_back(frontCommunication);
        auto onewayCommunication = communicationCase("communication_oneway_angles");
        onewayCommunication.worldSize = {256, 128};
        auto angles = std::vector<float>{95, 105, -95, -105};
        for (int i = 0; i < 4; ++i)
        {
            auto source = payload;
            source.at(1) = 0;
            auto x = 20.0f + 40 * float(i);
            auto angle = angles.at(i) * Const::DegToRad;
            addActor(onewayCommunication, networkActor(2 * i + 1, {x, 40}, senderType(8, true), source));
            addActor(onewayCommunication, networkActor(2 * i + 2, {x + std::sin(angle) * 5, 40 - std::cos(angle) * 5}, receiverType(), idle));
        }
        result.push_back(onewayCommunication);
        auto referenceCommunication = communicationCase("communication_reference_angles");
        auto north = payload;
        north.at(1) = 0;
        north.at(3) = 0;
        auto angledSender = networkActor(1, {20, 40}, senderType(), north);
        angledSender.getCellRef()._frontAngle = 30;
        referenceCommunication.content.addCreature({angledSender, networkActor(2, {21, 40}, BaseDesc(), idle)});
        auto angledReceiver = networkActor(3, {24, 40}, receiverType(), idle);
        angledReceiver.getCellRef()._frontAngle = 15;
        referenceCommunication.content.addCreature({angledReceiver, networkActor(4, {24, 41}, BaseDesc(), idle)});
        referenceCommunication.content.addCreature({networkActor(5, {70, 40}, senderType(), north), networkActor(6, {70, 40}, BaseDesc(), idle)});
        referenceCommunication.content.addCreature({networkActor(7, {74, 40}, receiverType(), idle), networkActor(8, {74, 40}, BaseDesc(), idle)});
        for (int id : {1, 3, 5, 7})
        {
            referenceCommunication.content.addConnection(id, id + 1);
        }
        result.push_back(referenceCommunication);
        auto bucketCommunication = communicationCase("communication_periodic_zero_bucket");
        auto infinitePayload = payload;
        infinitePayload.at(3) = 0;
        addActor(bucketCommunication, networkActor(1, {0.1f, 20}, senderType(1), infinitePayload));
        addActor(bucketCommunication, networkActor(2, {127.9f, 20}, receiverType(), idle));
        addActor(bucketCommunication, networkActor(3, {20.99f, 40.99f}, senderType(0), infinitePayload));
        addActor(bucketCommunication, networkActor(4, {20.01f, 40.01f}, receiverType(), idle));
        addActor(bucketCommunication, networkActor(5, {40.99f, 60.99f}, senderType(0), infinitePayload));
        addActor(bucketCommunication, networkActor(6, {41.01f, 60.99f}, receiverType(), idle));
        result.push_back(bucketCommunication);
        auto movingCommunication = communicationCase("communication_moving_bucket_timing");
        for (int i = 0; i < 3; ++i)
        {
            auto x = 20.1f + 40 * float(i);
            auto movingSender = networkActor(2 * i + 1, {x, 40}, senderType(1), payload);
            auto movingReceiver = networkActor(2 * i + 2, {x + (i == 1 ? 1.0f : 2.0f), 40}, receiverType(), idle);
            movingSender._vel = {i == 2 ? 10.0f : 0, 0};
            movingReceiver._vel = {i == 0 ? -10.0f : i == 1 ? 10.0f : 0, 0};
            addActor(movingCommunication, movingSender);
            addActor(movingCommunication, movingReceiver);
        }
        result.push_back(movingCommunication);
        auto overlappingCommunication = communicationCase("communication_overlapping_receivers");
        addActor(overlappingCommunication, networkActor(1, {20.1f, 40.1f}, senderType(), payload));
        for (int i = 0; i < 6; ++i)
        {
            addActor(overlappingCommunication, networkActor(i + 2, {22.1f, 40.1f}, receiverType(), idle));
        }
        result.push_back(overlappingCommunication);
        auto tiedCommunication = communicationCase("communication_tied_senders");
        tiedCommunication.deterministic = false;
        tiedCommunication.snapshotSteps = {0, 1, 7};
        addActor(tiedCommunication, networkActor(1, {20, 40}, senderType(), payload));
        auto tiedPayload = alternate;
        tiedPayload.at(3) = 0.5f;
        addActor(tiedCommunication, networkActor(2, {24, 40}, senderType(), tiedPayload));
        addActor(tiedCommunication, networkActor(3, {22, 40}, receiverType(), idle));
        result.push_back(tiedCommunication);
        auto receiverCohort = communicationCase("communication_receiver_cohort");
        receiverCohort.worldSize = {256, 128};
        receiverCohort.snapshotSteps = {0, 1, 7};
        addActor(receiverCohort, networkActor(1, {64, 64}, senderType(50), infinitePayload));
        for (int i = 0; i < 256; ++i)
        {
            addActor(receiverCohort, networkActor(i + 2, {56.25f + float(i % 16), 56.25f + float(i / 16)}, receiverType(), idle));
        }
        result.push_back(receiverCohort);
        auto sensorCase = [&](std::string const& name, SensorDesc const& sensor)
        {
            auto fixture = communicationCase(name);
            addActor(fixture, networkActor(1, {30, 30}, sensor, idle));
            addActor(fixture, networkActor(2, {34, 30}, BaseDesc(), idle));
            return fixture;
        };
        result.push_back(sensorCase("sensor_near_creature", SensorDesc()));
        result.push_back(sensorCase("sensor_reject_color", SensorDesc().mode(DetectCreatureDesc().restrictToColors(2))));
        result.push_back(sensorCase("sensor_reject_size", SensorDesc().mode(DetectCreatureDesc().minNumCells(2))));
        result.push_back(sensorCase("sensor_reject_related_lineage", SensorDesc().mode(DetectCreatureDesc().restrictToLineage(LineageRestriction_UnrelatedLineage))));
        auto unrelatedSensor = sensorCase("sensor_accept_unrelated_lineage", SensorDesc().mode(DetectCreatureDesc().restrictToLineage(LineageRestriction_UnrelatedLineage)));
        unrelatedSensor.content._creatures.at(1)._lineageId = 8;
        result.push_back(unrelatedSensor);
        result.push_back(sensorCase("sensor_max_range", SensorDesc().maxRange(2)));
        result.push_back(sensorCase("sensor_manual_not_triggered", SensorDesc().autoTrigger(false)));
        auto thresholdSensor = sensorCase("sensor_manual_threshold", SensorDesc().autoTrigger(false));
        thresholdSensor.content._objects.at(0).getCellRef()._neuralNetwork._biases.at(0) = 0.1f;
        result.push_back(thresholdSensor);
        auto periodicSensor = sensorCase("sensor_periodic_near", SensorDesc());
        periodicSensor.content._objects.at(0)._pos.x = 127;
        periodicSensor.content._objects.at(1)._pos.x = 1;
        result.push_back(periodicSensor);
        for (int mode = 0; mode < 3; ++mode)
        {
            auto sensorMode = mode == 0 ? SensorModeDesc(DetectEnergyDesc()) : mode == 1 ? SensorModeDesc(DetectSolidDesc()) : SensorModeDesc(DetectFreeCellDesc());
            result.push_back(sensorCase("sensor_empty_mode_" + std::to_string(mode), SensorDesc().mode(sensorMode)));
        }
        auto relocatingSensor = sensorCase("sensor_cached_creature_relocation", SensorDesc().mode(DetectCreatureDesc().restrictToColors(0)).minRange(20).maxRange(20));
        relocatingSensor.snapshotSteps = {0, 1};
        relocatingSensor.content._objects.at(1)._pos = {50, 30};
        auto& relocationCell = relocatingSensor.content._objects.at(0).getCellRef();
        std::get<SensorDesc>(relocationCell._cellType)._lastMatch = SensorLastMatchDesc()
            .creatureIdPart(std::uint16_t(relocatingSensor.content._creatures.at(1)._id)).pos({50, 30});
        relocationCell._neuralNetwork._biases.at(0) = -1;
        result.push_back(relocatingSensor);
        auto movingSensor = sensorCase("sensor_old_bucket_timing", SensorDesc().maxRange(10));
        movingSensor.parameters.timestepSize.value = 1;
        movingSensor.content._objects.at(1)._vel = {20, 0};
        movingSensor.snapshotSteps = {0, 1};
        result.push_back(movingSensor);
        for (auto const& [name, mode, occluded] : std::vector<std::tuple<std::string, SensorMode, bool>>{
            {"sensor_sampling_energy_cohort", SensorMode_DetectEnergy, false},
            {"sensor_sampling_free_cohort", SensorMode_DetectFreeCell, false},
            {"sensor_sampling_creature_cohort", SensorMode_DetectCreature, false},
            {"sensor_sampling_solid_cohort", SensorMode_DetectSolid, false},
            {"sensor_sampling_occluded_energy", SensorMode_DetectEnergy, true},
            {"sensor_sampling_occluded_free", SensorMode_DetectFreeCell, true},
            {"sensor_sampling_occluded_creature", SensorMode_DetectCreature, true}})
        {
            auto fixture = communicationCase(name);
            fixture.deterministic = false;
            fixture.worldSize = {1024, 512};
            fixture.snapshotSteps = {0, 1};
            fixture.parameters.particleTransformationAllowed.value = false;
            fixture.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e6f);
            int nextId = 1;
            for (int group = 0; group < 128; ++group)
            {
                auto base = RealVector2D{float(group % 16) * 64, float(group / 16) * 64};
                SensorModeDesc sensorMode = mode == SensorMode_DetectEnergy ? SensorModeDesc(DetectEnergyDesc().minDensity(1.5f))
                    : mode == SensorMode_DetectFreeCell ? SensorModeDesc(DetectFreeCellDesc().minDensity(0.5f).restrictToColors(8))
                    : mode == SensorMode_DetectSolid ? SensorModeDesc(DetectSolidDesc()) : SensorModeDesc(DetectCreatureDesc());
                addActor(fixture, networkActor(nextId++, {base.x + 28, base.y + 28}, SensorDesc().mode(sensorMode).maxRange(32).tagForAttackers(false), idle));
                if (mode == SensorMode_DetectEnergy)
                {
                    fixture.content._energies.push_back(EnergyDesc().id(nextId++).pos({base.x + 44, base.y + 28}).energy(128));
                }
                else
                {
                    std::vector<ObjectDesc> targets;
                    for (int y = 24; y < 32; ++y)
                    {
                        for (int x = 40; x < 48; ++x)
                        {
                            auto position = RealVector2D{base.x + float(x), base.y + float(y)};
                            if (mode == SensorMode_DetectCreature)
                            {
                                targets.push_back(networkActor(nextId++, position, BaseDesc(), idle));
                            }
                            else
                            {
                                auto type = mode == SensorMode_DetectSolid ? ObjectTypeDesc(SolidDesc()) : ObjectTypeDesc(FreeCellDesc().energy(100));
                                fixture.content._objects.push_back(ObjectDesc().id(nextId++).pos(position).stiffness(0)
                                    .color(mode == SensorMode_DetectFreeCell ? 3 : 0).type(type));
                            }
                        }
                    }
                    if (!targets.empty())
                    {
                        fixture.content.addCreature(targets, CreatureDesc().lineageId(7));
                    }
                }
                if (occluded)
                {
                    for (int y = 16; y <= 40; ++y)
                    {
                        fixture.content._objects.push_back(ObjectDesc().id(nextId++).pos({base.x + 36, base.y + float(y)}).stiffness(0).type(SolidDesc()));
                    }
                }
            }
            result.push_back(std::move(fixture));
        }
        auto attackerCase = [&](std::string const& name, bool creatureTarget)
        {
            auto fixture = communicationCase(name);
            fixture.snapshotSteps = {0, 1, 7};
            auto values = idle;
            values.at(0) = 1;
            auto type = AttackerDesc().mode(creatureTarget ? AttackerModeDesc(AttackCreatureDesc()) : AttackerModeDesc(AttackFreeCellDesc()));
            auto attacker = networkActor(1, {20, 20}, type, values);
            if (creatureTarget)
            {
                fixture.content.addCreature({attacker, networkActor(2, {19, 20}, SensorDesc(), idle)}, CreatureDesc().lineageId(7));
                addActor(fixture, networkActor(3, {21.5f, 20}, BaseDesc(), idle));
            }
            else
            {
                addActor(fixture, attacker);
                fixture.content._objects.push_back(ObjectDesc().id(2).pos({21.5f, 20}).stiffness(0).type(FreeCellDesc().energy(100)));
            }
            return fixture;
        };
        result.push_back(attackerCase("attacker_free_transfer", false));
        result.push_back(attackerCase("attacker_creature_transfer", true));
        auto freeRollback = attackerCase("attacker_free_exact_rollback", false);
        freeRollback.parameters.attackerStrength.value = 1;
        result.push_back(freeRollback);
        auto fullCreature = attackerCase("attacker_creature_full_withdrawal", true);
        fullCreature.parameters.attackerStrength.value = 1;
        fullCreature.snapshotSteps = {0, 1};
        result.push_back(fullCreature);
        auto blockedColor = attackerCase("attacker_free_color_filter", false);
        std::get<AttackerDesc>(blockedColor.content._objects.at(0).getCellRef()._cellType)._mode = AttackFreeCellDesc().restrictToColors(2);
        result.push_back(blockedColor);
        auto absentTag = attackerCase("attacker_requires_current_tag", true);
        std::get<SensorDesc>(absentTag.content._objects.at(1).getCellRef()._cellType)._tagForAttackers = false;
        result.push_back(absentTag);
        auto offspring = attackerCase("attacker_offspring_protection", true);
        offspring.content._creatures.at(1)._ancestorId = offspring.content._creatures.at(0)._id;
        result.push_back(offspring);
        auto lineage = attackerCase("attacker_lineage_protection", true);
        lineage.parameters.attackerRelatedLineageProtection.value = ColorVector<float>::uniform(1);
        result.push_back(lineage);
        auto protections = attackerCase("attacker_size_food_lineage", true);
        protections.content._creatures.at(1)._numCells = 10;
        protections.parameters.attackerSizeProtection.baseValue = 0.5f;
        protections.parameters.attackerRelatedLineageProtection.value = ColorVector<float>::uniform(0.25f);
        protections.parameters.attackerFoodChainColorMatrix.baseValue = ColorMatrix<float>::uniform(0.4f);
        result.push_back(protections);
        auto pools = attackerCase("attacker_depot_reserved_priority", true);
        pools.content._objects.at(2).getCellRef()._cellType = DepotDesc().storedUsableEnergy(15);
        pools.content._objects.at(2).getCellRef()._constructor = ConstructorDesc().reservedEnergy(5);
        pools.content._objects.at(2).getCellRef()._usableEnergy = 80;
        pools.snapshotSteps = {0, 1};
        result.push_back(pools);
        auto defended = attackerCase("attacker_passive_defenders", true);
        defended.content._objects.at(0)._color = 2;
        defended.content._objects.at(2)._color = 3;
        defended.content._objects.at(2).getCellRef()._cellType = DefenderDesc();
        auto defender = networkActor(4, {23, 20}, DefenderDesc(), idle).isStatic(true);
        defender.getCellRef()._creatureId = defended.content._creatures.at(1)._id;
        defended.content._objects.push_back(defender);
        defended.content._creatures.at(1)._numCells = 2;
        defended.content.addConnection(3, 4);
        defended.parameters.defenderAntiAttackerStrength.value[2] = 1;
        defended.parameters.defenderAntiAttackerStrength.value[3] = 99;
        result.push_back(defended);
        auto freeStatic = attackerCase("attacker_static_target", false);
        freeStatic.content._objects.at(1)._isStatic = true;
        result.push_back(freeStatic);
        auto periodicAttack = attackerCase("attacker_unwrapped_periodic_distance", false);
        periodicAttack.content._objects.at(0)._pos.x = 127;
        periodicAttack.content._objects.at(1)._pos.x = 1;
        result.push_back(periodicAttack);
        auto rawGate = attackerCase("attacker_raw_threshold", false);
        rawGate.content._objects.at(0).getCellRef()._rawEnergy = 2;
        result.push_back(rawGate);
        auto unaffordable = attackerCase("attacker_unaffordable_cost", false);
        unaffordable.parameters.attackerEnergyCost.baseValue = ColorVector<float>::uniform(101);
        result.push_back(unaffordable);
        for (auto const& [name, moving, routed, factor, limit] : std::vector<std::tuple<std::string, bool, bool, float, float>>{
            {"attacker_cost_cohort", false, false, 0, 1.0e6f},
            {"attacker_cost_moving", true, false, 0, 1.0e6f},
            {"attacker_cost_source", false, true, 0, 1.0e6f},
            {"attacker_cost_backflow", false, false, 0.25f, 1.0e6f},
            {"attacker_cost_backflow_cap", false, false, 0.25f, 327},
            {"attacker_cost_full_backflow", false, false, 1, 1.0e6f},
            {"attacker_cost_full_backflow_cap", false, false, 1, 1287}})
        {
            auto fixture = communicationCase(name);
            fixture.deterministic = false;
            fixture.worldSize = {1024, 512};
            fixture.snapshotSteps = {0, 1};
            fixture.parameters.attackerRadius.value = ColorVector<float>::uniform(0);
            fixture.parameters.attackerEnergyCost.baseValue = ColorVector<float>::uniform(5);
            fixture.parameters.externalEnergy.value = 7;
            fixture.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
            fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(factor);
            fixture.parameters.externalEnergyBackflowLimit.value = limit;
            fixture.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e6f);
            fixture.parameters.particleTransformationAllowed.value = false;
            if (routed)
            {
                fixture.parameters.numSources = 1;
                fixture.parameters.sourcePosition.sourceValues[0] = {512, 256};
                fixture.parameters.sourceShapeType.sourceValues[0] = SourceShapeType_Rectangular;
                fixture.parameters.sourceRectangularRect.sourceValues[0] = {0, 0};
                fixture.parameters.sourceRelativeStrength.sourceValues[0].value = 1;
                fixture.parameters.sourceRadiationAngle.sourceValues[0] = {.value = 90, .enabled = true};
            }
            auto values = idle;
            values.at(0) = 1;
            for (int i = 0; i < 512; ++i)
            {
                auto actor = networkActor(i + 1, {16 + float(i % 32) * 32, 16 + float(i / 32) * 32},
                    AttackerDesc().mode(AttackFreeCellDesc()), values).color(i % MAX_COLORS);
                if (moving)
                {
                    actor._vel = {0.4f, -0.3f};
                }
                addActor(fixture, actor);
            }
            result.push_back(std::move(fixture));
        }
        for (bool creatureTarget : {false, true})
        {
            auto fixture = communicationCase(creatureTarget ? "attacker_concurrent_creature" : "attacker_concurrent_free");
            fixture.deterministic = false;
            fixture.snapshotSteps = {0, 1};
            fixture.parameters.attackerStrength.value = 0.0001f;
            fixture.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
            fixture.parameters.attackerRadius.value = ColorVector<float>::uniform(3.5f);
            std::vector<ObjectDesc> actors;
            auto values = idle;
            values.at(0) = 1;
            for (int i = 0; i < 257; ++i)
            {
                actors.push_back(networkActor(i + 1, {20 + float(i % 8) * 0.02f, 20 + float(i / 8) * 0.02f},
                    AttackerDesc().mode(creatureTarget ? AttackerModeDesc(AttackCreatureDesc()) : AttackerModeDesc(AttackFreeCellDesc())), values));
            }
            if (creatureTarget)
            {
                actors.push_back(networkActor(258, {19, 20}, SensorDesc(), idle));
            }
            fixture.content.addCreature(actors, CreatureDesc().lineageId(7));
            if (creatureTarget)
            {
                auto target = networkActor(259, {22, 20}, BaseDesc(), idle).color(1);
                target.getCellRef()._usableEnergy = 10000;
                addActor(fixture, target);
            }
            else
            {
                fixture.content._objects.push_back(ObjectDesc().id(258).pos({22, 20}).stiffness(0).color(1).type(FreeCellDesc().energy(10000)));
            }
            result.push_back(std::move(fixture));
        }
        auto injectorCase = [&](std::string const& name)
        {
            auto fixture = communicationCase(name);
            fixture.snapshotSteps = {0, 1};
            fixture.parameters.injectorRadius.value = ColorVector<float>::uniform(3.5f);
            fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(0);
            fixture.parameters.externalEnergy.value = 7;
            fixture.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
            fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(1);
            fixture.parameters.externalEnergyBackflowLimit.value = 1.0e6f;
            auto values = idle;
            values.at(0) = 1;
            auto injector = networkActor(1, {20, 20}, InjectorDesc().geneIndex(2), values);
            fixture.content.addCreature({injector}, CreatureDesc().generation(7).lineageId(11).accumulatedMutations(13.25f)
                .accumulatedMutationsInLineage(2.5f).nextConstructionId(23),
                GenomeDesc().genes({GeneDesc(), GeneDesc(), GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
            auto target = networkActor(2, {22, 20}, BaseDesc(), idle);
            target.getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).geneIndex(0).currentOffspring(9)
                .lastConstructedCellId(3).reservedEnergy(17).numConcatenations(7).separation(true);
            fixture.content.addCreature({target, networkActor(3, {80, 80}, BaseDesc(), idle)}, CreatureDesc().lineageId(12), GenomeDesc());
            return fixture;
        };
        for (auto const& name : {"injector_clone_and_constructor_reset", "injector_not_constructor", "injector_static_target",
            "injector_resistant_target", "injector_own_creature", "injector_not_triggered", "injector_activation_countdown",
            "injector_under_construction", "injector_static_source", "injector_unready_target", "injector_raw_energy_independent",
            "injector_cost_backflow", "injector_unaffordable", "injector_layer_minimum", "injector_connected_defender",
            "injector_self_defender", "injector_invalid_gene", "injector_old_bucket_motion", "injector_unwrapped_periodic_distance",
            "injector_sensor_offspring_order"})
        {
            auto fixture = injectorCase(name);
            auto& source = fixture.content._objects.at(0);
            auto& target = fixture.content._objects.at(1);
            auto& targetCell = target.getCellRef();
            if (fixture.name == "injector_not_constructor")
            {
                targetCell._constructor.reset();
            }
            else if (fixture.name == "injector_static_target")
            {
                target._isStatic = true;
            }
            else if (fixture.name == "injector_resistant_target")
            {
                fixture.content._genomes.at(1)._resistanceToInjection = true;
            }
            else if (fixture.name == "injector_own_creature")
            {
                targetCell._creatureId = fixture.content._creatures.at(0)._id;
                fixture.content._creatures.at(0)._numCells = 2;
                fixture.content._creatures.at(1)._numCells = 1;
            }
            else if (fixture.name == "injector_not_triggered")
            {
                source.getCellRef()._neuralNetwork._biases.at(0) = 0.09f;
                source.getCellRef()._neuralActivity._signals.at(0) = 0.09f;
            }
            else if (fixture.name == "injector_activation_countdown")
            {
                source.getCellRef()._activationTime = 2;
            }
            else if (fixture.name == "injector_under_construction")
            {
                source.getCellRef()._cellState = CellState_UnderConstruction;
                source.getCellRef()._activationTime = 5;
                source.getCellRef()._headCell = false;
            }
            else if (fixture.name == "injector_static_source")
            {
                source._isStatic = true;
            }
            else if (fixture.name == "injector_unready_target")
            {
                targetCell._cellState = CellState_UnderConstruction;
                targetCell._activationTime = 5;
                targetCell._headCell = false;
            }
            else if (fixture.name == "injector_raw_energy_independent")
            {
                source.getCellRef()._rawEnergy = 2;
            }
            else if (fixture.name == "injector_cost_backflow" || fixture.name == "injector_unaffordable" || fixture.name == "injector_layer_minimum")
            {
                fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(fixture.name == "injector_unaffordable" ? 101.0f : 5.0f);
                if (fixture.name == "injector_layer_minimum")
                {
                    fixture.parameters.numLayers = 1;
                    fixture.parameters.layerPosition.layerValues[0] = {20, 20};
                    fixture.parameters.minCellEnergy.layerValues[0].enabled = true;
                    fixture.parameters.minCellEnergy.layerValues[0].value = ColorVector<float>::uniform(96);
                }
            }
            else if (fixture.name == "injector_connected_defender" || fixture.name == "injector_self_defender")
            {
                source._color = 3;
                target._color = 8;
                targetCell._cellType = DefenderDesc().mode(DefenderMode_DefendAgainstInjector);
                fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(2);
                fixture.parameters.defenderAntiInjectorStrength.value[3] = 2;
                fixture.parameters.defenderAntiInjectorStrength.value[8] = 99;
                if (fixture.name == "injector_connected_defender")
                {
                    auto& defender = fixture.content._objects.at(2);
                    defender._color = 8;
                    defender._isStatic = true;
                    defender.getCellRef()._cellType = DefenderDesc().mode(DefenderMode_DefendAgainstInjector);
                    defender.getCellRef()._activationTime = 10;
                    fixture.content.addConnection(2, 3);
                }
            }
            else if (fixture.name == "injector_invalid_gene")
            {
                std::get<InjectorDesc>(source.getCellRef()._cellType)._geneIndex = 65535;
            }
            else if (fixture.name == "injector_old_bucket_motion")
            {
                target._pos.x = 25;
                target._vel.x = -30;
            }
            else if (fixture.name == "injector_unwrapped_periodic_distance")
            {
                source._pos.x = 127;
                target._pos.x = 1;
            }
            else if (fixture.name == "injector_sensor_offspring_order")
            {
                auto sensor = networkActor(4, {19, 20}, SensorDesc().maxRange(30), idle);
                auto values = idle;
                values.at(0) = 1;
                auto attacker = networkActor(5, {20, 19}, AttackerDesc().mode(AttackCreatureDesc()), values);
                for (auto actor : {sensor, attacker})
                {
                    actor.getCellRef()._creatureId = fixture.content._creatures.at(0)._id;
                    fixture.content._objects.push_back(std::move(actor));
                }
                fixture.content._creatures.at(0)._numCells = 3;
                fixture.parameters.attackerRadius.value = ColorVector<float>::uniform(3.5f);
            }
            result.push_back(std::move(fixture));
        }
        for (auto const& name : {"injector_single_target_live_readback", "injector_repeated_live_readback", "injector_repeated_resistance",
            "injector_repeated_cost_backflow", "injector_repeated_invalid_gene", "injector_repeated_budget_gate"})
        {
            auto fixture = injectorCase(name);
            fixture.content._objects.erase(fixture.content._objects.begin() + 2);
            fixture.content._objects.at(1).getCellRef()._constructor->_lastConstructedCellId.reset();
            fixture.content._creatures.at(1)._numCells = 1;
            if (fixture.name != "injector_single_target_live_readback")
            {
                fixture.snapshotSteps = {0, 1, 7, 13};
            }
            if (fixture.name == "injector_repeated_resistance")
            {
                fixture.content._genomes.at(0)._resistanceToInjection = true;
            }
            else if (fixture.name == "injector_repeated_cost_backflow" || fixture.name == "injector_repeated_budget_gate")
            {
                fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(
                    fixture.name == "injector_repeated_budget_gate" ? 40.0f : 5.0f);
            }
            else if (fixture.name == "injector_repeated_invalid_gene")
            {
                std::get<InjectorDesc>(fixture.content._objects.at(0).getCellRef()._cellType)._geneIndex = 65535;
            }
            result.push_back(std::move(fixture));
        }
        for (auto const& [name, count, resistant, cost] : std::vector<std::tuple<std::string, int, bool, float>>{
            {"injector_concurrent", 257, false, 0},
            {"injector_concurrent_cost_backflow", 257, false, 5},
            {"injector_concurrent_resistance", 128, true, 5}})
        {
            auto fixture = communicationCase(name);
            fixture.deterministic = false;
            fixture.snapshotSteps = {0, 1, 7};
            fixture.parameters.injectorRadius.value = ColorVector<float>::uniform(3.5f);
            fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(cost);
            fixture.parameters.externalEnergy.value = 7;
            fixture.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
            fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(1);
            fixture.parameters.externalEnergyBackflowLimit.value = 1.0e6f;
            fixture.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e6f);
            fixture.parameters.particleTransformationAllowed.value = false;
            auto values = idle;
            values.at(0) = 1;
            std::vector<ObjectDesc> actors;
            for (int i = 0; i < count; ++i)
            {
                actors.push_back(networkActor(i + 1, {20 + float(i % 8) * 0.02f, 20 + float(i / 8) * 0.02f},
                    InjectorDesc().geneIndex(i % 3), values));
            }
            fixture.content.addCreature(actors, CreatureDesc().generation(7).lineageId(11).accumulatedMutations(13.25f)
                .accumulatedMutationsInLineage(2.5f).nextConstructionId(23),
                GenomeDesc().resistanceToInjection(resistant).genes({GeneDesc(), GeneDesc(), GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
            auto target = networkActor(count + 1, {22, 20}, BaseDesc(), idle).color(1);
            target.getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).geneIndex(0).currentOffspring(9)
                .reservedEnergy(17).numConcatenations(7).separation(true);
            fixture.content.addCreature({target}, CreatureDesc().lineageId(12), GenomeDesc());
            result.push_back(std::move(fixture));
        }
        for (auto const& [name, moving, routed, factor, limit] : std::vector<std::tuple<std::string, bool, bool, float, float>>{
            {"injector_cost_cohort", false, false, 0, 1.0e6f},
            {"injector_cost_moving", true, false, 0, 1.0e6f},
            {"injector_cost_source", false, true, 0, 1.0e6f},
            {"injector_cost_partial_backflow", false, false, 0.25f, 1.0e6f},
            {"injector_cost_partial_cap", false, false, 0.25f, 327},
            {"injector_cost_full_backflow", false, false, 1, 1.0e6f},
            {"injector_cost_full_cap", false, false, 1, 1287}})
        {
            auto fixture = communicationCase(name);
            fixture.deterministic = false;
            fixture.worldSize = {1024, 512};
            fixture.snapshotSteps = {0, 1};
            fixture.parameters.injectorRadius.value = ColorVector<float>::uniform(3.5f);
            fixture.parameters.injectorEnergyCost.value = ColorVector<float>::uniform(5);
            fixture.parameters.externalEnergy.value = 7;
            fixture.parameters.externalEnergyInflowForSources.value = ColorVector<float>::uniform(0);
            fixture.parameters.externalEnergyBackflowFactor.value = ColorVector<float>::uniform(factor);
            fixture.parameters.externalEnergyBackflowLimit.value = limit;
            fixture.parameters.particleSplitEnergy.value = ColorVector<float>::uniform(1.0e6f);
            fixture.parameters.particleTransformationAllowed.value = false;
            if (routed)
            {
                fixture.parameters.numSources = 1;
                fixture.parameters.sourcePosition.sourceValues[0] = {512, 256};
                fixture.parameters.sourceShapeType.sourceValues[0] = SourceShapeType_Rectangular;
                fixture.parameters.sourceRectangularRect.sourceValues[0] = {0, 0};
                fixture.parameters.sourceRelativeStrength.sourceValues[0].value = 1;
                fixture.parameters.sourceRadiationAngle.sourceValues[0] = {.value = 90, .enabled = true};
            }
            auto values = idle;
            values.at(0) = 1;
            for (int i = 0; i < 512; ++i)
            {
                auto position = RealVector2D{16 + float(i % 32) * 32, 16 + float(i / 32) * 32};
                auto actor = networkActor(2 * i + 1, position, InjectorDesc().geneIndex(i % 3), values).color(i % MAX_COLORS);
                if (moving)
                {
                    actor._vel = {0.4f, -0.3f};
                }
                fixture.content.addCreature({actor}, CreatureDesc().generation(7).lineageId(11).accumulatedMutations(13.25f)
                    .accumulatedMutationsInLineage(2.5f).nextConstructionId(23),
                    GenomeDesc().genes({GeneDesc(), GeneDesc(), GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
                auto target = networkActor(2 * i + 2, {position.x + 2, position.y}, BaseDesc(), idle).color(1);
                target.getCellRef()._constructor = ConstructorDesc().autoTriggerInterval(std::nullopt).geneIndex(0).currentOffspring(9)
                    .reservedEnergy(17).numConcatenations(7).separation(true);
                fixture.content.addCreature({target}, CreatureDesc().lineageId(12), GenomeDesc());
            }
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"single", "continuation", "branches", "concatenations", "color", "reserved", "starved",
            "inflow", "transitive", "free", "memory", "homogeneous", "restart", "friction"})
        {
            auto fixture = decayCase("constructor_birth_" + suffix);
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef()._usableEnergy = suffix == "starved" || suffix == "inflow" ? 100 : 1000;
            host.getCellRef()._constructor = ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt);
            auto anchor = networkActor(2, {39, 40}, BaseDesc(), idle);
            auto nodes = std::vector<NodeDesc>{NodeDesc()};
            if (suffix == "continuation" || suffix == "branches" || suffix == "concatenations" || suffix == "homogeneous" || suffix == "restart")
            {
                nodes = {NodeDesc(), NodeDesc().referenceAngle(30), NodeDesc()};
            }
            auto& constructor = *host.getCellRef()._constructor;
            if (suffix == "branches")
            {
                constructor._numBranches = 2;
            }
            if (suffix == "concatenations")
            {
                constructor._numConcatenations = 2;
            }
            if (suffix == "color")
            {
                nodes.at(0)._color = 3;
                nodes.at(0)._cellType = DigestorGenomeDesc().rawEnergyConductivity(0.75f);
                fixture.parameters.normalCellEnergy.value[3] = 700;
            }
            if (suffix == "reserved")
            {
                host.getCellRef()._usableEnergy = 50;
                constructor._reservedEnergy = 100;
            }
            if (suffix == "inflow")
            {
                fixture.parameters.externalEnergy.value = 100;
                fixture.parameters.externalEnergyInflowForConstructor.value = ColorVector<float>::uniform(100);
                fixture.parameters.externalEnergyInflowThresholdFactor.value = ColorVector<float>::uniform(0);
            }
            if (suffix == "transitive" || suffix == "free")
            {
                nodes.at(0)._constructor = ConstructorGenomeDesc().geneIndex(2).autoTriggerInterval(std::nullopt);
                constructor._provideEnergy = suffix == "free" ? ProvideEnergy_Free : ProvideEnergy_TransitiveCells;
            }
            if (suffix == "memory")
            {
                auto memory = MemoryGenomeDesc().mode(SignalStorageGenomeDesc()).signalEntries({SignalEntryGenomeDesc().channels({0.5f, 0, 0, 0, 0, 0, 0, 0})});
                nodes = {NodeDesc().cellType(memory), NodeDesc().cellType(memory)};
            }
            if (suffix == "homogeneous")
            {
                nodes.at(0)._cellType = DepotGenomeDesc().storageLimit(123);
                nodes.at(1)._cellType = SensorGenomeDesc();
                nodes.at(1)._neuralNetwork.bias(0, 0.5f).weight(0, 0, NeuralNetWeight(0.25f));
            }
            if (suffix == "restart")
            {
                nodes.at(1)._restartConstruction = true;
            }
            if (suffix == "friction")
            {
                fixture.parameters.friction.baseValue = 0.125f;
                host._vel = {1, 0};
                anchor._vel = {1, 0};
            }
            auto gene = GeneDesc().nodes(nodes).stiffness(0.25f).connectionDistance(0.8f).homogeneousCellType(suffix == "homogeneous");
            fixture.content = ContentDesc().addCreature({host, anchor}, CreatureDesc().nextConstructionId(17),
                GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), gene, GeneDesc().nodes({NodeDesc(), NodeDesc()})}));
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = {0, 1, 7, 13, 19, 25, 37};
            result.push_back(fixture);
        }
        for (std::string const suffix : {"root", "branches", "concatenations", "separation", "single_separation", "nonroot_separation", "blocked", "free"})
        {
            auto fixture = decayCase("constructor_offspring_" + suffix);
            auto active = idle;
            active.at(0) = 1;
            auto constructor = ConstructorDesc().geneIndex(suffix == "nonroot_separation" ? 1 : 0).autoTriggerInterval(std::nullopt);
            constructor._separation = suffix == "separation" || suffix == "single_separation" || suffix == "nonroot_separation";
            constructor._numBranches = suffix == "branches" ? 2 : 1;
            constructor._numConcatenations = suffix == "concatenations" ? 2 : 1;
            constructor._provideEnergy = suffix == "free" ? ProvideEnergy_Free : ProvideEnergy_CellOnly;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef()._usableEnergy = 1000;
            host.getCellRef()._constructor = constructor;
            std::vector<ObjectDesc> objects{host, networkActor(2, {39, 40}, BaseDesc(), idle)};
            if (suffix == "blocked")
            {
                for (int i = 1; i < MAX_OBJECT_CONNECTIONS; ++i)
                {
                    auto angle = float(i) * 3.14159265358979323846f / 3.0f;
                    objects.push_back(networkActor(i + 2, {40 - std::cos(angle), 40 - std::sin(angle)}, BaseDesc(), idle));
                }
            }
            auto nodes = std::vector<NodeDesc>(suffix == "single_separation" || suffix == "blocked" ? 1 : suffix == "root" || suffix == "free" ? 3 : 2);
            auto gene = GeneDesc().nodes(nodes).stiffness(0.25f).connectionDistance(0.8f);
            auto genes = suffix == "nonroot_separation" ? std::vector<GeneDesc>{GeneDesc().nodes({NodeDesc()}), gene} : std::vector<GeneDesc>{gene};
            fixture.content = ContentDesc().addCreature(objects,
                CreatureDesc().generation(7).lineageId(11).accumulatedMutations(13.25f).accumulatedMutationsInLineage(2.5f).nextConstructionId(17),
                GenomeDesc().genes(genes));
            for (int i = 1; i < objects.size(); ++i)
            {
                fixture.content.addConnection(1, i + 1);
            }
            fixture.snapshotSteps = {0, 1, 7, 13, 19};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"copy_root", "copy_memory", "copy_separation", "copy_shared", "copy_lineage", "copy_in_progress",
            "neurons", "connections", "activation"})
        {
            auto fixture = decayCase("constructor_genome_" + suffix);
            auto stochastic = suffix == "neurons" || suffix == "connections" || suffix == "activation";
            fixture.deterministic = !stochastic;
            fixture.parameters.newLineageThreshold.value = stochastic ? 1000 : 0.25f;
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef()._usableEnergy = 1000;
            host.getCellRef()._constructor = ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt).separation(suffix == "copy_separation");
            auto nodes = std::vector<NodeDesc>(stochastic ? 256 : suffix == "copy_root" ? 3 : 2);
            if (suffix == "copy_memory")
            {
                nodes.at(0)._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                    .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
            }
            auto genome = GenomeDesc().name("Genome allocation reference").genes({GeneDesc().name("Root gene").nodes(nodes).stiffness(0.25f).connectionDistance(0.8f)});
            if (suffix == "neurons")
            {
                genome._mutationRates._neuronMutations.at(0).nodeProbability(1).weightChangeSigma(0.15f).biasChangeSigma(0.1f).actfnChangeProbability(0);
            }
            if (suffix == "connections")
            {
                genome._mutationRates._connectionMutations.at(0).nodeProbability(1).valueChangeSigma(0.1f);
            }
            if (suffix == "activation")
            {
                for (auto& rate : genome._mutationRates._neuronMutations)
                {
                    rate.nodeProbability(1).weightChangeSigma(0).biasChangeSigma(0).actfnChangeProbability(1);
                }
            }
            auto creature = CreatureDesc().mutationState(suffix == "copy_in_progress" ? MutationState_MutationInProgress : MutationState_NotMutated)
                .generation(7).lineageId(11).accumulatedMutations(3).accumulatedMutationsInLineage(suffix == "copy_lineage" ? 1.0f : 0.125f).nextConstructionId(17);
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)}, creature, genome);
            fixture.content.addConnection(1, 2);
            if (suffix == "copy_shared")
            {
                auto passive = fixture.content._creatures.at(0);
                passive._id = 10;
                passive._mutationState = MutationState_Mutated;
                passive._nextConstructionId = 23;
                fixture.content._creatures.push_back(passive);
                for (int i = 0; i < 2; ++i)
                {
                    auto object = networkActor(11 + i, {80 + float(i), 80}, BaseDesc(), idle);
                    object.getCellRef()._creatureId = 10;
                    fixture.content._objects.push_back(object);
                }
                fixture.content.addConnection(11, 12);
            }
            fixture.snapshotSteps = stochastic ? std::vector<int>{0, 1} : std::vector<int>{0, 1, 7, 13};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"disconnected", "injector", "memory", "shared", "void_constructor", "all_reachable"})
        {
            auto fixture = decayCase("constructor_genome_prune_" + suffix);
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
            auto constructor = [](int target)
            {
                return ConstructorGenomeDesc().geneIndex(target).autoTriggerInterval(std::nullopt);
            };
            auto genes = std::vector<GeneDesc>{
                GeneDesc().nodes({NodeDesc(), NodeDesc().constructor(constructor(2))}),
                GeneDesc().nodes({NodeDesc().constructor(constructor(3))}),
                GeneDesc().nodes({NodeDesc(), NodeDesc().constructor(constructor(0))}),
                GeneDesc().nodes({NodeDesc().constructor(constructor(1))})};
            if (suffix == "injector")
            {
                genes.at(0)._nodes.at(0)._cellType = InjectorGenomeDesc().geneIndex(1);
                genes.at(2)._nodes.at(0)._cellType = InjectorGenomeDesc().geneIndex(2);
            }
            if (suffix == "memory")
            {
                for (int i : {1, 2})
                {
                    genes.at(i)._nodes.at(0)._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                        .signalEntries({SignalEntryGenomeDesc().channels({i == 1 ? 0.25f : 0.75f, 0, 0, 0, 0, 0, 0, 0})});
                }
            }
            if (suffix == "void_constructor")
            {
                genes.at(2)._nodes = {NodeDesc().cellType(VoidGenomeDesc()).constructor(constructor(3))};
                genes.at(3)._nodes = {NodeDesc()};
            }
            if (suffix == "all_reachable")
            {
                genes.at(0)._nodes.at(1)._constructor = constructor(1);
                genes.at(1)._nodes.at(0)._constructor = constructor(2);
                genes.at(2)._nodes.at(1)._constructor = constructor(3);
                genes.at(3)._nodes.at(0)._constructor = constructor(0);
            }
            for (int i = 0; i < int(genes.size()); ++i)
            {
                auto& gene = genes.at(i);
                gene._name = "Prune gene " + std::to_string(i);
                gene._stiffness = 0.25f + 0.125f * i;
                gene._connectionDistance = 0.8f;
                for (auto& node : gene._nodes)
                {
                    node._neuralNetwork.bias(0, 0.125f * i);
                }
            }
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), GenomeDesc().name("Pruning reference").genes(genes));
            fixture.content.addConnection(1, 2);
            if (suffix == "shared")
            {
                auto passive = fixture.content._creatures.at(0);
                passive._id = 10;
                passive._mutationState = MutationState_Mutated;
                fixture.content._creatures.push_back(passive);
                for (int i = 0; i < 2; ++i)
                {
                    auto object = networkActor(11 + i, {80 + float(i), 80}, BaseDesc(), idle);
                    object.getCellRef()._creatureId = 10;
                    fixture.content._objects.push_back(object);
                }
                fixture.content.addConnection(11, 12);
            }
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"void_triangle", "void_remove", "root_replace", "void_fallback", "homogeneous", "cycle", "separation",
            "budget", "budget_cap", "budget_infinite"})
        {
            auto fixture = decayCase("constructor_genome_graph_" + suffix);
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(suffix == "budget_cap" ? 200000000.0f : 1000.0f)
                .constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt)
                    .provideEnergy(suffix.starts_with("budget") ? ProvideEnergy_TransitiveCells : ProvideEnergy_CellOnly));
            auto constructor = [](int target)
            {
                return ConstructorGenomeDesc().geneIndex(target).autoTriggerInterval(std::nullopt);
            };
            std::vector<GeneDesc> genes;
            if (suffix == "void_triangle")
            {
                auto nodes = std::vector<NodeDesc>(15);
                for (int index : {3, 8, 12})
                {
                    nodes.at(index)._cellType = VoidGenomeDesc();
                }
                nodes.at(5)._constructor = constructor(0);
                nodes.at(9)._constructor = constructor(0);
                nodes.at(9)._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                    .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
                genes = {GeneDesc().shape(ConstructorShape_Triangle).nodes(nodes)};
            }
            if (suffix == "void_remove")
            {
                genes = {GeneDesc().nodes({NodeDesc(), NodeDesc().constructor(constructor(1))}),
                    GeneDesc().nodes({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()})};
            }
            if (suffix == "root_replace" || suffix == "void_fallback" || suffix == "homogeneous")
            {
                auto gene = GeneDesc().nodes({NodeDesc(), NodeDesc().cellType(VoidGenomeDesc()), NodeDesc()});
                genes = {gene};
                if (suffix == "root_replace")
                {
                    genes.push_back(GeneDesc().nodes({NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                        .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})}))}));
                }
                if (suffix == "void_fallback")
                {
                    genes.push_back(gene);
                }
                if (suffix == "homogeneous")
                {
                    genes.at(0)._homogeneousCellType = true;
                }
            }
            if (suffix == "cycle")
            {
                genes = {GeneDesc().nodes({NodeDesc(), NodeDesc().constructor(constructor(1))}),
                    GeneDesc().nodes({NodeDesc().constructor(constructor(2))}),
                    GeneDesc().nodes({NodeDesc().constructor(constructor(1)), NodeDesc().constructor(constructor(0))})};
            }
            if (suffix == "separation")
            {
                auto node = [&](int target)
                {
                    return NodeDesc().constructor(constructor(target).separation(true).numBranches(7));
                };
                genes = {GeneDesc().nodes({NodeDesc(), node(1), node(3), node(1)}), GeneDesc().nodes({node(2)}),
                    GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc()})};
            }
            if (suffix.starts_with("budget"))
            {
                auto supplied = constructor(1).provideEnergy(ProvideEnergyGenome_TransitiveCells);
                if (suffix == "budget_cap")
                {
                    supplied = supplied.numBranches(255).numConcatenations(1000000);
                }
                if (suffix == "budget_infinite")
                {
                    supplied = supplied.separation(true).numBranches(7).numConcatenations(std::numeric_limits<int>::max());
                }
                genes = {GeneDesc().nodes({NodeDesc().constructor(supplied)}),
                    GeneDesc().nodes({NodeDesc().constructor(constructor(1)), NodeDesc()})};
            }
            for (int i = 0; i < int(genes.size()); ++i)
            {
                auto& gene = genes.at(i);
                gene._name = "Graph gene " + std::to_string(i);
                gene._stiffness = 0.25f + 0.125f * i;
                gene._connectionDistance = 0.8f;
                for (auto& node : gene._nodes)
                {
                    node._neuralNetwork.bias(0, 0.125f * i);
                }
            }
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), GenomeDesc().name("Gene graph reference").genes(genes));
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"to_void", "homogeneous", "homogeneous_memory", "homogeneous_hidden", "restore", "probability", "short", "lineage"})
        {
            auto fixture = decayCase("constructor_genome_void_" + suffix);
            fixture.deterministic = suffix != "restore" && suffix != "probability";
            fixture.parameters.newLineageThreshold.value = suffix == "lineage" ? 0.25f : 1000;
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
            auto constructor = [](int target)
            {
                return ConstructorGenomeDesc().geneIndex(target).autoTriggerInterval(std::nullopt);
            };
            auto memory = []
            {
                return NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                    .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})}));
            };
            std::vector<GeneDesc> genes;
            if (suffix == "to_void" || suffix == "lineage")
            {
                genes = {GeneDesc().shape(ConstructorShape_Triangle).nodes({NodeDesc(),
                    NodeDesc().cellType(DepotGenomeDesc().storageLimit(999)).constructor(constructor(0)), NodeDesc()})};
            }
            if (suffix == "homogeneous")
            {
                genes = {GeneDesc().homogeneousCellType(true).nodes({NodeDesc(), memory().constructor(constructor(0)),
                    NodeDesc().cellType(DepotGenomeDesc().storageLimit(999)).constructor(constructor(0)), NodeDesc()})};
            }
            if (suffix == "homogeneous_memory")
            {
                genes = {GeneDesc().homogeneousCellType(true).nodes({memory(), NodeDesc().cellType(DepotGenomeDesc().storageLimit(321))
                    .constructor(constructor(0)), NodeDesc().cellType(VoidGenomeDesc())})};
            }
            if (suffix == "homogeneous_hidden")
            {
                genes = {GeneDesc().homogeneousCellType(true).nodes({NodeDesc(), memory().constructor(constructor(0)), NodeDesc()})};
            }
            if (suffix == "restore" || suffix == "probability")
            {
                auto nodes = std::vector<NodeDesc>(4098, NodeDesc().cellType(VoidGenomeDesc()).constructor(constructor(0)));
                nodes.at(0) = NodeDesc();
                nodes.back() = memory();
                if (suffix == "probability")
                {
                    for (int i = 2; i < 4097; i += 2)
                    {
                        nodes.at(i)._cellType = DepotGenomeDesc().storageLimit(999);
                    }
                }
                genes = {GeneDesc().homogeneousCellType(true).nodes(nodes)};
            }
            if (suffix == "short")
            {
                genes = {GeneDesc().nodes({NodeDesc().constructor(constructor(1))}),
                    GeneDesc().nodes({NodeDesc(), NodeDesc().constructor(constructor(0))})};
            }
            for (int i = 0; i < int(genes.size()); ++i)
            {
                genes.at(i)._name = "Void gene " + std::to_string(i);
                genes.at(i)._stiffness = 0.25f;
                genes.at(i)._connectionDistance = 0.8f;
            }
            auto genome = GenomeDesc().name("Void mutation reference").genes(genes);
            genome._mutationRates._voidMutation._nodeProbability = suffix == "homogeneous_memory" || suffix == "homogeneous_hidden"
                ? 0.0f : suffix == "probability" ? 0.5f : 1.0f;
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), genome);
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = suffix.starts_with("homogeneous") ? std::vector<int>{0, 1, 7} : std::vector<int>{0, 1};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"full", "partial", "void_only", "lineage", "births"})
        {
            auto fixture = decayCase("constructor_genome_cell_type_" + suffix);
            fixture.deterministic = suffix == "void_only" || suffix == "lineage";
            fixture.parameters.newLineageThreshold.value = suffix == "lineage" ? 0.25f : 1000;
            auto active = idle;
            active.at(0) = 1;
            auto constructor = [](int target)
            {
                return ConstructorGenomeDesc().geneIndex(target).autoTriggerInterval(std::nullopt);
            };
            auto count = suffix == "full" || suffix == "partial" ? 1 + 13 * 512 : suffix == "births" ? 1 : 2;
            std::vector<GeneDesc> genes;
            for (int i = 0; i < count; ++i)
            {
                NodeDesc node;
                if (suffix == "births")
                {
                    node = NodeDesc();
                }
                else
                {
                    node._constructor = constructor((i + 1) % count);
                    auto type = i == 0 || count == 2 ? CellType_Void : (i - 1) / 512;
                    switch (type)
                    {
                    case CellType_Base: node._cellType = BaseGenomeDesc(); break;
                    case CellType_Depot: node._cellType = DepotGenomeDesc().storageLimit(999); break;
                    case CellType_Sensor: node._cellType = SensorGenomeDesc(); break;
                    case CellType_Generator: node._cellType = GeneratorGenomeDesc(); break;
                    case CellType_Attacker: node._cellType = AttackerGenomeDesc(); break;
                    case CellType_Injector: node._cellType = InjectorGenomeDesc(); break;
                    case CellType_Muscle: node._cellType = MuscleGenomeDesc(); break;
                    case CellType_Defender: node._cellType = DefenderGenomeDesc(); break;
                    case CellType_Reconnector: node._cellType = ReconnectorGenomeDesc(); break;
                    case CellType_Detonator: node._cellType = DetonatorGenomeDesc(); break;
                    case CellType_Digestor: node._cellType = DigestorGenomeDesc(); break;
                    case CellType_Memory:
                        node._cellType = MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                            .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})});
                        break;
                    case CellType_Communicator: node._cellType = CommunicatorGenomeDesc(); break;
                    case CellType_Void: node._cellType = VoidGenomeDesc(); break;
                    }
                }
                genes.push_back(GeneDesc().name("Cell type gene " + std::to_string(i)).nodes({node}).stiffness(0.25f).connectionDistance(0.8f)
                    .homogeneousCellType(suffix == "partial" && i % 2 == 0));
            }
            auto genome = GenomeDesc().name("Cell type mutation reference").genes(genes);
            genome._mutationRates._cellTypeMutation._nodeProbability = suffix == "partial" ? 0.5f : 1.0f;
            fixture.content = ContentDesc();
            auto sources = suffix == "births" ? 128 : 1;
            for (int i = 0; i < sources; ++i)
            {
                auto position = suffix == "births" ? RealVector2D{8 + float(i % 16) * 7, 8 + float(i / 16) * 14} : RealVector2D{40, 40};
                auto host = networkActor(2 * i + 1, position, BaseDesc(), active);
                host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
                fixture.content.addCreature({host, networkActor(2 * i + 2, {position.x - 1, position.y}, BaseDesc(), idle)},
                    CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                        .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), genome);
                fixture.content.addConnection(2 * i + 1, 2 * i + 2);
            }
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"full", "partial", "binary", "lineage", "unaffected"})
        {
            auto fixture = decayCase("constructor_genome_cell_mode_" + suffix);
            fixture.deterministic = suffix != "full" && suffix != "partial";
            fixture.parameters.newLineageThreshold.value = suffix == "lineage" ? 0.25f : 1000;
            auto profiles = cellModeProfiles();
            std::vector<NodeDesc> nodes{NodeDesc().cellType(VoidGenomeDesc())};
            for (auto const& profile : profiles)
            {
                auto type = NodeDesc().cellType(profile).getCellType();
                auto binary = type == CellType_Generator || type == CellType_Attacker || type == CellType_Defender || type == CellType_Communicator;
                auto unaffected = type == CellType_Base || type == CellType_Depot || type == CellType_Injector
                    || type == CellType_Detonator || type == CellType_Digestor;
                if (suffix == "unaffected" && !unaffected)
                {
                    continue;
                }
                if ((suffix == "binary" || suffix == "lineage") && !unaffected && !binary)
                {
                    continue;
                }
                auto count = unaffected || (suffix != "full" && suffix != "partial") ? 1 : 512;
                nodes.insert(nodes.end(), count, NodeDesc().cellType(profile));
            }
            std::vector<GeneDesc> genes;
            for (int i = 0; i < int(nodes.size()); ++i)
            {
                auto node = nodes.at(i).constructor(ConstructorGenomeDesc().geneIndex((i + 1) % nodes.size()).autoTriggerInterval(std::nullopt));
                genes.push_back(GeneDesc().name("Cell mode gene " + std::to_string(i)).nodes({node}).stiffness(0.25f).connectionDistance(0.8f));
            }
            auto genome = GenomeDesc().name("Cell mode mutation reference").genes(genes);
            genome._mutationRates._cellTypeModeMutation._nodeProbability = suffix == "partial" ? 0.5f : 1.0f;
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), genome);
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"enum_full", "enum_double", "enum_partial", "enum_bits", "numeric_full", "numeric_partial", "numeric_second", "memory", "memory_clamp"})
        {
            auto fixture = decayCase("constructor_genome_cell_properties_" + suffix);
            fixture.deterministic = false;
            fixture.parameters.newLineageThreshold.value = 1000;
            auto profiles = cellModeProfiles();
            auto depot = suffix == "numeric_partial" || suffix == "numeric_second";
            auto memory = suffix == "memory" || suffix == "memory_clamp";
            if (depot)
            {
                profiles = {DepotGenomeDesc().storageLimit(500)};
            }
            else if (memory)
            {
                std::erase_if(profiles, [](auto const& profile) { return NodeDesc().cellType(profile).getCellType() != CellType_Memory; });
            }
            else if (suffix == "numeric_full")
            {
                profiles.at(1) = DepotGenomeDesc().storageLimit(500);
            }
            std::vector<NodeDesc> nodes{NodeDesc().cellType(VoidGenomeDesc())};
            auto samples = depot ? 2048 : memory ? 512 : suffix == "numeric_full" ? 256 : 128;
            for (auto const& profile : profiles)
            {
                nodes.insert(nodes.end(), samples, NodeDesc().cellType(profile));
            }
            std::vector<GeneDesc> genes;
            for (int i = 0; i < int(nodes.size()); ++i)
            {
                auto node = nodes.at(i).constructor(ConstructorGenomeDesc().geneIndex((i + 1) % nodes.size()).autoTriggerInterval(std::nullopt));
                genes.push_back(GeneDesc().name("Cell property gene " + std::to_string(i)).nodes({node}).stiffness(0.25f).connectionDistance(0.8f));
            }
            auto genome = GenomeDesc().name("Cell property mutation reference").genes(genes);
            auto rate = CellTypePropertiesMutationDesc().nodeProbability(suffix == "enum_partial" || suffix == "numeric_partial" ? 0.5f : 1.0f)
                .valueChangeSigma(suffix.starts_with("enum_") ? 0.0f : depot ? 0.05f : memory ? (suffix == "memory" ? 2.0f : 64.0f) : 0.1f)
                .enumChangeProbability(suffix.starts_with("enum_") ? (suffix == "enum_bits" ? 0.5f : 1.0f) : 0.0f);
            genome._mutationRates._cellTypePropertiesMutations.at(suffix == "numeric_second" ? 1 : 0) = rate;
            if (suffix == "enum_double")
            {
                genome._mutationRates._cellTypePropertiesMutations.at(1) = rate;
            }
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), genome);
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (bool inflow : {false, true})
        {
            auto fixture = decayCase(inflow ? "constructor_genome_divergent_inflow" : "constructor_genome_divergent");
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(inflow ? 300 : 1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt)
                .lastConstructedCellId(50).provideEnergy(inflow ? ProvideEnergy_TransitiveCells : ProvideEnergy_CellOnly));
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().nextConstructionId(17), GenomeDesc().name("Parent genome")
                    .genes({GeneDesc().name("Parent gene").nodes({NodeDesc(), NodeDesc()}).stiffness(0.25f).connectionDistance(0.8f)}));
            auto parentId = fixture.content._creatures.at(0)._id;
            auto memory = NodeDesc().cellType(MemoryGenomeDesc().mode(SignalStorageGenomeDesc())
                .signalEntries({SignalEntryGenomeDesc().channels({0.75f, 0, 0, 0, 0, 0, 0, 0})}));
            memory._neuralNetwork.bias(0, 0.75f);
            if (inflow)
            {
                memory._constructor = ConstructorGenomeDesc().geneIndex(1);
                fixture.parameters.externalEnergy.value = 300;
                fixture.parameters.externalEnergyInflowForConstructor.value[0] = 300;
                fixture.parameters.externalEnergyInflowOnlyForFirstOffspring.value[0] = true;
                fixture.parameters.externalEnergyInflowThresholdFactor.value[0] = 0.5f;
            }
            auto finalNode = NodeDesc();
            finalNode._neuralNetwork.bias(0, 0.5f);
            auto genes = std::vector<GeneDesc>{GeneDesc().name("Offspring gene").nodes({NodeDesc(), memory, finalNode})
                .stiffness(0.6f).connectionDistance(1.25f)};
            if (inflow)
            {
                genes.push_back(GeneDesc().name("Supplied gene").nodes({NodeDesc(), NodeDesc()}));
            }
            fixture.content._genomes.push_back(GenomeDesc().id(70).name("Offspring genome").genes(genes));
            fixture.content._creatures.push_back(CreatureDesc().id(60).genomeId(70).numCells(1).ancestorId(parentId).nextConstructionId(18));
            auto last = networkActor(50, {40.5f, 40}, BaseDesc(), idle);
            last.getCellRef().creatureId(60).geneIndex(0).nodeIndex(0).constructionId(17).cellState(CellState_UnderConstruction).headCell(true);
            fixture.content._objects.push_back(last);
            fixture.content.addConnection(1, 2);
            fixture.content.addConnection(1, 50);
            fixture.snapshotSteps = {0, 1, 7, 13};
            result.push_back(std::move(fixture));
        }
        for (std::string const suffix : {"geometry_enum", "geometry_stiffness", "geometry_clamp", "geometry_single", "geometry_double",
            "customization_forced", "customization_blocked", "customization_unused"})
        {
            auto fixture = decayCase("constructor_genome_" + suffix);
            auto geometry = suffix.starts_with("geometry_");
            fixture.deterministic = !geometry;
            fixture.parameters.newLineageThreshold.value = 1000;
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
            auto count = geometry ? (suffix == "geometry_enum" || suffix == "geometry_stiffness" ? 512 : 256) : 2;
            auto nodes = geometry ? (suffix == "geometry_single" ? 1 : suffix == "geometry_enum" || suffix == "geometry_double" ? 4 : 2) : 3;
            std::vector<GeneDesc> genes;
            for (int i = 0; i < count; ++i)
            {
                auto values = std::vector<NodeDesc>(nodes);
                values.at(nodes - 1)._constructor = ConstructorGenomeDesc().geneIndex((i + 1) % count).autoTriggerInterval(std::nullopt);
                if (!geometry)
                {
                    for (auto& value : values)
                    {
                        value._color = suffix == "customization_blocked" ? 9 : suffix == "customization_unused" ? 2 : 0;
                    }
                }
                genes.push_back(GeneDesc().name("Mutation gene " + std::to_string(i)).nodes(values)
                    .shape(suffix == "geometry_enum" || suffix == "geometry_single" ? i % ConstructorShape_Count : ConstructorShape_Segment)
                    .stiffness(0.5f).connectionDistance(0.8f));
            }
            auto genome = GenomeDesc().name("Geometry and customization reference").genes(genes);
            if (geometry)
            {
                auto sigma = suffix == "geometry_stiffness" ? 0.1f : suffix == "geometry_clamp" ? 10.0f : 0.0f;
                auto probability = suffix == "geometry_stiffness" || suffix == "geometry_clamp" ? 0.0f : 1.0f;
                genome._mutationRates._geometryMutations.at(0).geneProbability(1).valueChangeSigma(sigma).enumChangeProbability(probability);
                if (suffix == "geometry_double")
                {
                    genome._mutationRates._geometryMutations.at(1).geneProbability(1).valueChangeSigma(0).enumChangeProbability(1);
                }
            }
            else
            {
                genome._mutationRates._customizationMutation._genomeProbability = 1;
                fixture.parameters.customizationTransitionMatrix.value = ColorMatrix<bool>::uniform(false);
                if (suffix == "customization_forced")
                {
                    fixture.parameters.customizationTransitionMatrix.value[0][0] = true;
                    fixture.parameters.customizationTransitionMatrix.value[0][7] = true;
                    fixture.parameters.normalCellEnergy.value[7] = 700;
                }
                else if (suffix == "customization_blocked")
                {
                    fixture.parameters.customizationTransitionMatrix.value[9][9] = true;
                }
                else
                {
                    fixture.parameters.customizationTransitionMatrix.value[0][7] = true;
                }
            }
            fixture.content = ContentDesc().addCreature({host, networkActor(2, {39, 40}, BaseDesc(), idle)},
                CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).accumulatedMutations(3)
                    .accumulatedMutationsInLineage(0.125f).nextConstructionId(17), genome);
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        {
            auto fixture = decayCase("constructor_genome_customization_cohort");
            fixture.content = ContentDesc();
            fixture.worldSize = {1024, 1024};
            fixture.deterministic = false;
            fixture.parameters.newLineageThreshold.value = 1000;
            auto active = idle;
            active.at(0) = 1;
            auto genome = GenomeDesc().name("Customization cohort").genes({GeneDesc().name("Cohort gene")
                .nodes({NodeDesc().color(0), NodeDesc().color(2), NodeDesc().color(0), NodeDesc().color(2)}).stiffness(0.5f).connectionDistance(0.8f)});
            genome._mutationRates._customizationMutation._genomeProbability = 1;
            for (int i = 0; i < 512; ++i)
            {
                auto x = 16 + float(i % 32) * 32;
                auto y = 16 + float(i / 32) * 32;
                auto host = networkActor(2 * i + 1, {x, y}, BaseDesc(), active);
                host.getCellRef().usableEnergy(1000).constructor(ConstructorDesc().geneIndex(0).autoTriggerInterval(std::nullopt));
                fixture.content.addCreature({host, networkActor(2 * i + 2, {x - 1, y}, BaseDesc(), idle)},
                    CreatureDesc().mutationState(MutationState_NotMutated).generation(7).lineageId(11).nextConstructionId(17), genome);
                fixture.content.addConnection(2 * i + 1, 2 * i + 2);
            }
            fixture.snapshotSteps = {0, 1};
            result.push_back(std::move(fixture));
        }
        for (int shape = 0; shape < ConstructorShape_Count; ++shape)
        {
            auto fixture = decayCase("constructor_geometry_shape_" + std::to_string(shape));
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef()._usableEnergy = 1000;
            host.getCellRef()._constructor = ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt).provideEnergy(ProvideEnergy_Free);
            auto anchor = networkActor(2, {39, 40}, BaseDesc(), idle);
            fixture.content = ContentDesc().addCreature({host, anchor}, CreatureDesc().nextConstructionId(17),
                GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes(std::vector<NodeDesc>(24)).shape(shape).stiffness(1).connectionDistance(1)}));
            fixture.content.addConnection(1, 2);
            fixture.snapshotSteps.clear();
            for (int step = 0; step <= 241; ++step)
            {
                fixture.snapshotSteps.push_back(step);
            }
            result.push_back(fixture);
        }
        for (std::string const suffix : {"full_source", "crossing", "nonpivot_muscle", "failed_pair"})
        {
            auto fixture = decayCase("constructor_geometry_" + suffix);
            auto active = idle;
            active.at(0) = 1;
            auto host = networkActor(1, {40, 40}, BaseDesc(), active);
            host.getCellRef()._usableEnergy = 1000;
            host.getCellRef()._constructor = ConstructorDesc().geneIndex(1).autoTriggerInterval(std::nullopt).provideEnergy(ProvideEnergy_Free);
            auto anchor = networkActor(2, {39, 40}, BaseDesc(), idle);
            fixture.content = ContentDesc().addCreature({host, anchor}, CreatureDesc().nextConstructionId(17),
                GenomeDesc().genes({GeneDesc().nodes({NodeDesc()}), GeneDesc().nodes({NodeDesc()}).stiffness(0).connectionDistance(1)}));
            fixture.content.addConnection(1, 2);
            if (suffix == "full_source")
            {
                for (int i = 0; i < 5; ++i)
                {
                    fixture.content._objects.push_back(ObjectDesc().id(i + 3).pos({40 + float(i), 42}).stiffness(0).type(SolidDesc()));
                    fixture.content.addConnection(1, i + 3);
                }
            }
            else if (suffix == "crossing")
            {
                fixture.content._objects.push_back(ObjectDesc().id(3).pos({40.25f, 39.5f}).stiffness(0).type(SolidDesc()));
                fixture.content._objects.push_back(ObjectDesc().id(4).pos({40.25f, 40.5f}).stiffness(0).type(SolidDesc()));
                fixture.content.addConnection(3, 4);
            }
            else if (suffix == "nonpivot_muscle")
            {
                auto& neighbor = fixture.content._objects.at(1);
                neighbor.getCellRef()._cellType = MuscleDesc().mode(ManualBendingDesc().initialAngle(45));
                neighbor.getCellRef()._frontAngle = 17;
                neighbor._connections = {ConnectionDesc().objectId(3).distance(1).angleFromPrevious(180),
                    ConnectionDesc().objectId(1).distance(1).angleFromPrevious(180)};
                fixture.content._objects.push_back(networkActor(3, {39, 39}, BaseDesc(), idle).connections({ConnectionDesc().objectId(2).distance(1).angleFromPrevious(360)}));
                fixture.content._objects.back().getCellRef()._creatureId = fixture.content._creatures.at(0)._id;
                ++fixture.content._creatures.at(0)._numCells;
            }
            else
            {
                fixture.content._objects.at(0).getCellRef()._constructor->_constructionAngle = -150;
                fixture.content._objects.at(1)._pos = {40, 39};
                fixture.content._objects.push_back(networkActor(3, {41, 40}, BaseDesc(), idle));
                fixture.content._objects.back().getCellRef()._creatureId = fixture.content._creatures.at(0)._id;
                ++fixture.content._creatures.at(0)._numCells;
                fixture.content.addConnection(1, 3);
                fixture.content._objects.at(0)._connections.at(0)._angleFromPrevious = 360;
                fixture.content._objects.at(0)._connections.at(1)._angleFromPrevious = 0;
            }
            fixture.snapshotSteps = {0, 1, 7, 13};
            result.push_back(fixture);
        }
        for (auto& fixture : result)
        {
            canonicalizeMetadataIds(fixture.content);
        }
        return result;
    }

    boost::json::array captureState(ContentDesc const& content, bool initial, bool includeInjectionData, bool includeConstructorData, bool includeBirthData)
    {
        std::vector<ObjectDesc const*> objects;
        for (auto const& object : content._objects)
        {
            objects.push_back(&object);
        }
        std::ranges::sort(objects, {}, [](auto const* object) { return object->_id; });
        boost::json::array result;
        for (auto const* object : objects)
        {
            float energy = 0;
            float usableEnergy = 0;
            int age = 0;
            switch (object->getObjectType())
            {
            case ObjectType_Solid:
                energy = object->getSolidRef()._energy;
                break;
            case ObjectType_Fluid:
                energy = object->getFluidRef()._energy;
                break;
            case ObjectType_FreeCell:
                energy = object->getFreeCellRef()._energy;
                age = object->getFreeCellRef()._age;
                break;
            case ObjectType_Cell:
                energy = object->getCellRef()._rawEnergy;
                usableEnergy = object->getCellRef()._usableEnergy;
                age = object->getCellRef()._age;
                break;
            }
            boost::json::array connections;
            for (auto const& connection : object->_connections)
            {
                connections.emplace_back(boost::json::object{
                    {"target", connection._objectId},
                    {"distance", connection._distance},
                    {"angle", connection._angleFromPrevious}});
            }
            result.emplace_back(boost::json::object{
                {"id", object->_id},
                {"type", object->getObjectType()},
                {"color", object->_color},
                {"static", object->_isStatic},
                {"stiffness", object->_stiffness},
                {"energy", energy},
                {"usableEnergy", usableEnergy},
                {"age", age},
                {"position", boost::json::array{object->_pos.x, object->_pos.y}},
                {"velocity", boost::json::array{object->_vel.x, object->_vel.y}},
                {"connections", std::move(connections)}});
            if (object->getObjectType() == ObjectType_Cell)
            {
                auto const& cell = object->getCellRef();
                result.back().as_object()["cell"] = boost::json::object{
                    {"state", cell._cellState}, {"activationTime", cell._activationTime}, {"lastUpdate", cell._lastUpdate},
                    {"headUpdateId", cell._headUpdateId}, {"headCell", cell._headCell}, {"creatureId", cell._creatureId},
                    {"frontAngle", cell._frontAngle ? boost::json::value(*cell._frontAngle) : boost::json::value(nullptr)}};
                boost::json::array signals;
                boost::json::array memory;
                for (auto value : cell._neuralActivity._signals)
                {
                    signals.emplace_back(value);
                }
                for (auto value : cell._neuralActivity._memory)
                {
                    memory.emplace_back(value);
                }
                result.back().as_object()["neural"] = boost::json::object{
                    {"signals", std::move(signals)}, {"memory", std::move(memory)}, {"highlight", cell._highlightIntensity},
                    {"event", cell._event}, {"eventCounter", cell._eventCounter},
                    {"eventPosition", boost::json::array{cell._eventPos.x, cell._eventPos.y}}};
                if (includeBirthData)
                {
                    boost::json::array weights;
                    boost::json::array biases;
                    boost::json::array functions;
                    boost::json::array connectionWeights;
                    for (auto weight : cell._neuralNetwork._weights)
                    {
                        weights.emplace_back(weight.getValue());
                    }
                    for (auto bias : cell._neuralNetwork._biases)
                    {
                        biases.emplace_back(bias);
                    }
                    for (auto function : cell._neuralNetwork._activationFunctions)
                    {
                        functions.emplace_back(function);
                    }
                    for (auto weight : cell._neuralNetwork._connectionWeights)
                    {
                        connectionWeights.emplace_back(weight);
                    }
                    result.back().as_object()["birth"] = boost::json::object{{"geneIndex", cell._geneIndex}, {"nodeIndex", cell._nodeIndex},
                        {"concatenation", cell._concatenationIndex}, {"branch", cell._branchIndex}, {"constructionId", cell._constructionId},
                        {"cellType", cell.getCellType()}, {"weights", std::move(weights)}, {"biases", std::move(biases)},
                        {"activationFunctions", std::move(functions)}, {"connectionWeights", std::move(connectionWeights)}};
                }
                if (cell.getCellType() == CellType_Generator)
                {
                    auto const& generator = std::get<GeneratorDesc>(cell._cellType);
                    auto period = generator.getMode() == GeneratorMode_SquareSignal ? std::get<SquareSignalDesc>(generator._mode)._period
                                                                                  : std::get<SawtoothSignalDesc>(generator._mode)._period;
                    result.back().as_object()["generator"] = boost::json::object{
                        {"mode", generator.getMode()}, {"additive", generator._additive}, {"minimum", generator._minValue},
                        {"maximum", generator._maxValue}, {"offset", generator._timeOffset}, {"period", period}, {"pulses", generator._numPulses}};
                }
                if (cell.getCellType() == CellType_Depot)
                {
                    auto const& depot = std::get<DepotDesc>(cell._cellType);
                    result.back().as_object()["depot"] = boost::json::object{{"limit", depot._storageLimit}, {"stored", depot._storedUsableEnergy}};
                }
                if (cell._constructor)
                {
                    result.back().as_object()["reservedEnergy"] = cell._constructor->_reservedEnergy;
                    if (includeConstructorData)
                    {
                        auto const& constructor = *cell._constructor;
                        result.back().as_object()["construction"] = boost::json::object{
                            {"autoInterval", std::uint32_t(constructor._autoTriggerInterval.value_or(0))}, {"angle", constructor._constructionAngle},
                            {"energyMode", constructor._provideEnergy}, {"separation", constructor._separation},
                            {"branches", std::uint8_t(constructor._numBranches)}, {"concatenations", constructor._numConcatenations}};
                    }
                    if (includeInjectionData)
                    {
                        auto const& constructor = *cell._constructor;
                        result.back().as_object()["constructor"] = boost::json::object{{"geneIndex", constructor._geneIndex},
                            {"offspring", constructor._currentOffspring}, {"lastChild", constructor._lastConstructedCellId
                                ? boost::json::value(*constructor._lastConstructedCellId) : boost::json::value(nullptr)}};
                    }
                }
                if (cell.getCellType() == CellType_Injector && includeInjectionData)
                {
                    result.back().as_object()["injector"] = boost::json::object{{"geneIndex", std::get<InjectorDesc>(cell._cellType)._geneIndex}};
                }
                if (cell.getCellType() == CellType_Attacker)
                {
                    auto const& attacker = std::get<AttackerDesc>(cell._cellType);
                    boost::json::object state{{"mode", attacker.getMode()}};
                    if (attacker.getMode() == AttackerMode_FreeCell)
                    {
                        state["colors"] = std::get<AttackFreeCellDesc>(attacker._mode)._restrictToColors;
                    }
                    result.back().as_object()["attacker"] = std::move(state);
                }
                if (cell.getCellType() == CellType_Void)
                {
                    result.back().as_object()["void"] = true;
                }
                if (cell.getCellType() == CellType_Reconnector)
                {
                    auto const& reconnector = std::get<ReconnectorDesc>(cell._cellType);
                    boost::json::object state{{"mode", reconnector.getMode()}};
                    if (reconnector.getMode() == ReconnectorMode_FreeCell)
                    {
                        state["colors"] = std::uint16_t(std::get<ReconnectFreeCellDesc>(reconnector._mode)._restrictToColors);
                    }
                    else if (reconnector.getMode() == ReconnectorMode_Creature)
                    {
                        auto const& mode = std::get<ReconnectCreatureDesc>(reconnector._mode);
                        state["colors"] = std::uint16_t(mode._restrictToColors);
                        state["minimum"] = std::uint32_t(mode._minNumCells.value_or(0));
                        state["maximum"] = std::uint32_t(mode._maxNumCells.value_or(0));
                        state["lineage"] = mode._restrictToLineage;
                    }
                    result.back().as_object()["reconnector"] = std::move(state);
                }
                if (cell.getCellType() == CellType_Detonator)
                {
                    auto const& detonator = std::get<DetonatorDesc>(cell._cellType);
                    result.back().as_object()["detonator"] = boost::json::object{{"state", detonator._state}, {"countdown", detonator._countdown}};
                }
                if (cell.getCellType() == CellType_Muscle)
                {
                    auto const& muscle = std::get<MuscleDesc>(cell._cellType);
                    boost::json::object state{{"mode", muscle.getMode()},
                        {"lastMovement", boost::json::array{muscle._lastMovementX, muscle._lastMovementY}}};
                    std::visit([&](auto const& mode)
                    {
                        using Mode = std::decay_t<decltype(mode)>;
                        if constexpr (std::is_same_v<Mode, AutoBendingDesc> || std::is_same_v<Mode, ManualBendingDesc> || std::is_same_v<Mode, AngleBendingDesc>)
                        {
                            state["maxDeviation"] = mode._maxAngleDeviation;
                            state["initial"] = mode._initialAngle ? boost::json::value(*mode._initialAngle) : boost::json::value(nullptr);
                            if constexpr (std::is_same_v<Mode, AngleBendingDesc>)
                            {
                                state["ratio"] = mode._attractionRepulsionRatio;
                            }
                            else
                            {
                                state["ratio"] = mode._forwardBackwardRatio;
                            }
                            if constexpr (std::is_same_v<Mode, AutoBendingDesc>)
                            {
                                state["forward"] = mode._forward;
                            }
                            else if constexpr (std::is_same_v<Mode, ManualBendingDesc>)
                            {
                                state["lastDelta"] = mode._lastAngleDelta;
                            }
                        }
                        else if constexpr (std::is_same_v<Mode, AutoCrawlingDesc> || std::is_same_v<Mode, ManualCrawlingDesc>)
                        {
                            state["maxDeviation"] = mode._maxDistanceDeviation;
                            state["ratio"] = mode._forwardBackwardRatio;
                            state["initial"] = mode._initialDistance ? boost::json::value(*mode._initialDistance) : boost::json::value(nullptr);
                            state["lastActualDistance"] = mode._lastActualDistance;
                            if constexpr (std::is_same_v<Mode, AutoCrawlingDesc>)
                            {
                                state["forward"] = mode._forward;
                            }
                            else
                            {
                                state["lastDelta"] = mode._lastDistanceDelta;
                            }
                        }
                    }, muscle._mode);
                    result.back().as_object()["muscle"] = std::move(state);
                }
                if (cell.getCellType() == CellType_Defender)
                {
                    result.back().as_object()["defender"] = std::get<DefenderDesc>(cell._cellType)._mode;
                }
                if (cell.getCellType() == CellType_Sensor)
                {
                    auto const& sensor = std::get<SensorDesc>(cell._cellType);
                    boost::json::object state{{"mode", sensor.getMode()}, {"autoTrigger", sensor._autoTrigger}, {"tagForAttackers", sensor._tagForAttackers},
                        {"minRange", sensor._minRange}, {"maxRange", sensor._maxRange}};
                    if (sensor.getMode() == SensorMode_DetectEnergy)
                    {
                        state["minDensity"] = std::get<DetectEnergyDesc>(sensor._mode)._minDensity;
                    }
                    else if (sensor.getMode() == SensorMode_DetectFreeCell)
                    {
                        auto const& mode = std::get<DetectFreeCellDesc>(sensor._mode);
                        state["minDensity"] = mode._minDensity;
                        state["colors"] = mode._restrictToColors;
                    }
                    else if (sensor.getMode() == SensorMode_DetectCreature)
                    {
                        auto const& mode = std::get<DetectCreatureDesc>(sensor._mode);
                        state["minCells"] = mode._minNumCells.value_or(0);
                        state["maxCells"] = mode._maxNumCells.value_or(0);
                        state["colors"] = mode._restrictToColors;
                        state["lineage"] = mode._restrictToLineage;
                    }
                    state["lastMatch"] = sensor._lastMatch ? boost::json::value(boost::json::object{
                        {"creatureIdPart", sensor._lastMatch->_creatureIdPart},
                        {"position", boost::json::array{sensor._lastMatch->_pos.x, sensor._lastMatch->_pos.y}}}) : boost::json::value(nullptr);
                    result.back().as_object()["sensor"] = std::move(state);
                }
                if (cell.getCellType() == CellType_Communicator)
                {
                    auto const& communicator = std::get<CommunicatorDesc>(cell._cellType);
                    boost::json::object state{{"mode", communicator.getMode()}};
                    if (communicator.getMode() == CommunicatorMode_Sender)
                    {
                        auto const& sender = std::get<SenderDesc>(communicator._mode);
                        state["range"] = sender._range;
                        state["oneway"] = sender._oneway;
                    }
                    else
                    {
                        auto const& receiver = std::get<ReceiverDesc>(communicator._mode);
                        state["colors"] = receiver._restrictToColors;
                        state["lineage"] = receiver._restrictToLineage;
                    }
                    result.back().as_object()["communicator"] = std::move(state);
                }
                if (cell.getCellType() == CellType_Memory)
                {
                    auto const& memoryCell = std::get<MemoryDesc>(cell._cellType);
                    boost::json::object state{{"mode", memoryCell.getMode()}, {"mask", memoryCell._channelBitMask}};
                    auto unknownEntries = false;
                    if (memoryCell.getMode() == MemoryMode_SignalDelay)
                    {
                        auto const& delay = std::get<SignalDelayDesc>(memoryCell._mode);
                        state["delay"] = delay._delay;
                        state["initialized"] = delay._numSignalEntriesInitialized;
                        state["ring"] = delay._ringBufferIndex;
                        unknownEntries = !initial && delay._delay > 0 && memoryCell._signalEntries.size() == std::size_t(delay._delay)
                            && delay._numSignalEntriesInitialized < delay._delay;
                    }
                    else if (memoryCell.getMode() == MemoryMode_SignalRecorder)
                    {
                        auto const& recorder = std::get<SignalRecorderDesc>(memoryCell._mode);
                        state["readOnly"] = recorder._readOnly;
                        state["state"] = recorder._state;
                        state["written"] = recorder._numWrittenSignalEntries;
                        state["read"] = recorder._numReadSignalEntries;
                    }
                    else if (memoryCell.getMode() == MemoryMode_SignalStorage)
                    {
                        state["readOnly"] = std::get<SignalStorageDesc>(memoryCell._mode)._readOnly;
                    }
                    else
                    {
                        state["weight"] = std::get<SignalIntegratorDesc>(memoryCell._mode)._newSignalWeight;
                    }
                    boost::json::array entries;
                    std::size_t entryIndex = 0;
                    for (auto const& entry : memoryCell._signalEntries)
                    {
                        auto unknown = false;
                        if (unknownEntries)
                        {
                            auto const& delay = std::get<SignalDelayDesc>(memoryCell._mode);
                            auto firstWritten = (delay._ringBufferIndex + delay._delay - delay._numSignalEntriesInitialized) % delay._delay;
                            unknown = (int(entryIndex) + delay._delay - firstWritten) % delay._delay >= delay._numSignalEntriesInitialized;
                        }
                        if (unknown)
                        {
                            entries.emplace_back(nullptr);
                        }
                        else
                        {
                            boost::json::array channels;
                            for (auto value : entry._channels)
                            {
                                channels.emplace_back(value);
                            }
                            entries.emplace_back(std::move(channels));
                        }
                        ++entryIndex;
                    }
                    state["entries"] = std::move(entries);
                    result.back().as_object()["memory"] = std::move(state);
                }
            }
        }
        return result;
    }

    boost::json::object captureCellFunctionSettings(Case const& fixture)
    {
        auto colors = [](auto const& values)
        {
            boost::json::array result;
            for (int color = 0; color < MAX_COLORS; ++color)
            {
                result.emplace_back(values[color]);
            }
            return result;
        };
        auto const& parameters = fixture.parameters;
        boost::json::array decayLayers;
        for (int i = 0; i < parameters.numLayers; ++i)
        {
            auto const& position = parameters.layerPosition.layerValues[i];
            auto const& velocity = parameters.layerVelocity.layerValues[i];
            auto const& rectangle = parameters.layerCoreRect.layerValues[i];
            decayLayers.emplace_back(boost::json::object{
                {"position", boost::json::array{position.x, position.y}}, {"velocity", boost::json::array{velocity.x, velocity.y}},
                {"shape", parameters.layerShape.layerValues[i]}, {"radius", parameters.layerCoreRadius.layerValues[i]},
                {"rectangle", boost::json::array{rectangle.x, rectangle.y}}, {"fadeout", parameters.layerFadeoutRadius.layerValues[i]},
                {"opacity", parameters.layerOpacity.layerValues[i]},
                {"minimumEnabled", parameters.minCellEnergy.layerValues[i].enabled},
                {"probabilityEnabled", parameters.cellDeathProbability.layerValues[i].enabled},
                {"minimumEnergy", colors(parameters.minCellEnergy.layerValues[i].value)},
                {"probabilities", colors(parameters.cellDeathProbability.layerValues[i].value)}});
        }
        boost::json::object decay{{"minimumEnergy", colors(parameters.minCellEnergy.baseValue)},
            {"probabilities", colors(parameters.cellDeathProbability.baseValue)}, {"maxCellAge", colors(parameters.maxCellAge.value)},
            {"maxFreeCellAge", colors(parameters.freeCellMaxAge.value)}, {"layers", std::move(decayLayers)}};
        boost::json::array rates;
        boost::json::array digestors;
        boost::json::array attackRadii;
        boost::json::array attackCosts;
        boost::json::array foodChain;
        boost::json::array lineageProtection;
        boost::json::array defenderStrength;
        boost::json::array injectorRadii;
        boost::json::array injectorCosts;
        boost::json::array injectorDefense;
        boost::json::array muscleCosts;
        boost::json::array movementAcceleration;
        boost::json::array crawlingAcceleration;
        boost::json::array bendingAcceleration;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            rates.emplace_back(fixture.parameters.maxRawEnergyConversion.value[color]);
            muscleCosts.emplace_back(fixture.parameters.muscleEnergyCost.value[color]);
            movementAcceleration.emplace_back(fixture.parameters.muscleMovementAcceleration.value[color]);
            crawlingAcceleration.emplace_back(fixture.parameters.muscleCrawlingAcceleration.value[color]);
            bendingAcceleration.emplace_back(fixture.parameters.muscleBendingAcceleration.value[color]);
            attackRadii.emplace_back(fixture.parameters.attackerRadius.value[color]);
            injectorRadii.emplace_back(fixture.parameters.injectorRadius.value[color]);
            injectorCosts.emplace_back(fixture.parameters.injectorEnergyCost.value[color]);
            injectorDefense.emplace_back(fixture.parameters.defenderAntiInjectorStrength.value[color]);
            attackCosts.emplace_back(fixture.parameters.attackerEnergyCost.baseValue[color]);
            lineageProtection.emplace_back(fixture.parameters.attackerRelatedLineageProtection.value[color]);
            defenderStrength.emplace_back(fixture.parameters.defenderAntiAttackerStrength.value[color]);
            boost::json::array row;
            for (int target = 0; target < MAX_COLORS; ++target)
            {
                row.emplace_back(fixture.parameters.attackerFoodChainColorMatrix.baseValue[color][target]);
            }
            foodChain.emplace_back(std::move(row));
        }
        for (auto const& object : fixture.content._objects)
        {
            if (object.getObjectType() == ObjectType_Cell && object.getCellRef().getCellType() == CellType_Digestor)
            {
                digestors.emplace_back(boost::json::object{
                    {"id", object._id}, {"conductivity", std::get<DigestorDesc>(object.getCellRef()._cellType)._rawEnergyConductivity}});
            }
        }
        boost::json::object result{{"interval", TIMESTEPS_PER_CELL_FUNCTION}, {"conversionRates", std::move(rates)}, {"digestors", std::move(digestors)},
            {"decay", std::move(decay)},
            {"detonator", boost::json::object{{"radii", colors(parameters.detonatorRadius.value)},
                {"chainProbabilities", colors(parameters.detonatorChainExplosionProbability.value)}}},
            {"reconnector", boost::json::object{{"radii", colors(parameters.reconnectorRadius.value)},
                {"blockerRadii", colors(parameters.attackerRadius.value)}}},
            {"muscle", boost::json::object{{"costs", std::move(muscleCosts)}, {"movementAcceleration", std::move(movementAcceleration)},
                {"crawlingAcceleration", std::move(crawlingAcceleration)}, {"bendingAcceleration", std::move(bendingAcceleration)}}},
            {"injector", boost::json::object{{"radii", std::move(injectorRadii)}, {"costs", std::move(injectorCosts)}, {"defenses", std::move(injectorDefense)}}},
            {"attacker", boost::json::object{{"strength", fixture.parameters.attackerStrength.value},
                {"sizeProtection", fixture.parameters.attackerSizeProtection.baseValue}, {"radii", std::move(attackRadii)},
                {"costs", std::move(attackCosts)}, {"foodChain", std::move(foodChain)},
                {"lineageProtection", std::move(lineageProtection)}, {"defenderStrength", std::move(defenderStrength)}}}};
        if (fixture.name.starts_with("constructor_preparation_") || fixture.name.starts_with("constructor_birth_")
            || fixture.name.starts_with("constructor_geometry_") || fixture.name.starts_with("constructor_offspring_")
            || fixture.name.starts_with("constructor_genome_"))
        {
            boost::json::array genomes;
            for (auto const& genome : fixture.content._genomes)
            {
                boost::json::array genes;
                for (auto const& gene : genome._genes)
                {
                    boost::json::array nodes;
                    for (auto const& node : gene._nodes)
                    {
                        if (!node._constructor)
                        {
                            nodes.emplace_back(nullptr);
                            continue;
                        }
                        auto const& constructor = *node._constructor;
                        nodes.emplace_back(boost::json::object{{"geneIndex", std::uint16_t(constructor._geneIndex)},
                            {"branches", std::uint8_t(constructor._numBranches)}, {"concatenations", constructor._numConcatenations},
                            {"energyMode", constructor._provideEnergy}, {"separation", constructor._separation}});
                    }
                    genes.emplace_back(std::move(nodes));
                }
                genomes.emplace_back(boost::json::object{{"id", genome._id}, {"genes", std::move(genes)}});
            }
            result["constructor"] = boost::json::object{{"normalEnergy", colors(parameters.normalCellEnergy.value)},
                {"inflowRates", colors(parameters.externalEnergyInflowForConstructor.value)},
                {"thresholds", colors(parameters.externalEnergyInflowThresholdFactor.value)},
                {"onlyFirst", colors(parameters.externalEnergyInflowOnlyForFirstOffspring.value)}, {"genomes", std::move(genomes)}};
        }
        if (fixture.name.starts_with("constructor_geometry_"))
        {
            auto const& gene = fixture.content._genomes.at(0)._genes.at(1);
            result["constructorGeometry"] = boost::json::object{{"shape", gene._shape}, {"nodes", gene._nodes.size()},
                {"stiffness", gene._stiffness}, {"connectionDistance", gene._connectionDistance},
                {"friction", parameters.friction.baseValue}, {"innerFriction", parameters.innerFriction.value},
                {"pressure", parameters.pressureStrength.value}, {"viscosity", parameters.viscosityStrength.value},
                {"minDistance", parameters.minObjectDistance.value}};
        }
        if (fixture.name.starts_with("constructor_genome_"))
        {
            boost::json::array sigmas;
            sigmas.emplace_back(parameters.neuronsMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.connectionsMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.cellTypePropertiesMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.constructorMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.geometryMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.cellTypeMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.cellTypeModeMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.voidMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.customizationMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.addNodeMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.deleteNodeMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.extendGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.trimGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.copyNodeSectionMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.moveNodeSectionMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.rollOutGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.compactGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.addGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.duplicateGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.deleteGeneMetaMutationsSigma.value);
            sigmas.emplace_back(parameters.swapGeneMetaMutationsSigma.value);
            boost::json::array transitions;
            for (int source = 0; source < MAX_COLORS; ++source)
            {
                int mask = 0;
                for (int target = 0; target < MAX_COLORS; ++target)
                {
                    if (parameters.customizationTransitionMatrix.value[source][target])
                    {
                        mask |= 1 << target;
                    }
                }
                transitions.emplace_back(mask);
            }
            result["genomeMutation"] = boost::json::object{{"lineageThreshold", parameters.newLineageThreshold.value},
                {"metaSigmas", std::move(sigmas)}, {"transitions", std::move(transitions)}};
        }
        return result;
    }

    boost::json::array captureCreatures(ContentDesc const& content, bool includeInjectionData)
    {
        std::vector<CreatureDesc const*> creatures;
        for (auto const& creature : content._creatures)
        {
            creatures.push_back(&creature);
        }
        std::ranges::sort(creatures, {}, [](auto const* creature) { return creature->_id; });
        boost::json::array result;
        for (auto const* creature : creatures)
        {
            result.emplace_back(boost::json::object{{"id", creature->_id}, {"genomeId", creature->_genomeId},
                {"headUpdateId", creature->_headUpdateId}, {"lineageId", creature->_lineageId}, {"numCells", creature->_numCells},
                {"ancestorId", creature->_ancestorId ? boost::json::value(*creature->_ancestorId) : boost::json::value(nullptr)}});
            if (includeInjectionData)
            {
                auto genome = std::ranges::find(content._genomes, creature->_genomeId, &GenomeDesc::_id);
                auto& state = result.back().as_object();
                state["generation"] = creature->_generation;
                state["mutationState"] = creature->_mutationState;
                state["mutations"] = creature->_accumulatedMutations;
                state["lineageMutations"] = creature->_accumulatedMutationsInLineage;
                state["nextConstructionId"] = creature->_nextConstructionId;
                state["resistance"] = genome != content._genomes.end() && genome->_resistanceToInjection;
            }
        }
        return result;
    }

    boost::json::array captureGenomes(ContentDesc const& content, bool includeMutationData, bool includeGeneGraph, bool includeCellModes)
    {
        std::vector<GenomeDesc const*> genomes;
        for (auto const& genome : content._genomes)
        {
            genomes.push_back(&genome);
        }
        std::ranges::sort(genomes, {}, [](auto const* genome) { return genome->_id; });
        boost::json::array result;
        for (auto const* genome : genomes)
        {
            boost::json::array nodeCounts;
            for (auto const& gene : genome->_genes)
            {
                nodeCounts.emplace_back(gene._nodes.size());
            }
            result.emplace_back(boost::json::object{{"id", genome->_id}, {"resistance", genome->_resistanceToInjection},
                {"frontAngle", genome->_frontAngle}, {"nodeCounts", std::move(nodeCounts)}});
            if (includeMutationData)
            {
                auto const& rates = genome->_mutationRates;
                boost::json::array values;
                for (int i = 0; i < 2; ++i)
                {
                    auto const& neurons = rates._neuronMutations.at(i);
                    values.emplace_back(boost::json::array{neurons._nodeProbability, neurons._weightChangeSigma, neurons._biasChangeSigma, neurons._actfnChangeProbability});
                    auto const& connections = rates._connectionMutations.at(i);
                    values.emplace_back(boost::json::array{connections._nodeProbability, connections._valueChangeSigma});
                    auto const& properties = rates._cellTypePropertiesMutations.at(i);
                    values.emplace_back(boost::json::array{properties._nodeProbability, properties._valueChangeSigma, properties._enumChangeProbability});
                    auto const& geometry = rates._geometryMutations.at(i);
                    values.emplace_back(boost::json::array{geometry._geneProbability, geometry._valueChangeSigma, geometry._enumChangeProbability});
                    auto const& constructors = rates._constructorMutations.at(i);
                    values.emplace_back(boost::json::array{constructors._nodeProbability, constructors._valueChangeSigma,
                        constructors._enumChangeProbability, constructors._constructorToggleProbability});
                }
                values.emplace_back(boost::json::array{rates._cellTypeModeMutation._nodeProbability, rates._cellTypeMutation._nodeProbability,
                    rates._customizationMutation._genomeProbability, rates._voidMutation._nodeProbability, rates._extendGeneMutation._geneProbability,
                    rates._addNodeMutation._nodeProbability, rates._trimGeneMutation._geneProbability, rates._deleteNodeMutation._nodeProbability,
                    rates._copyNodeSectionMutation._geneProbability, rates._moveNodeSectionMutation._geneProbability,
                    rates._rollOutGeneMutation._geneProbability, rates._compactGeneMutation._geneProbability,
                    rates._addGeneMutation._geneProbability, rates._duplicateGeneMutation._geneProbability,
                    rates._deleteGeneMutation._geneProbability, rates._swapGeneMutation._geneProbability});
                boost::json::array genes;
                for (auto const& gene : genome->_genes)
                {
                    boost::json::array nodes;
                    for (auto const& node : gene._nodes)
                    {
                        auto const& network = node._neuralNetwork;
                        boost::json::array weights;
                        for (auto const& weight : network._weights)
                        {
                            weights.emplace_back(weight.getValue());
                        }
                        nodes.emplace_back(boost::json::object{{"weights", std::move(weights)}, {"biases", boost::json::value_from(network._biases)},
                            {"activationFunctions", boost::json::value_from(network._activationFunctions)}, {"connectionWeights", boost::json::value_from(network._connectionWeights)}});
                    }
                    genes.emplace_back(boost::json::object{{"name", gene._name}, {"nodes", std::move(nodes)}});
                }
                auto& state = result.back().as_object();
                state["name"] = genome->_name;
                state["meta"] = genome->_applyMetaMutations;
                state["mutationRates"] = std::move(values);
                state["genes"] = std::move(genes);
                boost::json::array geometry;
                for (auto const& gene : genome->_genes)
                {
                    boost::json::array colors;
                    boost::json::array restarts;
                    boost::json::array angles;
                    for (auto const& node : gene._nodes)
                    {
                        colors.emplace_back(node._color);
                        restarts.emplace_back(node._restartConstruction);
                        angles.emplace_back(node._referenceAngle);
                    }
                    geometry.emplace_back(boost::json::object{{"shape", gene._shape}, {"stiffness", gene._stiffness},
                        {"distance", gene._connectionDistance}, {"homogeneous", gene._homogeneousCellType},
                        {"colors", std::move(colors)}, {"restarts", std::move(restarts)}, {"angles", std::move(angles)}});
                }
                state["geometry"] = std::move(geometry);
                if (includeCellModes)
                {
                    boost::json::array modes;
                    for (auto const& gene : genome->_genes)
                    {
                        boost::json::array nodes;
                        for (auto const& node : gene._nodes)
                        {
                            nodes.emplace_back(captureGenomeCellMode(node._cellType));
                        }
                        modes.emplace_back(std::move(nodes));
                    }
                    state["modes"] = std::move(modes);
                }
                if (includeGeneGraph)
                {
                    boost::json::array graph;
                    for (auto const& gene : genome->_genes)
                    {
                        boost::json::array nodes;
                        for (auto const& node : gene._nodes)
                        {
                            boost::json::value constructor = nullptr;
                            if (node._constructor)
                            {
                                auto const& value = *node._constructor;
                                constructor = boost::json::object{{"geneIndex", value._geneIndex}, {"separation", value._separation},
                                    {"provideEnergy", value._provideEnergy}, {"branches", value._numBranches}, {"concatenations", value._numConcatenations}};
                            }
                            boost::json::value payload = nullptr;
                            if (auto injector = std::get_if<InjectorGenomeDesc>(&node._cellType))
                            {
                                payload = injector->_geneIndex;
                            }
                            boost::json::value memory = nullptr;
                            if (auto storage = std::get_if<MemoryGenomeDesc>(&node._cellType))
                            {
                                boost::json::array signals;
                                for (auto const& entry : storage->_signalEntries)
                                {
                                    signals.emplace_back(boost::json::value_from(entry._channels));
                                }
                                memory = std::move(signals);
                            }
                            nodes.emplace_back(boost::json::object{{"cellType", node.getCellType()}, {"constructor", std::move(constructor)},
                                {"injector", std::move(payload)}, {"memory", std::move(memory)}});
                        }
                        graph.emplace_back(std::move(nodes));
                    }
                    state["graph"] = std::move(graph);
                }
            }
        }
        return result;
    }

    boost::json::array captureEnergies(ContentDesc const& content)
    {
        std::vector<EnergyDesc const*> energies;
        for (auto const& energy : content._energies)
        {
            energies.push_back(&energy);
        }
        std::ranges::sort(energies, {}, [](auto const* energy) { return energy->_id; });
        boost::json::array result;
        for (auto const* energy : energies)
        {
            result.emplace_back(boost::json::object{
                {"id", energy->_id}, {"color", energy->_color}, {"energy", energy->_energy},
                {"position", boost::json::array{energy->_pos.x, energy->_pos.y}},
                {"velocity", boost::json::array{energy->_vel.x, energy->_vel.y}}});
        }
        return result;
    }

    boost::json::array captureSplitThresholds(SimulationParameters const& parameters)
    {
        boost::json::array result;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            result.emplace_back(parameters.particleSplitEnergy.value[color]);
        }
        return result;
    }

    boost::json::object captureRadiationSettings(Case const& fixture)
    {
        boost::json::array strengths;
        boost::json::array ages;
        boost::json::array type2Strengths;
        boost::json::array thresholds;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            strengths.emplace_back(fixture.radiationCohortStrength.value_or(fixture.parameters.radiationType1_strength.baseValue[color]));
            ages.emplace_back(fixture.parameters.radiationType1_minimumAge.value[color]);
            type2Strengths.emplace_back(fixture.parameters.radiationType2_strength.value[color]);
            thresholds.emplace_back(fixture.parameters.radiationType2_energyThreshold.value[color]);
        }
        return {{"probability", SimulationParameters::radiationProbability}, {"velocityMultiplier", SimulationParameters::radiationVelocityMultiplier},
            {"velocityPerturbation", SimulationParameters::radiationVelocityPerturbation}, {"type1Strength", std::move(strengths)},
            {"minimumAge", std::move(ages)}, {"type2Strength", std::move(type2Strengths)}, {"type2Threshold", std::move(thresholds)}};
    }

    boost::json::object captureAgingSettings(SimulationParameters const& parameters)
    {
        auto rules = [](ColorVector<ColorTransitionRule> const& transitions)
        {
            boost::json::array result;
            for (int color = 0; color < MAX_COLORS; ++color)
            {
                result.emplace_back(boost::json::object{{"duration", transitions[color].duration}, {"targetColor", transitions[color].targetColor}});
            }
            return result;
        };
        boost::json::array layers;
        for (int i = 0; i < parameters.numLayers; ++i)
        {
            auto const& position = parameters.layerPosition.layerValues[i];
            auto const& velocity = parameters.layerVelocity.layerValues[i];
            auto const& rect = parameters.layerCoreRect.layerValues[i];
            layers.emplace_back(boost::json::object{
                {"position", boost::json::array{position.x, position.y}}, {"velocity", boost::json::array{velocity.x, velocity.y}},
                {"shape", parameters.layerShape.layerValues[i]}, {"rect", boost::json::array{rect.x, rect.y}},
                {"radius", parameters.layerCoreRadius.layerValues[i]}, {"fadeout", parameters.layerFadeoutRadius.layerValues[i]},
                {"opacity", parameters.layerOpacity.layerValues[i]}, {"enabled", parameters.colorTransitionRules.layerValues[i].enabled},
                {"rules", rules(parameters.colorTransitionRules.layerValues[i].value)}});
        }
        return {{"enabled", parameters.colorTransitionRulesToggle.value}, {"rules", rules(parameters.colorTransitionRules.baseValue)}, {"layers", std::move(layers)}};
    }

    boost::json::object captureTransformationSettings(SimulationParameters const& parameters)
    {
        boost::json::array thresholds;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            thresholds.emplace_back(parameters.normalCellEnergy.value[color]);
        }
        return {{"enabled", parameters.particleTransformationAllowed.value}, {"thresholds", std::move(thresholds)},
            {"friction", parameters.friction.baseValue}};
    }

    boost::json::object captureBudgetSettings(SimulationParameters const& parameters)
    {
        boost::json::array factors;
        boost::json::array inflowRates;
        for (int color = 0; color < MAX_COLORS; ++color)
        {
            factors.emplace_back(parameters.externalEnergyBackflowFactor.value[color]);
            inflowRates.emplace_back(parameters.externalEnergyInflowForSources.value[color]);
        }
        return {{"initialEnergy", parameters.externalEnergy.value}, {"backflowLimit", parameters.externalEnergyBackflowLimit.value},
            {"backflowFactors", std::move(factors)}, {"sourceInflowRates", std::move(inflowRates)}};
    }

    boost::json::array captureSources(Case const& fixture)
    {
        boost::json::array result;
        auto const& parameters = fixture.parameters;
        for (int i = 0; i < parameters.numSources; ++i)
        {
            auto const& position = parameters.sourcePosition.sourceValues[i];
            auto const& velocity = parameters.sourceVelocity.sourceValues[i];
            auto const& rect = parameters.sourceRectangularRect.sourceValues[i];
            result.emplace_back(boost::json::object{
                {"position", boost::json::array{position.x, position.y}}, {"velocity", boost::json::array{velocity.x, velocity.y}},
                {"rect", boost::json::array{rect.x, rect.y}}, {"radius", parameters.sourceCircularRadius.sourceValues[i]},
                {"shape", parameters.sourceShapeType.sourceValues[i]}, {"strength", parameters.sourceRelativeStrength.sourceValues[i].value},
                {"angle", parameters.sourceRadiationAngle.sourceValues[i].value}, {"angleEnabled", parameters.sourceRadiationAngle.sourceValues[i].enabled},
                {"expectedActive", fixture.expectedSourceActivity.empty() ? true : fixture.expectedSourceActivity.at(i)}});
        }
        return result;
    }

    boost::json::array captureSourcePositions(SimulationParameters const& parameters)
    {
        boost::json::array result;
        for (int i = 0; i < parameters.numSources; ++i)
        {
            auto const& position = parameters.sourcePosition.sourceValues[i];
            result.emplace_back(boost::json::array{position.x, position.y});
        }
        return result;
    }
}
