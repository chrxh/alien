#include "SpecificationGuiService.h"

#include <algorithm>
#include <ranges>

#include <boost/range/adaptors.hpp>

#include <Data/SimulationParameters.h>
#include <Data/SimulationParametersTypes.h>
#include <Data/SpecificationEvaluationService.h>
#include <Data/SpecificationFilterService.h>

#include <Engine/Interface/SimulationFacade.h>

#include "AlienGui.h"
#include "SimulationInteractionController.h"
#include "StyleService.h"

namespace
{
    auto constexpr ColumnWidth = 550.0f;
    auto constexpr TextColumnWidth = 287.0f;  // Has to hold the revert button, the longest parameter name and the help marker

    ColorVector<FloatColorRGB> toColorVector(FloatColorRGB const* values)
    {
        ColorVector<FloatColorRGB> result;
        for (int i = 0; i < MAX_COLORS; ++i) {
            result[i] = values[i];
        }
        return result;
    }
}

void SpecificationGuiService::createWidgetsForParameters(
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& parametersSpecs = SimulationParameters::getSpec();
    auto filteredParametersSpecs = _specCache.find(filter, [&] { return SpecificationFilterService::get().filter(parametersSpecs, filter); });
    auto locationType = LocationAccessService::get().getLocationType(orderNumber, parameters);

    AlienGui::DynamicTableLayout table(ColumnWidth);
    if (table.begin()) {
        for (auto const& groupSpec : filteredParametersSpecs._groups) {
            if (!evaluationService.isVisible(groupSpec, locationType)) {
                continue;
            }
            auto isExpertSettings = groupSpec._expertToggle != nullptr;
            auto visibility = true;
            auto name = groupSpec._name;
            if (isExpertSettings) {
                visibility = *evaluationService.getExpertToggleRef(groupSpec._expertToggle, parameters);
                name = "Expert settings: " + name;
            }
            ImGui::PushID(name.c_str());

            auto id = ImGui::GetID("");
            auto lastVisibility = _visibilityById.contains(id) ? _visibilityById.at(id) : true;
            auto visibilityChanged = visibility != lastVisibility;
            _visibilityById.insert_or_assign(id, visibility);

            if (visibility) {
                auto padding = ImGui::GetStyle().FramePadding;
                if (table.getCurrentColumn() > 0) {
                    ImGui::Dummy({padding.x, 0});
                    ImGui::SameLine();
                    ImGui::BeginGroup();
                }
                if (AlienGui::BeginTreeNode(AlienGui::TreeNodeParameters()
                                                .name(name)
                                                .startBlinking(visibilityChanged)
                                                .enableBlinking(isExpertSettings)
                                                .highlightedSubString(filter.containedText))) {
                    createWidgetsForParameterGroup(groupSpec._parameters, true, parameters, origParameters, orderNumber, filter);
                }
                AlienGui::EndTreeNode();
                if (table.getCurrentColumn() > 0) {
                    ImGui::EndGroup();
                }
                ImGui::Dummy({0, padding.y});

                table.next();
            }
            ImGui::PopID();

            //if (isGroupVisibleActive) {
            //    table.next();
            //}
        }
        table.end();
    }
}

void SpecificationGuiService::createWidgetsForExpertToggles(SimulationParameters& parameters, SimulationParameters& origParameters) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& parametersSpecs = SimulationParameters::getSpec();

    auto rightColumnWidth = ImGui::GetContentRegionAvail().x - scale(26);
    for (auto const& groupSpec : parametersSpecs._groups) {
        if (groupSpec._expertToggle) {
            auto expertToggleValue = evaluationService.getExpertToggleRef(groupSpec._expertToggle, parameters);
            auto origExpertToggleValue = evaluationService.getExpertToggleRef(groupSpec._expertToggle, origParameters);
            AlienGui::Checkbox(
                AlienGui::CheckboxParameters()
                    .name(groupSpec._name)
                    .textWidth(scaleInverse(rightColumnWidth))
                    .defaultValue(origExpertToggleValue)
                    .tooltip(groupSpec._description),
                expertToggleValue);
        }
    }
}

namespace
{
    template <int numRows, int numCols, typename T>
    std::vector<std::vector<T>> toVector(T const v[numRows][numCols])
    {
        std::vector<std::vector<T>> result;
        for (int row = 0; row < numRows; ++row) {
            std::vector<T> rowVector;
            for (int col = 0; col < numCols; ++col) {
                rowVector.emplace_back(v[row][col]);
            }
            result.emplace_back(rowVector);
        }
        return result;
    }
}

void SpecificationGuiService::createWidgetsForParameterGroup(
    std::vector<ParameterSpec> const& parameterSpecs,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto locationType = LocationAccessService::get().getLocationType(orderNumber, parameters);
    for (auto const& [index, parameterSpec] : parameterSpecs | boost::adaptors::indexed(0)) {
        if (!SpecificationEvaluationService::get().isVisible(parameterSpec, locationType)) {
            continue;
        }
        ImGui::PushID(toInt(index));

        if (std::holds_alternative<BoolSpec>(parameterSpec._reference)) {
            createWidgetsForBoolSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<IntSpec>(parameterSpec._reference)) {
            createWidgetsForIntSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<FloatSpec>(parameterSpec._reference)) {
            createWidgetsForFloatSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<Float2Spec>(parameterSpec._reference)) {
            createWidgetsForFloat2Spec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<Char64Spec>(parameterSpec._reference)) {
            createWidgetsForChar64Spec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<AlternativeSpec>(parameterSpec._reference)) {
            createWidgetsForAlternativeSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<ColorSpec>(parameterSpec._reference)) {
            createWidgetsForColorPickerSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<ColorTransitionRulesSpec>(parameterSpec._reference)) {
            createWidgetsForColorTransitionRulesSpec(parameterSpec, enabled, parameters, origParameters, orderNumber, filter);
        } else if (std::holds_alternative<DigestionRulesSpec>(parameterSpec._reference)) {
            createWidgetsForDigestionRulesSpec(parameterSpec, parameters, origParameters, orderNumber, filter);
        }

        ImGui::PopID();
    }
}

void SpecificationGuiService::createWidgetsForBoolSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& boolSpec = std::get<BoolSpec>(parameterSpec._reference);

    auto ref = evaluationService.getRef(boolSpec._member, parameters, orderNumber);
    auto origRef = evaluationService.getRef(boolSpec._member, origParameters, orderNumber);
    if (ref.colorDependence == ColorDependence::ColorMatrix) {

        AlienGui::CheckboxColorMatrix(
            AlienGui::CheckboxColorMatrixParameters()
                .name(parameterSpec._name)
                .textWidth(TextColumnWidth)
                .customizationColors(parameters.customizationColors.value)
                .defaultValue(toVector<MAX_COLORS, MAX_COLORS>(*reinterpret_cast<bool(*)[MAX_COLORS][MAX_COLORS]>(origRef.value)))
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description)
                .rowLabel("[customization]")
                .columnLabel("[target customization]")
                .disableDiagonal(true),
            *reinterpret_cast<bool(*)[MAX_COLORS][MAX_COLORS]>(ref.value),
            _boolColorMatrixDialogById[ImGui::GetID("colorMatrix")]);

    } else {
        AlienGui::Checkbox(
            AlienGui::CheckboxParameters()
                .name(parameterSpec._name)
                .textWidth(TextColumnWidth)
                .colorDependence(ref.colorDependence == ColorDependence::ColorVector)
                .customizationColors(parameters.customizationColors.value)
                .defaultValue(origRef.value)
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description),
            ref.value);
    }
}

void SpecificationGuiService::createWidgetsForIntSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& intSpec = std::get<IntSpec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(intSpec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(intSpec._member, origParameters, orderNumber);

    if (valueType == ColorDependence::ColorMatrix) {
        AlienGui::InputIntColorMatrix(
            AlienGui::InputIntColorMatrixParameters()
                .name(parameterSpec._name)
                .min(intSpec._min)
                .max(intSpec._max)
                .logarithmic(intSpec._logarithmic)
                .textWidth(TextColumnWidth)
                .customizationColors(parameters.customizationColors.value)
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description)
                .defaultValue(toVector<MAX_COLORS, MAX_COLORS>(*reinterpret_cast<int(*)[MAX_COLORS][MAX_COLORS]>(origValue))),
            *reinterpret_cast<int(*)[MAX_COLORS][MAX_COLORS]>(value),
            _intColorMatrixDialogById[ImGui::GetID("colorMatrix")]);

    } else {
        AlienGui::SliderInt(
            AlienGui::SliderIntParameters()
                .name(parameterSpec._name)
                .textWidth(TextColumnWidth)
                .min(intSpec._min)
                .max(intSpec._max)
                .logarithmic(intSpec._logarithmic)
                .infinity(intSpec._infinity)
                .disabledValue(disabledValue)
                .defaultValue(origValue)
                .defaultEnabledValue(origEnabledValue)
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description)
                .colorDependence(valueType == ColorDependence::ColorVector)
                .customizationColors(parameters.customizationColors.value),
            value,
            enabledValue);
    }
}

void SpecificationGuiService::createWidgetsForFloatSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& floatSpec = std::get<FloatSpec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(floatSpec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(floatSpec._member, origParameters, orderNumber);

    auto min = std::get<float>(floatSpec._min);
    auto max = [&] {
        if (std::holds_alternative<MaxWorldRadiusSize>(floatSpec._max)) {
            auto worldSize = _SimulationFacade::get()->getWorldSize();
            return toFloat(std::max(worldSize.x, worldSize.y));
        } else {
            return std::get<float>(floatSpec._max);
        }
    }();

    if (valueType == ColorDependence::ColorMatrix) {
        AlienGui::InputFloatColorMatrix(
            AlienGui::InputFloatColorMatrixParameters()
                .name(parameterSpec._name)
                .min(min)
                .max(max)
                .logarithmic(floatSpec._logarithmic)
                .format(floatSpec._format)
                .textWidth(TextColumnWidth)
                .customizationColors(parameters.customizationColors.value)
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description)
                .defaultValue(toVector<MAX_COLORS, MAX_COLORS>(*reinterpret_cast<float(*)[MAX_COLORS][MAX_COLORS]>(origValue)))
                .disabledValue(
                    disabledValue != nullptr
                        ? std::make_optional(toVector<MAX_COLORS, MAX_COLORS>(*reinterpret_cast<float(*)[MAX_COLORS][MAX_COLORS]>(disabledValue)))
                        : std::optional<std::vector<std::vector<float>>>()),
            *reinterpret_cast<float(*)[MAX_COLORS][MAX_COLORS]>(value),
            _floatColorMatrixDialogById[ImGui::GetID("colorMatrix")],
            enabledValue);

    } else {
        float tempValue;
        float tempOrigValue;
        if (floatSpec._getterSetter.has_value()) {
            auto [getter, setter] = floatSpec._getterSetter.value();
            tempValue = getter(parameters, orderNumber);
            tempOrigValue = getter(origParameters, orderNumber);
            value = &tempValue;
            origValue = &tempOrigValue;
        }

        if (AlienGui::SliderFloat(
                AlienGui::SliderFloatParameters()
                    .name(parameterSpec._name)
                    .textWidth(TextColumnWidth)
                    .min(min)
                    .max(max)
                    .logarithmic(floatSpec._logarithmic)
                    .format(floatSpec._format)
                    .infinity(floatSpec._infinity)
                    .readOnly(!enabled)
                    .disabledValue(disabledValue)
                    .defaultValue(origValue)
                    .defaultEnabledValue(origEnabledValue)
                    .colorDependence(valueType == ColorDependence::ColorVector)
                    .customizationColors(parameters.customizationColors.value)
                    .highlightedSubString(filter.containedText)
                    .tooltip(parameterSpec._description),
                value,
                enabledValue,
                pinnedValue)) {

            if (floatSpec._getterSetter.has_value()) {
                auto [getter, setter] = floatSpec._getterSetter.value();
                setter(tempValue, parameters, orderNumber);
            }
        }
    }
}

void SpecificationGuiService::createWidgetsForFloat2Spec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& float2Spec = std::get<Float2Spec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(float2Spec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(float2Spec._member, origParameters, orderNumber);

    RealVector2D min = std::get<RealVector2D>(float2Spec._min);
    RealVector2D max = [&] {
        if (std::holds_alternative<WorldSize>(float2Spec._max)) {
            return toRealVector2D(_SimulationFacade::get()->getWorldSize());
        } else {
            return std::get<RealVector2D>(float2Spec._max);
        }
    }();

    auto getMousePickerEnabledFunc = [&]() { return SimulationInteractionController::get().getInteractionMode() == InteractionMode_PositionSelection; };
    auto setMousePickerEnabledFunc = [&](bool value) {
        SimulationInteractionController::get().setInteractionMode(value ? InteractionMode_PositionSelection : InteractionMode_Normal);
    };
    auto getMousePickerPositionFunc = [&]() { return SimulationInteractionController::get().getPositionSelectionData(); };

    AlienGui::SliderFloat2(
        AlienGui::SliderFloat2Parameters()
            .name(parameterSpec._name)
            .textWidth(TextColumnWidth)
            .min(min)
            .max(max)
            .defaultValue(*origValue)
            .format(float2Spec._format)
            .getMousePickerEnabledFunc(float2Spec._mousePicker ? std::make_optional(getMousePickerEnabledFunc) : std::nullopt)
            .setMousePickerEnabledFunc(float2Spec._mousePicker ? std::make_optional(setMousePickerEnabledFunc) : std::nullopt)
            .getMousePickerPositionFunc(float2Spec._mousePicker ? std::make_optional(getMousePickerPositionFunc) : std::nullopt)
            .highlightedSubString(filter.containedText)
            .tooltip(parameterSpec._description),
        value->x,
        value->y);
}

void SpecificationGuiService::createWidgetsForChar64Spec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& char64Spec = std::get<Char64Spec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(char64Spec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(char64Spec._member, origParameters, orderNumber);

    AlienGui::InputText(
        AlienGui::InputTextParameters()
            .name(parameterSpec._name)
            .textWidth(TextColumnWidth)
            .defaultValue(*origValue)
            .highlightedSubString(filter.containedText)
            .tooltip(parameterSpec._description),
        *value,
        sizeof(Char64) / sizeof(char));
}

void SpecificationGuiService::createWidgetsForAlternativeSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto alternativeSpec = std::get<AlternativeSpec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(alternativeSpec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(alternativeSpec._member, origParameters, orderNumber);

    std::vector<std::string> values;
    values.reserve(alternativeSpec._alternatives.size());
    for (auto const& name : alternativeSpec._alternatives | std::views::keys) {
        values.emplace_back(name);
    }
    AlienGui::Switcher(
        AlienGui::SwitcherParameters()
            .name(parameterSpec._name)
            .textWidth(TextColumnWidth)
            .colorDependence(valueType == ColorDependence::ColorVector)
            .customizationColors(parameters.customizationColors.value)
            .defaultValues(origValue)
            .values(values)
            .readOnly(!enabled)
            .highlightedSubString(filter.containedText)
            .tooltip(parameterSpec._description),
        value,
        enabledValue);

    auto const& parametersForAlternative = alternativeSpec._alternatives.at(*value).second;
    auto locationType = LocationAccessService::get().getLocationType(orderNumber, parameters);
    auto containsWidgets = std::any_of(parametersForAlternative.begin(), parametersForAlternative.end(), [&](auto const& parameterSpec) {
        return evaluationService.isVisible(parameterSpec, locationType);
    });

    if (containsWidgets) {
        AlienGui::BeginIndent();
        if (enabled) {
            enabled = enabledValue != nullptr ? *enabledValue : true;
        }
        createWidgetsForParameterGroup(alternativeSpec._alternatives.at(*value).second, enabled, parameters, origParameters, orderNumber, filter);
        AlienGui::EndIndent();
    }
}

void SpecificationGuiService::createWidgetsForColorPickerSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& colorPickerSpec = std::get<ColorSpec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(colorPickerSpec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(colorPickerSpec._member, origParameters, orderNumber);

    if (valueType == ColorDependence::ColorVector) {
        auto const defaultColors = getDefaultCustomizationColorVector();
        AlienGui::ColorVectorButtons(
            AlienGui::ColorVectorButtonsParameters()
                .name(parameterSpec._name)
                .textWidth(TextColumnWidth)
                .defaultValue(toColorVector(origValue))
                .builtinDefaultValue(defaultColors)
                .highlightedSubString(filter.containedText)
                .tooltip(parameterSpec._description),
            value);
    } else {
        AlienGui::ColorButton(
            AlienGui::ColorButtonParameters()
                .name(parameterSpec._name)
                .textWidth(TextColumnWidth)
                .highlightedSubString(filter.containedText)
                .defaultValue(*origValue)
                .defaultEnabledValue(origEnabledValue != nullptr ? std::make_optional(*origEnabledValue) : std::nullopt)
                .tooltip(parameterSpec._description),
            *value,
            enabledValue);
    }
}

void SpecificationGuiService::createWidgetsForColorTransitionRulesSpec(
    ParameterSpec const& parameterSpec,
    bool enabled,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& colorTransitionRulesSpec = std::get<ColorTransitionRulesSpec>(parameterSpec._reference);

    auto [value, disabledValue, enabledValue, pinnedValue, valueType] = evaluationService.getRef(colorTransitionRulesSpec._member, parameters, orderNumber);
    auto [origValue, origDisabledValue, origEnabledValue, origPinnedValue, origValueType] =
        evaluationService.getRef(colorTransitionRulesSpec._member, origParameters, orderNumber);

    for (int color = 0; color < MAX_COLORS; ++color) {
        ImGui::PushID(color);
        auto widgetParameters = AlienGui::InputColorTransitionParameters()
                                    .textWidth(TextColumnWidth)
                                    .customizationColors(parameters.customizationColors.value)
                                    .color(color)
                                    .defaultTargetColor(origValue[color].targetColor)
                                    .defaultTransitionAge(origValue[color].duration)
                                    .logarithmic(true)
                                    .infinity(true)
                                    .highlightedSubString(filter.containedText);
        if (0 == color) {
            widgetParameters.name(parameterSpec._name).tooltip(parameterSpec._description);
        }
        AlienGui::InputColorTransition(widgetParameters, color, value[color].targetColor, value[color].duration);
        ImGui::PopID();
    }
}

void SpecificationGuiService::createWidgetsForDigestionRulesSpec(
    ParameterSpec const& parameterSpec,
    SimulationParameters& parameters,
    SimulationParameters& origParameters,
    int orderNumber,
    ParametersFilter const& filter) const
{
    auto& evaluationService = SpecificationEvaluationService::get();
    auto const& digestionRulesSpec = std::get<DigestionRulesSpec>(parameterSpec._reference);

    auto ref = evaluationService.getRef(digestionRulesSpec._member, parameters, orderNumber);
    auto origRef = evaluationService.getRef(digestionRulesSpec._member, origParameters, orderNumber);

    AlienGui::InputDigestionRules(
        AlienGui::InputDigestionRulesParameters()
            .name(parameterSpec._name)
            .textWidth(TextColumnWidth)
            .customizationColors(parameters.customizationColors.value)
            .defaultValue(*origRef.value)
            .highlightedSubString(filter.containedText)
            .tooltip(parameterSpec._description),
        *ref.value,
        _digestionRulesDialogById[ImGui::GetID("digestionRules")]);
}
