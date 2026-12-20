#include "ParametersValidationService.h"

#include <algorithm>
#include <ranges>

#include "SimulationParametersSpecification.h"
#include "SpecificationEvaluationService.h"

void ParametersValidationService::validateAndCorrect(ValidationConfig const& config, SimulationParameters& parameters) const
{
    auto const& parametersSpecs = SimulationParameters::getSpec();
    for (int i = 0; i <= parameters.numLayers + parameters.numSources; ++i) {
        for (auto const& groupSpec : parametersSpecs._groups) {
            validateAndCorrectIntern(config, groupSpec._parameters, parameters, i);
        }
    }
}

void ParametersValidationService::validateAndCorrectIntern(
    ValidationConfig const& config,
    std::vector<ParameterSpec> const& parameterSpecs,
    SimulationParameters& parameters,
    int orderNumber) const
{
    auto& evaluationService = SpecificationEvaluationService::get();

    for (auto const& parameterSpec : parameterSpecs) {
        if (std::holds_alternative<IntSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<IntSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                auto max = valueSpec._infinity ? Infinity<int>::value : valueSpec._max;
                for (int i = 0; i < arraySize; ++i) {
                    ref.value[i] = std::clamp(ref.value[i], valueSpec._min, max);
                }
            }
        } else if (std::holds_alternative<FloatSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<FloatSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto min = std::get<float>(valueSpec._min);
                auto max = [&] {
                    if (std::holds_alternative<MaxWorldRadiusSize>(valueSpec._max)) {
                        return toFloat(std::max(config.worldSize.x, config.worldSize.y));
                    } else {
                        if (valueSpec._infinity) {
                            return std::numeric_limits<float>::infinity();
                        } else {
                            return std::get<float>(valueSpec._max);
                        }
                    }
                }();
                auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                for (int i = 0; i < arraySize; ++i) {
                    ref.value[i] = std::clamp(ref.value[i], min, max);
                }
                auto otherRef = evaluationService.getRef(valueSpec._greaterThan, parameters, orderNumber);
                if (otherRef.value) {
                    for (int i = 0; i < arraySize; ++i) {
                        ref.value[i] = std::max(ref.value[i], otherRef.value[i]);
                    }
                }
            }
        } else if (std::holds_alternative<Float2Spec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<Float2Spec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto min = std::get<RealVector2D>(valueSpec._min);
                auto max = [&] {
                    if (std::holds_alternative<WorldSize>(valueSpec._max)) {
                        return toRealVector2D(config.worldSize);
                    } else {
                        return std::get<RealVector2D>(valueSpec._max);
                    }
                }();
                if (!std::holds_alternative<WorldSize>(valueSpec._max)) {
                    auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                    for (int i = 0; i < arraySize; ++i) {
                        ref.value[i].x = std::clamp(ref.value[i].x, min.x, max.x);
                        ref.value[i].y = std::clamp(ref.value[i].y, min.y, max.y);
                    }
                }
            }
        } else if (std::holds_alternative<AlternativeSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<AlternativeSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto max = toInt(valueSpec._alternatives.size()) - 1;
                auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                for (int i = 0; i < arraySize; ++i) {
                    ref.value[i] = std::clamp(ref.value[i], 0, max);
                }
            }
            for (auto const& parameterSpecs : valueSpec._alternatives | std::views::values) {
                validateAndCorrectIntern(config, parameterSpecs, parameters, orderNumber);
            }
        } else if (std::holds_alternative<ColorSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<ColorSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                for (int i = 0; i < arraySize; ++i) {
                    ref.value[i].r = std::clamp(ref.value[i].r, 0.0f, 1.0f);
                    ref.value[i].g = std::clamp(ref.value[i].g, 0.0f, 1.0f);
                    ref.value[i].b = std::clamp(ref.value[i].b, 0.0f, 1.0f);
                }
            }
        } else if (std::holds_alternative<ColorTransitionRulesSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<ColorTransitionRulesSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                auto arraySize = SpecificationEvaluationService::get().getArraySize(ref.colorDependence);
                for (int i = 0; i < arraySize; ++i) {
                    ref.value[i].duration = std::max(ref.value[i].duration, 0);
                    ref.value[i].targetColor = std::clamp(ref.value[i].targetColor, 0, MAX_COLORS - 1);
                }
            }
        } else if (std::holds_alternative<DigestionRulesSpec>(parameterSpec._reference)) {
            auto const& valueSpec = std::get<DigestionRulesSpec>(parameterSpec._reference);
            auto ref = evaluationService.getRef(valueSpec._member, parameters, orderNumber);
            if (ref.value) {
                ref.value->numRules = std::clamp(ref.value->numRules, 0, MAX_DIGESTION_RULES);
                for (auto& rule : ref.value->rules) {
                    rule.digestorColor = std::clamp(rule.digestorColor, 0, MAX_COLORS - 1);
                    rule.inputColor1 = std::clamp(rule.inputColor1, 0, MAX_COLORS - 1);
                    rule.inputColor2.value = std::clamp(rule.inputColor2.value, 0, MAX_COLORS - 1);
                    if (rule.inputColor2.value == rule.inputColor1) {
                        rule.inputColor2.value = (rule.inputColor1 + 1) % MAX_COLORS;
                    }
                    rule.inputShare1 = std::clamp(rule.inputShare1, 0.0f, 1.0f);
                    rule.efficiency = std::clamp(rule.efficiency, 0.0f, 1.0f);
                    rule.byproductColor = std::clamp(rule.byproductColor, 0, MAX_COLORS - 1);
                }
            }
        }
    }
}
