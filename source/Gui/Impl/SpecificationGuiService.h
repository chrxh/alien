#pragma once

#include <Base/Cache.h>
#include <Base/Singleton.h>

#include <Data/ParametersFilterHash.h>
#include <Data/SimulationParametersSpecification.h>

#include "ColorMatrixDialog.h"
#include "Definitions.h"
#include "DigestionRulesDialog.h"

class SpecificationGuiService
{
    MAKE_SINGLETON(SpecificationGuiService);

public:
    void createWidgetsForParameters(SimulationParameters& parameters, SimulationParameters& origParameters, int orderNumber, ParametersFilter const& filter)
        const;

    void createWidgetsForExpertToggles(SimulationParameters& parameters, SimulationParameters& origParameters) const;

private:
    void createWidgetsForParameterGroup(
        std::vector<ParameterSpec> const& parameterSpecs,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;

    void createWidgetsForBoolSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForIntSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForFloatSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForFloat2Spec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForChar64Spec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForAlternativeSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForColorPickerSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForColorTransitionRulesSpec(
        ParameterSpec const& parameterSpec,
        bool enabled,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;
    void createWidgetsForDigestionRulesSpec(
        ParameterSpec const& parameterSpec,
        SimulationParameters& parameters,
        SimulationParameters& origParameters,
        int orderNumber,
        ParametersFilter const& filter) const;

private:
    mutable Cache<ParametersFilter, ParametersSpec, 10000> _specCache;

    mutable std::unordered_map<unsigned int, bool> _visibilityById;

    mutable std::unordered_map<unsigned int, ColorMatrixDialog<bool>> _boolColorMatrixDialogById;
    mutable std::unordered_map<unsigned int, ColorMatrixDialog<int>> _intColorMatrixDialogById;
    mutable std::unordered_map<unsigned int, ColorMatrixDialog<float>> _floatColorMatrixDialogById;
    mutable std::unordered_map<unsigned int, DigestionRulesDialog> _digestionRulesDialogById;
};
