#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <boost/json.hpp>

#include <Data/Descs.h>
#include <Data/SimulationParameters.h>

namespace PhysicsReference
{
    struct Case
    {
        std::string name;
        IntVector2D worldSize{128, 128};
        SimulationParameters parameters;
        ContentDesc content;
        std::uint64_t initialTimestep = 0;
        std::vector<int> snapshotSteps{0, 1, 5};
        bool deterministic = true;
        std::optional<float> radiationCohortStrength;
        std::vector<bool> expectedSourceActivity;
    };

    std::vector<Case> createCases();
    boost::json::array captureState(ContentDesc const& content, bool initial = false, bool includeInjectionData = false, bool includeConstructorData = false, bool includeBirthData = false);
    boost::json::array captureCreatures(ContentDesc const& content, bool includeInjectionData = false);
    boost::json::array captureGenomes(ContentDesc const& content, bool includeMutationData = false, bool includeGeneGraph = false, bool includeCellModes = false);
    boost::json::array captureEnergies(ContentDesc const& content);
    boost::json::array captureSplitThresholds(SimulationParameters const& parameters);
    boost::json::object captureBudgetSettings(SimulationParameters const& parameters);
    boost::json::object captureTransformationSettings(SimulationParameters const& parameters);
    boost::json::object captureAgingSettings(SimulationParameters const& parameters);
    boost::json::object captureCellFunctionSettings(Case const& fixture);
    boost::json::object captureRadiationSettings(Case const& fixture);
    boost::json::array captureSources(Case const& fixture);
    boost::json::array captureSourcePositions(SimulationParameters const& parameters);
}
