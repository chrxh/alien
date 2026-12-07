#pragma once

#include <algorithm>
#include <cmath>

#include "MetalTypes.h"

namespace AlienMetal
{
    inline bool isValidNeuralState(NeuralStateData const& state)
    {
        auto const usesEventPosition = state.event == CELL_EVENT_ATTACKED && state.eventCounter > 0;
        return state.event < CELL_EVENT_COUNT && state.eventCounter <= 255 && state.highlightIntensity <= 255
            && (!usesEventPosition || (std::isfinite(state.eventPosition.x) && std::isfinite(state.eventPosition.y)))
            && std::ranges::all_of(
                   state.activity.signals, [](float value) { return std::isfinite(value); })
            && std::ranges::all_of(state.activity.memory, [](float value) { return std::isfinite(value); });
    }
}
