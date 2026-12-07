#pragma once

#include <type_traits>

#include <Data/Descs.h>

#include "MetalMuscleValidation.h"

namespace AlienMetal
{
    static_assert(UInt(MuscleMode_AutoBending) == MUSCLE_AUTO_BENDING && UInt(MuscleMode_ManualBending) == MUSCLE_MANUAL_BENDING);
    static_assert(UInt(MuscleMode_AngleBending) == MUSCLE_ANGLE_BENDING && UInt(MuscleMode_AutoCrawling) == MUSCLE_AUTO_CRAWLING);
    static_assert(UInt(MuscleMode_ManualCrawling) == MUSCLE_MANUAL_CRAWLING && UInt(MuscleMode_DirectMovement) == MUSCLE_DIRECT_MOVEMENT);
    static_assert(UInt(CellType_Muscle) == SIGNAL_MUSCLE_CELL && UInt(MuscleMode_Count) == MUSCLE_MODE_COUNT);

    inline MuscleCellData toMuscleData(MuscleDesc const& description)
    {
        MuscleCellData result;
        result.mode = UInt(description.getMode());
        result.lastMovement = {description._lastMovementX, description._lastMovementY};
        std::visit([&](auto const& mode)
        {
            using Mode = std::decay_t<decltype(mode)>;
            if constexpr (std::is_same_v<Mode, AutoBendingDesc> || std::is_same_v<Mode, ManualBendingDesc> || std::is_same_v<Mode, AngleBendingDesc>)
            {
                result.maxDeviation = mode._maxAngleDeviation;
                result.initialValue = mode._initialAngle.value_or(BIOLOGY_UNSET_FRONT_ANGLE);
                if constexpr (std::is_same_v<Mode, AngleBendingDesc>)
                {
                    result.ratio = mode._attractionRepulsionRatio;
                }
                else
                {
                    result.ratio = mode._forwardBackwardRatio;
                }
                if constexpr (std::is_same_v<Mode, AutoBendingDesc>)
                {
                    result.forward = mode._forward ? 1u : 0u;
                }
                else if constexpr (std::is_same_v<Mode, ManualBendingDesc>)
                {
                    result.lastDelta = mode._lastAngleDelta;
                }
            }
            else if constexpr (std::is_same_v<Mode, AutoCrawlingDesc> || std::is_same_v<Mode, ManualCrawlingDesc>)
            {
                result.maxDeviation = mode._maxDistanceDeviation;
                result.ratio = mode._forwardBackwardRatio;
                result.initialValue = mode._initialDistance.value_or(BIOLOGY_UNSET_FRONT_ANGLE);
                result.lastActualDistance = mode._lastActualDistance;
                if constexpr (std::is_same_v<Mode, AutoCrawlingDesc>)
                {
                    result.forward = mode._forward ? 1u : 0u;
                }
                else
                {
                    result.lastDelta = mode._lastDistanceDelta;
                }
            }
        }, description._mode);
        return result;
    }

    inline void updateMuscleDescription(MuscleDesc& description, MuscleCellData const& muscle)
    {
        auto uploaded = toMuscleData(description);
        if (muscle.mode != uploaded.mode || muscle.maxDeviation != uploaded.maxDeviation || muscle.ratio != uploaded.ratio)
        {
            throw std::invalid_argument("Metal muscle readback changed the mode or configuration");
        }
        description._lastMovementX = muscle.lastMovement.x;
        description._lastMovementY = muscle.lastMovement.y;
        auto initial = muscle.initialValue == BIOLOGY_UNSET_FRONT_ANGLE ? std::nullopt : std::optional<float>(muscle.initialValue);
        std::visit([&](auto& mode)
        {
            using Mode = std::decay_t<decltype(mode)>;
            if constexpr (std::is_same_v<Mode, AutoBendingDesc> || std::is_same_v<Mode, ManualBendingDesc> || std::is_same_v<Mode, AngleBendingDesc>)
            {
                mode._initialAngle = initial;
                if constexpr (std::is_same_v<Mode, AutoBendingDesc>)
                {
                    mode._forward = muscle.forward != 0;
                }
                else if constexpr (std::is_same_v<Mode, ManualBendingDesc>)
                {
                    mode._lastAngleDelta = muscle.lastDelta;
                }
            }
            else if constexpr (std::is_same_v<Mode, AutoCrawlingDesc> || std::is_same_v<Mode, ManualCrawlingDesc>)
            {
                mode._initialDistance = initial;
                mode._lastActualDistance = muscle.lastActualDistance;
                if constexpr (std::is_same_v<Mode, AutoCrawlingDesc>)
                {
                    mode._forward = muscle.forward != 0;
                }
                else
                {
                    mode._lastDistanceDelta = muscle.lastDelta;
                }
            }
        }, description._mode);
    }
}
