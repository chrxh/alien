#pragma once

#include "MetalTypes.h"

namespace AlienMetal
{
    enum SelectionEditOperation : UInt
    {
        SELECTION_EDIT_COLOR,
        SELECTION_EDIT_STICKY,
        SELECTION_EDIT_STATIC,
        SELECTION_EDIT_DETACHED,
        SELECTION_EDIT_VELOCITY
    };

    struct SelectionEditData
    {
        UInt objectCount;
        UInt energyCount;
        UInt operation;
        UInt value;
        Float2 velocity;
    };

    struct SelectionPosition
    {
        UInt index;
        UInt padding = 0;
        Float2 position;
    };

    struct SelectionTransform
    {
        UInt objectCount = 0;
        UInt energyCount = 0;
        UInt setVelocity = 0;
        UInt setAngularVelocity = 0;
        Float2 center;
        Float2 translation;
        Float2 velocity;
        Float2 worldSize;
        float angle = 0;
        float angularVelocity = 0;
    };

    struct DragForce
    {
        Float2 start;
        Float2 end;
        Float2 force;
        Float2 worldSize;
        float radius;
        UInt objectCount;
        UInt energyCount;
        UInt padding = 0;
    };

    enum class TopologyOperation
    {
        Relax,
        Tear,
        Reconnect,
        Glue,
        GlueExternal,
        Cut
    };

    struct TopologyEdit
    {
        TopologyOperation operation;
        bool includeClusters = false;
        bool onlySelected = false;
        Float2 start;
        Float2 end;
    };
}
