#pragma once

#include <Base/Definitions.h>

// Part of the simulation that is rendered and how it is shown
struct RenderView
{
    IntVector2D viewSize;

    // Rendered pixels per world unit
    float zoomFactor = 1.0f;

    // Rendered pixels per screen pixel, greater than 1 if a picture is rendered with a higher resolution than the screen
    float renderScale = 1.0f;

    RealRect visibleWorldRect;
    bool cellDetailOverlay = false;

    // Screen pixels per world unit
    float getScreenZoomFactor() const { return zoomFactor / renderScale; }

    RenderView resized(IntVector2D const& size) const
    {
        if (size.x <= 0 || size.y <= 0 || viewSize.x <= 0 || viewSize.y <= 0)
        {
            throw AlienException("The source and output view sizes must be positive.");
        }
        auto result = *this;
        auto factor = toFloat(size.x) / toFloat(viewSize.x);
        result.viewSize = size;
        result.zoomFactor *= factor;
        result.renderScale *= factor;
        auto center = (visibleWorldRect.topLeft + visibleWorldRect.bottomRight) / 2.0f;
        auto halfSize = RealVector2D{toFloat(size.x), toFloat(size.y)} / (2.0f * result.zoomFactor);
        result.visibleWorldRect = {center - halfSize, center + halfSize};
        return result;
    }
};
