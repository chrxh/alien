#pragma once

#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/SimulationFacade.h>

#include "Definitions.h"
#include "RenderSteps.h"
#include "VulkanGeometryBuffers.h"

// Contains RenderSteps that must be executed in order
struct RenderSequence
{
    MEMBER(RenderSequence, std::vector<RenderStep>, steps, {});

    RenderSequence& repetitions(int value)
    {
        _repetitions = value;
        return *this;
    }
    using RepetitionFunc = std::function<int(RenderView const&)>;
    RenderSequence& repetitions(RepetitionFunc const& value)
    {
        _repetitions = value;
        return *this;
    }
    int getRepetitions(RenderView const& view) const
    {
        if (std::holds_alternative<int>(_repetitions)) {
            return std::get<int>(_repetitions);
        } else {
            return std::get<RepetitionFunc>(_repetitions)(view);
        }
    }
    std::variant<int, RepetitionFunc> _repetitions = 1;

    // A sequence whose output is not used in a frame is skipped and hands on the first output of the previous block instead
    using SkipFunc = std::function<bool(RenderView const&)>;
    MEMBER(RenderSequence, SkipFunc, skipFunc, {});
};

// Contains RenderSequences that are independent
using RenderBlock = std::vector<RenderSequence>;

// Contains RenderBlocks that must be executed in order
using RenderBlocks = std::vector<RenderBlock>;

class _RenderGraph
{
public:
    // Graphs for different ways of rendering can share the geometry buffers
    _RenderGraph(RenderBlocks&& blocks, VulkanGeometryBuffers const& geometryBuffers);

    // Records the rendering of the simulation into the command buffer and returns the image of the final target.
    // Without a final target, the graph renders into an own image of the view size.
    // The images take a new view size only here, so that resizing the window does not create images for every intermediate size.
    VulkanImage& execute(
        VkCommandBuffer commandBuffer,
        RenderView const& view,
        SimulationParameters const& parameters,
        std::optional<TextureTarget> const& finalTarget = std::nullopt);

    // Required if the recorded commands are discarded instead of submitted
    void resetImageStates();

private:
    void applyViewSize(bool withScreenTarget);
    void resizeTarget(TextureTarget const& target, int resolutionDivisor);

    // The view as a step with the divisor sees it
    RenderView getScaledView(int resolutionDivisor) const;

    // Steps without target get no render target, steps that pass their input through are not executed
    using TextureTargetFunc = std::function<TextureTarget(int resolutionDivisor)>;
    void forEachStep(
        SimulationParameters const& parameters,
        TextureTargetFunc const& getTextureTarget,
        std::function<void(RenderStep& step, std::vector<TextureTarget> const& textures, std::optional<RenderTarget> const& target, int repetition)> const&
            executeStep);

    struct TargetInfo
    {
        int resolutionDivisor = 1;
        size_t block = 0;
        bool lastStepInSequence = false;
    };
    RenderTarget determineRenderTarget(
        RenderStep const& step,
        RenderSequence const& sequence,
        RenderBlock const& block,
        size_t blockIndex,
        size_t sequenceIndex,
        size_t repetitionIndex,
        size_t stepIndex,
        bool isLastBlock,
        TextureTargetFunc const& getTextureTarget,
        std::vector<RenderTarget> const& previousTargets,
        std::map<RenderTarget, TargetInfo>& usedTargets);

    VulkanGeometryBuffers _geometryBuffers;
    RenderBlocks _blocks;

    RenderView _view;
    RenderTarget _finalTarget = ScreenTarget();

    TextureTarget _screenTarget;
    std::map<int, std::vector<TextureTarget>> _textureTargets;  // Key = resolution divisor
    std::optional<IntVector2D> _textureSize;
};
