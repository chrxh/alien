#include "RenderGraph.h"

#include <algorithm>
#include <ranges>

#include <Engine/Interface/GeometryBuffers.h>
#include <Engine/Interface/SimulationFacade.h>

#include "RenderSteps.h"
#include "Shader.h"

namespace
{
    auto constexpr IntermediateFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    auto constexpr ScreenFormat = VK_FORMAT_R8G8B8A8_UNORM;
}

_RenderGraph::_RenderGraph(RenderBlocks&& blocks, VulkanGeometryBuffers const& geometryBuffers)
    : _geometryBuffers(geometryBuffers)
    , _blocks(std::move(blocks))
    , _screenTarget(_TextureTarget::create())
{
    // Check for supported graph structure
    CHECK(!_blocks.empty());
    CHECK(_blocks.back().size() == 1);
}

namespace
{
    std::vector<TextureTarget> getTextures(std::vector<RenderTarget> const& targets)
    {
        std::vector<TextureTarget> result;
        for (auto const& target : targets) {
            if (std::holds_alternative<TextureTarget>(target)) {
                result.emplace_back(std::get<TextureTarget>(target));
            }
        }
        return result;
    }
}

VulkanImage& _RenderGraph::execute(
    VkCommandBuffer commandBuffer,
    RenderView const& view,
    SimulationParameters const& parameters,
    std::optional<TextureTarget> const& finalTarget)
{
    _view = view;
    _finalTarget = finalTarget ? RenderTarget(*finalTarget) : RenderTarget(ScreenTarget());
    applyViewSize(!finalTarget.has_value());
    _geometryBuffers->prepareForRendering(commandBuffer);

    GeneralRenderInfo generalRenderInfo{.commandBuffer = commandBuffer};

    for (auto const& block : _blocks) {
        for (auto const& sequence : block) {
            for (auto const& step : sequence._steps) {
                step->prepareFrame(_geometryBuffers);
            }
        }
    }

    auto simParameters = std::make_shared<SimulationParameters>(parameters);
    std::map<int, int> numUsedTextureTargets;
    forEachStep(
        parameters,
        [this, &numUsedTextureTargets](int resolutionDivisor) {
            auto& textureTargets = _textureTargets[resolutionDivisor];
            auto index = numUsedTextureTargets[resolutionDivisor]++;
            if (index == toInt(textureTargets.size())) {
                auto target = _TextureTarget::create();
                resizeTarget(target, resolutionDivisor);
                textureTargets.emplace_back(target);
            }
            return textureTargets.at(index);
        },
        [this, &generalRenderInfo, &simParameters](
            RenderStep& step, std::vector<TextureTarget> const& textures, std::optional<RenderTarget> const& target, int repetition) {
            TextureTarget textureTarget;
            if (target.has_value()) {
                textureTarget = std::holds_alternative<ScreenTarget>(*target) ? _screenTarget : std::get<TextureTarget>(*target);
            }
            step->execute(ExecutionParameters()
                              .view(getScaledView(step->getResolutionDivisor()))
                              .geometryBuffers(_geometryBuffers)
                              .textures(textures)
                              .repetition(repetition)
                              .target(textureTarget)
                              .renderInfo(generalRenderInfo)
                              .simulationFacade(_SimulationFacade::get())
                              .simulationParameters(simParameters));
        });

    return std::holds_alternative<ScreenTarget>(_finalTarget) ? _screenTarget->color : std::get<TextureTarget>(_finalTarget)->color;
}

void _RenderGraph::resetImageStates()
{
    for (auto const& textureTargets : _textureTargets | std::views::values) {
        for (auto const& textureTarget : textureTargets) {
            textureTarget->resetImageStates();
        }
    }
    _screenTarget->resetImageStates();
}

void _RenderGraph::applyViewSize(bool withScreenTarget)
{
    if (_textureSize != _view.viewSize) {
        // A failed resize, e.g. due to a lack of memory, is repeated at the next execution
        _textureSize.reset();
        for (auto const& [resolutionDivisor, textureTargets] : _textureTargets) {
            for (auto const& textureTarget : textureTargets) {
                resizeTarget(textureTarget, resolutionDivisor);
            }
        }
        _textureSize = _view.viewSize;
    }
    if (withScreenTarget && _screenTarget->color.size != *_textureSize) {
        _screenTarget->resize(*_textureSize, ScreenFormat);
    }
}

void _RenderGraph::resizeTarget(TextureTarget const& target, int resolutionDivisor)
{
    target->resize(getScaledView(resolutionDivisor).viewSize, IntermediateFormat);
}

RenderView _RenderGraph::getScaledView(int resolutionDivisor) const
{
    auto scale = [&](int value) { return (value + resolutionDivisor - 1) / resolutionDivisor; };
    auto result = _view;
    result.viewSize = {scale(_view.viewSize.x), scale(_view.viewSize.y)};
    result.zoomFactor /= toFloat(resolutionDivisor);
    result.renderScale /= toFloat(resolutionDivisor);
    return result;
}

namespace
{
    bool subsequentStepsHaveTarget(RenderSequence const& sequence, size_t stepIndex)
    {
        for (auto const& step : sequence._steps | std::views::drop(stepIndex + 1)) {
            if (step->hasTarget() && !step->getPreviousTargetSelection().has_value()) {
                return true;
            }
        }
        return false;
    }

    // Steps without target behind it do not change the output of the sequence
    bool isLastStepWithTarget(RenderSequence const& sequence, size_t stepIndex)
    {
        return std::ranges::none_of(sequence._steps | std::views::drop(stepIndex + 1), [](auto const& step) { return step->hasTarget(); });
    }

    bool isNextStepWithTargetSelecting(RenderSequence const& sequence, size_t stepIndex)
    {
        for (auto const& step : sequence._steps | std::views::drop(stepIndex + 1)) {
            if (step->hasTarget()) {
                return step->getPreviousTargetSelection().has_value();
            }
        }
        return false;
    }
}

void _RenderGraph::forEachStep(
    SimulationParameters const& parameters,
    TextureTargetFunc const& getTextureTarget,
    std::function<void(RenderStep&, std::vector<TextureTarget> const&, std::optional<RenderTarget> const&, int)> const& executeStep)
{
    std::map<RenderTarget, TargetInfo> usedTargets;

    std::vector<RenderTarget> previousBlockTargets;
    for (size_t i = 0; i < _blocks.size(); ++i) {
        auto& block = _blocks.at(i);
        auto isLastBlock = (i == _blocks.size() - 1);

        std::vector<RenderTarget> blockTargets;
        for (size_t j = 0; j < block.size(); ++j) {
            auto& sequence = block.at(j);
            if (sequence._skipFunc && sequence._skipFunc(_view)) {
                auto const& target = previousBlockTargets.at(0);
                usedTargets.at(target).block = i;
                usedTargets.at(target).lastStepInSequence = true;
                blockTargets.emplace_back(target);
                continue;
            }

            std::vector<RenderTarget> previousTargets = previousBlockTargets;
            auto repetitions = sequence.getRepetitions(_view);
            for (int k = 0; k < repetitions; ++k) {
                for (size_t l = 0; l < sequence._steps.size(); ++l) {
                    auto& step = sequence._steps.at(l);
                    if (!step->hasTarget()) {
                        executeStep(step, getTextures(previousTargets), std::nullopt, k);
                        continue;
                    }

                    // The first input of a step that passes it through is its output. As the output of its sequence, it is kept for the next
                    // block, otherwise the input keeps the use it had.
                    if (step->isPassThrough(parameters, getScaledView(step->getResolutionDivisor()))) {
                        auto target = previousTargets.at(0);

                        // A following step must not draw onto an output of the previous block, which other sequences read
                        CHECK(!isLastBlock);
                        CHECK(std::ranges::find(previousBlockTargets, target) == previousBlockTargets.end() || !isNextStepWithTargetSelecting(sequence, l));
                        if (isLastStepWithTarget(sequence, l) && k == repetitions - 1 && usedTargets.contains(target)) {
                            usedTargets.at(target).block = i;
                            usedTargets.at(target).lastStepInSequence = true;
                        }
                        previousTargets = {target};
                        continue;
                    }

                    // Determine target
                    auto target = determineRenderTarget(step, sequence, block, i, j, k, l, isLastBlock, getTextureTarget, previousTargets, usedTargets);

                    // Execute render step
                    executeStep(step, getTextures(previousTargets), target, k);

                    // Current output is input for next step
                    previousTargets = {target};
                }
            }
            CHECK(previousTargets.size() == 1);
            blockTargets.emplace_back(previousTargets.front());
        }
        previousBlockTargets = blockTargets;
    }
}

RenderTarget _RenderGraph::determineRenderTarget(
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
    std::map<RenderTarget, TargetInfo>& usedTargets)
{
    RenderTarget target;
    if (auto previousTarget = step->getPreviousTargetSelection()) {
        target = previousTargets.at(previousTarget.value());
        if (std::holds_alternative<TextureTarget>(target) && usedTargets.contains(target)) {
            auto& targetInfo = usedTargets.at(target);
            targetInfo.block = blockIndex;
            targetInfo.lastStepInSequence = isLastStepWithTarget(sequence, stepIndex) && (repetitionIndex == sequence.getRepetitions(_view) - 1);
        }
    } else {
        if (!subsequentStepsHaveTarget(sequence, stepIndex) && isLastBlock) {
            target = _finalTarget;
        } else {

            auto reuseTarget = false;
            for (auto const& [usedTarget, targetInfo] : usedTargets) {
                if (targetInfo.resolutionDivisor != step->getResolutionDivisor()) {
                    continue;
                }

                // Do not reuse targets which are used as input
                auto findResult = std::ranges::find(previousTargets, usedTarget);
                if (findResult != previousTargets.end()) {
                    continue;
                }
                // Do not reuse targets from the same block since they could be used in the next block
                if (targetInfo.block == blockIndex && targetInfo.lastStepInSequence && !isLastBlock) {
                    continue;
                }
                // Do not reuse targets from the previous block if they are still used in the current block
                if (targetInfo.block == blockIndex - 1 && targetInfo.lastStepInSequence
                    && (!isLastStepWithTarget(sequence, stepIndex) || repetitionIndex < sequence.getRepetitions(_view) - 1)) {
                    continue;
                }
                if (targetInfo.block == blockIndex - 1 && targetInfo.lastStepInSequence
                    && (sequenceIndex < block.size() - 1 || repetitionIndex < sequence.getRepetitions(_view) - 1)) {
                    continue;
                }
                target = usedTarget;
                reuseTarget = true;
            }

            if (!reuseTarget || std::ranges::find(previousTargets, target) != previousTargets.end()) {
                target = getTextureTarget(step->getResolutionDivisor());
            }

            TargetInfo targetInfo{
                .resolutionDivisor = step->getResolutionDivisor(),
                .block = blockIndex,
                .lastStepInSequence = isLastStepWithTarget(sequence, stepIndex) && (repetitionIndex == sequence.getRepetitions(_view) - 1),
            };
            usedTargets.insert_or_assign(target, targetInfo);
        }
    }
    return target;
}
