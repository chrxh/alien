#include "SimulationRenderer.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <ranges>
#include <utility>
#include <format>
#include <span>

#include <Base/ExceptionHelper.h>
#include <Base/ExitScopeGuard.h>
#include <Base/LoggingService.h>

#include <Engine/Interface/SimulationFacade.h>

#include "RayTracingResources.h"
#include "RayTracingSteps.h"
#include "RenderGraph.h"
#include "RenderSteps.h"
#include "VulkanContext.h"
#include "VulkanFrameRenderer.h"

namespace
{
    // Ray traced pictures average this many frames with jittered rays for the anti-aliasing
    auto constexpr NumRayTracedPictureFrames = 16;

    // The glow spreads the light of the bright regions into their surroundings. At the reference glow, the scene and its glow are added. Any
    // other glow takes its additional light from the bright regions or returns it to them, so that the brightness does not depend on the
    // glow.
    auto constexpr SceneWeight = 1.2f;
    auto constexpr ReferenceGlow = 0.3f;

    // The wide glow carries the light of bright regions into dark ones, where it appears brighter after the tone mapping. It is weakened, so
    // that the overall brightness does not increase.
    auto constexpr GlowWeight = 0.7f;

    // The rasterized objects, which replace the tissue when zoomed out, match its brightness, which is proportional to the energy of the objects.
    // The tissue shows the solids darker than the cells, see Shaders/RayTracingTissueCS.h.
    auto constexpr RayTracedSolidBrightness = 0.5f;
    auto constexpr RayTracedCellBrightness = 0.64f;

    // Between these screen zoom factors, the structure of the solids fades in
    auto constexpr SolidDetailZoomStart = 15.0f;
    auto constexpr SolidDetailZoomEnd = 40.0f;

    // Threads that share the work of a node of the source light grid, so that its rays to the radiation sources are handled in parallel, see
    // Shaders/RayTracingGasIrradianceCS.h. They lie in one subgroup, see VulkanContext.cpp. Without ray tracing hardware, the subgroups may be
    // smaller, and each node has one thread.
    auto constexpr ThreadsPerIrradianceNode = 16;
    auto constexpr ThreadsPerIrradianceGroup = 64;

    // The soft clouds of the particles and the glow are rendered at a lower resolution
    auto constexpr CloudResolutionDivisor = 2;
    auto constexpr GlowResolutionDivisor = 2;

    // The smoothing of the outlines shifts the particles by less than a pixel below this zoom factor, see cudaSmoothSolidOutlines
    auto constexpr MinZoomFactorForSolidOutlines = 1.5f;

    // The animations of the food have periods of powers of two time steps. Their time remains an exact float.
    auto constexpr AnimationPeriod = uint64_t(1) << 16;
}

void SimulationRenderer::setup(ImFont* labelFont)
{
    _geometryBuffers = _VulkanGeometryBuffers::create();
    createRasterGraph(labelFont);
    try {
        createRayTracingGraph(labelFont);
    } catch (std::exception const& exception) {
        log(Priority::Important, std::string("ray tracing is not possible, the simulation is rasterized instead: ") + exception.what());
    }
}

void SimulationRenderer::shutdown()
{
    _rayTracingResources.reset();
    _rayTracingGraph.reset();
    _rasterGraph.reset();
    _geometryBuffers.reset();
}

void SimulationRenderer::draw(RenderView const& view)
{
    if (_memoryError) {
        throw MemoryAllocationException(*std::exchange(_memoryError, std::nullopt));
    }
    // If the memory does not suffice, the frame is finished without the scene
    VulkanFrameRenderer::get().drawScene(
        [this, view] { _memoryError = ExceptionHelper::catchMemoryError([&] { updateGeometry(view); }); },
        [this, view](VkCommandBuffer commandBuffer) {
            VulkanImage* result = nullptr;
            if (!_memoryError) {
                _memoryError = ExceptionHelper::catchMemoryError([&] {
                    auto parameters = _SimulationFacade::get()->getSimulationParameters();
                    result = &selectGraph(view, parameters, false)->execute(commandBuffer, view, parameters);
                });
            }
            return result;
        });
}

PictureData SimulationRenderer::renderPicture(RenderView const& view)
{
    auto maxTextureSize = toInt(VulkanContext::get().getProperties().limits.maxImageDimension2D);
    if (view.viewSize.x > maxTextureSize || view.viewSize.y > maxTextureSize) {
        throw AlienException("The resolution must not exceed " + std::to_string(maxTextureSize) + " pixels per dimension on this GPU.");
    }

    try {
        return renderPictureInternal(view);
    } catch (AlienException const&) {
        throw;
    } catch (std::exception const& exception) {
        throw AlienException(
            std::string("The picture could not be rendered, possibly because the GPU memory does not suffice for this resolution. ") + exception.what());
    }
}

float SimulationRenderer::getBloomSceneWeight()
{
    return SceneWeight;
}

float SimulationRenderer::getSolidDetailVisibility(RenderView const& view)
{
    auto fraction = std::clamp((view.getScreenZoomFactor() - SolidDetailZoomStart) / (SolidDetailZoomEnd - SolidDetailZoomStart), 0.0f, 1.0f);
    return fraction * fraction * (3.0f - 2.0f * fraction);
}

float SimulationRenderer::getAnimationTimestep(SimulationFacade const& simulationFacade)
{
    return toFloat(simulationFacade->getCurrentTimestep() % AnimationPeriod);
}

PictureData SimulationRenderer::renderPictureInternal(RenderView const& view)
{
    auto& context = VulkanContext::get();

    // The rendering resources are shared with the frame that might still be in flight
    context.waitIdle();

    auto const& resolution = view.viewSize;
    auto target = _TextureTarget::create();
    auto readbackBuffer =
        context.createBuffer(static_cast<VkDeviceSize>(resolution.x) * resolution.y * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VulkanMemory::HostVisible);
    ExitScopeGuard destroyReadbackBuffer([&] { context.destroyBuffer(readbackBuffer); });

    target->resize(resolution, VK_FORMAT_R8G8B8A8_UNORM);

    updateGeometry(view);
    auto parameters = _SimulationFacade::get()->getSimulationParameters();
    auto const& graph = selectGraph(view, parameters, true);
    auto rayTraced = graph == _rayTracingGraph;
    if (rayTraced) {
        _rayTracingResources->setStillPicture(true);
    }
    ExitScopeGuard resetStillPicture([&] {
        if (rayTraced) {
            _rayTracingResources->setStillPicture(false);
        }
    });
    try {
        if (rayTraced) {
            for ([[maybe_unused]] auto frame : std::views::iota(1, NumRayTracedPictureFrames)) {
                context.submitAndWait([&](VkCommandBuffer commandBuffer) { graph->execute(commandBuffer, view, parameters, target); });
            }
        }
        context.submitAndWait([&](VkCommandBuffer commandBuffer) {
            auto& image = graph->execute(commandBuffer, view, parameters, target);
            VulkanContext::useImage(commandBuffer, image, ImageUsage::TransferSource);
            VkBufferImageCopy region{
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {static_cast<uint32_t>(resolution.x), static_cast<uint32_t>(resolution.y), 1},
            };
            vkCmdCopyImageToBuffer(commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuffer.buffer, 1, &region);
        });
    } catch (...) {
        graph->resetImageStates();
        if (rayTraced) {
            _rayTracingResources->resetImageStates();
        }
        throw;
    }

    PictureData result{.resolution = resolution, .pixels = std::vector<uint8_t>(static_cast<size_t>(resolution.x) * resolution.y * PictureData::NumChannels)};
    auto rgbaPixels = std::span(static_cast<uint8_t const*>(readbackBuffer.mapped), static_cast<size_t>(resolution.x) * resolution.y * 4);
    auto rgb = result.pixels.begin();
    for (auto rgba = rgbaPixels.begin(); rgba != rgbaPixels.end(); rgba += 4) {
        rgb = std::copy_n(rgba, PictureData::NumChannels, rgb);
    }

    // The render graph provides the rows bottom-up as OpenGL did
    auto bytesPerRow = static_cast<size_t>(resolution.x) * PictureData::NumChannels;
    for (auto row : std::views::iota(0, resolution.y / 2)) {
        auto upperRow = result.pixels.begin() + row * bytesPerRow;
        auto lowerRow = result.pixels.begin() + (resolution.y - 1 - row) * bytesPerRow;
        std::swap_ranges(upperRow, upperRow + bytesPerRow, lowerRow);
    }
    return result;
}

void SimulationRenderer::updateGeometry(RenderView const& view)
{
    auto simulationFacade = _SimulationFacade::get();
    auto parameters = simulationFacade->getSimulationParameters();
    _rayTracingLayout = isRayTracingActive(parameters) ? RayTracingLayout::calc(view, parameters, simulationFacade->getWorldSize()) : RayTracingLayout();
    simulationFacade->tryCopyBuffersFromCudaToRenderer(
        _geometryBuffers,
        {
            .visibleWorldRect = view.visibleWorldRect,
            .lightMargin = _rayTracingLayout.globalLightStrength > 0.0f ? _rayTracingLayout.gasGrid.margin : 0.0f,
            .shadowGrid = _rayTracingLayout.shadowGrid,
            .smoothSolidOutlines = view.zoomFactor > MinZoomFactorForSolidOutlines,
            .selectedConnections = _SelectedConnectionRenderStep::isVisible(view),
            .attackEvents = _AttackEventRenderStep::isVisible(view),
        });
}

bool SimulationRenderer::isRayTracingActive(SimulationParameters const& parameters) const
{
    return _rayTracingGraph && parameters.rayTracing.value;
}

RenderGraph const& SimulationRenderer::selectGraph(RenderView const& view, SimulationParameters const& parameters, bool forPicture)
{
    if (!isRayTracingActive(parameters)) {
        return _rasterGraph;
    }
    auto numObjects = _geometryBuffers->getNumObjects();
    RayTracingDemand demand{
        .viewSize = view.viewSize,
        .numSceneObjects = _RayTracingResources::isSceneNeeded(view, parameters) ? numObjects.objects : 0,
    };
    if (!forPicture && _failedRayTracingDemand && _failedRayTracingDemand->viewSize == demand.viewSize
        && demand.numSceneObjects * 3 >= _failedRayTracingDemand->numSceneObjects * 2) {
        return _rasterGraph;
    }
    try {
        _rayTracingResources->prepare(view, _rayTracingLayout, numObjects, parameters);
        if (!forPicture) {
            _failedRayTracingDemand.reset();
        }
        return _rayTracingGraph;
    } catch (std::exception const& exception) {
        log(Priority::Important, std::string("ray tracing is not possible, the simulation is rasterized instead: ") + exception.what());
        if (!forPicture) {
            _failedRayTracingDemand = demand;
        }
        return _rasterGraph;
    }
}

namespace
{
    // The levels of the glow are blurred little while they are magnified again
    auto constexpr GlowUpscaleBlurStrength = 0.015f * GlowResolutionDivisor;

    // Limits of the horizontal blur radius in pixels of the screen
    auto constexpr MaxBlurRadius = 20.0f;
    auto constexpr MaxGlowBlurRadius = MaxBlurRadius * GlowResolutionDivisor;

    // The number of levels of the glow and the blur strengths are based on the zoom level to balance performance and quality.
    // The screen zoom factor is used so that a picture rendered at a higher resolution keeps the same appearance.
    float getGlowBlurStrength(RenderView const& view)
    {
        auto zoom = view.getScreenZoomFactor();
        float strength = 0.035f * GlowResolutionDivisor;
        if (zoom < 100.0f) {
            strength *= 3.5f;
        }
        if (zoom < 50.0f) {
            strength *= 2.5f;
        }
        if (zoom < 25.0f) {
            strength *= 2.5f;
        }
        if (zoom < 12.0f) {
            strength *= 2.5f;
        }
        if (zoom < 6.0f) {
            strength *= 2.5f;
        }
        return strength;
    }

    UniformValueMap getBlurStrength(SimulationParameters const&, RenderView const& view)
    {
        return UniformValueMap{{"strength", getGlowBlurStrength(view)}};
    }

    int getNumGlowLevels(RenderView const& view)
    {
        auto zoom = view.getScreenZoomFactor();
        auto result = 8;
        if (zoom < 100.0f) {
            --result;
        }
        if (zoom < 50.0f) {
            --result;
        }
        if (zoom < 25.0f) {
            --result;
        }
        if (zoom < 12.0f) {
            --result;
        }
        if (zoom < 6.0f) {
            --result;
        }
        return result;
    }

    // The steps pass their input through in these cases, see the shaders
    float getBlurRadius(UniformValueMap const& uniforms, RenderView const& view)
    {
        auto strength = std::get<float>(uniforms.at("strength"));
        return std::get<int>(uniforms.at("zoomDependent")) != 0 ? view.zoomFactor * strength : strength * view.renderScale;
    }

    bool isBlurPassThrough(UniformValueMap const& uniforms, RenderView const& view)
    {
        return getBlurRadius(uniforms, view) < 1.0f;
    }

    // The view shows at most one period of the world
    bool isModuloCopyPassThrough(UniformValueMap const& uniforms, RenderView const& view)
    {
        if (std::get<int>(uniforms.at("borderlessRendering")) == 0) {
            return true;
        }
        auto period = toRealVector2D(_SimulationFacade::get()->getWorldSize()) * view.zoomFactor;
        return toFloat(view.viewSize.x) <= period.x && toFloat(view.viewSize.y) <= period.y;
    }

    bool isGridLinesPassThrough(UniformValueMap const& uniforms, RenderView const&)
    {
        return std::get<int>(uniforms.at("gridLines")) == 0;
    }

    bool isOrganicSurfacePassThrough(UniformValueMap const& uniforms, RenderView const&)
    {
        return std::get<float>(uniforms.at("effectStrength")) <= 0.0f;
    }

    // The levels of the glow lie around the center of their targets. The first one has half their extent, see Shaders/GlowSourceFS.h, each
    // downsampling halves it, see Shaders/DownSamplerFS.h, each upsampling doubles it. The blurs widen them by their radius, see
    // Shaders/BlurHorizontalFS.h. Outside of the extent of a level plus the margin, the targets are black, as the sampled texels are.
    VkRect2D getGlowRect(RenderView const& view, float levelScale, float margin)
    {
        auto const& size = view.viewSize;
        auto getRange = [&](int extent) {
            auto halfExtent = toFloat(extent) * levelScale / 2 + margin;
            auto begin = std::max(0, toInt(std::floor(toFloat(extent) / 2 - halfExtent)));
            auto end = std::min(extent, toInt(std::ceil(toFloat(extent) / 2 + halfExtent)));
            return std::pair(begin, end);
        };
        auto [beginX, endX] = getRange(size.x);
        auto [beginY, endY] = getRange(size.y);
        return VkRect2D{{beginX, beginY}, {toUInt32(endX - beginX), toUInt32(endY - beginY)}};
    }

    float getGlowBlurRadius(RenderView const& view, float strength)
    {
        return std::ceil(view.zoomFactor * strength);
    }

    float getLevelScale(int level)
    {
        return 1.0f / toFloat(1 << level);
    }

    std::optional<VkRect2D> getGlowSourceRect(UniformValueMap const&, RenderView const& view, int)
    {
        return getGlowRect(view, getLevelScale(1), 2.0f);
    }

    // The repetition k of the downscaling blurs the level k + 1 and downsamples it
    std::optional<VkRect2D> getGlowDownsamplingRect(UniformValueMap const&, RenderView const& view, int repetition)
    {
        return getGlowRect(view, getLevelScale(repetition + 2), getGlowBlurRadius(view, getGlowBlurStrength(view)) + 4.0f);
    }

    std::optional<VkRect2D> getGlowBlurRect(UniformValueMap const&, RenderView const& view, int repetition)
    {
        return getGlowRect(view, getLevelScale(repetition + 1), 2.0f * getGlowBlurRadius(view, getGlowBlurStrength(view)) + 4.0f);
    }

    // The repetition j of the upscaling magnifies the level n - j into the level n - j - 1, where n is the number of levels
    std::optional<VkRect2D> getGlowUpsamplingRect(UniformValueMap const&, RenderView const& view, int repetition)
    {
        auto numLevels = getNumGlowLevels(view);
        auto margin = getGlowBlurRadius(view, getGlowBlurStrength(view)) + 4.0f;
        for ([[maybe_unused]] auto previousRepetition : std::views::iota(0, repetition + 1)) {
            margin = 2.0f * margin + 2.0f + getGlowBlurRadius(view, GlowUpscaleBlurStrength);
        }
        return getGlowRect(view, getLevelScale(numLevels - repetition - 1), margin);
    }

    UniformValueMap getBackgroundUniforms(SimulationParameters const& parameters, RenderView const&)
    {
        return UniformValueMap{
            {"background", parameters.backgroundColor.baseValue},
            {"borderlessRendering", parameters.borderlessRendering.value},
        };
    }

    UniformValueMap getGridLinesUniforms(SimulationParameters const& parameters, RenderView const&)
    {
        return UniformValueMap{
            {"gridLines", parameters.gridLines.value},
        };
    }

    UniformValueMap getModuloUniforms(SimulationParameters const& parameters, RenderView const&)
    {
        return UniformValueMap{{"borderlessRendering", parameters.borderlessRendering.value}};
    }

    RenderStep createBlurStep(ShaderSources::ShaderSource const& shader, StepParameters parameters)
    {
        return _PostProcessingRenderStep::create(parameters.shader(shader).addUniform("zoomDependent", true).passThroughFunc(isBlurPassThrough));
    }

    RenderStep createModuloCopyStep(int resolutionDivisor = 1)
    {
        return _PostProcessingRenderStep::create(StepParameters()
                                                     .shader(ShaderSources::ModuloCopy)
                                                     .resolutionDivisor(resolutionDivisor)
                                                     .uniformFunc(getModuloUniforms)
                                                     .passThroughFunc(isModuloCopyPassThrough));
    }

    RenderSequence createForwardSequence(int outputOfPreviousBlock)
    {
        return RenderSequence().steps({_ForwardRenderStep::create(StepParameters().previousTargetSelection(outputOfPreviousBlock))});
    }

    UniformValueMap getFinalMergeUniforms(SimulationParameters const& parameters, RenderView const&)
    {
        auto glow = parameters.glow.value;
        return UniformValueMap{
            {"glowWeight", glow * GlowWeight},
            {"sceneWeight", SceneWeight},
            {"brightRegionsWeight", (ReferenceGlow - glow) * GlowWeight},
        };
    }

    // Zoomed in, the rasterized objects gain an organic surface
    float getOrganicFadeIn(RenderView const& view)
    {
        return std::clamp((view.getScreenZoomFactor() - 4.0f) / 12.0f, 0.0f, 1.0f);
    }

    // Zoomed out, the objects are added brighter to the layer below
    float getObjectGain(RenderView const& view)
    {
        return std::lerp(2.0f, 1.3f, getOrganicFadeIn(view));
    }

    // The organic surface needs the metaballs of the objects as input, otherwise the merge takes over the metaballs
    bool isMetaballsPassThrough(UniformValueMap const&, RenderView const& view)
    {
        return getOrganicFadeIn(view) <= 0.0f;
    }

    UniformValueMap getObjectMergeUniforms(SimulationParameters const& parameters, RenderView const& view)
    {
        return UniformValueMap{
            {"objectGain", getObjectGain(view)},
            {"objectMetaballs", isMetaballsPassThrough({}, view)},
        };
    }

    // Zoomed out, the rasterized objects replace the ray traced tissue and its attack events
    UniformValueMap getRayTracingMergeUniforms(SimulationParameters const& parameters, RenderView const& view)
    {
        auto result = getObjectMergeUniforms(parameters, view);
        result.emplace("tissueVisibility", _RayTracingResources::getTissueVisibility(view));
        result.emplace("backgroundScale", _RayTracingResources::getBackgroundScale());
        result.emplace("borderlessRendering", parameters.borderlessRendering.value);
        return result;
    }

    UniformValueMap getRayTracingAttackEventUniforms(SimulationParameters const&, RenderView const& view)
    {
        return UniformValueMap{{"visibility", _RayTracingResources::getTissueVisibility(view)}};
    }

    UniformValueMap getOrganicSurfaceUniforms(SimulationParameters const&, RenderView const& view)
    {
        return UniformValueMap{{"effectStrength", getOrganicFadeIn(view)}};
    }

    UniformValueMap getCellAppearanceUniforms(SimulationParameters const&, RenderView const& view)
    {
        auto fadeIn = getOrganicFadeIn(view);
        auto dimmed = 0.54f * std::min(1.0f, view.getScreenZoomFactor() * 0.5f);
        return UniformValueMap{
            {"brightness", std::lerp(dimmed, 1.0f, fadeIn)},
            {"sizeScale", std::lerp(0.87f, 1.0f, fadeIn)},
            {"solidDetailVisibility", SimulationRenderer::getSolidDetailVisibility(view)},
        };
    }

    // The metaballs step derives the density of the objects from their brightness or from their coverage, see Shaders/MetaballsFS.h. With the
    // brightness, dim objects fade out there.
    enum class MetaballDensity
    {
        Brightness,
        Coverage
    };

    // Connections, polygons and cells of the rasterized view on a black layer
    RenderSequence createObjectSequence(float solidBrightness, float cellBrightness, MetaballDensity density)
    {
        auto coverageDensity = density == MetaballDensity::Coverage;
        return RenderSequence().steps({
            _LineRenderStep::create(StepParameters()
                                        .shader(ShaderSources::Line)
                                        .addUniform("solidBrightness", solidBrightness)
                                        .addUniform("cellBrightness", cellBrightness)
                                        .clearAlpha(coverageDensity ? 0.0f : 1.0f)),
            _TriangleRenderStep::create(StepParameters()
                                            .shader(ShaderSources::Triangle)
                                            .addUniform("solidBrightness", solidBrightness)
                                            .addUniform("cellBrightness", cellBrightness)
                                            .previousTargetSelection(0)),
            _NonFluidObjectRenderStep::create(StepParameters()
                                                  .shader(ShaderSources::NonFluidObject)
                                                  .uniformFunc(getCellAppearanceUniforms)
                                                  .addUniform("solidBrightness", solidBrightness)
                                                  .addUniform("cellBrightness", cellBrightness)
                                                  .previousTargetSelection(0)),
            createModuloCopyStep(),
            createBlurStep(ShaderSources::BlurHorizontal, StepParameters().addUniform("strength", 0.1f).addUniform("maxRadius", MaxBlurRadius)),
            createBlurStep(ShaderSources::BlurVertical, StepParameters().addUniform("strength", 0.1f)),
            _PostProcessingRenderStep::create(
                StepParameters().shader(ShaderSources::Metaballs).addUniform("coverageDensity", coverageDensity).passThroughFunc(isMetaballsPassThrough)),
            _PostProcessingRenderStep::create(StepParameters()
                                                  .shader(ShaderSources::OrganicSurface)
                                                  .uniformFunc(getOrganicSurfaceUniforms)
                                                  .addUniform("warpStrength", 0.0f)
                                                  .addUniform("warpFrequency", 3.5f)
                                                  .addUniform("smoothingStrength", 0.3f)
                                                  .addUniform("depthStrength", 0.5f)
                                                  .addUniform("roundingStrength", 0.35f)
                                                  .addUniform("reliefStrength", 4.0f)
                                                  .addUniform("shadingStrength", 0.8f)
                                                  .addUniform("membraneStrength", 0.15f)
                                                  .addUniform("scatterStrength", 0.08f)
                                                  .addUniform("specularStrength", 0.08f)
                                                  .addUniform("cavityStrength", 0.5f)
                                                  .addUniform("grainStrength", 0.0f)
                                                  .addUniform("grainFrequency", 25.0f)
                                                  .passThroughFunc(isOrganicSurfacePassThrough)),
            //_PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::Fresnel)),
            //_PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::SubsurfaceScatter)),
        });
    }

    template <typename T>
    void append(std::vector<T>& elements, std::vector<T>&& otherElements)
    {
        std::ranges::move(otherElements, std::back_inserter(elements));
    }

    // The particles of a glowing fluid layer, see Shaders/FluidParticleVS.h
    enum class FluidParticleSelection
    {
        Fluids,
        EnergyParticles,
        EnergyParticlesAndGlowCores,
    };

    // Two outputs: the clouds and the cores of the particles
    RenderBlock createFluidParticleSequences(FluidParticleSelection selection)
    {
        auto createStep = [&](bool onBackground, int resolutionDivisor) {
            return _FluidParticleRenderStep::create(StepParameters()
                                                        .shader(ShaderSources::FluidParticle)
                                                        .resolutionDivisor(resolutionDivisor)
                                                        .addUniform("onBackground", onBackground)
                                                        .addUniform("particleSelection", static_cast<int>(selection)));
        };
        return RenderBlock{
            RenderSequence().steps({createStep(true, CloudResolutionDivisor), createModuloCopyStep(CloudResolutionDivisor)}),
            RenderSequence().steps({createStep(false, 1)}),
        };
    }

    std::vector<RenderStep> createBackgroundSteps()
    {
        return {
            _PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::Background).uniformFunc(getBackgroundUniforms)),
            _LocationRenderStep::create(StepParameters().shader(ShaderSources::Location).previousTargetSelection(0)),
            _PostProcessingRenderStep::create(
                StepParameters().shader(ShaderSources::GridLines).uniformFunc(getGridLinesUniforms).passThroughFunc(isGridLinesPassThrough)),
        };
    }

    // Inputs: the scene and the background, which is added after the glow and the tone mapping, so that it keeps its color and does not glow
    RenderBlocks createGlowAndBackgroundBlocks(ImFont* labelFont)
    {
        auto getNumGlowRepetitions = [](RenderView const& view) { return getNumGlowLevels(view) - 1; };
        auto glowParameters = StepParameters().resolutionDivisor(GlowResolutionDivisor);
        return RenderBlocks{

            // Render block: Three outputs: the first level of the glow, the scene and the background
            RenderBlock{
                RenderSequence().steps({
                    _PostProcessingRenderStep::create(StepParameters(glowParameters).shader(ShaderSources::GlowSource).renderAreaFunc(getGlowSourceRect)),
                }),
                createForwardSequence(0),
                createForwardSequence(1),
            },

            // Render block: Three outputs: the last level of the glow, the scene and the background
            RenderBlock{
                RenderSequence()
                    .repetitions(getNumGlowRepetitions)
                    .steps({
                        createBlurStep(
                            ShaderSources::BlurHorizontal,
                            StepParameters(glowParameters)
                                .uniformFunc(getBlurStrength)
                                .addUniform("maxRadius", MaxGlowBlurRadius)
                                .renderAreaFunc(getGlowBlurRect)),
                        createBlurStep(
                            ShaderSources::BlurVertical, StepParameters(glowParameters).uniformFunc(getBlurStrength).renderAreaFunc(getGlowBlurRect)),
                        _PostProcessingRenderStep::create(StepParameters(glowParameters)
                                                              .shader(ShaderSources::DownSampler)
                                                              .addUniform("scale", 1.0f / 2.0f)
                                                              .renderAreaFunc(getGlowDownsamplingRect)),
                    }),
                createForwardSequence(1),
                createForwardSequence(2),
            },

            // Render block: Three outputs: the whole glow with the extent of the first level, the scene and the background with the selection
            RenderBlock{
                RenderSequence()
                    .repetitions(getNumGlowRepetitions)
                    .steps({
                        _PostProcessingRenderStep::create(
                            StepParameters(glowParameters).shader(ShaderSources::UpSampler).addUniform("scale", 2.0f).renderAreaFunc(getGlowUpsamplingRect)),
                        createBlurStep(
                            ShaderSources::BlurHorizontal,
                            StepParameters(glowParameters)
                                .addUniform("strength", GlowUpscaleBlurStrength)
                                .addUniform("maxRadius", MaxGlowBlurRadius)
                                .renderAreaFunc(getGlowUpsamplingRect)),
                        createBlurStep(
                            ShaderSources::BlurVertical,
                            StepParameters(glowParameters).addUniform("strength", GlowUpscaleBlurStrength).renderAreaFunc(getGlowUpsamplingRect)),
                    }),
                createForwardSequence(1),
                RenderSequence().steps({
                    _SelectedObjectRenderStep::create(StepParameters().shader(ShaderSources::SelectedObject).previousTargetSelection(2)),
                    createModuloCopyStep(),
                }),
            },

            // Render block: Merge glow, scene and background
            RenderBlock{
                RenderSequence().steps({
                    _PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::FinalMerge).uniformFunc(getFinalMergeUniforms)),
                    _SelectedConnectionRenderStep::create(StepParameters().shader(ShaderSources::SelectedConnection).previousTargetSelection(0)),
                    _CellTypeOverlayRenderStep::create(StepParameters().shader(ShaderSources::CellTypeOverlay).previousTargetSelection(0), labelFont),
                    _PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::DeNoise)),
                }),
            },
        };
    }
}

void SimulationRenderer::createRasterGraph(ImFont* labelFont)
{
    // Each selection of particles forms a layer of its own, so that the clouds of the fluids do not lift those of the energy particles above the
    // threshold of the metaballs. The energy particles thus form the same clouds as in the ray tracing.
    RenderBlock layerBlock;
    append(layerBlock, createFluidParticleSequences(FluidParticleSelection::Fluids));
    append(layerBlock, createFluidParticleSequences(FluidParticleSelection::EnergyParticles));
    layerBlock.emplace_back(createObjectSequence(1.0f, 1.0f, MetaballDensity::Brightness));
    RenderBlocks blocks{

        // Render block: Five outputs: clouds and cores of both layers of particles and the objects
        layerBlock,

        // Render block: Two outputs: the scene and the background. The morsels of the attack events are not processed like the objects, whose blur
        // would wipe them out.
        RenderBlock{
            RenderSequence().steps({
                _PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::FluidMerge).uniformFunc(getObjectMergeUniforms)),
                _AttackEventRenderStep::create(StepParameters().shader(ShaderSources::AttackEvent).addUniform("visibility", 1.0f).previousTargetSelection(0)),
                _DetonationEventRenderStep::create(StepParameters().shader(ShaderSources::DetonationEvent)),
            }),
            RenderSequence().steps(createBackgroundSteps()),
        },
    };
    append(blocks, createGlowAndBackgroundBlocks(labelFont));
    _rasterGraph = std::make_shared<_RenderGraph>(std::move(blocks), _geometryBuffers);
}

namespace
{
    IntVector2D perGasNode(_RayTracingResources const& resources, NumRenderObjects const&)
    {
        return resources.getGasGrid().size;
    }

    IntVector2D perShadowGridNode(_RayTracingResources const& resources, NumRenderObjects const&)
    {
        return resources.getShadowGrid().size;
    }

    IntVector2D perPixel(_RayTracingResources const& resources, NumRenderObjects const&)
    {
        return resources.getViewSize();
    }

    // The levels of an occlusion pyramid are computed one after the other, each from the level before. The pyramid of the gas grid starts with
    // the occlusion of the extracted objects, the pyramid of the shadow grid with the shadow grid itself.
    std::vector<RenderStep> createOcclusionPyramidSteps(RayTracingResources const& resources, bool shadowGrid)
    {
        using enum RayTracingResource;
        using enum RayTracingAccess;

        std::vector<RenderStep> result;
        for (auto level : std::views::iota(shadowGrid ? 1 : 0, RayTracingLayout::OcclusionLevels)) {
            RayTracingAccesses accesses{{shadowGrid ? ShadowGridImage : OcclusionImage, ReadWrite}};
            if (level == 0) {
                accesses.emplace_back(OcclusionAccumulation, Read);
            }
            result.emplace_back(_RayTracingComputeStep::create(
                resources,
                ComputeStepParameters()
                    .shader(std::format("{}#define OCCLUSION_LEVEL {}\n{}", shadowGrid ? "#define SHADOW_GRID\n" : "", level, Shaders::RayTracingOcclusionCS))
                    .workGroupSize({8, 8})
                    .dispatchSize([level, shadowGrid](_RayTracingResources const& resources, NumRenderObjects const&) {
                        auto const& size = shadowGrid ? resources.getShadowGrid().size : resources.getGasGrid().size;
                        auto scale = 1 << level;
                        return IntVector2D{(size.x + scale - 1) / scale, (size.y + scale - 1) / scale};
                    })
                    .reusedInStillPicture(true)
                    .reusedInNextFrame(true)
                    .accesses(accesses)
                    .requiresScene(!shadowGrid)));
        }
        return result;
    }

    // Everything that shines lights its surroundings, see Shaders/RayTracingLightCascadeCS.h
    std::vector<RenderStep> createGlobalLightSteps(RayTracingResources const& resources)
    {
        using enum RayTracingResource;
        using enum RayTracingAccess;

        auto createStep = [&](std::string const& shader, int gasNodesPerNode, RayTracingAccesses const& accesses) {
            return _RayTracingComputeStep::create(
                resources,
                ComputeStepParameters()
                    .shader(shader)
                    .workGroupSize({8, 8})
                    .dispatchSize([gasNodesPerNode](_RayTracingResources const& resources, NumRenderObjects const&) {
                        if (resources.getGlobalLightStrength() <= 0.0f) {
                            return IntVector2D();
                        }
                        auto const& size = resources.getGasGrid().size;
                        return IntVector2D{(size.x + gasNodesPerNode - 1) / gasNodesPerNode, (size.y + gasNodesPerNode - 1) / gasNodesPerNode};
                    })
                    .reusedInStillPicture(true)
                    .reusedInNextFrame(true)
                    .accesses(accesses));
        };
        std::vector<RenderStep> result{
            createStep(std::string(Shaders::RayTracingLightFieldCS), 1, {{LightFieldAccumulation, Read}, {GasImage, Read}, {LightFieldImage, ReadWrite}})};
        for (auto level : std::views::iota(1, RayTracingLayout::LightFieldLevels)) {
            result.emplace_back(createStep(
                std::format("#define LIGHT_FIELD\n#define OCCLUSION_LEVEL {}\n{}", level, Shaders::RayTracingOcclusionCS),
                1 << level,
                {{LightFieldImage, ReadWrite}}));
        }
        for (auto cascade : std::views::iota(0, RayTracingLayout::LightCascades) | std::views::reverse) {
            auto isLast = cascade == RayTracingLayout::LightCascades - 1;
            RayTracingAccesses accesses{{LightFieldImage, Read}};
            if (cascade == 0) {
                accesses.emplace_back(GasIrradiance, ReadWrite);
            } else {
                accesses.emplace_back(cascade % 2 == 0 ? LightCascadeImage0 : LightCascadeImage1, ReadWrite);
            }
            if (!isLast) {
                accesses.emplace_back(cascade % 2 == 0 ? LightCascadeImage1 : LightCascadeImage0, Read);
            }
            auto definitions = std::format(
                "#define LIGHT_CASCADE {}\n#define CASCADE_IMAGE lightCascadeImage{}\n#define NEXT_CASCADE lightCascadeSampler{}\n{}",
                cascade,
                cascade % 2,
                (cascade + 1) % 2,
                isLast ? "#define LAST_CASCADE\n" : "");
            auto step = _RayTracingComputeStep::create(
                resources,
                ComputeStepParameters()
                    .shader(definitions + std::string(Shaders::RayTracingLightCascadeCS))
                    .workGroupSize({8, 8})
                    .dispatchSize([cascade](_RayTracingResources const& resources, NumRenderObjects const&) {
                        if (resources.getGlobalLightStrength() <= 0.0f) {
                            return IntVector2D();
                        }
                        auto const& size = resources.getGasGrid().size;
                        auto scale = 1 << cascade;
                        return IntVector2D{(size.x + scale - 1) / scale * scale, (size.y + scale - 1) / scale * scale};
                    })
                    .reusedInStillPicture(true)
                    .reusedInNextFrame(true)
                    .accesses(accesses));
            result.emplace_back(step);
        }
        return result;
    }

    // Without ray tracing hardware, the boxes of the objects are entered into the slots of the scene grid
    std::vector<RenderStep> createSceneGridSteps(RayTracingResources const& resources)
    {
        using enum RayTracingResource;
        using enum RayTracingAccess;

        auto perBox = [](_RayTracingResources const&, NumRenderObjects const& numObjects) {
            return IntVector2D{toInt(std::max({numObjects.objects, numObjects.lineIndices / 2, numObjects.triangleIndices / 3})), 1};
        };
        auto perRow = [](_RayTracingResources const& resources, NumRenderObjects const&) { return IntVector2D{resources.getSceneGrid().size.y, 1}; };
        auto once = [](_RayTracingResources const&, NumRenderObjects const&) { return IntVector2D{1, 1}; };
        auto createStep =
            [&](std::string const& passes, IntVector2D const& workGroupSize, DispatchSizeFunc const& dispatchSize, RayTracingAccesses const& accesses) {
                return _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(passes + std::string(Shaders::RayTracingSceneGridCS))
                        .workGroupSize(workGroupSize)
                        .dispatchSize(dispatchSize)
                        .reusedInStillPicture(true)
                        .requiresScene(true)
                        .requiresTissue(true)
                        .accesses(accesses));
            };
        return {
            createStep(
                "#define PER_BOX\n#define COUNT_ENTRIES\n",
                {64, 1},
                perBox,
                {{SphereAabbs, Read}, {CapsuleAabbs, Read}, {TriangleAabbs, Read}, {SceneGridCounters, Clear}}),
            createStep("#define SUM_ROWS\n", {64, 1}, perRow, {{SceneGridCounters, Read}, {SceneGridStarts, ReadWrite}}),
            createStep("#define SUM_SLOTS\n", {1, 1}, once, {{SceneGridStarts, ReadWrite}}),
            createStep("#define START_ENTRIES\n", {64, 1}, perRow, {{SceneGridCounters, ReadWrite}, {SceneGridStarts, ReadWrite}}),
            createStep(
                "#define PER_BOX\n#define WRITE_ENTRIES\n",
                {64, 1},
                perBox,
                {{SphereAabbs, Read}, {CapsuleAabbs, Read}, {TriangleAabbs, Read}, {SceneGridCounters, ReadWrite}, {SceneGridEntries, ReadWrite}}),
        };
    }

    // The ray tracing steps compute into the shared resources, see RayTracingSteps.h
    std::vector<RenderStep> createRayTracingSteps(RayTracingResources const& resources)
    {
        using enum RayTracingResource;
        using enum RayTracingAccess;

        auto hardware = VulkanContext::get().isHardwareRayTracingSupported();
        auto threadsPerIrradianceNode = hardware ? ThreadsPerIrradianceNode : 1;
        IntVector2D irradianceWorkGroupSize{threadsPerIrradianceNode, ThreadsPerIrradianceGroup / threadsPerIrradianceNode};

        RayTracingAccesses prepareAccesses{
            {Spheres, ReadWrite},
            {SphereAabbs, ReadWrite},
            {CapsuleAabbs, ReadWrite},
            {TriangleAabbs, ReadWrite},
            {OcclusionAccumulation, Clear},
        };
        RayTracingAccesses sourceLightAccesses{
            {GasImage, Read},
            {ShadowGridImage, Read},
            {OcclusionImage, Read},
            {GasIrradiance, ReadWrite},
        };
        if (hardware) {
            prepareAccesses.emplace_back(ShadowCasters, ReadWrite);
            sourceLightAccesses.insert(sourceLightAccesses.end(), {{Scene, Read}, {Spheres, Read}, {ShadowCasters, Read}});
        }

        std::vector<RenderStep> steps{
            _RayTracingFrameStep::create(resources),
            _RayTracingComputeStep::create(
                resources,
                ComputeStepParameters()
                    .shader(std::string(Shaders::RayTracingPrepareCS))
                    .workGroupSize({64, 1})
                    .dispatchSize([](auto const&, NumRenderObjects const& numObjects) {
                        return IntVector2D{toInt(std::max({numObjects.objects, numObjects.lineIndices / 2, numObjects.triangleIndices / 3})), 1};
                    })
                    .reusedInStillPicture(true)
                    .accesses(prepareAccesses)
                    .requiresScene(true)),
        };
        if (hardware) {
            steps.emplace_back(_RayTracingSceneStep::create(resources));
        } else {
            std::ranges::move(createSceneGridSteps(resources), std::back_inserter(steps));
        }
        steps.insert(
            steps.end(),
            {
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingGasSplatCS))
                        .workGroupSize({64, 1})
                        .dispatchSize([](auto const&, NumRenderObjects const& numObjects) { return IntVector2D{toInt(numObjects.fluidParticles), 1}; })
                        .reusedInStillPicture(true)
                        .accesses({{GasAccumulation, Clear}, {LightFieldAccumulation, Clear}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingLightSplatCS))
                        .workGroupSize({64, 1})
                        .dispatchSize([](_RayTracingResources const& resources, NumRenderObjects const& numObjects) {
                            return resources.getGlobalLightStrength() > 0.0f ? IntVector2D{toInt(numObjects.objects), 1} : IntVector2D();
                        })
                        .reusedInStillPicture(true)
                        .reusedInNextFrame(true)
                        .accesses({{LightFieldAccumulation, ReadWrite}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingGasBlurCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perGasNode)
                        .reusedInStillPicture(true)
                        .accesses({{GasAccumulation, Read}, {GasIntermediate, ReadWrite}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::format("#define VERTICAL\n{}", Shaders::RayTracingGasBlurCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perGasNode)
                        .reusedInStillPicture(true)
                        .accesses({{GasIntermediate, Read}, {GasImage, ReadWrite}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingShadowGridCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perShadowGridNode)
                        .reusedInStillPicture(true)
                        .reusedInNextFrame(true)
                        .accesses({{GasIntermediate, ReadWrite}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::format("#define VERTICAL\n{}", Shaders::RayTracingShadowGridCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perShadowGridNode)
                        .reusedInStillPicture(true)
                        .reusedInNextFrame(true)
                        .accesses({{GasIntermediate, Read}, {ShadowGridImage, ReadWrite}})),
            });
        std::ranges::move(createOcclusionPyramidSteps(resources, true), std::back_inserter(steps));
        std::ranges::move(createOcclusionPyramidSteps(resources, false), std::back_inserter(steps));
        std::ranges::move(createGlobalLightSteps(resources), std::back_inserter(steps));
        steps.insert(
            steps.end(),
            {
                // The threads of a work group row share a node
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingGasIrradianceCS))
                        .workGroupSize(irradianceWorkGroupSize)
                        .dispatchSize([threadsPerIrradianceNode](_RayTracingResources const& resources, auto const&) {
                            auto const& size = resources.getGasGrid().sourceLightSize;
                            return IntVector2D{size.x * threadsPerIrradianceNode, size.y};
                        })
                        .reusedInStillPicture(true)
                        .reusedInNextFrame(true)
                        .accesses(sourceLightAccesses)),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingGasShadingCS) + std::string(Shaders::RayTracingTissueCS))
                        .shaderWithoutTissue(std::format("#define WITHOUT_TISSUE\n{}{}", Shaders::RayTracingGasShadingCS, Shaders::RayTracingTissueCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perPixel)
                        .accesses({{Scene, Read}, {Spheres, Read}, {GasImage, Read}, {GasIrradiance, Read}, {SceneColor, ReadWrite}})),
                _RayTracingComputeStep::create(
                    resources,
                    ComputeStepParameters()
                        .shader(std::string(Shaders::RayTracingAntiAliasingCS))
                        .workGroupSize({8, 8})
                        .dispatchSize(perPixel)
                        .antiAliasing(true)
                        .accesses({{SceneColor, Read}, {PreviousAntiAliased, Read}, {AntiAliased, ReadWrite}})),
            });
        return steps;
    }
}

void SimulationRenderer::createRayTracingGraph(ImFont* labelFont)
{
    _rayTracingResources = _RayTracingResources::create();

    // The ray tracing renders the fluids itself as gas, the energy particles and the cores of glowing fluids keep the look of the rasterized view
    auto particleBlock = createFluidParticleSequences(FluidParticleSelection::EnergyParticlesAndGlowCores);
    particleBlock.emplace_back(RenderSequence().steps(createBackgroundSteps()));

    // The merge adds the ray traced picture to the scene
    auto sceneSteps = createRayTracingSteps(_rayTracingResources);
    append(
        sceneSteps,
        std::vector<RenderStep>{
            _RayTracingMergeStep::create(_rayTracingResources, StepParameters().shader(ShaderSources::RayTracingMerge).uniformFunc(getRayTracingMergeUniforms)),
            _AttackEventRenderStep::create(
                StepParameters().shader(ShaderSources::AttackEvent).uniformFunc(getRayTracingAttackEventUniforms).previousTargetSelection(0)),
            _DetonationEventRenderStep::create(StepParameters().shader(ShaderSources::DetonationEvent)),
        });
    RenderBlocks blocks{

        // Render block: Three outputs: clouds and cores of the particles and the background
        particleBlock,

        // Render block: Three outputs: the background as ground, the particles and the rasterized objects, which replace the ray traced tissue when
        // zoomed out
        RenderBlock{
            createForwardSequence(2),
            RenderSequence().steps({_PostProcessingRenderStep::create(StepParameters().shader(ShaderSources::FluidMerge))}),
            createObjectSequence(RayTracedSolidBrightness, RayTracedCellBrightness, MetaballDensity::Coverage).skipFunc([](RenderView const& view) {
                return _RayTracingResources::getTissueVisibility(view) >= 1.0f;
            }),
        },

        // Render block: Two outputs: the scene and the background
        RenderBlock{
            RenderSequence().steps(sceneSteps),
            createForwardSequence(0),
        },
    };
    append(blocks, createGlowAndBackgroundBlocks(labelFont));
    _rayTracingGraph = std::make_shared<_RenderGraph>(std::move(blocks), _geometryBuffers);
}
