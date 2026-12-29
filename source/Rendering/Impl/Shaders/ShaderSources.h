#pragma once

#include <string_view>

#include <Rendering/Impl/Shaders/AllShaders.h>

namespace ShaderSources
{
    struct ShaderSource
    {
        std::string_view vertex;
        std::string_view fragment;
        std::string_view geometry;
    };

    inline ShaderSource const AttackEvent{Shaders::AttackEventVS, Shaders::AttackEventFS, Shaders::AttackEventGS};
    inline ShaderSource const Background{Shaders::BackgroundVS, Shaders::BackgroundFS};
    inline ShaderSource const BlurHorizontal{Shaders::BlurHorizontalVS, Shaders::BlurHorizontalFS};
    inline ShaderSource const BlurVertical{Shaders::BlurVerticalVS, Shaders::BlurVerticalFS};
    inline ShaderSource const NonFluidObject{Shaders::NonFluidObjectVS, Shaders::NonFluidObjectFS};
    inline ShaderSource const CellTypeOverlay{Shaders::CellTypeOverlayVS, Shaders::CellTypeOverlayFS, Shaders::CellTypeOverlayGS};
    inline ShaderSource const Copy{Shaders::PostProcessingVS, Shaders::CopyFS};
    inline ShaderSource const DetonationEvent{Shaders::DetonationEventVS, Shaders::DetonationEventFS, Shaders::DetonationEventGS};
    inline ShaderSource const DeNoise{Shaders::DeNoiseVS, Shaders::DeNoiseFS};
    inline ShaderSource const DownSampler{Shaders::DownSamplerVS, Shaders::DownSamplerFS};
    inline ShaderSource const FinalMerge{Shaders::PostProcessingVS, Shaders::FinalMergeFS};
    inline ShaderSource const FluidMerge{Shaders::PostProcessingVS, Shaders::FluidMergeFS};
    inline ShaderSource const FluidParticle{Shaders::FluidParticleVS, Shaders::FluidParticleFS};
    inline ShaderSource const Fresnel{Shaders::FresnelVS, Shaders::FresnelFS};
    inline ShaderSource const GlowSource{Shaders::PostProcessingVS, Shaders::GlowSourceFS};
    inline ShaderSource const GridLines{Shaders::GridLinesVS, Shaders::GridLinesFS};
    inline ShaderSource const Line{Shaders::LineVS, Shaders::LineFS, Shaders::LineGS};
    inline ShaderSource const Location{Shaders::LocationVS, Shaders::LocationFS, Shaders::LocationGS};
    inline ShaderSource const MergeLayers{Shaders::MergeLayersVS, Shaders::MergeLayersFS};
    inline ShaderSource const Metaballs{Shaders::MetaballsVS, Shaders::MetaballsFS};
    inline ShaderSource const ModuloCopy{Shaders::ModuloCopyVS, Shaders::ModuloCopyFS};
    inline ShaderSource const OrganicSurface{Shaders::OrganicSurfaceVS, Shaders::OrganicSurfaceFS};
    inline ShaderSource const RayTracingMerge{Shaders::PostProcessingVS, Shaders::RayTracingMergeFS};
    inline ShaderSource const SelectedConnection{Shaders::SelectedConnectionVS, Shaders::SelectedConnectionFS, Shaders::SelectedConnectionGS};
    inline ShaderSource const SelectedObject{Shaders::SelectedObjectVS, Shaders::SelectedObjectFS, Shaders::SelectedObjectGS};
    inline ShaderSource const SubsurfaceScatter{Shaders::SubsurfaceScatterVS, Shaders::SubsurfaceScatterFS};
    inline ShaderSource const Triangle{Shaders::TriangleVS, Shaders::TriangleFS, Shaders::TriangleGS};
    inline ShaderSource const UpSampler{Shaders::UpSamplerVS, Shaders::UpSamplerFS};
}
