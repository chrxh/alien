#include <Rendering/Impl/Shader.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <ranges>
#include <string>

#include <Engine/Interface/GeometryBuffers.h>

#include <Rendering/Impl/VulkanContext.h>

#include "VulkanCommands.h"
#include "../WebGpuContext.h"

/************************************************************************/
/* WebGPU version of source/Rendering/Impl/Shader.cpp                   */
/************************************************************************/
namespace
{
    struct VertexInputDescription
    {
        size_t stride = 0;
        std::vector<size_t> offsets;  // Index = location
    };

    VertexInputDescription getVertexInputDescription(VertexLayout layout)
    {
        switch (layout) {
        case VertexLayout::FullscreenQuad:
            return {5 * sizeof(float), {0, 3 * sizeof(float)}};
        case VertexLayout::Objects:
            return {
                sizeof(ObjectVertexData),
                {
                    offsetof(ObjectVertexData, pos),
                    offsetof(ObjectVertexData, color),
                    offsetof(ObjectVertexData, state),
                    offsetof(ObjectVertexData, highlightIntensity),
                }};
        case VertexLayout::FluidParticles:
            return {
                sizeof(FluidParticleVertexData),
                {
                    offsetof(FluidParticleVertexData, pos),
                    offsetof(FluidParticleVertexData, color),
                    offsetof(FluidParticleVertexData, glow),
                    offsetof(FluidParticleVertexData, vel),
                }};
        case VertexLayout::Locations:
            return {
                sizeof(LocationVertexData),
                {
                    offsetof(LocationVertexData, pos),
                    offsetof(LocationVertexData, color),
                    offsetof(LocationVertexData, shapeType),
                    offsetof(LocationVertexData, dimension1),
                    offsetof(LocationVertexData, dimension2),
                    offsetof(LocationVertexData, fadeoutRadius),
                    offsetof(LocationVertexData, opacity),
                    offsetof(LocationVertexData, fieldType),
                    offsetof(LocationVertexData, fieldParam1),
                    offsetof(LocationVertexData, fieldParam2),
                    offsetof(LocationVertexData, colored),
                }};
        case VertexLayout::SelectedObjects:
            return {sizeof(SelectedObjectVertexData), {offsetof(SelectedObjectVertexData, pos)}};
        case VertexLayout::SelectedConnections:
            return {
                sizeof(ConnectionArrowVertexData),
                {
                    offsetof(ConnectionArrowVertexData, pos),
                    offsetof(ConnectionArrowVertexData, color),
                    offsetof(ConnectionArrowVertexData, connectionWeightToObject1),
                    offsetof(ConnectionArrowVertexData, connectionWeightToObject2),
                }};
        case VertexLayout::AttackEvents:
            return {
                sizeof(AttackEventVertexData),
                {
                    offsetof(AttackEventVertexData, pos),
                    offsetof(AttackEventVertexData, color),
                    offsetof(AttackEventVertexData, intensity),
                    offsetof(AttackEventVertexData, seed),
                }};
        case VertexLayout::DetonationInstances:
            return {4 * sizeof(float), {0, 2 * sizeof(float), 3 * sizeof(float)}};
        default:
            return {};
        }
    }

    wgpu::BlendComponent getBlendComponent(BlendMode blendMode)
    {
        wgpu::BlendComponent result;
        result.srcFactor = blendMode == BlendMode::Additive ? wgpu::BlendFactor::One : wgpu::BlendFactor::SrcAlpha;
        result.dstFactor = blendMode == BlendMode::AlphaBlend ? wgpu::BlendFactor::OneMinusSrcAlpha : wgpu::BlendFactor::One;
        return result;
    }
}

Shader _Shader::createFromSource(std::string_view vertexSource, std::string_view fragmentSource, std::string_view geometrySource)
{
    return Shader(new _Shader(vertexSource, fragmentSource, geometrySource));
}

_Shader::~_Shader()
{
    // The objects of WebGPU are reference counted
    for (auto const& pipeline : _pipelines | std::views::values) {
        delete pipeline;
    }
    for (auto const& module : _modules | std::views::values) {
        delete module;
    }
    delete _pipelineLayout;
    delete _descriptorSetLayout;
}

void _Shader::setBool(std::string const& name, bool value)
{
    setInt(name, value ? 1 : 0);
}

void _Shader::setInt(std::string const& name, int value)
{
    setValue(name, &value, sizeof(int));
}

void _Shader::setFloat(std::string const& name, float value)
{
    setValue(name, &value, sizeof(float));
}

void _Shader::setVec2(std::string const& name, RealVector2D const& value)
{
    float values[] = {value.x, value.y};
    setValue(name, values, sizeof(values));
}

void _Shader::setVec3(std::string const& name, FloatColorRGB const& value)
{
    float values[] = {value.r, value.g, value.b};
    setValue(name, values, sizeof(values));
}

void _Shader::setTexture(std::string const& name, VulkanImage const& image)
{
    if (auto findResult = _samplerBindings.find(name); findResult != _samplerBindings.end()) {
        _boundTextures.insert_or_assign(findResult->second, image.view);
    }
}

void _Shader::bind(VkCommandBuffer commandBuffer, PipelineState const& state)
{
    std::vector<VkImageView> textures(_samplerBindings.size(), VulkanContext::get().getDummyImage().view);
    for (auto const& [index, view] : _boundTextures) {
        textures.at(index) = view;
    }
    _boundTextures.clear();
    commandBuffer->shader = VkCommandBuffer_T::ShaderBinding{
        .module = _modules.front().second,
        .layout = _descriptorSetLayout,
        .pipeline = getPipeline(state),
        .uniformData = _uniformData,
        .textures = std::move(textures),
    };
}

_Shader::_Shader(std::string_view vertexSource, std::string_view fragmentSource, std::string_view geometrySource)
{
    auto const& device = WebGpuContext::get().getDevice();
    auto program = translateGlslToWgsl(vertexSource, fragmentSource, geometrySource);

    for (auto const& uniform : program.uniforms) {
        _uniformOffsets.emplace(uniform.name, uniform.offset);
    }
    _uniformData.resize(program.uniformBlockSize, 0);
    for (auto const& [index, texture] : std::views::zip(std::views::iota(0u), program.textures)) {
        _samplerBindings.emplace(texture, index);
    }
    _vertexInputLocations = {program.attributeLocations.begin(), program.attributeLocations.end()};

    std::vector<wgpu::BindGroupLayoutEntry> entries(WgslProgram::FirstTextureBinding + program.textures.size());
    for (auto const& [index, entry] : std::views::zip(std::views::iota(0u), entries)) {
        entry.binding = index;
        entry.visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
        if (index == WgslProgram::UniformBinding) {
            entry.buffer.type = wgpu::BufferBindingType::Uniform;
        } else if (index == WgslProgram::VertexBinding || index == WgslProgram::IndexBinding) {
            entry.buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
        } else if (index == WgslProgram::SamplerBinding) {
            entry.sampler.type = wgpu::SamplerBindingType::Filtering;
        } else {
            entry.texture.sampleType = wgpu::TextureSampleType::Float;
        }
    }
    wgpu::BindGroupLayoutDescriptor layoutDescriptor;
    layoutDescriptor.entryCount = entries.size();
    layoutDescriptor.entries = entries.data();
    _descriptorSetLayout = new VkDescriptorSetLayout_T{device.CreateBindGroupLayout(&layoutDescriptor)};

    wgpu::PipelineLayoutDescriptor pipelineLayoutDescriptor;
    pipelineLayoutDescriptor.bindGroupLayoutCount = 1;
    pipelineLayoutDescriptor.bindGroupLayouts = &_descriptorSetLayout->layout;
    _pipelineLayout = new VkPipelineLayout_T{device.CreatePipelineLayout(&pipelineLayoutDescriptor)};

    auto module = webgpu::createShaderModule(program.code);
    _modules.emplace_back(0, new VkShaderModule_T{.program = std::move(program), .module = module});
}

void _Shader::setValue(std::string const& name, void const* data, size_t size)
{
    if (auto findResult = _uniformOffsets.find(name); findResult != _uniformOffsets.end()) {
        std::memcpy(_uniformData.data() + findResult->second, data, size);
    }
}

VkPipeline _Shader::getPipeline(PipelineState const& state)
{
    if (auto findResult = _pipelines.find(state); findResult != _pipelines.end()) {
        return findResult->second;
    }
    auto const& module = _modules.front().second->module;

    // The vertex shader reads the attributes itself
    auto vertexInput = getVertexInputDescription(state.vertexLayout);
    std::vector<std::pair<std::string, size_t>> layoutConstants{{WgslProgram::StrideConstant, vertexInput.stride}};
    for (auto const& location : _vertexInputLocations) {
        layoutConstants.emplace_back(WgslProgram::AttributeConstantPrefix + std::to_string(location), vertexInput.offsets.at(location));
    }
    std::vector<wgpu::ConstantEntry> constants;
    for (auto const& [name, value] : layoutConstants) {
        wgpu::ConstantEntry constant;
        constant.key = wgpu::StringView(name.data(), name.size());
        constant.value = static_cast<double>(value / sizeof(uint32_t));
        constants.emplace_back(constant);
    }

    wgpu::BlendState blend;
    blend.color = getBlendComponent(state.blendMode);
    blend.alpha = blend.color;
    wgpu::ColorTargetState target;
    target.format = webgpu::toTextureFormat(state.colorFormat);
    target.blend = state.blendMode != BlendMode::None ? &blend : nullptr;
    wgpu::FragmentState fragment;
    fragment.module = module;
    fragment.targetCount = 1;
    fragment.targets = &target;
    wgpu::DepthStencilState depth;

    wgpu::RenderPipelineDescriptor descriptor;
    descriptor.layout = _pipelineLayout->layout;
    descriptor.vertex.module = module;
    descriptor.vertex.constantCount = constants.size();
    descriptor.vertex.constants = constants.data();
    descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    descriptor.fragment = &fragment;
    if (state.depthTest != DepthTest::None) {
        depth.format = webgpu::toTextureFormat(state.depthFormat);
        depth.depthWriteEnabled = wgpu::OptionalBool::True;
        depth.depthCompare = state.depthTest == DepthTest::LessOrEqual ? wgpu::CompareFunction::LessEqual : wgpu::CompareFunction::Less;
        descriptor.depthStencil = &depth;
    }
    auto result = new VkPipeline_T{.pipeline = WebGpuContext::get().getDevice().CreateRenderPipeline(&descriptor)};
    _pipelines.emplace(state, result);
    return result;
}
