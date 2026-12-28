#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// GLSL program translated to one WGSL module with the entry points vertexMain and fragmentMain.
// WebGPU has neither points with a size nor geometry shaders. The vertex shader therefore fetches the vertices of a primitive itself, runs the
// vertex and geometry stage of the GLSL program and returns one of the resulting vertices.
struct WgslProgram
{
    // Bindings of group 0, the textures follow in the order of their names below
    static constexpr uint32_t UniformBinding = 0;
    static constexpr uint32_t VertexBinding = 1;
    static constexpr uint32_t IndexBinding = 2;
    static constexpr uint32_t SamplerBinding = 3;
    static constexpr uint32_t FirstTextureBinding = 4;

    // Precedes the uniforms of the program
    struct Header
    {
        float viewportSize[2];
        uint32_t indexed;
        uint32_t padding;
    };

    // Pipeline constants that describe the vertex buffer in words
    static constexpr char const* StrideConstant = "gpuStride";
    static constexpr char const* AttributeConstantPrefix = "gpuAttribute";

    struct Uniform
    {
        std::string name;
        uint32_t offset = 0;
    };

    std::string code;
    std::vector<Uniform> uniforms;
    uint32_t uniformBlockSize = sizeof(Header);
    std::vector<std::string> textures;
    std::vector<uint32_t> attributeLocations;

    // Per primitive
    uint32_t numInputVertices = 3;
    uint32_t numOutputVertices = 3;
};

// Supports the subset of GLSL that the shaders of the simulation use. Throws a std::runtime_error for anything else.
WgslProgram translateGlslToWgsl(std::string_view vertexSource, std::string_view fragmentSource, std::string_view geometrySource);

// Compute shader translated to a WGSL module with the entry point computeMain. The resources keep their bindings, those that the shader does
// not use are missing.
struct WgslComputeProgram
{
    static constexpr uint32_t SamplerBinding = 100;

    // WebGPU cannot read an image that the shader writes. It reads a copy of the image from before the shader instead, whose binding has this
    // offset.
    static constexpr uint32_t ImageCopyBindingOffset = 200;

    std::string code;
    std::vector<uint32_t> bindings;
    std::vector<uint32_t> imageCopyBindings;
    bool usesSampler = false;
};
WgslComputeProgram translateGlslToWgsl(std::string_view computeSource);
