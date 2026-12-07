#pragma once

#include <cstdint>
#include <string>
#include <string_view>

struct ExpandedGeometryShader
{
    std::string vertexSource;
    uint32_t inputVertices = 0;
    uint32_t outputVertices = 0;
};

class GeometryShaderExpansion
{
public:
    static ExpandedGeometryShader translate(std::string_view vertexSource, std::string_view geometrySource);
};
