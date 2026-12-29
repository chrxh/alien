#pragma once

#include <string_view>

namespace Shaders
{
    std::string_view const CopyFS = R"(
#version 450
out vec4 FragColor;

in vec2 texCoord;

uniform sampler2D inputTexture1;

void main()
{
    FragColor = texture(inputTexture1, texCoord);
}
)";
}
