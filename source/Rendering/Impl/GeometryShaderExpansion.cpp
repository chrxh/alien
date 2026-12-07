#include "GeometryShaderExpansion.h"

#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <regex>

namespace
{
    struct Variable
    {
        std::string type;
        std::string name;
        uint32_t location = 0;
    };

    std::string replaceWord(std::string const& source, std::string const& word, std::string const& replacement)
    {
        return std::regex_replace(source, std::regex("\\b" + word + "\\b"), replacement);
    }

    std::vector<std::string> lines(std::string_view source)
    {
        std::vector<std::string> result;
        std::istringstream stream{std::string(source)};
        for (std::string line; std::getline(stream, line);)
        {
            result.emplace_back(line);
        }
        return result;
    }

    std::string readAttribute(Variable const& input)
    {
        auto components = 1;
        auto integer = input.type == "int" || input.type.starts_with("ivec");
        auto unsignedInteger = input.type == "uint" || input.type.starts_with("uvec");
        if (input.type.starts_with("vec") || input.type.starts_with("ivec") || input.type.starts_with("uvec"))
        {
            components = input.type.back() - '0';
        }
        else if (input.type != "float" && !integer && !unsignedInteger)
        {
            throw std::invalid_argument("Unsupported geometry expansion attribute type: " + input.type);
        }
        std::string result = input.type + "(";
        for (int component = 0; component < components; ++component)
        {
            if (component > 0)
            {
                result += ", ";
            }
            auto value = "alienVertices[alienBase + uint(alienOffset" + std::to_string(input.location) + ") / 4u + " + std::to_string(component) + "u]";
            result += integer ? "int(" + value + ")" : unsignedInteger ? value : "uintBitsToFloat(" + value + ")";
        }
        return result + ")";
    }
}

ExpandedGeometryShader GeometryShaderExpansion::translate(std::string_view vertexSource, std::string_view geometrySource)
{
    // This adapter implements the point/line/triangle-to-triangle-strip dialect used by ALIEN's raster shaders.
    // Reject other geometry builtins rather than silently changing their semantics.
    static std::regex const unsupported(
        R"(\b(gl_PrimitiveIDIn|gl_PrimitiveID|gl_InvocationID|gl_Layer|gl_ViewportIndex|gl_PointSize|gl_ClipDistance|gl_CullDistance|EmitStreamVertex|EndStreamPrimitive|gl_VertexID|gl_VertexIndex|gl_InstanceID|gl_InstanceIndex)\b)");
    auto sourceWithoutComments = [](std::string_view source)
    { return std::regex_replace(std::regex_replace(std::string(source), std::regex(R"(/\*[\s\S]*?\*/)"), ""), std::regex(R"(//[^\n]*)"), ""); };
    auto vertex = sourceWithoutComments(vertexSource);
    auto geometry = sourceWithoutComments(geometrySource);
    if (std::regex_search(vertex, unsupported) || std::regex_search(geometry, unsupported))
    {
        throw std::invalid_argument("Unsupported builtin in geometry expansion shader");
    }

    static std::regex const inputLayout(R"(^\s*layout\s*\(\s*(points|lines|triangles)\s*\)\s*in\s*;\s*$)");
    static std::regex const outputLayout(R"(^\s*layout\s*\(\s*triangle_strip\s*,\s*max_vertices\s*=\s*(\d+)\s*\)\s*out\s*;\s*$)");
    static std::regex const attribute(R"(^\s*layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*in\s+(\w+)\s+(\w+)\s*;\s*$)");
    static std::regex const interface(R"(^\s*((?:flat|smooth|noperspective)\s+)?(in|out)\s+(\w+)\s+(\w+)\s*(\[\s*\])?\s*;\s*$)");
    static std::regex const uniform(R"(^\s*uniform\s+\w+\s+(\w+)\s*;\s*$)");
    static std::regex const declaration(R"(\b(?:void|bool|int|uint|float|[iu]?vec[234]|mat[234])\s+(\w+))");
    ExpandedGeometryShader result;
    uint32_t maxVertices = 0;
    std::vector<Variable> attributes;
    std::map<std::string, std::string> vertexOutputs;
    std::vector<Variable> geometryInputs;
    std::vector<Variable> geometryOutputs;
    std::set<std::string> uniformNames;
    std::string vertexBody;
    std::string geometryBody;
    std::string globals;

    for (auto const& line : lines(vertex))
    {
        std::smatch match;
        if (line.find("#version") != std::string::npos)
        {
            continue;
        }
        if (std::regex_match(line, match, attribute))
        {
            attributes.push_back({match[2].str(), match[3].str(), static_cast<uint32_t>(std::stoul(match[1].str()))});
            vertexBody += match[2].str() + " " + match[3].str() + ";\n";
        }
        else if (std::regex_match(line, match, interface) && match[2].str() == "out" && !match[5].matched)
        {
            vertexOutputs.emplace(match[4].str(), match[3].str());
            vertexBody += match[3].str() + " " + match[4].str() + ";\n";
        }
        else if (std::regex_match(line, match, uniform))
        {
            uniformNames.insert(match[1].str());
            globals += line + "\n";
        }
        else
        {
            vertexBody += line + "\n";
        }
    }
    std::set<std::string> vertexNames;
    for (auto it = std::sregex_iterator(vertexBody.begin(), vertexBody.end(), declaration); it != std::sregex_iterator(); ++it)
    {
        auto name = (*it)[1].str();
        if (!uniformNames.contains(name))
        {
            vertexNames.insert(name);
        }
    }
    if (!vertexNames.contains("main"))
    {
        throw std::invalid_argument("Geometry expansion vertex shader has no main function");
    }
    for (auto const& name : vertexNames)
    {
        vertexBody = replaceWord(vertexBody, name, "alienVs_" + name);
    }
    vertexBody = replaceWord(vertexBody, "gl_Position", "alienVsPosition");

    for (auto const& line : lines(geometry))
    {
        std::smatch match;
        if (line.find("#version") != std::string::npos)
        {
            continue;
        }
        if (std::regex_match(line, match, inputLayout))
        {
            result.inputVertices = match[1].str() == "points" ? 1 : match[1].str() == "lines" ? 2 : 3;
        }
        else if (std::regex_match(line, match, outputLayout))
        {
            maxVertices = static_cast<uint32_t>(std::stoul(match[1].str()));
        }
        else if (std::regex_match(line, match, interface))
        {
            Variable variable{match[3].str(), match[4].str()};
            if (match[2].str() == "in" && match[5].matched)
            {
                geometryInputs.emplace_back(variable);
            }
            else if (match[2].str() == "out" && !match[5].matched)
            {
                geometryOutputs.emplace_back(variable);
                globals += line + "\n";
            }
            else
            {
                throw std::invalid_argument("Unsupported geometry expansion interface");
            }
        }
        else if (std::regex_match(line, uniform))
        {
            globals += line + "\n";
        }
        else if (line.find("layout") != std::string::npos)
        {
            throw std::invalid_argument("Unsupported geometry expansion layout");
        }
        else
        {
            geometryBody += line + "\n";
        }
    }
    if (result.inputVertices == 0 || maxVertices < 3 || maxVertices > 256 || geometryOutputs.empty())
    {
        throw std::invalid_argument("Invalid geometry expansion primitive layout");
    }
    result.outputVertices = (maxVertices - 2) * 3;
    geometryBody = replaceWord(geometryBody, "main", "alienGeometryMain");
    geometryBody = replaceWord(geometryBody, "gl_in", "alienInput");
    geometryBody = std::regex_replace(geometryBody, std::regex(R"((\balienInput\s*\[[^\]]+\]\s*\.)gl_Position\b)"), "$1position");
    geometryBody = replaceWord(geometryBody, "EmitVertex", "alienEmitVertex");
    geometryBody = replaceWord(geometryBody, "EndPrimitive", "alienEndPrimitive");

    std::string declarations = R"(
layout(set = 1, binding = 0, std430) readonly buffer AlienVertices { uint alienVertices[]; };
layout(set = 1, binding = 1, std430) readonly buffer AlienIndices { uint alienIndices[]; };
uniform int alienVertexStride;
uniform int alienIndexed;
vec4 alienVsPosition;
struct AlienInputVertex { vec4 position; };
)";
    declarations += "AlienInputVertex alienInput[" + std::to_string(result.inputVertices) + "];\n";
    for (auto const& input : geometryInputs)
    {
        if (!vertexOutputs.contains(input.name) || vertexOutputs.at(input.name) != input.type)
        {
            throw std::invalid_argument("Geometry expansion stage interface mismatch: " + input.name);
        }
        declarations += input.type + " " + input.name + "[" + std::to_string(result.inputVertices) + "];\n";
    }
    for (auto const& input : attributes)
    {
        declarations += "uniform int alienOffset" + std::to_string(input.location) + ";\n";
    }
    declarations += "struct AlienExpandedVertex { vec4 position;\n";
    for (auto const& output : geometryOutputs)
    {
        declarations += output.type + " " + output.name + ";\n";
    }
    declarations += R"(};
AlienExpandedVertex alienRing[3];
AlienExpandedVertex alienResult;
int alienStripVertices = 0;
int alienTriangle = 0;
void alienEmitVertex()
{
    int slot = alienStripVertices % 3;
    alienRing[slot].position = gl_Position;
)";
    for (auto const& output : geometryOutputs)
    {
        declarations += "    alienRing[slot]." + output.name + " = " + output.name + ";\n";
    }
    declarations += R"(
    if (alienStripVertices >= 2)
    {
        if (alienTriangle == gl_VertexIndex / 3)
        {
            int corner = gl_VertexIndex % 3;
            int stripTriangle = alienStripVertices - 2;
            if ((stripTriangle & 1) != 0 && corner != 0)
            {
                corner = 3 - corner;
            }
            alienResult = alienRing[(stripTriangle + corner) % 3];
        }
        ++alienTriangle;
    }
    ++alienStripVertices;
}
void alienEndPrimitive()
{
    alienStripVertices = 0;
}
)";
    std::string main = "\nvoid main()\n{\n    alienResult.position = vec4(-2.0, -2.0, 0.0, 1.0);\n";
    for (auto const& output : geometryOutputs)
    {
        main += "    alienResult." + output.name + " = " + output.type + "(0);\n";
    }
    main += "    for (int i = 0; i < " + std::to_string(result.inputVertices) + "; ++i)\n    {\n";
    main += "        uint alienVertex = uint(gl_InstanceIndex) * " + std::to_string(result.inputVertices) + "u + uint(i);\n";
    main += "        if (alienIndexed != 0) { alienVertex = alienIndices[alienVertex]; }\n";
    main += "        uint alienBase = alienVertex * uint(alienVertexStride) / 4u;\n";
    for (auto const& input : attributes)
    {
        main += "        alienVs_" + input.name + " = " + readAttribute(input) + ";\n";
    }
    main += "        alienVs_main();\n        alienInput[i].position = alienVsPosition;\n";
    for (auto const& input : geometryInputs)
    {
        main += "        " + input.name + "[i] = alienVs_" + input.name + ";\n";
    }
    main += "    }\n    alienGeometryMain();\n    gl_Position = alienResult.position;\n";
    for (auto const& output : geometryOutputs)
    {
        main += "    " + output.name + " = alienResult." + output.name + ";\n";
    }
    main += "}\n";
    result.vertexSource = "#version 450\n" + globals + declarations + vertexBody + geometryBody + main;
    return result;
}
