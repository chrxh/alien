#include "GlslToWgsl.h"

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <utility>
#include <cctype>
#include <format>

namespace
{
    auto constexpr UnknownArraySize = "?";

    struct Type
    {
        std::string name = "void";  // GLSL name
        std::string arraySize;      // Constant expression
    };

    struct Token
    {
        enum class Kind
        {
            Identifier,
            Integer,
            Float,
            Operator,
            End
        };
        Kind kind = Kind::End;
        std::string text;
    };

    struct Expression
    {
        std::string code;
        Type type;
        bool integerLiteral = false;
        std::string resource;  // Name of the resource of a compute shader that the expression accesses
    };

    struct Symbol
    {
        std::string code;
        Type type;
        std::string resource;
    };

    struct Parameter
    {
        std::string name;
        Type type;
        bool reference = false;
    };

    struct Function
    {
        std::string code;
        Type returnType;
        std::vector<Parameter> parameters;
        size_t bodyPosition = 0;
        bool needed = false;
    };

    struct Variable
    {
        std::string name;
        Type type;
        bool flat = false;
        uint32_t location = 0;
    };

    // Buffer, texture or image of a compute shader
    struct Resource
    {
        enum class Kind
        {
            UniformBlock,
            StorageBuffer,
            Image,
            Texture
        };
        Kind kind = Kind::UniformBlock;
        uint32_t binding = 0;
        Type type;
        bool used = false;
        bool written = false;
        bool atomic = false;
        bool loaded = false;
    };

    enum class Stage
    {
        Vertex,
        Geometry,
        Fragment,
        Compute
    };

    std::string_view getPrefix(Stage stage)
    {
        switch (stage) {
        case Stage::Vertex:
            return "vs_";
        case Stage::Geometry:
            return "gs_";
        case Stage::Fragment:
            return "fs_";
        default:
            return "cs_";
        }
    }

    [[noreturn]] void fail(std::string const& message)
    {
        throw std::runtime_error("Shader translation: " + message);
    }

    std::map<std::string, std::string> const TypeNames = {
        {"void", "void"},
        {"float", "f32"},
        {"int", "i32"},
        {"uint", "u32"},
        {"bool", "bool"},
        {"vec2", "vec2f"},
        {"vec3", "vec3f"},
        {"vec4", "vec4f"},
        {"ivec2", "vec2i"},
        {"ivec3", "vec3i"},
        {"ivec4", "vec4i"},
        {"uvec2", "vec2u"},
        {"uvec3", "vec3u"},
        {"uvec4", "vec4u"},
        {"bvec2", "vec2<bool>"},
        {"bvec3", "vec3<bool>"},
        {"bvec4", "vec4<bool>"},
        {"mat2", "mat2x2f"},
        {"sampler2D", "texture_2d<f32>"},
    };

    // The names that are not built in belong to the structs of the shader
    std::string toWgsl(Type const& type)
    {
        auto findResult = TypeNames.find(type.name);
        auto name = findResult != TypeNames.end() ? findResult->second : "s_" + type.name;
        if (type.arraySize.empty()) {
            return name;
        }
        return type.arraySize == UnknownArraySize ? std::format("array<{}>", name) : std::format("array<{}, {}>", name, type.arraySize);
    }

    // The kinds of numbers in the order in which GLSL converts them implicitly
    enum class NumberKind
    {
        None,
        Int,
        Uint,
        Float
    };

    NumberKind getKind(Type const& type)
    {
        if (!type.arraySize.empty()) {
            return NumberKind::None;
        }
        static std::map<std::string, NumberKind> const Kinds = {
            {"int", NumberKind::Int},
            {"ivec2", NumberKind::Int},
            {"ivec3", NumberKind::Int},
            {"ivec4", NumberKind::Int},
            {"uint", NumberKind::Uint},
            {"uvec2", NumberKind::Uint},
            {"uvec3", NumberKind::Uint},
            {"uvec4", NumberKind::Uint},
            {"float", NumberKind::Float},
            {"vec2", NumberKind::Float},
            {"vec3", NumberKind::Float},
            {"vec4", NumberKind::Float},
        };
        auto findResult = Kinds.find(type.name);
        return findResult != Kinds.end() ? findResult->second : NumberKind::None;
    }

    int getNumComponents(Type const& type)
    {
        auto isVector = getKind(type) != NumberKind::None || type.name.starts_with("bvec");
        auto last = type.name.back();
        return isVector && last >= '2' && last <= '4' ? last - '0' : 1;
    }

    bool isInteger(Type const& type)
    {
        return getKind(type) == NumberKind::Int || getKind(type) == NumberKind::Uint;
    }

    Type makeType(NumberKind kind, int numComponents)
    {
        if (numComponents == 1) {
            return {kind == NumberKind::Int ? "int" : kind == NumberKind::Uint ? "uint" : kind == NumberKind::Float ? "float" : "bool"};
        }
        auto prefix = kind == NumberKind::Int ? "i" : kind == NumberKind::Uint ? "u" : kind == NumberKind::Float ? "" : "b";
        return {std::format("{}vec{}", prefix, numComponents)};
    }

    Expression convert(Expression const& expression, NumberKind kind)
    {
        auto sourceKind = getKind(expression.type);
        if (sourceKind == kind || sourceKind == NumberKind::None || kind == NumberKind::None) {
            return expression;
        }
        auto type = makeType(kind, getNumComponents(expression.type));
        if (expression.integerLiteral) {
            return {expression.code + (kind == NumberKind::Float ? ".0" : kind == NumberKind::Uint ? "u" : ""), type};
        }
        return {std::format("{}({})", toWgsl(type), expression.code), type};
    }

    Expression convert(Expression const& expression, Type const& target)
    {
        return convert(expression, getKind(target));
    }

    // Converts numbers of different kinds into the one that GLSL uses for operations on them
    template <typename Expressions>
    NumberKind unify(Expressions& expressions)
    {
        auto result = NumberKind::None;
        for (Expression const& expression : expressions) {
            result = std::max(result, getKind(expression.type));
        }
        for (Expression& expression : expressions) {
            expression = convert(expression, result);
        }
        return result;
    }

    // --- lexical analysis ---

    std::string removeComments(std::string_view source)
    {
        std::string result;
        for (size_t i = 0; i < source.size(); ++i) {
            if (source.substr(i, 2) == "//") {
                i = std::min(source.find('\n', i), source.size() - 1);
                result += '\n';
            } else if (source.substr(i, 2) == "/*") {
                i = std::min(source.find("*/", i), source.size() - 2) + 1;
                result += ' ';
            } else if (source.at(i) != '\r') {
                result += source.at(i);
            }
        }
        return result;
    }

    std::vector<Token> tokenize(std::string const& source)
    {
        static std::vector<std::string> const Operators = {
            "<<=", ">>=", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>"};
        std::vector<Token> result;
        auto isIdentifierCharacter = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
        for (size_t i = 0; i < source.size();) {
            auto character = source.at(i);
            if (std::isspace(static_cast<unsigned char>(character))) {
                ++i;
            } else if (std::isdigit(static_cast<unsigned char>(character)) || (character == '.' && i + 1 < source.size() && std::isdigit(source.at(i + 1)))) {
                auto end = i;
                auto hexadecimal = source.compare(i, 2, "0x") == 0 || source.compare(i, 2, "0X") == 0;
                while (end < source.size()) {
                    auto exponentSign =
                        (source.at(end) == '-' || source.at(end) == '+') && !hexadecimal && (source.at(end - 1) == 'e' || source.at(end - 1) == 'E');
                    if (!isIdentifierCharacter(source.at(end)) && source.at(end) != '.' && !exponentSign) {
                        break;
                    }
                    ++end;
                }
                auto text = source.substr(i, end - i);
                i = end;
                auto isFloatLiteral = !hexadecimal && text.find_first_of(".eEf") != std::string::npos;
                if (isFloatLiteral && text.back() == 'f') {
                    text.pop_back();
                }
                result.emplace_back(Token{isFloatLiteral ? Token::Kind::Float : Token::Kind::Integer, text});
            } else if (isIdentifierCharacter(character)) {
                auto end = i;
                while (end < source.size() && isIdentifierCharacter(source.at(end))) {
                    ++end;
                }
                result.emplace_back(Token{Token::Kind::Identifier, source.substr(i, end - i)});
                i = end;
            } else {
                auto text = std::string(1, character);
                for (auto const& candidate : Operators) {
                    if (source.compare(i, candidate.size(), candidate) == 0) {
                        text = candidate;
                        break;
                    }
                }
                result.emplace_back(Token{Token::Kind::Operator, text});
                i += text.size();
            }
        }
        return result;
    }

    // Applies the definitions without parameters and the conditions
    std::vector<Token> preprocess(std::string_view source)
    {
        std::map<std::string, std::vector<Token>> definitions;
        std::vector<bool> conditions;
        std::vector<Token> result;
        for (auto const& range : removeComments(source) | std::views::split('\n')) {
            auto line = std::string(range.begin(), range.end());
            auto begin = line.find_first_not_of(" \t");
            auto active = std::ranges::find(conditions, false) == conditions.end();
            if (begin != std::string::npos && line.at(begin) == '#') {
                auto tokens = tokenize(line.substr(begin + 1));
                auto const& directive = tokens.at(0).text;
                if (directive == "ifdef" || directive == "ifndef") {
                    conditions.emplace_back(definitions.contains(tokens.at(1).text) == (directive == "ifdef"));
                } else if (directive == "if") {
                    // Only comparisons of two numbers are supported
                    auto getValue = [&](Token const& token) { return definitions.contains(token.text) ? definitions.at(token.text).at(0).text : token.text; };
                    if (tokens.size() != 4 || tokens.at(2).text != "==") {
                        fail("unsupported directive " + line);
                    }
                    conditions.emplace_back(getValue(tokens.at(1)) == getValue(tokens.at(3)));
                } else if (directive == "else") {
                    conditions.back() = !conditions.back();
                } else if (directive == "endif") {
                    conditions.pop_back();
                } else if (directive == "define") {
                    if (active) {
                        definitions[tokens.at(1).text] = {tokens.begin() + 2, tokens.end()};
                    }
                } else if (directive != "version" && directive != "extension") {
                    fail("unsupported directive " + line);
                }
                continue;
            }
            if (!active) {
                continue;
            }
            for (auto const& token : tokenize(line)) {
                if (auto findResult = definitions.find(token.text); findResult != definitions.end()) {
                    result.insert(result.end(), findResult->second.begin(), findResult->second.end());
                } else {
                    result.emplace_back(token);
                }
            }
        }
        result.emplace_back(Token{});
        return result;
    }

    // --- translation of a stage ---

    // Uniforms of all stages
    struct SharedDeclarations
    {
        std::vector<Variable> uniforms;
        std::vector<std::string> textures;
    };

    class StageTranslator
    {
    public:
        StageTranslator(Stage stage, std::string_view source, SharedDeclarations& shared)
            : _prefix(getPrefix(stage))
            , _shared(shared)
            , _tokens(preprocess(source))
        {
            _scopes.emplace_back();
            auto& globals = _scopes.front();
            Type const vec4{"vec4"};
            Type const vec2{"vec2"};
            Type const scalar{"float"};
            Type const uvec3{"uvec3"};
            globals["gl_Position"] = {_prefix + "position", vec4};
            globals["gl_PointSize"] = {_prefix + "pointSize", scalar};
            globals["gl_VertexIndex"] = {"vs_vertexIndex", {"int"}};
            globals["gl_PointCoord"] = {"fs_pointCoord", vec2};
            globals["gl_FragCoord"] = {"fs_fragCoord", vec4};
            globals["gl_FragDepth"] = {"fs_fragDepth", scalar};
            globals["gl_GlobalInvocationID"] = {"cs_globalInvocation", uvec3};
            globals["gl_LocalInvocationID"] = {"cs_localInvocation", uvec3};
            globals["gl_WorkGroupID"] = {"cs_workGroup", uvec3};
            globals["gl_WorkGroupSize"] = {"cs_workGroupSize", uvec3};

            while (peek().kind != Token::Kind::End) {
                translateDeclaration();
            }

            // Only the functions that the entry point needs are translated
            getFunction("main");
            while (!_neededFunctions.empty()) {
                auto name = _neededFunctions.back();
                _neededFunctions.pop_back();
                translateFunctionBody(_functions.at(name));
            }
        }

        std::string const& getCode() const { return _code; }

        std::vector<Variable> inputs;
        std::vector<Variable> outputs;
        std::map<std::string, Resource> resources;
        std::array<std::string, 3> workGroupSize = {"1", "1", "1"};
        std::string inputPrimitive;
        int maxVertices = 0;
        bool writesDepth = false;
        bool writesPointSize = false;

    private:
        // --- tokens ---

        Token const& peek(size_t offset = 0) const { return _tokens.at(std::min(_position + offset, _tokens.size() - 1)); }

        Token next()
        {
            auto result = peek();
            ++_position;
            return result;
        }

        bool accept(std::string_view text)
        {
            if (peek().kind == Token::Kind::End || peek().text != text) {
                return false;
            }
            ++_position;
            return true;
        }

        void expect(std::string_view text)
        {
            if (!accept(text)) {
                std::string context;
                for (size_t i = _position > 6 ? _position - 6 : 0; i < std::min(_position + 4, _tokens.size()); ++i) {
                    context += _tokens.at(i).text + " ";
                }
                fail(std::format("{} expected near: {}", text, context));
            }
        }

        // --- declarations ---

        bool isType(std::string const& name) const { return TypeNames.contains(name) || _structs.contains(name); }

        Type parseType()
        {
            auto name = next().text;
            if (!isType(name)) {
                fail("unknown type " + name);
            }
            return {name};
        }

        std::string parseArraySize()
        {
            if (!accept("[")) {
                return "";
            }
            if (accept("]")) {
                return UnknownArraySize;
            }
            auto size = parseExpression();
            expect("]");
            return size.code;
        }

        void skipBlock()
        {
            expect("{");
            for (auto depth = 1; depth > 0;) {
                auto token = next();
                if (token.kind == Token::Kind::End) {
                    fail("} expected");
                }
                depth += token.text == "{" ? 1 : token.text == "}" ? -1 : 0;
            }
        }

        // The struct gets the names of its members with a suffix, so that they do not collide with the keywords of WGSL
        void translateStruct(std::string const& name)
        {
            std::string code;
            std::vector<Variable> members;
            expect("{");
            while (!accept("}")) {
                Variable member;
                member.type = parseType();
                member.name = next().text;
                member.type.arraySize = parseArraySize();
                expect(";");
                code += std::format("{}_: {},\n", member.name, toWgsl(member.type));
                members.emplace_back(member);
            }
            _structs[name] = members;
            _code += std::format("struct {} {{\n{}}}\n", toWgsl({name}), code);
        }

        void addResource(std::string const& name, Resource const& resource)
        {
            resources[name] = resource;
            _scopes.front()[name] = {_prefix + name, resource.type, name};
        }

        void translateResource(uint32_t binding)
        {
            accept("readonly");
            if (accept("buffer")) {
                next();
                expect("{");
                auto type = parseType();
                auto name = next().text;
                type.arraySize = parseArraySize();
                expect(";");
                expect("}");
                expect(";");
                addResource(name, {.kind = Resource::Kind::StorageBuffer, .binding = binding, .type = type});
                return;
            }
            expect("uniform");
            auto typeName = next().text;
            if (peek().text == "{") {
                translateStruct(typeName);
                addResource(next().text, {.kind = Resource::Kind::UniformBlock, .binding = binding, .type = {typeName}});
            } else if (typeName == "sampler2D") {
                addResource(next().text, {.kind = Resource::Kind::Texture, .binding = binding, .type = {typeName}});
            } else if (typeName == "image2D") {
                addResource(next().text, {.kind = Resource::Kind::Image, .binding = binding, .type = {typeName}});
            } else {
                fail("unknown resource " + typeName);
            }
            expect(";");
        }

        void translateDeclaration()
        {
            std::optional<uint32_t> location;
            if (accept("struct")) {
                auto name = next().text;
                translateStruct(name);
                expect(";");
                return;
            }

            // Variables of a work group are not supported and only rejected if they are used
            if (accept("shared")) {
                while (!accept(";")) {
                    next();
                }
                return;
            }
            if (accept("layout")) {
                expect("(");
                std::vector<std::pair<std::string, std::string>> qualifiers;
                while (!accept(")")) {
                    auto name = next().text;
                    qualifiers.emplace_back(name, accept("=") ? next().text : "");
                    accept(",");
                }
                auto binding = std::ranges::find(qualifiers, "binding", &std::pair<std::string, std::string>::first);
                if (binding != qualifiers.end()) {
                    translateResource(static_cast<uint32_t>(std::stoul(binding->second)));
                    return;
                }
                if (accept("in")) {
                    if (accept(";")) {
                        inputPrimitive = qualifiers.front().first;
                        if (inputPrimitive == "local_size_x") {
                            std::ranges::copy(qualifiers | std::views::values, workGroupSize.begin());
                            _code +=
                                std::format("const cs_workGroupSize = vec3u({}, {}, {});\n", workGroupSize.at(0), workGroupSize.at(1), workGroupSize.at(2));
                        }
                        return;
                    }
                    --_position;
                } else if (accept("out")) {
                    if (accept(";")) {
                        for (auto const& [name, value] : qualifiers) {
                            if (name == "max_vertices") {
                                maxVertices = std::stoi(value);
                            }
                        }
                        return;
                    }
                    --_position;
                }
                if (qualifiers.front().first == "location") {
                    location = static_cast<uint32_t>(std::stoul(qualifiers.front().second));
                }
            }

            if (accept("uniform")) {
                translateUniform();
                return;
            }

            auto flat = accept("flat");
            auto input = accept("in");
            if (input || accept("out")) {
                Variable variable;
                variable.flat = flat;
                variable.type = parseType();
                variable.name = next().text;
                variable.type.arraySize = parseArraySize();
                variable.location = location.value_or(0);
                expect(";");
                auto code = std::format("{}{}_{}", _prefix, input ? "in" : "out", variable.name);
                _scopes.front()[variable.name] = {code, variable.type};
                (input ? inputs : outputs).emplace_back(variable);
                return;
            }

            if (accept("const")) {
                auto type = parseType();
                auto name = next().text;
                type.arraySize = parseArraySize();
                expect("=");
                auto value = convert(parseExpression(), type);
                expect(";");
                auto code = std::format("{}{}", _prefix, name);
                _code += std::format("const {}: {} = {};\n", code, toWgsl(type), value.code);
                _scopes.front()[name] = {code, type};
                return;
            }

            translateFunction();
        }

        void translateUniform()
        {
            if (accept("sampler2D")) {
                auto name = next().text;
                expect(";");
                if (std::ranges::find(_shared.textures, name) == _shared.textures.end()) {
                    _shared.textures.emplace_back(name);
                }
                _scopes.front()[name] = {"t_" + name, {"sampler2D"}};
                return;
            }
            auto type = parseType();
            auto name = next().text;
            expect(";");
            if (std::ranges::find(_shared.uniforms, name, &Variable::name) == _shared.uniforms.end()) {
                _shared.uniforms.emplace_back(Variable{.name = name, .type = type});
            }
            auto code = std::format("u.{}_", name);
            _scopes.front()[name] = {type.name == "bool" ? std::format("({} != 0)", code) : code, type};
        }

        void translateFunction()
        {
            Function function;
            function.returnType = parseType();
            auto name = next().text;
            function.code = _prefix + name;
            expect("(");
            while (!accept(")")) {
                Parameter parameter;
                accept("const");
                accept("in");
                parameter.reference = accept("out") || accept("inout");
                parameter.type = parseType();
                parameter.name = next().text;
                parameter.type.arraySize = parseArraySize();
                function.parameters.emplace_back(parameter);
                accept(",");
            }
            function.bodyPosition = _position;
            _functions[name] = function;
            skipBlock();
        }

        Function const& getFunction(std::string const& name)
        {
            auto& result = _functions.at(name);
            if (!result.needed) {
                result.needed = true;
                _neededFunctions.emplace_back(name);
            }
            return result;
        }

        void translateFunctionBody(Function const& function)
        {
            _position = function.bodyPosition;
            _returnType = function.returnType;

            // The parameters are variables in GLSL, but constants in WGSL
            std::string parameters;
            std::string copies;
            _scopes.emplace_back();
            for (auto const& [parameterName, type, reference] : function.parameters) {
                auto isTexture = type.name == "sampler2D";
                auto wgslType = reference ? std::format("ptr<function, {}>", toWgsl(type)) : toWgsl(type);
                parameters += std::format("{}{}_in: {}", parameters.empty() ? "" : ", ", parameterName, wgslType);
                if (reference) {
                    _scopes.back()[parameterName] = {std::format("(*{}_in)", parameterName), type};
                } else if (isTexture) {
                    _scopes.back()[parameterName] = {parameterName + "_in", type};
                } else {
                    copies += std::format("var {0}_ = {0}_in;\n", parameterName);
                    _scopes.back()[parameterName] = {parameterName + "_", type};
                }
            }
            auto result = function.returnType.name != "void" ? " -> " + toWgsl(function.returnType) : "";
            _code += std::format("fn {}({}){} {{\n{}", function.code, parameters, result, copies);
            expect("{");
            while (!accept("}")) {
                translateStatement();
            }
            _code += "}\n";
            _scopes.pop_back();
        }

        // --- statements ---

        void translateBody()
        {
            _scopes.emplace_back();
            _code += "{\n";
            if (accept("{")) {
                while (!accept("}")) {
                    translateStatement();
                }
            } else {
                translateStatement();
            }
            _code += "}\n";
            _scopes.pop_back();
        }

        void translateStatement()
        {
            if (accept(";")) {
                return;
            }
            if (peek().text == "{") {
                translateBody();
                return;
            }
            if (accept("if")) {
                expect("(");
                auto condition = parseExpression();
                expect(")");
                checkPostIncrements();
                _code += std::format("if {} ", condition.code);
                translateBody();
                if (accept("else")) {
                    _code += "else ";
                    translateBody();
                }
                return;
            }
            if (accept("while")) {
                expect("(");
                auto condition = parseExpression();
                expect(")");
                checkPostIncrements();
                _code += std::format("while {} ", condition.code);
                translateBody();
                return;
            }
            if (accept("for")) {
                expect("(");
                _scopes.emplace_back();
                auto initialization = translateSimpleStatement();
                expect(";");
                auto condition = parseExpression();
                expect(";");
                checkPostIncrements();
                auto continuation = translateSimpleStatement();
                expect(")");
                _code += std::format("for ({}; {}; {}) ", initialization, condition.code, continuation);
                translateBody();
                _scopes.pop_back();
                return;
            }
            if (accept("return")) {
                if (accept(";")) {
                    _code += "return;\n";
                    return;
                }
                auto value = convert(parseExpression(), _returnType);
                expect(";");
                checkPostIncrements();
                _code += std::format("return {};\n", value.code);
                return;
            }
            if (accept("discard") || accept("break") || accept("continue")) {
                _code += _tokens.at(_position - 1).text + ";\n";
                expect(";");
                return;
            }

            auto statement = translateSimpleStatement();
            expect(";");
            _code += statement + ";\n";
            for (auto const& increment : _postIncrements) {
                _code += increment + ";\n";
            }
            _postIncrements.clear();
        }

        // WGSL only offers increments as statements, which cannot follow every expression
        void checkPostIncrements() const
        {
            if (!_postIncrements.empty()) {
                fail("unsupported increment " + _postIncrements.front());
            }
        }

        // Declaration, assignment, increment or call without the semicolon
        std::string translateSimpleStatement()
        {
            auto constant = accept("const");
            if (isType(peek().text) && peek(1).kind == Token::Kind::Identifier) {
                auto type = parseType();
                std::string result;
                do {
                    auto name = next().text;
                    auto variableType = type;
                    variableType.arraySize = parseArraySize();
                    result += std::format("{}{} {}_: ", result.empty() ? "" : ";\n", constant ? "let" : "var", name);
                    if (accept("=")) {
                        auto value = convert(parseExpression(), variableType);
                        result += std::format("{} = {}", toWgsl(variableType), value.code);
                    } else {
                        result += toWgsl(variableType);
                    }
                    _scopes.back()[name] = {name + "_", variableType};
                } while (accept(","));
                return result;
            }

            if (peek().text == "++" || peek().text == "--") {
                auto operation = next().text;
                return std::format("{} {}= 1", parsePostfix().code, operation.substr(1));
            }
            auto target = parsePostfix();
            auto targetIsSwizzle = _lastPostfixIsSwizzle;
            if (peek().text == "++" || peek().text == "--") {
                return std::format("{} {}= 1", target.code, next().text.substr(1));
            }
            static std::set<std::string> const AssignmentOperators = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="};
            if (!AssignmentOperators.contains(peek().text)) {
                return target.code;
            }
            if (!target.resource.empty()) {
                resources.at(target.resource).written = true;
            }
            auto operation = next().text;
            auto isShift = operation == "<<=" || operation == ">>=";
            auto value = isShift ? parseExpression() : convert(parseExpression(), target.type);

            // WGSL has no assignments to several components
            auto separator = target.code.rfind('.');
            auto numComponents = getNumComponents(target.type);
            auto swizzle = targetIsSwizzle && separator != std::string::npos && numComponents > 1;
            if (!swizzle) {
                return std::format("{} {} {}", target.code, operation, value.code);
            }
            auto temporary = std::format("swizzle{}", _numTemporaries++);
            auto result = std::format("let {} = {}", temporary, value.code);
            for (auto i : std::views::iota(0, numComponents)) {
                auto component = getNumComponents(value.type) > 1 ? std::format("{}.{}", temporary, "xyzw"[i]) : temporary;
                result += std::format(";\n{}.{} {} {}", target.code.substr(0, separator), target.code.at(separator + 1 + i), operation, component);
            }
            return result;
        }

        // --- expressions ---

        Expression parseExpression()
        {
            auto condition = parseBinary(0);
            if (!accept("?")) {
                return condition;
            }
            auto trueValue = parseExpression();
            expect(":");
            auto falseValue = parseExpression();
            std::array values{trueValue, falseValue};
            unify(values);
            _lastPostfixIsSwizzle = false;
            return {std::format("select({}, {}, {})", values.at(1).code, values.at(0).code, condition.code), values.at(0).type};
        }

        static int getPrecedence(std::string const& operation)
        {
            static std::map<std::string, int> const Precedences = {
                {"||", 1},
                {"&&", 2},
                {"|", 3},
                {"^", 4},
                {"&", 5},
                {"==", 6},
                {"!=", 6},
                {"<", 7},
                {">", 7},
                {"<=", 7},
                {">=", 7},
                {"<<", 8},
                {">>", 8},
                {"+", 9},
                {"-", 9},
                {"*", 10},
                {"/", 10},
                {"%", 10},
            };
            auto findResult = Precedences.find(operation);
            return findResult != Precedences.end() ? findResult->second : 0;
        }

        Expression parseBinary(int minPrecedence)
        {
            auto left = parseUnary();
            while (true) {
                auto operation = peek().text;
                auto precedence = peek().kind == Token::Kind::Operator ? getPrecedence(operation) : 0;
                if (precedence == 0 || precedence <= minPrecedence) {
                    return left;
                }
                next();
                auto right = parseBinary(precedence);
                left = combine(left, operation, right);
                _lastPostfixIsSwizzle = false;
            }
        }

        static Expression combine(Expression left, std::string const& operation, Expression right)
        {
            if (operation == "<<" || operation == ">>") {
                right = convert(right, NumberKind::Uint);
                if (getNumComponents(right.type) < getNumComponents(left.type)) {
                    right.code = std::format("{}({})", toWgsl(makeType(NumberKind::Uint, getNumComponents(left.type))), right.code);
                }
                return {std::format("({} {} {})", left.code, operation, right.code), left.type};
            }
            auto precedence = getPrecedence(operation);
            if (left.type.name == "mat2") {
                return {std::format("({} {} {})", left.code, operation, right.code), right.type};
            }
            std::array operands{left, right};
            auto kind = unify(operands);
            auto type = makeType(kind, std::max(getNumComponents(left.type), getNumComponents(right.type)));
            auto code = std::format("({} {} {})", operands.at(0).code, operation, operands.at(1).code);
            if (precedence == 6 && getNumComponents(type) > 1) {
                code = (operation == "==" ? "all" : "any") + code;
            }
            if (precedence <= 2 || precedence == 6 || precedence == 7) {
                type = {"bool"};
            }
            return {code, type};
        }

        Expression parseUnary()
        {
            if (peek().text == "-" || peek().text == "!" || peek().text == "~") {
                auto operation = next().text;
                auto operand = parseUnary();
                _lastPostfixIsSwizzle = false;
                return {std::format("({}{})", operation, operand.code), operand.type};
            }
            if (accept("+")) {
                return parseUnary();
            }
            auto result = parsePostfix();
            if (peek().text == "++" || peek().text == "--") {
                _postIncrements.emplace_back(std::format("{} {}= 1", result.code, next().text.substr(1)));
            }
            return result;
        }

        Expression parsePostfix()
        {
            auto result = parsePrimary();
            auto swizzle = false;
            while (true) {
                if (accept("[")) {
                    auto index = parseExpression();
                    expect("]");
                    auto type = !result.type.arraySize.empty() ? Type{result.type.name} : makeType(getKind(result.type), 1);
                    result = {std::format("{}[{}]", result.code, index.code), type, false, result.resource};
                    swizzle = false;
                } else if (accept(".")) {
                    auto component = next().text;
                    if (auto structType = _structs.find(result.type.name); structType != _structs.end()) {
                        auto member = std::ranges::find(structType->second, component, &Variable::name);
                        if (member == structType->second.end()) {
                            fail("unknown member " + component);
                        }
                        result = {std::format("{}.{}_", result.code, component), member->type, false, result.resource};
                        swizzle = false;
                        continue;
                    }
                    if (result.type.name == "gl_in") {
                        if (component != "gl_Position") {
                            fail("unsupported input " + component);
                        }
                        result = {std::format("gs_inPosition{}", result.code), {"vec4"}};
                    } else {
                        auto type = makeType(getKind(result.type), static_cast<int>(component.size()));
                        result = {std::format("{}.{}", result.code, component), type, false, result.resource};
                        swizzle = true;
                    }
                } else {
                    break;
                }
            }
            _lastPostfixIsSwizzle = swizzle;
            return result;
        }

        Expression parsePrimary()
        {
            auto token = next();
            if (token.kind == Token::Kind::Float) {
                return {token.text, {"float"}};
            }
            if (token.kind == Token::Kind::Integer) {
                auto isUnsigned = token.text.back() == 'u';
                return {token.text, {isUnsigned ? "uint" : "int"}, !isUnsigned};
            }
            if (token.text == "(") {
                auto result = parseExpression();
                expect(")");
                return result;
            }
            if (token.kind != Token::Kind::Identifier) {
                fail("unexpected token " + token.text);
            }
            if (token.text == "true" || token.text == "false") {
                return {token.text, {"bool"}};
            }
            if (token.text == "gl_in") {
                expect("[");
                auto index = parseExpression();
                expect("]");
                return {std::format("[{}]", index.code), {"gl_in"}};
            }
            if (isType(token.text) && peek().text == "[") {
                auto type = Type{token.text, parseArraySize()};
                auto arguments = parseArguments();
                std::string code;
                for (auto const& argument : arguments) {
                    code += (code.empty() ? "" : ", ") + convert(argument, Type{token.text}).code;
                }
                return {std::format("{}({})", toWgsl(type), code), type};
            }
            if (peek().text == "(") {
                return parseCall(token.text);
            }
            if (token.text == "gl_FragDepth") {
                writesDepth = true;
            }
            if (token.text == "gl_PointSize") {
                writesPointSize = true;
            }
            for (auto const& scope : _scopes | std::views::reverse) {
                if (auto findResult = scope.find(token.text); findResult != scope.end()) {
                    auto const& [code, type, resource] = findResult->second;
                    if (!resource.empty()) {
                        resources.at(resource).used = true;
                    }
                    return {code, type, false, resource};
                }
            }
            fail("unknown identifier " + token.text);
        }

        std::vector<Expression> parseArguments()
        {
            std::vector<Expression> result;
            expect("(");
            while (!accept(")")) {
                result.emplace_back(parseExpression());
                accept(",");
            }
            return result;
        }

        static std::string joinCodes(std::vector<Expression> const& expressions)
        {
            std::string result;
            for (auto const& expression : expressions) {
                result += (result.empty() ? "" : ", ") + expression.code;
            }
            return result;
        }

        Expression parseCall(std::string const& name)
        {
            auto arguments = parseArguments();
            if (isType(name)) {
                Type type{name};
                if (auto structType = _structs.find(name); structType != _structs.end()) {
                    for (auto const& [argument, member] : std::views::zip(arguments, structType->second)) {
                        argument = convert(argument, member.type);
                    }
                } else if (getNumComponents(type) > 1 || name == "mat2") {
                    for (auto& argument : arguments) {
                        argument = convert(argument, name == "mat2" ? NumberKind::Float : getKind(type));
                    }
                }
                return {std::format("{}({})", toWgsl(type), joinCodes(arguments)), type};
            }
            if (_functions.contains(name)) {
                auto const& function = getFunction(name);
                for (auto const& [argument, parameter] : std::views::zip(arguments, function.parameters)) {
                    argument = parameter.reference ? Expression{"&" + argument.code, argument.type} : convert(argument, parameter.type);
                }
                return {std::format("{}({})", function.code, joinCodes(arguments)), function.returnType};
            }
            if (auto result = translateComputeBuiltin(name, arguments)) {
                return *result;
            }
            if (name == "EmitVertex" || name == "EndPrimitive") {
                return {name == "EmitVertex" ? "gpuEmitVertex()" : "gpuEndPrimitive()", {}};
            }
            if (name == "texture") {
                return {std::format("textureSampleLevel({}, gpuSampler, {}, 0.0)", arguments.at(0).code, arguments.at(1).code), {"vec4"}};
            }

            // Built-in functions
            static std::set<std::string> const ScalarResults = {"dot", "length", "distance"};
            static std::set<std::string> const Builtins = {"abs",       "sign",  "floor",  "ceil",     "fract", "round", "sqrt", "exp", "log",        "sin",
                                                           "cos",       "tan",   "tanh",   "min",      "clamp", "max",   "mix",  "pow", "smoothstep", "dot",
                                                           "normalize", "cross", "length", "distance", "atan",  "mod",   "step", "log2"};
            static std::map<std::string, std::string> const Comparisons = {
                {"lessThan", "<"},
                {"lessThanEqual", "<="},
                {"greaterThan", ">"},
                {"greaterThanEqual", ">="},
                {"equal", "=="},
                {"notEqual", "!="},
            };
            if (name == "any" || name == "all") {
                return {std::format("{}({})", name, joinCodes(arguments)), {"bool"}};
            }
            if (!Builtins.contains(name) && !Comparisons.contains(name)) {
                fail("unknown function " + name);
            }
            auto kind = unify(arguments);
            auto numComponents = 1;
            for (auto const& argument : arguments) {
                numComponents = std::max(numComponents, getNumComponents(argument.type));
            }
            if (auto comparison = Comparisons.find(name); comparison != Comparisons.end()) {
                auto type = makeType(NumberKind::None, numComponents);
                return {std::format("({} {} {})", arguments.at(0).code, comparison->second, arguments.at(1).code), type};
            }
            auto type = makeType(kind, numComponents);
            for (auto& argument : arguments) {
                if (getNumComponents(argument.type) < numComponents) {
                    argument = {std::format("{}({})", toWgsl(type), argument.code), type};
                }
            }
            if (name == "mod") {
                auto const& x = arguments.at(0).code;
                auto const& y = arguments.at(1).code;
                return {std::format("({0} - {1} * floor({0} / {1}))", x, y), type};
            }
            if (name == "mix" && getKind(arguments.at(2).type) == NumberKind::None) {
                return {std::format("select({})", joinCodes(arguments)), type};
            }
            auto wgslName = name == "atan" && arguments.size() == 2 ? "atan2" : name;
            return {std::format("{}({})", wgslName, joinCodes(arguments)), ScalarResults.contains(name) ? Type{"float"} : type};
        }

        // Accesses to images and buffers
        std::optional<Expression> translateComputeBuiltin(std::string const& name, std::vector<Expression> const& arguments)
        {
            auto getCode = [&](size_t index) { return arguments.at(index).code; };
            auto getResource = [&]() -> Resource& { return resources.at(arguments.at(0).resource); };
            if (name == "imageStore") {
                getResource().written = true;
                return Expression{std::format("textureStore({}, {}, {})", getCode(0), getCode(1), getCode(2))};
            }
            if (name == "imageLoad") {
                getResource().loaded = true;
                return Expression{std::format("textureLoad({}_in, {}, 0)", getCode(0), getCode(1)), {"vec4"}};
            }
            if (name == "texelFetch") {
                return Expression{std::format("textureLoad({}, {}, {})", getCode(0), getCode(1), getCode(2)), {"vec4"}};
            }
            if (name == "atomicAdd") {
                getResource().atomic = true;
                return Expression{std::format("atomicAdd(&{}, {})", getCode(0), getCode(1)), {"uint"}};
            }
            if (name == "unpackUnorm4x8") {
                return Expression{std::format("unpack4x8unorm({})", getCode(0)), {"vec4"}};
            }
            if (name == "packUnorm4x8") {
                return Expression{std::format("pack4x8unorm({})", getCode(0)), {"uint"}};
            }
            return std::nullopt;
        }

        std::string _prefix;
        SharedDeclarations& _shared;
        std::vector<Token> _tokens;
        size_t _position = 0;

        std::string _code;
        std::vector<std::map<std::string, Symbol>> _scopes;
        std::map<std::string, std::vector<Variable>> _structs;
        std::map<std::string, Function> _functions;
        std::vector<std::string> _neededFunctions;
        Type _returnType;
        std::vector<std::string> _postIncrements;
        bool _lastPostfixIsSwizzle = false;
        int _numTemporaries = 0;
    };

    // --- program ---

    std::string getVertexFetchCode(Variable const& input)
    {
        std::string components;
        auto scalar = isInteger(input.type) ? "i32" : "f32";
        for (auto i : std::views::iota(0, getNumComponents(input.type))) {
            components += std::format(
                "{}bitcast<{}>(gpuVertices[base + {}{} + {}u])",
                components.empty() ? "" : ", ",
                scalar,
                WgslProgram::AttributeConstantPrefix,
                input.location,
                i);
        }
        return std::format("vs_in_{} = {}({});\n", input.name, toWgsl(input.type), components);
    }
}

WgslProgram translateGlslToWgsl(std::string_view vertexSource, std::string_view fragmentSource, std::string_view geometrySource)
{
    SharedDeclarations shared;
    StageTranslator vertexStage(Stage::Vertex, vertexSource, shared);
    std::optional<StageTranslator> geometryStage;
    if (!geometrySource.empty()) {
        geometryStage.emplace(Stage::Geometry, geometrySource, shared);
    }
    StageTranslator fragmentStage(Stage::Fragment, fragmentSource, shared);
    auto const& lastStage = geometryStage ? *geometryStage : vertexStage;
    auto lastPrefix = std::string(geometryStage ? "gs_" : "vs_");
    auto expandPoints = vertexStage.writesPointSize && !geometryStage;

    WgslProgram result;
    auto& code = result.code;

    // Resources
    code += "struct Uniforms {\ngpuViewportSize: vec2f,\ngpuIndexed: u32,\ngpuPadding: u32,\n";
    for (auto const& uniform : shared.uniforms) {
        auto numComponents = static_cast<uint32_t>(getNumComponents(uniform.type));
        auto alignment = numComponents == 1 ? 4u : numComponents == 2 ? 8u : 16u;
        auto offset = (result.uniformBlockSize + alignment - 1) / alignment * alignment;
        result.uniforms.emplace_back(WgslProgram::Uniform{.name = uniform.name, .offset = offset});
        result.uniformBlockSize = offset + numComponents * 4;
        code += std::format("{}_: {},\n", uniform.name, uniform.type.name == "bool" ? "i32" : toWgsl(uniform.type));
    }
    result.uniformBlockSize = (result.uniformBlockSize + 15) / 16 * 16;
    code += "}\n";
    code += std::format("@group(0) @binding({}) var<uniform> u: Uniforms;\n", WgslProgram::UniformBinding);
    code += std::format("@group(0) @binding({}) var<storage, read> gpuVertices: array<u32>;\n", WgslProgram::VertexBinding);
    code += std::format("@group(0) @binding({}) var<storage, read> gpuIndices: array<u32>;\n", WgslProgram::IndexBinding);
    code += std::format("@group(0) @binding({}) var gpuSampler: sampler;\n", WgslProgram::SamplerBinding);
    for (auto const& [index, texture] : std::views::zip(std::views::iota(0u), shared.textures)) {
        code += std::format("@group(0) @binding({}) var t_{}: texture_2d<f32>;\n", WgslProgram::FirstTextureBinding + index, texture);
    }
    result.textures = shared.textures;
    code += std::format("override {}: u32 = 1u;\n", WgslProgram::StrideConstant);
    for (auto const& input : vertexStage.inputs) {
        code += std::format("override {}{}: u32 = 0u;\n", WgslProgram::AttributeConstantPrefix, input.location);
        result.attributeLocations.emplace_back(input.location);
    }

    // Interfaces
    auto declareVariables = [&](std::vector<Variable> const& variables, std::string const& prefix, std::string const& arraySize = "") {
        for (auto const& variable : variables) {
            code += std::format("var<private> {}{}: {};\n", prefix, variable.name, toWgsl({variable.type.name, arraySize}));
        }
    };
    code += "var<private> vs_vertexIndex: i32;\nvar<private> vs_position: vec4f;\nvar<private> vs_pointSize: f32;\n";
    declareVariables(vertexStage.inputs, "vs_in_");
    declareVariables(vertexStage.outputs, "vs_out_");
    declareVariables(fragmentStage.inputs, "fs_in_");
    declareVariables(fragmentStage.outputs, "fs_out_");
    code += "var<private> fs_pointCoord: vec2f;\nvar<private> fs_fragCoord: vec4f;\nvar<private> fs_fragDepth: f32;\n";

    code += "struct Varyings {\n@builtin(position) position: vec4f,\n@location(0) pointCoord: vec2f,\n";
    for (auto const& [index, output] : std::views::zip(std::views::iota(1), lastStage.outputs)) {
        auto flat = output.flat || isInteger(output.type);
        code += std::format("@location({}) {}{}_: {},\n", index, flat ? "@interpolate(flat) " : "", output.name, toWgsl(output.type));
    }
    code += "}\n";

    auto getOutputCode = [&](std::string const& prefix) {
        std::string outputCode;
        for (auto const& output : lastStage.outputs) {
            outputCode += std::format("result.{}_ = {}{};\n", output.name, prefix, output.name);
        }
        return outputCode;
    };

    // Vertex stage
    code += vertexStage.getCode();
    code += "fn gpuRunVertexStage(number: u32) {\nvar index = number;\nif u.gpuIndexed != 0u { index = gpuIndices[number]; }\n"
            "vs_vertexIndex = i32(index);\n";
    code += std::format("let base = index * {};\n", WgslProgram::StrideConstant);
    for (auto const& input : vertexStage.inputs) {
        code += getVertexFetchCode(input);
    }
    code += "vs_main();\n}\n";

    auto const entryPoint = std::string("@vertex fn vertexMain(@builtin(vertex_index) number: u32) -> Varyings {\nvar result: Varyings;\n");
    if (geometryStage) {
        static std::map<std::string, uint32_t> const PrimitiveSizes = {{"points", 1}, {"lines", 2}, {"triangles", 3}};
        result.numInputVertices = PrimitiveSizes.at(geometryStage->inputPrimitive);
        result.numOutputVertices = 3 * static_cast<uint32_t>(geometryStage->maxVertices - 2);

        code += std::format("var<private> gs_inPosition: array<vec4f, {}>;\nvar<private> gs_position: vec4f;\n", result.numInputVertices);
        declareVariables(geometryStage->inputs, "gs_in_", std::to_string(result.numInputVertices));
        declareVariables(geometryStage->outputs, "gs_out_");
        declareVariables(geometryStage->outputs, "gs_wanted_");

        // The triangle t of the strips ends with the emitted vertex t + 2 and exists if at least two vertices of the same strip precede it
        code += "var<private> gs_wantedPosition: vec4f;\nvar<private> gs_numVertices: u32;\nvar<private> gs_stripLength: u32;\n"
                "var<private> gs_wantedVertex: u32;\nvar<private> gs_lastVertex: u32;\nvar<private> gs_triangleExists: bool;\n";
        code += "fn gpuEmitVertex() {\nif gs_numVertices == gs_wantedVertex {\ngs_wantedPosition = gs_position;\n";
        for (auto const& output : geometryStage->outputs) {
            code += std::format("gs_wanted_{0} = gs_out_{0};\n", output.name);
        }
        code += "}\ngs_stripLength += 1u;\nif gs_numVertices == gs_lastVertex { gs_triangleExists = gs_stripLength >= 3u; }\ngs_numVertices += 1u;\n}\n";
        code += "fn gpuEndPrimitive() { gs_stripLength = 0u; }\n";
        code += geometryStage->getCode();

        code += entryPoint;
        code += std::format("let vertex = number % {0}u;\nlet primitive = number / {0}u;\n", result.numOutputVertices);
        code += std::format("for (var i = 0u; i < {}u; i++) {{\n", result.numInputVertices);
        code += std::format("gpuRunVertexStage(primitive * {}u + i);\ngs_inPosition[i] = vs_position;\n", result.numInputVertices);
        for (auto const& input : geometryStage->inputs) {
            code += std::format("gs_in_{0}[i] = vs_out_{0};\n", input.name);
        }
        code += "}\ngs_wantedVertex = vertex / 3u + vertex % 3u;\ngs_lastVertex = vertex / 3u + 2u;\ngs_main();\n";
        code += "if !gs_triangleExists {\nresult.position = vec4f(-2.0, -2.0, -2.0, 1.0);\nreturn result;\n}\n";
        code += "let position = gs_wantedPosition;\n" + getOutputCode("gs_wanted_");
    } else if (expandPoints) {
        result.numInputVertices = 1;
        result.numOutputVertices = 6;
        code += entryPoint;
        code += "gpuRunVertexStage(number / 6u);\nvar corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);\nlet corner = corners[number % 6u];\n"
                "let pointCoord = vec2f(f32(corner & 1u), f32(corner >> 1u));\nvar position = vs_position;\n"
                "let extent = max(vs_pointSize, 1.0) * 2.0 / u.gpuViewportSize * position.w;\n"
                "position = vec4f(position.xy + (pointCoord - 0.5) * extent, position.zw);\nresult.pointCoord = pointCoord;\n";
        code += getOutputCode("vs_out_");
    } else {
        code += entryPoint + "gpuRunVertexStage(number);\nlet position = vs_position;\n" + getOutputCode("vs_out_");
    }

    // The y axis of the normalized device coordinates points downwards in Vulkan
    code += "result.position = vec4f(position.x, -position.y, position.zw);\nreturn result;\n}\n";

    // Fragment stage
    code += fragmentStage.getCode();
    code += "struct Fragment {\n";
    if (fragmentStage.writesDepth) {
        code += "@builtin(frag_depth) depth: f32,\n";
    }
    for (auto const& [index, output] : std::views::zip(std::views::iota(0), fragmentStage.outputs)) {
        code += std::format("@location({}) {}_: {},\n", index, output.name, toWgsl(output.type));
    }
    code += "}\n@fragment fn fragmentMain(varyings: Varyings) -> Fragment {\nfs_fragCoord = varyings.position;\nfs_pointCoord = varyings.pointCoord;\n";
    for (auto const& input : fragmentStage.inputs) {
        if (std::ranges::find(lastStage.outputs, input.name, &Variable::name) != lastStage.outputs.end()) {
            code += std::format("fs_in_{0} = varyings.{0}_;\n", input.name);
        }
    }
    code += "fs_main();\nvar result: Fragment;\n";
    if (fragmentStage.writesDepth) {
        code += "result.depth = fs_fragDepth;\n";
    }
    for (auto const& output : fragmentStage.outputs) {
        code += std::format("result.{0}_ = fs_out_{0};\n", output.name);
    }
    code += "return result;\n}\n";
    return result;
}

WgslComputeProgram translateGlslToWgsl(std::string_view computeSource)
{
    SharedDeclarations shared;
    StageTranslator stage(Stage::Compute, computeSource, shared);

    WgslComputeProgram result;
    auto usesSampler = false;
    for (auto const& [name, resource] : stage.resources) {
        if (!resource.used) {
            continue;
        }
        using Kind = Resource::Kind;
        std::string declaration;
        if (resource.kind == Kind::UniformBlock) {
            declaration = std::format("var<uniform> cs_{}: {}", name, toWgsl(resource.type));
        } else if (resource.kind == Kind::StorageBuffer) {
            auto type = resource.atomic ? "array<atomic<u32>>" : toWgsl(resource.type);
            declaration = std::format("var<storage, {}> cs_{}: {}", resource.written || resource.atomic ? "read_write" : "read", name, type);
        } else if (resource.kind == Kind::Image) {
            if (resource.loaded) {
                auto binding = resource.binding + WgslComputeProgram::ImageCopyBindingOffset;
                result.code += std::format("@group(0) @binding({}) var cs_{}_in: texture_2d<f32>;\n", binding, name);
                result.imageCopyBindings.emplace_back(binding);
            }
            if (!resource.written) {
                continue;
            }
            declaration = std::format("var cs_{}: texture_storage_2d<rgba16float, write>", name);
        } else {
            declaration = std::format("var cs_{}: texture_2d<f32>", name);
            usesSampler = true;
        }
        result.code += std::format("@group(0) @binding({}) {};\n", resource.binding, declaration);
        result.bindings.emplace_back(resource.binding);
    }
    if (usesSampler) {
        result.code += std::format("@group(0) @binding({}) var gpuSampler: sampler;\n", WgslComputeProgram::SamplerBinding);
    }
    result.code += "var<private> cs_globalInvocation: vec3u;\nvar<private> cs_localInvocation: vec3u;\nvar<private> cs_workGroup: vec3u;\n";
    result.code += stage.getCode();
    result.code += std::format(
        "@compute @workgroup_size({}, {}, {}) fn computeMain(@builtin(global_invocation_id) globalInvocation: vec3u,\n"
        "@builtin(local_invocation_id) localInvocation: vec3u, @builtin(workgroup_id) workGroup: vec3u) {{\n"
        "cs_globalInvocation = globalInvocation;\ncs_localInvocation = localInvocation;\ncs_workGroup = workGroup;\ncs_main();\n}}\n",
        stage.workGroupSize.at(0),
        stage.workGroupSize.at(1),
        stage.workGroupSize.at(2));
    result.usesSampler = usesSampler && result.code.find("gpuSampler,") != std::string::npos;
    return result;
}
