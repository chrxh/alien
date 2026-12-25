#include "GlslToWgsl.h"

#include <algorithm>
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
    struct Type
    {
        std::string name = "void";  // GLSL name
        int arraySize = 0;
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
    };

    struct Symbol
    {
        std::string code;
        Type type;
    };

    struct Function
    {
        std::string code;
        Type returnType;
        std::vector<Type> parameters;
    };

    struct Variable
    {
        std::string name;
        Type type;
        bool flat = false;
        uint32_t location = 0;
    };

    enum class Stage
    {
        Vertex,
        Geometry,
        Fragment
    };

    std::string_view getPrefix(Stage stage)
    {
        return stage == Stage::Vertex ? "vs_" : stage == Stage::Geometry ? "gs_" : "fs_";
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
    };

    bool isType(std::string const& name)
    {
        return TypeNames.contains(name);
    }

    std::string toWgsl(Type const& type)
    {
        auto const& name = TypeNames.at(type.name);
        return type.arraySize > 0 ? std::format("array<{}, {}>", name, type.arraySize) : name;
    }

    int getNumComponents(Type const& type)
    {
        auto last = type.name.back();
        return last >= '2' && last <= '4' ? last - '0' : 1;
    }

    bool isInteger(Type const& type)
    {
        return type.name == "int" || type.name == "uint" || type.name.starts_with("ivec");
    }

    bool isFloat(Type const& type)
    {
        return type.name == "float" || type.name.starts_with("vec");
    }

    Type makeType(bool integer, int numComponents)
    {
        if (numComponents == 1) {
            return {integer ? "int" : "float"};
        }
        return {(integer ? "ivec" : "vec") + std::to_string(numComponents)};
    }

    Expression toFloat(Expression const& expression)
    {
        if (!isInteger(expression.type)) {
            return expression;
        }
        auto type = makeType(false, getNumComponents(expression.type));
        if (expression.integerLiteral) {
            return {expression.code + ".0", type};
        }
        return {std::format("{}({})", toWgsl(type), expression.code), type};
    }

    Expression convert(Expression const& expression, Type const& target)
    {
        return isFloat(target) ? toFloat(expression) : expression;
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

    // Applies the definitions without parameters
    std::vector<Token> preprocess(std::string_view source)
    {
        std::map<std::string, std::vector<Token>> definitions;
        std::vector<Token> result;
        for (auto const& range : removeComments(source) | std::views::split('\n')) {
            auto line = std::string(range.begin(), range.end());
            auto begin = line.find_first_not_of(" \t");
            if (begin != std::string::npos && line.at(begin) == '#') {
                auto tokens = tokenize(line.substr(begin + 1));
                if (tokens.at(0).text == "define") {
                    definitions[tokens.at(1).text] = {tokens.begin() + 2, tokens.end()};
                } else if (tokens.at(0).text != "version") {
                    fail("unsupported directive " + line);
                }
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
            globals["gl_Position"] = {_prefix + "position", vec4};
            globals["gl_PointSize"] = {_prefix + "pointSize", scalar};
            globals["gl_PointCoord"] = {"fs_pointCoord", vec2};
            globals["gl_FragCoord"] = {"fs_fragCoord", vec4};
            globals["gl_FragDepth"] = {"fs_fragDepth", scalar};

            while (peek().kind != Token::Kind::End) {
                translateDeclaration();
            }
        }

        std::string const& getCode() const { return _code; }

        std::vector<Variable> inputs;
        std::vector<Variable> outputs;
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

        Type parseType()
        {
            auto name = next().text;
            if (!isType(name)) {
                fail("unknown type " + name);
            }
            return {name};
        }

        int parseArraySize()
        {
            if (!accept("[")) {
                return 0;
            }
            if (accept("]")) {
                return -1;
            }
            auto size = std::stoi(next().text);
            expect("]");
            return size;
        }

        void translateDeclaration()
        {
            std::optional<uint32_t> location;
            if (accept("layout")) {
                expect("(");
                std::vector<std::pair<std::string, std::string>> qualifiers;
                while (!accept(")")) {
                    auto name = next().text;
                    qualifiers.emplace_back(name, accept("=") ? next().text : "");
                    accept(",");
                }
                if (accept("in")) {
                    if (accept(";")) {
                        inputPrimitive = qualifiers.front().first;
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
            std::vector<std::string> parameterNames;
            while (!accept(")")) {
                accept("in");
                accept("const");
                function.parameters.emplace_back(parseType());
                parameterNames.emplace_back(next().text);
                accept(",");
            }
            _functions[name] = function;
            _returnType = function.returnType;

            // The parameters are variables in GLSL, but constants in WGSL
            std::string parameters;
            std::string copies;
            _scopes.emplace_back();
            for (auto const& [parameterName, type] : std::views::zip(parameterNames, function.parameters)) {
                parameters += std::format("{}{}_in: {}", parameters.empty() ? "" : ", ", parameterName, toWgsl(type));
                copies += std::format("var {0}_ = {0}_in;\n", parameterName);
                _scopes.back()[parameterName] = {parameterName + "_", type};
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
            if (peek().text == "++" || peek().text == "--") {
                return std::format("{} {}= 1", target.code, next().text.substr(1));
            }
            static std::set<std::string> const AssignmentOperators = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="};
            if (!AssignmentOperators.contains(peek().text)) {
                return target.code;
            }
            auto operation = next().text;
            auto value = convert(parseExpression(), target.type);

            // WGSL has no assignments to several components
            auto separator = target.code.rfind('.');
            auto numComponents = getNumComponents(target.type);
            auto swizzle = _lastPostfixIsSwizzle && separator != std::string::npos && numComponents > 1;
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
            if (isFloat(trueValue.type) || isFloat(falseValue.type)) {
                trueValue = toFloat(trueValue);
                falseValue = toFloat(falseValue);
            }
            _lastPostfixIsSwizzle = false;
            return {std::format("select({}, {}, {})", falseValue.code, trueValue.code, condition.code), trueValue.type};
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
                return {std::format("({} {} {})", left.code, operation, right.integerLiteral ? right.code + "u" : "u32(" + right.code + ")"), left.type};
            }
            if (isFloat(left.type) || isFloat(right.type)) {
                left = toFloat(left);
                right = toFloat(right);
            }
            auto precedence = getPrecedence(operation);
            auto type = getNumComponents(left.type) >= getNumComponents(right.type) ? left.type : right.type;
            if (precedence <= 2 || precedence == 6 || precedence == 7) {
                type = {"bool"};
            }
            return {std::format("({} {} {})", left.code, operation, right.code), type};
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
                    auto type = result.type.arraySize != 0 ? Type{result.type.name} : makeType(isInteger(result.type), 1);
                    result = {std::format("{}[{}]", result.code, index.code), type};
                    swizzle = false;
                } else if (accept(".")) {
                    auto component = next().text;
                    if (result.type.name == "gl_in") {
                        if (component != "gl_Position") {
                            fail("unsupported input " + component);
                        }
                        result = {std::format("gs_inPosition{}", result.code), {"vec4"}};
                    } else {
                        result = {std::format("{}.{}", result.code, component), makeType(isInteger(result.type), static_cast<int>(component.size()))};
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
                return {token.text, {"int"}, true};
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
                    code += (code.empty() ? "" : ", ") + convert(argument, type).code;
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
                    return {findResult->second.code, findResult->second.type};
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
                if (getNumComponents(type) > 1) {
                    for (auto& argument : arguments) {
                        argument = convert(argument, type);
                    }
                }
                return {std::format("{}({})", toWgsl(type), joinCodes(arguments)), type};
            }
            if (auto findResult = _functions.find(name); findResult != _functions.end()) {
                auto const& function = findResult->second;
                for (auto const& [argument, type] : std::views::zip(arguments, function.parameters)) {
                    argument = convert(argument, type);
                }
                return {std::format("{}({})", function.code, joinCodes(arguments)), function.returnType};
            }
            if (name == "EmitVertex" || name == "EndPrimitive") {
                return {name == "EmitVertex" ? "gpuEmitVertex()" : "gpuEndPrimitive()", {}};
            }
            if (name == "texture") {
                return {std::format("textureSampleLevel({}, gpuSampler, {}, 0.0)", arguments.at(0).code, arguments.at(1).code), {"vec4"}};
            }

            // Built-in functions
            static std::set<std::string> const ScalarResults = {"dot", "length", "distance"};
            static std::set<std::string> const Builtins = {"abs", "sign", "floor",      "ceil", "fract",     "sqrt",  "exp",    "log",
                                                           "sin", "cos",  "tan",        "min",  "max",       "clamp", "mix",    "pow",
                                                           "mod", "atan", "smoothstep", "dot",  "normalize", "cross", "length", "distance"};
            if (!Builtins.contains(name)) {
                fail("unknown function " + name);
            }
            auto integer = std::ranges::all_of(arguments, [](auto const& argument) { return isInteger(argument.type); });
            auto numComponents = 1;
            for (auto& argument : arguments) {
                if (!integer) {
                    argument = toFloat(argument);
                }
                numComponents = std::max(numComponents, getNumComponents(argument.type));
            }
            auto type = makeType(integer, numComponents);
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
            return {std::format("{}({})", name, joinCodes(arguments)), ScalarResults.contains(name) ? Type{"float"} : type};
        }

        std::string _prefix;
        SharedDeclarations& _shared;
        std::vector<Token> _tokens;
        size_t _position = 0;

        std::string _code;
        std::vector<std::map<std::string, Symbol>> _scopes;
        std::map<std::string, Function> _functions;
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
    auto declareVariables = [&](std::vector<Variable> const& variables, std::string const& prefix, int arraySize = 0) {
        for (auto const& variable : variables) {
            code += std::format("var<private> {}{}: {};\n", prefix, variable.name, toWgsl({variable.type.name, arraySize}));
        }
    };
    code += "var<private> vs_position: vec4f;\nvar<private> vs_pointSize: f32;\n";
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
    code += "fn gpuRunVertexStage(number: u32) {\nvar index = number;\nif u.gpuIndexed != 0u { index = gpuIndices[number]; }\n";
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
        declareVariables(geometryStage->inputs, "gs_in_", static_cast<int>(result.numInputVertices));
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
