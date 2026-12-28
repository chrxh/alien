
add_library(Base
    AlienExceptions.cpp
    AlienExceptions.h
    Cache.h
    Callstack.cpp
    Callstack.h
    Console.cpp
    Console.h
    CrashLogger.cpp
    CrashLogger.h
    Definitions.cpp
    Definitions.h
    DocumentationReader.cpp
    DocumentationReader.h
    ExceptionHelper.cpp
    ExceptionHelper.h
    ExitScopeGuard.h
    FileLogger.cpp
    FileLogger.h
    GlobalSettings.cpp
    GlobalSettings.h
    Hashes.h
    Ids.h
    ImageFileService.cpp
    ImageFileService.h
    JsonParser.h
    KernelProfiler.cpp
    KernelProfiler.h
    KernelTracer.cpp
    KernelTracer.h
    LoggingService.cpp
    LoggingService.h
    Macros.h
    MarkdownDocument.h
    MarkdownParser.cpp
    MarkdownParser.h
    Math.cpp
    Math.h
    MathTypes.cpp
    MathTypes.h
    NameGeneratorService.cpp
    NameGeneratorService.h
    NumberGenerator.cpp
    NumberGenerator.h
    Physics.cpp
    Physics.h
    Resources.cpp
    Resources.h
    RgbImage.h
    Singleton.h
    StringHelper.cpp
    StringHelper.h
    UnlockGuard.h
    VersionParserService.cpp
    VersionParserService.h
    WebLinkHelper.cpp
    WebLinkHelper.h)

target_link_libraries(Base Boost::boost)
target_link_libraries(Base imgui::imgui)
target_link_libraries(Base md4c::md4c)

if (WIN32)
    target_link_libraries(Base dbghelp)
endif()

target_precompile_headers(Base PRIVATE
    <algorithm>
    <array>
    <chrono>
    <cstdint>
    <filesystem>
    <functional>
    <initializer_list>
    <list>
    <map>
    <memory>
    <mutex>
    <optional>
    <set>
    <sstream>
    <string>
    <unordered_map>
    <unordered_set>
    <variant>
    <vector>
)

if (MSVC)
    target_compile_options(Base PRIVATE "/MP")
endif()
