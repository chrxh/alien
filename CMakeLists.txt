
cmake_minimum_required(VERSION 3.31 FATAL_ERROR)

# Some vcpkg ports still declare cmake_minimum_required(VERSION <3.5),
# which CMake 4.x rejects. Raise the minimum policy version for the child CMake
# processes that vcpkg spawns to build those ports so configuration succeeds.
if(NOT DEFINED ENV{CMAKE_POLICY_VERSION_MINIMUM})
    set(ENV{CMAKE_POLICY_VERSION_MINIMUM} 3.5)
endif()

# Using the vcpkg submodule
set(CMAKE_TOOLCHAIN_FILE external/vcpkg/scripts/buildsystems/vcpkg.cmake CACHE STRING "")

# Default to Debug for single-config generators. Multi-config generators (Visual
# Studio, Ninja Multi-Config, Xcode) select the configuration at build time, so
# CMAKE_BUILD_TYPE must stay empty for them.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_GENERATOR MATCHES "Multi-Config|Visual Studio|Xcode")
    message("Build type not specified, using Debug")
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type not specified, using Debug" FORCE)
endif()

option(USE_WEBGPU "Build ALIEN for the browser with Emscripten and WebGPU instead of CUDA" OFF)

set(CMAKE_CXX_STANDARD 23)

# This project does not use C++20 modules. Disabling the module dependency scan
# avoids the per-target dyndep (CXX.dd) generation, which both speeds up the build
# and works around a Ninja assertion (build.cc:423 "edge && !edge->outputs_ready()")
# hit by the Ninja Multi-Config generator while processing those dyndep files.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(NOT USE_WEBGPU)
  # Default CUDA target architectures
  # DIAGNOSTIC: 120 (Blackwell) added to check whether the hanging constructor kernel is an artifact of the PTX JIT
  # compilation that a compute_75-only build goes through on such a GPU. A Blackwell card now runs native SASS instead,
  # while every other card keeps working via the compute_75 PTX. Building 120 requires CUDA 12.8 or newer.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 120)
  endif()

  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo --use-local-env -use_fast_math")
endif()

project(alien-project LANGUAGES C CXX)
if(WIN32)
    enable_language(RC)
endif()
if(NOT USE_WEBGPU)
  enable_language(CUDA)

  # Parallel per-architecture compilation, but only for compilation: CMAKE_CUDA_FLAGS would also reach the
  # nvcc -dlink step, where the per-architecture threads race over their shared temporary files and the link
  # fails with "nvlink fatal : Could not read file '/tmp/tmpxft_..._cmake_device_link.reg.c'".
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--threads=0>)
  endif()
endif()

include_directories(
    source
    external)

if(USE_WEBGPU)
    # The compat headers stand in for the CUDA toolkit headers
    include_directories(BEFORE
        ${CMAKE_CURRENT_SOURCE_DIR}/external/webgpu/webgpu_compat
        ${CMAKE_CURRENT_SOURCE_DIR}/external/webgpu)
    add_compile_definitions(USE_WEBGPU)
endif()

if(MSVC)
    # Suppress macro-redefinition warnings, treat CXX warnings as errors, enable conforming preprocessor.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-wd4005>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-WX>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
elseif(NOT USE_WEBGPU)
    # Linux GCC/clang++ CUDA build: treat warnings as errors.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Werror>)
endif()
add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:NOMINMAX>)

# GCC rejects precompiled headers of another compiler build, and -Werror makes that fatal.
# A build tree reused across a compiler update (CI runners) therefore drops them for a rebuild.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} --version OUTPUT_VARIABLE CXX_COMPILER_VERSION_TEXT)
    string(SHA256 CXX_COMPILER_VERSION_HASH "${CXX_COMPILER_VERSION_TEXT}")
    if(NOT "${CXX_COMPILER_VERSION_HASH}" STREQUAL "${PCH_CXX_COMPILER_VERSION_HASH}")
        file(GLOB_RECURSE STALE_PCH_FILES "${CMAKE_BINARY_DIR}/cmake_pch*.gch")
        if(STALE_PCH_FILES)
            message(STATUS "C++ compiler changed, removing precompiled headers")
            file(REMOVE ${STALE_PCH_FILES})
        endif()
        set(PCH_CXX_COMPILER_VERSION_HASH "${CXX_COMPILER_VERSION_HASH}" CACHE INTERNAL "")
    endif()
endif()

if(NOT USE_WEBGPU)
    # Treat all NVCC (CUDA) warnings as errors
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>)
endif()

# Emit host debug info (nvcc -g) only for debug-capable configurations. On MSVC,
# -g forces the host compiler to generate debug info that is serialized through
# mspdbsrv, which noticeably slows down Release compilation for no runtime benefit.
add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug,RelWithDebInfo>>:-g>)

if(USE_WEBGPU)
    include(external/webgpu/WebGpu.cmake)
    return()
endif()

add_executable(alien)
add_executable(alien-cli)
add_executable(BaseTests)
add_executable(DataTests)
add_executable(EngineTests)
add_executable(EngineInterfaceTests)
add_executable(McpToolsTests)
add_executable(NetworkTests)
add_executable(PersisterTests)
add_executable(VideoTests)

# find_package(CUDAToolkit REQUIRED) is too slow
find_package(Boost REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(glslang CONFIG REQUIRED)
find_package(cereal CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(md4c CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(GTest REQUIRED)
find_package(ZLIB REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(boost_json CONFIG REQUIRED)

add_subdirectory(external/ImFileDialog)
add_subdirectory(external/imgui_impl_vulkan)
add_subdirectory(source/Apps/Alien)
add_subdirectory(source/Apps/Alien-cli)
add_subdirectory(source/Base)
add_subdirectory(source/Base/Tests)
add_subdirectory(source/ConsoleUi)
add_subdirectory(source/Data)
add_subdirectory(source/Data/Tests)
add_subdirectory(source/Engine/Impl)
add_subdirectory(source/Engine/Impl/Kernels)
add_subdirectory(source/Engine/Impl/Tests)
add_subdirectory(source/Engine/Interface)
add_subdirectory(source/Engine/Interface/TestData)
add_subdirectory(source/Engine/Interface/Tests)
add_subdirectory(source/Gui/Impl)
add_subdirectory(source/Gui/Interface)
add_subdirectory(source/McpTools/Impl)
add_subdirectory(source/McpTools/Impl/Tests)
add_subdirectory(source/McpTools/Interface)
add_subdirectory(source/Network)
add_subdirectory(source/Network/Tests)
add_subdirectory(source/Persister/Impl)
add_subdirectory(source/Persister/Interface)
add_subdirectory(source/Persister/Interface/Tests)
add_subdirectory(source/Rendering/Impl)
add_subdirectory(source/Rendering/Impl/Shaders)
add_subdirectory(source/Rendering/Interface)
add_subdirectory(source/Video)
add_subdirectory(source/Video/Tests)

# Copy resources next to the build output so that ALIEN finds them
add_custom_command(
    TARGET alien POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/resources
        ${CMAKE_CURRENT_BINARY_DIR}/resources
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/resources
        $<TARGET_FILE_DIR:alien>/resources)

# The build output directory doubles as the deployment payload
# (see .github/workflows/windows-nightly-deploy.yml), so every dependency that is
# not part of Windows itself has to end up next to the executables. The vcpkg
# libraries are handled by vcpkg's applocal deployment; the two runtimes below are
# not. The Universal CRT (ucrtbase.dll, api-ms-win-crt-*) ships with Windows 10 and
# newer and is deliberately not deployed.

# The CUDA runtime is linked dynamically, so the executables need cudart64_*.dll
# at run time. It is part of the CUDA toolkit and not of the NVIDIA driver, so a
# machine without the toolkit installed only has it if it is deployed with the
# binaries.
if(WIN32)
    get_filename_component(CUDA_BIN_DIR ${CMAKE_CUDA_COMPILER} DIRECTORY)
    # CUDA 13 moved the runtime DLLs into bin/x64
    file(GLOB CUDA_RUNTIME_DLL "${CUDA_BIN_DIR}/cudart64_*.dll" "${CUDA_BIN_DIR}/x64/cudart64_*.dll")
    if(NOT CUDA_RUNTIME_DLL)
        message(FATAL_ERROR "Could not find cudart64_*.dll in ${CUDA_BIN_DIR}")
    endif()
    add_custom_command(
        TARGET alien POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CUDA_RUNTIME_DLL}
            $<TARGET_FILE_DIR:alien>)
endif()

# The MSVC runtime (msvcp140.dll, vcruntime140*.dll) comes with the Visual C++
# redistributable rather than with Windows, so it can be missing on a machine
# without development tools. InstallRequiredSystemLibraries locates the matching
# redistributable of the compiler in use; _SKIP keeps it from adding install()
# rules, which this project does not use, so it only fills the variable below.
if(MSVC)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    if(NOT CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
        message(FATAL_ERROR "Could not locate the MSVC runtime redistributable")
    endif()
    add_custom_command(
        TARGET alien POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}
            $<TARGET_FILE_DIR:alien>)
endif()
