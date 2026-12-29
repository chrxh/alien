# Targets of the browser build, included by the root CMakeLists.txt for USE_WEBGPU

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Boost REQUIRED)
find_package(boost_json CONFIG REQUIRED)
find_package(cereal CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(md4c CONFIG REQUIRED)
find_package(GTest REQUIRED)

set(WEBGPU_DIR ${CMAKE_SOURCE_DIR}/external/webgpu)
cmake_path(GET EMSCRIPTEN_ROOT_PATH PARENT_PATH EMSCRIPTEN_BIN_DIR)
cmake_path(APPEND EMSCRIPTEN_BIN_DIR bin)

# The .cu files are C++ code for clang
function(alien_mark_webgpu_target target)
    get_target_property(sources ${target} SOURCES)
    foreach(source ${sources})
        if(source MATCHES "\\.cu$")
            set_source_files_properties(${source} TARGET_DIRECTORY ${target} PROPERTIES
                LANGUAGE CXX
                COMPILE_OPTIONS "-xc++;-include;${WEBGPU_DIR}/cuda_to_webgpu.h"
                SKIP_PRECOMPILE_HEADERS ON)
        endif()
    endforeach()
endfunction()

# --- kernels ---

# The kernels are compiled a second time, now for the GPU: to a WebAssembly module that wasm_to_wgsl.py translates to compute shaders
# Code that the compiler merges would need additional nested control structures there. The optimization takes place when linking, since functions of
# several source files can only be specialized there.
set(KERNEL_OPTIMIZATION_FLAGS
    -mllvm -no-stack-coloring -mllvm -enable-tail-merge=false -mllvm -simplifycfg-sink-common=false -mllvm -jump-threading-threshold=0
    -mllvm -disable-loop-idiom-all -mllvm -disable-lsr)
set(KERNEL_DIR ${CMAKE_SOURCE_DIR}/source/Engine/Impl/Kernels)
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS ${KERNEL_DIR}/*.cu)
set(KERNEL_OBJECTS)
foreach(source ${KERNEL_SOURCES})
    get_filename_component(name ${source} NAME_WE)
    set(object ${CMAKE_BINARY_DIR}/webgpu_kernels/${name}.o)
    add_custom_command(
        OUTPUT ${object}
        DEPFILE ${object}.d
        COMMAND ${CMAKE_CXX_COMPILER} -std=c++23 -O3 -flto -ffast-math -w
            -fno-unroll-loops -fno-vectorize -fno-slp-vectorize -fno-jump-tables -mno-bulk-memory -fvisibility=hidden
            ${KERNEL_OPTIMIZATION_FLAGS}
            -DUSE_WEBGPU -DALIEN_WEBGPU_KERNELS -include ${WEBGPU_DIR}/cuda_to_webgpu.h
            -I${WEBGPU_DIR} -I${WEBGPU_DIR}/webgpu_compat -I${CMAKE_SOURCE_DIR}/source -I${CMAKE_SOURCE_DIR}/external
            -isystem ${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/include
            -MD -MF ${object}.d -x c++ -c ${source} -o ${object}
        DEPENDS ${source} ${WEBGPU_DIR}/cuda_to_webgpu.h
        COMMENT "Compiling kernels of ${name}.cu"
        VERBATIM)
    list(APPEND KERNEL_OBJECTS ${object})
endforeach()

set(KERNEL_MODULE ${CMAKE_BINARY_DIR}/webgpu_kernels/kernels.wasm)
set(KERNEL_STACK_LAYOUT ${CMAKE_BINARY_DIR}/webgpu_kernels/stack_layout.txt)
set(KERNEL_SHADERS ${CMAKE_BINARY_DIR}/webgpu_kernels/kernels.json)
add_custom_command(
    OUTPUT ${KERNEL_SHADERS}
    COMMAND ${EMSCRIPTEN_BIN_DIR}/wasm-ld --no-entry --stack-first -z stack-size=65536 --allow-undefined --export-dynamic --no-demangle
        --export=__wasm_call_ctors --export=cudaSimulationParameters --lto-O3 ${KERNEL_OPTIMIZATION_FLAGS}
        -mllvm -vectorize-loops=false -mllvm -vectorize-slp=false -mllvm -pass-remarks-analysis=stack-frame-layout
        ${KERNEL_OBJECTS} -o ${KERNEL_MODULE} > ${KERNEL_STACK_LAYOUT}
    COMMAND ${EMSCRIPTEN_BIN_DIR}/wasm-opt ${KERNEL_MODULE} --ssa --vacuum --mvp-features --enable-sign-ext --enable-bulk-memory
        --enable-nontrapping-float-to-int --enable-mutable-globals --enable-multivalue --enable-reference-types -g -o ${KERNEL_MODULE}
    COMMAND ${Python3_EXECUTABLE} ${WEBGPU_DIR}/wasm_to_wgsl.py ${KERNEL_MODULE} ${KERNEL_SHADERS} --layout ${KERNEL_STACK_LAYOUT}
        --cxxfilt ${EMSCRIPTEN_BIN_DIR}/llvm-cxxfilt
    DEPENDS ${KERNEL_OBJECTS} ${WEBGPU_DIR}/wasm_to_wgsl.py
    COMMENT "Translating the kernels to WGSL"
    VERBATIM)
add_custom_target(WebGpuKernels DEPENDS ${KERNEL_SHADERS})

# --- libraries ---

# Headers in this directory replace libraries that do not work in a browser
include_directories(BEFORE ${WEBGPU_DIR}/platform)

add_compile_options(-fwasm-exceptions -sSUPPORT_LONGJMP=wasm --use-port=emdawnwebgpu -Wno-experimental -Wno-defaulted-function-deleted)
add_link_options(-fwasm-exceptions -sSUPPORT_LONGJMP=wasm --use-port=emdawnwebgpu -sJSPI -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=4MB)

# Functions with an own implementation, see platform/Threads.cpp and platform/Glfw.cpp
foreach(function
    sched_yield
    emscripten_thread_sleep
    pthread_cond_broadcast
    pthread_cond_signal
    pthread_cond_timedwait
    pthread_cond_wait
    pthread_create
    pthread_detach
    pthread_join
    pthread_mutex_init
    pthread_mutex_lock
    pthread_mutex_timedlock
    pthread_mutex_trylock
    pthread_mutex_unlock
    glfwCreateStandardCursor
    glfwCreateWindow
    glfwGetClipboardString
    glfwGetVideoMode
    glfwGetWindowMonitor
    glfwSetClipboardString
    glfwSetCursor
    glfwSetInputMode
    glfwSetWindowMonitor
    glfwSetWindowSize
    glfwShowWindow)
    add_link_options(-Wl,--wrap=${function})
endforeach()

# Used by the JavaScript code of platform/Threads.cpp
add_link_options(-Wl,--export=_emscripten_stack_restore)

add_library(WebPlatform OBJECT
    ${WEBGPU_DIR}/platform/HttpClient.cpp
    ${WEBGPU_DIR}/platform/Threads.cpp)
link_libraries($<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:WebPlatform>)

# GLFW is part of Emscripten, the browser takes care of the encryption
add_library(glfw INTERFACE)
target_link_options(glfw INTERFACE -sUSE_GLFW=3)
add_library(OpenSSL::SSL INTERFACE IMPORTED GLOBAL)
add_library(OpenSSL::Crypto INTERFACE IMPORTED GLOBAL)
add_library(im_file_dialog ${WEBGPU_DIR}/platform/ImFileDialog/ImFileDialog.cpp)
target_include_directories(im_file_dialog PUBLIC ${WEBGPU_DIR}/platform/ImFileDialog)
target_link_libraries(im_file_dialog PUBLIC imgui::imgui)

# Takes the place of the CUDA runtime
add_library(cudart
    ${WEBGPU_DIR}/WebGpuContext.h
    ${WEBGPU_DIR}/WebGpuRuntime.cpp)
target_link_libraries(cudart PUBLIC Boost::boost Boost::json)
add_dependencies(cudart WebGpuKernels)

# Executables run in a page with the same name. The kernels and the resources are part of the preloaded virtual file system.
function(alien_configure_web_executable target)
    set_target_properties(${target} PROPERTIES SUFFIX ".html" LINK_DEPENDS ${KERNEL_SHADERS})
    target_link_options(${target} PRIVATE "SHELL:--preload-file ${KERNEL_SHADERS}@/kernels.json" ${ARGN})
endfunction()

add_executable(alien ${WEBGPU_DIR}/platform/Glfw.cpp)
add_executable(BaseTests)
add_executable(DataTests)
add_executable(EngineTests)
add_executable(EngineInterfaceTests)
add_executable(McpToolsTests)
add_executable(NetworkTests)
add_executable(PersisterTests)
add_executable(VideoTests)

add_subdirectory(source/Apps/Alien)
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
add_subdirectory(source/Rendering/Impl/Shaders)
add_subdirectory(source/Rendering/Interface)
add_subdirectory(source/Video)
add_subdirectory(source/Video/Tests)

target_sources(Video PRIVATE
    ${WEBGPU_DIR}/platform/Mp4Writer.cpp
    ${WEBGPU_DIR}/platform/WebVideoEncoder.cpp)

# The renderer of the desktop version on top of a WebGPU implementation of the part of the Vulkan API that it uses. The files in
# WEBGPU_DIR/rendering replace those that create the device, the shaders and the frames.
set(RENDERING_DIR ${CMAKE_SOURCE_DIR}/source/Rendering/Impl)
add_library(RenderingImpl
    ${RENDERING_DIR}/RayTracingComputePipeline.cpp
    ${RENDERING_DIR}/RayTracingLayout.cpp
    ${RENDERING_DIR}/RayTracingResources.cpp
    ${RENDERING_DIR}/RayTracingSteps.cpp
    ${RENDERING_DIR}/RenderGraph.cpp
    ${RENDERING_DIR}/RenderingFacadeImpl.cpp
    ${RENDERING_DIR}/RenderSteps.cpp
    ${RENDERING_DIR}/SimulationRenderer.cpp
    ${RENDERING_DIR}/TextureService.cpp
    ${RENDERING_DIR}/VulkanGeometryBuffers.cpp
    ${WEBGPU_DIR}/rendering/GlslCompiler.cpp
    ${WEBGPU_DIR}/rendering/GlslToWgsl.cpp
    ${WEBGPU_DIR}/rendering/ImGuiRenderer.cpp
    ${WEBGPU_DIR}/rendering/RayTracingAccelerationStructures.cpp
    ${WEBGPU_DIR}/rendering/Shader.cpp
    ${WEBGPU_DIR}/rendering/VulkanCommands.cpp
    ${WEBGPU_DIR}/rendering/VulkanCompute.cpp
    ${WEBGPU_DIR}/rendering/VulkanContext.cpp
    ${WEBGPU_DIR}/rendering/VulkanFrameRenderer.cpp)
target_include_directories(RenderingImpl BEFORE PUBLIC ${WEBGPU_DIR}/rendering)
target_link_libraries(RenderingImpl PUBLIC RenderingInterface)
target_link_libraries(RenderingImpl PRIVATE Base Data EngineInterface Shaders Boost::boost imgui::imgui cudart)
target_compile_definitions(RenderingImpl PRIVATE GLFW_INCLUDE_NONE)

set(ALIEN_PAGE ${CMAKE_BINARY_DIR}/page/alien.html)
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/page)
add_custom_command(
    OUTPUT ${ALIEN_PAGE}
    COMMAND ${Python3_EXECUTABLE} ${WEBGPU_DIR}/page/create_page.py ${WEBGPU_DIR}/page/alien.html ${ALIEN_PAGE}
    DEPENDS
        ${WEBGPU_DIR}/page/alien.html
        ${WEBGPU_DIR}/page/create_page.py
        ${CMAKE_SOURCE_DIR}/external/Fonts/Reef.h
        ${CMAKE_SOURCE_DIR}/resources/images/logoCore.png
        ${CMAKE_SOURCE_DIR}/resources/images/logoGlow.png
        ${CMAKE_SOURCE_DIR}/source/Base/Resources.cpp
    COMMENT "Creating the page of ALIEN"
    VERBATIM)
target_sources(alien PRIVATE ${ALIEN_PAGE})
alien_configure_web_executable(alien -sEXIT_RUNTIME -lidbfs.js
    "SHELL:--preload-file ${CMAKE_SOURCE_DIR}/resources@/alien/resources"
    "SHELL:--shell-file ${ALIEN_PAGE}"
    "SHELL:--pre-js ${WEBGPU_DIR}/page/storage.js")
file(GLOB_RECURSE RESOURCE_FILES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/resources/*)
set_property(TARGET alien APPEND PROPERTY LINK_DEPENDS ${ALIEN_PAGE} ${WEBGPU_DIR}/page/storage.js ${RESOURCE_FILES})
foreach(target BaseTests DataTests EngineTests EngineInterfaceTests McpToolsTests NetworkTests PersisterTests VideoTests)
    alien_configure_web_executable(${target} -sEXIT_RUNTIME "SHELL:--shell-file ${WEBGPU_DIR}/page/tests.html")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${WEBGPU_DIR}/page/tests.html)
endforeach()
