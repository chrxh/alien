if(NOT APPLE OR NOT TARGET EngineMetalWorker)
    message(FATAL_ERROR "The Metal desktop application requires the combined macOS backend build")
endif()

find_package(glfw3 CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(glslang CONFIG REQUIRED)

add_subdirectory(external/ImFileDialog)
add_subdirectory(external/imgui_impl_vulkan)
add_subdirectory(source/Gui/Interface)
add_subdirectory(source/Rendering/Interface)
add_subdirectory(source/Rendering/Impl/Shaders)
add_subdirectory(source/Rendering/Impl)
add_subdirectory(source/Gui/Impl)

add_executable(alien)
add_executable(alien-macos-launcher source/Apps/Alien-macos-launcher/Main.cpp)
find_library(ALIEN_LAUNCHER_CORE_FOUNDATION CoreFoundation REQUIRED)
target_link_libraries(alien-macos-launcher PRIVATE "${ALIEN_LAUNCHER_CORE_FOUNDATION}")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_custom_target(macos-package
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/package_macos.py" --build-dir "${PROJECT_BINARY_DIR}" --replace
    DEPENDS alien alien-cli alien-macos-launcher
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    VERBATIM)
add_subdirectory(source/Apps/Alien)
set_target_properties(alien PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

add_executable(RenderingTests source/Rendering/Impl/Tests/GeometryRenderingTests.cpp)
target_link_libraries(RenderingTests PRIVATE RenderingImpl EngineMetalWorker Base Data EngineInterface GTest::GTest GTest::Main glfw volk::volk)
target_compile_definitions(RenderingTests PRIVATE GLFW_INCLUDE_NONE)
add_test(NAME RenderingTests COMMAND RenderingTests)
