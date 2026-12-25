# vcpkg triplet of the browser build. All libraries have to be built with the same exception handling as ALIEN.
set(VCPKG_ENV_PASSTHROUGH_UNTRACKED EMSDK PATH)

if(NOT DEFINED ENV{EMSDK})
    message(FATAL_ERROR "EMSDK has to point to the Emscripten SDK")
endif()

set(VCPKG_TARGET_ARCHITECTURE wasm32)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Emscripten)
set(VCPKG_CHAINLOAD_TOOLCHAIN_FILE "${CMAKE_CURRENT_LIST_DIR}/wasm32-emscripten-toolchain.cmake")
set(VCPKG_BUILD_TYPE release)
