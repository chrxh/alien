# ALIEN — Repository Instructions

ALIEN is an artificial life simulation built on a 2D CUDA particle engine for soft
bodies and fluids. Mainly C++23 and CUDA, built with CMake + vcpkg (manifest mode).
An NVIDIA CUDA GPU is required for engine functionality and the engine tests.
The GUI uses Dear ImGui.

## Language

Converse in the language the user used, but **everything that is committed, pushed,
or created on GitHub must be in English**: commit messages, branch slugs, PR titles
and bodies, code comments, identifiers. Keep commit messages short and imperative.

## Code style

- 4 spaces, no tabs
- Allman braces
- camelCase for variables and functions
- PascalCase for classes
- UPPER_SNAKE_CASE for constants
- `.h` for C++ headers, `.cuh` for CUDA headers, `.cpp` / `.cu` for implementations
- Avoid unnecessary comments; prefer self-documenting code
- No `..` in include paths, use a path relative to an include directory instead
- No global functions, use static methods of a helper class instead, for example `StringHelper`.
  Functions that only one source file needs belong into its anonymous namespace. Exceptions
  are elementary helpers like `alienAtomicAdd64` and the CUDA kernels.
- Prefer `.at()` over `[]` for `std::vector` access unless there is a strong local reason

## Hard rules

- Do **not** run CodeQL / `codeql_checker` / any CodeQL security scanning
- Do **not** run `git submodule update`
- `external/vcpkg` is a pinned submodule — never modify or commit it. If it shows as
  modified, restore with `git restore external/vcpkg`. Never `git add external/vcpkg`.
- Do not cancel long-running builds or tests; they can take several minutes.
- `build-ninja` belongs to the IDE. Never configure into it, build into it or delete
  it — Visual Studio may be open on this folder and only recovers by deleting `.vs`
  and restarting. Agents build into `build-agent` (see below); a clean rebuild means
  deleting `build-agent`.

## Build (Windows)

Build with the repo-root script, not the default Visual Studio generator. Agents
always pass `agent`:

```
build-windows-ninja.bat agent          # Release (default)
build-windows-ninja.bat agent Debug    # Debug
```

It sets up MSVC via vcvars64 and uses the "Ninja Multi-Config" CMake preset,
compiling the CUDA translation units in parallel.

There are two separate build trees:

| Caller | Preset | Output |
| --- | --- | --- |
| Visual Studio, or the script run by hand | `ninja` | `build-ninja\Release\` |
| Agents (`agent` argument) | `ninja-agent` | `build-agent\Release\` |

Visual Studio configures the `ninja` preset into `build-ninja` and caches its model
of that tree under `.vs`. An outside build regenerates the tree, invalidates that
cache and breaks the next build in the IDE until `.vs` is deleted — hence the second
tree. Without an argument the script uses the IDE tree. Only Claude Code (`CLAUDECODE`
is set) and `ALIEN_BUILD_TREE=agent` switch to the agent tree automatically, so every
other agent needs the explicit `agent` argument.

Executables (`alien.exe`, `alien-cli.exe`, `EngineTests.exe`) land under the `Release\`
subdirectory of the respective tree — not the older `build\Release\`.

A struct / constant-memory / kernel `.cuh` change needs a clean rebuild, otherwise
stale kernels linger and weak tests can pass against old code.

## Installer (Windows)

`installer\build-installer.bat agent` packages the Release build of the agent tree into
`installer\build\alien-setup.exe`. It needs Inno Setup 6.3 or newer.

## Build for the browser

The option `USE_WEBGPU` builds ALIEN as a web application. The host code becomes a WebAssembly
module and `external/webgpu/wasm_to_wgsl.py` translates the kernels to WebGPU compute shaders.
It needs the Emscripten SDK (environment variable `EMSDK`), Python and Ninja, but no CUDA:

```
cmake --preset web-agent
cmake --build --preset web-agent
python external/webgpu/serve.py build-agent-web 8080
```

The test suites are built as pages with the same name, for example
`EngineTests.html`. `run_tests.py` runs them in headless Chrome and `--pages` spreads the tests over
several pages:

```
python external/webgpu/run_tests.py build-agent-web EngineTests --pages 6
python external/webgpu/run_tests.py build-agent-web EngineTests --gtest_filter=Suite.Test
```

For debugging, the pages can also be opened in a browser with the arguments in the URL:
`EngineTests.html?argument=--gtest_filter=Suite.Test`.

Each invocation of a WebGPU kernel is a CUDA block with one thread. Atomic operations slow down
all accesses of a kernel to the same kind of memory, see `MEMORIES` in `wasm_to_wgsl.py`. For this
reason, and because browsers need long to compile large kernels, some kernels are split. Single values that
all threads read, for example the timestep, have to be loaded with `CounterHelper::load`, otherwise this
access alone takes about 0.1 ms per kernel. The CUDA version uses the same kernels and the same host
code. Unavoidable differences (`USE_WEBGPU`) belong into helper classes such as `CounterHelper` and
`LockHelper`.
ALIEN starts there when the kernels for loading and showing simulations are compiled, see `getGroup` in
`WebGpuRuntime.cpp`. The other ones follow in the background, in Firefox one after another.

## Tests

Executables under `build-agent\Release\` (`build-ninja\Release\` for a manual build):

```
BaseTests.exe              (<1s)
DataTests.exe              (<1s)
EngineInterfaceTests.exe   (<1s)
McpToolsTests.exe          (<1s)
NetworkTests.exe           (<1s)
PersisterTests.exe         (~1.4s)
VideoTests.exe             (~1s)
EngineTests.exe            (~150s — needs the GPU; do not cancel)
```

GUI-only changes under `source/Gui/` that do not touch engine, network, persistence,
CLI, or shared code do not strictly need tests, but still build. For a targeted CUDA
failure: `EngineTests.exe -d --gtest_filter=Suite.Test` (debug mode is much slower —
use it for single tests only, not the full suite).

## Build and tests on Linux

On Linux, for example in the GitHub Copilot cloud agent environment that
`.github/workflows/copilot-setup-steps.yml` prepares, the build tree is `build` and
the executables land directly in it:

```
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=external/vcpkg/scripts/buildsystems/vcpkg.cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j32
cd build && ./BaseTests && ./DataTests && ./EngineInterfaceTests && ./McpToolsTests && ./NetworkTests && ./PersisterTests && ./VideoTests && ./EngineTests
```

The setup workflow already runs the configure step. The GUI (`./alien`) needs an X11
display and cannot run in a headless environment.

## Formatting

The clang-format **version matters**: format with **19.1.5** (bundled with Visual
Studio 2022 Community — bare `clang-format` on PATH resolves to it). Do **not** use the
VS Insiders v22 binary — same `source/_clang-format` config, but it reflows lines
differently and creates churn. Format only the files you modified, and only if they are
already clean at HEAD:

```
clang-format --style=file:source/_clang-format --dry-run --Werror <file>
```

Several committed files are not clang-format-clean, so running a whole-file format on
them reflows unrelated lines. ColumnLimit is 160; clang-format does not always wrap long
builder-chain assignments beyond 160, and that is accepted.

## Layout

Each component lives in `source/<Component>/`. A component with a separate implementation
splits into `Interface`, which holds its API, and `Impl`, which holds the implementation
behind the facade. A component without one keeps its whole library directly in
`source/<Component>/`. Tests always sit in a `Tests` directory below the directory whose
code they test. Includes are relative to `source/`, for example
`#include <Engine/Interface/SimulationFacade.h>`. Only the applications in `source/Apps/`
and the test suites include `*FacadeImpl.h` headers, to register the facade
implementations.

```
source/Apps/Alien/                GUI application, composition root of the facades
source/Apps/Alien-cli/            Command-line interface
source/Base/                      Common utilities, math, logging, Markdown parsing
source/Base/Tests/                Base unit tests
source/ConsoleUi/                 Console widgets of the CLI and the console mode of the GUI
source/Data/                      Descriptions, genomes, simulation parameters and their services
source/Data/Tests/                Data unit tests
source/Engine/Impl/               CPU-side engine implementation
source/Engine/Impl/Kernels/       CUDA kernels
source/Engine/Impl/Tests/         CUDA engine integration tests
source/Engine/Interface/          Abstract simulation APIs
source/Engine/Interface/TestData/ Test data shared by the test suites
source/Engine/Interface/Tests/    Engine interface unit tests
source/Gui/Impl/                  Dear ImGui GUI, free of graphics API code
source/Gui/Interface/             Abstract GUI API that manages the main window
source/McpTools/Impl/             MCP tools operating on the simulation and the server offering them
source/McpTools/Impl/Tests/       MCP tools unit tests
source/McpTools/Interface/        Abstract API of the MCP server and its tools
source/Network/                   HTTP / cloud features, MCP protocol
source/Network/Tests/             Network unit tests
source/Persister/Impl/            Worker thread processing the persister requests
source/Persister/Interface/       Abstract persistence APIs, file I/O and serialization
source/Persister/Interface/Tests/ Serialization tests
source/Rendering/Impl/            Vulkan rendering of the simulation and the user interface
source/Rendering/Impl/Shaders/    GLSL shader sources
source/Rendering/Interface/       Abstract rendering APIs, free of graphics API code
source/Server/                    Python (FastAPI) server behind the cloud features
source/Video/                     Camera paths and their recording as videos
source/Video/Tests/               Video unit tests
external/                         Third-party dependencies incl. the pinned vcpkg submodule
external/webgpu/                  CUDA, Vulkan and platform replacements of the browser version
installer/                        Inno Setup script and build script of the Windows installer
resources/                        Runtime assets
```
