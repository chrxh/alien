# Experimental macOS support

This branch adds an Apple Silicon Metal simulation backend, the desktop GUI,
CLI, camera recording, and app packaging. CUDA and HIP remain separate backend
choices. This is an upstream integration proposal, not a supported Mac release.

## Requirements

- An Apple Silicon Mac. Intel Macs are not supported by this backend.
- macOS 15 or later as the deployment target. Runtime validation has been on an
  M5 Pro with 24 GiB unified memory and macOS 26.5.1; other systems need testing.
- A recent Xcode C++23 toolchain; the tested compiler is Apple Clang 21.
- CMake 3.31 or later and Python 3.12 or later for helper scripts.
- A checkout with the pinned `external/vcpkg` submodule populated.
- MoltenVK for desktop rendering and an H.264-capable FFmpeg for recording.

CUDA, an NVIDIA GPU, and the CUDA toolkit are not required for the Mac build.

## Build the desktop app and CLI

From the repository root, prepare a separate dependency-tool checkout so the
pinned submodule remains unchanged:

```sh
git clone --local external/vcpkg build-agent-deps/vcpkg
./build-agent-deps/vcpkg/bootstrap-vcpkg.sh -disableMetrics
cmake --preset macos-desktop-agent \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/build-agent-deps/vcpkg/scripts/buildsystems/vcpkg.cmake"
cmake --build --preset macos-desktop-agent --parallel 1
```

The preset uses `build-agent-macos/`, an arm64/macOS 15 dependency triplet, and
Release configuration. Keep this build separate from Windows/IDE build trees.
The initial dependency build can take several minutes.

### Install the stable rendering driver

The tested stable driver is the official MoltenVK 1.4.2 macOS archive. Download
and verify the pinned archive before extracting it:

```sh
mkdir -p build-agent-deps/moltenvk-1.4.2
curl -fL https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar \
  -o build-agent-deps/MoltenVK-macos-1.4.2.tar
printf '%s\n' 'f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e  build-agent-deps/MoltenVK-macos-1.4.2.tar' \
  | shasum -a 256 -c -
tar -xf build-agent-deps/MoltenVK-macos-1.4.2.tar -C build-agent-deps/moltenvk-1.4.2
```

The launcher finds the extracted `MoltenVK_icd.json` under that directory.
No system driver replacement is needed. For a different driver location, set
`VK_DRIVER_FILES` to the absolute path of its manifest before launching.

### Prepare recording and launch

Install an FFmpeg executable with `libx264` support, then copy it beside the app:

```sh
./tools/setup_macos_video.sh /absolute/path/to/ffmpeg
./tools/test_macos.sh --quality-gui
```

This starts the guarded stable-driver compute-lighting path. The first GUI
launch may download a startup simulation. F1 toggles the documentation window.
The direct binary does not supply the launcher's process guard.

See [video recording](macos-video.md) for camera paths and output settings,
[headless runs](macos-long-runs.md) for statistics/checkpoints, and
[packaging](macos-package.md) for an app bundle, DMG, and ZIP.

## Other build configurations

The standalone Metal engine and GPU tests need no vcpkg or desktop renderer:

```sh
cmake --preset macos-metal-agent
cmake --build --preset macos-metal-agent --parallel 1
ctest --preset macos-metal-agent --output-on-failure
```

`core-tests-agent` builds GPU-independent libraries. `macos-core-agent` combines
shared libraries and Metal; add `-DALIEN_BUILD_METAL_CLI=ON` for a headless CLI.
`cuda-tests-agent` builds the CUDA reference/test path on Linux. These presets
have separate build directories; core/prototype-only builds do not create the GUI.

## Architecture

| Component | Responsibility |
| --- | --- |
| `Engine/Interface/SimulationWorker.h` | Backend boundary used by the facade |
| `Engine/Impl/Metal/` | Metal kernels, shared storage, stepping, editing, inspection, and statistics |
| `Engine/Interface/SimulationGeometryExtractor.*` | Shared geometry extraction and retained snapshots |
| `Rendering/Impl/` | Existing Vulkan shaders, expanded geometry, optional compute ray queries, and presentation |
| `Persister/Interface/ContentSpool.*` | Streamed persistence and disk-backed history |
| `Video/` | Camera schedules and bounded FFmpeg recording |

See [memory and rendering design](macos-optimization.md) for storage/lifetime
rules. The experimental native ray-query driver is a separate opt-in experiment;
see its [setup and limitations](macos-native-ray-tracing.md).

## Validation

GPU tests require a Metal-capable session. A missing GPU is a failure, not a
successful skip. To run the configured suite with API/shader validation:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
  ctest --test-dir build-agent-macos --output-on-failure -j 1
```

The port includes a CUDA/Metal reference corpus and targeted editing, geometry,
persistence, worker, rendering, and CLI tests. Reference comparisons test their
listed operators and tolerances, not complete stochastic trajectory equivalence.
After shared GPU layout changes, use a clean agent build to avoid stale kernels.

## Known limitations

- The branch needs integration with current upstream `develop`. Its existing
  validation does not establish correctness of that future merged result.
- Large-world interactive GUI stability remains open. A native ray-query GUI
  run caused a WindowServer watchdog timeout on the test Mac. Deferred live-frame
  waits passed targeted NVIDIA tests but have not yet been validated in the Mac GUI.
- Experimental native MoltenVK ray queries are not a stable-driver feature.
  Memory guards do not protect against graphics-driver hangs.
- Some device-identity, debug-profiling, and test-only backend hooks remain
  unsupported. Full CUDA/Metal feature and behavior equivalence is not certified.
- One evolved world completed a one-hour headless run near 2.34 million objects.
  This does not certify every world, hour-long GUI use, or hour-long recording.
- Other Apple Silicon generations and older macOS runtimes need validation.
  Preview bundles are ad-hoc signed, not Developer ID signed or notarized.
