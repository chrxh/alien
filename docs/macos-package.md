# Apple Silicon preview package

The packager creates a self-contained `ALIEN.app`, drag-to-Applications DMG, and
ZIP. It includes the Metal engine, Vulkan loader, MoltenVK, FFmpeg, runtime
assets, certificates, and third-party notices. End users do not need the source
checkout, Python, Homebrew, CUDA, or Xcode to run a completed bundle.

The package targets Apple Silicon and macOS 15 or later. Intel Macs are not
included. Runtime validation is limited to an M5 Pro with 24 GiB unified memory;
the deployment target does not establish compatibility with every older runtime.
This is an experimental preview, not a supported or notarized Mac release.

## Build

Follow the [macOS build guide](macos-migration.md), including the pinned stable
MoltenVK extraction and FFmpeg setup. Optionally download the Xcode Metal
Toolchain to precompile the engine library:

```sh
xcodebuild -downloadComponent MetalToolchain
cmake --build build-agent-macos --parallel 1
python3 tools/package_macos.py
```

Outputs are written under `build-agent-macos/package/`:

- `ALIEN.app`
- `ALIEN-macos-arm64-preview.dmg`
- `ALIEN-macos-arm64-preview.zip`
- `SHA256SUMS`

Existing outputs are preserved unless `--replace` is explicit. Use
`--output-dir /absolute/path/new-candidate` for a separate candidate. The
`macos-package` CMake target rebuilds and replaces the standard package output.
The build manifest records the source revision and whether the checkout is dirty.

## Install

Once a verified archive is available, open the DMG and drag ALIEN into
Applications. Saved simulations and locally generated videos are not bundled.
The preview is ad-hoc signed: it is not an Apple-notarized download. Developer ID
signing and notarization remain release tasks; no signed public release is
provided by this branch.

Writable app data is under `~/Library/Application Support/ALIEN/`, including
logs, runtime assets, and the default simulation library. Existing settings in
`~/.config/alien/` retain the selected library folder. Bundled assets are copied
without overwriting autosaves. The app supports a read-only mounted bundle.

## Guard and configuration

The native launcher monitors its own application and encoder process group.
It stops at elevated memory pressure, more than 256 MiB added swap, or a 16 GiB
combined footprint. A stop can lose unsaved changes. The guard does not prevent
graphics-driver faults or establish GUI stability.

`ALIEN_MACOS_MEMORY_GIB` can lower the ceiling; values above 16 are rejected.
`ALIEN_MACOS_DATA_DIR` selects a separate writable data directory. A lock prevents
multiple launchers from sharing that directory.

The packaged CLI uses the same launcher and guard:

```sh
/Applications/ALIEN.app/Contents/MacOS/ALIEN --cli --help
```

## Driver variants

The default package uses stable MoltenVK with compute ray queries. The native
ray-query variant is experimental and has a known GUI driver-stall failure:

```sh
python3 tools/setup_macos_native_rt.py
python3 tools/package_macos.py --native-rt --output-dir build-agent-macos/package-native
```

Its pinned driver and provenance must verify, and startup requires hardware
ray-query support. See [native ray tracing](macos-native-ray-tracing.md).

## Validation

Archive checksums, Mach-O dependencies, ad-hoc signatures, and read-only/relocated
bundle behavior have targeted coverage. `--package-smoke-test` exercises a small
GPU scene, image loading, checkpoint saving, and a short video. It executes GPU
work and is not a substitute for sustained desktop testing.

The Metal backend implements selection transforms, dragging, creation/paste,
inspection, genome injection, topology edits, and deletion. Tests check identity,
connections, energy-receiver history, and state preservation. Large-world GUI
editing and long recording still need broader validation; see
[known limitations](macos-migration.md#known-limitations).
