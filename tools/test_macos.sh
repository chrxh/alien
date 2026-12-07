#!/usr/bin/env bash
set -euo pipefail

repoRoot="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
buildDir="${ALIEN_MACOS_BUILD_DIR:-$repoRoot/build-agent-macos}"

if [[ "$(uname -s)" != Darwin ]]; then
    printf '%s\n' 'This test launcher requires macOS.' >&2
    exit 1
fi

export MallocLargeCache="${MallocLargeCache:-0}"

if [[ ! -x "$buildDir/alien" || ! -x "$buildDir/RenderingTests" ]]; then
    printf '%s\n' 'Build the experimental desktop targets first:' \
        '  cmake --preset macos-desktop-agent' \
        '  cmake --build --preset macos-desktop-agent -j 8' >&2
    exit 1
fi

loaderDir="$buildDir/vcpkg_installed/arm64-macos15/lib"
if [[ -d "$loaderDir" ]]; then
    export DYLD_LIBRARY_PATH="$loaderDir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

if [[ -z "${VK_DRIVER_FILES:-}" && -z "${VK_ICD_FILENAMES:-}" ]]; then
    localDriver="$repoRoot/build-agent-deps/moltenvk-1.4.2/MoltenVK/MoltenVK/dynamic/dylib/macOS/MoltenVK_icd.json"
    if [[ -f "$localDriver" ]]; then
        export VK_DRIVER_FILES="$localDriver"
    fi
fi

case "${1:-}" in
    --gui|--quality-gui|--native-rt-gui)
        qualityMode="$1"
        shift
        printf '%s\n' 'Starting the experimental macOS desktop app. Editing and dragging controls are available.' \
            'The first launch downloads a startup simulation. F1 toggles the documentation window.'
        cd "$buildDir"
        if [[ "$qualityMode" == --quality-gui || "$qualityMode" == --native-rt-gui ]]; then
            if pgrep -x alien > /dev/null; then
                printf '%s\n' 'ALIEN is already running. Close it before starting the guarded quality mode.' >&2
                exit 1
            fi
            if [[ "$qualityMode" == --native-rt-gui ]]; then
                nativeDriver="$(python3 "$repoRoot/tools/setup_macos_native_rt.py" --verify --print-driver)"
                export VK_DRIVER_FILES="$nativeDriver"
                unset VK_ICD_FILENAMES
                export MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING=1
                export ALIEN_REQUIRE_HARDWARE_RAY_TRACING=1
                printf '%s\n' 'Pinned experimental native Metal ray tracing enabled.'
            else
                export ALIEN_COMPUTE_RAY_TRACING=1
            fi
            printf '%s\n' 'Experimental lighting enabled. The guard stops ALIEN at 16 GiB, elevated system pressure, or 256 MiB of added swap.'
            exec python3 "$repoRoot/tools/run_macos_guarded.py" -- "$buildDir/alien" --no-interop "$@"
        fi
        printf '%s\n' 'The guard stops ALIEN at 16 GiB, elevated system pressure, or 256 MiB of added swap.'
        exec python3 "$repoRoot/tools/run_macos_guarded.py" -- "$buildDir/alien" --no-interop "$@"
        ;;
    '')
        export MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}"
        export MTL_SHADER_VALIDATION="${MTL_SHADER_VALIDATION:-1}"
        export ALIEN_RENDER_TEST_OUTPUT_DIR="${ALIEN_RENDER_TEST_OUTPUT_DIR:-$buildDir/metal-rendered-scenes}"
        ctest --test-dir "$buildDir" \
            -R '^(MetalCliIntegration|MetalGeometryTests|MetalGeometryTransferTests|MetalSelectionTests|MetalSelectionFacadeTests|RenderingTests)$' --output-on-failure
        printf '\nRendered test images: %s\n' "$ALIEN_RENDER_TEST_OUTPUT_DIR"
        ;;
    *)
        printf '%s\n' 'Usage: tools/test_macos.sh [--gui|--quality-gui|--native-rt-gui]' >&2
        exit 2
        ;;
esac
