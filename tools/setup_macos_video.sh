#!/usr/bin/env bash
set -euo pipefail

repoRoot="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
buildDir="${ALIEN_MACOS_BUILD_DIR:-$repoRoot/build-agent-macos}"
encoder="${1:-${ALIEN_FFMPEG:-$(command -v ffmpeg || true)}}"

if [[ "$(uname -s)" != Darwin ]]; then
    printf '%s\n' 'This setup script requires macOS.' >&2
    exit 1
fi
if [[ $# -gt 1 || -z "$encoder" || ! -x "$encoder" ]]; then
    printf '%s\n' 'Usage: tools/setup_macos_video.sh /absolute/path/to/ffmpeg' >&2
    exit 2
fi

"$encoder" -version > /dev/null
"$encoder" -hide_banner -loglevel error -f lavfi -i 'color=size=16x16:rate=1' \
    -frames:v 1 -c:v libx264 -threads 1 -f null -

mkdir -p "$buildDir"
if [[ ! "$encoder" -ef "$buildDir/ffmpeg" ]]; then
    install -m 755 "$encoder" "$buildDir/ffmpeg"
fi
printf 'Video encoder ready: %s\n' "$buildDir/ffmpeg"
