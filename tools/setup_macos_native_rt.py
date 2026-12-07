#!/usr/bin/env python3
"""Install or verify the pinned experimental MoltenVK ray-query build locally."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

UPSTREAM_SHA = "c7496b0482c1dcf349001b335207001d647b3308"
WORKFLOW_RUN = "43993323407"
ARTIFACT_NAME = "MoltenVK-macos"
ARCHIVE_SHA = "4b5e88bfb880efface89ca477413d19b49d650c47b1a94f6dd30928dcc723ec7"
LIBRARY_SHA = "22796d2e6ce98595b5fe822050bbeb4eec3729c54e0ab6c23395855b028eed5e"
ARCHIVE_NAME = "MoltenVK-macos.tar"
DRIVER_DIRECTORY = Path("unpacked/MoltenVK/MoltenVK/dynamic/dylib/macOS")
MANIFEST_NAME = "alien-native-rt.json"
MANIFEST = {
    "repository": "KhronosGroup/MoltenVK",
    "pullRequest": 2771,
    "headSha": UPSTREAM_SHA,
    "workflowRun": WORKFLOW_RUN,
    "artifactName": ARTIFACT_NAME,
    "archiveSha256": ARCHIVE_SHA,
    "librarySha256": LIBRARY_SHA,
}


def fileDigest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verifyPayload(directory):
    archive = directory / ARCHIVE_NAME
    library = directory / DRIVER_DIRECTORY / "libMoltenVK.dylib"
    driver = directory / DRIVER_DIRECTORY / "MoltenVK_icd.json"
    if not archive.is_file() or fileDigest(archive) != ARCHIVE_SHA:
        raise RuntimeError("The native ray-tracing archive is missing or has the wrong SHA-256 digest.")
    if not library.is_file() or fileDigest(library) != LIBRARY_SHA:
        raise RuntimeError("The native ray-tracing library is missing or has the wrong SHA-256 digest.")
    data = json.loads(driver.read_text())
    if data != {
        "file_format_version": "1.0.0",
        "ICD": {"library_path": "./libMoltenVK.dylib", "api_version": "1.4.0", "is_portability_driver": True},
    }:
        raise RuntimeError("The native ray-tracing driver manifest does not match the pinned build.")
    return driver.resolve()


def verifyManifest(directory):
    if json.loads((directory / MANIFEST_NAME).read_text()) != MANIFEST:
        raise RuntimeError("The native ray-tracing installation has different provenance.")


def install(directory):
    if directory.exists():
        verifyPayload(directory)
        manifest = directory / MANIFEST_NAME
        if manifest.exists():
            verifyManifest(directory)
        else:
            with manifest.open("x") as stream:
                json.dump(MANIFEST, stream, indent=2)
                stream.write("\n")
        return
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI (gh) is required to download the pinned CI artifact.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".alien-native-rt-", dir=directory.parent) as temporary:
        staged = Path(temporary) / "payload"
        staged.mkdir()
        subprocess.run(
            ["gh", "run", "download", WORKFLOW_RUN, "--repo", "KhronosGroup/MoltenVK", "--name", ARTIFACT_NAME, "--dir", str(staged)],
            check=True,
        )
        archive = staged / ARCHIVE_NAME
        if fileDigest(archive) != ARCHIVE_SHA:
            raise RuntimeError("The downloaded native ray-tracing archive has the wrong SHA-256 digest.")
        with tarfile.open(archive) as source:
            source.extractall(staged / "unpacked", filter="data")
        verifyPayload(staged)
        (staged / MANIFEST_NAME).write_text(json.dumps(MANIFEST, indent=2) + "\n")
        staged.rename(directory)


def main():
    repoRoot = Path(__file__).resolve().parents[1]
    defaultDirectory = os.environ.get("ALIEN_NATIVE_RT_DIR", repoRoot / "build-agent-deps/moltenvk-rayquery-c7496b0")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-dir", dest="installDirectory", type=Path, default=Path(defaultDirectory))
    parser.add_argument("--verify", action="store_true", help="Verify the existing installation without downloading or writing files.")
    parser.add_argument("--print-driver", dest="printDriver", action="store_true", help="Print only the verified Vulkan driver manifest path.")
    arguments = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This experimental native ray-tracing setup requires Apple Silicon macOS.")
    directory = arguments.installDirectory.expanduser().resolve()
    if not arguments.verify:
        install(directory)
    driver = verifyPayload(directory)
    verifyManifest(directory)
    print(driver if arguments.printDriver else f"Verified experimental native ray-tracing driver: {driver}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, tarfile.TarError) as error:
        print(f"Native ray-tracing setup failed: {error}", file=sys.stderr)
        sys.exit(1)
