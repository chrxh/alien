#!/usr/bin/env python3
"""Assemble an Apple Silicon preview app and disk image from an existing build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile


def run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def copy_macho(source, destination):
    architectures = subprocess.check_output(["lipo", "-archs", str(source)], text=True).split()
    if "arm64" not in architectures:
        raise RuntimeError(f"Apple Silicon code is missing: {source}")
    if len(architectures) > 1:
        run("lipo", source, "-thin", "arm64", "-output", destination)
    else:
        shutil.copyfile(source, destination)
    destination.chmod(0o755)
    dependencies = subprocess.check_output(["otool", "-L", str(destination)], text=True).splitlines()[1:]
    for line in dependencies:
        dependency = line.strip().split(" (", 1)[0]
        if dependency.startswith(("/System/Library/", "/usr/lib/")):
            continue
        if dependency.startswith("@rpath/") and Path(dependency).name == destination.name:
            continue
        raise RuntimeError(f"Unbundled dependency in {destination.name}: {dependency}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--build-dir", type=Path, default=root / "build-agent-macos")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--native-rt", action="store_true", help="Bundle the verified experimental native ray-query driver.")
    parser.add_argument("--replace", action="store_true", help="Replace this tool's existing ALIEN.app and archives.")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Packaging requires macOS.")
    build = args.build_dir.resolve()
    output = (args.output_dir or build / "package").resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = output / "ALIEN.app"
    dmg = output / "ALIEN-macos-arm64-preview.dmg"
    archive = output / "ALIEN-macos-arm64-preview.zip"
    for path in [app, dmg, archive]:
        if path.exists() and not args.replace:
            parser.error(f"Output already exists: {path}; use --replace to rebuild it.")
    binaries = {name: build / name for name in ["alien", "alien-cli", "alien-macos-launcher", "ffmpeg"]}
    for path in binaries.values():
        if not path.is_file():
            parser.error(f"Build prerequisite is missing: {path}")
    driver = root / "build-agent-deps/moltenvk-1.4.2/MoltenVK/MoltenVK/dynamic/dylib/macOS/MoltenVK_icd.json"
    if args.native_rt:
        driver = Path(subprocess.check_output([sys.executable, str(root / "tools/setup_macos_native_rt.py"),
            "--verify", "--print-driver"], text=True).strip())
    if not driver.is_file():
        parser.error(f"Vulkan driver is missing: {driver}")
    loader = build / "vcpkg_installed/arm64-macos15/lib/libvulkan.1.dylib"
    if not loader.is_file():
        parser.error(f"Vulkan loader is missing: {loader}")
    with tempfile.TemporaryDirectory(prefix="alien-package-", dir=output) as temporary:
        staging = Path(temporary)
        staged_app = staging / "ALIEN.app"
        contents = staged_app / "Contents"
        macos = contents / "MacOS"
        resources = contents / "Resources"
        frameworks = contents / "Frameworks"
        for directory in [macos, resources, frameworks]:
            directory.mkdir(parents=True)
        for source, name in [(binaries["alien"], "alien-bin"), (binaries["alien-cli"], "alien-cli"),
                (binaries["alien-macos-launcher"], "ALIEN"), (binaries["ffmpeg"], "ffmpeg")]:
            copy_macho(source, macos / name)
        if (build / "alien-metal.metallib").is_file():
            shutil.copyfile(build / "alien-metal.metallib", resources / "alien-metal.metallib")
        shutil.copytree(root / "resources", resources / "resources", ignore=shutil.ignore_patterns(".DS_Store", "*.sim", "*.sim.*"))
        (macos / "resources").symlink_to("../Resources/resources")
        copy_macho(loader.resolve(), frameworks / loader.resolve().name)
        for name in ["libvulkan.1.dylib", "libvulkan.dylib"]:
            (frameworks / name).symlink_to(loader.resolve().name)
        copy_macho(driver.parent / "libMoltenVK.dylib", frameworks / "libMoltenVK.dylib")
        manifest = json.loads(driver.read_text())
        manifest["ICD"]["library_path"] = "../../Frameworks/libMoltenVK.dylib"
        (resources / "vulkan").mkdir()
        (resources / "vulkan/MoltenVK_icd.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if args.native_rt:
            (resources / "native-ray-tracing").write_text("Experimental native Metal ray queries\n")
        licenses = resources / "licenses"
        licenses.mkdir()
        shutil.copyfile(root / "LICENSE", licenses / "ALIEN-BSD-3-Clause.txt")
        for copyright_file in sorted((build / "vcpkg_installed/arm64-macos15/share").glob("*/copyright")):
            shutil.copyfile(copyright_file, licenses / (copyright_file.parent.name + ".txt"))
        shutil.copyfile(root / "external/pcg/LICENSE.txt", licenses / "pcg.txt")
        shutil.copyfile(root / "external/imgui_impl_vulkan/LICENSE.txt", licenses / "imgui-vulkan.txt")
        moltenvk_license = driver
        while moltenvk_license.parent != moltenvk_license and not (moltenvk_license / "LICENSE").is_file():
            moltenvk_license = moltenvk_license.parent
        if not (moltenvk_license / "LICENSE").is_file():
            raise RuntimeError("MoltenVK license is missing")
        shutil.copyfile(moltenvk_license / "LICENSE", licenses / "MoltenVK.txt")
        (licenses / "ffmpeg-build-and-license.txt").write_text(subprocess.check_output([str(binaries["ffmpeg"]), "-L"], stderr=subprocess.STDOUT, text=True))
        iconset = staging / "ALIEN.iconset"
        iconset.mkdir()
        for size in [16, 32, 128, 256, 512]:
            for scale in [1, 2]:
                name = f"icon_{size}x{size}" + ("@2x" if scale == 2 else "") + ".png"
                run("sips", "-z", size * scale, size * scale, root / "resources/images/alien256.png", "--out", iconset / name,
                    stdout=subprocess.DEVNULL)
        run("iconutil", "-c", "icns", iconset, "-o", resources / "ALIEN.icns")
        info = {"CFBundleExecutable": "ALIEN", "CFBundleIdentifier": "org.alien-project.alien.macos-preview",
            "CFBundleName": "ALIEN", "CFBundleDisplayName": "ALIEN Mac Preview", "CFBundlePackageType": "APPL",
            "CFBundleVersion": "5.0.0", "CFBundleShortVersionString": "5.0.0", "CFBundleIconFile": "ALIEN.icns",
            "LSMinimumSystemVersion": "15.0", "LSApplicationCategoryType": "public.app-category.education",
            "NSHighResolutionCapable": True}
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip() != ""
        (resources / "build-manifest.json").write_text(json.dumps({"revision": revision, "dirty": dirty,
            "architecture": "arm64", "minimum_macos": "15.0", "native_ray_tracing": args.native_rt,
            "memory_guard_gib": 16, "signature": "ad-hoc preview"}, indent=2) + "\n")
        for path in sorted(frameworks.iterdir()) + sorted(macos.iterdir()):
            if path.is_file() and not path.is_symlink() and path.name != "ALIEN":
                run("codesign", "--force", "--sign", "-", path)
        run("codesign", "--force", "--sign", "-", staged_app)
        run("codesign", "--verify", "--deep", "--strict", staged_app)
        for path in [app, dmg, archive]:
            if path.exists():
                shutil.rmtree(path) if path.is_dir() else path.unlink()
        shutil.move(staged_app, app)
        shutil.rmtree(iconset)
        (staging / "ALIEN.app").symlink_to(app)
        (staging / "Applications").symlink_to("/Applications")
        run("ditto", "-c", "-k", "--keepParent", app, archive)
        # The disk image needs the real bundle rather than a link back to the build tree.
        (staging / "ALIEN.app").unlink()
        shutil.copytree(app, staging / "ALIEN.app", symlinks=True)
        run("hdiutil", "create", "-volname", "ALIEN Mac Preview", "-srcfolder", staging, "-format", "UDZO", dmg)
        run("hdiutil", "verify", dmg)
    (output / "SHA256SUMS").write_text("".join(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n" for path in [dmg, archive]))
    print(f"Created ad-hoc Apple Silicon preview: {app}\nDisk image: {dmg}\nArchive: {archive}")


if __name__ == "__main__":
    main()
