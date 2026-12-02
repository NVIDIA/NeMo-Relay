#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package the NeMo Relay Node.js binding as a metapackage and native package."""

from __future__ import annotations

import argparse
import io
import json
import os
import posixpath
import re
import shutil
import subprocess
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAME = "nemo-relay-node"


@dataclass(frozen=True)
class Platform:
    """Describe one supported Node.js native package."""

    key: str
    package_suffix: str
    npm_os: str
    npm_cpu: str
    binary: str
    libc: str | None = None

    @property
    def package_name(self) -> str:
        """Return the public npm package name."""
        return f"{PACKAGE_NAME}-{self.package_suffix}"


PLATFORMS = {
    platform.key: platform
    for platform in (
        Platform("linux-amd64", "linux-x64-gnu", "linux", "x64", "nemo-relay.linux-x64-gnu.node", "glibc"),
        Platform("linux-arm64", "linux-arm64-gnu", "linux", "arm64", "nemo-relay.linux-arm64-gnu.node", "glibc"),
        Platform("linux-musl-amd64", "linux-x64-musl", "linux", "x64", "nemo-relay.linux-x64-musl.node", "musl"),
        Platform("linux-musl-arm64", "linux-arm64-musl", "linux", "arm64", "nemo-relay.linux-arm64-musl.node", "musl"),
        Platform("macos-arm64", "darwin-arm64", "darwin", "arm64", "nemo-relay.darwin-arm64.node"),
        Platform("windows-amd64", "win32-x64-msvc", "win32", "x64", "nemo-relay.win32-x64-msvc.node"),
        Platform("windows-arm64", "win32-arm64-msvc", "win32", "arm64", "nemo-relay.win32-arm64-msvc.node"),
    )
}


def add_tar_bytes(archive: tarfile.TarFile, path: str, content: bytes, mode: int = 0o644) -> None:
    """Add one regular file to an npm tarball."""
    info = tarfile.TarInfo(path)
    info.size = len(content)
    info.mode = mode
    archive.addfile(info, io.BytesIO(content))


def repository_metadata(source: dict[str, object]) -> dict[str, object]:
    """Return metadata shared by the metapackage and native packages."""
    fields = ("description", "keywords", "homepage", "bugs", "repository", "author", "engines", "license")
    return {field: source[field] for field in fields if field in source}


def metapackage_files(node_dir: Path, manifest: dict[str, object]) -> list[str]:
    """Return public entry points, declarations, and private runtime dependencies."""
    files = {
        str(manifest["main"]),
        str(manifest["types"]),
        "README.md",
        "binding.js",
        "binding.d.ts",
        "dist/codecs.js",
        "dist/codecs.d.ts",
        "dist/diagnostics_query_contract.js",
        "dist/native_load.js",
    }
    exports = manifest.get("exports")
    if not isinstance(exports, dict):
        raise ValueError("Node package manifest is missing exports")
    for entry in exports.values():
        if not isinstance(entry, dict):
            raise ValueError("Node package export must contain types and default paths")
        files.update(str(path).removeprefix("./") for path in entry.values())
    types_versions = manifest.get("typesVersions")
    if not isinstance(types_versions, dict):
        raise ValueError("Node package manifest is missing typesVersions")
    for selector in types_versions.values():
        if not isinstance(selector, dict):
            raise ValueError("Node package typesVersions selector must map subpaths to declaration paths")
        for paths in selector.values():
            if not isinstance(paths, list):
                raise ValueError("Node package typesVersions subpath must list declaration paths")
            files.update(str(path) for path in paths)
    source_maps = [f"{path}.map" for path in files if path.endswith(".js") and path.startswith("dist/")]
    files.update(source_maps)
    source_root = (node_dir / "ts").resolve()
    for source_map in source_maps:
        sources: list[str] = json.loads((node_dir / source_map).read_bytes())["sources"]
        for source in sources:
            package_path = posixpath.normpath(posixpath.join(posixpath.dirname(source_map), source))
            source_path = (node_dir / package_path).resolve()
            if not package_path.startswith("ts/") or not source_path.is_relative_to(source_root):
                raise ValueError(f"Node source map {source_map} lists source outside ts/: {source}")
            files.add(package_path)
    return sorted(files)


def validate_glibc_imports(binary: Path, maximum: str) -> None:
    """Reject GNU add-ons whose dynamic imports exceed the glibc baseline."""
    readelf = shutil.which("readelf") or shutil.which("llvm-readelf") or shutil.which("greadelf")
    if readelf is None:
        raise ValueError("GNU Node package validation requires readelf (GNU binutils or LLVM)")
    if not re.fullmatch(r"[0-9]+\.[0-9]+", maximum):
        raise ValueError(f"Invalid glibc baseline: {maximum}")
    limit = (*map(int, maximum.split(".")), 0)
    result = subprocess.run(
        [readelf, "--dyn-syms", "--wide", str(binary.resolve())],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or result.stderr or "Symbol table '.dynsym'" not in result.stdout:
        raise ValueError(f"Could not inspect dynamic imports in {binary}: {result.stderr.strip() or 'missing .dynsym'}")

    incompatible = set()
    for symbol in re.findall(r"^[ \t]*\d+:[^\n]*[ \t]UND[ \t]+(\S+)", result.stdout, re.MULTILINE):
        name, _, version = symbol.partition("@")
        # A newer C library header can introduce these imports without a version tag.
        if name.startswith("__isoc23_"):
            incompatible.add(symbol)
        if version.startswith("GLIBC_"):
            match = re.fullmatch(r"GLIBC_([0-9]+)\.([0-9]+)(?:\.([0-9]+))?", version)
            if match is None or tuple(int(part or "0") for part in match.groups()) > limit:
                incompatible.add(symbol)

    if incompatible:
        symbols = ", ".join(sorted(incompatible))
        raise ValueError(f"{binary} exceeds the glibc {maximum} baseline: {symbols}")


def build_native_package(
    node_dir: Path, platform: Platform, version: str, output: Path, *, max_glibc_version: str | None = None
) -> Path:
    """Build one OS- and CPU-constrained native npm package."""
    source_manifest = json.loads((node_dir / "package.json").read_text())
    manifest = {
        "name": platform.package_name,
        "version": version,
        **repository_metadata(source_manifest),
        "main": platform.binary,
        "files": [platform.binary],
        "os": [platform.npm_os],
        "cpu": [platform.npm_cpu],
    }
    if platform.libc is not None:
        manifest["libc"] = [platform.libc]
    binary = node_dir / platform.binary
    if not binary.is_file():
        raise FileNotFoundError(f"Node native binary does not exist: {binary}")
    if platform.libc == "glibc" and max_glibc_version is not None:
        validate_glibc_imports(binary, max_glibc_version)
    artifact_suffix = f"{platform.npm_os}-{platform.npm_cpu}"
    if platform.libc == "musl":
        artifact_suffix += "-musl"
    destination = output / f"nemo-relay-node-npm-{artifact_suffix}-{version}.tgz"
    with tarfile.open(destination, "w:gz") as archive:
        add_tar_bytes(archive, "package/package.json", json.dumps(manifest, indent=2).encode() + b"\n")
        add_tar_bytes(archive, f"package/{platform.binary}", binary.read_bytes(), mode=0o755)
        add_tar_bytes(archive, "package/LICENSE", (ROOT / "LICENSE").read_bytes())
    return destination


def metapackage_members(node_dir: Path, version: str) -> list[tuple[str, bytes]]:
    source_manifest = json.loads((node_dir / "package.json").read_text())
    files = metapackage_files(node_dir, source_manifest)
    manifest = {
        "name": PACKAGE_NAME,
        "version": version,
        **repository_metadata(source_manifest),
        "main": source_manifest["main"],
        "types": source_manifest["types"],
        "exports": source_manifest["exports"],
        "typesVersions": source_manifest["typesVersions"],
        "files": files,
        "optionalDependencies": {platform.package_name: version for platform in PLATFORMS.values()},
    }
    return [
        ("package/package.json", json.dumps(manifest, indent=2).encode() + b"\n"),
        *((f"package/{filename}", (node_dir / filename).read_bytes()) for filename in files),
        ("package/LICENSE", (ROOT / "LICENSE").read_bytes()),
    ]


def build_metapackage(members: Sequence[tuple[str, bytes]], version: str, output: Path) -> Path:
    """Build the portable Node.js metapackage."""
    destination = output / f"nemo-relay-node-npm-{version}.tgz"
    with tarfile.open(destination, "w:gz") as archive:
        for name, content in members:
            add_tar_bytes(archive, name, content)
    return destination


def parse_args() -> argparse.Namespace:
    """Parse Node package assembly arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-dir", type=Path, default=ROOT / "crates" / "node")
    parser.add_argument("--platform", choices=sorted(PLATFORMS))
    parser.add_argument("--version")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-glibc-version", help="Validate GNU package imports against this glibc baseline")
    parser.add_argument("--metapackage", action="store_true")
    parser.add_argument("--print-platforms", action="store_true")
    args = parser.parse_args()
    if not args.print_platforms and (args.platform is None or args.version is None or args.output_dir is None):
        parser.error("--platform, --version, and --output-dir are required when packaging")
    return args


def main() -> None:
    """Build the requested native package and optional metapackage."""
    args = parse_args()
    if args.print_platforms:
        for platform in PLATFORMS.values():
            print(f"{platform.key}\t{platform.package_name}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metapackage = metapackage_members(args.node_dir, args.version) if args.metapackage else None
    artifacts = [
        build_native_package(
            args.node_dir,
            PLATFORMS[args.platform],
            args.version,
            args.output_dir,
            max_glibc_version=args.max_glibc_version,
        ),
    ]
    if metapackage is not None:
        artifacts.append(build_metapackage(metapackage, args.version, args.output_dir))
    for artifact in artifacts:
        print(artifact)


if __name__ == "__main__":
    main()
