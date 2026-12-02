# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for split Node.js package assembly."""

import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from typing import IO
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("package_node_bin", ROOT / "scripts" / "package-node-bin.py")
assert SPEC is not None and SPEC.loader is not None
PACKAGE_NODE_BIN = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PACKAGE_NODE_BIN
SPEC.loader.exec_module(PACKAGE_NODE_BIN)


def required_member(archive: tarfile.TarFile, name: str) -> IO[bytes]:
    """Return a required regular file from a tar archive."""
    member = archive.extractfile(name)
    if member is None:
        raise AssertionError(f"archive is missing {name}")
    return member


class PackageNodeBinTests(unittest.TestCase):
    """Verify Node metapackage and native package assembly."""

    def test_print_platforms_lists_platform_keys_and_package_names(self) -> None:
        """The platform listing is suitable for package publication checks."""
        output = io.StringIO()
        with patch.object(sys, "argv", ["package-node-bin.py", "--print-platforms"]):
            with redirect_stdout(output):
                PACKAGE_NODE_BIN.main()

        self.assertEqual(
            output.getvalue().splitlines(),
            [f"{platform.key}\t{platform.package_name}" for platform in PACKAGE_NODE_BIN.PLATFORMS.values()],
        )

    def test_metapackage_files_require_types_versions(self) -> None:
        manifest = {
            "main": "dist/index.js",
            "types": "dist/index.d.ts",
            "exports": {".": {"types": "./dist/index.d.ts", "default": "./dist/index.js"}},
        }
        with self.assertRaisesRegex(ValueError, "typesVersions"):
            PACKAGE_NODE_BIN.metapackage_files(ROOT / "crates" / "node", manifest)

    def test_metapackage_files_reject_map_sources_outside_ts(self) -> None:
        manifest = {
            "main": "dist/index.js",
            "types": "dist/index.d.ts",
            "exports": {".": {"types": "./dist/index.d.ts", "default": "./dist/index.js"}},
            "typesVersions": {"*": {}},
        }
        for source in ("../../outside.ts", "/outside.ts", "../dist/index.js", "../ts/linked.ts"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as temporary:
                node_dir = Path(temporary)
                (node_dir / "dist").mkdir()
                (node_dir / "ts").mkdir()
                (node_dir / "ts/linked.ts").symlink_to(node_dir / "outside.ts")
                for module in ("index", "codecs", "diagnostics_query_contract", "native_load"):
                    (node_dir / f"dist/{module}.js.map").write_text(json.dumps({"version": 3, "sources": [source]}))
                with self.assertRaisesRegex(ValueError, "outside ts/"):
                    PACKAGE_NODE_BIN.metapackage_files(node_dir, manifest)

    def test_builds_metapackage_and_linux_native_package(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            node_dir = output / "node"
            node_dir.mkdir()
            source_manifest = {
                "name": "nemo-relay-node",
                "version": "0.7.0",
                "description": "Node bindings.",
                "main": "dist/index.js",
                "types": "dist/index.d.ts",
                "exports": {
                    ".": {"types": "./dist/index.d.ts", "default": "./dist/index.js"},
                    "./typed": {"types": "./dist/typed.d.ts", "default": "./dist/typed.js"},
                    "./diagnostics": {"types": "./dist/diagnostics.d.ts", "default": "./dist/diagnostics.js"},
                },
                "typesVersions": {
                    "*": {"typed": ["dist/typed.d.ts"], "diagnostics": ["dist/diagnostics.d.ts"]},
                },
                "engines": {"node": ">=24.0.0"},
                "license": "Apache-2.0",
            }
            (node_dir / "package.json").write_text(json.dumps(source_manifest))
            (node_dir / "dist").mkdir()
            (node_dir / "ts").mkdir()
            for filename in (
                "binding.js",
                "binding.d.ts",
                "dist/index.js",
                "dist/index.d.ts",
                "dist/codecs.js",
                "dist/codecs.d.ts",
                "dist/typed.js",
                "dist/typed.d.ts",
                "dist/diagnostics.js",
                "dist/diagnostics.d.ts",
                "dist/diagnostics_query_contract.js",
                "dist/native_load.js",
                "README.md",
            ):
                (node_dir / filename).write_text(filename)
            modules = ("index", "codecs", "typed", "diagnostics", "diagnostics_query_contract", "native_load")
            for module in modules:
                (node_dir / f"ts/{module}.ts").write_text(f"ts/{module}.ts")
                source_map = {"version": 3, "sources": [f"../ts/{module}.ts"]}
                (node_dir / f"dist/{module}.js.map").write_text(json.dumps(source_map))
            binary_name = "nemo-relay.linux-x64-gnu.node"
            (node_dir / binary_name).write_bytes(b"native")

            platform = PACKAGE_NODE_BIN.PLATFORMS["linux-amd64"]
            symbols = """Symbol table '.dynsym' contains 4 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND
     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND memcpy@GLIBC_2.17 (2)
     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND napi_get_version
     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT   14 example@@GLIBC_2.38
"""
            with (
                patch.object(PACKAGE_NODE_BIN.shutil, "which", return_value="readelf"),
                patch.object(PACKAGE_NODE_BIN.subprocess, "run", return_value=CompletedProcess([], 0, symbols, "")),
            ):
                native = PACKAGE_NODE_BIN.build_native_package(
                    node_dir, platform, "0.7.0-rc.1", output, max_glibc_version="2.17"
                )
            metapackage = PACKAGE_NODE_BIN.build_metapackage(
                PACKAGE_NODE_BIN.metapackage_members(node_dir, "0.7.0-rc.1"), "0.7.0-rc.1", output
            )

            self.assertEqual(native.name, "nemo-relay-node-npm-linux-x64-0.7.0-rc.1.tgz")
            with tarfile.open(native) as archive:
                manifest = json.load(required_member(archive, "package/package.json"))
                self.assertEqual(manifest["name"], "nemo-relay-node-linux-x64-gnu")
                self.assertEqual(manifest["os"], ["linux"])
                self.assertEqual(manifest["cpu"], ["x64"])
                self.assertEqual(manifest["libc"], ["glibc"])
                self.assertEqual(manifest["main"], binary_name)
                self.assertEqual(required_member(archive, f"package/{binary_name}").read(), b"native")
                self.assertNotIn("package/dist/index.js", archive.getnames())

            self.assertEqual(metapackage.name, "nemo-relay-node-npm-0.7.0-rc.1.tgz")
            with tarfile.open(metapackage) as archive:
                manifest = json.load(required_member(archive, "package/package.json"))
                self.assertEqual(
                    manifest["optionalDependencies"]["nemo-relay-node-linux-x64-gnu"],
                    "0.7.0-rc.1",
                )
                self.assertEqual(manifest["typesVersions"], source_manifest["typesVersions"])
                names = archive.getnames()
                self.assertIn("package/binding.js", names)
                self.assertIn("package/dist/typed.d.ts", names)
                self.assertIn("package/binding.d.ts", names)
                self.assertIn("package/dist/index.js", names)
                self.assertIn("package/dist/index.js.map", names)
                self.assertIn("package/dist/codecs.js", names)
                self.assertIn("package/dist/codecs.js.map", names)
                self.assertIn("package/dist/codecs.d.ts", names)
                self.assertIn("package/dist/diagnostics.js", names)
                self.assertNotIn("package/index.js", names)
                self.assertEqual(
                    required_member(archive, "package/dist/diagnostics_query_contract.js").read(),
                    b"dist/diagnostics_query_contract.js",
                )
                self.assertIn("dist/diagnostics_query_contract.js.map", manifest["files"])
                self.assertNotIn("./dist/diagnostics_query_contract.js", manifest["exports"])
                self.assertIn("package/dist/native_load.js", names)
                self.assertIn("package/dist/native_load.js.map", names)
                self.assertNotIn("./dist/native_load.js", manifest["exports"])
                self.assertEqual(
                    sorted(name for name in names if name.startswith("package/ts/")),
                    sorted(f"package/ts/{module}.ts" for module in modules),
                )
                self.assertEqual(required_member(archive, "package/ts/typed.ts").read(), b"ts/typed.ts")
                self.assertFalse(any(name.endswith(".node") for name in archive.getnames()))

            development = PACKAGE_NODE_BIN.build_metapackage(
                PACKAGE_NODE_BIN.metapackage_members(node_dir, "0.7.0+deadbeef"), "0.7.0+deadbeef", output
            )
            with tarfile.open(development) as archive:
                manifest = json.load(required_member(archive, "package/package.json"))
                self.assertEqual(manifest["version"], "0.7.0+deadbeef")
                self.assertTrue(
                    all(version == "0.7.0+deadbeef" for version in manifest["optionalDependencies"].values())
                )

            (node_dir / "ts/typed.ts").unlink()
            for archive_path in (native, metapackage):
                archive_path.write_bytes(archive_path.name.encode())
            argv = [
                "package-node-bin.py",
                "--node-dir",
                str(node_dir),
                "--platform",
                "linux-amd64",
                "--version",
                "0.7.0-rc.1",
                "--output-dir",
                str(output),
                "--metapackage",
            ]
            with patch.object(sys, "argv", argv), self.assertRaises(FileNotFoundError):
                PACKAGE_NODE_BIN.main()
            self.assertEqual(native.read_bytes(), native.name.encode())
            self.assertEqual(metapackage.read_bytes(), metapackage.name.encode())

    def test_rejects_incompatible_gnu_addon_before_packing(self) -> None:
        symbols = """Symbol table '.dynsym' contains 4 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND
     1: 0000000000000000     0 NOTYPE  GLOBAL DEFAULT  UND __isoc23_strtol
     2: 0000000000000000     0 NOTYPE  GLOBAL DEFAULT  UND __isoc23_sscanf
     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND getrandom@GLIBC_2.25 (2)
"""
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(PACKAGE_NODE_BIN.shutil, "which", return_value="readelf"),
            patch.object(PACKAGE_NODE_BIN.subprocess, "run", return_value=CompletedProcess([], 0, symbols, "")),
        ):
            output = Path(temporary)
            platform = PACKAGE_NODE_BIN.PLATFORMS["linux-arm64"]
            (output / "package.json").write_text("{}")
            (output / platform.binary).write_bytes(b"native")
            with self.assertRaisesRegex(
                ValueError, r"glibc 2\.17 baseline: __isoc23_sscanf, __isoc23_strtol, getrandom@GLIBC_2\.25"
            ):
                PACKAGE_NODE_BIN.build_native_package(output, platform, "1.0.0", output, max_glibc_version="2.17")
            self.assertEqual(list(output.glob("*.tgz")), [])


if __name__ == "__main__":
    unittest.main()
