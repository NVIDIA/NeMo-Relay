# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "licensing"), *sys.path]):
    import attributions_lockfile_md
    import license_diff
    from attributions_lockfile_md import LicenseInventoryEntry


class DependencyApprovalTests(unittest.TestCase):
    def test_go_inventory_with_relative_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "checkout/go/nemo_relay/go.mod"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("module example.com/test\n\ngo 1.24\n", encoding="utf-8")
            (root / "base.json").write_text('{"go":[]}', encoding="utf-8")
            subprocess.run(
                [sys.executable, license_diff.__file__, "go", "--root", "checkout", "--base-json", "base.json"],
                cwd=root,
                check=True,
                capture_output=True,
            )

    def test_python_lock_preserves_versions_for_different_environments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "uv.lock"
            lock.write_text(
                "".join(
                    f'[[package]]\nname = "example"\nversion = "{version}"\nsource.registry = "https://pypi.org/simple"\n'
                    for version in ("1", "2")
                ),
                encoding="utf-8",
            )
            with patch.object(attributions_lockfile_md, "ROOT", root):
                packages = attributions_lockfile_md._lockfile_registry_packages()
            self.assertEqual({pkg["version"] for pkg in packages.values()}, {"1", "2"})

    def test_new_package_is_scoped_to_language(self) -> None:
        package = LicenseInventoryEntry(package="example", version="1", license="MIT")
        for language in license_diff.LANGUAGES:
            with self.subTest(language=language):
                base = {key: [package] for key in license_diff.LANGUAGES if key != language}
                diff = license_diff.compare_inventories(base, {**base, language: [package]})
                self.assertTrue(license_diff.requires_approval(diff))

    def test_only_version_changes_with_a_license_change_require_approval(self) -> None:
        original = LicenseInventoryEntry(package="example", version="1", license="MIT")
        for version, license_name, expected in [
            ("1", "Apache-2.0", False),
            ("2", "MIT License", False),
            ("2", "Apache-2.0", True),
        ]:
            with self.subTest(version=version, license_name=license_name):
                updated = LicenseInventoryEntry(package="example", version=version, license=license_name)
                diff = license_diff.compare_inventories({"go": [original]}, {"go": [updated]})
                self.assertEqual(license_diff.requires_approval(diff), expected)

    def test_retained_version_cannot_mask_a_license_change(self) -> None:
        retained = LicenseInventoryEntry(package="example", version="1", license="MIT")
        removed = LicenseInventoryEntry(package="example", version="2", license="Apache-2.0")
        added = LicenseInventoryEntry(package="example", version="3", license="MIT")
        base = {"node": [retained, removed]}
        for current in ([], [retained], [removed]):
            self.assertFalse(license_diff.requires_approval(license_diff.compare_inventories(base, {"node": current})))
        diff = license_diff.compare_inventories(base, {"node": [retained, added]})
        self.assertTrue(license_diff.requires_approval(diff))
