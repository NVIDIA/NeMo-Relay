# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Update current first-party Relay compatibility ranges during a version bump."""

import argparse
from pathlib import Path

# Keep historical guides, published external plugin claims, and frozen ABI
# fixtures outside the source-release surfaces owned by this automation.
SURFACES = (
    ".agents/skills/maintain-dynamic-plugins/SKILL.md",
    "crates/*/README.md",
    "crates/plugin-host/src/dynamic.rs",
    "crates/plugin-host/tests/**/*.rs",
    "crates/cli/tests/**/*.rs",
    "crates/ffi/tests/**/*.rs",
    "crates/node/tests/dynamic_plugin_tests.mjs",
    "docs/build-plugins/**/*.mdx",
    "docs/build-plugins/_code/**/relay-plugin.toml",
    "examples/*/README.md",
    "examples/*/relay-plugin.toml",
    "examples/*/tests/*.rs",
    "examples/*/tests/*.py",
    "go/nemo_relay/plugin_activation_test.go",
    "python/plugin/README.md",
    "python/tests/test_dynamic_plugin_host.py",
    "scripts/native_plugin_benchmark/run.py",
)


def release_range(version: str) -> str:
    """Build metadata does not affect SemVer compatibility."""
    version = version.partition("+")[0]
    major = int(version.partition(".")[0])
    return f">={version},<{major + 1}.0"


def update_ranges(root: Path, previous_version: str, version: str) -> list[Path]:
    """Move the previous release range without rewriting other version policies."""
    previous = release_range(previous_version)
    target = release_range(version)
    paths = sorted({path for pattern in SURFACES for path in root.glob(pattern)})
    changed = []
    found = False
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_text()
        found |= previous in text or target in text
        updated = text.replace(previous, target)
        if updated != text:
            path.write_text(updated)
            changed.append(path)
    if not found:
        raise ValueError(f"No current Relay compatibility ranges found for {previous} or {target}")
    return changed


def main() -> None:
    """Run through just set-version after validating the target Cargo version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_version")
    parser.add_argument("version")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    changed = update_ranges(root, args.previous_version, args.version)
    print(f"Relay compatibility range {release_range(args.version)}: updated {len(changed)} files")


if __name__ == "__main__":
    main()
