# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke-test legacy Relay URLs on a published Fern preview."""

import argparse
from urllib.error import URLError
from urllib.request import urlopen

ARCHIVE = "dev/about-nemo-relay/retired-versions"
RUST = "dev/reference/api/rust-library-reference"
LEGACY_URLS = (
    ("configure-plugins/switchyard/about", "dev/configure-plugins/switchyard"),
    (
        f"{RUST}/nemo-relay-worker-proto/v1/struct-llmsanitizerequestcontext",
        f"{RUST}/nemo-relay-worker/struct-llmsanitizerequestcontext",
    ),
    (
        f"{RUST}/nemo-relay-worker-proto/v1/relay_host_runtime_server/trait-relayhostruntime",
        f"{RUST}/nemo-relay-worker-proto/nvidia_worker_v1",
    ),
    ("v0.7.3/reference/api/rust-library-reference/nemo-relay", ARCHIVE),
)


def check_legacy_urls(site: str) -> list[str]:
    errors = []
    for source, destination in LEGACY_URLS:
        for suffix in ("", ".md"):
            old = f"{site}/{source}{suffix}"
            expected = f"{site}/{destination}{suffix}"
            try:
                with urlopen(old, timeout=15) as response:
                    actual = response.geturl()
                    if response.status != 200 or actual != expected:
                        errors.append(f"{old}: got HTTP {response.status} at {actual}, expected 200 at {expected}")
                    elif suffix:
                        text = response.read().decode("utf-8", errors="replace")
                        heading = next((line for line in text.splitlines() if line.startswith("# ")), "")
                        if not heading or heading == "# Page Not Found":
                            errors.append(f"{old}: {actual} did not return a Markdown documentation page")
            except URLError as exc:
                errors.append(f"{old}: {exc}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="Fern preview base ending in /nemo/relay")
    errors = check_legacy_urls(parser.parse_args().site.rstrip("/"))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(LEGACY_URLS) * 2} legacy HTML and Markdown URLs")


if __name__ == "__main__":
    main()
