# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise documentation retention against complete temporary Fern layouts."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.docs import check_fern_legacy_urls

SPEC = importlib.util.spec_from_file_location(
    "sync_fern_docs_branch", Path(__file__).resolve().parents[1] / "docs" / "sync_fern_docs_branch.py"
)
assert SPEC is not None and SPEC.loader is not None
SYNC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SYNC)


class DocsRetentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.source = root / "source"
        self.target = root / "target"
        (self.source / "docs").mkdir(parents=True)
        (self.source / "fern").mkdir()
        SYNC.write_yaml(self.source / "docs" / "index.yml", {"navigation": [{"page": "Guide", "path": "guide.mdx"}]})
        (self.source / "docs" / "guide.mdx").write_text("See github.com/NVIDIA/NeMo-Relay/blob/main/README.md\n")
        SYNC.write_yaml(self.source / "fern" / "docs.yml", {"products": [{"display-name": "Relay", "slug": "/"}]})
        SYNC.sync_dev(self.source, self.target)

    def publish(self, *tags: str) -> None:
        for tag in tags:
            SYNC.release_version(self.target, tag, self.source)

    def assert_layout(self, expected: list[str], latest: str | None) -> None:
        fern = self.target / "fern"
        product = SYNC.read_yaml(fern / "docs.yml")["products"][0]
        entries = product["versions"]
        self.assertEqual([entry["slug"] for entry in entries], (["latest"] if latest else []) + ["dev", *expected])
        self.assertEqual(product["path"], f"./versions/{latest or 'dev'}.yml")
        if latest:
            self.assertEqual(entries[0]["path"], product["path"])
            self.assertEqual(entries[0]["display-name"], f"Latest ({latest})")
        self.assertEqual({path.name for path in fern.glob("pages-v*")}, {f"pages-{tag}" for tag in expected})
        self.assertEqual({path.stem for path in (fern / "versions").glob("v*.yml")}, set(expected))
        for entry in entries:
            self.assertTrue((fern / entry["path"]).is_file())
        self.assertTrue((fern / "pages-dev" / "guide.mdx").is_file())

    def test_replaces_patches_and_keeps_five_numeric_versions(self) -> None:
        self.publish("0.6.9", "0.7.4", "0.8.4", "0.9.3", "0.10.3", "0.10.4")
        self.assert_layout(["v0.10.4", "v0.9.3", "v0.8.4", "v0.7.4", "v0.6.9"], "v0.10.4")
        self.publish("0.11.0")
        self.assert_layout(["v0.11.0", "v0.10.4", "v0.9.3", "v0.8.4", "v0.7.4"], "v0.11.0")
        self.publish("0.12.0")
        self.assert_layout(["v0.12.0", "v0.11.0", "v0.10.4", "v0.9.3", "v0.8.4"], "v0.12.0")

    def test_republishing_old_tags_does_not_restore_pruned_docs_or_move_latest(self) -> None:
        self.publish("1.0.0", "0.10.4", "0.10.3", "0.9.0", "0.8.0", "0.7.0", "0.6.0", "1.0.0")
        self.assert_layout(["v1.0.0", "v0.10.4", "v0.9.0", "v0.8.0", "v0.7.0"], "v1.0.0")

    def test_prereleases_share_base_snapshot_and_preserve_stable_latest(self) -> None:
        self.publish("0.10.4", "0.11.0-beta.1", "0.11.0-rc.1")
        self.assert_layout(["v0.11.0", "v0.10.4"], "v0.10.4")
        self.publish("0.11.0")
        self.assert_layout(["v0.11.0", "v0.10.4"], "v0.11.0")

    def test_patch_prereleases_preserve_newest_stable_until_promotion(self) -> None:
        self.publish("0.7.0", "0.8.0", "0.9.0", "0.10.0", "0.11.0")
        for tag in ("0.11.1-beta.1", "0.11.1-rc.1"):
            with self.subTest(tag=tag):
                self.publish(tag)
                expected = ["v0.11.1", "v0.11.0", "v0.10.0", "v0.9.0", "v0.8.0", "v0.7.0"]
                self.assert_layout(expected, "v0.11.0")
                stable_page = self.target / "fern" / "pages-v0.11.0" / "guide.mdx"
                self.assertIn("blob/0.11.0/README.md", stable_page.read_text())
                SYNC.sync_dev(self.source, self.target)
                self.assert_layout(expected, "v0.11.0")
        self.publish("0.11.1")
        self.assert_layout(["v0.11.1", "v0.10.0", "v0.9.0", "v0.8.0", "v0.7.0"], "v0.11.1")

    def test_patch_prerelease_preserves_only_stable_snapshot(self) -> None:
        self.publish("0.10.0", "0.10.1-rc.1")
        self.assert_layout(["v0.10.1", "v0.10.0"], "v0.10.0")

    def test_prerelease_only_layout_has_no_dangling_latest(self) -> None:
        self.publish("0.10.0-beta.1", "0.10.1-rc.1")
        self.assert_layout(["v0.10.1"], None)

    def test_retired_versions_keep_redirects_after_later_publishes(self) -> None:
        archive = "/nemo/relay/dev/about-nemo-relay/retired-versions"
        archive_page = self.source / "docs/about-nemo-relay/retired-versions.mdx"
        archive_page.parent.mkdir()
        archive_page.write_text("# Retired documentation versions\n")
        SYNC.write_yaml(
            self.source / "docs/index.yml",
            {"navigation": [{"folder": "./about-nemo-relay", "slug": "about-nemo-relay"}]},
        )
        SYNC.write_yaml(self.source / "fern/retired-versions.yml", ["v0.7.3"])
        SYNC.sync_dev(self.source, self.target)
        self.publish("0.11.0", "0.11.1")
        SYNC.sync_dev(self.source, self.target)
        self.publish("0.11.2")
        config = SYNC.read_yaml(self.target / "fern/docs.yml")
        redirects = {rule["source"]: rule["destination"] for rule in config.get("redirects", [])}
        for version in ("v0.7.3", "v0.11.0", "v0.11.1"):
            with self.subTest(version=version):
                root = f"/nemo/relay/{version}"
                self.assertEqual(redirects.get(root), archive)
                self.assertEqual(redirects.get(f"{root}.md"), f"{archive}.md")
                self.assertEqual(redirects.get(f"{root}/:slug(.*[.]md)"), f"{archive}.md")
                self.assertEqual(redirects.get(f"{root}/:slug*"), archive)
                ordered_sources = list(redirects)
                self.assertLess(
                    ordered_sources.index(f"{root}/:slug(.*[.]md)"), ordered_sources.index(f"{root}/:slug*")
                )
        self.assertFalse(any(path.startswith("/nemo/relay/v0.11.2") for path in redirects))
        self.assertTrue((self.target / "fern/pages-dev/about-nemo-relay/retired-versions.mdx").is_file())

    def test_retired_fallback_does_not_shadow_a_live_version(self) -> None:
        SYNC.write_yaml(self.source / "fern/retired-versions.yml", ["v0.7.3"])
        SYNC.sync_dev(self.source, self.target)
        self.publish("0.7.3")
        config = SYNC.read_yaml(self.target / "fern/docs.yml")
        self.assertFalse(any(rule["source"].startswith("/nemo/relay/v0.7.3") for rule in config["redirects"]))
        self.assert_layout(["v0.7.3"], "v0.7.3")

    def test_retired_patch_uses_same_release_line_only_for_existing_pages(self) -> None:
        fern = self.target / "fern"
        rust = "reference/api/rust-library-reference/nemo-relay-worker/struct-runtimediagnostic"
        page = self.source / "docs" / f"{rust}.mdx"
        page.parent.mkdir(parents=True)
        page.write_text("# Runtime Diagnostic\n")
        self.publish("0.11.0", "0.11.3")

        def redirects():
            config = SYNC.read_yaml(fern / "docs.yml")
            return {rule["source"]: rule["destination"] for rule in config["redirects"]}

        old = f"/nemo/relay/v0.11.0/{rust}"
        self.assertEqual(redirects().get(old), f"/nemo/relay/v0.11.3/{rust}")
        self.assertEqual(redirects().get(f"{old}.md"), f"/nemo/relay/v0.11.3/{rust}.md")
        SYNC.sync_dev(self.source, self.target)
        self.assertEqual(redirects().get(old), f"/nemo/relay/v0.11.3/{rust}")
        page.unlink()
        self.publish("0.11.4", "0.12.0")
        self.assertNotIn(old, redirects())
        self.assertNotIn(f"{old}.md", redirects())
        self.assertIn("/nemo/relay/v0.11.0/:slug*", redirects())

    def test_moved_pages_have_html_and_markdown_redirects(self) -> None:
        config = SYNC.read_yaml(Path(__file__).resolve().parents[2] / "fern/docs.yml")
        redirects = {rule["source"]: rule["destination"] for rule in config["redirects"]}
        old_switchyard = "/nemo/relay/configure-plugins/switchyard/about"
        rust = "/nemo/relay/dev/reference/api/rust-library-reference"
        old_protocol = f"{rust}/nemo-relay-worker-proto/v1"
        old_item = f"{old_protocol}/struct-llmsanitizerequestcontext"
        for old, new in (
            (old_switchyard, "/nemo/relay/dev/configure-plugins/switchyard"),
            (old_item, f"{rust}/nemo-relay-worker/struct-llmsanitizerequestcontext"),
        ):
            with self.subTest(old=old):
                self.assertEqual(redirects.get(old), new)
                self.assertEqual(redirects.get(f"{old}.md"), f"{new}.md")
        self.assertLess(list(redirects).index(old_item), list(redirects).index(f"{old_protocol}/:slug*"))

    def test_agent_index_updates_without_replacing_release_snapshots(self) -> None:
        """Publish agent assets alongside the shared config, independently of snapshots."""
        self.publish("0.10.4")
        config = SYNC.read_yaml(self.source / "fern" / "docs.yml")
        config["agents"] = {"llms-txt": "./llms.txt", "page-directive": "Preserve the selected version."}
        SYNC.write_yaml(self.source / "fern" / "docs.yml", config)
        source_index = self.source / "fern" / "llms.txt"
        snapshot = self.target / "fern" / "pages-v0.10.4" / "guide.mdx"
        snapshot_before = snapshot.read_bytes()

        for content in ("# Relay\n\nFirst index.\n", "# Relay\n\nUpdated index.\n"):
            source_index.write_text(content)
            SYNC.sync_dev(self.source, self.target)
            published = SYNC.read_yaml(self.target / "fern" / "docs.yml")
            self.assertEqual(published["agents"], config["agents"])
            self.assertEqual((self.target / "fern" / published["agents"]["llms-txt"]).read_text(), content)
            self.assertEqual(snapshot.read_bytes(), snapshot_before)
            self.assert_layout(["v0.10.4"], "v0.10.4")

    def test_repository_redirects_survive_release_retention_and_dev_sync(self) -> None:
        """Keep legacy redirects usable after their original snapshots expire."""
        # Define targets independently of redirects so destination typos fail.
        routes = [
            "guide",
            "about-nemo-relay/retired-versions",
            "configure-plugins/switchyard",
            "configure-plugins/observability/opentelemetry",
            "reference/api/rust-library-reference/nemo-relay-worker/struct-runtimediagnostic",
            "reference/api/rust-library-reference/nemo-relay-worker/struct-llmsanitizerequestcontext",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1/struct-popscoperequest",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1/struct-createscopestackresponse",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1/struct-cancelinvocationrequest",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1/struct-getruntimediagnosticsrequest",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1/struct-registerrequest",
            "reference/api/rust-library-reference/nemo-relay-worker-proto/nvidia_worker_v1",
            "reference/api/rust-library-reference/nemo-relay-worker-proto",
            "nemo-relay-cli/about",
            "about-nemo-relay/migration-guides",
            "about-nemo-relay/support-matrix",
            "configure-plugins/observability/atof/spec",
            "operate-and-troubleshoot/operational-logging",
            "operate-and-troubleshoot/diagnostics",
            "operate-and-troubleshoot/diagnostics/cli",
            "operate-and-troubleshoot/troubleshooting",
            "operate-and-troubleshoot/troubleshooting/trace-incident-runbook",
            "instrument-applications/middleware",
            "instrument-applications/middleware/sanitize-events",
            "instrument-applications/middleware/tool-execution-intercepts",
            "instrument-applications/middleware/llm-request-intercepts",
            "instrument-applications/performance",
            "reference/api",
            "build-plugins/about",
            "build-plugins/native/about",
            "build-plugins/native/build-and-package",
            "build-plugins/workers/about",
            "build-plugins/workers/python",
            "build-plugins/workers/rust",
            "build-plugins/workers/grpc-v1-protocol",
            *(
                f"reference/api/python-library-reference/nemo-relay/{module}"
                for module in (
                    "pii-redaction",
                    "adaptive",
                    "codecs",
                    "guardrails",
                    "integrations",
                    "integrations/langchain/callbacks",
                    "intercepts",
                    "llm",
                    "model-pricing",
                    "observability",
                    "plugin",
                    "scope-local",
                    "scope",
                    "subscribers",
                    "tools",
                    "typed",
                    "utils",
                )
            ),
            "reference/api/rust-library-reference/nemo-relay/codec/model-pricing",
            "reference/api/rust-library-reference/nemo-relay/codec/model-pricing/enum-cachereadaccounting",
            "reference/api/rust-library-reference/nemo-relay/plugins/model-pricing",
            "reference/api/rust-library-reference/nemo-relay/plugins/model-pricing/constant-pricing-plugin-kind",
        ]
        navigation = []
        for route in routes:
            page = self.source / "docs" / f"{route}.mdx"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(f"# {route}\n")
            navigation.append({"page": route, "slug": route, "path": f"./{route}.mdx"})
        SYNC.write_yaml(self.source / "docs" / "index.yml", {"navigation": navigation})
        config = SYNC.read_yaml(Path(__file__).resolve().parents[2] / "fern" / "docs.yml")
        config["redirects"].extend(
            [
                {"source": "/legacy/latest", "destination": "/nemo/relay/latest/guide"},
                {"source": "/legacy/stable", "destination": "/nemo/relay/v0.12.0/guide"},
            ]
        )
        SYNC.write_yaml(self.source / "fern" / "docs.yml", config)
        SYNC.sync_dev(self.source, self.target)
        self.publish("0.5.0", "0.6.0", "0.7.3", "0.8.0", "0.9.0", "0.10.0", "0.11.0", "0.11.3", "0.12.0")
        for sync_dev in (False, True):
            if sync_dev:
                SYNC.sync_dev(self.source, self.target)
            self.assert_layout(["v0.12.0", "v0.11.3", "v0.10.0", "v0.9.0", "v0.8.0"], "v0.12.0")
            docs = SYNC.read_yaml(self.target / "fern" / "docs.yml")
            self.assertEqual(docs["redirects"][: len(config["redirects"])], config["redirects"])
            entries = {entry["slug"]: entry for entry in docs["products"][0]["versions"]}
            self.assert_redirect_destinations(docs, entries, sync_dev)

    def assert_redirect_destinations(self, docs, entries, sync_dev):
        for redirect in docs["redirects"]:
            destination = redirect["destination"].removeprefix("/nemo/relay/").removesuffix(".md")
            version, _, route = destination.partition("/")
            if SYNC.SNAPSHOT_RE.fullmatch(version) or version in {"dev", "latest"}:
                with self.subTest(sync_dev=sync_dev, source=redirect["source"]):
                    self.assertIn(version, entries, redirect["destination"])
                    if ":slug*" in route:
                        example = self._redirect_wildcard_example(route)
                        route = route.replace(":slug*", example)
                    nav_path = self.target / "fern" / entries[version]["path"]
                    pages = {page["slug"]: page["path"] for page in SYNC.read_yaml(nav_path)["navigation"]}
                    self.assertIn(route, pages, redirect["destination"])
                    page_path = (nav_path.parent / pages[route]).resolve()
                    snapshot = nav_path.stem
                    self.assertTrue(page_path.is_relative_to((self.target / "fern" / f"pages-{snapshot}").resolve()))
                    self.assertTrue(page_path.is_file(), redirect["destination"])

    @staticmethod
    def _redirect_wildcard_example(route):
        for pattern, example in (
            ("/diagnostics/", "cli"),
            ("/troubleshooting/", "trace-incident-runbook"),
            ("python-library-reference", "langchain/callbacks"),
            ("/codec/", "enum-cachereadaccounting"),
        ):
            if pattern in route:
                return example
        return "constant-pricing-plugin-kind"

    def test_dev_sync_prunes_existing_layout_and_orphaned_snapshots(self) -> None:
        # Assemble the legacy layout, which retained every patch and minor.
        fern = self.target / "fern"
        docs = SYNC.read_yaml(fern / "docs.yml")
        entries = docs["products"][0]["versions"]
        for tag in ["v0.6.0", "v0.7.0", "v0.8.0", "v0.9.0", "v0.10.3", "v0.10.4", "v0.11.0"]:
            (fern / f"pages-{tag}").mkdir()
            SYNC.write_yaml(fern / "versions" / f"{tag}.yml", {"navigation": []})
            entries.append({"slug": tag, "path": f"./versions/{tag}.yml", "availability": "stable"})
        (fern / "pages-v0.1.0").mkdir()
        SYNC.write_yaml(fern / "versions" / "v0.2.0.yml", {"navigation": []})
        SYNC.write_yaml(fern / "docs.yml", docs)
        SYNC.sync_dev(self.source, self.target)
        self.assert_layout(["v0.11.0", "v0.10.4", "v0.9.0", "v0.8.0", "v0.7.0"], "v0.11.0")
        before = (fern / "docs.yml").read_bytes()
        SYNC.sync_dev(self.source, self.target)
        self.assertEqual((fern / "docs.yml").read_bytes(), before)


class LegacyPreviewTests(unittest.TestCase):
    def test_preview_check_rejects_a_markdown_soft_404(self) -> None:
        site = "https://preview.example/nemo/relay"
        with (
            patch.object(check_fern_legacy_urls, "LEGACY_URLS", (("old", "new"),)),
            patch.object(check_fern_legacy_urls, "urlopen") as urlopen,
        ):
            response = urlopen.return_value.__enter__.return_value
            response.status = 200
            response.geturl.side_effect = [f"{site}/new", f"{site}/new.md"]
            response.read.return_value = b"# Page Not Found\n\nThis page does not exist."
            self.assertEqual(
                check_fern_legacy_urls.check_legacy_urls(site),
                [f"{site}/old.md: {site}/new.md did not return a Markdown documentation page"],
            )


if __name__ == "__main__":
    unittest.main()
