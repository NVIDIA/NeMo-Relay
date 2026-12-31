# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Rust reference generation and indexing."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "docs"), *sys.path]):
    REFERENCE = importlib.import_module("generate_rust_library_reference")


class RustReferenceTests(unittest.TestCase):
    def test_external_trait_links_use_canonical_pages_and_preserve_fragments(self) -> None:
        cases = (
            (
                "https://doc.rust-lang.org/1.100.0/core/ops/drop/trait.Drop.html?search=Drop#method.pin_drop",
                "https://doc.rust-lang.org/1.100.0/core/ops/trait.Drop.html?search=Drop#method.pin_drop",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/ops/arith/trait.Sub.html#tymethod.sub",
                "https://doc.rust-lang.org/1.100.0/core/ops/trait.Sub.html#tymethod.sub",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/ops/bit/trait.BitAnd.html#associatedtype.Output",
                "https://doc.rust-lang.org/1.100.0/core/ops/trait.BitAnd.html#associatedtype.Output",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/ops/deref/trait.Deref.html#tymethod.deref",
                "https://doc.rust-lang.org/1.100.0/core/ops/trait.Deref.html#tymethod.deref",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/ops/index/trait.IndexMut.html#tymethod.index_mut",
                "https://doc.rust-lang.org/1.100.0/core/ops/trait.IndexMut.html#tymethod.index_mut",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/iter/traits/collect/trait.IntoIterator.html#associatedtype.Item",
                "https://doc.rust-lang.org/1.100.0/core/iter/trait.IntoIterator.html#associatedtype.Item",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/future/future/trait.Future.html#associatedtype.Output",
                "https://doc.rust-lang.org/1.100.0/core/future/trait.Future.html#associatedtype.Output",
            ),
            (
                "https://doc.rust-lang.org/1.100.0/core/str/traits/trait.FromStr.html#associatedtype.Err",
                "https://doc.rust-lang.org/1.100.0/core/str/trait.FromStr.html#associatedtype.Err",
            ),
            (
                "https://docs.rs/prost/0.14.3/prost/message/trait.Message.html#method.decode",
                "https://docs.rs/prost/0.14.3/prost/trait.Message.html#method.decode",
            ),
            (
                "https://docs.rs/prost/0.14.3/prost/name/trait.Name.html#method.type_url",
                "https://docs.rs/prost/0.14.3/prost/trait.Name.html#method.type_url",
            ),
            (
                "https://doc.rust-lang.org/std/io/struct.Error.html",
                "https://doc.rust-lang.org/std/io/struct.Error.html",
            ),
            (
                "https://docs.rs/prost/0.14.3/prost/trait.Message.html#method.decode",
                "https://docs.rs/prost/0.14.3/prost/trait.Message.html#method.decode",
            ),
            (
                "https://example.test/prost/0.14.3/prost/message/trait.Message.html#method.decode",
                "https://example.test/prost/0.14.3/prost/message/trait.Message.html#method.decode",
            ),
        )
        for source_url, expected_url in cases:
            with self.subTest(source_url=source_url), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "index.html"
                source.write_text(
                    f'<main id="main-content"><p><a href="{source_url}">Target</a></p></main>',
                    encoding="utf-8",
                )
                page = REFERENCE.Page(source, root / "index.mdx", "/sample", "sample", "sample")
                rendered = REFERENCE._render_page(page, {source: page}, 1)
                self.assertIn(f"[Target]({expected_url})", rendered)

    def test_example_test_status_survives_rustdoc_conversion(self) -> None:
        from markdown_it import MarkdownIt

        cases = (
            ("compile_fail", "This example intentionally does not compile."),
            ("ignore", "This example is ignored by Rust documentation tests (not tested)."),
            ("", None),
        )
        for marker, warning in cases:
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "index.html"
                source.write_text(
                    '<main id="main-content"><div class="docblock">'
                    f'<div class="example-wrap {marker}">'
                    '<a class="tooltip" title="Rustdoc example status">ⓘ</a>'
                    '<pre class="rust rust-example-rendered"><code>'
                    '<span class="kw">let </span>x = 1;</code></pre></div></div></main>',
                    encoding="utf-8",
                )
                page = REFERENCE.Page(source, root / "index.mdx", "/sample", "sample", "sample")
                rendered = REFERENCE._render_page(page, {source: page}, 1)
                if warning:
                    self.assertIn(f"<Warning>{warning}</Warning>", rendered)
                    self.assertLess(rendered.index(warning), rendered.index("```rust"))
                else:
                    self.assertNotIn("<Warning>", rendered)
                code = [token.content for token in MarkdownIt().parse(rendered) if token.type == "fence"]
                self.assertEqual(code, ["let x = 1;\n"])

    def test_deref_heading_escapes_generic_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "struct.EventView.html"
            source.write_text(
                '<main id="main-content">'
                '<div class="main-heading"><h1>Struct EventView</h1></div>'
                '<h2 id="deref-methods">Methods from <a>Deref</a> '
                "&lt;Target = <a>Event</a>&gt;</h2>"
                "</main>",
                encoding="utf-8",
            )
            page = REFERENCE.Page(source, root / "event-view.mdx", "/event-view", "observability", "observability")
            rendered = REFERENCE._render_page(page, {source: page}, 1)

        self.assertIn("## Methods from Deref &lt;Target = Event &gt;", rendered)
        self.assertNotIn("<Target", rendered)

    def test_signatures_are_markdown_code_with_type_links(self) -> None:
        from markdown_it import MarkdownIt

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "struct.Sample.html"
            target = root / "struct.Event.html"
            source.write_text(
                '<main id="main-content">'
                '<pre class="item-decl"><code>pub struct Sample&lt;T&gt; {\n'
                '    pub event: <a href="struct.Event.html">Event</a>,\n'
                "}<button>Copy</button></code></pre>"
                '<h3 class="code-header">impl&lt;T&gt; Sample&lt;T&gt;</h3>'
                '<h4 class="code-header">pub async fn '
                '<a class="fn" href="#method.get">get</a>(&amp;self, value: &amp;str) '
                '-&gt; Result&lt;<a href="struct.Event.html">Event</a>, '
                '<a href="https://doc.rust-lang.org/std/io/struct.Error.html">Error</a>&gt;'
                '<a class="src" href="../src/sample.rs.html">Source</a></h4>'
                "</main>",
                encoding="utf-8",
            )
            page = REFERENCE.Page(source, root / "sample.mdx", "/sample", "sample", "sample")
            event = REFERENCE.Page(target, root / "event.mdx", "/event", "sample", "sample")
            rendered = REFERENCE._render_page(page, {source: page, target: event}, 1)

        signatures = [
            token.content.rstrip()
            for token in MarkdownIt().parse(rendered)
            if token.type == "fence" and token.info == "rust"
        ]
        self.assertEqual(
            signatures,
            [
                "pub struct Sample<T> {\n    pub event: Event,\n}",
                "impl<T> Sample<T>",
                "pub async fn get(&self, value: &str) -> Result<Event, Error>",
            ],
        )
        self.assertIn("[Event](/event)", rendered)
        self.assertIn("[Error](https://doc.rust-lang.org/std/io/struct.Error.html)", rendered)
        self.assertNotIn("dangerouslySetInnerHTML", rendered)
        self.assertNotIn("Source", rendered)

    def test_only_symbol_pages_linked_by_their_parent_are_noindexed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            crate = root / "doc" / "sample"
            module = crate / "event"
            module.mkdir(parents=True)
            (crate / "index.html").write_text(
                '<main id="main-content"><dl class="item-table">'
                '<dt><a href="event/index.html">event</a></dt><dd>Event contracts.</dd>'
                '<dt><a href="event/enum.Source.html">Source</a></dt><dd>Source variants.</dd>'
                "</dl></main>",
                encoding="utf-8",
            )
            (module / "index.html").write_text(
                '<main id="main-content"><dl class="item-table">'
                '<dt><a href="struct.BaseEvent.html">BaseEvent</a></dt><dd>Shared event metadata.</dd>'
                "<dt>Source</dt><dd>Source variants.</dd>"
                "</dl></main>",
                encoding="utf-8",
            )
            for filename in ("struct.BaseEvent.html", "enum.Source.html"):
                (module / filename).write_text('<main id="main-content"><p>Details.</p></main>', encoding="utf-8")

            output = root / "reference"
            with patch.object(REFERENCE, "CRATES", (("sample", "sample", "Sample API."),)):
                REFERENCE.generate(root, root / "doc", output, run_cargo_doc=False)

            event = output / "sample" / "event"
            base_event = (event / "struct-baseevent.mdx").read_text(encoding="utf-8")
            self.assertIn("\nnoindex: true\n", base_event)
            self.assertIn("Details.", base_event)
            module_text = (event / "index.mdx").read_text(encoding="utf-8")
            self.assertIn(
                "[BaseEvent](/reference/api/rust-library-reference/sample/event/struct-baseevent)",
                module_text,
            )
            for page in (
                output / "index.mdx",
                output / "sample" / "index.mdx",
                event / "index.mdx",
                event / "enum-source.mdx",
            ):
                self.assertNotIn("noindex:", page.read_text(encoding="utf-8"), page)


if __name__ == "__main__":
    unittest.main()
