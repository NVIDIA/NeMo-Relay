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
