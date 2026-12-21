# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep re-exported declarations in generated Node.js reference pages."""

import importlib
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "docs"), *sys.path]):
    REFERENCE = importlib.import_module("generate_node_library_reference")

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")


class NodeReferenceTests(unittest.TestCase):
    def test_descriptions_escape_prose_once_and_preserve_inline_code(self) -> None:
        pages = self.generate(
            {
                "dist/index.d.ts": """
                /** Convert <values> & results with a `Codec<T>`. */
                import type { Helper } from './helper.js';
                /**
                 * Convert <values> with a `Codec<T>`.
                 * @param value - Input <value> & metadata
                 *   with a `Codec<T>`.
                 * @returns A `Result<T>` & metadata.
                 * @remarks Keep <values> & metadata together.
                 */
                export declare function convert(value: unknown): unknown;
                """,
                "dist/helper.d.ts": "export interface Helper {}",
            }
        )
        summary = "Convert &lt;values&gt; &amp; results with a `Codec<T>`."
        self.assertIn(summary, pages["index.mdx"])
        runtime = pages["sample.mdx"]
        self.assertIn(summary, runtime)
        self.assertIn("Convert &lt;values&gt; with a `Codec<T>`.", runtime)
        self.assertIn("Input &lt;value&gt; &amp; metadata with a `Codec<T>`.", runtime)
        self.assertIn("A `Result<T>` &amp; metadata.", runtime)
        self.assertIn("Keep &lt;values&gt; &amp; metadata together.", runtime)
        for page in pages.values():
            self.assertNotIn("&amp;lt;", page)
            self.assertNotIn("`Codec&lt;T&gt;`", page)

    def test_namespace_exports_keep_member_names_qualified(self) -> None:
        pages = self.generate(
            {
                "dist/index.d.ts": """
                /** Typed content snapshots. */
                export * as codecs from './content.js';
            """,
                "dist/content.d.ts": """
                /** Read-only snapshot. */
                export declare class MessageView {
                    text(): string | null;
                }
                /** Select the last supplied item. */
                export declare function lastMessage(request: unknown): MessageView | null;
                export declare class _InternalStorage {}
            """,
                "dist/helper.d.ts": "export declare const helper: true;",
            }
        )
        runtime = pages["sample.mdx"]
        self.assertIn("### `codecs`", runtime)
        self.assertIn("### `codecs.MessageView`", runtime)
        self.assertIn("### `codecs.lastMessage`", runtime)
        self.assertIn("Read-only snapshot.", runtime)
        self.assertNotIn("### `MessageView`", runtime)
        self.assertNotIn("### `lastMessage`", runtime)
        self.assertNotIn("_InternalStorage", runtime)

    def test_namespace_exports_preserve_overloads_and_merged_declarations(self) -> None:
        pages = self.generate(
            {
                "dist/index.d.ts": "export * as codecs from './content.js';",
                "dist/content.d.ts": """
                /** Parse text. */
                export declare function parse(value: string): string;
                /** Parse a number. */
                export declare function parse(value: number): number;
                /** Result value. */
                export interface Result { value: string; }
                /** Additional result metadata. */
                export interface Result { complete: boolean; }
            """,
                "dist/helper.d.ts": "export declare const helper: true;",
            }
        )
        runtime = pages["sample.mdx"]
        for declaration in (
            "function parse(value: string): string;",
            "function parse(value: number): number;",
            "interface Result { value: string; }",
            "interface Result { complete: boolean; }",
        ):
            self.assertIn(declaration, runtime)
        for summary in ("Parse text.", "Parse a number.", "Result value.", "Additional result metadata."):
            self.assertIn(summary, runtime)
        self.assertEqual(runtime.count("### `codecs.parse`"), 2)
        self.assertEqual(runtime.count("### `codecs.Result`"), 2)

    def generate(self, files: dict[str, str]) -> dict[str, str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package_root = root / "package"
            exports = {
                "." if name == "index" else f"./{name}": {
                    "types": f"./dist/{name}.d.ts",
                    "default": f"./dist/{name}.js",
                }
                for name in ("index", "helper")
            }
            write(package_root / "package.json", json.dumps({"name": "sample", "exports": exports}))
            for relative, content in files.items():
                write(package_root / relative, content)
            output = root / "generated"
            REFERENCE.generate(package_root, output)
            return {path.name: path.read_text(encoding="utf-8") for path in output.glob("*.mdx")}

    def test_star_reexport_inlines_semicolon_free_declarations(self) -> None:
        pages = self.generate(
            {
                "binding.d.ts": """
                /** Scope stack. */
                export declare class ScopeStack {
                  get depth(): number
                }
                export declare const __napiBindingTarget: 'native' | 'wasm32-wasi'
                export type Visibility =
                  | 'public'
                  | 'private'
                /** Emits one event. */
                export declare function event(name: string, handle?: ScopeStack | null): void
                export declare function configure(
                  name: string,
                  options: { retries: number },
                ): void
                export declare const limits: {
                  depth: number
                }
                export interface Inner {
                  value: number
                }
                """,
                "dist/index.d.ts": """
                export * from '../binding.js';
                export type { Inner } from '../binding.js';
                export declare class ScopeStack {
                    wrapped: true;
                }
                export declare class LlmRequest {
                    readonly content: string;
                }
                """,
                "dist/helper.d.ts": """
                export type { Inner, Visibility as Kind } from '../binding.js';
                export { event } from '../binding.js';
                """,
            }
        )

        runtime = pages["sample.mdx"]
        self.assertIn("### `LlmRequest`", runtime)
        self.assertIn("### `Visibility`", runtime)
        self.assertIn("### `event`", runtime)
        self.assertIn("### `Inner`", runtime)
        self.assertNotIn("## Re-exports", runtime)
        self.assertIn(
            "export declare function configure(\n  name: string,\n  options: { retries: number },\n): void", runtime
        )
        self.assertIn("### `limits`", runtime)
        self.assertIn("export declare const limits: {\n  depth: number\n}", runtime)
        self.assertIn("export type Visibility =\n  | 'public'\n  | 'private'", runtime)
        self.assertEqual(runtime.count("### `ScopeStack`"), 1)
        self.assertIn("wrapped: true;", runtime)
        self.assertNotIn("get depth(): number", runtime)
        self.assertNotIn("__napiBindingTarget", runtime)

        helper = pages["sample-helper.mdx"]
        self.assertIn("## Re-exports\n\n- `Inner`\n- `Kind`\n- `event`\n", helper)

    def test_missing_reexport_target_fails(self) -> None:
        with self.assertRaises(SystemExit):
            self.generate(
                {
                    "dist/index.d.ts": "export * from './missing.js';\n",
                    "dist/helper.d.ts": "",
                }
            )

    def test_runtime_page_lists_binding_declarations(self) -> None:
        binding = ROOT / "crates" / "node" / "binding.d.ts"
        self.assertTrue(binding.is_file(), f"build the Node package first: {binding} is missing")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            REFERENCE.generate(ROOT / "crates" / "node", output)
            runtime = (output / "nemo-relay-node.mdx").read_text(encoding="utf-8")
            index = (output / "index.mdx").read_text(encoding="utf-8")
            diagnostics = (output / "nemo-relay-node-diagnostics.mdx").read_text(encoding="utf-8")
        self.assertIn('title: "Diagnostics Helpers"', diagnostics)
        summary = "Read process diagnostics, inspect memory usage, and check diagnostic budgets and logging coverage."
        self.assertIn(summary, index)
        self.assertIn(summary, diagnostics)
        self.assertIn("`Codec<T>`", index)
        self.assertNotIn("Declarations exported by `nemo-relay-node/diagnostics`", index)
        for name in (
            "ScopeStack",
            "ScopeHandle",
            "LlmRequest",
            "withScope",
            "toolCallExecute",
            "llmCallExecute",
            "AtofExporter",
            "registerLlmExecutionIntercept",
        ):
            self.assertIn(f"### `{name}`", runtime)


if __name__ == "__main__":
    unittest.main()
