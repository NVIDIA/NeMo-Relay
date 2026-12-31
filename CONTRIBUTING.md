<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to NeMo Relay

Thank you for your interest in contributing to NeMo Relay. This guide covers the development workflow, coding standards, and pull request process.

## AI-Assisted Contributions

AI-assisted contributions must follow the [AI Usage Policy](AI_POLICY.md).
Disclose the tools used and the extent of assistance in the pull request
description. For issue-only contributions, disclose the tools used and the
extent of assistance in the issue itself. Review and verify all generated
content; the human submitter remains responsible for the contribution, including
its DCO sign-off. Issues must be submitted manually by a human.

## Development Setup

This section collects the setup steps needed before building, testing, or contributing
changes.

### Package Installation

If you are consuming NeMo Relay rather than developing this repository, install
the published package for your language:

- **Rust crate** -- `cargo add nemo-relay`
- **Python package** -- `uv add nemo-relay` or `pip install nemo-relay`
- **Node.js package** -- `npm install nemo-relay-node`

Go and the raw FFI surface are currently experimental and remain source-first.

### Source Development

Install these tools before you start:

- **Rust 1.100.0** for development and CI. Install [rustup](https://rustup.rs/)
  to use the version pinned in `rust-toolchain.toml` automatically. The published
  crates support Rust 1.95 or later.
- **Protocol Buffers compiler** (`protoc`) 31.1 or later -- needed to build worker validation code
- **Buf** 1.75.0 or later -- downloads the worker validation schema version recorded in `buf.lock`
- **Python** >= 3.11 -- use [uv](https://docs.astral.sh/uv/) for environment management
- **just** -- `cargo install just --locked`
- **Go** >= 1.21
- **Node.js** (LTS)
- **cargo-nextest** 0.9.154 -- `cargo install cargo-nextest --version 0.9.154 --locked`
- **cargo-deny** -- `cargo install cargo-deny`
- **cargo-about** 0.9.1 -- `cargo install cargo-about --version 0.9.1 --locked --features cli`

Install `protoc` and Buf on `PATH`, or select them with `PROTOC` and `BUF`. The first
build needs access to the Buf Schema Registry to download the locked validation schema.

When you work in Go or the raw FFI surface, build and validate those
bindings from source in the same branch.

Clone the repository and build the workspace:

```bash
git clone <repo-url> && cd NeMo-Relay

uv sync
cargo install just --locked
cargo install cargo-nextest --version 0.9.154 --locked
cargo install cargo-about --version 0.9.1 --locked --features cli
uv run pre-commit install
just build-rust
just build-python
just build-node
```

Validate the source builds for the experimental bindings when you touch them:

```bash
# Go binding (requires the release FFI library)
cd go/nemo_relay
CGO_LDFLAGS="-L../../target/release" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}../../target/release" go test -v ./...
cd ../..

```

Verify everything works by running the test suites (see [Testing Requirements](#testing-requirements) below).

## Target Branches

All bug fixes compatible with the latest release must target its `release/X`
branch. For example, while `main` is developing the 1.1 release, bug fixes should
target `release/1.0` whenever possible. Target `main` for fixes that cannot apply
to that release, new features, and other development changes.

## Branch Naming Conventions

Use the following prefixes for branch names:

| Prefix | Purpose |
|--------|---------|
| `build/` | Build or dependency configuration changes |
| `chore/` | Routine maintenance changes |
| `ci/` | Continuous integration changes |
| `feat/` | New features or capabilities |
| `fix/` | Bug fixes |
| `enh/` | Product improvements |
| `perf/` | Performance improvements |
| `revert/` | Reverts of prior changes |
| `skills/` | Agent skill changes |
| `style/` | Non-functional formatting or style changes |
| `docs/` | Documentation-only changes |
| `test/` | Test additions or modifications |
| `refactor/` | Code restructuring without behavior changes |

Examples: `feat/scope-context-managers`, `fix/node-silent-failures`, `docs/api-reference-update`.

## Release Tagging

Versioned release tags must use raw Rust-compatible SemVer without a leading
`v`.

- Use `0.1.0` for stable releases.
- Use `0.1.0-rc.1` for prereleases.
- Do not create tags such as `v0.1.0` or `v0.1.0-rc.1`.

This keeps release tags aligned with Cargo package versions and avoids
per-registry tag translation during packaging. CI rejects `v`-prefixed release
tags.

For the maintainer release process and release-notes policy, see
[`RELEASING.md`](RELEASING.md).

## Code Style

These style requirements keep contributions consistent across Rust, Python, Go, and
general repository files.

### Rust

Use these Rust commands and conventions when changing the core runtime or Rust-facing
API surface.

- **Formatting**: `cargo fmt` (rustfmt defaults)
- **Linting**: `cargo clippy -- -D warnings` -- all warnings are treated as errors
- **Dependency auditing**: `cargo deny check` -- configured in `deny.toml`

### Python

Use these Python commands and conventions when changing the wrapper package, tests, or
docs tooling.

- **Linting**: [Ruff](https://docs.astral.sh/ruff/) with rule sets `E`, `F`, `W`, `I`
- **Formatting**: Ruff formatter (line length 120, double quotes)
- **Type checking**: [ty](https://github.com/astral-sh/ty)

### Go

Use these Go commands and conventions when changing the experimental Go binding.

- **Formatting**: `gofmt`
- **Static analysis**: `go vet ./...`

### General

These general conventions apply across files and language surfaces.

- Use the naming conventions appropriate to each language: Rust `snake_case`, C FFI exports prefixed `nemo_relay_`, Go `PascalCase`, Node.js `camelCase`, Python `snake_case`.

## Pre-commit Hooks

Pre-commit hooks are configured in `.pre-commit-config.yaml` and run automatically on every `git commit`. Install them after cloning:

```bash
uv run pre-commit install
```

The hooks enforce:

- **General**: trailing whitespace removal, end-of-file fixup, YAML/TOML/JSON validity, merge conflict marker detection, large file check (500 KB max)
- **Docs**: external Markdown/MDX link checking for `README.md`, `CONTRIBUTING.md`, and `docs/` via `lychee`. Fern validation runs separately through `just docs`.
- **Python**: Ruff linting and formatting, ty type checking
- **Rust**: FFI header sync for `crates/ffi/nemo_relay.h` through Cargo/build.rs, `cargo fmt` formatting check, `cargo clippy` lints, `cargo deny` auditing
- **Go**: `gofmt` formatting, `go vet` static analysis

Dependency audit hooks always run, regardless of which files changed. Rust
and Python projects, including examples, test fixtures, and benchmarks, share
the root `Cargo.lock` and `uv.lock`. The root Rust workspace also
keeps its license, source, and duplicate-dependency checks. npm audits the root
workspace lockfile with `--audit-level=low`; Rust and Python reject vulnerability
findings regardless of severity.

During normal development, stage your changes and run:

```bash
uv run pre-commit run
```

Reserve `uv run pre-commit run --all-files` for release preparation, an explicit
review request, or reproducing the CI check job. Some hooks still run a
workspace-level command when their configuration uses
`pass_filenames: false`.

## Testing Requirements

Run tests for every language surface whose observable behavior can change. Start
with the smallest focused test that proves the change, then run the canonical
suite for each directly affected surface before handoff. A Rust implementation
change does not by itself require every binding suite; add binding suites when
the shared change affects that binding's public or observable contract.

Run the affected test targets directly through the repository `justfile`:

```bash
just test-rust
just ci=true test-rust
just test-python
just test-go
just test-node
```

Use raw test-runner commands for a focused iteration loop when useful. The
target recipes are the canonical surface-level checks:

```bash
# Rust
just test-rust

# Python
just test-python

# Go (requires FFI lib built with --release)
just test-go

# Node.js (requires native addon built)
just test-node

```

Run integration, documentation, packaging, FFI, generated-output, or build-only
checks only when those surfaces change or the relevant test does not build
them. Documentation, comments, mechanical metadata, and other reversible
low-impact changes do not need language suites or implementation-mirroring
tests. When adding behavior, place meaningful tests in each affected surface.

### Where to put tests

Keep test cases out of `src/`. Place Rust unit tests under the crate's
`tests/unit/` directory, Rust integration tests under the crate's `tests/`
directory, and Python SDK tests under `python/tests/`.

When Rust unit tests need access to private items, declare a child module
in the source file and point it at the external test file. For example,
[`crates/resource-metrics/src/manager.rs`](crates/resource-metrics/src/manager.rs)
loads its unit tests with the following declaration.

```rust
#[cfg(test)]
#[path = "../tests/unit/resource_metrics/manager_tests.rs"]
mod tests;
```

Use `super::` in the test file to access items in the parent module.

## Documentation Checklist

If your change affects public behavior, bindings, examples, or workspace
structure, update the corresponding docs in the same branch.

Before opening a PR, check the following:

1. `README.md` still reflects the current workspace members and top-level docs.
2. The relevant reference docs are updated for any public API change.
3. The relevant crate or package README is updated when that surface changed.
4. Embedded documentation snippets, integration docs, and binding-support notes are updated if examples or supported bindings changed.
5. For docs site changes, run `just docs` (or `./scripts/build-docs.sh html` as a compatibility wrapper) — it regenerates ignored Fern API reference pages before validation.

For documentation-heavy changes, prefer small targeted commits so the history
shows entry-point changes, reference changes, examples, and maintenance updates
separately.

## DCO Sign-Off

Every commit in a pull request must include a Developer Certificate of Origin sign-off.

Use `git commit -s` when you create commits, or add a `Signed-off-by:` trailer manually if you are fixing an older commit before review.

## Pull Request Process

This section describes how to prepare and submit changes for review.

### PR Etiquette

- **New features**: Open or identify an issue and have repository maintainers
  review it and approve the design before creating a PR. You may provide the
  specification in any form; GitHub feature-request issues are preferred for
  external contributors, and Linear tickets are preferred for NVIDIA internal
  contributions. NVIDIA contributors may also use GitHub issues.
- **Bug fixes**: Avoid opening a PR directly. Report or identify the bug in an
  issue first and discuss the proposed fix with repository maintainers before
  creating a PR.
- **Related changes**: Group related PRs as a stack and explain their
  dependencies and review order in each PR description.
- **Well-defined scope**: Give each PR a clear purpose and scope so reviewers
  can understand the change. Keep unrelated changes in separate PRs.
- **Readiness**: Do not open a draft PR prematurely. Use the issue for early
  discussion, and open a PR when the change is ready for review.
- **Open PR limit**: Contributors who are not on the development team may have
  no more than three open PRs at a time, including draft PRs.

### Before Submitting

Complete these checks before opening or updating a pull request.

1. Every PR must reference an existing issue covering the change. If none
   exists, create one first. External contributors must be assigned to the
   GitHub issue before opening a PR. NVIDIA contributors may use a GitHub
   issue or internal Linear ticket. Follow the [PR etiquette](#pr-etiquette)
   requirements.
2. Run `uv run pre-commit run` against the staged changes.
3. Run focused tests and the canonical suites for directly affected surfaces.
4. Run a build-only recipe when packaging, generated artifacts, or a surface
   not built by its tests changed.
5. Update the relevant documentation entry points and references.
6. Rebase your branch on the latest version of the PR's target branch to avoid
   merge conflicts.

### PR Description

Include the following in your pull request description:

- **What**: A concise summary of the change.
- **Why**: The motivation or issue being addressed.
- **How**: Key implementation details, especially for non-obvious design decisions.
- **Testing**: Which test suites you ran and any new tests added.
- **AI assistance**: Tools used and the extent of assistance, when applicable,
  as required by the [AI Usage Policy](AI_POLICY.md).
- **Breaking changes**: Note any API changes that affect existing users.

### Dependency approval

The license comparison checks Rust, Python, Node.js, and Go dependencies. Adding
a package or changing a package version and its license type triggers the
`Needs Dep Approval` label. Removing a package or updating its version while
keeping the same license type requires no dependency approval.

Use registry sources for third-party Python dependencies. The license check
rejects Git, direct URL, and other unsupported sources in `uv.lock`. It skips
only the known local NeMo Relay packages and examples.

A member of `@NVIDIA/nemo-relay-dep-approvers` can comment `/approve` on the
pull request to clear the label. Approval applies to the reviewed commit.
New commits trigger a fresh comparison.

Maintainers must configure `NEMO_RELAY_DEP_APPROVERS_TOKEN` with read access
to NVIDIA organization members. Install the comment and label handlers on the
default branch before enabling enforcement.

Require the `Dependency approval` status check published by GitHub Actions in
both the `main` and `release/*` rulesets. GitHub shares this status across PRs
with the same head commit. Each PR needs a successful comparison for its own
target branch and any required approval. If one PR still needs approval, all
PRs sharing that commit wait until it is approved, closed, or moves to a
different commit. After retargeting a PR, rerun CI for the new target.

### Review Expectations

The CI, NVSkills CI request, Fern docs, PR labeling, stale issue, and nightly
alpha workflows run jobs only in `NVIDIA/NeMo-Relay`. Runs of these workflows
in fork repositories skip all jobs. Pull requests from forks opened against `NVIDIA/NeMo-Relay`
remain eligible for the upstream workflows.

These expectations describe how review is handled before changes are merged.

- All PRs require at least one approving review before merge.
- Reviewers may request changes for code quality, test coverage, documentation, or architectural concerns.
- Address review feedback by pushing additional commits (do not force-push during review).
- CI must pass before merging.
- Scrutinize any `SONAR_IGNORE_START` / `SONAR_IGNORE_END` markers and require reviewer sign-off plus a written justification before approving them.

## Sonar Suppressions

Use `SONAR_IGNORE_START` / `SONAR_IGNORE_END` only for documented false
positives that cannot be resolved in code or by improving the analyzer
configuration. Keep the ignored block as small as possible, add a brief comment
explaining why the suppression is needed, and call it out in the PR description
so reviewers can explicitly sign off on it.

## Commit Message Conventions

Use the following format for commit messages:

```
type: short description of the change

Optional longer description explaining the motivation and context.
```

Valid types:

| Type | Purpose |
|------|---------|
| `feat` | New feature or capability |
| `fix` | Bug fix |
| `docs` | Documentation changes |
| `test` | Test additions or modifications |
| `refactor` | Code restructuring without behavior changes |
| `chore` | Build, CI, or tooling changes |
| `perf` | Performance improvements |

Examples:

```
feat: add scope context managers for automatic cleanup in Go and Node.js
fix: propagate JS callback errors instead of silent null fallback
docs: update API reference for typed wrapper methods
test: add context isolation tests for concurrent scope stacks
```

Keep the first line under 72 characters. Use the body for additional context when the change is not self-explanatory.

## SPDX License Headers

All source files must include an SPDX license header. Use the appropriate comment syntax for the file type:

**Rust / Go / JavaScript / TypeScript:**
```
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
```

**Python:**
```
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

**HTML / Markdown:**
```
<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
```

**TOML:**
```
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

The pre-commit hooks do not currently enforce SPDX headers automatically, but reviewers will check for them during PR review.

## Understanding the Architecture

Before making significant changes, read through the documentation in
[`docs/`](docs/), especially:

- [Architecture Overview](docs/about-nemo-relay/architecture.mdx) -- runtime model and data flow
- [Scopes](docs/about-nemo-relay/concepts/scopes.mdx) -- scopes, handles, events, and runtime ownership
- [Middleware](docs/about-nemo-relay/concepts/middleware.mdx) -- execution ordering and middleware behavior
- [API Reference](docs/reference/api/index.mdx) -- public surfaces across Rust, Python, and Node.js

The codebase follows a layered architecture: **Core (Rust)** provides the runtime, with bindings through **FFI (C, used by Go through CGo)**, **PyO3 (Python)**, and **NAPI (Node.js)**. Each binding mirrors the full API surface.
