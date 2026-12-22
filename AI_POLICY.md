<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AI Usage Policy

NeMo Relay welcomes responsible AI-assisted contributions. AI tools can be
useful for exploration, implementation, review, and documentation, but the human
submitter remains responsible for the contribution.

## Contributor Responsibilities

- Disclose AI assistance in the pull request description when AI tools create or
  substantially modify code, tests, docs, issues, or comments. Include the tool
  used and the extent of assistance. For issue-only contributions, disclose the
  tool used and the extent of assistance in the issue itself.
- GitHub issues must be opened manually by a human through the repository issue
  templates. AI tools may help draft an issue, but agents must not submit issues
  directly. NVIDIA contributors may also use a human-submitted Linear issue, as
  described in [CONTRIBUTING.md](CONTRIBUTING.md#pr-etiquette).
- Do not use AI tools to batch-create issues (including bugs, feature requests,
  and enhancements) or pull requests. Violations are subject to immediate closure
  of the affected issues and/or pull requests.
- Review, edit, and verify AI-generated content before submitting it. Do not
  paste unreviewed AI output into issues, PR descriptions, code comments, docs,
  or review comments.
- Understand every submitted change well enough to explain what it does, why it
  is needed, and how it interacts with the surrounding code.
- Keep AI-assisted pull requests cohesive, scoped, and useful. Duplicate,
  low-value, mechanical, or noisy contributions may be closed.
- Do not add AI tools as commit co-authors. Contributions should be authored by
  the human submitter and must still satisfy the
  [DCO sign-off requirements](CONTRIBUTING.md#dco-sign-off).

## Safety and Privacy

- Do not commit API keys, credentials, private endpoints, proprietary prompts,
  raw provider logs, or sensitive request/response data.
- Do not use AI tools to fabricate test results, benchmark results, citations,
  maintainer approvals, or compatibility claims.
- Generated media, large generated assets, or synthetic datasets require clear
  provenance and maintainer alignment before inclusion.

## Maintainer Expectations

AI assistance does not lower the review bar. Maintainers may ask contributors to
explain, simplify, test, rewrite, or withdraw AI-assisted work that is not ready
for review.

Adapted from the [NeMo Guardrails AI Usage Policy](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/AI_POLICY.md).
