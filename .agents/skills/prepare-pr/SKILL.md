---
name: prepare-pr
description: Prepare, create, publish, or edit a NeMo Relay pull request or its body using the repository template and contributor requirements. Do not use for code review or implementation without PR preparation.
license: Apache-2.0
---


# Prepare A PR For NeMo Relay

Use this skill at the end of a contributor or maintainer change before opening a
pull request. Also use it whenever a user asks to create, open, publish, update,
or edit a NeMo Relay pull request, pull request description, or PR body.

If this repo-local guidance conflicts with generic GitHub publishing, connector,
or plugin guidance, this skill wins for PR body format, validation language, and
review handoff details.

## Checklist

- [ ] Branch scope is coherent and reviewable
- [ ] Validation results accurately report checks already run and relevant
      omissions without widening validation solely for PR preparation
- [ ] Pull request title follows Conventional Commit style and uses the correct
      type
- [ ] Pull request body follows `.github/pull_request_template.md`
- [ ] Breaking changes or renamed surfaces are called out explicitly

## Pull Request Title

Use Conventional Commit style for PR titles:

```text
<type>: <concise imperative summary>
```

Choose the type from the actual change surface, not from the impact of the
review comment or CI outcome. Use `fix` only for an actual user-facing or
runtime/product code bug fix. Never use `fix` for changes that are not related
to product code behavior, including chores, CI configuration, docs, tests,
packaging metadata, generated-output handling, or agent/skill guidance.

Common examples:

- `ci: update codecov coverage reporting`
- `docs: clarify release workflow`
- `enhancement: improve scope configuration`
- `chore: refresh generated attribution data`
- `skills: add a plugin-authoring guide`
- `test: add Python scope regression coverage`
- `fix: preserve scope-local middleware cleanup`

## Collect AI Usage

Before creating or updating a PR description, automatically check the active
session's usage metadata. Use conversation history to identify the work and
tools involved. Never infer token counts or charges from message text.

Use the source for the active tool. Read slash-command reports only when
available in the existing session. Do not start another session to query usage.

- In Codex, use the rollout matching `$CODEX_THREAD_ID` under
  `${CODEX_HOME:-$HOME/.codex}/sessions/` (`**/rollout-*-$CODEX_THREAD_ID.jsonl`).
  Only look up a specific, nonempty thread ID. Read model names from
  `turn_context.payload.model` and the latest non-null `payload.info.total_token_usage`
  from a `token_count` event. Cached input is included in input tokens.
- In [Claude Code](https://code.claude.com/docs/en/costs), use the Session
  block of `/usage` (`/cost`) for usage by model and estimated cost. Keep cache
  reads and writes distinct when reported separately. Context window counts
  describe the latest response.
- In [OpenClaw](https://docs.openclaw.ai/concepts/usage-tracking), select the
  active session in the Usage view or Gateway `sessions.usage` report. Use
  its token and cost totals and `usage.modelUsage` for the model breakdown.
  Exclude other sessions and last-response counters from `/status`.
- In [Hermes Agent](https://hermes-agent.nousresearch.com/docs/reference/slash-commands/),
  use `/status` for the active model and `/usage` for session tokens and cost.
  Skip the Account limits block. Never invoke `/usage reset`.
- In [Google Antigravity](https://antigravity.google/docs/sdk/observability/),
  use the active SDK agent's `agent.conversation.total_usage` for session
  tokens or `response.usage_metadata` for individual turns. The CLI's
  `/usage` shows quotas and `/context` shows context occupancy. If only
  those are available, report the known model and omit token counts.

Apply these rules across tools:

- Use session totals when the session covers only this PR. For mixed work,
  use attributable usage deltas or omit unrelated metrics. Refresh the
  snapshot on each edit. Never add cumulative snapshots together.
- Use reported session cost with currency. Only estimate from verified
  applicable rates and usage, and label the estimate. If cost is unavailable,
  say so alongside known usage. Never substitute account-wide spending.
- Publish only the relevant model names, aggregate figures, and snapshot
  time. Keep session identifiers, logs, and prompts private. If no usage
  metadata is available, omit the subsection and still disclose assistance.

## Opening A Pull Request

Always use `.github/pull_request_template.md` as the source of truth for the PR
body. Before opening a PR, read the current template and preserve its headings,
checkboxes, comments' intent, and related-issue guidance.

When creating or editing a PR, use only the template headings in order.
Keep each section brief and prefer short bullets to paragraphs.
Put deeper implementation context in a separate plan or design document
on the Linear issue.

When using GitHub CLI, prefer:

```bash
gh pr create --template .github/pull_request_template.md
```

If a tool cannot consume the template directly, create the PR body from the
template content and then fill in every visible section before opening the PR.
Do not replace the template with a freeform summary.

After creating or editing a PR, fetch the rendered body and verify that the
author's headings and checklist items match the template. Preserve separate
bot-generated summaries when editing.

- `#### Overview` with what changed, why, and both contribution confirmations
- `#### Details` with key changes and non-obvious decisions. Flag breaking
  changes, migration steps, and Sonar suppressions when applicable.
- `#### Testing` with checks run, results, and relevant omissions
- `#### AI Assistance` with the tools used and what each did, or `None` if unused.
  Include `##### Usage` whenever session data is available. Verify the published
  snapshot matches the figures collected above.
- `#### Where should the reviewer start?` with the most useful file, test, or
  design decision. Include dependencies and review order for stacked PRs.
- `#### Related Issues` with a template action keyword and GitHub issue or
  Linear ticket, or `Relates to: none` when there is no related issue

Only check the contribution confirmation boxes when they are true. If either
confirmation cannot be made, stop before opening the PR and surface the blocker.

## References

- `CONTRIBUTING.md`
- `.github/pull_request_template.md`
