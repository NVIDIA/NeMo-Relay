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
  Optionally include `##### Usage` for models, input and output tokens, and
  cost with currency attributable to this PR. Omit unknown fields and label
  estimates.
- `#### Where should the reviewer start?` with the most useful file, test, or
  design decision. Include dependencies and review order for stacked PRs.
- `#### Related Issues` with a template action keyword and GitHub issue or
  Linear ticket, or `Relates to: none` when there is no related issue

Only check the contribution confirmation boxes when they are true. If either
confirmation cannot be made, stop before opening the PR and surface the blocker.

## References

- `CONTRIBUTING.md`
- `.github/pull_request_template.md`
