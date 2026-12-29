# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the approval workflow's Bash and jq with local GitHub API fixtures."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/dependency-approval.yml"
JOB = yaml.safe_load(WORKFLOW.read_text())["jobs"]["update"]
STEPS = {step["id"]: step["run"] for step in JOB["steps"] if "id" in step}
LABEL = JOB["env"]["LABEL"]

# Never call the real CLI. Each paginated response is a stream of JSON arrays.
MOCK = r"""
gh() {
  case "$*" in
    *"/pulls/1") cat current ;;
    *"/pulls?"*) cat pages; return "${PAGE_ERROR:-0}" ;;
    *"/commits/"*) cat history ;;
    *"--input -") cat > "published-$sha" ;;
    *"state=pending"*) echo pending > "published-$sha" ;;
    *"/statuses/"*) printf '%s\n' "$@" | jq -Rn '[inputs | select(contains("=")) |
        capture("^(?<key>[^=]+)=(?<value>.*)$")] | from_entries' ;;
    *) echo "Unexpected request: $*" >&2; return 1 ;;
  esac
}
"""


def pull(number, base, sha="shared"):
    return {"number": number, "base": {"ref": base}, "head": {"sha": sha}, "labels": [], "state": "open"}


def status(pr, state, description=""):
    return {
        "context": f"Dependency approval #{pr['number']} ({pr['base']['ref']})",
        "state": state,
        "description": description,
        "creator": {"login": "github-actions[bot]"},
        "created_at": "2026-12-20T12:00:00Z",
    }


class DependencyApprovalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.main = pull(1, "main")
        self.release = pull(2, "release/1.0")
        self.env = dict(
            os.environ,
            LABEL=LABEL,
            REPO="repos/test/repo",
            PR_NUMBER="1",
            GITHUB_SHA="shared",
            GITHUB_EVENT_PATH="event",
            GITHUB_OUTPUT="outputs",
            GITHUB_EVENT_NAME="push",
            HEAD_SHA="shared",
            COMPARISON_BASE="main",
            DECISION="false",
            RUN_URL="https://example.org/run",
        )

    def step(self, name, **env):
        (self.root / "outputs").write_text("")
        subprocess.run(
            ["bash", "-eo", "pipefail", "-c", MOCK + STEPS[name]], cwd=self.root, env={**self.env, **env}, check=True
        )
        return dict(line.split("=", 1) for line in (self.root / "outputs").read_text().splitlines())

    def resolve(self, *statuses, **event):
        (self.root / "current").write_text(json.dumps(self.main))
        (self.root / "event").write_text(json.dumps(event))
        (self.root / "history").write_text("[]\n" + json.dumps(statuses))
        return self.step("resolve")

    def decide(self, **env):
        result = self.step("decision", **env)
        if "description" in result:
            self.step("record", CONTEXT=result["context"], STATE=result["state"], DESCRIPTION=result["description"])
        return result

    def publish(self, *prs, sha="shared"):
        (self.root / "pages").write_text("\n".join(json.dumps([pr]) for pr in prs))
        self.step("collect")
        self.step("publish")
        return json.loads((self.root / f"published-{sha}").read_text())["state"]

    def test_shared_head_requires_each_target_and_label_clearance(self):
        self.resolve(status(self.release, "success"))
        self.assertEqual(self.publish(self.main, self.release), "pending")
        self.decide()
        self.assertEqual(self.publish(self.main, self.release), "success")
        self.release["labels"] = [{"name": LABEL}]
        self.assertEqual(self.publish(self.main, self.release), "failure")

    def test_same_base_and_untrusted_status_cannot_supply_missing_decision(self):
        sibling = pull(2, "main")
        untrusted = status(sibling, "success")
        untrusted["creator"]["login"] = "outsider"
        self.resolve(status(self.main, "success"), untrusted)
        self.assertEqual(self.publish(self.main, sibling), "pending")

    def test_manual_removal_stale_comment_and_approved_rerun(self):
        waiting = status(self.main, "failure", f"{LABEL} on PR #1")
        self.resolve(waiting, comment={"created_at": "2026-12-19T00:00:00Z"})
        result = self.decide(GITHUB_EVENT_NAME="pull_request_target")
        self.assertEqual(result, {"state": "failure", "labeled": "false"})
        self.assertEqual(self.decide(GITHUB_EVENT_NAME="issue_comment"), {})
        self.resolve(waiting, comment={"created_at": "2026-12-21T00:00:00Z"})
        self.assertEqual(self.decide(GITHUB_EVENT_NAME="issue_comment")["state"], "success")
        self.assertEqual(self.decide(DECISION="true"), {})
        self.assertEqual(self.publish(self.main), "success")

    def test_move_refreshes_both_heads_and_close_unblocks_sibling(self):
        self.env["GITHUB_EVENT_NAME"] = "pull_request_target"
        self.main = pull(1, "main", "new")
        self.resolve(status(self.release, "success"), action="synchronize", before="shared", pull_request=self.main)
        self.assertEqual(self.publish(self.main, self.release), "success")
        self.assertEqual(json.loads((self.root / "published-new").read_text())["state"], "pending")
        self.main = {**pull(1, "main"), "state": "closed"}
        self.assertEqual(self.resolve(status(self.release, "success"), pull_request=self.main)["open"], "false")
        self.assertEqual(self.publish(self.release), "success")

    def test_retarget_and_stale_ci(self):
        self.resolve()
        self.assertIn("target changed", self.decide(COMPARISON_BASE="release/1.0")["error"])
        self.assertEqual(self.publish(self.main), "pending")
        self.env["GITHUB_SHA"] = "obsolete"
        self.assertEqual(self.resolve(), {})

    def test_label_and_comment_cannot_override_failed_comparison(self):
        self.main["labels"] = [{"name": LABEL}]
        self.resolve(status(self.main, "success"))
        self.assertIn("error", self.decide(DECISION="error"))
        self.assertEqual(self.decide(GITHUB_EVENT_NAME="pull_request_target"), {})
        self.assertEqual(self.decide(GITHUB_EVENT_NAME="issue_comment"), {})
        self.assertEqual(self.publish(self.main), "error")

    def test_incomplete_page_keeps_status_pending(self):
        self.resolve(status(self.main, "success"))
        (self.root / "pages").write_text(json.dumps([self.main]))
        with self.assertRaises(subprocess.CalledProcessError):
            self.step("collect", PAGE_ERROR="1")
        self.assertEqual((self.root / "published-shared").read_text().strip(), "pending")
