# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import os
import unittest
from unittest.mock import patch

from scripts.licensing import dependency_approval as approval


def pull(number, base):
    return {"number": number, "base": {"ref": base}, "head": {"sha": "shared"}, "labels": []}


class DependencyApprovalTests(unittest.TestCase):
    def setUp(self):
        self.main = pull(1, "main")
        self.release = pull(2, "release/1.0")
        self.prs = [self.main, self.release]
        self.history = {}
        self.enterContext(patch.object(approval, "api", self.api))
        self.enterContext(
            patch.dict(
                os.environ, GITHUB_SERVER_URL="https://github.com", GITHUB_REPOSITORY="org/repo", GITHUB_RUN_ID="1"
            )
        )

    def api(self, path, method="GET", **data):
        resource, *parts = path.split("/")
        if resource.startswith("pulls?"):
            return copy.deepcopy(self.prs)
        if resource == "commits":
            return self.history.get(parts[0], [])
        if resource == "statuses":
            self.history.setdefault(parts[0], []).insert(
                0, dict(data, creator={"login": "github-actions[bot]"}, created_at="2026-12-20T12:00:00Z")
            )
            return
        self.assertEqual(resource, "issues")
        pr = next(pr for pr in self.prs if pr["number"] == int(parts[0]))
        pr["labels"] = [] if method == "DELETE" else [{"name": name} for name in data["labels"]]

    def trigger(self, pr, kind="push", decision="false", **event):
        with patch.dict(
            os.environ,
            GITHUB_EVENT_NAME=kind,
            PR_NUMBER=str(pr["number"]),
            GITHUB_SHA=pr["head"]["sha"],
            COMPARISON_BASE=pr["base"]["ref"],
            DECISION=decision,
        ):
            approval.update({"pull_request": pr, **event})

    def check(self, state, sha="shared"):
        latest = self.history[sha][0]
        self.assertEqual(latest["context"], "Dependency approval")
        self.assertEqual(latest["state"], state)

    def test_shared_head_requires_both_decisions_and_approval(self):
        self.trigger(self.main)
        self.check("pending")
        self.trigger(self.release, decision="true")
        self.trigger(self.main)
        self.check("failure")
        self.release["labels"].clear()
        self.trigger(self.release, "pull_request_target", action="unlabeled")
        self.assertTrue(approval.labeled(self.release))
        self.trigger(self.release, "issue_comment", comment={"created_at": "2026-12-19T00:00:00Z"})
        self.check("failure")
        self.trigger(self.release, "issue_comment", comment={"created_at": "2026-12-21T00:00:00Z"})
        self.assertFalse(approval.labeled(self.release))
        self.check("success")
        self.trigger(self.release, decision="true")
        self.check("success")

    def test_same_base_and_untrusted_status_cannot_supply_missing_decision(self):
        self.release["base"]["ref"] = "main"
        self.history["shared"] = [
            {"context": approval.context(self.release), "creator": {"login": "outsider"}, "state": "success"}
        ]
        self.trigger(self.main)
        self.check("pending")
        self.trigger(self.release)
        self.check("success")

    def test_close_reopen_and_move_refresh_both_heads(self):
        self.trigger(self.main)
        self.trigger(self.release, decision="true")
        self.prs.remove(self.release)
        self.trigger(self.release, "pull_request_target", action="closed")
        self.check("success")
        self.prs.append(self.release)
        self.trigger(self.release, "pull_request_target", action="reopened")
        self.check("failure")
        self.release["head"]["sha"] = "new"
        self.trigger(self.release, "pull_request_target", action="synchronize", before="shared")
        self.check("success")
        self.check("failure", "new")
        self.trigger(self.release)
        self.check("success", "new")

    def test_retarget_and_stale_ci(self):
        self.trigger(self.main)
        self.trigger(self.release)
        old = copy.deepcopy(self.release)
        self.release["base"]["ref"] = "release/1.1"
        self.trigger(self.release, "pull_request_target", action="edited")
        self.check("pending")
        with self.assertRaisesRegex(SystemExit, "target changed"):
            self.trigger(old)
        self.check("pending")
        old["head"]["sha"] = "obsolete"
        self.trigger(old)
        self.assertNotIn("obsolete", self.history)
        self.trigger(self.release)
        self.check("success")

    def test_manual_label_and_comment_cannot_override_comparison_error(self):
        self.trigger(self.main)
        with self.assertRaisesRegex(SystemExit, "comparison failed"):
            self.trigger(self.release, decision="error")
        self.release["labels"] = [{"name": approval.LABEL}]
        self.trigger(self.release, "pull_request_target", action="labeled")
        self.trigger(self.release, "issue_comment", comment={"created_at": "2026-12-21T00:00:00Z"})
        self.check("error")
        self.trigger(self.release)
        self.check("success")
