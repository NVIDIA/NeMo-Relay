# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reconcile PR-specific decisions and one required status per head commit."""

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote

LABEL = "Needs Dep Approval"
REQUIRED = "Dependency approval"


def api(path, method="GET", **data):
    args = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if method == "GET":
        pages = subprocess.check_output([*args, "--paginate", "--slurp"])
        return [item for page in json.loads(pages) for item in page]
    args.extend(["--silent", "--method", method])
    if data:
        args.extend(["--input", "-"])
    subprocess.run(args, input=json.dumps(data).encode() if data else None, check=True)


def publish(sha, context, state, description):
    env = os.environ
    api(
        f"statuses/{sha}",
        "POST",
        context=context,
        state=state,
        description=description,
        target_url=f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}",
    )


def context(pr):
    return f"{REQUIRED} #{pr['number']} ({pr['base']['ref']})"


def labeled(pr):
    return any(label["name"] == LABEL for label in pr["labels"])


def decisions(sha):
    # GitHub lists newest first. Never use the aggregate as proof of approval.
    latest = {}
    for status in api(f"commits/{sha}/statuses?per_page=100"):
        if (status.get("creator") or {}).get("login") == "github-actions[bot]":
            latest.setdefault(status["context"], status)
    return latest


def reconcile(pr, previous, event):
    """Return a new decision, if any. The workflow verifies comment authors."""
    number = pr["number"]
    waiting = f"{LABEL} on PR #{number}"
    approved = f"Approved dependencies for PR #{number}"
    prior = previous.get("description")
    kind = os.environ["GITHUB_EVENT_NAME"]
    if kind == "push":
        decision = os.environ["DECISION"]
        if decision == "false":
            message = f"No dependency approval required for PR #{number}"
        elif decision == "true":
            if prior == approved and not labeled(pr):
                return None
            message = waiting
        else:
            return "error", "License comparison failed"
    elif kind == "issue_comment":
        if prior != waiting or event["comment"]["created_at"] < previous["created_at"]:
            return None
        message = approved
    elif prior == waiting or (labeled(pr) and previous.get("state") == "success"):
        # A label alone cannot turn a missing or failed comparison into an approvable one.
        message = waiting
    else:
        return None

    if message == waiting:
        return "failure", waiting
    return "success", message


def sync_label(pr, state):
    # GITHUB_TOKEN label edits do not trigger another workflow.
    labels = f"issues/{pr['number']}/labels"
    if state == "failure" and not labeled(pr):
        api(labels, "POST", labels=[LABEL])
        pr["labels"].append({"name": LABEL})
    elif state == "success" and labeled(pr):
        api(f"{labels}/{quote(LABEL)}", "DELETE")
        pr["labels"] = [label for label in pr["labels"] if label["name"] != LABEL]


def aggregate(prs, latest):
    if not prs:
        return "pending", "No open pull requests for this commit"
    missing = None
    for pr in prs:
        state = latest.get(context(pr), {}).get("state")
        number = pr["number"]
        if state == "error":
            return "error", f"License comparison failed for PR #{number}"
        if labeled(pr) or state == "failure":
            return "failure", f"{LABEL} on PR #{number}"
        if state != "success":
            missing = number
    if missing:
        return "pending", f"Waiting for license comparison on PR #{missing}"
    return "success", "Dependency requirements satisfied for all open PRs"


def update(event):
    kind = os.environ["GITHUB_EVENT_NAME"]
    number = int(os.environ["PR_NUMBER"])
    # The commit-to-PR endpoint can omit open PRs once a commit reaches the default branch.
    prs = api("pulls?state=open&per_page=100")
    current = next((pr for pr in prs if pr["number"] == number), None)
    if kind == "push" and (not current or current["head"]["sha"] != os.environ["GITHUB_SHA"]):
        return

    heads = set()
    if kind == "pull_request_target":
        heads.add(event["pull_request"]["head"]["sha"])
        if event["action"] == "synchronize":
            heads.add(event["before"])
    if current:
        heads.add(current["head"]["sha"])

    error = None
    for sha in heads:
        publish(sha, REQUIRED, "pending", "Checking dependency approvals")
        latest = decisions(sha)
        siblings = [pr for pr in prs if pr["head"]["sha"] == sha]
        if current and current in siblings:
            key = context(current)
            previous = latest.get(key, {})
            if kind == "push" and current["base"]["ref"] != os.environ["COMPARISON_BASE"]:
                error = "PR target changed. Rerun CI for the current target."
            elif result := reconcile(current, previous, event):
                state, description = result
                # Record a blocking decision before adding the label. Clear the
                # label before publishing success. Keep the original request time on reruns.
                if state == "success":
                    sync_label(current, state)
                if result != (previous.get("state"), previous.get("description")):
                    publish(sha, key, state, description)
                    latest[key] = {"state": state}
                if state == "failure":
                    sync_label(current, state)
                if state == "error":
                    error = description
        publish(sha, REQUIRED, *aggregate(siblings, latest))
    if error:
        raise SystemExit(error)


if __name__ == "__main__":
    update(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()))
