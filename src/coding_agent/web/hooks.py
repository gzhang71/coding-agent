"""Webhooks: a ticket labelled for the agent starts a run, a pull request opening starts a review.

    POST /api/hooks/linear   Linear webhook (Issue events), signed with LINEAR_WEBHOOK_SECRET
    POST /api/hooks/jira     Jira webhook (issue created / updated), signed with JIRA_WEBHOOK_SECRET
    POST /api/hooks/github   GitHub webhook (pull_request events), signed with GITHUB_WEBHOOK_SECRET

Every hook is refused unless its secret is set and the request's HMAC-SHA256 signature matches it
(compared in constant time): anyone who can reach the URL could otherwise start runs that spend
model credits. Settings live in <jobs dir>/hooks.json (GET / POST /api/hooks):

    {"label": "agent",                       a ticket gets a run when this label is added
     "repos": {"ENG": "https://github.com/acme/shop", "default": ""},
                                              ticket key prefix (Linear team / Jira project) -> repo
     "model": "claude-opus-5-5", "auto_pr": false,
     "reviews": {"enabled": false, "repos": [], "model": "claude-opus-5-5", "mode": "draft"}}

A labelled ticket whose type or labels say "bug" becomes a bug fix from the ticket; anything else
is a feature. When a run stopped to ask questions on the ticket (triage.py), the next comment on
that ticket starts it again, once, with the answer in the request. The same ticket isn't started twice while a run for it is active or within an hour
of the last one (webhooks retry and labels get re-added). PR reviews are off until turned on and
only for listed repos ("owner/name"); they start in draft mode, so nothing posts without you
unless you choose auto. PRs the agent opened itself (branch repo-fix/...) and drafts are skipped.

`repo-fix serve` listens on 127.0.0.1: to receive webhooks, put it behind a tunnel or proxy that
forwards only /api/hooks/*.
"""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

SECRETS = {"linear": "LINEAR_WEBHOOK_SECRET", "jira": "JIRA_WEBHOOK_SECRET", "github": "GITHUB_WEBHOOK_SECRET"}
DEDUPE_SECONDS = 3600
KEY = re.compile(r"^[A-Z][A-Z0-9_]*-\d+$")

DEFAULTS: dict[str, Any] = {"label": "agent", "repos": {"default": ""}, "model": "claude-opus-5-5", "auto_pr": False,
                            "reviews": {"enabled": False, "repos": [], "model": "claude-opus-5-5", "mode": "draft"}}


# ---- signatures ------------------------------------------------------------------------------
def _hmac(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def verify(provider: str, headers, body: bytes, secret: str | None = None) -> str | None:
    """None if the request is signed with the provider's secret, else why not."""
    env = SECRETS[provider]
    secret = secret if secret is not None else os.environ.get(env, "")
    if not secret:
        return f"{provider} webhooks are off: set {env} (and the same secret in {provider}'s webhook settings)"
    if provider == "linear":
        got = headers.get("Linear-Signature") or ""
    elif provider == "github":
        got = (headers.get("X-Hub-Signature-256") or "").removeprefix("sha256=")
    else:
        got = (headers.get("X-Hub-Signature") or "").removeprefix("sha256=")
    if not got or not hmac.compare_digest(got.strip().lower(), _hmac(secret, body)):
        return "bad signature"
    return None


# ---- payloads --------------------------------------------------------------------------------
def linear_event(p: dict, label: str) -> dict | None:
    """{"key", "bug"} when an Issue event adds `label` (or creates an issue with it)."""
    if p.get("type") != "Issue" or p.get("action") not in ("create", "update"):
        return None
    d = p.get("data") or {}
    labels = {(x.get("name") or "").lower(): x.get("id") for x in d.get("labels") or []}
    if label.lower() not in labels:
        return None
    if p.get("action") == "update":
        before = (p.get("updatedFrom") or {}).get("labelIds")
        if before is None or labels[label.lower()] in before:
            return None                                   # the label didn't just arrive
    key = d.get("identifier") or ""
    return {"key": key, "bug": "bug" in labels} if KEY.match(key) else None


def jira_event(p: dict, label: str) -> dict | None:
    ev = p.get("webhookEvent")
    if ev not in ("jira:issue_created", "jira:issue_updated"):
        return None
    issue = p.get("issue") or {}
    f = issue.get("fields") or {}
    labels = [x.lower() for x in f.get("labels") or []]
    if label.lower() not in labels:
        return None
    if ev == "jira:issue_updated":
        items = (p.get("changelog") or {}).get("items") or []
        added = any(i.get("field") == "labels" and label.lower() in (i.get("toString") or "").lower().split()
                    and label.lower() not in (i.get("fromString") or "").lower().split() for i in items)
        if not added:
            return None
    key = issue.get("key") or ""
    bug = (f.get("issuetype") or {}).get("name", "").lower() == "bug" or "bug" in labels
    return {"key": key, "bug": bug} if KEY.match(key) else None


def linear_comment(p: dict) -> dict | None:
    """{"issue_id", "body"} for a new comment on an issue."""
    if p.get("type") != "Comment" or p.get("action") != "create":
        return None
    d = p.get("data") or {}
    issue_id = d.get("issueId") or (d.get("issue") or {}).get("id")
    return {"issue_id": issue_id, "key": (d.get("issue") or {}).get("identifier"), "body": d.get("body") or ""} \
        if issue_id else None


def jira_comment(p: dict) -> dict | None:
    if p.get("webhookEvent") != "comment_created":
        return None
    key = (p.get("issue") or {}).get("key") or ""
    return {"key": key, "body": (p.get("comment") or {}).get("body") or ""} if KEY.match(key) else None


def github_event(event: str, p: dict) -> dict | None:
    """{"url", "repo"} for a pull request worth reviewing."""
    if event != "pull_request" or p.get("action") not in ("opened", "ready_for_review", "reopened"):
        return None
    pr = p.get("pull_request") or {}
    if pr.get("draft") or (pr.get("head") or {}).get("ref", "").startswith("repo-fix/"):
        return None
    repo = (p.get("repository") or {}).get("full_name", "")
    return {"url": pr.get("html_url"), "repo": repo} if pr.get("html_url") and repo else None


# ---- dispatch --------------------------------------------------------------------------------
class Hooks:
    def __init__(self, runner, reviews, path: Path):
        self.runner, self.reviews, self.path = runner, reviews, Path(path)
        self.lock = threading.Lock()
        self.recent: dict[str, float] = {}

    def get(self) -> dict:
        try:
            saved = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            saved = {}
        out = {**DEFAULTS, **saved}
        out["reviews"] = {**DEFAULTS["reviews"], **(saved.get("reviews") or {})}
        out["secrets"] = {p: bool(os.environ.get(e)) for p, e in SECRETS.items()}
        return out

    def configure(self, body: dict) -> dict:
        cur = {k: v for k, v in self.get().items() if k != "secrets"}
        if "label" in body:
            if not str(body["label"]).strip():
                raise ValueError("the label can't be empty")
            cur["label"] = str(body["label"]).strip()[:50]
        if "repos" in body:
            if not isinstance(body["repos"], dict):
                raise ValueError("repos maps a ticket key prefix (e.g. ENG) to a repo URL")
            cur["repos"] = {str(k).strip().upper() if k != "default" else "default": str(v).strip()
                            for k, v in body["repos"].items()}
        for k in ("model", "auto_pr"):
            if k in body:
                cur[k] = body[k]
        if "reviews" in body:
            r = {**cur["reviews"], **(body["reviews"] or {})}
            if r.get("mode") not in ("draft", "auto"):
                raise ValueError("review mode is draft or auto")
            r["repos"] = [str(x).strip().lower() for x in r.get("repos") or [] if str(x).strip()]
            cur["reviews"] = r
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(cur, indent=1))
        return self.get()

    def _repo_for(self, cfg: dict, key: str) -> str:
        prefix = key.split("-", 1)[0].upper()
        repos = cfg.get("repos") or {}
        return repos.get(prefix) or repos.get("default") or ""

    def _fresh(self, k: str) -> bool:
        """False if `k` was started recently (webhooks retry; labels get toggled)."""
        now = time.time()
        with self.lock:
            if now - self.recent.get(k, 0) < DEDUPE_SECONDS:
                return False
            self.recent[k] = now
            return True

    def handle(self, provider: str, headers, body: bytes) -> tuple[int, dict]:
        why = verify(provider, headers, body)
        if why:
            return (403 if why == "bad signature" else 503), {"error": why}
        try:
            p = json.loads(body or b"{}")
        except ValueError:
            return 400, {"error": "not JSON"}
        cfg = self.get()
        if provider == "github":
            return self._github(headers.get("X-GitHub-Event") or "", p, cfg)
        answer = linear_comment(p) if provider == "linear" else jira_comment(p)
        if answer:
            return self._answer(provider, answer)
        ev = linear_event(p, cfg["label"]) if provider == "linear" else jira_event(p, cfg["label"])
        if not ev:
            return 200, {"ignored": f"not an issue that just got the '{cfg['label']}' label"}
        repo = self._repo_for(cfg, ev["key"])
        if not repo:
            return 200, {"ignored": f"no repo for {ev['key']}: map its prefix under repos in the hook settings"}
        active = [j for j in self.runner.store.list() if (j.config.ticket or "").upper() == ev["key"]
                  and j.status not in ("done", "failed", "cancelled")]
        if active or not self._fresh(f"ticket:{ev['key']}"):
            return 200, {"ignored": f"{ev['key']} already has a recent run"}
        from .jobs import JobConfig
        job = self.runner.submit(JobConfig(repo_url=repo, ticket=ev["key"], kind="bugs" if ev["bug"] else "feature",
                                           model=cfg["model"], auto_pr=bool(cfg.get("auto_pr"))))
        self.runner._log(job, f"started by a {provider} webhook: {ev['key']} got the '{cfg['label']}' label")
        return 202, {"job": job.id, "ticket": ev["key"], "kind": job.config.kind}

    def _answer(self, provider: str, c: dict) -> tuple[int, dict]:
        """A comment on a ticket whose run stopped to ask questions: run it again with the answer.
        Each such run is restarted once (later comments wait for that run); the agent's own
        question comment doesn't count."""
        from .triage import COMMENT_START
        if c["body"].lstrip().startswith(COMMENT_START):
            return 200, {"ignored": "the agent's own comment"}

        def matches(j) -> bool:
            t = j.ticket or {}
            return (provider == "linear" and t.get("provider") == "linear" and t.get("id") == c.get("issue_id")) \
                or (bool(c.get("key")) and t.get("key") == c["key"])
        waiting = [j for j in self.runner.store.list() if matches(j) and j.status == "done"
                   and any(b.status == "needs_info" for b in j.bugs)]
        if not waiting:
            return 200, {"ignored": "no run is waiting for answers on this ticket"}
        job = waiting[0]                                           # the newest (store.list is newest first)
        if not self._fresh(f"answer:{job.id}"):
            return 200, {"ignored": "already restarted for an answer"}
        cfg = dataclasses.replace(job.config)
        new = self.runner.submit(cfg)
        self.runner._log(new, f"started again by an answer on {job.ticket.get('key')} (the questions were asked by run {job.id})")
        return 202, {"job": new.id, "ticket": job.ticket.get("key"), "restarted_from": job.id}

    def _github(self, event: str, p: dict, cfg: dict) -> tuple[int, dict]:
        if event == "ping":
            return 200, {"pong": True}
        ev = github_event(event, p)
        if not ev:
            return 200, {"ignored": "not a pull request opening"}
        rc = cfg["reviews"]
        if not rc.get("enabled"):
            return 200, {"ignored": "PR reviews from webhooks are off (turn them on in the hook settings)"}
        if ev["repo"].lower() not in rc.get("repos", []):
            return 200, {"ignored": f"{ev['repo']} isn't in the hook settings' review repos"}
        if not self._fresh(f"pr:{ev['url']}"):
            return 200, {"ignored": "already reviewing this PR"}
        from .review import ReviewConfig
        rv = self.reviews.submit(ReviewConfig(pr_url=ev["url"], model=rc.get("model") or "claude-opus-5-5",
                                              mode=rc.get("mode", "draft"), source="webhook"))
        return 202, {"review": rv.id, "pr": ev["url"]}
