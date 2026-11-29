"""Webhooks: signed Linear / Jira / GitHub events start runs and reviews (web/hooks.py)."""
import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest

from coding_agent.web import hooks as H
from test_web import _req, server  # noqa: F401 - fixture

SECRET = "s3cret"


def _sig(body: bytes) -> str:
    return hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def secrets(monkeypatch):
    for env in H.SECRETS.values():
        monkeypatch.setenv(env, SECRET)
    return monkeypatch


def test_verify(secrets, monkeypatch):
    body = b'{"x": 1}'
    assert H.verify("linear", {"Linear-Signature": _sig(body)}, body) is None
    assert H.verify("github", {"X-Hub-Signature-256": "sha256=" + _sig(body)}, body) is None
    assert H.verify("jira", {"X-Hub-Signature": "sha256=" + _sig(body)}, body) is None
    assert H.verify("github", {"X-Hub-Signature-256": "sha256=" + _sig(b"other")}, body) == "bad signature"
    assert H.verify("linear", {}, body) == "bad signature"
    monkeypatch.delenv("JIRA_WEBHOOK_SECRET")
    assert "set JIRA_WEBHOOK_SECRET" in H.verify("jira", {"X-Hub-Signature": "sha256=" + _sig(body)}, body)


def _linear(action="update", labels=("agent",), before=(), ident="ENG-12"):
    ids = {n: f"id-{n}" for n in ("agent", "bug", "ui")}
    p = {"type": "Issue", "action": action,
         "data": {"identifier": ident, "labels": [{"name": n, "id": ids[n]} for n in labels]}}
    if action == "update":
        p["updatedFrom"] = {"labelIds": [ids[n] for n in before]}
    return p


def test_linear_event_fires_when_the_label_arrives():
    assert H.linear_event(_linear(), "agent") == {"key": "ENG-12", "bug": False}
    assert H.linear_event(_linear(labels=("agent", "bug")), "Agent") == {"key": "ENG-12", "bug": True}
    assert H.linear_event(_linear(before=("agent",)), "agent") is None                  # already had it
    assert H.linear_event({**_linear(), "updatedFrom": {"title": "x"}}, "agent") is None  # labels didn't change
    assert H.linear_event(_linear(action="create"), "agent") == {"key": "ENG-12", "bug": False}
    assert H.linear_event(_linear(labels=("ui",)), "agent") is None
    assert H.linear_event({**_linear(), "type": "Comment"}, "agent") is None


def _jira(event="jira:issue_updated", labels=("agent",), frm="", to="agent", itype="Story"):
    return {"webhookEvent": event, "issue": {"key": "PROJ-3", "fields": {"labels": list(labels),
                                                                        "issuetype": {"name": itype}}},
            "changelog": {"items": [{"field": "labels", "fromString": frm, "toString": to}]}}


def test_jira_event():
    assert H.jira_event(_jira(), "agent") == {"key": "PROJ-3", "bug": False}
    assert H.jira_event(_jira(itype="Bug"), "agent") == {"key": "PROJ-3", "bug": True}
    assert H.jira_event(_jira(frm="agent", to="agent ui"), "agent") is None
    assert H.jira_event(_jira(event="jira:issue_created"), "agent") == {"key": "PROJ-3", "bug": False}
    assert H.jira_event(_jira(labels=()), "agent") is None


def _gh(action="opened", draft=False, ref="feature/x"):
    return {"action": action, "repository": {"full_name": "acme/shop"},
            "pull_request": {"html_url": "https://github.com/acme/shop/pull/9", "draft": draft, "head": {"ref": ref}}}


def test_github_event():
    assert H.github_event("pull_request", _gh()) == {"url": "https://github.com/acme/shop/pull/9", "repo": "acme/shop"}
    assert H.github_event("pull_request", _gh(draft=True)) is None
    assert H.github_event("pull_request", _gh(ref="repo-fix/ENG-1-abc")) is None        # the agent's own PR
    assert H.github_event("pull_request", _gh(action="closed")) is None
    assert H.github_event("issues", _gh()) is None


class FakeRunner:
    def __init__(self):
        self.jobs, self.logs = [], []
        self.store = SimpleNamespace(list=lambda: self.jobs)

    def submit(self, cfg):
        job = SimpleNamespace(id=f"j{len(self.jobs) + 1}", config=cfg, status="queued", ticket={}, bugs=[])
        self.jobs.append(job)
        return job

    def _log(self, job, msg):
        self.logs.append(msg)


class FakeReviews:
    def __init__(self):
        self.submitted = []

    def submit(self, cfg):
        self.submitted.append(cfg)
        return SimpleNamespace(id=f"r{len(self.submitted)}")


def _send(h, provider, payload, headers=None):
    body = json.dumps(payload).encode()
    hdr = {"linear": {"Linear-Signature": _sig(body)}, "jira": {"X-Hub-Signature": "sha256=" + _sig(body)},
           "github": {"X-Hub-Signature-256": "sha256=" + _sig(body), "X-GitHub-Event": "pull_request"}}[provider]
    return h.handle(provider, {**hdr, **(headers or {})}, body)


def test_labelled_tickets_start_runs_once(secrets, tmp_path):
    runner, reviews = FakeRunner(), FakeReviews()
    h = H.Hooks(runner, reviews, tmp_path / "hooks.json")
    code, out = _send(h, "linear", _linear())
    assert code == 200 and "no repo for ENG-12" in out["ignored"]
    h.configure({"repos": {"eng": "https://github.com/acme/shop", "default": ""}, "auto_pr": True})
    code, out = _send(h, "linear", _linear())
    assert code == 202 and out["kind"] == "feature"
    [job] = runner.jobs
    assert (job.config.repo_url, job.config.ticket, job.config.kind, job.config.auto_pr) == \
        ("https://github.com/acme/shop", "ENG-12", "feature", True)
    assert "started by a linear webhook" in runner.logs[0]
    assert "already has a recent run" in _send(h, "linear", _linear())[1]["ignored"]   # retry / re-label
    h.configure({"repos": {"PROJ": "https://github.com/acme/api"}})
    code, out = _send(h, "jira", _jira(itype="Bug"))
    assert code == 202 and runner.jobs[-1].config.kind == "bugs" and runner.jobs[-1].config.ticket == "PROJ-3"


def test_bad_or_missing_signatures_start_nothing(secrets, tmp_path):
    runner = FakeRunner()
    h = H.Hooks(runner, FakeReviews(), tmp_path / "hooks.json")
    h.configure({"repos": {"default": "https://github.com/acme/shop"}})
    body = json.dumps(_linear()).encode()
    assert h.handle("linear", {"Linear-Signature": "0" * 64}, body)[0] == 403
    secrets.delenv("LINEAR_WEBHOOK_SECRET")
    assert h.handle("linear", {"Linear-Signature": _sig(body)}, body)[0] == 503
    assert runner.jobs == []


def test_pr_reviews_need_to_be_turned_on_per_repo(secrets, tmp_path):
    reviews = FakeReviews()
    h = H.Hooks(FakeRunner(), reviews, tmp_path / "hooks.json")
    assert "off" in _send(h, "github", _gh())[1]["ignored"]
    h.configure({"reviews": {"enabled": True, "repos": ["Acme/Other"]}})
    assert "isn't in" in _send(h, "github", _gh())[1]["ignored"]
    h.configure({"reviews": {"enabled": True, "repos": ["acme/shop"], "model": "claude-sonnet-5-5"}})
    code, out = _send(h, "github", _gh())
    assert code == 202 and out["review"] == "r1"
    [cfg] = reviews.submitted
    assert cfg.mode == "draft" and cfg.source == "webhook" and cfg.model == "claude-sonnet-5-5"
    assert "already reviewing" in _send(h, "github", _gh(action="reopened"))[1]["ignored"]
    assert _send(h, "github", {}, {"X-GitHub-Event": "ping"}) == (200, {"pong": True})
    with pytest.raises(ValueError):
        h.configure({"reviews": {"mode": "yolo"}})


def test_hook_settings_and_endpoints_over_http(server, secrets):  # noqa: F811
    base, runner = server
    code, body, _ = _req(base + "/api/hooks")
    assert code == 200 and json.loads(body)["label"] == "agent" and json.loads(body)["secrets"]["github"]
    code, body, _ = _req(base + "/api/hooks", "POST", {"label": "coding-agent", "repos": {"ENG": "https://x/y"}})
    assert code == 200 and json.loads(body)["repos"] == {"ENG": "https://x/y"}
    payload = json.dumps({"zen": "hi"}).encode()
    import urllib.request
    req = urllib.request.Request(base + "/api/hooks/github", data=payload, method="POST",
                                 headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": "sha256=" + _sig(payload)})
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200 and json.loads(r.read()) == {"pong": True}
    code, _, _ = _req(base + "/api/hooks/github", "POST", {"zen": "hi"}, {"X-GitHub-Event": "ping"})
    assert code == 403


def _waiting_job(runner, **ticket):
    from coding_agent.web.jobs import JobConfig
    job = SimpleNamespace(id="old1", status="done", config=JobConfig(repo_url="https://github.com/acme/shop",
                                                                      kind="feature", ticket=ticket["key"]),
                          ticket=ticket, bugs=[SimpleNamespace(status="needs_info")])
    runner.jobs.append(job)
    return job


def test_an_answer_on_the_ticket_restarts_the_run_that_asked(secrets, tmp_path):
    from coding_agent.web.triage import questions_comment
    runner = FakeRunner()
    h = H.Hooks(runner, FakeReviews(), tmp_path / "hooks.json")
    _waiting_job(runner, provider="linear", key="ENG-12", id="uuid-12")
    own = {"type": "Comment", "action": "create", "data": {"issueId": "uuid-12", "body": questions_comment("ENG-12", ["a?"])}}
    assert "own comment" in _send(h, "linear", own)[1]["ignored"]
    other = {"type": "Comment", "action": "create", "data": {"issueId": "uuid-99", "body": "unrelated"}}
    assert "no run is waiting" in _send(h, "linear", other)[1]["ignored"]
    reply = {"type": "Comment", "action": "create", "data": {"issueId": "uuid-12", "body": "Floats too, in calc/ops.py"}}
    code, out = _send(h, "linear", reply)
    assert code == 202 and out["restarted_from"] == "old1"
    new = runner.jobs[-1]
    assert new.config.ticket == "ENG-12" and new.config.kind == "feature" and "started again by an answer" in runner.logs[-1]
    assert "already restarted" in _send(h, "linear", reply)[1]["ignored"]      # a second reply waits for that run


def test_a_jira_answer_restarts_too(secrets, tmp_path):
    runner = FakeRunner()
    h = H.Hooks(runner, FakeReviews(), tmp_path / "hooks.json")
    _waiting_job(runner, provider="jira", key="PROJ-3")
    code, out = _send(h, "jira", {"webhookEvent": "comment_created", "issue": {"key": "PROJ-3"},
                                   "comment": {"body": "Only ints."}})
    assert code == 202 and runner.jobs[-1].config.ticket == "PROJ-3"
