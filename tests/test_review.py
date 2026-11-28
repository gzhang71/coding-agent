"""PR review agent: fake GitHub over a local remote, scripted reviewer / verifier / editor agents."""
import json
import re
import subprocess
import threading
import time

from pathlib import Path

import pytest

from coding_agent import llm_cache
from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import forge as F
from coding_agent.web import review as R
from coding_agent.web import review_bench as B
from coding_agent.web import voice as V
from coding_agent.web.envsetup import env_cache_key
from coding_agent.web.server import serve
from coding_agent.web.watch import Watcher
from test_web import G, _req, make_remote

PR_URL = "https://github.com/acme/calc/pull/7"


def make_pr_remote(tmp_path):
    """make_remote's main (two failing tests) plus a `feature` branch whose PR fixes add()."""
    bare = make_remote(tmp_path)
    work = tmp_path / "prwork"
    subprocess.run(["git", "clone", "-q", str(bare), str(work)], check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "feature"], cwd=work, check=True)
    (work / "calc" / "ops.py").write_text("def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n")
    subprocess.run(G + ["commit", "-qam", "fix add"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "feature"], cwd=work, check=True)
    return bare, work


def push_commit(work, content="def add(a, b):\n    return b + a\n\n\ndef sub(a, b):\n    return a - b\n"):
    (work / "calc" / "ops.py").write_text(content)
    subprocess.run(G + ["commit", "-qam", "more"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "feature"], cwd=work, check=True)


class FakeGitHub(F.LocalForge):
    """Serves PR #7 = feature -> main of a local bare remote."""
    can_open_prs = True
    posted, settings = [], {}

    def __init__(self, ref, workdir, remote):
        super().__init__(F.RepoRef(str(remote)), workdir)
        self.remote = remote

    def _sha(self, branch):
        return subprocess.run(["git", "rev-parse", branch], cwd=self.remote, capture_output=True, text=True).stdout.strip()

    def whoami(self):
        return "me"

    def pr(self, number):
        s = FakeGitHub.settings
        return {"title": "Fix add() off-by-one", "body": "add() returned a+b+1. Fixes #3", "state": s.get("state", "open"),
                "draft": False, "merged": False, "user": {"login": s.get("author", "alice")},
                "html_url": PR_URL, "base": {"ref": "main"}, "head": {"ref": "feature", "sha": self._sha("feature")},
                "additions": 1, "deletions": 1}

    def pr_files(self, number):
        return [{"filename": "calc/ops.py", "status": "modified", "additions": 1, "deletions": 1}]

    def pr_discussion(self, number):
        return [{"author": "bob", "body": "can we also check sub()?", "at": "2026-11-01"}]

    def issue(self, number):
        return {"title": "add() is off by one", "body": "add(2, 2) == 5"}

    def checks(self, sha):
        if sha != self._sha("feature"):                      # the base commit
            return [dict(c) for c in FakeGitHub.settings.get("base_checks", [])]
        return [dict(c) for c in FakeGitHub.settings.get("checks", [{"name": "ci", "state": "success", "url": ""}])]

    def fetch_pr(self, repo, number, base_ref):
        F.git(repo, "fetch", "--quiet", "origin", "+feature:refs/remotes/pr/head", f"+{base_ref}:refs/remotes/pr/base")

    def post_review(self, number, commit_id, body, event, comments):
        FakeGitHub.posted.append({"commit_id": commit_id, "body": body, "event": event, "comments": comments})
        return {"id": 99, "html_url": f"{PR_URL}#pullrequestreview-99"}

    def review_requests(self):
        return FakeGitHub.settings.get("requests", [])

    def review_threads(self, number):
        return {"state": "open", "merged": False, "threads": [
            {"resolved": True, "path": "calc/ops.py", "line": 2, "comments": [{"author": "me", "body": "nit", "review_id": 99}]},
            {"resolved": False, "path": "calc/ops.py", "line": 5, "comments": [
                {"author": "me", "body": "q", "review_id": 99}, {"author": "alice", "body": "good point, will do", "review_id": 100}]},
            {"resolved": False, "path": "x.py", "line": 1, "comments": [{"author": "bob", "body": "other review", "review_id": 5}]}]}

    def graphql(self, query, variables=None):
        return {"user": {"contributionsCollection": {"pullRequestReviewContributions": {"nodes": [
            {"pullRequestReview": {"body": "lgtm, one nit", "comments": {"nodes": [
                {"body": "nit: rename this to parse_price?"}, {"body": "```py\ncode\n```"}]}}}]}},
            "issueComments": {"nodes": [{"body": "why not reuse the helper here", "isMinimized": False},
                                        {"body": "Great work — this is a comprehensive change!", "isMinimized": False}]}}}


REVIEW = {
    "intent": "Fixes add(), which returned one too many.",
    "summary": "Looks right — the off-by-one is gone and test_add passes now.",
    "comments": [{"path": "calc/ops.py", "line": 2, "body": "nit: could use a test for negatives too", "severity": "nit"},
                 {"path": "calc/text.py", "line": 1, "body": "shout() has the same kind of bug, separate PR?",
                  "severity": "question"}],
    "risk": "low", "risk_reasons": ["one-line fix covered by test_add"], "checked": ["calc/ops.py", "ran the tests"],
}


class ReviewPolicy(ScriptedPolicy):
    """Plays every role from the system prompt. `review` may be a dict, or a dict of pass name -> dict."""
    review, confirm, seen = REVIEW, False, []

    def __init__(self):
        super().__init__([])

    def reset(self, system, task):
        ReviewPolicy.seen.append((system, task))
        self._i, out = 0, None
        if system.startswith(R.REVIEW_PROMPT):
            rv = ReviewPolicy.review
            if "general" not in rv and "intent" not in rv:     # per-pass reviews
                rv = next(v for k, v in rv.items() if R.PASSES[k] in system)
            out = (R.REVIEW_FILE, rv)
        elif system.startswith(R.VERIFY_PROMPT):
            out = (R.VERIFY_FILE, {"confirmed": ReviewPolicy.confirm, "evidence": "ran scratch_verify_x.py: " + ("wrong" if ReviewPolicy.confirm else "fine")})
        elif system.startswith(R.EDITOR_PROMPT):
            texts = []
            for note, text in re.findall(r"\[\d+\] \(([^)]*)\)\n(.*?)(?=\n\n\[\d+\] \(|\Z)", task, re.S):
                text = text.replace(" — ", ", ")
                texts.append(("is this actually a problem? " + text) if "confirmed" in note else text)
            out = (R.VOICE_FILE, {"texts": texts})
        self._steps = [("write", Action("create_file", {"path": out[0], "content": json.dumps(out[1])}))] if out else []


@pytest.fixture
def pr(tmp_path):
    bare, work = make_pr_remote(tmp_path)
    FakeGitHub.posted, FakeGitHub.settings = [], {}
    ReviewPolicy.review, ReviewPolicy.confirm, ReviewPolicy.seen = REVIEW, False, []
    runner = R.ReviewRunner(R.ReviewStore(tmp_path / "reviews"), backend="local",
                            policy_factory=lambda model: ReviewPolicy(),
                            forge_factory=lambda ref, wd: FakeGitHub(ref, wd, bare))
    return runner, bare, work


def _wait(r, timeout=120):
    t0 = time.time()
    while r.status not in R.TERMINAL:
        assert time.time() - t0 < timeout, f"stuck in {r.status}: {r.events[-5:]}"
        time.sleep(0.1)


def _review(runner, **kw):
    r = runner.submit(R.ReviewConfig.from_dict({"pr_url": PR_URL, "profile": False, **kw}))
    _wait(r)
    return r


# ---- the basic flow --------------------------------------------------------------------------
def test_low_risk_pr_is_approved_in_your_voice_and_documented(pr):
    runner, _, _ = pr
    r = _review(runner, trust_required=0)
    assert r.status == "posted", (r.error, r.events[-5:])
    assert r.signals["tests"]["fixed"] == ["tests/test_ops.py::test_add"] and r.signals["tests"]["new_failures"] == []
    assert r.signals["coverage"]["covered"] == r.signals["coverage"]["lines"] == 1
    assert all(x["ok"] for x in r.risk["rules"]), [x for x in r.risk["rules"] if not x["ok"]]
    [p] = FakeGitHub.posted
    assert p["event"] == "APPROVE" and p["commit_id"] == r.repo["head_sha"]
    assert p["comments"] == [{"path": "calc/ops.py", "line": 2, "side": "RIGHT", "body": "nit: could use a test for negatives too"}]
    assert "`calc/text.py`:1: shout() has the same kind of bug" in p["body"]     # not a diff line: moved to the body
    assert "—" not in p["body"] and r.voice == {"tells_before": 1, "edited": True, "tells_after": 0}
    sysprompt, task = next((s, t) for s, t in ReviewPolicy.seen if s.startswith(R.REVIEW_PROMPT))
    assert "in their own voice" in sysprompt and "Never use: em dashes" in sysprompt
    assert "Linked issue #3: add() is off by one" in task and "bob: can we also check sub()?" in task   # context (#4)
    assert "Recent history of the changed files" in task and r.category == "code"
    assert r.cost["usage"] == {} or r.cost["usage"].get("calls", 0) == 0          # scripted: nothing paid
    report = (runner.store.dir(r) / "report.md").read_text()
    for part in ("## What the PR is for", "Fixes add()", "## What was checked", "fixed: tests/test_ops.py::test_add",
                 "Coverage of added lines: 1/1", "Linked issues: #3", "## Risk",
                 "| Small: at most 200 lines and 10 files | pass |", "## Decision", "Posted as APPROVE", "## Review text (as posted)"):
        assert part in report, part


def test_failing_ci_or_own_pr_only_comments_and_explains(pr):
    runner, _, _ = pr
    FakeGitHub.settings = {"checks": [{"name": "ci", "state": "failure", "url": ""}], "author": "me"}
    r = _review(runner, trust_required=0)
    assert r.status == "posted" and FakeGitHub.posted[0]["event"] == "COMMENT"
    failed = {x["rule"] for x in r.risk["rules"] if not x["ok"]}
    assert failed == {"CI is green", "Not your own PR (GitHub doesn't let you approve those)"}
    assert r.decision["why"].startswith("not low risk; failed: ") and "CI is green (ci not passing)" in r.decision["why"]
    assert set(r.decision["would_approve_if"]) == failed


def test_ci_failing_on_the_base_too_is_not_blamed_on_the_pr(pr):
    runner, _, _ = pr
    FakeGitHub.settings = {"checks": [{"name": "test", "state": "failure", "url": ""}, {"name": "lint", "state": "success", "url": ""}],
                           "base_checks": [{"name": "test", "state": "failure", "url": ""}]}
    r = _review(runner, mode="draft")
    ci = next(x for x in r.risk["rules"] if x["rule"] == "CI is green")
    assert ci["ok"] and "test fail on the base too" in ci["detail"] and r.decision["event"] == "APPROVE"
    FakeGitHub.settings["base_checks"] = []                  # fails only with the PR: its fault
    r = _review(runner, mode="draft")
    assert not next(x for x in r.risk["rules"] if x["rule"] == "CI is green")["ok"]


def test_draft_mode_waits_lets_you_edit_then_posts(pr):
    runner, _, _ = pr
    r = _review(runner, mode="draft")
    assert r.status == "ready" and FakeGitHub.posted == [] and r.decision["event"] == "APPROVE"
    runner.edit(r, summary="lgtm", comments=[{"index": 1, "drop": True}, {"index": 0, "body": "nit: add a negative case"}],
                event="COMMENT")
    runner.post(r, wait=True)
    assert r.status == "posted"
    assert FakeGitHub.posted == [{"commit_id": r.repo["head_sha"], "body": "lgtm", "event": "COMMENT",
                                  "comments": [{"path": "calc/ops.py", "line": 2, "side": "RIGHT", "body": "nit: add a negative case"}]}]
    with pytest.raises(ValueError):
        runner.post(r)                       # never posts twice


def test_new_commits_after_review_make_it_stale(pr):
    runner, _, work = pr
    r = _review(runner, mode="draft")
    push_commit(work)
    runner.post(r, wait=True)
    assert r.status == "stale" and FakeGitHub.posted == []
    with pytest.raises(ValueError, match="run the review again"):
        runner.post(r)


def test_closed_pr_is_not_reviewed(pr):
    runner, _, _ = pr
    FakeGitHub.settings = {"state": "closed"}
    r = _review(runner)
    assert r.status == "failed" and "only open PRs" in r.error and FakeGitHub.posted == []


# ---- #2 learning from you ----------------------------------------------------------------------
def test_auto_post_waits_until_trust_is_earned(pr):
    runner, _, _ = pr
    for i in range(2):
        r = _review(runner, trust_required=2)          # mode auto, but not trusted yet
        assert r.status == "ready" and f"{i} of 2 drafts" in r.held
        runner.post(r, wait=True)                      # posted unchanged
        assert r.learned["unchanged"] and r.learned["streak"] == i + 1
    r = _review(runner, trust_required=2)
    assert r.status == "posted" and r.held is None and len(FakeGitHub.posted) == 3


def test_edits_become_voice_samples_and_dropped_comments_are_avoided(pr):
    runner, _, _ = pr
    r = _review(runner, mode="draft")
    runner.edit(r, comments=[{"index": 0, "body": "nit: negatives too pls"}, {"index": 1, "drop": True}])
    runner.post(r, wait=True)
    assert r.learned == {"unchanged": False, "edited": 1, "dropped": 1, "summary_edited": False,
                         "event_changed": None, "new_voice_samples": 1, "streak": 0}
    assert runner.voice.get()["samples"][0] == "nit: negatives too pls"
    assert runner.feedback.repo("acme/calc")["dropped"][0]["body"].startswith("shout() has the same kind of bug")
    ReviewPolicy.seen = []
    _review(runner, mode="draft")
    sysprompt, task = next((s, t) for s, t in ReviewPolicy.seen if s.startswith(R.REVIEW_PROMPT))
    assert "nit: negatives too pls" in sysprompt                                   # your words as an example
    assert "deleted these comments before posting" in task and "shout() has the same kind of bug" in task


def test_outcome_reads_what_happened(pr):
    runner, _, _ = pr
    r = _review(runner, trust_required=0)
    o = runner.outcome(r)
    assert (o["resolved"], o["replied"], o["open"], o["pr_state"]) == (1, 1, 0, "open")
    assert o["threads"][1]["last_reply"] == "good point, will do"
    assert "## What happened after posting" in (runner.store.dir(r) / "report.md").read_text()


def test_outcome_counts_comments_whose_code_changed_as_addressed(pr):
    runner, _, work = pr
    r = _review(runner, trust_required=0)
    o = runner.outcome(r)
    assert o["code_checked"] and o["addressed"] == 0 and [t["code_changed"] for t in o["threads"]] == [False, False]
    push_commit(work)                                    # rewrites line 2: both comments are within 3 lines of it
    o = runner.outcome(r)
    assert [(t["line"], t["status"]) for t in o["threads"]] == [(2, "addressed"), (5, "addressed")]
    assert o["addressed"] == 2 and o["resolved"] == 0
    assert runner._code_changed(r, [{"path": "calc/ops.py", "line": 30}, {"path": "calc/text.py", "line": 1}]) == \
        {("calc/ops.py", 30): False, ("calc/text.py", 1): False}             # far away / another file
    from coding_agent.pipeline.rl_review import outcome_reward
    assert outcome_reward(o) > outcome_reward({**o, "threads": [{**t, "status": "resolved"} for t in o["threads"]]})


# ---- #3 fewer, verified comments ---------------------------------------------------------------
BUG = {"path": "calc/ops.py", "line": 2, "body": "this breaks for floats", "severity": "blocking", "claim": "bug",
       "evidence": "eyeballed it"}


def test_unconfirmed_bug_claim_becomes_a_question(pr):
    runner, _, _ = pr
    ReviewPolicy.review = {**REVIEW, "comments": [BUG]}
    r = _review(runner, mode="draft")
    [c] = r.comments
    assert (c["severity"], c["verified"], c["was"]) == ("question", False, "blocking")
    assert c["body"].startswith("is this actually a problem?")                   # rephrased by the editor
    assert "No blocking comments" not in [x["rule"] for x in r.risk["rules"] if not x["ok"]]
    assert r.decision["event"] == "APPROVE"


def test_confirmed_bug_claim_blocks_approval(pr):
    runner, _, _ = pr
    ReviewPolicy.review, ReviewPolicy.confirm = {**REVIEW, "comments": [BUG]}, True
    r = _review(runner, mode="draft")
    assert r.comments[0]["severity"] == "blocking" and r.comments[0]["verified"] is True
    assert r.decision["event"] == "COMMENT" and "No blocking comments" in r.decision["would_approve_if"]


def test_specialist_passes_are_merged(pr):
    runner, _, _ = pr
    base = {k: v for k, v in REVIEW.items() if k != "comments"}
    ReviewPolicy.review = {
        "correctness": {**base, "comments": [{**BUG, "severity": "suggestion", "claim": "other", "line": 2}]},
        "tests": {**base, "risk": "medium", "comments": [{"path": "calc/ops.py", "line": 3, "body": "no test for 0",
                                                          "severity": "blocking", "claim": "other"}]},
        "security": {**base, "comments": [{"path": "calc/text.py", "line": 1, "body": "unrelated", "severity": "nit"}]}}
    r = _review(runner, mode="draft", passes=R.THOROUGH)
    assert [(c["line"], c["severity"], c["pass"]) for c in r.comments] == [(3, "blocking", "tests"), (1, "nit", "security")]
    assert r.risk["level"] == "medium"
    assert sum(s.startswith(R.REVIEW_PROMPT) for s, _ in ReviewPolicy.seen) == 3


# ---- #4/#5 context, coverage, categories, settings ---------------------------------------------
def test_pure_helpers():
    diff = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,4 @@\n a\n-b\n+B\n+C\n c\n"
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")
    assert R.diff_lines(diff) == {"x.py": {1, 2, 3, 4}} and R.diff_lines(diff, added_only=True) == {"x.py": {2, 3}}
    assert R.sensitive(["src/app.py", "requirements-dev.txt", "app/auth/login.py", "db/migrations/0001.py"]) == [
        "requirements-dev.txt", "app/auth/login.py", "db/migrations/0001.py"]
    assert R.sensitive(["Makefile", "billing/x.py"], extra=["billing/*"], allow=["Makefile"]) == ["billing/x.py"]
    req = "--- a/requirements.txt\n+++ b/requirements.txt\n@@ -1,2 +1,2 @@\n-requests==2.31.0\n+requests==2.31.1\n flask==3.0.0\n"
    assert R.classify(["requirements.txt"], req, "bump") == "deps-patch"
    assert R.classify(["requirements.txt"], req.replace("2.31.1", "2.32.0"), "bump") == "code"
    assert R.classify(["README.md", "docs/x.md"], "", "docs") == "docs" and R.classify(["a.py"], "", "Revert x") == "revert"
    assert R.linked_issues("Fixes #12, closes #3 and see #9") == [3, 12]
    assert R.coverage_cmd("python -m pytest -q") == "python -m coverage run --data-file=.git/repofix.coverage -m pytest -q"
    assert R.coverage_cmd("make test") is None
    assert V.tells("Great job! This PR introduces a robust fix — nice.") == [
        "AI vocabulary", "PR-description voice", "em dash", "praise padding"]
    assert V.tells("nit: rename this?") == []
    assert V.clean_samples(["ok", "> quoted\nwhy not reuse it?", "```x```", "Great work!", "why not reuse it?"]) == ["why not reuse it?"]
    with pytest.raises(ValueError):
        F.parse_pr_url("https://github.com/acme/calc/issues/7")


def test_coverage_of_counts_unimported_modules_as_unrun():
    cov = {"files": {"a.py": {"executed_lines": [1, 2], "missing_lines": [3]}}}
    out = R.coverage_of(cov, {"a.py": {2, 3, 9}, "tests/test_a.py": {1}, "b.py": {5, 6}})
    assert out == {"ratio": 0.25, "covered": 1, "lines": 4,
                   "files": {"a.py": {"covered": 1, "lines": 2}, "b.py": {"covered": 0, "lines": 2}}}


def test_rules_use_repo_settings_categories_and_daily_cap(pr):
    runner, _, _ = pr
    r = R.Review(id="x", config=R.ReviewConfig(pr_url=PR_URL), me="me", comments=[], category="deps-patch",
                 pr={"state": "open", "author": "bob", "additions": 2, "deletions": 2, "files": [{"filename": "requirements.txt"}]},
                 signals={"ci": {"checks": [{"name": "ci", "state": "success"}]}, "tests": {"ran": True, "new_failures": []}},
                 risk={"level": "low"})
    assert all(x["ok"] for x in R.risk_rules(r, R.DEFAULT_SETTINGS))             # patch bump: deps allowed, no coverage needed
    r.category = "code"
    bad = {x["rule"] for x in R.risk_rules(r, R.DEFAULT_SETTINGS) if not x["ok"]}
    assert bad == {"No sensitive files (CI, dependencies, Docker, migrations, auth, secrets)", "The tests run the changed code"}
    runner.set_settings("acme/calc", {"max_lines": 1, "sensitive_allow": "requirements.txt", "min_coverage": 0})
    assert runner.settings("acme/calc")["sensitive_allow"] == ["requirements.txt"]
    # daily cap: one approval already today
    FakeGitHub.settings = {}
    runner.set_settings("acme/calc", {"max_lines": 200, "daily_approve_cap": 1})
    _review(runner, trust_required=0)
    r2 = _review(runner, trust_required=0)
    assert [p["event"] for p in FakeGitHub.posted] == ["APPROVE", "COMMENT"]
    assert "daily approval cap (1)" in r2.decision["why"]


# ---- #6 automation -----------------------------------------------------------------------------
def test_rereview_focuses_on_what_changed(pr):
    runner, _, work = pr
    first = _review(runner, trust_required=0)
    push_commit(work)
    ReviewPolicy.review = {**REVIEW, "addressed": [0, 7]}
    ReviewPolicy.seen = []
    second = runner.rereview(first)
    _wait(second)
    assert second.config.previous == first.id and second.delta["prev_head"] == first.repo["head_sha"]
    assert second.delta["addressed"] == [0] and second.delta["files"] == ["calc/ops.py"]
    task = next(t for s, t in ReviewPolicy.seen if s.startswith(R.REVIEW_PROMPT))
    assert "This is a re-review" in task and "-    return a + b\n+    return b + a" in task


def test_watcher_reviews_requests_once_and_rereviews_new_commits(pr, tmp_path):
    runner, _, work = pr
    w = Watcher(runner, tmp_path / "watch.json")
    w.configure({"enabled": True, "mode": "auto"})
    FakeGitHub.settings = {"requests": [PR_URL]}
    [rid] = w.poll()
    r = runner.store.get(rid)
    _wait(r)
    assert r.config.source == "watch" and r.config.mode == "auto"
    assert w.poll() == []                                    # same head: nothing new
    runner.post(r, wait=True)                                # (held: trust not earned) you post it
    FakeGitHub.settings = {"requests": []}                   # GitHub drops the request once reviewed
    push_commit(work)
    [rid2] = w.poll()
    r2 = runner.store.get(rid2)
    _wait(r2)
    assert r2.config.previous == r.id and "re-review after new commits" in w.get()["log"][-1]["msg"]


def test_cost_tracking_per_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("REPOFIX_LLM_CACHE", "on")         # conftest turns it off for tests
    monkeypatch.setenv("REPOFIX_LLM_CACHE_PATH", str(tmp_path / "c.sqlite"))
    from anthropic.types import Message, Usage
    resp = Message.model_construct(id="m1", content=[], model="claude-opus-5-5", role="assistant", stop_reason="end_turn",
                                   type="message", usage=Usage(input_tokens=100, output_tokens=20))

    def call():
        return llm_cache.cached_call("t", {"model": "claude-opus-5-5", "temperature": 0, "q": 1}, lambda: resp)
    with llm_cache.track() as u:
        call()
        call()                                               # second is a cache hit: free
        other = threading.Thread(target=call)
        other.start()
        other.join()                                         # other threads don't count
    assert (u["calls"], u["cached_calls"], u["input"], u["output"]) == (1, 1, 100, 20)


def test_env_cache_key_follows_dependencies(tmp_path):
    (tmp_path / "requirements.txt").write_text("requests==2.31.0\n")
    a = env_cache_key(tmp_path, None)
    (tmp_path / "app.py").write_text("print(1)\n")
    assert env_cache_key(tmp_path, None) == a                # code changes don't matter
    (tmp_path / "requirements.txt").write_text("requests==2.31.1\n")
    assert env_cache_key(tmp_path, None) != a and env_cache_key(tmp_path, "pip install x") != env_cache_key(tmp_path, None)


# ---- #1 benchmark ------------------------------------------------------------------------------
def test_benchmark_scores_recall_and_false_approvals(tmp_path, monkeypatch):
    bare = make_remote(tmp_path)
    src = tmp_path / "bench_src"
    subprocess.run(["git", "clone", "-q", str(bare), str(src)], check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
    anchor = "def sub(a, b):\n    return a - b\n"
    cases = [
        {"id": "neg", "kind": "buggy", "title": "BUGGY add neg", "repo": str(src), "base_sha": sha,
         "edits": [{"path": "calc/ops.py", "old": anchor, "new": anchor + "\n\ndef neg(a):\n    return a * 1\n"}],
         "bugs": [{"path": "calc/ops.py", "match": "return a * 1"}]},
        {"id": "doc", "kind": "clean", "title": "docs", "repo": str(src), "base_sha": sha,
         "edits": [{"path": "README.md", "content": "# calc\n"}]},
    ]

    class BenchPolicy(ScriptedPolicy):
        def __init__(self):
            super().__init__([])

        def reset(self, system, task):
            self._i = 0
            if system.startswith(R.REVIEW_PROMPT):
                buggy = "BUGGY" in task
                rv = {"intent": "x", "summary": "lgtm" if not buggy else "neg() doesn't negate",
                      "comments": [{"path": "calc/ops.py", "line": 9, "body": "returns a, not -a", "severity": "blocking"}] if buggy else [],
                      "risk": "high" if buggy else "low"}
                self._steps = [("w", Action("create_file", {"path": R.REVIEW_FILE, "content": json.dumps(rv)}))]
            else:
                self._steps = []
    monkeypatch.chdir(tmp_path)                              # relative output dir, like the CLI default
    s = B.run_bench(cases, model="m", out=Path("out"), backend="local", passes=["general"], verify=False,
                    voice=None, policy_factory=lambda m: BenchPolicy(), workers=2)
    assert (s["recall_pct"], s["false_approve_pct"], s["clean_approve_pct"], s["errors"]) == (100.0, 0.0, 100.0, 0)
    res = json.loads((tmp_path / "out" / "results.json").read_text())["results"]
    assert {x["id"]: x["event"] for x in res} == {"neg": "COMMENT", "doc": "APPROVE"}
    assert "Bug recall (%) | 100.0" in (tmp_path / "out" / "summary.md").read_text()


# ---- HTTP --------------------------------------------------------------------------------------
def test_http_reviews_voice_repos_and_watch(pr, tmp_path):
    runner, _, _ = pr
    httpd = serve("127.0.0.1", 0, jobs_dir=str(tmp_path / "jobs"), backend="local", reviews=runner)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, html, _ = _req(f"{base}/reviews")
        assert code == 200 and b"Review PRs" in html and _req(f"{base}/app.css")[0] == 200
        assert _req(f"{base}/api/reviews", "POST", {"pr_url": "https://github.com/acme/calc/issues/7"})[0] == 400
        code, body, _ = _req(f"{base}/api/reviews", "POST", {"pr_url": PR_URL, "profile": False, "mode": "draft"})
        rid = json.loads(body)["id"]
        _wait(runner.store.get(rid))
        r = json.loads(_req(f"{base}/api/reviews/{rid}")[1])
        assert r["status"] == "ready" and r["intent"].startswith("Fixes add()")
        assert b"## Decision" in _req(f"{base}/api/reviews/{rid}/report.md")[1]
        assert json.loads(_req(f"{base}/api/reviews/{rid}/post", "POST", {})[1])["status"] in ("posting", "posted")
        _wait(runner.store.get(rid))
        assert json.loads(_req(f"{base}/api/reviews/{rid}/outcome", "POST", {})[1])["outcome"]["resolved"] == 1
        repos = json.loads(_req(f"{base}/api/reviews/repos")[1])
        assert repos[0]["slug"] == "acme/calc" and repos[0]["streak"] == 1
        s = json.loads(_req(f"{base}/api/reviews/repos/acme/calc", "POST", {"max_lines": 50})[1])
        assert s["max_lines"] == 50
        w = json.loads(_req(f"{base}/api/reviews/watch", "POST", {"interval": 120, "repos": "acme/calc"})[1])
        assert w["interval"] == 120 and w["repos"] == ["acme/calc"] and not w["enabled"]
        code, v, _ = _req(f"{base}/api/voice/refresh", "POST", {})
        v = json.loads(v)
        assert code == 200 and v["login"] == "me"
        assert v["samples"][-3:] == ["why not reuse the helper here", "nit: rename this to parse_price?", "lgtm, one nit"]
    finally:
        httpd.shutdown()
