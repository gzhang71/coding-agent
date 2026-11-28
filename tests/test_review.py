"""PR review agent: fake GitHub over a local remote, scripted reviewer / editor agents."""
import json
import subprocess
import time
import urllib.request

import pytest

from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import forge as F
from coding_agent.web import review as R
from coding_agent.web import voice as V
from coding_agent.web.server import serve
from test_web import G, make_remote, _req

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
        return {"title": "Fix add() off-by-one", "body": "add() returned a+b+1.", "state": s.get("state", "open"),
                "draft": False, "merged": False, "user": {"login": s.get("author", "alice")},
                "html_url": PR_URL, "base": {"ref": "main"}, "head": {"ref": "feature", "sha": self._sha("feature")},
                "additions": 1, "deletions": 1}

    def pr_files(self, number):
        return [{"filename": "calc/ops.py", "status": "modified", "additions": 1, "deletions": 1}]

    def checks(self, sha):
        return FakeGitHub.settings.get("checks", [{"name": "ci", "state": "success", "url": ""}])

    def fetch_pr(self, repo, number, base_ref):
        F.git(repo, "fetch", "--quiet", "origin", "+feature:refs/remotes/pr/head", f"+{base_ref}:refs/remotes/pr/base")

    def post_review(self, number, commit_id, body, event, comments):
        FakeGitHub.posted.append({"commit_id": commit_id, "body": body, "event": event, "comments": comments})
        return {"id": 99, "html_url": f"{PR_URL}#pullrequestreview-99"}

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
    review = REVIEW
    seen = []

    def __init__(self):
        super().__init__([])

    def reset(self, system, task):
        ReviewPolicy.seen.append((system, task))
        self._i = 0
        if system.startswith(R.REVIEW_PROMPT):
            self._steps = [("write", Action("create_file", {"path": R.REVIEW_FILE, "content": json.dumps(ReviewPolicy.review)}))]
        elif system.startswith(R.EDITOR_PROMPT):
            texts = [ReviewPolicy.review["summary"].replace(" — ", ", ")] + [c["body"] for c in ReviewPolicy.review["comments"]]
            self._steps = [("edit", Action("create_file", {"path": R.VOICE_FILE, "content": json.dumps({"texts": texts})}))]
        else:
            self._steps = []


@pytest.fixture
def pr(tmp_path):
    bare, work = make_pr_remote(tmp_path)
    FakeGitHub.posted, FakeGitHub.settings, ReviewPolicy.review, ReviewPolicy.seen = [], {}, REVIEW, []
    runner = R.ReviewRunner(R.ReviewStore(tmp_path / "reviews"), backend="local",
                            policy_factory=lambda model: ReviewPolicy(),
                            forge_factory=lambda ref, wd: FakeGitHub(ref, wd, bare))
    return runner, bare, work


def _wait(r, timeout=120):
    t0 = time.time()
    while r.status not in R.TERMINAL:
        assert time.time() - t0 < timeout, f"stuck in {r.status}: {r.events[-5:]}"
        time.sleep(0.1)


def test_low_risk_pr_is_approved_in_your_voice_and_documented(pr):
    runner, _, _ = pr
    r = runner.submit(R.ReviewConfig.from_dict({"pr_url": PR_URL, "profile": False}))
    _wait(r)
    assert r.status == "posted", (r.error, r.events[-5:])
    assert r.signals["tests"]["fixed"] == ["tests/test_ops.py::test_add"] and r.signals["tests"]["new_failures"] == []
    assert all(x["ok"] for x in r.risk["rules"]), [x for x in r.risk["rules"] if not x["ok"]]
    [p] = FakeGitHub.posted
    assert p["event"] == "APPROVE" and p["commit_id"] == r.repo["head_sha"]
    assert p["comments"] == [{"path": "calc/ops.py", "line": 2, "side": "RIGHT", "body": "nit: could use a test for negatives too"}]
    assert "`calc/text.py`:1: shout() has the same kind of bug" in p["body"]     # not a diff line: moved to the body
    assert "—" not in p["body"] and r.voice == {"tells_before": 1, "edited": True, "tells_after": 0}
    review_prompt = next(s for s, _ in ReviewPolicy.seen if s.startswith(R.REVIEW_PROMPT))
    assert "in their own voice" in review_prompt and "Never use: em dashes" in review_prompt
    report = (runner.store.dir(r) / "report.md").read_text()
    for part in ("## What the PR is for", "Fixes add()", "## What was checked", "fixed: tests/test_ops.py::test_add",
                 "## Risk", "| Small: at most 200 lines and 10 files | pass |", "## Decision", "APPROVE",
                 "Posted as APPROVE", "## Review text (as posted)"):
        assert part in report, part


def test_failing_ci_or_own_pr_only_comments(pr):
    runner, _, _ = pr
    FakeGitHub.settings = {"checks": [{"name": "ci", "state": "failure", "url": ""}], "author": "me"}
    r = runner.submit(R.ReviewConfig(pr_url=PR_URL, profile=False))
    _wait(r)
    assert r.status == "posted" and FakeGitHub.posted[0]["event"] == "COMMENT"
    failed = {x["rule"] for x in r.risk["rules"] if not x["ok"]}
    assert failed == {"CI is green", "Not your own PR (GitHub doesn't let you approve those)"}
    assert r.decision["why"].startswith("not low risk; failed: ") and "CI is green (ci not passing)" in r.decision["why"]


def test_blocking_comment_and_sensitive_file_block_approval(pr):
    runner, _, _ = pr
    ReviewPolicy.review = {**REVIEW, "comments": [{**REVIEW["comments"][0], "severity": "blocking"}]}
    r = R.Review(id="x", config=R.ReviewConfig(pr_url=PR_URL), me="me", comments=ReviewPolicy.review["comments"],
                 pr={"state": "open", "author": "bob", "additions": 3, "deletions": 0,
                     "files": [{"filename": ".github/workflows/ci.yml"}]},
                 signals={"ci": {"checks": [{"name": "ci", "state": "success"}]}, "tests": {"ran": True, "new_failures": []}},
                 risk={"level": "low"})
    bad = {x["rule"] for x in R.risk_rules(r) if not x["ok"]}
    assert bad == {"No blocking comments", "No sensitive files (CI, dependencies, Docker, migrations, auth, secrets)"}


def test_draft_mode_waits_lets_you_edit_then_posts(pr):
    runner, _, _ = pr
    r = runner.submit(R.ReviewConfig(pr_url=PR_URL, profile=False, mode="draft"))
    _wait(r)
    assert r.status == "ready" and FakeGitHub.posted == [] and r.decision["event"] == "APPROVE"
    runner.edit(r, summary="lgtm", comments=[{"index": 1, "drop": True}, {"index": 0, "body": "nit: add a negative case"}],
                event="COMMENT")
    assert [c["body"] for c in r.comments] == ["nit: add a negative case"] and r.decision["why"] == "changed by you"
    runner.post(r, wait=True)
    assert r.status == "posted"
    assert FakeGitHub.posted == [{"commit_id": r.repo["head_sha"], "body": "lgtm", "event": "COMMENT",
                                  "comments": [{"path": "calc/ops.py", "line": 2, "side": "RIGHT", "body": "nit: add a negative case"}]}]
    with pytest.raises(ValueError):
        runner.post(r)                       # never posts twice


def test_new_commits_after_review_make_it_stale(pr):
    runner, _, work = pr
    r = runner.submit(R.ReviewConfig(pr_url=PR_URL, profile=False, mode="draft"))
    _wait(r)
    (work / "calc" / "ops.py").write_text("def add(a, b):\n    return b + a\n\n\ndef sub(a, b):\n    return a - b\n")
    subprocess.run(G + ["commit", "-qam", "more"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "feature"], cwd=work, check=True)
    runner.post(r, wait=True)
    assert r.status == "stale" and FakeGitHub.posted == []
    with pytest.raises(ValueError, match="run the review again"):
        runner.post(r)


def test_closed_pr_is_not_reviewed(pr):
    runner, _, _ = pr
    FakeGitHub.settings = {"state": "closed"}
    r = runner.submit(R.ReviewConfig(pr_url=PR_URL, profile=False))
    _wait(r)
    assert r.status == "failed" and "only open PRs" in r.error and FakeGitHub.posted == []


def test_pure_helpers():
    diff = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,4 @@\n a\n-b\n+B\n+C\n c\n"
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")
    assert R.diff_lines(diff) == {"x.py": {1, 2, 3, 4}}
    assert R.sensitive(["src/app.py", "requirements-dev.txt", "app/auth/login.py", "db/migrations/0001.py"]) == [
        "requirements-dev.txt", "app/auth/login.py", "db/migrations/0001.py"]
    assert V.tells("Great job! This PR introduces a robust fix — nice.") == [
        "AI vocabulary", "PR-description voice", "em dash", "praise padding"]
    assert V.tells("nit: rename this?") == []
    assert V.clean_samples(["ok", "> quoted\nwhy not reuse it?", "```x```", "Great work!", "why not reuse it?"]) == ["why not reuse it?"]
    with pytest.raises(ValueError):
        F.parse_pr_url("https://github.com/acme/calc/issues/7")


def test_http_reviews_and_voice(pr, tmp_path):
    runner, _, _ = pr
    import threading
    httpd = serve("127.0.0.1", 0, jobs_dir=str(tmp_path / "jobs"), backend="local", reviews=runner)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, html, _ = _req(f"{base}/reviews")
        assert code == 200 and b"Review PRs" in html
        assert _req(f"{base}/api/reviews", "POST", {"pr_url": "https://github.com/acme/calc/issues/7"})[0] == 400
        code, body, _ = _req(f"{base}/api/reviews", "POST", {"pr_url": PR_URL, "profile": False, "mode": "draft"})
        rid = json.loads(body)["id"]
        _wait(runner.store.get(rid))
        r = json.loads(_req(f"{base}/api/reviews/{rid}")[1])
        assert r["status"] == "ready" and r["intent"].startswith("Fixes add()")
        code, md, _ = _req(f"{base}/api/reviews/{rid}/report.md")
        assert code == 200 and b"## Decision" in md
        assert json.loads(_req(f"{base}/api/reviews/{rid}/post", "POST", {})[1])["status"] in ("posting", "posted")
        code, v, _ = _req(f"{base}/api/voice/refresh", "POST", {})
        v = json.loads(v)
        assert code == 200 and v["login"] == "me"
        assert v["samples"] == ["why not reuse the helper here", "nit: rename this to parse_price?", "lgtm, one nit"]
        v = json.loads(_req(f"{base}/api/voice", "POST", {"notes": "terse"})[1])
        assert v["notes"] == "terse" and len(v["samples"]) == 3
    finally:
        httpd.shutdown()
