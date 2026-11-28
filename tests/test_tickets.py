"""Linear / Jira tickets: parsing references, fetching (fake HTTP), and feature jobs built from them."""
import json
import urllib.error

import pytest

from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import jobs as J
from coding_agent.web import tickets as T
from test_web import RecordingForge, _wait, make_remote

JIRA = "https://acme.atlassian.net"


@pytest.fixture
def no_trackers(monkeypatch):
    for k in ("LINEAR_API_KEY", "JIRA_BASE_URL", "JIRA_API_TOKEN", "JIRA_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


# ---- parsing ---------------------------------------------------------------------------------
def test_parse_urls(no_trackers):
    no_trackers.setenv("JIRA_BASE_URL", JIRA)
    assert T.parse_ref("https://linear.app/acme/issue/eng-123/add-dark-mode") == ("linear", "ENG-123")
    assert T.parse_ref(f"{JIRA}/browse/PROJ-45") == ("jira", "PROJ-45")
    assert T.parse_ref(f"{JIRA}/jira/software/projects/PROJ/boards/1?selectedIssue=PROJ-9") == ("jira", "PROJ-9")


def test_jira_credentials_only_go_to_the_configured_host(no_trackers):
    no_trackers.setenv("JIRA_BASE_URL", JIRA)
    with pytest.raises(T.TicketError, match="credentials are only sent"):
        T.parse_ref("https://acme.atlassian.net.evil.example/browse/PROJ-1")


def test_bare_keys_need_exactly_one_tracker(no_trackers):
    with pytest.raises(T.TicketError, match="no ticket tracker"):
        T.parse_ref("ENG-1")
    no_trackers.setenv("LINEAR_API_KEY", "lin_api_x")
    assert T.parse_ref("eng-1") == ("linear", "ENG-1")
    no_trackers.setenv("JIRA_BASE_URL", JIRA)
    no_trackers.setenv("JIRA_API_TOKEN", "t")
    with pytest.raises(T.TicketError, match="ambiguous"):
        T.parse_ref("ENG-1")
    with pytest.raises(T.TicketError, match="not a ticket"):
        T.parse_ref("add dark mode")
    with pytest.raises(T.TicketError, match="isn't a Linear or Jira issue"):
        T.parse_ref("https://github.com/a/b/issues/3")


# ---- fetching (fake HTTP) --------------------------------------------------------------------
class FakeOpener:
    def __init__(self, body=None, error=None):
        self.body, self.error, self.reqs = body, error, []

    def __call__(self, req, timeout=0):
        self.reqs.append(req)
        if self.error:
            raise self.error
        body = json.dumps(self.body).encode()
        return type("R", (), {"read": lambda s: body, "__enter__": lambda s: s, "__exit__": lambda s, *a: None})()


def test_fetch_linear(no_trackers):
    no_trackers.setenv("LINEAR_API_KEY", "lin_api_secret")
    op = FakeOpener({"data": {"issue": {
        "identifier": "ENG-123", "title": "Add mul()", "description": "We need multiplication.",
        "url": "https://linear.app/acme/issue/ENG-123", "labels": {"nodes": [{"name": "feature"}]},
        "comments": {"nodes": [{"body": "also  handle\nfloats", "createdAt": "2026-11-02", "user": {"name": "Sam"}},
                               {"body": "first", "createdAt": "2026-11-01", "user": {"name": "Ana"}}]}}}})
    t = T.fetch("https://linear.app/acme/issue/ENG-123/add-mul", op)
    req = op.reqs[0]
    assert req.full_url == T.LINEAR_API and req.get_header("Authorization") == "lin_api_secret"
    assert json.loads(req.data)["variables"] == {"id": "ENG-123"}
    assert (t.provider, t.key, t.title, t.labels) == ("linear", "ENG-123", "Add mul()", ["feature"])
    assert t.comments == ["Ana: first", "Sam: also handle floats"]   # oldest first, whitespace collapsed
    text = t.text()
    assert text.startswith("ENG-123: Add mul()\n\nhttps://linear.app/acme/issue/ENG-123\n\nWe need multiplication.")
    assert "Comments on the ticket:\n- Ana: first" in text


def test_fetch_linear_reports_graphql_errors(no_trackers):
    no_trackers.setenv("LINEAR_API_KEY", "lin_api_x")
    with pytest.raises(T.TicketError, match="Entity not found"):
        T.fetch("ENG-9", FakeOpener({"data": {"issue": None}, "errors": [{"message": "Entity not found"}]}))


def test_fetch_jira_cloud_and_server_auth(no_trackers):
    no_trackers.setenv("JIRA_BASE_URL", JIRA + "/")
    no_trackers.setenv("JIRA_API_TOKEN", "tok")
    body = {"key": "PROJ-45", "fields": {"summary": "Export as CSV", "description": "h2. Goal\nCSV export.",
                                         "issuetype": {"name": "Story"}, "labels": ["export"],
                                         "comment": {"comments": [{"author": {"displayName": "Lee"}, "body": "UTF-8"}]}}}
    op = FakeOpener(body)
    t = T.fetch("PROJ-45", op)
    assert op.reqs[0].full_url.startswith(f"{JIRA}/rest/api/2/issue/PROJ-45?fields=")
    assert op.reqs[0].get_header("Authorization") == "Bearer tok"          # Server / DC personal token
    assert (t.key, t.title, t.issue_type, t.url) == ("PROJ-45", "Export as CSV", "Story", f"{JIRA}/browse/PROJ-45")
    assert t.comments == ["Lee: UTF-8"]
    no_trackers.setenv("JIRA_EMAIL", "me@acme.test")
    op = FakeOpener(body)
    T.fetch("PROJ-45", op)
    assert op.reqs[0].get_header("Authorization").startswith("Basic ")    # Cloud: email + API token


def test_fetch_http_errors_are_readable(no_trackers):
    no_trackers.setenv("JIRA_BASE_URL", JIRA)
    no_trackers.setenv("JIRA_API_TOKEN", "tok")
    err = urllib.error.HTTPError(JIRA, 404, "nope", {}, None)
    with pytest.raises(T.TicketError, match="no such ticket"):
        T.fetch("PROJ-1", FakeOpener(error=err))


# ---- config ----------------------------------------------------------------------------------
def test_feature_config_validation():
    with pytest.raises(ValueError, match="needs a ticket or a description"):
        J.JobConfig.from_dict({"repo_url": "x", "kind": "feature"})
    with pytest.raises(ValueError, match="unknown kind"):
        J.JobConfig.from_dict({"repo_url": "x", "kind": "refactor"})
    cfg = J.JobConfig.from_dict({"repo_url": "x", "kind": "feature", "feature_description": " Add mul ",
                                 "bug_description": "ignored"})
    assert cfg.single_task and cfg.feature_description == "Add mul" and cfg.bug_description is None
    assert J.JobConfig.from_dict({"repo_url": "x", "ticket": "ENG-1"}).single_task
    assert not J.JobConfig.from_dict({"repo_url": "x", "ticket": "  "}).single_task


def test_submit_rejects_a_bad_ticket_before_creating_a_job(tmp_path, no_trackers):
    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: None)
    with pytest.raises(T.TicketError, match="no ticket tracker"):
        runner.submit(J.JobConfig(repo_url=str(tmp_path), kind="feature", ticket="ENG-1"))
    assert runner.store.list() == []


# ---- feature jobs ----------------------------------------------------------------------------
TICKET = T.Ticket("linear", "ENG-7", "Add mul()", "calc.ops needs mul(a, b).", "https://linear.app/acme/issue/ENG-7")
MUL_TEST = "from calc.ops import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n"


WEAK_TEST = "def test_mul():\n    assert 3 * 4 == 12\n"   # passes with or without mul()
LOW_RISK = {"intent": "adds mul", "summary": "Does what the ticket asks.", "comments": [], "risk": "low",
            "risk_reasons": ["small, tested"], "checked": ["ran the tests"]}


class FeaturePolicy(ScriptedPolicy):
    """Adds mul() (or a wrong one), a test for it, and a scratch file that must not ship. As the
    review agent (its system prompt says so), it writes `review` as its verdict."""
    def __init__(self, impl="a * b", write_test=True, test=MUL_TEST, review=None):
        super().__init__([])
        self.impl, self.write_test, self.test = impl, write_test, test
        self.review = LOW_RISK if review is None else review

    tasks: list = []
    review_tasks: list = []

    def reset(self, system, task):
        if "You review a change before it becomes a pull request" in system:
            FeaturePolicy.review_tasks.append(task)
            content = json.dumps(self.review) if self.review else "not json"
            self._steps = [("verdict", Action("create_file", {"path": "scratch_pr_review.json", "content": content})),
                           ("done", Action("submit", {}))]
            self._i = 0
            return
        FeaturePolicy.tasks.append(task)
        steps = [("add", Action("str_replace", {"path": "calc/ops.py", "old_str": "def sub(a, b):",
                                                "new_str": f"def mul(a, b):\n    return {self.impl}\n\n\ndef sub(a, b):"})),
                 ("scratch", Action("create_file", {"path": "scratch_try.py", "content": "print(1)\n"}))]
        if self.write_test:
            steps.append(("test", Action("create_file", {"path": "tests/test_mul.py", "content": self.test})))
        self._steps = steps + [("done", Action("submit", {}))]
        self._i = 0


REPORTS: list = []


def _feature_runner(tmp_path, reporter=None, **policy):
    RecordingForge.opened, FeaturePolicy.tasks, FeaturePolicy.review_tasks = [], [], []
    REPORTS.clear()

    def record(ticket, body):
        REPORTS.append((ticket, body))
        return {"commented": True, "moved_to": "In Review"}
    return J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda model: FeaturePolicy(**policy),
                       forge_factory=lambda ref, wd: RecordingForge(ref, wd),
                       ticket_fetcher=lambda ref: TICKET, ticket_reporter=reporter or record)


def test_feature_from_ticket_ships_its_tests_and_links_the_ticket(tmp_path):
    runner = _feature_runner(tmp_path)
    job = runner.submit(J.JobConfig.from_dict({"repo_url": str(make_remote(tmp_path)), "kind": "feature",
                                               "ticket": "ENG-7", "feature_description": "Keep it pure.",
                                               "auto_pr": True, "profile": False}))
    _wait(job)
    assert job.status == "done", job.error
    assert job.ticket["key"] == "ENG-7" and "passed_ids" in job.baseline
    [bug] = job.bugs
    assert (bug.id, bug.source, bug.title) == ("f1", "feature", "ENG-7: Add mul()")
    [task] = FeaturePolicy.tasks
    assert "calc.ops needs mul(a, b)." in task and "Notes from the user:\nKeep it pure." in task
    assert "Add tests that cover the new behavior" in task
    assert "tests/test_mul.py" in bug.patch and "scratch_try.py" not in bug.patch
    v = bug.verification
    assert v["new_tests"] == {"tests/test_mul.py::test_mul": True} and v["new_failures"] == []
    assert bug.status == "implemented"
    [pr] = RecordingForge.opened                                 # auto_pr: implemented features get a PR
    assert pr["title"] == "ENG-7: Add mul()" and pr["branch"].startswith("repo-fix/ENG-7-")
    assert "## Ticket" in pr["body"] and "[ENG-7](https://linear.app/acme/issue/ENG-7)" in pr["body"]
    assert "✅ `tests/test_mul.py::test_mul` (fails without the change)" in pr["body"] and "## Bug report" not in pr["body"]
    assert v["tests_check"] == {"ran": True, "fail_on_base": {"tests/test_mul.py::test_mul": True}, "n_fail_on_base": 1}
    # the review agent saw the request, the diff and the checks; its verdict is in the PR
    [rtask] = FeaturePolicy.review_tasks
    assert "calc.ops needs mul(a, b)." in rtask and "def mul(a, b):" in rtask and "New tests: tests/test_mul.py::test_mul" in rtask
    assert bug.code_review["risk"] == "low" and bug.code_review["blocking"] == 0
    assert "## Review agent" in pr["body"] and "risk **low**" in pr["body"]
    # the ticket heard about the PR
    [(ticket, comment)] = REPORTS
    assert ticket.key == "ENG-7" and "https://example.test/pr/1" in comment and "Result: implemented." in comment
    assert "1 of them fail without the change" in comment and "Review agent: risk low" in comment
    assert job.ticket["updates"][0]["moved_to"] == "In Review"


def test_feature_without_tests_is_unverified_and_gets_no_auto_pr(tmp_path):
    runner = _feature_runner(tmp_path, write_test=False)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature",
                                    feature_description="Add mul(a, b) to calc.ops", auto_pr=True, profile=False))
    _wait(job)
    [bug] = job.bugs
    assert (bug.title, bug.status, bug.verification["new_tests"]) == ("Add mul(a, b) to calc.ops", "unverified", {})
    assert RecordingForge.opened == [] and "adds no tests" in J._pr_body(job, bug)


def test_feature_whose_own_test_fails_is_failed_not_regressed(tmp_path):
    runner = _feature_runner(tmp_path, impl="a + b")
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature", ticket="ENG-7", profile=False))
    _wait(job)
    [bug] = job.bugs
    assert bug.verification["new_tests"] == {"tests/test_mul.py::test_mul": False}
    assert bug.verification["new_failures"] == [] and bug.status == "failed"


def test_bug_from_a_ticket(tmp_path):
    runner = _feature_runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), ticket="ENG-7", profile=False))
    _wait(job)
    [bug] = job.bugs
    assert (bug.source, bug.title) == ("described", "Fix ENG-7: Add mul()")
    assert "tests/test_mul.py" not in bug.patch          # bug fixes still never ship test edits
    assert "passed_ids" not in job.baseline and "Find and fix the underlying bug" in bug.problem_statement


def test_new_tests_that_pass_without_the_change_dont_count(tmp_path):
    runner = _feature_runner(tmp_path, test=WEAK_TEST)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature", ticket="ENG-7",
                                    auto_pr=True, profile=False))
    _wait(job)
    [bug] = job.bugs
    assert bug.verification["new_tests"] == {"tests/test_mul.py::test_mul": True}
    assert bug.verification["tests_check"]["n_fail_on_base"] == 0
    assert bug.status == "unverified" and RecordingForge.opened == []      # no automatic PR
    assert "doesn't test it" in J._pr_body(job, bug)


@pytest.mark.parametrize("review,why", [
    ({**LOW_RISK, "risk": "medium", "comments": [{"path": "calc/ops.py", "line": 1, "body": "mul ignores floats",
                                                  "severity": "blocking", "claim": "other"}]}, "blocking"),
    ({**LOW_RISK, "risk": "high"}, "high risk"),
    ({}, "no review written"),
])
def test_review_agent_can_stop_the_automatic_pr(tmp_path, review, why):
    runner = _feature_runner(tmp_path, review=review)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature", ticket="ENG-7",
                                    auto_pr=True, profile=False))
    _wait(job)
    [bug] = job.bugs
    assert bug.status == "implemented" and RecordingForge.opened == [] and REPORTS == [], why
    assert bug.code_review.get("error") if not review else bug.code_review["risk"] == review["risk"]
    runner.open_pr(job, bug, wait=True)                                    # the user can still open it
    assert len(RecordingForge.opened) == 1 and len(REPORTS) == 1


def test_review_and_ticket_update_can_be_turned_off(tmp_path):
    runner = _feature_runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature", ticket="ENG-7",
                                    auto_pr=True, profile=False, review=False, ticket_update=False))
    _wait(job)
    [bug] = job.bugs
    assert FeaturePolicy.review_tasks == [] and bug.code_review == {}
    assert len(RecordingForge.opened) == 1 and REPORTS == [] and "updates" not in job.ticket


def test_a_ticket_update_failure_doesnt_lose_the_pr(tmp_path):
    def broken(ticket, body):
        raise T.TicketError("couldn't comment on Linear ticket ENG-7: the token was rejected")
    runner = _feature_runner(tmp_path, reporter=broken)
    job = runner.submit(J.JobConfig(repo_url=str(make_remote(tmp_path)), kind="feature", ticket="ENG-7",
                                    auto_pr=True, profile=False))
    _wait(job)
    [bug] = job.bugs
    assert bug.pr["state"] == "open" and "token was rejected" in job.ticket["updates"][0]["error"]


def test_split_patch():
    patch = ("diff --git a/calc/ops.py b/calc/ops.py\n+x\n"
             "diff --git a/tests/test_mul.py b/tests/test_mul.py\n+y\n"
             "diff --git a/pkg/thing_test.py b/pkg/thing_test.py\n+z\n")
    src, tests = J.split_patch(patch)
    assert src == "diff --git a/calc/ops.py b/calc/ops.py\n+x\n"
    assert "tests/test_mul.py" in tests and "thing_test.py" in tests and "calc/ops.py" not in tests


# ---- writing back to the tracker (fake HTTP) -------------------------------------------------
class SeqOpener:
    def __init__(self, *bodies):
        self.bodies, self.reqs = list(bodies), []

    def __call__(self, req, timeout=0):
        self.reqs.append(req)
        body = json.dumps(self.bodies.pop(0)).encode()
        return type("R", (), {"read": lambda s: body, "__enter__": lambda s: s, "__exit__": lambda s, *a: None})()


def test_report_to_linear_comments_and_moves_to_review(no_trackers):
    no_trackers.setenv("LINEAR_API_KEY", "lin_api_x")
    t = T.Ticket("linear", "ENG-7", "Add mul()", id="uuid-7", state="Todo", review_state={"id": "st-r", "name": "In Review"})
    op = SeqOpener({"data": {"commentCreate": {"success": True}}}, {"data": {"issueUpdate": {"success": True}}})
    assert T.report(t, "PR: https://x/pr/1", opener=op) == {"commented": True, "moved_to": "In Review"}
    sent = [json.loads(r.data) for r in op.reqs]
    assert "commentCreate" in sent[0]["query"] and sent[0]["variables"] == {"id": "uuid-7", "body": "PR: https://x/pr/1"}
    assert "issueUpdate" in sent[1]["query"] and sent[1]["variables"] == {"id": "uuid-7", "s": "st-r"}
    already = T.Ticket("linear", "ENG-7", "t", id="u", state="In Review", review_state={"id": "st-r", "name": "In Review"})
    op = SeqOpener({"data": {"commentCreate": {"success": True}}})
    assert T.report(already, "hi", opener=op)["moved_to"] is None and len(op.reqs) == 1


def test_linear_fetch_finds_the_review_state(no_trackers):
    no_trackers.setenv("LINEAR_API_KEY", "lin_api_x")
    states = [{"id": "a", "name": "Review later", "type": "backlog"}, {"id": "b", "name": "In Review", "type": "started"},
              {"id": "c", "name": "Done", "type": "completed"}]
    op = SeqOpener({"data": {"issue": {"id": "u1", "identifier": "ENG-1", "title": "t", "state": {"name": "Todo"},
                                       "team": {"states": {"nodes": states}}}}})
    t = T.fetch("ENG-1", op)
    assert (t.id, t.state, t.review_state) == ("u1", "Todo", {"id": "b", "name": "In Review"})


def test_report_to_jira_uses_a_review_transition(no_trackers):
    no_trackers.setenv("JIRA_BASE_URL", JIRA)
    no_trackers.setenv("JIRA_API_TOKEN", "tok")
    t = T.Ticket("jira", "PROJ-4", "Export", state="In Progress")
    op = SeqOpener({}, {"transitions": [{"id": "11", "name": "Done", "to": {"name": "Done"}},
                                        {"id": "21", "name": "Ready for review", "to": {"name": "Code Review"}}]}, {})
    assert T.report(t, "PR opened", opener=op) == {"commented": True, "moved_to": "Code Review"}
    (c, g, p) = op.reqs
    assert (c.get_method(), c.full_url, json.loads(c.data)) == ("POST", f"{JIRA}/rest/api/2/issue/PROJ-4/comment", {"body": "PR opened"})
    assert (g.get_method(), g.full_url) == ("GET", f"{JIRA}/rest/api/2/issue/PROJ-4/transitions")
    assert json.loads(p.data) == {"transition": {"id": "21"}}
    op = SeqOpener({}, {"transitions": [{"id": "11", "name": "Done", "to": {"name": "Done"}}]})
    assert T.report(t, "PR opened", opener=op)["moved_to"] is None          # no review state: comment only
