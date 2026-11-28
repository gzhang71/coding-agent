"""Web app: URL parsing, pytest parsing, full job pipeline against a local git remote, HTTP API."""
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import analysis as A
from coding_agent.web import forge as F
from coding_agent.web import profile as P
from coding_agent.web import jobs as J
from coding_agent.web.server import serve

G = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


# ---- parsing ---------------------------------------------------------------------------------
@pytest.mark.parametrize("url,slug", [
    ("https://github.com/psf/requests", "psf/requests"),
    ("https://github.com/psf/requests.git", "psf/requests"),
    ("git@github.com:psf/requests.git", "psf/requests"),
    ("https://github.com/a-b/c.d/", "a-b/c.d"),
])
def test_parse_github_urls(url, slug):
    ref = F.parse_repo_url(url)
    assert ref.is_github and ref.slug == slug and ref.url == f"https://github.com/{slug}.git"


def test_local_paths_become_absolute(tmp_path, monkeypatch):
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path)
    assert F.parse_repo_url("repo").url == str(tmp_path.resolve() / "repo")


def test_parse_other_urls():
    assert not F.parse_repo_url("https://gitlab.com/a/b.git").is_github
    with pytest.raises(ValueError):
        F.parse_repo_url("rm -rf /")


PYTEST_OUT = """\
F.E
=================================== FAILURES ===================================
__________________________________ test_add ___________________________________
    def test_add():
>       assert add(2, 2) == 4
E       assert 5 == 4
tests/test_calc.py:4: AssertionError
_____________________________ TestX.test_method ______________________________
E   ValueError: boom
==================================== ERRORS ====================================
_________________ ERROR collecting tests/test_broken.py _________________
ImportError: nope
=========================== short test summary info ============================
PASSED tests/test_calc.py::test_sub
FAILED tests/test_calc.py::test_add - assert 5 == 4
FAILED tests/test_calc.py::TestX::test_method - ValueError: boom
ERROR tests/test_broken.py - ImportError: nope
SKIPPED [1] tests/test_calc.py:9: why
"""


def test_parse_pytest_and_sections():
    r = J.parse_pytest(PYTEST_OUT, 1)
    assert r.passed == {"tests/test_calc.py::test_sub"}
    assert r.failed == {"tests/test_calc.py::test_add", "tests/test_calc.py::TestX::test_method", "tests/test_broken.py"}
    s = J.failure_sections(PYTEST_OUT)
    assert "assert 5 == 4" in J._section_for("tests/test_calc.py::test_add", s)
    assert "boom" in J._section_for("tests/test_calc.py::TestX::test_method", s)
    assert "ImportError" in J._section_for("tests/test_broken.py", s)


def test_pytest_cmd_quotes_ids():
    assert J.pytest_cmd("python -m pytest -q", ["t.py::a b"]).endswith("'t.py::a b'")
    assert "-rA" in J.pytest_cmd("python -m pytest -q")


def test_job_config_clamps():
    c = J.JobConfig.from_dict({"repo_url": "x", "max_bugs": 999, "workers": 0, "sources": ["bogus"], "branch": "",
                               "analyze": False})
    assert (c.max_bugs, c.workers, c.sources, c.branch) == (50, 1, ["tests"], None)
    assert J.JobConfig.from_dict({"repo_url": "x", "sources": []}).sources == []   # analysis only


# ---- full pipeline on a local remote ---------------------------------------------------------
@pytest.fixture
def remote(tmp_path):
    return make_remote(tmp_path)


def make_remote(tmp_path):
    """Bare 'origin' with two independent bugs (two failing test files) and one passing test."""
    src = tmp_path / "src"
    (src / "calc").mkdir(parents=True)
    (src / "tests").mkdir()
    (src / "calc" / "__init__.py").write_text("")
    (src / "calc" / "ops.py").write_text("def add(a, b):\n    return a + b + 1\n\n\ndef sub(a, b):\n    return a - b\n")
    (src / "calc" / "text.py").write_text("def shout(s):\n    return s.lower() + '!'\n")
    (src / "tests" / "test_ops.py").write_text(
        "from calc.ops import add, sub\n\ndef test_add():\n    assert add(2, 2) == 4\n\n"
        "def test_sub():\n    assert sub(3, 1) == 2\n")
    (src / "tests" / "test_text.py").write_text(
        "from calc.text import shout\n\ndef test_shout():\n    assert shout('hi') == 'HI!'\n")
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=src, check=True)
    subprocess.run(G + ["add", "-A"], cwd=src, check=True)
    subprocess.run(G + ["commit", "-qm", "init"], cwd=src, check=True)
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(src), str(bare)], check=True)
    return bare


FIXES = {
    "test_ops.py": ("calc/ops.py", "return a + b + 1", "return a + b"),
    "test_text.py": ("calc/text.py", "s.lower()", "s.upper()"),
}


class FixingPolicy(ScriptedPolicy):
    """Reads the task, applies the matching fix (or a wrong one for `sabotage`), runs tests, submits."""
    def __init__(self, sabotage=()):
        super().__init__([])
        self.sabotage = set(sabotage)

    def reset(self, system, task):
        steps = []
        for test_file, (path, old, new) in FIXES.items():
            if test_file in task:
                if test_file in self.sabotage:
                    path, old, new = "calc/ops.py", "return a - b", "return b - a"   # breaks test_sub
                steps += [("look", Action("view_file", {"path": path})),
                          ("fix", Action("str_replace", {"path": path, "old_str": old, "new_str": new}))]
        steps += [("verify", Action("bash", {"command": "python -m pytest -q -p no:cacheprovider"})),
                  ("done", Action("submit", {}))]
        self._steps = steps
        self._i = 0


class RecordingForge(F.LocalForge):
    can_open_prs = True
    opened = []

    def open_pr(self, repo, branch, base, title, body):
        self.push(repo, branch)
        RecordingForge.opened.append({"branch": branch, "base": base, "title": title, "body": body})
        return F.PullRequest(len(RecordingForge.opened), f"https://example.test/pr/{len(RecordingForge.opened)}", branch)


def _runner(tmp_path, sabotage=()):
    RecordingForge.opened = []
    return J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local",
                       policy_factory=lambda model: FixingPolicy(sabotage),
                       forge_factory=lambda ref, wd: RecordingForge(ref, wd))


def _wait(job, until=("done", "failed", "cancelled"), timeout=120):
    t0 = time.time()
    while job.status not in until:
        assert time.time() - t0 < timeout, f"stuck in {job.status}: {job.events[-5:]}"
        time.sleep(0.1)


def test_job_finds_fixes_verifies_and_opens_prs(tmp_path, remote):
    runner = _runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(remote), workers=2))
    _wait(job)
    assert job.status == "done", job.error
    assert job.repo["base_branch"] == "main" and job.baseline["passed"] == 1
    assert sorted(job.baseline["failed"]) == ["tests/test_ops.py::test_add", "tests/test_text.py::test_shout"]
    assert [b.tests for b in job.bugs] == [["tests/test_ops.py::test_add"], ["tests/test_text.py::test_shout"]]
    assert all(b.status == "verified" for b in job.bugs), [(b.status, b.error) for b in job.bugs]
    assert "tests/" not in "".join(b.patch for b in job.bugs)   # fixes never touch tests
    assert any(e["msg"].startswith("step 2: str_replace") for e in job.events)

    for b in job.bugs:
        runner.open_pr(job, b, wait=True)
    assert all(b.pr["state"] == "open" for b in job.bugs), [b.pr for b in job.bugs]
    assert len(RecordingForge.opened) == 2 and RecordingForge.opened[0]["base"] == "main"
    assert "✅ `tests/test_ops.py::test_add`" in RecordingForge.opened[0]["body"]
    # each PR branch landed on the remote, based on the original commit, with only its own fix
    for b in job.bugs:
        files = subprocess.run(["git", "diff", "--name-only", "main", b.pr["branch"]], cwd=remote,
                               capture_output=True, text=True, check=True).stdout.split()
        assert files == [FIXES[b.tests[0].split("/")[1].split("::")[0]][0]]
    # the workspace is back on the base branch, clean
    ws = runner.store.dir(job) / "repo"
    assert subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True).stdout == ""


def test_regression_is_caught_and_not_auto_pr(tmp_path, remote):
    runner = _runner(tmp_path, sabotage={"test_text.py"})
    job = runner.submit(J.JobConfig(repo_url=str(remote), auto_pr=True))
    _wait(job)
    st = {b.tests[0].split("::")[0]: b for b in job.bugs}
    assert st["tests/test_ops.py"].status == "verified" and st["tests/test_ops.py"].pr["state"] == "open"
    bad = st["tests/test_text.py"]
    assert bad.status == "regressed" and "tests/test_ops.py::test_sub" in bad.verification["new_failures"]
    assert bad.pr is None and len(RecordingForge.opened) == 1   # auto_pr only for verified fixes


def test_clean_repo_reports_no_bugs(tmp_path, remote):
    work = tmp_path / "w"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True)
    (work / "calc" / "ops.py").write_text("def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n")
    (work / "calc" / "text.py").write_text("def shout(s):\n    return s.upper() + '!'\n")
    subprocess.run(G + ["commit", "-qam", "fix"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=work, check=True)
    job = _runner(tmp_path).submit(J.JobConfig(repo_url=str(remote)))
    _wait(job)
    assert job.status == "done" and job.bugs == [] and "no bugs found" in job.events[-1]["msg"]


DESCRIPTION = "shout() lowercases its input\n\ncalc.text.shout('hi') returns 'hi!' instead of 'HI!' (see test_text.py)."


def test_described_bug_is_the_only_bug(tmp_path, remote):
    runner = _runner(tmp_path)
    job = runner.submit(J.JobConfig.from_dict({"repo_url": str(remote), "bug_description": "  " + DESCRIPTION + "\n"}))
    _wait(job)
    assert job.status == "done", job.error
    assert job.baseline["passed"] == 1 and len(job.baseline["failed"]) == 2   # baseline still measured
    [bug] = job.bugs                                                           # failing tests not turned into bugs
    assert (bug.source, bug.title, bug.tests) == ("described", "Fix: shout() lowercases its input", [])
    assert bug.problem_statement.startswith(DESCRIPTION)
    assert bug.status == "unverified" and bug.verification["new_failures"] == [], bug.error
    runner.open_pr(job, bug, wait=True)
    pr = RecordingForge.opened[0]
    assert pr["title"] == bug.title and "## Bug report" in pr["body"] and "> shout() lowercases" in pr["body"]


def test_described_bug_without_runnable_suite(tmp_path, remote):
    runner = _runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(remote), bug_description=DESCRIPTION, test_cmd="false"))
    _wait(job)
    assert job.status == "done", job.error
    assert "unavailable" in job.baseline
    [bug] = job.bugs
    assert bug.status == "unverified" and bug.verification["skipped"]
    assert "not checked for regressions" in J._pr_body(job, bug)


def test_bug_description_validation():
    assert J.JobConfig.from_dict({"repo_url": "x", "bug_description": "   "}).bug_description is None
    with pytest.raises(ValueError, match="too long"):
        J.JobConfig.from_dict({"repo_url": "x", "bug_description": "a" * (J.MAX_DESCRIPTION + 1)})


FINDINGS = [
    {"title": "add() is off by one", "description": "add(2, 2) returns 5 (see test_ops.py).",
     "location": "calc/ops.py:add", "evidence": "python -c ... -> 5"},
    {"title": "shout() lowercases", "description": "shout('hi') returns 'hi!' (see test_text.py).",
     "location": "calc/text.py:shout"},
    {"title": "sub() argument order", "description": "sub might swap its arguments."},
    {"title": "", "description": "malformed: no title"},
]
VERDICTS = {
    "add() is off by one": {"real": True, "reproduced": True, "confidence": "high", "reasoning": "ran it"},
    "shout() lowercases": {"real": True, "reproduced": False, "confidence": "low", "reasoning": "unsure"},
    "sub() argument order": {"real": False, "reproduced": False, "confidence": "high", "reasoning": "sub is fine"},
}


class RolePolicy(FixingPolicy):
    """Analyst writes FINDINGS, reviewer writes the matching VERDICT, fixer behaves like FixingPolicy."""
    def reset(self, system, task):
        if system == A.ANALYST_PROMPT:
            self._steps, self._i = [("report", Action("create_file", {
                "path": A.FINDINGS_FILE, "content": json.dumps(FINDINGS)}))], 0
        elif system == A.REVIEWER_PROMPT:
            verdict = next(v for t, v in VERDICTS.items() if f"Title: {t}" in task)
            self._steps, self._i = [("verdict", Action("create_file", {
                "path": A.REVIEW_FILE, "content": json.dumps(verdict)}))], 0
        else:
            super().reset(system, task)


def _analysis_runner(tmp_path, sabotage=()):
    RecordingForge.opened = []
    return J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local",
                       policy_factory=lambda model: RolePolicy(sabotage),
                       forge_factory=lambda ref, wd: RecordingForge(ref, wd))


def test_analysis_reviews_fixes_high_confidence_and_waits_on_the_rest(tmp_path, remote):
    runner = _analysis_runner(tmp_path)
    # sources=["issues"] (unsupported locally): only the analysis agent produces bugs
    job = runner.submit(J.JobConfig(repo_url=str(remote), sources=["issues"]))
    _wait(job)
    assert job.status == "done", job.error
    assert len(job.baseline["failed"]) == 2                     # baseline measured even without "tests"
    by = {b.title: b for b in job.bugs}
    assert set(by) == set(VERDICTS) and all(b.source == "analysis" for b in job.bugs)   # malformed one dropped

    high = by["add() is off by one"]
    assert high.status == "unverified" and high.review["reproduced"] and high.patch
    assert high.pr["state"] == "open"                           # fixed and PR'd without asking
    body = RecordingForge.opened[0]["body"]
    assert RecordingForge.opened[0]["title"] == "Fix: add() is off by one"
    assert "Found by the analysis agent" in body and "Location: calc/ops.py:add" in body and "high confidence" in body

    low, rejected = by["shout() lowercases"], by["sub() argument order"]
    assert (low.status, low.patch, low.pr) == ("needs_review", "", None)
    assert rejected.status == "rejected" and rejected.review["real"] is False
    assert len(RecordingForge.opened) == 1
    assert "2 finding(s) waiting for your review" in job.events[-1]["msg"]

    runner.approve(job, low, wait=True)
    assert low.status == "unverified" and low.pr["state"] == "open", (low.status, low.error, low.pr)
    assert "the user chose to fix it" in RecordingForge.opened[1]["body"]
    runner.dismiss(job, rejected)
    assert rejected.status == "dismissed"
    with pytest.raises(ValueError):
        runner.approve(job, rejected)


def test_high_confidence_fix_that_breaks_a_test_gets_no_pr(tmp_path, remote):
    runner = _analysis_runner(tmp_path, sabotage={"test_ops.py"})
    job = runner.submit(J.JobConfig(repo_url=str(remote), sources=["issues"]))
    _wait(job)
    high = next(b for b in job.bugs if b.title == "add() is off by one")
    assert high.status == "regressed" and high.pr is None
    assert RecordingForge.opened == []


def test_unreviewed_findings_go_to_the_user_after_restart(tmp_path, remote):
    store = J.JobStore(tmp_path / "jobs")
    job = store.create(J.JobConfig(repo_url=str(remote)))
    job.status = "analyzing"
    job.bugs = [J.Bug(id="a1", title="t", source="analysis", problem_statement="p", status="reviewing")]
    store.save(job)
    reloaded = J.JobStore(tmp_path / "jobs").get(job.id)
    assert reloaded.status == "failed" and reloaded.bugs[0].status == "needs_review"


LINT_PY = """import pathlib, sys
rc = 0
for arg in sys.argv[1:]:
    files = [arg] if arg != "." else [str(p) for p in pathlib.Path(".").rglob("*.py")
                                     if ".git" not in p.parts and p.name != "lint.py" and not p.name.startswith("scratch_")]
    for f in files:
        for i, line in enumerate(open(f), 1):
            if "TODO" in line:
                print(f"{f}:{i}:1: X001 TODO left in code")
                rc = 1
sys.exit(rc)
"""
PROFILE = {
    "checks": [{"name": "todo-lint", "kind": "lint", "command": "python lint.py {files}", "source": "Makefile"},
               {"name": "missing-tool", "command": "no-such-linter {files}"},
               {"name": "no-placeholder", "command": "python lint.py ."}],
    "install": ["ruff==0.6.9", "x; rm -rf /"],
    "rules": ["Keep functions small"],
    "sources": ["Makefile"],
}


def make_lint_remote(tmp_path):
    """make_remote plus a TODO linter and one pre-existing violation in calc/text.py."""
    bare = make_remote(tmp_path)
    work = tmp_path / "lintwork"
    subprocess.run(["git", "clone", "-q", str(bare), str(work)], check=True)
    (work / "lint.py").write_text(LINT_PY)
    (work / "Makefile").write_text("lint:\n\tpython lint.py .\n")
    (work / "calc" / "text.py").write_text("# TODO tidy this module\ndef shout(s):\n    return s.lower() + '!'\n")
    subprocess.run(G + ["add", "-A"], cwd=work, check=True)
    subprocess.run(G + ["commit", "-qm", "lint"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=work, check=True)
    return bare


class LintPolicy(FixingPolicy):
    """Profile agent writes PROFILE; the ops fix leaves a TODO (a new violation); the cleanup
    episode removes it unless `stubborn`."""
    tasks = []

    def __init__(self, stubborn=False):
        super().__init__()
        self.stubborn = stubborn

    def reset(self, system, task):
        LintPolicy.tasks.append(task)
        if system == P.PROFILE_PROMPT:
            self._steps, self._i = [("profile", Action("create_file", {
                "path": P.PROFILE_FILE, "content": json.dumps(PROFILE)}))], 0
            return
        if "adds these new violations" in task:
            self._steps = [] if self.stubborn else [("clean", Action("str_replace", {
                "path": "calc/ops.py", "old_str": "  # TODO check", "new_str": ""}))]
            self._i = 0
            return
        super().reset(system, task)
        self._steps = [(t, Action(a.tool, {**a.args, "new_str": a.args["new_str"] + "  # TODO check"}))
                       if a.tool == "str_replace" and a.args.get("path") == "calc/ops.py" else (t, a)
                       for t, a in self._steps]


def _lint_runner(tmp_path, stubborn=False):
    RecordingForge.opened, LintPolicy.tasks = [], []
    return J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local",
                       policy_factory=lambda model: LintPolicy(stubborn),
                       forge_factory=lambda ref, wd: RecordingForge(ref, wd))


def test_profile_baseline_and_gate_with_cleanup_retry(tmp_path):
    remote = make_lint_remote(tmp_path)
    runner = _lint_runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False, auto_pr=True,
                                    user_rules="- Never use print for logging\n\n* Keep PRs small"))
    _wait(job)
    assert job.status == "done", job.error
    prof = job.profile
    assert [c["name"] for c in prof["checks"]] == ["todo-lint"]          # broken + placeholder-less dropped
    assert prof["checks"][0]["baseline"] == {**prof["checks"][0]["baseline"], "status": "violations", "violations": 1}
    assert prof["install"] == ["ruff==0.6.9"] and any("rm -rf" in d for d in prof["dropped"])
    assert any("missing-tool: does not run" in d for d in prof["dropped"])
    assert prof["user_rules"] == ["Never use print for logging", "Keep PRs small"]

    fixer_task = next(t for t in LintPolicy.tasks if "test_ops.py" in t and "adds these" not in t)
    assert "Never use print for logging" in fixer_task and "Keep functions small" in fixer_task
    assert "`python lint.py {files}`" in fixer_task

    by = {b.tests[0].split("::")[0]: b for b in job.bugs}
    ops, text = by["tests/test_ops.py"], by["tests/test_text.py"]
    assert ops.lint["passed"] and ops.lint["retried"] and "TODO" not in ops.patch     # cleaned up on retry
    assert any("X001" in t for t in LintPolicy.tasks if "adds these new violations" in t)
    assert text.lint["passed"] and "retried" not in text.lint     # the existing TODO in text.py isn't blamed
    assert ops.status == text.status == "verified"
    assert len(RecordingForge.opened) == 2
    assert "no new violations in the changed files" in RecordingForge.opened[0]["body"]


def test_gate_blocks_auto_pr_when_violations_remain(tmp_path):
    remote = make_lint_remote(tmp_path)
    runner = _lint_runner(tmp_path, stubborn=True)
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False, auto_pr=True))
    _wait(job)
    ops = next(b for b in job.bugs if b.tests[0].startswith("tests/test_ops.py"))
    assert ops.status == "verified" and not ops.lint["passed"] and ops.lint["retried"]
    assert ops.lint["checks"][0]["new"] == ["calc/ops.py:2:1: X001 TODO left in code"]
    assert ops.pr is None and [o["title"] for o in RecordingForge.opened] == [
        b.title for b in job.bugs if b is not ops]
    assert "**new violations in the changed files**" in J._pr_body(job, ops)


def test_profile_is_cached_per_repo_with_user_rules(tmp_path):
    remote = make_lint_remote(tmp_path)
    runner = _lint_runner(tmp_path)
    first = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False, user_rules="Use type hints"))
    _wait(first)
    LintPolicy.tasks = []
    second = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    _wait(second)
    assert any("using the repo's profile and memory from registration" in e["msg"] for e in second.events)
    assert not any("Build the profile" in t for t in LintPolicy.tasks)   # profiled once, at registration
    assert second.profile["user_rules"] == ["Use type hints"]
    assert [c["name"] for c in second.profile["checks"]] == ["todo-lint"]


def test_compare_ignores_line_shifts_and_handles_per_file_tools():
    check = {"name": "x"}
    before = {"a.py": (1, "a.py:3:1: E1 bad\na.py:9:5: E2 worse")}
    after = {"a.py": (1, "a.py:5:1: E1 bad\na.py:11:5: E2 worse\na.py:12:1: E1 bad")}
    # one more E1; shifted lines are ignored, and since either E1 could be the new one, both are named
    assert P.compare(check, ["a.py"], before, after) == ["a.py: E1 bad (1 more than before; now at lines 5, 12)"]
    assert P.compare(check, ["new.py"], {}, {"new.py": (1, "would reformat new.py")}) == [
        "new.py: x fails: would reformat new.py"]
    assert P.compare(check, ["a.py"], {"a.py": (1, "would reformat a.py")}, {"a.py": (1, "would reformat a.py")}) == []
    assert P.compare(check, ["a.py"], {}, {"a.py": (127, "bash: ruff: command not found")}) == []
    assert P.changed_files("--- a/x.py\n+++ b/x.py\n--- a/y.py\n+++ /dev/null\n") == ["x.py"]
    assert P.parse_user_rules("- a\n\n * b \n") == ["a", "b"]


def test_bad_model_fails_fast(tmp_path, remote):
    def boom(model):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=boom)
    job = runner.submit(J.JobConfig(repo_url=str(remote)))
    _wait(job)
    assert job.status == "failed" and "ANTHROPIC_API_KEY" in job.error


def test_store_reloads_and_marks_interrupted(tmp_path, remote):
    store = J.JobStore(tmp_path / "jobs")
    job = store.create(J.JobConfig(repo_url=str(remote)))
    job.status = "fixing"
    job.bugs = [J.Bug("t1", "x", "tests", "ps", status="fixing")]
    store.save(job)
    again = J.JobStore(tmp_path / "jobs").get(job.id)
    assert again.status == "failed" and again.bugs[0].status == "cancelled"


# ---- GitHub forge (fake HTTP) ----------------------------------------------------------------
class FakeHTTP:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, req, timeout=0):
        key = (req.get_method(), req.full_url.replace(F.GitHubForge.API, ""))
        self.calls.append((key, json.loads(req.data) if req.data else None, req.headers))
        body = self.routes[key]
        resp = type("R", (), {"read": lambda s: json.dumps(body).encode(), "__enter__": lambda s: s,
                              "__exit__": lambda s, *a: None})()
        return resp


def test_github_forge_forks_when_no_push(tmp_path, monkeypatch):
    http = FakeHTTP({
        ("GET", "/repos/up/proj"): {"permissions": {"push": False}},
        ("POST", "/repos/up/proj/forks"): {"owner": {"login": "me"}, "name": "proj"},
        ("GET", "/repos/me/proj"): {},
        ("POST", "/repos/up/proj/pulls"): {"number": 7, "html_url": "https://github.com/up/proj/pull/7"},
    })
    fg = F.GitHubForge(F.parse_repo_url("https://github.com/up/proj"), tmp_path, token="tok123", opener=http)
    pushed = []
    monkeypatch.setattr(F, "git", lambda cwd, *args, **kw: pushed.append(args) or "")
    pr = fg.open_pr(tmp_path, "repo-fix/x", "main", "Fix", "body")
    assert pr.number == 7 and pr.url.endswith("/pull/7")
    assert pushed[0][2] == "https://github.com/me/proj.git"            # pushed to the fork
    post = next(c for c in http.calls if c[0] == ("POST", "/repos/up/proj/pulls"))
    assert post[1]["head"] == "me:repo-fix/x" and post[1]["base"] == "main"
    assert post[2]["Authorization"] == "Bearer tok123"
    assert "tok123" not in json.dumps([c[1] for c in http.calls])


def test_git_errors_redact_token(tmp_path):
    with pytest.raises(F.ForgeError) as e:
        F.git(tmp_path, "push", "https://x-access-token:SECRET@127.0.0.1:9/none.git", "main", token="SECRET",
              askpass_dir=tmp_path)
    assert "SECRET" not in str(e.value)


# ---- HTTP API ----------------------------------------------------------------------------------
@pytest.fixture
def server(tmp_path):
    runner = _runner(tmp_path)
    httpd = serve("127.0.0.1", 0, runner=runner)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", runner
    httpd.shutdown()


def _req(url, method="GET", body=None, headers=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_http_flow(server, remote):
    base, runner = server
    code, html, _ = _req(base + "/")
    assert code == 200 and b"<title>Coding Agent</title>" in html
    code, cfg, _ = _req(base + "/api/config")
    assert code == 200 and json.loads(cfg)["backend"] == "local"
    assert _req(base + "/api/jobs", "POST", {})[0] == 400
    assert _req(base + "/api/jobs", "POST", {"repo_url": "not a url"})[0] == 400
    code, body, _ = _req(base + "/api/jobs", "POST", {"repo_url": str(remote)})
    assert code == 201
    jid = json.loads(body)["id"]
    _wait(runner.store.get(jid))
    code, body, _ = _req(f"{base}/api/jobs/{jid}?since=3")
    job = json.loads(body)
    assert job["status"] == "done" and all(e["seq"] > 3 for e in job["events"])
    bug = job["bugs"][0]["id"]
    code, patch, hdrs = _req(f"{base}/api/jobs/{jid}/bugs/{bug}/patch")
    assert code == 200 and patch.startswith(b"diff --git") and "attachment" in hdrs["Content-Disposition"]
    # cross-site POST refused (CSRF)
    assert _req(f"{base}/api/jobs/{jid}/prs", "POST", {}, {"Origin": "https://evil.example"})[0] == 403
    code, body, _ = _req(f"{base}/api/jobs/{jid}/prs", "POST", {})
    assert code == 202 and len(json.loads(body)["opening"]) == 2
    t0 = time.time()
    while not all((b.pr or {}).get("state") == "open" for b in runner.store.get(jid).bugs):
        assert time.time() - t0 < 30
        time.sleep(0.1)
    summaries = json.loads(_req(base + "/api/jobs")[1])
    assert summaries[0]["n_prs"] == 2 and "bugs" not in summaries[0]
    assert _req(f"{base}/api/jobs/nope")[0] == 404


def test_credentials_checked_before_cloning(monkeypatch):
    for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        J.check_model_credentials("claude-opus-5-5")
    with pytest.raises(RuntimeError, match="openai|OPENAI_API_KEY"):
        J.check_model_credentials("gpt-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    J.check_model_credentials("claude-opus-5-5")
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FIREWORKS_API_KEY"):
        J.check_model_credentials("student")   # hosted student needs its key


def test_http_profile_rules(server):
    base, runner = server
    assert _req(f"{base}/api/profiles/acme/widgets")[0] == 404
    code, body, _ = _req(f"{base}/api/profiles/acme/widgets/rules", "POST", {"rules": "- Use logging\nNo prints"})
    assert code == 200 and json.loads(body)["user_rules"] == ["Use logging", "No prints"]
    code, body, _ = _req(f"{base}/api/profiles/acme/widgets")
    assert code == 200 and json.loads(body)["user_rules"] == ["Use logging", "No prints"]
    assert runner.profiles.get("acme/widgets")["user_rules"] == ["Use logging", "No prints"]


def test_relative_jobs_dir(tmp_path, remote, monkeypatch):
    """`repo-fix serve` defaults to the relative runs/web; git runs from the job dir, so a
    relative clone target used to land in runs/web/<id>/runs/web/<id>/repo."""
    monkeypatch.chdir(tmp_path)
    RecordingForge.opened = []
    runner = J.JobRunner(J.JobStore(Path("runs/web")), backend="local",
                         policy_factory=lambda model: FixingPolicy(),
                         forge_factory=lambda ref, wd: RecordingForge(ref, wd))
    assert runner.store.root.is_absolute() and runner.profiles.root.is_absolute()
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    _wait(job)
    assert job.status == "done", job.error
    assert (tmp_path / "runs/web" / job.id / "repo" / ".git").is_dir()
    assert not (tmp_path / "runs/web" / job.id / "runs").exists()


def test_delete_run(tmp_path, remote):
    runner = _runner(tmp_path)
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    _wait(job)
    d = runner.store.dir(job)
    assert (d / "repo").is_dir()
    runner.delete(job)
    assert not d.exists() and runner.store.get(job.id) is None and runner.store.list() == []
    assert J.JobStore(tmp_path / "jobs").get(job.id) is None          # gone after a restart too


def test_delete_refuses_while_working(tmp_path, remote):
    runner = _runner(tmp_path)
    job = runner.store.create(J.JobConfig(repo_url=str(remote)))
    job.status = "fixing"
    with pytest.raises(ValueError, match="still working"):
        runner.delete(job)
    job.status = "done"
    job.bugs = [J.Bug(id="a1", title="t", source="analysis", problem_statement="p", status="approved")]
    with pytest.raises(ValueError, match="still working"):
        runner.delete(job)
    assert runner.store.dir(job).exists()


def test_http_delete(server, remote):
    base, runner = server
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    _wait(job)
    assert _req(f"{base}/api/jobs/{job.id}/delete", "POST", {})[0] == 200
    assert json.loads(_req(f"{base}/api/jobs")[1]) == []
    assert _req(f"{base}/api/jobs/{job.id}/delete", "POST", {})[0] == 404
