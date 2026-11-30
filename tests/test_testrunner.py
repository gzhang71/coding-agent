"""Test runners: pytest, jest and vitest behind one interface (testrunner.py)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from coding_agent import testrunner as TR
from coding_agent.env import RepoEnv, is_test_path

FIX = Path(__file__).parent / "fixtures"
node = pytest.mark.skipif(shutil.which("node") is None, reason="node isn't installed")


def test_kind_and_command():
    assert TR.kind("python -m pytest -q") == "pytest" and TR.kind("npx jest") == "jest"
    assert TR.kind("npx vitest run") == "vitest" and TR.kind("make test") == "other"
    assert TR.command("python -m pytest -q", ["tests/a.py::t"]) == "python -m pytest -q -rA --tb=short --color=no 'tests/a.py::t'"
    cmd = TR.command("npx jest", ["src/a.test.js::math sum adds", "src/a.test.js::math sub's minus"])
    assert "--json --outputFile=.git/repofix-report.json" in cmd and "echo REPOFIX_ROOT=$(pwd)" in cmd
    assert " 'src/a.test.js' -t '^(?:math\\ sum\\ adds|math\\ sub'\\''s\\ minus)$'" in cmd
    assert "-t" not in TR.command("npx vitest run", ["src/broken.test.js"])           # a whole file
    assert "--reporter=json" in TR.command("npx vitest run")


def test_js_test_cmd_reads_package_json(tmp_path):
    assert TR.js_test_cmd(tmp_path) is None
    (tmp_path / "package.json").write_text(json.dumps({"devDependencies": {"jest": "^29"}}))
    assert TR.js_test_cmd(tmp_path) == "npx jest"
    (tmp_path / "package.json").write_text(json.dumps({"devDependencies": {"vitest": "^3"}, "scripts": {"test": "vitest"}}))
    assert TR.js_test_cmd(tmp_path) == "npx vitest run"
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "mocha"}}))
    assert TR.js_test_cmd(tmp_path) is None


@pytest.mark.parametrize("fixture,cmd,passing,failing,load_error", [
    ("jest_report.json", "npx jest", "src/sum.test.js::math sum adds", "src/sum.test.js::math sub's minus",
     "src/broken.test.js"),
    ("vitest_report.json", "npx vitest run", "src/v.test.js::math sum adds", "src/v.test.js::math sub's minus",
     "src/broken.test.js"),
])
def test_parse_real_reports(fixture, cmd, passing, failing, load_error):
    text = (FIX / fixture).read_text()
    run = TR.parse(cmd, "noise\nREPOFIX_ROOT=/work/repo\nmore", 1, report_text=text)
    assert run.passed == {passing} and run.failed == {failing, load_error}
    assert "expected" in run.messages[failing].lower() and run.messages[load_error]
    assert not any("later" in t for t in run.passed | run.failed)                    # skipped tests are neither
    assert TR.parse(cmd, "no report", 1, report_text=None).parsed is False


def test_js_test_files_are_tests():
    for p in ("src/sum.test.js", "src/a.spec.ts", "web/__tests__/x.tsx", "test/mocha.js", "tests/test_x.py", "a/b_test.py"):
        assert is_test_path(p), p
    for p in ("src/sum.js", "src/testing.ts", "src/contest.js", "lib/test_data.json"):
        assert not is_test_path(p), p


def js_repo(root: Path, sub_impl="a - b") -> Path:
    """A tiny JS repo whose tests run with minijest (`node minijest.js`, a jest stand-in)."""
    repo = root / "jsrepo"
    (repo / "src").mkdir(parents=True)
    shutil.copy(FIX / "minijest.js", repo / "jest.js")
    (repo / "package.json").write_text(json.dumps({"name": "jsrepo", "private": True,
                                                   "devDependencies": {"jest": "^29"}}))
    (repo / "src" / "sum.js").write_text(f"function sum(a, b) {{ return a + b; }}\nfunction sub(a, b) {{ return {sub_impl}; }}\n"
                                         "module.exports = { sum, sub };\n")
    (repo / "src" / "sum.test.js").write_text(
        'const { sum, sub } = require("./sum");\ndescribe("math", () => {\n'
        '  test("sum adds", () => { expect(sum(1, 2)).toBe(3); });\n'
        '  test("sub subtracts", () => { expect(sub(3, 1)).toBe(2); });\n});\n')
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "init"], cwd=repo, check=True)
    return repo


JEST = "node jest.js"


@node
def test_run_and_rerun_in_a_sandbox(tmp_path):
    repo = js_repo(tmp_path, sub_impl="a + b")
    with RepoEnv(str(repo), backend="local") as env:
        run = TR.run(env, JEST, timeout=60)
        assert run.passed == {"src/sum.test.js::math sum adds"} and run.failed == {"src/sum.test.js::math sub subtracts"}
        assert "received 4" in run.messages["src/sum.test.js::math sub subtracts"]
        one = TR.run(env, JEST, ["src/sum.test.js::math sum adds"], timeout=60)
        assert one.passed == {"src/sum.test.js::math sum adds"} and not one.failed
        assert TR.run_ids(env, JEST, ["src/sum.test.js::math sum adds", "src/sum.test.js::math sub subtracts"]) == \
            {"src/sum.test.js::math sum adds": True, "src/sum.test.js::math sub subtracts": False}


# ---- step 2: the grader and the web app on a JS repo ----------------------------------------------
FIX_SUB = ("diff --git a/src/sum.js b/src/sum.js\n--- a/src/sum.js\n+++ b/src/sum.js\n@@ -1,3 +1,3 @@\n"
           " function sum(a, b) { return a + b; }\n-function sub(a, b) { return a + b; }\n"
           "+function sub(a, b) { return a - b; }\n module.exports = { sum, sub };\n")


@node
def test_the_grader_flips_fail_to_pass_on_a_js_instance(tmp_path, monkeypatch):
    monkeypatch.setenv("REPOFIX_SANDBOX", "local")        # the grader uses the default sandbox
    from coding_agent.grader import grade, validate_instance
    from coding_agent.schema import Demo
    js_repo(tmp_path, sub_impl="a + b")
    d = Demo(instance_id="js-1", repo="jsrepo", base_commit=None, problem_statement="sub adds", test_cmd=JEST,
             test_patch="", FAIL_TO_PASS=["src/sum.test.js::math sub subtracts"],
             PASS_TO_PASS=["src/sum.test.js::math sum adds"], patch=FIX_SUB)
    assert not grade(d, "", tmp_path).resolved
    g = grade(d, FIX_SUB, tmp_path)
    assert g.resolved and g.fail_to_pass == {"src/sum.test.js::math sub subtracts": True}
    assert validate_instance(d, tmp_path) == []


@node
def test_the_web_app_finds_and_fixes_a_js_bug(tmp_path):
    from coding_agent.policies import ScriptedPolicy
    from coding_agent.schema import Action
    from coding_agent.web import jobs as J
    from test_web import RecordingForge, _wait
    repo = js_repo(tmp_path, sub_impl="a + b")
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(bare)], check=True)

    class JsFixer(ScriptedPolicy):
        def reset(self, system, task):
            self.tasks = task
            self._steps = [("fix", Action("str_replace", {"path": "src/sum.js", "old_str": "function sub(a, b) { return a + b; }",
                                                          "new_str": "function sub(a, b) { return a - b; }"})),
                           ("done", Action("submit", {}))]
            self._i = 0

    RecordingForge.opened = []
    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: JsFixer([]),
                         forge_factory=lambda ref, wd: RecordingForge(ref, wd))
    job = runner.submit(J.JobConfig(repo_url=str(bare), test_cmd=JEST, analyze=False, auto_pr=True, profile=False))
    _wait(job)
    assert job.status == "done", job.error
    [bug] = job.bugs
    assert bug.tests == ["src/sum.test.js::math sub subtracts"] and "received 4" in bug.problem_statement
    assert bug.status == "verified" and bug.verification["targets"] == {"src/sum.test.js::math sub subtracts": True}
    assert "src/sum.js" in bug.patch and len(RecordingForge.opened) == 1


def test_a_js_repo_gets_its_test_command(tmp_path):
    from coding_agent.web.jobs import DEFAULT_TEST_CMD, detect_test_cmd
    (tmp_path / "package.json").write_text(json.dumps({"devDependencies": {"vitest": "^3"}}))
    assert detect_test_cmd(DEFAULT_TEST_CMD, tmp_path) == "npx vitest run"
    assert detect_test_cmd("npm test -- --ci", tmp_path) is None                   # the user chose one
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    assert detect_test_cmd(DEFAULT_TEST_CMD, tmp_path) is None                     # a Python project too


# ---- step 3: node in the sandbox image, npm ci in env setup -----------------------------------------
def test_env_setup_installs_js_packages_beside_the_repo(tmp_path):
    from coding_agent.web import envsetup as ES
    assert "npm ci --ignore-scripts" in ES.DEFAULT_SETUP and "/workspace/node_modules" in ES.DEFAULT_SETUP
    assert ES.IMAGE_PATH.startswith("/workspace/node_modules/.bin:")
    (tmp_path / "package.json").write_text("{}")
    (tmp_path / "package-lock.json").write_text('{"lockfileVersion": 3}')
    a = ES.env_cache_key(tmp_path, None)
    (tmp_path / "package-lock.json").write_text('{"lockfileVersion": 3, "packages": {"x": {}}}')
    assert ES.env_cache_key(tmp_path, None) != a                     # a new lockfile means a new image
    df = (Path(__file__).parents[1] / "docker" / "sandbox.Dockerfile").read_text()
    assert "/usr/local/bin/node" in df and "profile.d" in df


@pytest.mark.skipif(not __import__("os").environ.get("REPOFIX_DOCKER_E2E"), reason="set REPOFIX_DOCKER_E2E=1 (needs docker and network)")
def test_docker_env_runs_a_real_jest_repo_offline(tmp_path):
    from coding_agent.web.envsetup import build_env_image, remove_image
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "package.json").write_text(json.dumps({"name": "r", "private": True, "devDependencies": {"jest": "^29.7.0"}}))
    (repo / "src" / "sum.js").write_text("module.exports = { sum: (a, b) => a + b, sub: (a, b) => a + b };\n")
    (repo / "src" / "sum.test.js").write_text('const { sum, sub } = require("./sum");\n'
                                              'test("sum", () => expect(sum(1, 2)).toBe(3));\n'
                                              'test("sub", () => expect(sub(3, 1)).toBe(2));\n')
    subprocess.run(["npm", "install", "--package-lock-only", "--silent"], cwd=repo, check=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    tag = build_env_image(repo, "repo-fix-env:e2e-jest")
    try:
        with RepoEnv(str(repo), backend="docker", image=tag) as env:       # --network none
            assert "/workspace/node_modules/.bin/jest" in env.run("which jest", timeout=30).output
            run = TR.run(env, "npx jest", timeout=300)
            assert run.passed == {"src/sum.test.js::sum"} and run.failed == {"src/sum.test.js::sub"}
    finally:
        remove_image(tag)


# ---- step 4: eslint / prettier / tsc as the repo's checks -------------------------------------------
from coding_agent.web import profile as P  # noqa: E402

ESLINT = """
src/lint.js
  1:7   error  'unused' is assigned a value but never used  no-unused-vars
  2:29  error  'undefinedVar' is not defined                no-undef

src/other.js
  4:1  warning  Unexpected console statement  no-console

✖ 3 problems (2 errors, 1 warning)
"""
TSC = """src/t.ts(1,14): error TS2322: Type 'string' is not assignable to type 'number'.
src/t.ts(2,40): error TS2322: Type 'string' is not assignable to type 'number'.
"""


def test_violations_read_eslint_and_tsc_output():
    v = P.violations(ESLINT)
    assert v == [("src/lint.js: 'unused' is assigned a value but never used no-unused-vars",
                  "src/lint.js:1:7: 'unused' is assigned a value but never used no-unused-vars"),
                 ("src/lint.js: 'undefinedVar' is not defined no-undef", "src/lint.js:2:29: 'undefinedVar' is not defined no-undef"),
                 ("src/other.js: Unexpected console statement no-console", "src/other.js:4:1: Unexpected console statement no-console")]
    t = P.violations(TSC)
    assert [k for k, _ in t] == ["src/t.ts: error TS2322: Type 'string' is not assignable to type 'number'."] * 2
    assert t[1][1].startswith("src/t.ts:2:40: error TS2322")
    assert P.violations("Checking formatting...\n[warn] src/lint.js\n[warn] Code style issues found") == []


def test_js_checks_are_normalized_safely():
    prof, dropped = P.normalize({"checks": [
        {"name": "eslint", "kind": "lint", "command": "npx eslint {files}", "extensions": [".js", ".ts"]},
        {"name": "tsc", "kind": "types", "command": "npx --no-install tsc --noEmit --pretty false -p ."},
        {"name": "prettier", "kind": "format", "command": "npx prettier --check ."}]})
    by = {c["name"]: c for c in prof["checks"]}
    assert by["eslint"]["command"] == "npx --no-install eslint {files}" and "scope" not in by["eslint"]
    assert by["tsc"]["scope"] == "repo" and P.targets(by["tsc"], ["src/a.ts", "README.md"]) == ["."]
    assert P.targets(by["tsc"], ["README.md"]) == [] and ".tsx" in by["tsc"]["extensions"]
    assert "prettier" not in by and any("prettier" in d for d in dropped)          # format checks need {files}
    assert P.broken(1, "npm error npx canceled due to missing packages and no YES option: [\"stylelint@18\"]")
    assert P.broken(2, "Oops! Something went wrong! :(\nError [ERR_MODULE_NOT_FOUND]: Cannot find package '@eslint/js'")
    assert "(whole project)" in P.conventions_text(prof)


def test_the_gate_catches_a_new_eslint_error_reported_with_absolute_paths(tmp_path):
    from contextlib import contextmanager
    # a stand-in for eslint: stylish output with absolute paths, an error for each `var` it finds
    tool = ('f="$1"; out=$(grep -n "\\bvar\\b" "$f" | cut -d: -f1 | while read n; do '
            'printf "  %s:1  error  Unexpected var, use let or const instead  no-var\\n" "$n"; done); '
            'if [ -n "$out" ]; then printf "\\n%s/%s\\n%s\\n" "$(pwd)" "$f" "$out"; exit 1; fi')
    before, after = tmp_path / "before", tmp_path / "after"
    for d, code in ((before, "var a = 1;\nlet b = 2;\n"), (after, "var a = 1;\nlet b = 2;\nvar c = 3;\n")):
        (d / "src").mkdir(parents=True)
        (d / "src" / "x.js").write_text(code)
        (d / "lint.sh").write_text(tool)
    check = {"name": "eslint", "kind": "lint", "command": "sh lint.sh {files}", "extensions": [".js"]}

    @contextmanager
    def env(path):
        with RepoEnv(str(path), backend="local") as e:
            yield e
    res = P.gate(lambda: env(before), lambda: env(after), [check], ["src/x.js"])
    [c] = res["checks"]
    assert not res["passed"] and c["n_new"] == 1, c
    assert "src/x.js: Unexpected var, use let or const instead no-var (1 more than before; now at lines 1, 3)" in c["new"][0]
    assert "/tmp" not in c["new"][0] and "private" not in c["new"][0]              # absolute paths made relative


def test_env_image_commit_race_is_not_an_error(tmp_path, monkeypatch):
    """Two workers building the same cache key: the second commit says "already exists"."""
    import subprocess as sp

    from coding_agent.web import envsetup

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[:2])
        if cmd[:2] == ["docker", "commit"]:
            return sp.CompletedProcess(cmd, 1, "", 'Error response from daemon: AlreadyExists: image "x" already exists')
        return sp.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(envsetup.subprocess, "run", fake_run)
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.setattr(envsetup, "image_exists", lambda tag: True)
    assert envsetup.build_env_image(tmp_path, "repo-fix-env:cache-x", base_image="b") == "repo-fix-env:cache-x"
    monkeypatch.setattr(envsetup, "image_exists", lambda tag: False)
    with pytest.raises(envsetup.SetupError):
        envsetup.build_env_image(tmp_path, "repo-fix-env:cache-x", base_image="b")


# ---- big suites: output past the exec cap, batched grading -----------------------------------------
def _big_py_repo(tmp_path, n=400):
    repo = tmp_path / "big"
    (repo / "tests").mkdir(parents=True)
    body = "import pytest\n\n@pytest.mark.parametrize('i', range(%d))\ndef test_long_name_to_fill_output(i):\n" \
           "    assert i != 7\n\ndef test_other():\n    pass\n" % n
    (repo / "tests" / "test_big.py").write_text(body)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], cwd=repo, check=True)
    return repo


def test_big_suite_keeps_every_pass_and_grading_batches(tmp_path):
    repo = _big_py_repo(tmp_path)
    cmd = "python -m pytest -q -p no:cacheprovider"
    with RepoEnv(str(repo), backend="local") as env:
        run = TR.run(env, cmd, timeout=120)
        assert len(run.passed) == 400 and run.failed == {"tests/test_big.py::test_long_name_to_fill_output[7]"}
        assert len(TR.run(env, cmd, timeout=120, log=None).passed) < 400        # the capped exec output
        calls = []
        real = env.run
        env.run = lambda c, timeout=120: (calls.append(c), real(c, timeout))[1]
        ids = sorted(run.passed | run.failed)
        got = TR.run_ids(env, cmd, ids)
        assert got == {i: i not in run.failed for i in ids}
        assert len(calls) == 2              # one session for all 401, one rerun for the failing id


def test_pytest_ids_with_spaces_survive_parsing():
    run = TR.parse_pytest("PASSED t.py::a[x y]\nPASSED t.py::b\nFAILED t.py::c[q r] - assert [1] == 2\n"
                          "FAILED t.py::d - boom\nERROR t.py\nSKIPPED [1] t.py:3: why\nPASSED t.py::e[p]")
    assert run.passed == {"t.py::a[x y]", "t.py::b", "t.py::e[p]"}
    assert run.failed == {"t.py::c[q r]", "t.py::d", "t.py"}
