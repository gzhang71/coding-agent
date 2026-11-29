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
