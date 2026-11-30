"""Test runners: pytest, jest and vitest behind one interface.

Every part of the system that runs tests (the web app's baseline and verification, the tests
check for features, the grader, feature and review-case mining) goes through here, so a repo's
tests are run, read and re-run the same way everywhere.

    kind(test_cmd)                 "pytest" | "jest" | "vitest" | "other", from the command
    js_test_cmd(repo)              the command for a JS/TS repo, from package.json (None otherwise)
    detect(repo)                   js_test_cmd, unless the repo is a Python project
    command(test_cmd, ids)         the shell command, with the reporter flags and, for reruns, the ids
    parse(test_cmd, output, ...)   -> TestRun; test ids are "path::name"

Test ids
    pytest   its node ids: tests/test_x.py::test_y, tests/test_x.py::TestC::test_y
    jest     <file relative to the repo>::<full name>, the describe titles and the test title joined
    vitest   by spaces as both runners report them ("src/sum.test.js::math adds"). A file that fails
             to load is reported as the file itself, like a pytest collection error.

jest and vitest write a JSON report (the same shape for both) to REPORT; paths in it are absolute,
so the command first prints the working directory to turn them back into repo paths. Reruns of
specific ids pass the files plus an anchored -t pattern of the full names.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

REPORT = ".git/repofix-report.json"
ROOT_MARK = "REPOFIX_ROOT="
# A parametrized id can hold spaces ("t.py::test[a b]"); FAILED / ERROR lines may add " - message".
_OUTCOME = re.compile(r"^(PASSED|FAILED|ERROR|XPASS|XFAIL|SKIPPED) (\S+?\[.*?\](?= - |$)|\S+)")


@dataclass
class TestRun:
    returncode: int
    passed: set[str]
    failed: set[str]           # FAILED + ERROR (collection errors use the file as id)
    output: str
    timed_out: bool = False
    messages: dict[str, str] = field(default_factory=dict)   # id -> failure text, when the runner gives it

    @property
    def parsed(self) -> bool:
        return bool(self.passed or self.failed)


def kind(test_cmd: str) -> str:
    c = test_cmd or ""
    if re.search(r"\bvitest\b", c):
        return "vitest"
    if re.search(r"\bjest\b", c):
        return "jest"
    if re.search(r"\bpytest\b", c):
        return "pytest"
    return "other"


def is_js(test_cmd: str) -> bool:
    return kind(test_cmd) in ("jest", "vitest")


def js_test_cmd(repo: str | Path) -> str | None:
    """`npx vitest run` or `npx jest` when package.json depends on one of them, else None."""
    try:
        pkg = json.loads((Path(repo) / "package.json").read_text())
    except (FileNotFoundError, ValueError, OSError):
        return None
    deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
    script = str((pkg.get("scripts") or {}).get("test", ""))
    if "vitest" in deps or "vitest" in script:
        return "npx vitest run"
    if "jest" in deps or "jest" in script or "ts-jest" in deps:
        return "npx jest"
    return None


PY_PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini")


def detect(repo: str | Path) -> str | None:
    """The JS test command for a repo with no Python project files, else None."""
    if any((Path(repo) / f).exists() for f in PY_PROJECT_FILES):
        return None
    return js_test_cmd(repo)


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def _name_pattern(names: list[str]) -> str:
    return "^(?:" + "|".join(re.escape(n) for n in names) + ")$"


def command(test_cmd: str, ids: list[str] | None = None) -> str:
    k = kind(test_cmd)
    if k == "pytest":
        cmd = test_cmd + " -rA --tb=short --color=no"
        return cmd + (" " + " ".join(_q(i) for i in ids) if ids else "")
    if k in ("jest", "vitest"):
        rep = (f"--json --outputFile={REPORT} --testLocationInResults --ci" if k == "jest"
               else f"--reporter=json --outputFile={REPORT}")
        cmd = f"rm -f {REPORT}; echo {ROOT_MARK}$(pwd); {test_cmd} {rep}"
        if ids:
            files = sorted({i.split("::", 1)[0] for i in ids})
            names = [i.split("::", 1)[1] for i in ids if "::" in i]
            cmd += " " + " ".join(_q(f) for f in files)
            if names and len(names) == len(ids):     # a whole-file id means run the whole file
                cmd += " -t " + _q(_name_pattern(names))
        return cmd
    return test_cmd + (" " + " ".join(_q(i) for i in ids) if ids else "")


def parse_pytest(output: str, returncode: int = 0, timed_out: bool = False) -> TestRun:
    passed, failed = set(), set()
    for line in output.splitlines():
        m = _OUTCOME.match(line)
        if m:
            (failed if m.group(1) in ("FAILED", "ERROR") else passed if m.group(1) != "SKIPPED" else set()).add(
                m.group(2))
    return TestRun(returncode, passed, failed, output, timed_out)


def parse_js_report(report: dict, root: str, output: str = "", returncode: int = 0,
                    timed_out: bool = False) -> TestRun:
    passed, failed, messages = set(), set(), {}
    root = root.rstrip("/") + "/"
    for f in report.get("testResults") or []:
        path = f.get("name", "")
        path = path[len(root):] if root != "/" and path.startswith(root) else path
        results = f.get("assertionResults") or []
        for a in results:
            tid = f"{path}::{a.get('fullName') or a.get('title', '')}"
            if a.get("status") == "passed":
                passed.add(tid)
            elif a.get("status") == "failed":
                failed.add(tid)
                messages[tid] = "\n".join(a.get("failureMessages") or [])[:4000]
        if f.get("status") == "failed" and not any(a.get("status") == "failed" for a in results):
            failed.add(path)                       # the file didn't load: no test in it ran
            messages[path] = (f.get("message") or "")[:4000]
    return TestRun(returncode, passed, failed, output, timed_out, messages)


def parse(test_cmd: str, output: str, returncode: int = 0, timed_out: bool = False,
          report_text: str | None = None) -> TestRun:
    if is_js(test_cmd):
        m = re.search(rf"^{ROOT_MARK}(.*)$", output, re.M)
        try:
            report = json.loads(report_text) if report_text else None
        except ValueError:
            report = None
        if not isinstance(report, dict):
            return TestRun(returncode, set(), set(), output, timed_out)
        return parse_js_report(report, m.group(1).strip() if m else "/", output, returncode, timed_out)
    return parse_pytest(output, returncode, timed_out)


LOG = ".git/repofix-tests.log"


def run(env, test_cmd: str, ids: list[str] | None = None, timeout: int = 900, log: str | None = LOG) -> TestRun:
    """Run tests in `env` (a RepoEnv) and read the results. The output goes to `log` first and is read
    back whole: exec output is capped (8 KB), and a big suite's -rA report would lose most of its
    PASSED lines, shrinking PASS_TO_PASS and hiding passes. log=None reads the capped exec output."""
    cmd = command(test_cmd, ids)
    if log:
        r = env.run(f"( {cmd} ) > {log} 2>&1", timeout=timeout)
        try:
            out = env.sandbox.read_file(log)
        except (FileNotFoundError, ValueError, OSError):
            out = r.output
    else:
        r = env.run(cmd, timeout=timeout)
        out = r.output
    report = None
    if is_js(test_cmd):
        try:
            report = env.sandbox.read_file(REPORT)
        except (FileNotFoundError, ValueError, OSError):
            report = None
    return parse(test_cmd, out, r.returncode, r.timed_out, report)


BATCH_MIN = 20


def run_ids(env, test_cmd: str, ids: list[str], timeout: int = 300) -> dict[str, bool]:
    """Pass / fail per id (the grader).

    A few ids run one process each, so results stay unambiguous. Many pytest ids (a real repo's
    PASS_TO_PASS runs to thousands, and one process each would take most of an hour) run as one
    session over the files that hold them, the way they were labelled; an id that session doesn't
    report as passed is rerun on its own, so batching can only ever save time, never fail a test."""
    if kind(test_cmd) == "pytest" and len(ids) >= BATCH_MIN:
        files = sorted({tid.split("::")[0] for tid in ids})
        res = run(env, test_cmd, files, max(timeout, 900))
        out = {tid: True for tid in ids if tid in res.passed}
        for tid in ids:
            if tid not in out:
                out[tid] = env.run(f"{test_cmd} {_q(tid)}", timeout=timeout).returncode == 0
        return out
    if not is_js(test_cmd):
        return {tid: env.run(f"{test_cmd} {_q(tid)}", timeout=timeout).returncode == 0 for tid in ids}
    out = {}
    for tid in ids:
        res = run(env, test_cmd, [tid], timeout)
        out[tid] = tid in res.passed or ("::" not in tid and res.parsed and not res.failed)
    return out
