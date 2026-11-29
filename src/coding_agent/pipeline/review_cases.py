"""Seeded PRs for the review agent, generated from a repo's history: training and benchmark cases at scale.

    repo-fix review-cases data/repos/shop --out data/review_bench/shop.jsonl [--max-changes 40]
        [--bugs-per-change 2] [--since v1.0] [--test-cmd "python -m pytest -q"] [--backend docker]
        [--image IMAGE]

Ten hand-written cases are enough to measure the review agent, not to train it. This mines the
repo's merged changes (first-parent commits, merges counting as their whole PR) that edit Python
or JavaScript/TypeScript source, and turns each into:

    a clean case   the change as it was merged (it passed review once; it's the "approve" example)
    buggy cases    the same change with one small bug planted in a line the change added:
                   a flipped comparison, an off-by-one, and/or (&& / ||) swapped, min/max swapped,
                   a dropped `not` (`!`), a wrong boolean constant, == / != (=== / !==) swapped.
                   A mutation is kept only when the test suite
                   (the repo's tests plus the change's own) catches it: the bug is real, not a
                   harmless rewrite. Test files that catch it are left out of the PR, so the PR's own
                   tests pass and the reviewer has to find the bug by reading, as on a real PR.

Cases use the review benchmark's format (review_bench.py: base_sha, edits as whole-file contents,
bugs with path and line), so `repo-fix review-bench` and `repo-fix rl-review-rollouts` take them
as they are. Changes that delete or rename files are skipped (whole-file edits can't express them).

JS/TS repos: with --test-cmd left at its default, a repo with a package.json that uses jest or vitest
(and no Python project files) gets `npx jest` / `npx vitest run`. Its packages must be installed
where the tests run: pass --image with the repo's environment image (made by the web app's env
setup, which installs node_modules into the image) and --backend docker. JS mutations only touch
operators written with spaces around them (`a < b`, not `Array<T>` or `<div>`), so they never turn
a type or JSX into a syntax error that the tests would "catch".
"""
from __future__ import annotations

import difflib
import json
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from ..env import RepoEnv, is_test_path

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)


@dataclass(frozen=True)
class Mutation:
    name: str
    pattern: re.Pattern
    repl: str | Callable


def _swap(a: str, b: str) -> Callable:
    return lambda m: b if m.group(0) == a else a


PY_MUTATIONS = [
    Mutation("comparison <= / <", re.compile(r"(?<![<>=!])<=(?!=)"), "<"),
    Mutation("comparison < / <=", re.compile(r"(?<![<>=!-])<(?![<=])"), "<="),
    Mutation("comparison >= / >", re.compile(r"(?<![<>=!])>=(?!=)"), ">"),
    Mutation("comparison > / >=", re.compile(r"(?<![<>=!-])>(?![>=])"), ">="),
    Mutation("== / !=", re.compile(r"==|!="), _swap("==", "!=")),
    Mutation("off-by-one", re.compile(r"(?<=[\w)\]] )([+-]) 1\b"), lambda m: ("- 1" if m.group(1) == "+" else "+ 1")),
    Mutation("and / or", re.compile(r"\b(and|or)\b"), _swap("and", "or")),
    Mutation("min / max", re.compile(r"\b(min|max)(?=\()"), _swap("min", "max")),
    Mutation("dropped not", re.compile(r"\bnot\s+"), ""),
    Mutation("True / False", re.compile(r"\b(True|False)\b"), _swap("True", "False")),
]
JS_MUTATIONS = [   # spaced binary operators only: `<` without spaces is a generic or JSX
    Mutation("comparison <= / <", re.compile(r"(?<= )<=(?= )"), "<"),
    Mutation("comparison < / <=", re.compile(r"(?<= )<(?= )"), "<="),
    Mutation("comparison >= / >", re.compile(r"(?<= )>=(?= )"), ">"),
    Mutation("comparison > / >=", re.compile(r"(?<= )>(?= )"), ">="),
    Mutation("=== / !==", re.compile(r"===|!=="), _swap("===", "!==")),
    Mutation("== / !=", re.compile(r"(?<= )(==|!=)(?= )"), _swap("==", "!=")),
    Mutation("off-by-one", re.compile(r"(?<=[\w)\]] )([+-]) 1\b"), lambda m: ("- 1" if m.group(1) == "+" else "+ 1")),
    Mutation("&& / ||", re.compile(r"&&|\|\|"), _swap("&&", "||")),
    Mutation("min / max", re.compile(r"(?<=\bMath\.)(min|max)(?=\()"), _swap("min", "max")),
    Mutation("dropped not", re.compile(r"(?<![\w)\]!])!(?=[\w(])"), ""),
    Mutation("true / false", re.compile(r"\b(true|false)\b"), _swap("true", "false")),
]
JS_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts")
_STRING = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")
_JS_STRING = re.compile(r"'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\"|`[^`\n]*`")
_SKIP_LINE = re.compile(r"^\s*(#|@|def |class |import |from |\"\"\"|'''|return\s*$)")
# function / class lines stay in: a one-line function holds its body, and a signature has no spaced
# operator to mutate. Type declarations don't (`true` / `false` there are types, not values).
_JS_SKIP_LINE = re.compile(r"^\s*(//|/\*|\*|@|import\b|export\s+(\*|\{[^}]*\}\s*from)|"
                           r"(export\s+)?(declare\s+)?((interface|enum)\b|type\s+\w+.*=)|return\s*;?\s*$)")
_JS_REGEX = re.compile(r"(^|[=(,:!&|?{};\[]\s*)/[^/*\s]")      # a regex literal: its `<` / `!` aren't operators


def language(path: str) -> str | None:
    if path.endswith(".py"):
        return "py"
    if path.endswith(JS_EXTS) and not path.endswith((".d.ts", ".min.js")):
        return "js"
    return None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def changes(repo: Path, since: str | None = None, limit: int = 200) -> list[dict]:
    """Merged changes that modify or add Python or JS/TS source files, with no deletes or renames."""
    rng = [f"{since}..HEAD"] if since else ["HEAD"]
    log = _git(repo, "log", "--first-parent", f"--max-count={limit}", "--format=%H%x1f%P%x1f%s%x1f%b%x1e", *rng)
    out = []
    for entry in log.split("\x1e"):
        parts = entry.strip("\n").split("\x1f")
        if len(parts) < 4 or not parts[1].strip():
            continue
        sha, parent = parts[0].strip(), parts[1].split()[0]
        status = [ln.split("\t") for ln in _git(repo, "diff", "--name-status", "-M", parent, sha).splitlines() if ln]
        if any(s[0][0] not in "AM" for s in status):
            continue
        files = [s[1] for s in status]
        src = [f for f in files if language(f) and not is_test_path(f)]
        if src:
            out.append({"sha": sha, "parent": parent, "subject": parts[2], "body": parts[3].strip(),
                        "files": files, "src": src})
    return out


def added_lines(repo: Path, parent: str, sha: str, path: str) -> list[int]:
    """Line numbers (in the new file) the change added."""
    out = []
    for m in HUNK.finditer(_git(repo, "diff", "-U0", parent, sha, "--", path)):
        start, n = int(m.group(1)), int(m.group(2) or 1)
        out += range(start, start + n)
    return out


def _masked(line: str, lang: str) -> str | None:
    """The line with string contents and comments blanked (same length up to the comment), or None
    when it shouldn't be mutated: a definition, an import, part of a multi-line string."""
    blank = lambda m: m.group(0)[0] + "_" * (len(m.group(0)) - 2) + m.group(0)[-1]
    if lang == "py":
        if _SKIP_LINE.match(line) or line.count('"') % 2 or line.count("'") % 2:
            return None
        return _STRING.sub(blank, line).split("#", 1)[0]
    if _JS_SKIP_LINE.match(line):
        return None
    masked = _JS_STRING.sub(blank, line)
    if any(masked.count(q) % 2 for q in "'\"`"):
        return None                                    # a template literal or string over several lines
    masked = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group(0)), masked).split("//", 1)[0]
    if "/*" in masked or _JS_REGEX.search(masked):
        return None
    return masked


def mutants(text: str, lines: list[int], lang: str = "py") -> list[tuple[int, str, str]]:
    """(line, mutation name, mutated file text): one mutation at one site, on the given lines."""
    src = text.splitlines(keepends=True)
    out = []
    for ln in lines:
        if not 1 <= ln <= len(src):
            continue
        line = src[ln - 1]
        # match on a copy with string contents and the comment blanked, edit the real line at that spot
        masked = _masked(line, lang)
        if not masked or not masked.strip():
            continue
        for mu in (JS_MUTATIONS if lang == "js" else PY_MUTATIONS):
            m = mu.pattern.search(masked)
            if not m:
                continue
            repl = mu.repl(m) if callable(mu.repl) else m.expand(mu.repl)
            new = line[:m.start()] + repl + line[m.end():]
            if new != line:
                out.append((ln, mu.name, "".join(src[:ln - 1] + [new] + src[ln:])))
    return out


def file_patch(path: str, old: str | None, new: str) -> str:
    a, b = ("/dev/null", f"b/{path}") if old is None else (f"a/{path}", f"b/{path}")
    body = "".join(difflib.unified_diff((old or "").splitlines(keepends=True), new.splitlines(keepends=True), a, b))
    if not body:
        return ""
    if not body.endswith("\n"):
        body += "\n\\ No newline at end of file\n"
    head = f"diff --git a/{path} b/{path}\n" + ("new file mode 100644\n" if old is None else "")
    return head + body


def run_tests(repo: str, base: str, files: dict[str, str], old: dict[str, str | None], test_cmd: str,
              backend: str, image: str | None = None) -> set[str] | None:
    """Failing test ids with `files` written over the base; None when the suite can't be read."""
    from ..testrunner import run as run_tests

    patch = "".join(file_patch(p, old.get(p), t) for p, t in files.items())
    with RepoEnv(repo, base, backend=backend, image=image) as env:
        if patch:
            env.apply_patch(patch)
        run = run_tests(env, test_cmd, None, 900)
    if not run.passed and not run.failed:
        return None
    return run.failed


def _show(repo: Path, rev: str, path: str) -> str | None:
    try:
        return _git(repo, "show", f"{rev}:{path}")
    except subprocess.CalledProcessError:
        return None


def cases_for(repo: Path, c: dict, *, repo_url: str, test_cmd: str, backend: str, bugs_per_change: int = 2,
              rng: random.Random | None = None, tester=run_tests, image: str | None = None) -> list[dict]:
    rng = rng or random.Random(0)
    if image:
        tester = partial(tester, image=image)
    short = c["sha"][:8]
    new = {p: _git(repo, "show", f"{c['sha']}:{p}") for p in c["files"]}
    old = {p: _show(repo, c["parent"], p) for p in c["files"]}
    base = {"repo": repo_url, "base_sha": c["parent"], "title": c["subject"], "body": c["body"],
            "source_commit": c["sha"]}
    before = tester(str(repo), c["parent"], new, old, test_cmd, backend)
    if before is None:
        print(f"  skip {short}: couldn't read the test results", file=sys.stderr)
        return []
    out = [{**base, "id": f"{short}-clean", "kind": "clean",
            "edits": [{"path": p, "content": t} for p, t in new.items()]}]
    sites = [(p, ln, name, text) for p in c["src"]
             for ln, name, text in mutants(new[p], added_lines(repo, c["parent"], c["sha"], p), language(p))]
    rng.shuffle(sites)
    used_lines: set[tuple[str, int]] = set()
    for path, ln, name, text in sites:
        if len(out) - 1 >= bugs_per_change:
            break
        if (path, ln) in used_lines:
            continue
        failed = tester(str(repo), c["parent"], {**new, path: text}, old, test_cmd, backend)
        caught = (failed or set()) - before
        if not caught:
            continue                                   # survived: not a bug the tests can show
        used_lines.add((path, ln))
        catching = {t.split("::")[0] for t in caught}
        edits = [{"path": p, "content": text if p == path else t} for p, t in new.items() if p not in catching]
        out.append({**base, "id": f"{short}-bug{len(out)}", "kind": "buggy", "edits": edits,
                    "bugs": [{"path": path, "line": ln, "mutation": name}], "hidden_tests": sorted(caught)})
        print(f"  {short}: planted {name} at {path}:{ln} (caught by {len(caught)} test(s))", file=sys.stderr)
    return out


DEFAULT_TEST_CMD = "python -m pytest -q -p no:cacheprovider"


def build(repo: str, *, repo_url: str | None = None, since: str | None = None, max_changes: int = 40,
          bugs_per_change: int = 2, test_cmd: str | None = None, backend: str = "auto",
          seed: int = 0, tester=run_tests, image: str | None = None) -> list[dict]:
    """test_cmd None: the repo's jest / vitest command for a JS repo, else pytest."""
    from ..testrunner import detect
    path = Path(repo).resolve()
    url = repo_url or str(path)
    test_cmd = test_cmd or detect(path) or DEFAULT_TEST_CMD
    rng, out = random.Random(seed), []
    for c in changes(path, since)[:max_changes]:
        out += cases_for(path, c, repo_url=url, test_cmd=test_cmd, backend=backend,
                         bugs_per_change=bugs_per_change, rng=rng, tester=tester, image=image)
    return out


def cmd_review_cases(a) -> int:
    cases = build(a.repo, repo_url=a.repo_url, since=a.since, max_changes=a.max_changes,
                  bugs_per_change=a.bugs_per_change, test_cmd=a.test_cmd, backend=a.backend, seed=a.seed,
                  image=a.image)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    n_bug = sum(c["kind"] == "buggy" for c in cases)
    print(f"wrote {len(cases)} case(s) to {a.out}: {len(cases) - n_bug} clean, {n_bug} buggy")
    return 0


def register(subparsers) -> None:
    r = subparsers.add_parser("review-cases", help="seeded PRs for the review agent from a repo's merged changes")
    r.add_argument("repo", help="local git repo")
    r.add_argument("--out", required=True)
    r.add_argument("--repo-url", default=None, help="what cases record as the repo (default: the local path)")
    r.add_argument("--since", default=None)
    r.add_argument("--max-changes", type=int, default=40)
    r.add_argument("--bugs-per-change", type=int, default=2)
    r.add_argument("--test-cmd", default=None,
                   help=f"default: npx jest / npx vitest run for a JS repo, else {DEFAULT_TEST_CMD!r}")
    r.add_argument("--image", default=None, help="sandbox image with the repo's packages installed (docker backend)")
    r.add_argument("--backend", default="auto")
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=cmd_review_cases)
