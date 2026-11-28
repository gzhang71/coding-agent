"""Feature instances from a repo's history, for training and evaluating the coding agent on features.

    repo-fix feature-instances data/repos/shop --out data/features/shop.jsonl [--since v1.0] [--max 50]
        [--test-cmd "python -m pytest -q"] [--memory runs/web] [--backend docker]

A merged change that adds source code *and* tests is a feature instance, in the same format as the
bug instances (schema.Demo), so the grader, evaluation and RL treat both alike:

    problem_statement   the Linear / Jira ticket the commit names (title, description, comments) when a
                        tracker is connected, otherwise the commit / PR message
    base_commit         the parent (first parent of a merge)
    patch               the change's source files (the gold answer; never shown to the agent)
    test_patch          the change's test files: the hidden tests, applied only when grading
    FAIL_TO_PASS        tests in those files that fail on the base (with the tests applied) and pass
                        after the change: what the feature must make true
    PASS_TO_PASS        tests in those files that pass both before and after
    metadata            {"kind": "feature", "ticket", "source_commit", "context"}

Changes whose tests don't fail before (FAIL_TO_PASS empty) aren't features the tests can grade and
are skipped. `context` is the repo's memory (repos.memory_text) when `--memory` points at the web
app's data, so training sees the same task as the web app.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from ..env import RepoEnv, split_patch
from ..schema import Demo

KEY = re.compile(r"\b([A-Z][A-Z0-9_]+-\d+)\b")
MERGE_LINE = re.compile(r"^Merge (pull request|branch) .*$", re.M)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def candidates(repo: Path, since: str | None = None, limit: int = 200) -> list[dict]:
    """First-parent commits (merges count as their whole PR) that change source and test files."""
    rng = [f"{since}..HEAD"] if since else ["HEAD"]
    log = _git(repo, "log", "--first-parent", f"--max-count={limit}", "--format=%H%x1f%P%x1f%s%x1f%b%x1e", *rng)
    out = []
    for entry in log.split("\x1e"):
        parts = entry.strip("\n").split("\x1f")
        if len(parts) < 4 or not parts[1].strip():
            continue                                        # the root commit has no base
        sha, parents, subject, body = parts[0].strip(), parts[1].split(), parts[2], parts[3]
        diff = _git(repo, "diff", "--no-color", parents[0], sha)
        src, tests = split_patch(diff)
        if src.strip() and tests.strip() and re.search(r"^\+(?!\+\+)", src, re.M):
            out.append({"sha": sha, "parent": parents[0], "subject": subject, "body": body, "src": src, "tests": tests})
    return out


def problem_statement(c: dict, fetch=None) -> tuple[str, str | None]:
    """The ticket's text if the commit names one and a tracker can read it, else the commit message."""
    m = KEY.search(f"{c['subject']}\n{c['body']}")
    key = m.group(1) if m else None
    if key and fetch is not None:
        try:
            return fetch(key).text(), key
        except Exception as e:  # noqa: BLE001 - fall back to the message
            print(f"  {key}: couldn't read the ticket ({e}); using the commit message", file=sys.stderr)
    subject = c["subject"] if not MERGE_LINE.match(c["subject"]) else ""
    text = "\n\n".join(p for p in (subject, MERGE_LINE.sub("", c["body"]).strip()) if p)
    return text or c["subject"], key


def _test_files(tests_patch: str) -> list[str]:
    return re.findall(r"^diff --git a/\S+ b/(\S+\.py)$", tests_patch, re.M)


def _run(repo: str, base: str, patches: list[str], test_cmd: str, files: list[str], backend: str) -> dict[str, bool]:
    from ..web.jobs import parse_pytest, pytest_cmd

    with RepoEnv(repo, base, backend=backend) as env:
        for p in patches:
            env.apply_patch(p)
        r = env.run(pytest_cmd(test_cmd, files), timeout=900)
    run = parse_pytest(r.output, r.returncode)
    return {**{t: False for t in run.failed}, **{t: True for t in run.passed}}


def label(repo: str, c: dict, test_cmd: str, backend: str = "auto") -> tuple[list[str], list[str]]:
    files = _test_files(c["tests"])
    if not files:
        return [], []
    before = _run(repo, c["parent"], [c["tests"]], test_cmd, files, backend)
    after = _run(repo, c["parent"], [c["src"], c["tests"]], test_cmd, files, backend)
    f2p = sorted(t for t, ok in after.items() if ok and not before.get(t, False))
    p2p = sorted(t for t, ok in after.items() if ok and before.get(t, False))
    return f2p, p2p


def build(repo: str, root: str = ".", since: str | None = None, max_n: int = 50,
          test_cmd: str = "python -m pytest -q -p no:cacheprovider", backend: str = "auto",
          fetch=None, context: str = "", labeler=label) -> list[Demo]:
    path = Path(root) / repo
    name = path.resolve().name
    out = []
    for c in candidates(path, since):
        if len(out) >= max_n:
            break
        statement, key = problem_statement(c, fetch)
        f2p, p2p = labeler(str(path), c, test_cmd, backend)
        if not f2p:
            print(f"  skip {c['sha'][:8]} {c['subject'][:60]}: no test fails before the change", file=sys.stderr)
            continue
        out.append(Demo(instance_id=f"{name}-feat-{c['sha'][:8]}", repo=repo, base_commit=c["parent"],
                        problem_statement=statement, test_cmd=test_cmd, test_patch=c["tests"],
                        FAIL_TO_PASS=f2p, PASS_TO_PASS=p2p, patch=c["src"],
                        metadata={"kind": "feature", "ticket": key, "source_commit": c["sha"],
                                  **({"context": context} if context else {})}))
        print(f"  {out[-1].instance_id}: {len(f2p)} fail-to-pass, {len(p2p)} pass-to-pass"
              + (f", ticket {key}" if key else ""), file=sys.stderr)
    return out


def cmd_feature_instances(a) -> int:
    fetch = None
    from ..web import tickets
    if any(tickets.configured().values()):
        fetch = tickets.fetch
    context = ""
    if a.memory:
        from ..web.profile import ProfileStore
        from ..web.repos import RepoRegistry
        reg = RepoRegistry(Path(a.memory) / "repos", ProfileStore(Path(a.memory) / "profiles"))
        slug = a.slug or Path(a.repo).resolve().name
        if reg.get(slug):
            context = reg.context(slug)
        else:
            print(f"no registered repo {slug!r} under {a.memory}; instances get no memory context (pass --slug)",
                  file=sys.stderr)
    demos = build(a.repo, a.root, a.since, a.max, a.test_cmd, a.backend, fetch, context)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for d in demos:
            f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {len(demos)} feature instance(s) to {a.out}")
    return 0


def register(subparsers) -> None:
    f = subparsers.add_parser("feature-instances",
                              help="feature instances (ticket + hidden tests) from a repo's merged changes")
    f.add_argument("repo", help="local git repo, relative to --root (stored as the instance's repo)")
    f.add_argument("--root", default=".")
    f.add_argument("--out", required=True)
    f.add_argument("--since", default=None, help="only changes after this revision")
    f.add_argument("--max", type=int, default=50)
    f.add_argument("--test-cmd", default="python -m pytest -q -p no:cacheprovider")
    f.add_argument("--backend", default="auto")
    f.add_argument("--memory", default=None, help="web app data dir (e.g. runs/web): add the repo's memory as context")
    f.add_argument("--slug", default=None, help="the repo's slug in the registry (default: folder name)")
    f.set_defaults(fn=cmd_feature_instances)
