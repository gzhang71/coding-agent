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
    PASS_TO_PASS        every test in the suite that passes both before and after: a feature that
                        breaks existing behaviour fails, as a bug fix would
    metadata            {"kind": "feature", "ticket", "source_commit", "context"}

Changes whose tests don't fail before (FAIL_TO_PASS empty) aren't features the tests can grade and
are skipped.

Fairness. Hidden tests from history call the original author's names: a ticket that says "add a
coupon expiry check" doesn't say the tests import `is_expired(coupon, now)`. A correct
implementation under another name fails, and RL would punish it. Two guards:

    interface hints  (default on) the public functions / classes the change adds *and* the hidden
                     tests use, with their signatures and files, are appended to the task:
                     "The tests for this will use: shopcart/coupons.py: def is_expired(coupon, now)".
                     That pins names without giving away the implementation.
    solvability      (--solve-model M --attempts k --yes) the model tries each instance k times; one
                     that no attempt resolves is dropped (still ambiguous, or too hard to teach from),
                     and the rest record metadata.solve_rate, which the RL curriculum can use. `context` is the repo's memory (repos.memory_text) when `--memory` points at the web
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

DEF = re.compile(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z]\w*)")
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
            return fetch(key).for_agent(), key   # fenced as in the web app
        except Exception as e:  # noqa: BLE001 - fall back to the message
            print(f"  {key}: couldn't read the ticket ({e}); using the commit message", file=sys.stderr)
    subject = c["subject"] if not MERGE_LINE.match(c["subject"]) else ""
    text = "\n\n".join(p for p in (subject, MERGE_LINE.sub("", c["body"]).strip()) if p)
    return text or c["subject"], key


def _added_definitions(src_patch: str) -> list[tuple[str, str, str]]:
    """(file, name, signature) for each public def / class the patch adds, signature joined across lines."""
    out, path, lines = [], None, src_patch.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("+") and not ln.startswith("+++") and path and path.endswith(".py"):
            m = DEF.match(ln[1:])
            if m:
                sig, j = ln[1:].strip(), i
                while not sig.rstrip().endswith(":") and j + 1 < len(lines) and lines[j + 1].startswith("+") \
                        and j - i < 12:                    # a signature split over several lines
                    j += 1
                    sig += " " + lines[j][1:].strip()
                sig = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", re.sub(r",\s*\)", ")", sig)))
                out.append((path, m.group(3), sig.rstrip(":").strip()))
                i = j
        i += 1
    return out


def interface_hints(src_patch: str, tests_patch: str) -> list[str]:
    """Signatures of the definitions the change adds that its tests reference by name."""
    added_test_text = "\n".join(ln[1:] for ln in tests_patch.splitlines()
                                if ln.startswith("+") and not ln.startswith("+++"))
    seen, out = set(), []
    for path, name, sig in _added_definitions(src_patch):
        if name in seen or not re.search(rf"\b{re.escape(name)}\b", added_test_text):
            continue
        seen.add(name)
        out.append(f"{path}: {sig}")
    return out


def with_hints(statement: str, hints: list[str]) -> str:
    if not hints:
        return statement
    return statement + "\n\nThe tests for this will use:\n" + "\n".join(f"- {h}" for h in hints)


def _test_files(tests_patch: str) -> list[str]:
    from ..env import is_test_path
    files = re.findall(r"^diff --git a/\S+ b/(\S+)$", tests_patch, re.M)
    return [f for f in files if is_test_path(f) and re.search(r"\.(py|[cm]?[jt]sx?)$", f)]


def _run(repo: str, base: str, patches: list[str], test_cmd: str, files: list[str] | None, backend: str) -> dict[str, bool]:
    from ..testrunner import run as run_tests

    with RepoEnv(repo, base, backend=backend) as env:
        for p in patches:
            env.apply_patch(p)
        run = run_tests(env, test_cmd, files, 900)
    return {**{t: False for t in run.failed}, **{t: True for t in run.passed}}


def label(repo: str, c: dict, test_cmd: str, backend: str = "auto") -> tuple[list[str], list[str]]:
    files = _test_files(c["tests"])
    if not files:
        return [], []
    # the change's own tests decide FAIL_TO_PASS; every other test that passed before has to keep
    # passing. "Before" is two runs: the new tests usually can't even import without the change, and
    # pytest stops the whole session on a collection error, so the existing suite runs on its own.
    before = {**_run(repo, c["parent"], [], test_cmd, None, backend),
              **_run(repo, c["parent"], [c["tests"]], test_cmd, files, backend)}
    after = _run(repo, c["parent"], [c["src"], c["tests"]], test_cmd, None, backend)
    own = set(files)
    f2p = sorted(t for t, ok in after.items() if ok and not before.get(t, False) and t.split("::")[0] in own)
    p2p = sorted(t for t, ok in after.items() if ok and before.get(t, False))
    return f2p, p2p


def build(repo: str, root: str = ".", since: str | None = None, max_n: int = 50,
          test_cmd: str = "python -m pytest -q -p no:cacheprovider", backend: str = "auto",
          fetch=None, context: str = "", labeler=label, hints: bool = True) -> list[Demo]:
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
        iface = interface_hints(c["src"], c["tests"]) if hints else []
        out.append(Demo(instance_id=f"{name}-feat-{c['sha'][:8]}", repo=repo, base_commit=c["parent"],
                        problem_statement=with_hints(statement, iface), test_cmd=test_cmd, test_patch=c["tests"],
                        FAIL_TO_PASS=f2p, PASS_TO_PASS=p2p, patch=c["src"],
                        metadata={"kind": "feature", "ticket": key, "source_commit": c["sha"], "interface": iface,
                                  **({"context": context} if context else {})}))
        print(f"  {out[-1].instance_id}: {len(f2p)} fail-to-pass, {len(p2p)} pass-to-pass"
              + (f", ticket {key}" if key else ""), file=sys.stderr)
    return out


def filter_solvable(demos: list[Demo], policy_factory, attempts: int = 4, root: str = ".", backend: str = "auto",
                    max_steps: int = 40, workers: int = 1, pass_at_k=None) -> tuple[list[Demo], list[Demo]]:
    """(kept, dropped): an instance no attempt resolves is dropped; kept ones record solve_rate."""
    if pass_at_k is None:
        from .rl import estimate_pass_at_k as pass_at_k
    solved = pass_at_k(policy_factory, demos, k=attempts, root=root, max_steps=max_steps, backend=backend,
                       workers=workers)
    kept, dropped = [], []
    for d in demos:
        n = solved.get(d.instance_id, 0)
        d.metadata["solve_rate"] = round(n / attempts, 3)
        (kept if n else dropped).append(d)
        print(f"  {d.instance_id}: {n}/{attempts} solved" + ("" if n else " - dropped"), file=sys.stderr)
    return kept, dropped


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
    demos = build(a.repo, a.root, a.since, a.max, a.test_cmd, a.backend, fetch, context, hints=not a.no_hints)
    if a.solve_model:
        if not a.yes:
            print(f"{len(demos)} instance(s) built. The solvability check runs {a.solve_model} {a.attempts} time(s) "
                  "per instance; add --yes to run it. Writing them unfiltered.")
        else:
            from .. import policies
            demos, dropped = filter_solvable(demos, lambda: policies.make_policy(a.solve_model, a.temperature),
                                             a.attempts, a.root, a.backend, a.max_steps, a.workers)
            print(f"solvability: kept {len(demos)}, dropped {len(dropped)} that no attempt resolved")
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
    f.add_argument("--no-hints", action="store_true",
                   help="don't append the signatures the hidden tests use to the task")
    f.add_argument("--solve-model", default=None,
                   help="drop instances this model never resolves in --attempts tries (e.g. a strong teacher)")
    f.add_argument("--attempts", type=int, default=4)
    f.add_argument("--temperature", type=float, default=0.8)
    f.add_argument("--max-steps", type=int, default=40)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--yes", action="store_true", help="actually run the solvability check (calls the model)")
    f.set_defaults(fn=cmd_feature_instances)
