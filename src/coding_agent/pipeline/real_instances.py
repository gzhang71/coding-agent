"""Eval instances from a real repository's real history: GitHub issues and the merged PRs that closed them.

    repo-fix real-instances data/real/sqlglot --github tobymao/sqlglot --merged-since 2026-07-01 \\
        --out data/real_eval/sqlglot.jsonl [--max 15] [--scan 60] [--backend docker] [--relabel]

This is the SWE-bench recipe, applied to merges after the teacher's training cutoff, so neither model
can have seen the fix:

    candidates     merged PRs that close at least one issue (GitHub's closingIssuesReferences), whose
                   merge commit is on the local clone and changes both source and test files
    task           the closed issue(s) as their reporter wrote them: title and body, no comments (the
                   comments often hold the maintainers' diagnosis) and nothing from the PR
    base_commit    the merge commit's first parent: the repo as it was just before the fix landed
    patch          the PR's source changes (the gold answer, never shown)
    test_patch     the PR's test changes: hidden, applied only when grading
    FAIL_TO_PASS   tests in the PR's test files that fail before and pass after (feature_data.label)
    PASS_TO_PASS   every other test that passes before and after
    metadata       {"kind": "real", "pr", "issues", "merged_at", "issue_created", "source_commit", ...}

A PR whose tests don't fail before is skipped, as in feature_data. Interface hints (the public names
the change adds and its tests call) are appended only when there are any, so a pure bug fix reads
exactly like the issue. Dependencies come from one environment image per repo (pass it with
--sandbox-image); a base whose dependencies moved shows up as a gold patch that doesn't validate.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from ..env import split_patch
from ..schema import Demo
from .feature_data import interface_hints, label, with_hints

QUERY = """
query($q: String!, $after: String) {
  search(query: $q, type: ISSUE, first: 50, after: $after) {
    pageInfo { hasNextPage endCursor }
    nodes { ... on PullRequest {
      number title mergedAt url additions deletions
      mergeCommit { oid }
      closingIssuesReferences(first: 5) { nodes { number title body createdAt url
        repository { nameWithOwner } } }
    } }
  }
}"""


def merged_prs(github: str, since: str, limit: int = 300, gh=None) -> list[dict]:
    """Merged PRs (newest first) in `github` (owner/name) since the date that close an issue there."""
    gh = gh or _gh
    out, after = [], None
    q = f"repo:{github} is:pr is:merged merged:>={since} linked:issue sort:created-desc"
    while len(out) < limit:
        args = ["-f", f"q={q}"] + (["-f", f"after={after}"] if after else [])
        data = gh(QUERY, args)["data"]["search"]
        for n in data["nodes"]:
            issues = [i for i in n.get("closingIssuesReferences", {}).get("nodes", [])
                      if i["repository"]["nameWithOwner"].lower() == github.lower()]
            if n.get("mergeCommit") and issues:
                out.append({**n, "issues": issues})
        if not data["pageInfo"]["hasNextPage"]:
            break
        after = data["pageInfo"]["endCursor"]
    return out[:limit]


def _gh(query: str, args: list[str]) -> dict:
    r = subprocess.run(["gh", "api", "graphql", "-f", f"query={query}", *args], capture_output=True, text=True,
                       check=True)
    return json.loads(r.stdout)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def task_text(issues: list[dict]) -> str:
    """The issue(s) as filed: title and body."""
    parts = []
    for i in issues:
        body = (i.get("body") or "").replace("\r\n", "\n").strip()
        parts.append(f"# {i['title'].strip()}\n\n{body}".rstrip())
    return "\n\n---\n\n".join(parts)


def candidate(repo: Path, pr: dict) -> dict | None:
    """The PR as a change on the local clone, or None when it isn't one we can grade."""
    sha = pr["mergeCommit"]["oid"]
    try:
        parents = _git(repo, "rev-list", "--parents", "-n1", sha).split()[1:]
    except subprocess.CalledProcessError:
        return None                                       # not on the clone (e.g. merged to another branch)
    if not parents:
        return None
    diff = _git(repo, "diff", "--no-color", parents[0], sha)
    src, tests = split_patch(diff)
    if not (src.strip() and tests.strip()):
        return None
    return {"sha": sha, "parent": parents[0], "src": src, "tests": tests}


def build(repo: str, github: str, since: str, root: str = ".", max_n: int = 15, scan: int = 60,
          test_cmd: str = "python -m pytest -q -p no:cacheprovider", backend: str = "auto",
          prs: list[dict] | None = None, labeler=label, max_src_lines: int = 400,
          prune: bool = True) -> list[Demo]:
    path = Path(root) / repo
    name = path.resolve().name
    prs = prs if prs is not None else merged_prs(github, since, scan)
    out = []
    for pr in prs[:scan]:
        if len(out) >= max_n:
            break
        tag = f"#{pr['number']} {pr['title'][:60]}"
        c = candidate(path, pr)
        if c is None:
            print(f"  skip {tag}: no source+test change on the clone", file=sys.stderr)
            continue
        src_lines = sum(1 for ln in c["src"].splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---"))
        if src_lines > max_src_lines:
            print(f"  skip {tag}: {src_lines} changed source lines", file=sys.stderr)
            continue
        try:
            f2p, p2p = labeler(str(path), c, test_cmd, backend)
        except Exception as e:  # noqa: BLE001 - one broken base shouldn't stop the scan
            print(f"  skip {tag}: labelling failed ({e})", file=sys.stderr)
            continue
        if not f2p:
            print(f"  skip {tag}: no test fails before the change", file=sys.stderr)
            continue
        iface = interface_hints(c["src"], c["tests"])
        issues = pr["issues"]
        d = Demo(
            instance_id=f"{name}-{pr['number']}", repo=repo, base_commit=c["parent"],
            problem_statement=with_hints(task_text(issues), iface), test_cmd=test_cmd, test_patch=c["tests"],
            FAIL_TO_PASS=f2p, PASS_TO_PASS=p2p, patch=c["src"],
            metadata={"kind": "real", "github": github, "pr": pr["number"], "pr_url": pr["url"],
                      "issues": [i["number"] for i in issues], "merged_at": pr["mergedAt"],
                      "issue_created": min(i["createdAt"] for i in issues), "source_commit": c["sha"],
                      "src_lines": src_lines, "interface": iface})
        if prune and not prune_f2p(d, root).FAIL_TO_PASS:
            print(f"  skip {tag}: every fail-to-pass test passes alone before the change", file=sys.stderr)
            continue
        out.append(d)
        print(f"  {out[-1].instance_id}: {len(f2p)} fail-to-pass, {len(p2p)} pass-to-pass, {src_lines} src lines",
              file=sys.stderr)
    return out


def prune_f2p(d: Demo, root: str = ".") -> Demo:
    """Drop FAIL_TO_PASS tests that pass on the base when run alone, the way the grader runs them.
    Labelling runs a whole file per session, so an order-dependent test (or one another test in the
    file breaks) can look like it fails before; it doesn't measure the fix and the gold patch's
    validation would reject the instance."""
    from ..grader import grade
    before = grade(Demo(**{**d.to_dict(), "PASS_TO_PASS": [], "trajectory": []}), "", root)
    keep = [t for t in d.FAIL_TO_PASS if not before.fail_to_pass.get(t, False)]
    if len(keep) < len(d.FAIL_TO_PASS):
        print(f"  {d.instance_id}: dropped {len(d.FAIL_TO_PASS) - len(keep)} fail-to-pass test(s) that pass "
              "alone before the change", file=sys.stderr)
    d.FAIL_TO_PASS = keep
    return d


def relabel(demos: list[Demo], root: str = ".", backend: str = "auto", labeler=label,
            prune: bool = True) -> list[Demo]:
    """Recompute FAIL_TO_PASS / PASS_TO_PASS for instances already mined (after a test-runner fix),
    without scanning the PRs again. An instance whose tests no longer fail before is dropped."""
    out = []
    for d in demos:
        c = {"sha": d.metadata["source_commit"], "parent": d.base_commit, "src": d.patch, "tests": d.test_patch}
        f2p, p2p = labeler(str(Path(root) / d.repo), c, d.test_cmd, backend)
        if not f2p:
            print(f"  drop {d.instance_id}: no test fails before the change", file=sys.stderr)
            continue
        d.FAIL_TO_PASS, d.PASS_TO_PASS = f2p, p2p
        if prune and not prune_f2p(d, root).FAIL_TO_PASS:
            print(f"  drop {d.instance_id}: every fail-to-pass test passes alone before", file=sys.stderr)
            continue
        out.append(d)
        print(f"  {d.instance_id}: {len(f2p)} fail-to-pass, {len(p2p)} pass-to-pass", file=sys.stderr)
    return out


AUDIT_SYSTEM = """You review benchmark tasks for an AI coding agent, the way SWE-bench Verified's annotators did.
Each task is a real GitHub issue; the agent sees only the issue text and the repository. It is graded by
hidden tests taken from the pull request that fixed the issue. Judge the task, not any solution.

Score two things, 0-3 each:
  spec   0 = the issue says clearly what a correct fix must do
         1 = some blanks, but a sensible reading of the issue gives what the tests check
         2 = vague: several reasonable fixes exist and the tests pick one
         3 = the issue doesn't say what is wanted
  tests  0 = the hidden tests check only what the issue asks for
         1 = they check a little more, but a careful engineer fixing the issue would do it anyway
         2 = they check behaviour, names, messages or APIs the issue doesn't ask for, so many correct
             fixes of the issue would fail them
         3 = they check mostly something else
Answer with JSON only: {"spec": n, "tests": n, "beyond_issue": ["what the tests require that the issue
doesn't ask for", ...], "reason": "one or two sentences"}"""


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n... [{len(text) - n} more characters]"


def spec_audit(d: Demo, llm) -> dict:
    """SWE-bench-Verified-style review of one instance: is the issue enough to pass the hidden tests?
    Independent of any model's attempt, so the verified subset isn't picked by who failed it."""
    issue = d.problem_statement
    prompt = (f"<issue>\n{_clip(issue, 12000)}\n</issue>\n\n<fixing_patch>\n{_clip(d.patch, 12000)}\n</fixing_patch>"
              f"\n\n<hidden_tests>\n{_clip(d.test_patch, 20000)}\n</hidden_tests>\n\n"
              f"The tests that must go from failing to passing: {', '.join(d.FAIL_TO_PASS[:40])}")
    text = llm(AUDIT_SYSTEM, prompt)
    m = re.search(r"\{.*\}", text, re.S)
    out = json.loads(m.group(0)) if m else {}
    spec, tests = int(out.get("spec", 3)), int(out.get("tests", 3))
    return {"spec": spec, "tests": tests, "verified": spec <= 1 and tests <= 1,
            "beyond_issue": out.get("beyond_issue", []), "reason": out.get("reason", text[:300])}


def cmd_real_instances(a) -> int:
    if a.audit:
        from ..llm import make_text_llm
        from ..schema import load_demos
        demos = load_demos(a.out)
        if not a.yes:
            print(f"{len(demos)} instance(s) to audit with {a.audit}; add --yes to call the model")
            return 0
        llm = make_text_llm(a.audit)
        for d in demos:
            d.metadata["audit"] = {**spec_audit(d, llm), "model": a.audit}
            au = d.metadata["audit"]
            print(f"  {d.instance_id}: spec {au['spec']} tests {au['tests']}"
                  f"{'' if au['verified'] else '  NOT verified'}  {au['reason'][:120]}", file=sys.stderr)
        with open(a.out, "w") as f:
            for d in demos:
                f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
        print(f"{sum(d.metadata['audit']['verified'] for d in demos)}/{len(demos)} verified in {a.out}")
        return 0
    if a.relabel:
        from ..schema import load_demos
        demos = relabel(load_demos(a.out), a.root, a.backend)
    else:
        demos = build(a.repo, a.github, a.merged_since, a.root, a.max, a.scan, a.test_cmd, a.backend,
                      max_src_lines=a.max_src_lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for d in demos:
            f.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {len(demos)} real instance(s) to {a.out}")
    return 0


def register(subparsers) -> None:
    f = subparsers.add_parser("real-instances",
                              help="eval instances from a real repo: closed GitHub issues + the merged PRs that fixed them")
    f.add_argument("repo", help="local clone, relative to --root (stored as the instance's repo)")
    f.add_argument("--github", required=True, help="owner/name on GitHub")
    f.add_argument("--merged-since", required=True, help="YYYY-MM-DD: only PRs merged on or after (e.g. the cutoff)")
    f.add_argument("--root", default=".")
    f.add_argument("--out", required=True)
    f.add_argument("--max", type=int, default=15, help="instances to keep")
    f.add_argument("--scan", type=int, default=60, help="PRs to look at (newest first)")
    f.add_argument("--max-src-lines", type=int, default=400, help="skip PRs whose source diff is bigger")
    f.add_argument("--test-cmd", default="python -m pytest -q -p no:cacheprovider")
    f.add_argument("--backend", default="auto")
    f.add_argument("--relabel", action="store_true",
                   help="recompute the tests of the instances already in --out instead of mining again")
    f.add_argument("--audit", default=None, metavar="MODEL",
                   help="review the instances in --out (is the issue enough for the hidden tests?) "
                        "and record metadata.audit")
    f.add_argument("--yes", action="store_true", help="actually call the --audit model")
    f.set_defaults(fn=cmd_real_instances)
