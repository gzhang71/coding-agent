"""Build the hard eval sets: a larger shop (shopcart 0.4) and harder cases for every agent.

    python scripts/make_hard_sets.py                       # repo + fix / review / triage sets
    repo-fix validate data/demos/hard.jsonl                # gold patches flip the hidden tests
    repo-fix feature-instances data/hard/shop_repo --since hard-base --out data/features/hard_shop.jsonl --backend docker
    repo-fix bugfind-cases data/hard/shop_repo --rev hard-base --repo-url data/hard/shop_repo \\
        --out data/bugfind/hard_shop.jsonl --max-cases 10 --per-file 1 --max-tries 400

The demo shop the first sets use is 220 lines; most of those sets are at or near the ceiling
(docs/BASELINE.md). The hard sets share one bigger codebase, data/hard/shop_src (about 900 lines
of source in 15 modules, 61 tests): a catalog with bulk tiers, coupons with limits, checkout with
discount allocation, shipping zones and tax, orders with stock reservations, refunds, loyalty and
reports, with a README contract for the checkout order. Specs are in scripts/hard_specs/.

data/hard/shop_repo (gitignored, rebuilt here with fixed dates so every hash is reproducible):

    main         "shopcart 0.4.0" (tag hard-base), then one commit per hard feature ticket
    bug/<id>     one branch per fix instance: the 0.4 code with that bug planted (the sandbox drops
                 history, so the branch's diff isn't visible to the agent)

Written here:

    data/demos/hard.jsonl            fix agent: 10 bugs, vague symptom-level issues (bugs.py)
    data/review_bench/hard_shop.jsonl review agent: 7 buggy + 5 clean PRs (review.py)
    data/triage/hard_shop.jsonl      triage agent: 11 clear + 9 vague tickets (triage.py)

The feature and bug-finding sets are mined from the repo by the commands above.

Known bugs in the 0.4 base (found by the Opus bug-finding baseline, kept so the hashes stay put;
a bug-finding run that reports them gets "pre-existing", not a false alarm): a full refund of a
paid, unshipped order never releases its reservation; per-unit refunds round half-up (early
returns can over-refund, the last can go negative); the loyalty cap rounds half-up; the discount
rounds half-down; Order.ship moves the status before committing stock; allocate breaks tied
remainders by inexact Decimal comparison (review case pricing-allocate-exact fixes it).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from coding_agent.env import RepoEnv  # noqa: E402
from coding_agent.schema import Demo, save_demos  # noqa: E402
from hard_specs import bugs, features, review, triage  # noqa: E402
from seed_specs._helpers import TEST_CMD, d  # noqa: E402

SRC = ROOT / "data/hard/shop_src"
REPO_REL = "data/hard/shop_repo"
REPO = ROOT / REPO_REL
BASE_TAG = "hard-base"
ENV = {"GIT_AUTHOR_NAME": "Demo Dev", "GIT_AUTHOR_EMAIL": "dev@example.invalid",
       "GIT_COMMITTER_NAME": "Demo Dev", "GIT_COMMITTER_EMAIL": "dev@example.invalid"}


RUFF: str | None = None    # --ruff: every derived state must pass the shop's own lint and format
LINT_FAILURES: list[str] = []


def lint(root: Path, what: str) -> None:
    """`ruff check` and `ruff format --check` with the shop's config: a reviewer flags new
    violations, so a PR meant as clean (or a buggy one meant to fail only on its bug) must pass."""
    if not RUFF:
        return
    for cmd in ([RUFF, "check", "--quiet", "."], [RUFF, "format", "--diff", "--quiet", "."]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if r.returncode != 0:
            LINT_FAILURES.append(f"{what}: {' '.join(cmd[1:3])} fails:\n{(r.stdout + r.stderr)[-2000:]}")


def git(*args: str, cwd: Path = REPO, date: str | None = None) -> str:
    env = {**os.environ, **ENV}
    if date:
        env |= {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


def replace_once(root: Path, path: str, old: str, new: str) -> None:
    p = root / path
    text = p.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{path}: expected exactly one match for {old[:70]!r}, found {text.count(old)}")
    p.write_text(text.replace(old, new, 1))


# ---- the repo ---------------------------------------------------------------------------------
def build_repo() -> tuple[str, list[dict], dict[str, str]]:
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.copytree(SRC, REPO, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    git("init", "--quiet", "-b", "main")
    git("add", "-A")
    git("commit", "--quiet", "-m", "shopcart 0.4.0", date="2026-11-01T10:00:00+00:00")
    git("tag", BASE_TAG)
    lint(REPO, "base")
    base = git("rev-parse", "HEAD").strip()

    feats = []
    for n, f in enumerate(features.FEATURES, 1):
        parent = git("rev-parse", "HEAD").strip()
        for path, edits in (f.get("replace") or {}).items():
            for old, new in edits:
                replace_once(REPO, path, old, new)
        for path, add in (f.get("append") or {}).items():
            p = REPO / path
            p.write_text(p.read_text().rstrip("\n") + "\n" + add)
        for path, text in f["tests"].items():
            (REPO / path).write_text(text)
        lint(REPO, f"feature {n}")
        git("add", "-A")
        git("commit", "--quiet", "-m", f["msg"], date=f"2026-11-{10 + n:02d}T10:00:00+00:00")
        feats.append({"msg": f["msg"], "parent": parent, "sha": git("rev-parse", "HEAD").strip()})

    shas = {}
    for b in bugs.BUGS:
        git("checkout", "--quiet", "-B", f"bug/{b['id']}", base)
        for path, old, new in b["edits"]:
            replace_once(REPO, path, old, new)
        lint(REPO, b["id"])
        git("commit", "--quiet", "-am", "shopcart 0.4.0", date="2026-11-01T10:00:00+00:00")
        shas[b["id"]] = git("rev-parse", "HEAD").strip()
    git("checkout", "--quiet", "main")
    return base, feats, shas


# ---- test helpers -----------------------------------------------------------------------------
_RESULT = re.compile(r"^(PASSED|FAILED|ERROR) (\S+)")


def run_suite(env: RepoEnv) -> dict[str, bool]:
    """Every test id -> passed, from one pytest run (-rA lists each outcome)."""
    r = env.run(f"{TEST_CMD} -rA 2>&1 | grep -E '^(PASSED|FAILED|ERROR) '", timeout=300)
    out = {}
    for line in r.output.splitlines():
        m = _RESULT.match(line.strip())
        if m:
            out[m.group(2)] = m.group(1) == "PASSED"
    if not out:
        raise RuntimeError(f"no test results: {r.output[-800:]}")
    return out


def test_patch(rel: str, content: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(tmp) / rel
        new.parent.mkdir(parents=True)
        new.write_text(content)
        r = subprocess.run(["git", "diff", "--no-index", "--", "/dev/null", rel], cwd=tmp, capture_output=True, text=True)
        return r.stdout


def gold_patch(sha: str, spec: dict) -> str:
    """Undo the bug's source edits (not its test edits) on the bug branch; the diff is the fix."""
    with tempfile.TemporaryDirectory() as tmp:
        wt = Path(tmp) / "wt"
        git("clone", "--quiet", "--no-checkout", str(REPO), str(wt), cwd=Path(tmp))
        git("checkout", "--quiet", sha, cwd=wt)
        for path, old, new in reversed(spec["edits"]):
            if not path.startswith("tests/"):
                replace_once(wt, path, new, old)
        return git("diff", cwd=wt)


# ---- fix ---------------------------------------------------------------------------------------
def build_fix(shas: dict[str, str], backend: str) -> list[Demo]:
    demos = []
    for spec in bugs.BUGS:
        num = spec["id"].split("-")[1]
        rel = f"tests/test_issue_{num}.py"
        hidden = d(spec["hidden_test"])
        tpatch = test_patch(rel, hidden)
        patch = gold_patch(shas[spec["id"]], spec)
        with RepoEnv(REPO, shas[spec["id"]], backend=backend) as env:
            visible = run_suite(env)
            env.apply_patch(tpatch)
            before = run_suite(env)
        with RepoEnv(REPO, shas[spec["id"]], backend=backend) as env:
            env.apply_patch(patch)
            env.apply_patch(tpatch)
            after = run_suite(env)
        if not all(visible.values()):
            raise SystemExit(f"{spec['id']}: the visible suite fails on the buggy repo (gives the bug away): "
                             f"{[t for t, ok in visible.items() if not ok]}")
        if not all(after.values()):
            raise SystemExit(f"{spec['id']}: the gold patch leaves failures: {[t for t, ok in after.items() if not ok]}")
        f2p = sorted(t for t, ok in before.items() if not ok)
        if not f2p or any(not t.startswith(rel) for t in f2p):
            raise SystemExit(f"{spec['id']}: expected only hidden tests to fail before the fix, got {f2p}")
        p2p = sorted(t for t, ok in before.items() if ok)
        demos.append(Demo(
            instance_id=spec["id"], repo=REPO_REL, base_commit=shas[spec["id"]],
            problem_statement=d(spec["issue"]), test_cmd=TEST_CMD, test_patch=tpatch,
            FAIL_TO_PASS=f2p, PASS_TO_PASS=p2p, patch=patch,
            metadata={"source": "hard_shop", "bug_type": spec["bug_type"], "difficulty": "hard",
                      "files_changed": spec["files"], "language": "python", "hidden_tests": len(f2p)},
        ))
        print(f"  fix {spec['id']}: {len(f2p)} failing hidden test(s), {len(p2p)} guards", file=sys.stderr)
    return demos


# ---- review ------------------------------------------------------------------------------------
def build_review(base: str) -> list[dict]:
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in review.CASES:
            wt = Path(tmp) / case["id"]
            git("clone", "--quiet", str(REPO), str(wt), cwd=Path(tmp))
            git("checkout", "--quiet", base, cwd=wt)
            for ed in case["edits"]:
                replace_once(wt, ed["path"], ed["old"], ed["new"])
            lint(wt, f"review {case['id']}")
            for b in case.get("bugs", []):
                hits = [ln for ln in (wt / b["path"]).read_text().splitlines() if b["match"] in ln]
                if len(hits) != 1:
                    raise SystemExit(f"{case['id']}: bug marker {b['match']!r} matches {len(hits)} lines")
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=wt,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"{case['id']}: the PR's tests fail:\n{r.stdout[-1500:]}")
            out.append({"repo": REPO_REL, "base_sha": base, **case})
            print(f"  review {case['id']} ({case['kind']}): PR tests pass", file=sys.stderr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="local", help="sandbox for computing FAIL_TO_PASS (validate later with docker)")
    ap.add_argument("--only", choices=["repo", "fix", "review", "triage"], action="append")
    ap.add_argument("--ruff", default=shutil.which("ruff"),
                    help="ruff binary (0.6.9, as the review profile pins) to lint every state; skipped if none")
    a = ap.parse_args()
    global RUFF
    RUFF = a.ruff
    if not RUFF:
        print("no ruff found: skipping the lint check (pass --ruff)", file=sys.stderr)
    only = set(a.only or ["repo", "fix", "review", "triage"])

    base, feats, shas = build_repo()
    if "review" in only:
        rows = build_review(base)
    if LINT_FAILURES:
        raise SystemExit("\n".join(LINT_FAILURES) + f"\n{len(LINT_FAILURES)} state(s) fail the lint check")
    print(f"built {REPO_REL}: base {base[:8]} ({BASE_TAG}), {len(feats)} feature commit(s), {len(shas)} bug branch(es)")
    print(git("log", "--oneline", "main"))

    if "fix" in only:
        out = ROOT / "data/demos/hard.jsonl"
        save_demos(build_fix(shas, a.backend), out)
        print(f"wrote {out.relative_to(ROOT)}")
    if "review" in only:
        out = ROOT / "data/review_bench/hard_shop.jsonl"
        out.write_text("".join(json.dumps(c) + "\n" for c in rows))
        print(f"wrote {out.relative_to(ROOT)}: {sum(c['kind'] == 'buggy' for c in rows)} buggy, "
              f"{sum(c['kind'] == 'clean' for c in rows)} clean")
    if "triage" in only:
        rows = triage.cases(base, [(f["msg"], f["parent"]) for f in feats])
        out = ROOT / "data/triage/hard_shop.jsonl"
        out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in rows))
        print(f"wrote {out.relative_to(ROOT)}: {sum(c['kind'] == 'clear' for c in rows)} clear, "
              f"{sum(c['kind'] == 'vague' for c in rows)} vague")


if __name__ == "__main__":
    main()
