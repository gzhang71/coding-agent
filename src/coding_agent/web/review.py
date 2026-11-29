"""PR review agent: a GitHub PR URL in; a review posted under your name, in your voice.

Pipeline (one Review):
  fetching    PR metadata, changed files, the discussion so far, linked issues, your login
  cloning     clone, fetch the PR head and base; worktrees for the head (repo/) and merge base (base/);
              recent history of the changed files; for a re-review, the diff since the last review
  setup       sandbox image with the repo's dependencies (docker; cached per dependency set)
  profiling   the registered repo's profile and memory, shared with fix runs (repos.py); an
              unregistered repo is registered (profiled once) here
  checking    CI from GitHub; tests on base vs head (new failures) with coverage of the added lines;
              conventions checks on the changed files, base vs head (new violations)
  reviewing   one reviewer agent per pass (general, or correctness / tests / security); comments are
              merged and de-duplicated
  verifying   every comment that claims a bug gets a verifier agent that must demonstrate it; an
              unconfirmed claim is downgraded to a question
  editing     AI-tell check (voice.py); flagged or downgraded texts are rewritten in your voice
  then        decide: APPROVE only when the reviewer says low risk AND every hard rule passes (rules
              use the repo's settings and relax for docs-only and patch-level dependency bumps), and
              the daily approval cap isn't reached; otherwise COMMENT. Never requests changes.
  posting     re-check that the PR head hasn't moved, post one review; comments on lines outside the
              diff go in the body. Auto-post only once the repo's trust is earned (feedback.py):
              until then the review waits for you like a draft.

What you change in a draft before posting is learned (feedback.py): rewritten comments become voice
samples, dropped comments become "don't flag this" examples for that repo, unchanged drafts build
trust. After posting, `outcome()` reads what happened to each comment (resolved, replied, ignored).

Every review keeps a record for you: the PR's intent, each step, the signals, the findings, the
rule table and decision, the cost, and the exact text posted (UI, and report.md).
"""
from __future__ import annotations

import dataclasses
import fnmatch
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .. import llm_cache
from ..agent import run_agent
from ..env import RepoEnv
from .analysis import _Prompt, _read_json, _text
from .feedback import FeedbackStore, changes, dropped_block, snapshot
from .forge import ForgeError, git, parse_pr_url
from .jobs import DEFAULT_TEST_CMD, Cancelled, JobRunner, pytest_cmd, run_suite
from .profile import changed_files, gate
from .repos import RepoRegistry, memory_text
from .voice import VoiceStore, clean_samples, tells, voice_block

REVIEW_FILE, VOICE_FILE, VERIFY_FILE = "scratch_pr_review.json", "scratch_voice.json", "scratch_verify.json"
SEVERITIES = ("blocking", "suggestion", "question", "nit")
RISKS = ("low", "medium", "high")
TERMINAL = ("posted", "ready", "stale", "failed", "cancelled")
SENSITIVE = (".github/*", ".gitlab-ci.yml", "Jenkinsfile", "Dockerfile*", "*/Dockerfile*", "docker-compose*",
             "requirements*.txt", "*/requirements*.txt", "pyproject.toml", "setup.py", "setup.cfg", "Pipfile*",
             "poetry.lock", "uv.lock", "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
             "go.mod", "go.sum", "Cargo.toml", "Cargo.lock", "*migrations/*", "*.sql", "*auth*", "*security*",
             "*secret*", "*credential*", "*.env", ".env*", "*.pem", "*.key", "*.tf", "terraform/*", "CODEOWNERS",
             ".pre-commit-config.yaml", "Makefile")
DOC_FILES = ("*.md", "*.rst", "docs/*", "doc/*", "LICENSE*", "AUTHORS*", "*.adoc")
DEP_REQ_FILES = ("requirements*.txt", "*/requirements*.txt", "requirements/*.txt")
DEFAULT_SETTINGS = {"max_lines": 200, "max_files": 10, "min_coverage": 0.5, "sensitive_extra": [],
                    "sensitive_allow": [], "daily_approve_cap": 5}
PASSES = {
    "general": "",
    "correctness": "This pass looks ONLY at correctness: wrong results, missed edge cases, off-by-ones, broken callers, "
                   "error handling. Leave tests, style and security to other passes.",
    "tests": "This pass looks ONLY at tests: is the new or changed behaviour tested, are the edge cases covered, do the "
             "tests actually check the change (would they fail without it)? Leave other topics to other passes.",
    "security": "This pass looks ONLY at security and compatibility: unsafe input handling, injection, secrets, auth, "
                "and breaking changes to public functions, signatures or behaviour. Leave other topics to other passes.",
}
THOROUGH = ["correctness", "tests", "security"]
_RANK = {s: i for i, s in enumerate(SEVERITIES)}

REVIEW_PROMPT = """You review a GitHub pull request. The repository is checked out at the PR's head
commit (without git history). The task gives you the PR description, the discussion so far, the
full diff against the merge base, and what CI, the tests and the repo's checks reported.

How to work:
1. Understand what the PR is trying to do: read the description and linked issue, then the diff,
   then the code around each change and its callers. Run things when it helps (tests, a scratch_*.py).
2. Look for real problems: wrong behaviour, missed cases, broken callers, missing tests for new
   behaviour, security issues, and violations of the repo's conventions. Don't comment on taste,
   on things the diff didn't touch, or on points others already raised in the discussion. Fewer,
   sharper comments beat many weak ones.
3. Do not modify repository files; this copy is discarded.
4. Write `scratch_pr_review.json` at the repo root, then call `submit`:
  {"intent": "<1-3 neutral sentences on what the PR does and why, for the reviewer's private notes>",
   "summary": "<the review body that will be posted: short, in the reviewer's voice>",
   "comments": [{"path": "<file as in the diff>", "line": <line number in the NEW version of the file,
                 on a changed or nearby line>, "body": "<the comment, in the reviewer's voice>",
                 "severity": "blocking" | "suggestion" | "question" | "nit",
                 "claim": "bug" | "other",
                 "evidence": "<for a bug claim: what you ran and what it showed>"}],
   "risk": "low" | "medium" | "high",
   "risk_reasons": ["<short reason>", ...],
   "checked": ["<what you read or ran>", ...],
   "addressed": [<numbers of earlier review comments this version addresses, for a re-review>]}
   "claim": "bug" means the comment says the code misbehaves; every such claim is checked
   independently before posting, so only make claims you can demonstrate. "blocking" means it must
   not merge as is. "low" risk means small, well understood, covered by tests or trivially
   correct, and safe to merge now.
Write the file before you run out of steps.

Before each tool call, write one or two sentences on what you are checking and why."""

VERIFY_PROMPT = """You check one claim from a PR review: that the code at the PR's head misbehaves.
The repository is checked out at the PR's head. Try to demonstrate the problem: write a short
`scratch_verify_*.py` (or run an existing test) that shows the wrong behaviour, and run it. Be
strict: if you can't show it, it isn't confirmed. Do not modify repository files.
Write `scratch_verify.json` at the repo root, then call `submit`:
  {"confirmed": true | false, "evidence": "<the command you ran and what it printed, or why the claim doesn't hold>"}"""

EDITOR_PROMPT = """You edit PR review comments so they read like the reviewer wrote them by hand.
The task lists numbered texts and what's wrong with each (AI giveaways, or a claim that couldn't be
confirmed and must become a question). Rewrite each text in the reviewer's voice: same meaning,
same code references and file names, no new claims, usually shorter. Write `scratch_voice.json`
at the repo root as {"texts": ["<text 0>", "<text 1>", ...]} in the same order (copy a text
unchanged if it is already fine), then call `submit`. Do not touch any other file."""


# ---- model ------------------------------------------------------------------------------------
@dataclass
class ReviewConfig:
    pr_url: str
    model: str = "claude-opus-5-5"
    mode: str = "auto"               # auto: post when done (once trust is earned) | draft: wait for Post
    auto_approve: bool = True        # approve when the reviewer says low risk and every rule passes
    run_tests: bool = True
    profile: bool = True
    test_cmd: str = DEFAULT_TEST_CMD
    setup_cmd: str | None = None
    max_steps: int = 40
    test_timeout: int = 900
    max_lines: int | None = None     # override the repo's low-risk size limits for this review
    max_files: int | None = None
    passes: list[str] = field(default_factory=lambda: ["general"])   # or THOROUGH
    verify: bool = True              # verify bug claims before posting
    max_verify: int = 4
    trust_required: int = 3          # unchanged drafts in a row before auto-post takes effect (0 = off)
    previous: str | None = None      # id of an earlier review of this PR: review what changed since
    source: str = "manual"           # manual | watch | webhook
    user_rules: str | None = None    # unused here; JobRunner._profile reads it

    @classmethod
    def from_dict(cls, d: dict) -> "ReviewConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in known and v not in (None, "")})
        parse_pr_url(cfg.pr_url)
        cfg.mode = cfg.mode if cfg.mode in ("auto", "draft") else "auto"
        cfg.max_steps = max(5, min(int(cfg.max_steps), 150))
        cfg.max_lines = max(1, int(cfg.max_lines)) if cfg.max_lines else None
        cfg.max_files = max(1, int(cfg.max_files)) if cfg.max_files else None
        cfg.passes = [p for p in cfg.passes if p in PASSES] or ["general"]
        cfg.trust_required = max(0, int(cfg.trust_required))
        cfg.max_verify = max(0, min(int(cfg.max_verify), 10))
        return cfg


@dataclass
class Review:
    id: str
    config: ReviewConfig
    status: str = "queued"     # queued fetching cloning setup profiling checking reviewing verifying editing posting
    created: float = field(default_factory=time.time)    # + terminal: posted ready stale failed cancelled
    finished: float | None = None
    repo: dict = field(default_factory=dict)       # slug, url, number, base_sha (merge base), head_sha
    pr: dict = field(default_factory=dict)         # title, body, author, url, draft, files, additions, ...
    me: str = ""                                   # your GitHub login
    context: dict = field(default_factory=dict)    # discussion, issues, history
    category: str = ""                             # code | docs | revert | deps-patch
    signals: dict = field(default_factory=dict)    # ci, tests, coverage, lint
    intent: str = ""
    summary: str = ""
    comments: list[dict] = field(default_factory=list)   # cid path line body severity claim verified inline tells
    checked: list[str] = field(default_factory=list)
    risk: dict = field(default_factory=dict)       # level, reasons, rules: [{rule, ok, detail}], low, settings
    decision: dict = field(default_factory=dict)   # event, why, would_approve_if
    voice: dict = field(default_factory=dict)      # tells_before, tells_after, edited
    delta: dict = field(default_factory=dict)      # re-review: previous, prev_head, earlier, addressed
    held: str | None = None                        # why an auto review waits for you (trust not earned)
    draft: dict = field(default_factory=dict)      # snapshot of the agent's text when it became ready
    learned: dict = field(default_factory=dict)    # what your edits taught it
    posted: dict | None = None                     # id, url, event, at, body, inline
    outcome: dict = field(default_factory=dict)    # what happened to the comments after posting
    cost: dict = field(default_factory=dict)       # usage, usd
    events: list[dict] = field(default_factory=list)
    error: str | None = None
    image: str | None = None
    profile: dict = field(default_factory=dict)

    def to_dict(self, since: int = 0, full: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["events"] = [e for e in d["events"] if e["seq"] > since][-500:]
        if not full:
            for k in ("events", "comments", "signals", "profile", "checked", "context", "draft", "delta"):
                d.pop(k)
            d["pr"] = {k: self.pr.get(k) for k in ("title", "author", "url")}
            d["n_comments"] = len(self.comments)
        return d


class ReviewStore:
    """Same interface JobRunner's helpers use (lock, save, dir, get, list), for reviews."""
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Review] = {}
        self.lock = threading.RLock()
        names = {f.name for f in dataclasses.fields(Review)}
        for p in sorted(self.root.glob("*/review.json")):
            try:
                d = json.loads(p.read_text())
                r = Review(id=d["id"], config=ReviewConfig.from_dict(d["config"]),
                           **{k: d[k] for k in d if k not in ("id", "config") and k in names})
                if r.status not in TERMINAL:
                    r.status, r.error = "failed", "server restarted while the review was running"
                self.jobs[r.id] = r
            except Exception:  # noqa: BLE001 - a corrupt file must not stop the server
                continue

    def dir(self, r: Review) -> Path:
        return self.root / r.id

    def save(self, r: Review) -> None:
        with self.lock:
            d = self.dir(r)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "review.json.tmp"
            tmp.write_text(json.dumps(r.to_dict(), default=list))
            tmp.replace(d / "review.json")

    def create(self, cfg: ReviewConfig) -> Review:
        r = Review(id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], config=cfg)
        with self.lock:
            self.jobs[r.id] = r
        self.save(r)
        return r

    def list(self) -> list[Review]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda r: -r.created)

    def get(self, rid: str) -> Review | None:
        return self.jobs.get(rid)

    def remove(self, r: Review) -> None:
        with self.lock:
            self.jobs.pop(r.id, None)
        shutil.rmtree(self.dir(r), ignore_errors=True)


# ---- pure helpers ----------------------------------------------------------------------------
def diff_lines(diff: str, added_only: bool = False) -> dict[str, set[int]]:
    """New-side line numbers per file: added and context lines in hunks (where GitHub accepts inline
    comments), or only the added lines."""
    out: dict[str, set[int]] = {}
    path, line = None, 0
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else None
            if path:
                out.setdefault(path, set())
        elif ln.startswith("@@") and path:
            m = re.search(r"\+(\d+)", ln)
            line = int(m.group(1)) if m else 0
        elif path and line and not ln.startswith(("---", "diff ", "index ")):
            if ln.startswith("+"):
                out[path].add(line)
                line += 1
            elif ln.startswith(" "):
                if not added_only:
                    out[path].add(line)
                line += 1
    return out


def _match(f: str, patterns) -> bool:
    name = f.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(f, p) or fnmatch.fnmatch(name, p) for p in patterns)


def sensitive(files: list[str], extra=(), allow=()) -> list[str]:
    return [f for f in files if _match(f, tuple(SENSITIVE) + tuple(extra)) and not _match(f, allow)]


_REQ = re.compile(r"^([A-Za-z0-9_.\-]+(?:\[[^\]]*\])?)\s*==\s*(\d+)\.(\d+)\.(\d+)\s*$")


def classify(files: list[str], diff: str, title: str) -> str:
    """docs (only documentation), revert, deps-patch (only patch-level pins bumped in requirements
    files), or code."""
    if files and all(_match(f, DOC_FILES) and not _match(f, DEP_REQ_FILES) for f in files):
        return "docs"
    if title.lower().startswith("revert"):
        return "revert"
    if files and all(_match(f, DEP_REQ_FILES) for f in files):
        old, new = {}, {}
        for ln in diff.splitlines():
            if ln.startswith(("---", "+++")) or ln[:1] not in ("+", "-"):
                continue
            m = _REQ.match(ln[1:].strip())
            if not m:
                return "code"
            (old if ln[0] == "-" else new)[m.group(1).lower()] = m.groups()[1:]
        if old and old.keys() == new.keys() and all(
                old[k][:2] == new[k][:2] and old[k][2] != new[k][2] for k in old):
            return "deps-patch"
    return "code"


def linked_issues(body: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"(?i)\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+#(\d+)", body or "")})[:3]


def coverage_cmd(test_cmd: str) -> str | None:
    """The test command run under coverage, or None if it isn't a plain pytest invocation."""
    for prefix in ("python -m pytest", "python3 -m pytest", "pytest"):
        if test_cmd.startswith(prefix):
            return "python -m coverage run --data-file=.git/repofix.coverage -m pytest" + test_cmd[len(prefix):]
    return None


def coverage_of(cov: dict, added: dict[str, set[int]]) -> dict:
    """Share of the PR's added executable lines (outside tests) that the test run executed."""
    files = cov.get("files", {})
    total = covered = 0
    per = {}
    for path, lines in added.items():
        if not path.endswith(".py") or re.search(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)", path):
            continue
        f = files.get(path) or files.get("./" + path)
        if f is None:
            executable = lines   # module never imported by the tests: none of it ran
            hit = set()
        else:
            executable = lines & (set(f.get("executed_lines", [])) | set(f.get("missing_lines", [])))
            hit = lines & set(f.get("executed_lines", []))
        if executable:
            per[path] = {"covered": len(hit), "lines": len(executable)}
            total += len(executable)
            covered += len(hit)
    return {"ratio": round(covered / total, 2) if total else None, "covered": covered, "lines": total, "files": per}


def merge_passes(results: list[dict]) -> dict:
    """Combine reviewer passes: first pass's intent/summary, worst risk, comments de-duplicated by
    place (same file, lines within 3) keeping the more severe one."""
    first = results[0]
    comments: list[dict] = []
    for res in results:
        for c in res.get("comments", []):
            dup = next((d for d in comments if d["path"] == c["path"] and abs((d["line"] or 0) - (c["line"] or 0)) <= 3), None)
            if dup is None:
                comments.append(c)
            elif _RANK[c["severity"]] < _RANK[dup["severity"]]:
                comments[comments.index(dup)] = c
    level = max((r.get("risk", "high") for r in results), key=RISKS.index)
    return {**first, "comments": comments, "risk": level,
            "risk_reasons": [x for r in results for x in r.get("risk_reasons", [])][:12],
            "checked": [x for r in results for x in r.get("checked", [])][:20],
            "addressed": sorted({a for r in results for a in r.get("addressed", []) if isinstance(a, int)})}


def risk_rules(r: Review, settings: dict) -> list[dict]:
    cfg, pr, sig, cat = r.config, r.pr, r.signals, r.category
    files = [f["filename"] for f in pr.get("files", [])]
    lines = pr.get("additions", 0) + pr.get("deletions", 0)
    max_lines, max_files = cfg.max_lines or settings["max_lines"], cfg.max_files or settings["max_files"]
    ci, tests, lint, cov = sig.get("ci", {}), sig.get("tests", {}), sig.get("lint", {}), sig.get("coverage")
    allow = list(settings["sensitive_allow"]) + (list(DEP_REQ_FILES) if cat == "deps-patch" else [])
    sens = sensitive(files, settings["sensitive_extra"], allow)
    blocking = [c for c in r.comments if c["severity"] == "blocking"]
    ci_checks = ci.get("checks", [])
    ci_bad = [c["name"] for c in ci_checks if c["state"] in ("failure", "pending") and not c.get("preexisting")]
    ci_pre = [c["name"] for c in ci_checks if c.get("preexisting")]
    tests_ran = bool(ci_checks) or tests.get("ran")
    if cat in ("docs", "deps-patch"):
        cov_ok, cov_detail = True, "docs only" if cat == "docs" else "dependency bump"
    elif not cfg.run_tests:
        cov_ok, cov_detail = False, "sandbox tests were skipped"
    elif not cov or cov.get("unknown"):
        cov_ok, cov_detail = False, (cov or {}).get("unknown") or "couldn't measure"
    elif cov["ratio"] is None:
        cov_ok, cov_detail = True, "no executable code lines added"
    else:
        cov_ok = cov["ratio"] >= settings["min_coverage"]
        cov_detail = f"{cov['covered']}/{cov['lines']} added lines run ({int(cov['ratio'] * 100)}%; need {int(settings['min_coverage'] * 100)}%)"
    rules = [
        ("PR is open and not a draft", pr.get("state") == "open" and not pr.get("draft"),
         "draft" if pr.get("draft") else pr.get("state", "?")),
        ("Not your own PR (GitHub doesn't let you approve those)", pr.get("author") != r.me,
         f"author {pr.get('author')}"),
        (f"Small: at most {max_lines} lines and {max_files} files",
         lines <= max_lines and len(files) <= max_files, f"{lines} lines, {len(files)} files"),
        ("No sensitive files (CI, dependencies, Docker, migrations, auth, secrets)", not sens,
         ", ".join(sens[:6]) or ("none touched" + (" (patch-level dependency bump allowed)" if cat == "deps-patch" else ""))),
        ("CI is green", not ci_bad, ", ".join(f"{n} not passing" for n in ci_bad[:5])
         or (f"{len(ci_checks) - len(ci_pre)} check(s) passed" + (f"; {', '.join(ci_pre[:3])} fail on the base too (not caused by this PR)" if ci_pre else "")
             if ci_checks else "no CI checks on this commit")),
        ("Tests ran and nothing new fails", cat == "docs" or (tests_ran and not tests.get("new_failures")),
         "docs only" if cat == "docs" else
         ("no CI checks and sandbox tests were skipped" if not tests_ran else
          f"{len(tests.get('new_failures', []))} new failure(s) in the sandbox" if tests.get("new_failures")
          else "sandbox: no new failures" if tests.get("ran") else "covered by CI")),
        ("The tests run the changed code", cov_ok, cov_detail),
        ("No new lint or format violations", lint.get("passed", True),
         f"{sum(c['n_new'] for c in lint.get('checks', []))} new" if not lint.get("passed", True)
         else "none" if lint.get("checks") else "no checks for these files"),
        ("No blocking comments", not blocking, f"{len(blocking)} blocking (confirmed)" if blocking else "none"),
        ("Reviewer rates it low risk", r.risk.get("level") == "low", r.risk.get("level", "?")),
    ]
    return [{"rule": n, "ok": bool(ok), "detail": d} for n, ok, d in rules]


def review_body(r: Review) -> tuple[str, list[dict]]:
    """(body, inline comments) as they'll be posted."""
    inline = [{"path": c["path"], "line": c["line"], "side": "RIGHT", "body": c["body"]}
              for c in r.comments if c.get("inline")]
    extra = [c for c in r.comments if not c.get("inline")]
    body = r.summary.strip()
    if extra:
        notes = "\n".join(f"- `{c['path']}`{':' + str(c['line']) if c.get('line') else ''}: {c['body']}"
                          for c in extra)
        body = f"{body}\n\n{notes}".strip()
    return body, inline


# ---- runner -----------------------------------------------------------------------------------
class ReviewRunner(JobRunner):
    """Reuses JobRunner's sandbox, image cache, conventions profile, logging and cancel plumbing."""
    def __init__(self, store: ReviewStore, backend: str = "docker", *, profiles=None, repos=None,
                 voice: VoiceStore | None = None, feedback: FeedbackStore | None = None, **kw):
        super().__init__(store, backend, **kw)
        if profiles is not None:
            self.profiles = profiles       # shared with fix runs
            self.repos = repos or RepoRegistry(store.root / "repos", profiles)
        if repos is not None:
            self.repos = repos             # registered repos and their memory, shared with fix runs
        self.voice = voice or VoiceStore(store.root / "voice.json")
        self.feedback = feedback or FeedbackStore(store.root / "feedback.json")
        self.watcher = None                # set by serve() (watch.Watcher)

    # -- public -------------------------------------------------------------------------------
    def submit(self, cfg: ReviewConfig) -> Review:
        ref, number = parse_pr_url(cfg.pr_url)
        r = self.store.create(cfg)
        r.repo = {"slug": ref.slug, "url": ref.url, "number": number, "is_github": True}
        self._cancel[r.id] = threading.Event()
        self._log(r, f"queued review of {ref.slug}#{number} with {cfg.model} ({cfg.mode} mode"
                     + (f", {len(cfg.passes)} passes" if len(cfg.passes) > 1 else "")
                     + (", re-review" if cfg.previous else "") + (", started by the watcher" if cfg.source == "watch" else "") + ")")
        self.pool.submit(self._run, r)
        return r

    def rereview(self, r: Review) -> Review:
        """Review the PR again, focusing on what changed since `r` (keeps r's settings)."""
        if not r.repo.get("head_sha"):
            raise ValueError("the earlier review never got as far as the PR's code")
        return self.submit(dataclasses.replace(r.config, previous=r.id, source=r.config.source))

    def settings(self, slug: str) -> dict:
        return {**DEFAULT_SETTINGS, **(self.feedback.get()["repos"].get(slug, {}).get("settings") or {})}

    def set_settings(self, slug: str, new: dict) -> dict:
        clean = {}
        for k, default in DEFAULT_SETTINGS.items():
            if k not in new:
                continue
            v = new[k]
            if isinstance(default, list):
                clean[k] = [str(x).strip() for x in (v if isinstance(v, list) else str(v).split(",")) if str(x).strip()][:30]
            elif isinstance(default, float):
                clean[k] = max(0.0, min(1.0, float(v)))
            else:
                clean[k] = max(0, int(v))
        with self.feedback.lock:
            d = self.feedback.get()
            repo = d["repos"].setdefault(slug, {})
            repo["settings"] = {**(repo.get("settings") or {}), **clean}
            self.feedback._put(d)
        return self.settings(slug)

    def post(self, r: Review, wait: bool = False) -> None:
        retry = r.status == "failed" and r.decision and not r.posted and (r.error or "").startswith("posting failed")
        if r.status != "ready" and not retry:
            raise ValueError("this review isn't waiting to be posted" + (
                "; the PR has new commits, so run the review again" if r.status == "stale" else ""))
        if r.draft and not r.learned:
            self._learn(r)
        r.error = None
        r.status = "posting"
        self.store.save(r)
        (self._post(r) if wait else self.pr_pool.submit(self._post, r))

    def edit(self, r: Review, summary: str | None = None, comments: list[dict] | None = None,
             event: str | None = None) -> None:
        """Change the text before it's posted. `comments` is [{"index", "body"?, "drop"?}]."""
        if r.status != "ready":
            raise ValueError("only a review waiting to be posted can be edited")
        if summary is not None:
            r.summary = str(summary).strip()[:4000]
        drop = set()
        for c in comments or []:
            i = int(c.get("index", -1))
            if not 0 <= i < len(r.comments):
                raise ValueError(f"no comment #{i}")
            if c.get("drop"):
                drop.add(i)
            elif c.get("body") is not None:
                r.comments[i]["body"] = str(c["body"]).strip()[:3000]
                r.comments[i]["tells"] = tells(r.comments[i]["body"])
        r.comments = [c for i, c in enumerate(r.comments) if i not in drop]
        if event is not None:
            if event not in ("APPROVE", "COMMENT"):
                raise ValueError("event must be APPROVE or COMMENT")
            if event != r.decision.get("event"):
                r.decision = {"event": event, "why": "changed by you", "was": r.decision}
        self._log(r, "edited by you")
        self._write_report(r)
        self.store.save(r)

    def outcome(self, r: Review) -> dict:
        """What happened to the posted comments: resolved, replied to by someone else, or ignored."""
        if not r.posted or not r.posted.get("id"):
            raise ValueError("this review wasn't posted")
        data = self._forge(r).review_threads(r.repo["number"])
        mine = [t for t in data["threads"] if t["comments"] and t["comments"][0].get("review_id") == r.posted["id"]]
        items = []
        for t in mine:
            replies = [c for c in t["comments"][1:] if c.get("author") != r.me]
            items.append({"path": t["path"], "line": t["line"], "resolved": t["resolved"], "replies": len(replies),
                          "last_reply": replies[-1]["body"][:300] if replies else "",
                          "status": "resolved" if t["resolved"] else "replied" if replies else "open"})
        changed = self._code_changed(r, items)
        for i in items:
            i["code_changed"] = changed.get((i["path"], i["line"])) if changed is not None else None
            if i["code_changed"]:
                i["status"] = "addressed"          # the lines it was about changed: the strongest signal
        r.outcome = {"checked": time.time(), "pr_state": "merged" if data["merged"] else data["state"],
                     "threads": items, "addressed": sum(i["status"] == "addressed" for i in items),
                     "resolved": sum(i["status"] == "resolved" for i in items),
                     "replied": sum(i["status"] == "replied" for i in items),
                     "open": sum(i["status"] == "open" for i in items), "code_checked": changed is not None}
        self._log(r, f"outcome: PR {r.outcome['pr_state']}; {r.outcome['addressed']} addressed in the code, "
                     f"{r.outcome['resolved']} resolved without a change there, "
                     f"{r.outcome['replied']} replied to, {r.outcome['open']} still open")
        self._write_report(r)
        self.store.save(r)
        return r.outcome

    def _code_changed(self, r: Review, items: list[dict], window: int = 3) -> dict | None:
        """{(path, line): did later commits on the PR change the lines around that comment?} by
        fetching the PR's current head into the review's checkout and diffing it against the commit
        the review was on. None when there's no checkout to diff in."""
        repo = self.store.dir(r) / "repo"
        if not (repo / ".git").exists() or not r.repo.get("head_sha"):
            return None
        try:
            self._forge(r).fetch_pr(repo, r.repo["number"], r.pr.get("base_ref") or r.repo.get("base_branch", "main"))
            now = git(repo, "rev-parse", "refs/remotes/pr/head").strip()
        except Exception:  # noqa: BLE001 - the PR's branch may be gone after a merge
            return None
        out = {}
        for i in items:
            if not i.get("path") or not i.get("line"):
                continue
            if now == r.repo["head_sha"]:
                out[(i["path"], i["line"])] = False
                continue
            diff = git(repo, "diff", "-U0", r.repo["head_sha"], now, "--", i["path"])
            lo, hi = i["line"] - window, i["line"] + window
            hit = False
            for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+", diff, re.M):
                start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
                end = start + max(n, 1) - 1      # n == 0: an insertion after line `start`
                if start <= hi and end >= lo:
                    hit = True
                    break
            out[(i["path"], i["line"])] = hit
        return out

    def refresh_voice(self) -> dict:
        """Re-learn your voice from your recent GitHub PR comments (keeps your notes)."""
        from .forge import RepoRef
        from .voice import refresh
        forge = self.forge_factory(RepoRef("https://github.com/_/_.git", "_", "_"), self.store.root)
        return refresh(self.voice, forge)

    def approvals_last_day(self) -> int:
        cutoff = time.time() - 86400
        return sum(1 for x in self.store.list() if x.posted and x.posted.get("event") == "APPROVE"
                   and x.posted.get("at", 0) >= cutoff)

    def delete(self, r: Review) -> None:
        if r.status not in TERMINAL:
            raise ValueError("this review is still running; cancel it or wait for it to finish")
        self.store.remove(r)
        self._cancel.pop(r.id, None)
        self._forges.pop(r.id, None)

    # -- pipeline -----------------------------------------------------------------------------
    def _forge(self, r: Review):
        f = self._forges.get(r.id)
        if f is None:
            ref, _ = parse_pr_url(r.config.pr_url)
            f = self._forges[r.id] = self.forge_factory(ref, self.store.dir(r))
        return f

    def _base_env(self, r: Review) -> RepoEnv:
        return RepoEnv(self.store.dir(r) / "base", backend=self.backend, image=r.image)

    def _run(self, r: Review) -> None:
        cfg = r.config
        with llm_cache.track() as usage:
            try:
                self._pipeline(r)
            except Cancelled:
                r.status, r.finished = "cancelled", time.time()
                self._log(r, "cancelled")
            except Exception as e:  # noqa: BLE001
                r.status, r.finished, r.error = "failed", time.time(), f"{type(e).__name__}: {e}"
                self._log(r, f"failed: {r.error}")
                (self.store.dir(r) / "error.txt").write_text(traceback.format_exc())
            finally:
                from ..evaluation import estimate_cost
                r.cost = {"usage": dict(usage), "usd": estimate_cost(cfg.model, usage)}
                if usage.get("calls") or usage.get("cached_calls"):
                    usd = r.cost["usd"]
                    self._log(r, f"cost: {usage.get('calls', 0)} paid model call(s), {usage.get('cached_calls', 0)} from cache"
                                 + (f", about ${usd:.2f}" if usd is not None else ""))
                self._write_report(r)
                self.store.save(r)

    def _pipeline(self, r: Review) -> None:
        cfg = r.config
        try:
            self.check_credentials(cfg.model)
            self.policy_factory(cfg.model)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"cannot use model {cfg.model!r}: {e}") from None
        self.store.dir(r).mkdir(parents=True, exist_ok=True)
        forge = self._forge(r)
        number = r.repo["number"]

        self._stage(r, "fetching", f"fetching {r.repo['slug']}#{number} from GitHub")
        r.me = forge.whoami()
        pr = forge.pr(number)
        files = forge.pr_files(number)
        r.pr = {"title": pr.get("title", ""), "body": (pr.get("body") or "")[:20000],
                "author": (pr.get("user") or {}).get("login", "?"), "url": pr.get("html_url", cfg.pr_url),
                "state": pr.get("state"), "draft": bool(pr.get("draft")), "merged": bool(pr.get("merged")),
                "base_ref": pr["base"]["ref"], "head_ref": pr["head"]["ref"], "head_sha": pr["head"]["sha"],
                "additions": pr.get("additions", 0), "deletions": pr.get("deletions", 0),
                "files": [{"filename": f["filename"], "status": f.get("status", ""),
                           "additions": f.get("additions", 0), "deletions": f.get("deletions", 0)}
                          for f in files]}
        self._log(r, f"\"{r.pr['title']}\" by {r.pr['author']}: {len(files)} file(s), "
                     f"+{r.pr['additions']}/-{r.pr['deletions']}; you are {r.me}")
        if pr.get("state") != "open":
            raise RuntimeError(f"the PR is {'merged' if pr.get('merged') else pr.get('state')}; only open PRs are reviewed")
        self._context(r, forge)

        self._stage(r, "cloning", "cloning the repo and fetching the PR")
        repo, base = self.store.dir(r) / "repo", self.store.dir(r) / "base"
        for p in (repo, base):
            if p.exists():
                shutil.rmtree(p)
        forge.clone(repo)
        forge.fetch_pr(repo, number, r.pr["base_ref"])
        head = git(repo, "rev-parse", "refs/remotes/pr/head").strip()
        if head != r.pr["head_sha"]:
            self._log(r, f"the PR moved while fetching ({r.pr['head_sha'][:8]} -> {head[:8]}); reviewing {head[:8]}")
            r.pr["head_sha"] = head
        git(repo, "checkout", "--quiet", "--detach", head)
        merge_base = git(repo, "merge-base", "refs/remotes/pr/base", head).strip()
        git(repo, "worktree", "add", "--quiet", "--detach", str(base), merge_base)
        diff = git(repo, "diff", "--no-color", merge_base, head)
        (self.store.dir(r) / "pr.diff").write_text(diff)
        r.repo.update(base_sha=merge_base, head_sha=head, base_branch=r.pr["base_ref"])
        from .jobs import detect_test_cmd
        js = detect_test_cmd(r.config.test_cmd, repo)
        if js:
            r.config.test_cmd = js
            self._log(r, f"JavaScript / TypeScript repo: running its tests with `{js}`")
        r.category = classify([f["filename"] for f in r.pr["files"]], diff, r.pr["title"])
        self._log(r, f"head {head[:10]}, merge base {merge_base[:10]}; kind of change: {r.category}")
        self._history(r, repo, merge_base)
        self._delta(r, repo, head)

        if self.backend == "docker" and self.build_image is not None:
            self._stage(r, "setup", "installing dependencies into a sandbox image (network on, one time)")
            self._env_image(r, repo)
        if cfg.profile:
            self._stage(r, "profiling", "loading the repo's profile and memory" if self.repos.ready(r.repo["slug"])
                        else "registering the repo: profiling it once")
            self._profile(r, repo)
        if cfg.run_tests and self.backend == "docker":
            self._install_tools(r, repo, ["coverage>=7.4"])

        self._stage(r, "checking", "checking CI, tests and the repo's checks")
        self._signals(r, forge, diff)

        self._stage(r, "reviewing", "reviewer agent is reading the PR"
                    + (f" ({len(cfg.passes)} passes: {', '.join(cfg.passes)})" if len(cfg.passes) > 1 else ""))
        self._review(r, diff)
        if cfg.verify and any(c.get("claim") == "bug" and c["severity"] in ("blocking", "suggestion") for c in r.comments):
            self._stage(r, "verifying", "checking each claimed bug before it's posted")
            self._verify_claims(r)
        self._stage(r, "editing", "checking the comments read like you")
        self._edit_voice(r)
        self._decide(r)
        self._write_report(r)

        trusted, streak = self.feedback.trusted(r.repo["slug"], cfg.trust_required)
        if cfg.mode == "auto" and not trusted:
            r.held = (f"Auto-post isn't earned yet for {r.repo['slug']}: {streak} of {cfg.trust_required} drafts "
                      f"in a row posted unchanged. This one waits for you.")
            self._log(r, r.held)
        if cfg.mode == "auto" and trusted:
            r.status = "posting"
            self.store.save(r)
            self._post(r)
        else:
            r.draft = snapshot(r.summary, r.comments, r.decision["event"])
            r.status, r.finished = "ready", time.time()
            self._log(r, f"ready: {r.decision['event']} with {len(r.comments)} comment(s); press Post to send it")

    # -- steps ----------------------------------------------------------------------------------
    def _context(self, r: Review, forge) -> None:
        ctx = {"discussion": [], "issues": []}
        try:
            ctx["discussion"] = [{**c, "body": c["body"][:1500]} for c in forge.pr_discussion(r.repo["number"])
                                 if c.get("body", "").strip()]
        except (ForgeError, AttributeError) as e:
            self._log(r, f"couldn't read the PR discussion: {str(e)[:200]}")
        for n in linked_issues(r.pr["body"]):
            try:
                i = forge.issue(n)
                ctx["issues"].append({"number": n, "title": i.get("title", ""), "body": (i.get("body") or "")[:3000]})
            except (ForgeError, AttributeError):
                pass
        r.context = ctx
        self._log(r, f"context: {len(ctx['discussion'])} comment(s) in the discussion"
                     + (f", linked issue(s) {', '.join('#' + str(i['number']) for i in ctx['issues'])}" if ctx["issues"] else ""))

    def _history(self, r: Review, repo: Path, merge_base: str) -> None:
        hist = {}
        for f in [f["filename"] for f in r.pr["files"]][:10]:
            try:
                out = git(repo, "log", "-5", "--format=%h %ad %s", "--date=short", merge_base, "--", f).strip()
            except ForgeError:
                continue
            if out:
                hist[f] = out.splitlines()
        r.context["history"] = hist
        reverts = [ln for lines in hist.values() for ln in lines if " revert" in ln.lower()]
        if reverts:
            self._log(r, f"history: {len(reverts)} recent revert(s) in the changed files")

    def _delta(self, r: Review, repo: Path, head: str) -> None:
        if not r.config.previous:
            return
        prev = self.store.get(r.config.previous)
        if prev is None or not prev.repo.get("head_sha"):
            self._log(r, "the earlier review is gone; reviewing the whole PR")
            return
        ph = prev.repo["head_sha"]
        d = {"previous": prev.id, "prev_head": ph, "earlier": [
            {"n": i, "path": c["path"], "line": c.get("line"), "body": c["body"], "severity": c["severity"]}
            for i, c in enumerate(prev.comments)], "diff": ""}
        try:
            git(repo, "cat-file", "-e", f"{ph}^{{commit}}")
            d["diff"] = git(repo, "diff", "--no-color", ph, head)[:40000]
            d["files"] = changed_files(d["diff"])
        except ForgeError:
            d["note"] = "the earlier head is gone (force-push); reviewing the whole PR"
        r.delta = d
        self._log(r, f"re-review since {ph[:8]}: " + (f"{len(d.get('files', []))} file(s) changed" if d["diff"] else d.get("note", "")))

    def _signals(self, r: Review, forge, diff: str) -> None:
        cfg = r.config
        try:
            checks = forge.checks(r.repo["head_sha"])
        except ForgeError as e:
            checks = []
            self._log(r, f"couldn't read CI status: {str(e)[:200]}")
        if any(c["state"] == "failure" for c in checks):
            try:                       # a check that fails on the base commit too isn't this PR's doing
                base_bad = {c["name"] for c in forge.checks(r.repo["base_sha"]) if c["state"] == "failure"}
            except ForgeError:
                base_bad = set()
            for c in checks:
                if c["state"] == "failure" and c["name"] in base_bad:
                    c["preexisting"] = True
        bad = [c for c in checks if c["state"] in ("failure", "pending") and not c.get("preexisting")]
        pre = [c for c in checks if c.get("preexisting")]
        r.signals["ci"] = {"checks": checks, "state": "none" if not checks else "failing" if bad else "passing"}
        self._log(r, "CI: no checks on this commit" if not checks else
                     f"CI: {len(checks) - len(bad) - len(pre)}/{len(checks)} passing"
                     + (f" ({', '.join(c['name'] + ' ' + c['state'] for c in bad[:4])})" if bad else "")
                     + (f"; {len(pre)} failing on the base commit too, so not caused by this PR" if pre else ""))
        self._check(r)
        if cfg.run_tests:
            with self._base_env(r) as env:
                before = run_suite(env, cfg.test_cmd, cfg.test_timeout)
            self._check(r)
            after, cov = self._head_tests(r, diff)
            usable = after.parsed or after.returncode in (0, 5)
            r.signals["tests"] = {"ran": bool(usable), "base_failed": len(before.failed), "head_failed": len(after.failed),
                                  "head_passed": len(after.passed), "new_failures": sorted(after.failed - before.failed),
                                  "fixed": sorted(before.failed - after.failed), "timed_out": after.timed_out}
            r.signals["coverage"] = cov
            t = r.signals["tests"]
            self._log(r, "tests: couldn't run the suite" if not usable else
                         f"tests: {t['head_passed']} passed, {t['head_failed']} failing on the PR "
                         f"({len(t['new_failures'])} new, {len(t['fixed'])} fixed vs the base)")
            self._log(r, "coverage: " + (cov["unknown"] if cov.get("unknown") else "no executable code lines added"
                                         if cov["ratio"] is None else f"{cov['covered']}/{cov['lines']} added lines run by the tests"))
        else:
            r.signals["tests"] = {"ran": False, "skipped": True}
        self._check(r)
        checks_cfg = (r.profile or {}).get("checks") or []
        if checks_cfg:
            r.signals["lint"] = gate(lambda: self._base_env(r), lambda: self._env(r), checks_cfg,
                                     changed_files(diff), min(cfg.test_timeout, 600))
            n = sum(c["n_new"] for c in r.signals["lint"]["checks"])
            self._log(r, f"repo checks: {n} new violation(s) in the changed files")

    def _head_tests(self, r: Review, diff: str):
        """Run the tests on the PR head, under coverage when possible: (TestRun, coverage dict)."""
        cfg = r.config
        cc = coverage_cmd(cfg.test_cmd)
        with self._env(r) as env:
            if cc:
                run = run_suite(env, cc, cfg.test_timeout)
                if "No module named coverage" not in run.output:
                    env.run("python -m coverage json --data-file=.git/repofix.coverage -o .git/repofix-cov.json -q", timeout=120)
                    try:
                        cov = coverage_of(json.loads(env.sandbox.read_file(".git/repofix-cov.json")),
                                          diff_lines(diff, added_only=True))
                    except (FileNotFoundError, ValueError):
                        cov = {"unknown": "coverage didn't produce a report"}
                    return run, cov
            run = run_suite(env, cfg.test_cmd, cfg.test_timeout)
            return run, {"unknown": "coverage isn't installed in the sandbox" if cc else "not a pytest command"}

    def _task(self, r: Review, diff: str) -> str:
        sig = r.signals
        facts = [f"CI: {sig['ci']['state']}"]
        if sig.get("tests", {}).get("ran"):
            facts.append(f"Tests in the sandbox: new failures {sig['tests']['new_failures'] or 'none'}; "
                         f"fixed {sig['tests']['fixed'] or 'none'}")
        cov = sig.get("coverage") or {}
        if cov.get("files"):
            facts.append("Added lines the tests run: " + ", ".join(f"{p} {v['covered']}/{v['lines']}" for p, v in cov["files"].items()))
        for c in sig.get("lint", {}).get("checks", []):
            facts.append(f"{c['name']}: {c['n_new']} new violation(s)" + (": " + "; ".join(c["new"][:8]) if c["new"] else ""))
        parts = [f"PR #{r.repo['number']} in {r.repo['slug']} by {r.pr['author']}: {r.pr['title']}",
                 f"Description:\n{r.pr['body'] or '(none)'}"]
        for i in r.context.get("issues", []):
            parts.append(f"Linked issue #{i['number']}: {i['title']}\n{i['body']}")
        if r.context.get("discussion"):
            parts.append("Discussion so far (don't repeat points already made):\n" + "\n".join(
                f"- {c['author']}{' on ' + str(c['path']) + ':' + str(c.get('line')) if c.get('path') else ''}: {c['body']}"
                for c in r.context["discussion"][-20:]))
        if r.context.get("history"):
            parts.append("Recent history of the changed files:\n" + "\n".join(
                f"{f}:\n" + "\n".join(f"  {ln}" for ln in lines) for f, lines in r.context["history"].items()))
        parts.append("What the automated checks found:\n" + "\n".join(f"- {f}" for f in facts))
        mem = (memory_text(r.profile, self.repos.notes(r.repo["slug"]), query="\n\n".join(parts))
               if r.profile else "")
        if mem:
            parts.append(mem)
        dropped = dropped_block(self.feedback.repo(r.repo["slug"])["dropped"])
        if dropped:
            parts.append(dropped)
        if r.delta.get("earlier"):
            parts.append("This is a re-review. Your earlier comments on this PR, numbered:\n" + "\n".join(
                f"[{c['n']}] ({c['severity']}) {c['path']}:{c.get('line')}: {c['body']}" for c in r.delta["earlier"])
                + "\nFocus on what changed since then; list in \"addressed\" the numbers of earlier comments this "
                  "version addresses; don't repeat earlier comments that still apply unless they matter.")
            if r.delta.get("diff"):
                parts.append(f"What changed since your last review:\n```diff\n{r.delta['diff']}\n```")
        parts.append(f"The full diff (merge base {r.repo['base_sha'][:10]} -> head {r.repo['head_sha'][:10]}):\n"
                     f"```diff\n{diff[:60000]}\n```" + ("\n(diff truncated)" if len(diff) > 60000 else ""))
        return "\n\n".join(parts)

    def _review(self, r: Review, diff: str) -> None:
        cfg = r.config
        task = self._task(r, diff)
        valid = diff_lines(diff)
        results = []
        for name in cfg.passes:
            prompt = REVIEW_PROMPT + (f"\n\n{PASSES[name]}" if PASSES[name] else "") + "\n\n" + voice_block(self.voice.get())
            with self._env(r) as env:
                res = run_agent(self.policy_factory(cfg.model), env, task, None, max(cfg.max_steps, 30),
                                on_step=self._step_logger(r, label=f"{name} step" if len(cfg.passes) > 1 else "review step"),
                                options=_Prompt(prompt=prompt, step_notice=5))
                raw = _read_json(env, REVIEW_FILE)
            self._save_trajectory(r, name, prompt, task, res.trajectory)
            if isinstance(raw, dict):
                results.append(self._parse(raw, valid, name))
            else:
                self._log(r, f"the {name} pass didn't write a review")
            self._check(r)
        if not results:
            raise RuntimeError("the reviewer agent didn't write its review; try again or use a stronger model")
        m = merge_passes(results)
        r.intent, r.summary, r.checked = m["intent"], m["summary"], m["checked"]
        r.comments = [{**c, "cid": i} for i, c in enumerate(m["comments"])]
        r.risk = {"level": m["risk"], "reasons": m["risk_reasons"]}
        if r.delta.get("earlier"):
            r.delta["addressed"] = [a for a in m["addressed"] if 0 <= a < len(r.delta["earlier"])]
        counts = [f"{n} {s}" for s in SEVERITIES if (n := sum(c["severity"] == s for c in r.comments))]
        self._log(r, f"reviewer: {len(r.comments)} comment(s) ({', '.join(counts) or 'none'}), risk {r.risk['level']}"
                     + (f"; {len(r.delta['addressed'])} earlier point(s) addressed" if r.delta.get("earlier") else ""))

    def _save_trajectory(self, r: Review, name: str, system: str, task: str, steps) -> None:
        """The reviewer's episode, for RL (pipeline/rl_review.py): what it was told and what it did."""
        try:
            (self.store.dir(r) / f"trajectory-{name}.json").write_text(json.dumps(
                {"pass": name, "model": r.config.model, "system": system, "task": task,
                 "steps": [asdict(st) for st in steps]}))
        except (OSError, TypeError) as e:
            self._log(r, f"couldn't save the reviewer's trajectory: {e}")

    @staticmethod
    def _parse(raw: dict, valid: dict[str, set[int]], name: str) -> dict:
        comments = []
        for c in raw.get("comments") or []:
            if not isinstance(c, dict) or not _text(c.get("body"), 1) or not _text(c.get("path"), 1):
                continue
            path = _text(c["path"], 300).removeprefix("b/").removeprefix("./")
            try:
                line = int(c.get("line") or 0)
            except (TypeError, ValueError):
                line = 0
            comments.append({"path": path, "line": line or None, "body": _text(c["body"], 3000),
                             "severity": c.get("severity") if c.get("severity") in SEVERITIES else "suggestion",
                             "claim": "bug" if c.get("claim") == "bug" else "other",
                             "evidence": _text(c.get("evidence"), 2000), "pass": name,
                             "inline": bool(line and line in valid.get(path, set()))})
        return {"intent": _text(raw.get("intent"), 2000), "summary": _text(raw.get("summary"), 4000),
                "comments": comments, "risk": raw.get("risk") if raw.get("risk") in RISKS else "high",
                "risk_reasons": [_text(x, 300) for x in raw.get("risk_reasons") or [] if _text(x, 300)][:10],
                "checked": [_text(x, 300) for x in raw.get("checked") or [] if _text(x, 300)][:20],
                "addressed": [a for a in raw.get("addressed") or [] if isinstance(a, int)]}

    def _verify_claims(self, r: Review) -> None:
        todo = [c for c in r.comments if c.get("claim") == "bug" and c["severity"] in ("blocking", "suggestion")]
        todo.sort(key=lambda c: _RANK[c["severity"]])
        for c in todo[:r.config.max_verify]:
            task = (f"Claim about {c['path']}:{c.get('line')} in PR #{r.repo['number']} ({r.pr['title']}):\n\n"
                    f"{c['body']}\n\nThe reviewer's evidence: {c.get('evidence') or '(none)'}")
            with self._env(r) as env:
                run_agent(self.policy_factory(r.config.model), env, task, r.config.test_cmd, 15,
                          on_step=self._step_logger(r, label="verify step"),
                          options=_Prompt(prompt=VERIFY_PROMPT, step_notice=3))
                raw = _read_json(env, VERIFY_FILE)
            ok = isinstance(raw, dict) and raw.get("confirmed") is True
            c["verified"] = ok
            c["verify_evidence"] = _text((raw or {}).get("evidence") if isinstance(raw, dict) else "", 2000)
            if not ok:
                c["was"] = c["severity"]
                c["severity"] = "question"
                c["rephrase"] = True
            self._log(r, f"verify {c['path']}:{c.get('line')}: " + ("confirmed" if ok else f"not confirmed; {c['was']} -> question"))
            self._check(r)
        for c in todo[r.config.max_verify:]:
            c["verified"] = None

    def _texts(self, r: Review) -> list[str]:
        return [r.summary] + [c["body"] for c in r.comments]

    def _set_texts(self, r: Review, texts: list[str]) -> None:
        r.summary = texts[0]
        for c, t in zip(r.comments, texts[1:]):
            c["body"] = t

    def _edit_voice(self, r: Review) -> None:
        texts = self._texts(r)
        found = [tells(t) for t in texts]
        rephrase = [False] + [bool(c.get("rephrase")) for c in r.comments]
        r.voice = {"tells_before": sum(map(len, found)), "edited": False}
        if any(found) or any(rephrase):
            def note(f, q):
                parts = ([f"AI giveaways: {', '.join(f)}"] if f else []) + (
                    ["couldn't be confirmed: rephrase it as a genuine question"] if q else [])
                return "; ".join(parts) or "fine"
            listing = "\n\n".join(f"[{i}] ({note(f, q)})\n{t}" for i, (t, f, q) in enumerate(zip(texts, found, rephrase)))
            prompt = EDITOR_PROMPT + "\n\n" + voice_block(self.voice.get())
            with self._env(r) as env:
                run_agent(self.policy_factory(r.config.model), env, f"Texts to edit:\n\n{listing}", None, 8,
                          on_step=self._step_logger(r, label="voice step"),
                          options=_Prompt(prompt=prompt, step_notice=3))
                raw = _read_json(env, VOICE_FILE)
            new = raw.get("texts") if isinstance(raw, dict) else None
            if isinstance(new, list) and len(new) == len(texts) and all(isinstance(t, str) and t.strip() for t in new):
                self._set_texts(r, [t.strip()[:4000] for t in new])
                r.voice["edited"] = True
            else:
                self._log(r, "voice editor didn't return usable text; keeping the original wording")
        for c in r.comments:
            c["tells"] = tells(c["body"])
            c.pop("rephrase", None)
        r.voice["tells_after"] = sum(map(len, (tells(t) for t in self._texts(r))))
        self._log(r, f"voice: {r.voice['tells_before']} AI giveaway(s) found"
                     + (f", {r.voice['tells_after']} left after the rewrite" if r.voice["edited"] else ""))

    def _decide(self, r: Review) -> None:
        settings = self.settings(r.repo["slug"])
        rules = risk_rules(r, settings)
        low = all(x["ok"] for x in rules)
        r.risk.update(rules=rules, low=low, settings=settings)
        failed = [x for x in rules if not x["ok"]]
        cap = settings["daily_approve_cap"]
        if low and r.config.auto_approve and cap and self.approvals_last_day() >= cap:
            r.decision = {"event": "COMMENT", "why": f"low risk, but the daily approval cap ({cap}) is reached",
                          "would_approve_if": ["fewer than the daily cap of approvals in the last 24 hours"]}
        elif low and r.config.auto_approve:
            r.decision = {"event": "APPROVE", "why": "every low-risk check passed"
                          + (f" ({r.category} change)" if r.category != "code" else ""), "would_approve_if": []}
        elif low:
            r.decision = {"event": "COMMENT", "why": "low risk, but auto-approve is off", "would_approve_if": ["auto-approve on"]}
        else:
            r.decision = {"event": "COMMENT", "why": "not low risk; failed: " + "; ".join(
                f"{x['rule']} ({x['detail']})" for x in failed), "would_approve_if": [x["rule"] for x in failed]}
        self._log(r, f"decision: {r.decision['event']} ({r.decision['why']})")

    def _learn(self, r: Review) -> None:
        """Compare what you're posting with the agent's draft, and keep what it teaches."""
        ch = changes(r.draft, r.summary, r.comments, r.decision.get("event", "COMMENT"))
        stats = self.feedback.record(r.repo["slug"], r.id, ch)
        mine = [e["after"] for e in ch["edited"]] + ([ch["summary"]["after"]] if ch["summary"] else [])
        new = clean_samples(mine)
        if new:
            v = self.voice.get()
            v["samples"] = new + [s for s in v["samples"] if s not in new]
            self.voice.put(v)
        r.learned = {"unchanged": ch["unchanged"], "edited": len(ch["edited"]), "dropped": len(ch["dropped"]),
                     "summary_edited": bool(ch["summary"]), "event_changed": ch["event"],
                     "new_voice_samples": len(new), "streak": stats["streak"]}
        self._log(r, "learned: " + ("posted unchanged" if ch["unchanged"] else
                                     f"{len(ch['edited'])} comment(s) rewritten, {len(ch['dropped'])} dropped"
                                     + (", summary rewritten" if ch["summary"] else "")
                                     + (f", changed to {ch['event']['after']}" if ch["event"] else ""))
                  + f"; {len(new)} new voice sample(s); trust streak for {r.repo['slug']} is {stats['streak']}")

    def _post(self, r: Review) -> None:
        forge = self._forge(r)
        try:
            current = forge.pr(r.repo["number"])
            if current.get("state") != "open":
                raise ValueError(f"the PR is now {current.get('state')}")
            if current["head"]["sha"] != r.repo["head_sha"]:
                r.status, r.finished = "stale", time.time()
                self._log(r, f"not posted: the PR has new commits ({r.repo['head_sha'][:8]} -> "
                             f"{current['head']['sha'][:8]}); run a re-review")
                return
            body, inline = review_body(r)
            event = r.decision["event"]
            if event == "APPROVE" and r.pr.get("author") == r.me:
                event = "COMMENT"
            if not body and not inline and event == "COMMENT":
                body = "lgtm"
            self._log(r, f"posting {event} with {len(inline)} inline comment(s)")
            res = forge.post_review(r.repo["number"], r.repo["head_sha"], body, event, inline)
            r.posted = {"id": res.get("id"), "url": res.get("html_url", r.pr.get("url")), "event": event,
                        "at": time.time(), "body": body, "inline": inline}
            r.status, r.finished = "posted", time.time()
            self._log(r, f"posted: {r.posted['url']}")
        except (ForgeError, ValueError, KeyError) as e:
            r.status, r.finished, r.error = "failed", time.time(), f"posting failed: {str(e)[:500]}"
            self._log(r, r.error)
        finally:
            self._write_report(r)
            self.store.save(r)

    # -- the record for the user ----------------------------------------------------------------
    def _write_report(self, r: Review) -> None:
        self.store.dir(r).mkdir(parents=True, exist_ok=True)
        (self.store.dir(r) / "report.md").write_text(report_md(r))


def report_md(r: Review) -> str:
    pr, sig = r.pr, r.signals
    body, inline = review_body(r)
    usd = (r.cost or {}).get("usd")
    L = [f"# Review: {r.repo.get('slug')}#{r.repo.get('number')}: {pr.get('title', '')}", "",
         f"- PR: {pr.get('url', r.config.pr_url)} by {pr.get('author', '?')} "
         f"({pr.get('head_ref', '?')} -> {pr.get('base_ref', '?')}); kind of change: {r.category or '?'}",
         f"- Reviewed commit {r.repo.get('head_sha', '?')[:10]} against merge base {r.repo.get('base_sha', '?')[:10]}"
         + (f"; re-review since {r.delta['prev_head'][:10]}" if r.delta.get("prev_head") else ""),
         f"- Model {r.config.model}; passes {', '.join(r.config.passes)}; mode {r.config.mode}; "
         f"auto-approve {'on' if r.config.auto_approve else 'off'}; started by {r.config.source}",
         f"- Status: {r.status}" + (f" ({r.error})" if r.error else ""),
         f"- Cost: {(r.cost or {}).get('usage', {}).get('calls', 0)} paid model call(s)" + (f", about ${usd:.2f}" if usd is not None else ""),
         "", "## What the PR is for", "", r.intent or "(not determined)", ""]
    L += ["## What was checked", ""]
    ctx = r.context or {}
    if ctx.get("issues"):
        L.append("- Linked issues: " + ", ".join(f"#{i['number']} {i['title']}" for i in ctx["issues"]))
    L.append(f"- Discussion read: {len(ctx.get('discussion', []))} comment(s)")
    ci = sig.get("ci", {})
    L.append(f"- CI: {ci.get('state', '?')}" + (": " + ", ".join(f"{c['name']} {c['state']}" for c in ci.get("checks", [])[:10])
                                               if ci.get("checks") else ""))
    t = sig.get("tests", {})
    L.append("- Tests: skipped" if t.get("skipped") else "- Tests: couldn't run" if not t.get("ran") else
             f"- Tests (sandbox, base vs PR): {t['head_passed']} passed, {t['head_failed']} failing on the PR; "
             f"new failures: {', '.join(t['new_failures']) or 'none'}; fixed: {', '.join(t['fixed']) or 'none'}")
    cov = sig.get("coverage") or {}
    if cov:
        L.append("- Coverage of added lines: " + (cov["unknown"] if cov.get("unknown") else "no executable lines added"
                                                  if cov.get("ratio") is None else f"{cov['covered']}/{cov['lines']}"))
    lint = sig.get("lint", {})
    if lint.get("checks"):
        L.append("- Repo checks on changed files: " + ", ".join(f"{c['name']} {c['n_new']} new" for c in lint["checks"]))
    if r.checked:
        L.append("- Reviewer agent looked at: " + "; ".join(r.checked))
    if r.voice:
        L.append(f"- Voice: {r.voice.get('tells_before', 0)} AI giveaway(s) found"
                 + (f", rewritten ({r.voice.get('tells_after', 0)} left)" if r.voice.get("edited") else ""))
    if r.delta.get("earlier"):
        L.append(f"- Earlier comments addressed: {', '.join(str(a) for a in r.delta.get('addressed', [])) or 'none'} "
                 f"of {len(r.delta['earlier'])}")
    L += ["", "## Findings", ""]
    if not r.comments:
        L.append("No comments.")
    for c in r.comments:
        where = f"{c['path']}:{c['line']}" if c.get("line") else c["path"]
        ver = (" (bug confirmed)" if c.get("verified") else f" (bug claim not confirmed: was {c.get('was')})"
               if c.get("verified") is False else "")
        L.append(f"- **{c['severity']}** `{where}`{ver}{'' if c.get('inline') else ' (not on a diff line: moved to the body)'}: {c['body']}")
    L += ["", "## Risk", "", f"Reviewer's rating: {r.risk.get('level', '?')}."]
    L += [f"- {x}" for x in r.risk.get("reasons", [])]
    if r.risk.get("rules"):
        L += ["", "| Check | Result | Detail |", "|---|---|---|"]
        L += [f"| {x['rule']} | {'pass' if x['ok'] else 'FAIL'} | {x['detail']} |" for x in r.risk["rules"]]
    L += ["", "## Decision", "", f"{r.decision.get('event', '?')}: {r.decision.get('why', '')}"]
    if r.decision.get("would_approve_if"):
        L.append("Would approve if: " + "; ".join(r.decision["would_approve_if"]))
    if r.held:
        L.append(r.held)
    if r.posted:
        L.append(f"Posted as {r.posted['event']}: {r.posted['url']}")
    elif r.status == "ready":
        L.append("Not posted yet: press Post in the dashboard to send it.")
    elif r.status == "stale":
        L.append("Not posted: the PR got new commits after the review. Run a re-review.")
    if r.learned:
        L.append("What your edits taught it: " + json.dumps(r.learned))
    if r.outcome:
        o = r.outcome
        L += ["", "## What happened after posting", "", f"PR {o['pr_state']}; "
              + (f"{o['addressed']} addressed in the code, " if o.get("addressed") is not None else "")
              + f"{o['resolved']} resolved, "
              f"{o['replied']} replied to, {o['open']} still open (checked {time.strftime('%Y-%m-%d %H:%M', time.localtime(o['checked']))})"]
    L += ["", "## Review text" + (" (as posted)" if r.posted else " (to be posted)"), "", body or "(no body)", ""]
    for c in inline:
        L += [f"`{c['path']}:{c['line']}`", "", c["body"], ""]
    return "\n".join(L)
