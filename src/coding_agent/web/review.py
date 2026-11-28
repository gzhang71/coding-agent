"""PR review agent: a GitHub PR URL in; a review posted under your name, in your voice.

Pipeline (one Review):
  fetching    PR metadata, changed files, CI status, your login
  cloning     clone, fetch the PR head and base; worktrees for the head (repo/) and merge base (base/)
  setup       sandbox image with the repo's dependencies (docker)
  profiling   the repo's conventions profile, shared with fix runs (profile.py)
  checking    CI from GitHub; tests on base vs head (new failures); conventions checks on the changed
              files, base vs head (new violations)
  reviewing   reviewer agent explores the head and writes intent, comments, risk (scratch_pr_review.json)
  editing     AI-tell check (voice.py); flagged texts are rewritten in your voice by an editor agent
  then        decide: APPROVE only when the reviewer says low risk AND every hard rule passes; otherwise
              COMMENT. It never requests changes on its own.
  posting     (mode "auto", or when you press Post in "draft" mode) re-check that the PR head hasn't
              moved, post one review with inline comments; comments on lines outside the diff go in
              the body. Status ends as posted, ready (draft), or stale (head moved: run again).

Every review keeps a record for you: the PR's intent, each step, the signals, the findings, the
rule table and decision, and the exact text posted (shown in the UI and written to report.md).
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

from ..agent import run_agent
from ..env import RepoEnv
from .analysis import _Prompt, _read_json, _text
from .forge import ForgeError, git, parse_pr_url
from .jobs import DEFAULT_TEST_CMD, Cancelled, JobRunner, pytest_cmd, run_suite
from .profile import changed_files, conventions_text, gate
from .voice import VoiceStore, tells, voice_block

REVIEW_FILE, VOICE_FILE = "scratch_pr_review.json", "scratch_voice.json"
SEVERITIES = ("blocking", "suggestion", "question", "nit")
RISKS = ("low", "medium", "high")
TERMINAL = ("posted", "ready", "stale", "failed", "cancelled")
SENSITIVE = (".github/*", ".gitlab-ci.yml", "Jenkinsfile", "Dockerfile*", "*/Dockerfile*", "docker-compose*",
             "requirements*.txt", "*/requirements*.txt", "pyproject.toml", "setup.py", "setup.cfg", "Pipfile*",
             "poetry.lock", "uv.lock", "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
             "go.mod", "go.sum", "Cargo.toml", "Cargo.lock", "*migrations/*", "*.sql", "*auth*", "*security*",
             "*secret*", "*credential*", "*.env", ".env*", "*.pem", "*.key", "*.tf", "terraform/*", "CODEOWNERS",
             ".pre-commit-config.yaml", "Makefile")

REVIEW_PROMPT = """You review a GitHub pull request. The repository is checked out at the PR's head
commit (without git history). The task gives you the PR description, the full diff against the
merge base, and what CI, the tests and the repo's checks reported.

How to work:
1. Understand what the PR is trying to do: read the description, then the diff, then the code
   around each change and its callers. Run things when it helps (tests, a short scratch_*.py).
2. Look for real problems: wrong behaviour, missed cases, broken callers, missing tests for new
   behaviour, security issues, and violations of the repo's conventions. Don't comment on taste,
   or on things the diff didn't touch. Fewer, sharper comments beat many weak ones.
3. Do not modify repository files; this copy is discarded.
4. Write `scratch_pr_review.json` at the repo root, then call `submit`:
  {"intent": "<1-3 neutral sentences on what the PR does and why, for the reviewer's private notes>",
   "summary": "<the review body that will be posted: short, in the reviewer's voice>",
   "comments": [{"path": "<file as in the diff>", "line": <line number in the NEW version of the file,
                 on a changed or nearby line>, "body": "<the comment, in the reviewer's voice>",
                 "severity": "blocking" | "suggestion" | "question" | "nit"}],
   "risk": "low" | "medium" | "high",
   "risk_reasons": ["<short reason>", ...],
   "checked": ["<what you read or ran>", ...]}
   "blocking" means it must not merge as is. "low" risk means small, well understood, covered by
   tests or trivially correct, and safe to merge now.
Write the file before you run out of steps.

Before each tool call, write one or two sentences on what you are checking and why."""

EDITOR_PROMPT = """You edit PR review comments so they read like the reviewer wrote them by hand.
The task lists numbered texts and the AI giveaways found in each. Rewrite each text in the
reviewer's voice: same meaning, same code references and file names, no new claims, usually
shorter. Write `scratch_voice.json` at the repo root as {"texts": ["<text 0>", "<text 1>", ...]}
in the same order (copy a text unchanged if it is already fine), then call `submit`. Do not touch
any other file."""


# ---- model ------------------------------------------------------------------------------------
@dataclass
class ReviewConfig:
    pr_url: str
    model: str = "claude-opus-5-5"
    mode: str = "auto"               # auto: post when done | draft: wait for the user to press Post
    auto_approve: bool = True        # approve when the reviewer says low risk and every rule passes
    run_tests: bool = True
    profile: bool = True
    test_cmd: str = DEFAULT_TEST_CMD
    setup_cmd: str | None = None
    max_steps: int = 40
    test_timeout: int = 900
    max_lines: int = 200             # low-risk size limits
    max_files: int = 10
    user_rules: str | None = None    # unused here; JobRunner._profile reads it

    @classmethod
    def from_dict(cls, d: dict) -> "ReviewConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in known and v not in (None, "")})
        parse_pr_url(cfg.pr_url)
        cfg.mode = cfg.mode if cfg.mode in ("auto", "draft") else "auto"
        cfg.max_steps = max(5, min(int(cfg.max_steps), 150))
        cfg.max_lines = max(1, int(cfg.max_lines))
        cfg.max_files = max(1, int(cfg.max_files))
        return cfg


@dataclass
class Review:
    id: str
    config: ReviewConfig
    status: str = "queued"     # queued fetching cloning setup profiling checking reviewing editing posting
    created: float = field(default_factory=time.time)    # + terminal: posted ready stale failed cancelled
    finished: float | None = None
    repo: dict = field(default_factory=dict)       # slug, url, number, base_sha (merge base), head_sha
    pr: dict = field(default_factory=dict)         # title, body, author, url, draft, files, additions, ...
    me: str = ""                                   # your GitHub login
    signals: dict = field(default_factory=dict)    # ci, tests, lint
    intent: str = ""
    summary: str = ""
    comments: list[dict] = field(default_factory=list)   # path line body severity inline tells
    checked: list[str] = field(default_factory=list)
    risk: dict = field(default_factory=dict)       # level, reasons, rules: [{rule, ok, detail}], low
    decision: dict = field(default_factory=dict)   # event, why
    voice: dict = field(default_factory=dict)      # tells_before, tells_after, edited
    posted: dict | None = None                     # id, url, event, at
    events: list[dict] = field(default_factory=list)
    error: str | None = None
    image: str | None = None
    profile: dict = field(default_factory=dict)

    def to_dict(self, since: int = 0, full: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["events"] = [e for e in d["events"] if e["seq"] > since][-500:]
        if not full:
            for k in ("events", "comments", "signals", "profile", "checked"):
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
        for p in sorted(self.root.glob("*/review.json")):
            try:
                d = json.loads(p.read_text())
                r = Review(id=d["id"], config=ReviewConfig.from_dict(d["config"]),
                           **{k: d[k] for k in d if k not in ("id", "config", "n_comments")
                              and k in {f.name for f in dataclasses.fields(Review)}})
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
def diff_lines(diff: str) -> dict[str, set[int]]:
    """New-side line numbers GitHub accepts for inline comments: added and context lines in hunks."""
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
            if ln.startswith("+") or ln.startswith(" "):
                out[path].add(line)
                line += 1
            elif ln.startswith("\\"):
                pass
    return out


def sensitive(files: list[str]) -> list[str]:
    hit = []
    for f in files:
        name = f.rsplit("/", 1)[-1]
        if any(fnmatch.fnmatch(f, p) or fnmatch.fnmatch(name, p) for p in SENSITIVE):
            hit.append(f)
    return hit


def risk_rules(r: Review) -> list[dict]:
    cfg, pr, sig = r.config, r.pr, r.signals
    files = [f["filename"] for f in pr.get("files", [])]
    lines = pr.get("additions", 0) + pr.get("deletions", 0)
    ci = sig.get("ci", {})
    tests = sig.get("tests", {})
    lint = sig.get("lint", {})
    sens = sensitive(files)
    blocking = [c for c in r.comments if c["severity"] == "blocking"]
    ci_checks = ci.get("checks", [])
    ci_bad = [c["name"] for c in ci_checks if c["state"] in ("failure", "pending")]
    tests_ran = bool(ci_checks) or tests.get("ran")
    rules = [
        ("PR is open and not a draft", pr.get("state") == "open" and not pr.get("draft"),
         "draft" if pr.get("draft") else pr.get("state", "?")),
        ("Not your own PR (GitHub doesn't let you approve those)", pr.get("author") != r.me,
         f"author {pr.get('author')}"),
        (f"Small: at most {cfg.max_lines} lines and {cfg.max_files} files",
         lines <= cfg.max_lines and len(files) <= cfg.max_files, f"{lines} lines, {len(files)} files"),
        ("No sensitive files (CI, dependencies, Docker, migrations, auth, secrets)", not sens,
         ", ".join(sens[:6]) or "none touched"),
        ("CI is green", not ci_bad, ", ".join(f"{n} not passing" for n in ci_bad[:5])
         or (f"{len(ci_checks)} check(s) passed" if ci_checks else "no CI checks on this commit")),
        ("Tests ran and nothing new fails", tests_ran and not tests.get("new_failures"),
         ("no CI checks and sandbox tests were skipped" if not tests_ran else
          f"{len(tests.get('new_failures', []))} new failure(s) in the sandbox" if tests.get("new_failures")
          else "sandbox: no new failures" if tests.get("ran") else "covered by CI")),
        ("No new lint or format violations", lint.get("passed", True),
         f"{sum(c['n_new'] for c in lint.get('checks', []))} new" if not lint.get("passed", True)
         else "none" if lint.get("checks") else "no checks for these files"),
        ("No blocking comments", not blocking, f"{len(blocking)} blocking" if blocking else "none"),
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
    """Reuses JobRunner's sandbox, conventions profile, logging and cancel plumbing."""
    def __init__(self, store: ReviewStore, backend: str = "docker", *, profiles=None, voice: VoiceStore | None = None,
                 **kw):
        super().__init__(store, backend, **kw)
        if profiles is not None:
            self.profiles = profiles       # shared with fix runs
        self.voice = voice or VoiceStore(store.root / "voice.json")

    # -- public -------------------------------------------------------------------------------
    def submit(self, cfg: ReviewConfig) -> Review:
        ref, number = parse_pr_url(cfg.pr_url)
        r = self.store.create(cfg)
        r.repo = {"slug": ref.slug, "url": ref.url, "number": number, "is_github": True}
        self._cancel[r.id] = threading.Event()
        self._log(r, f"queued review of {ref.slug}#{number} with {cfg.model} ({cfg.mode} mode)")
        self.pool.submit(self._run, r)
        return r

    def post(self, r: Review, wait: bool = False) -> None:
        retry = r.status == "failed" and r.decision and not r.posted and (r.error or "").startswith("posting failed")
        if r.status != "ready" and not retry:
            raise ValueError("this review isn't waiting to be posted" + (
                "; the PR has new commits, so run the review again" if r.status == "stale" else ""))
        r.error = None
        r.status = "posting"
        self.store.save(r)
        (self._post(r) if wait else self.pr_pool.submit(self._post, r))

    def edit(self, r: Review, summary: str | None = None, comments: list[dict] | None = None,
             event: str | None = None) -> None:
        """Draft mode: change the text before it's posted. `comments` is [{"index", "body"?, "drop"?}]."""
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

    def refresh_voice(self) -> dict:
        """Re-learn your voice from your recent GitHub PR comments (keeps your notes)."""
        from .forge import RepoRef
        from .voice import refresh
        forge = self.forge_factory(RepoRef("https://github.com/_/_.git", "_", "_"), self.store.root)
        return refresh(self.voice, forge)

    def delete(self, r: Review) -> None:
        if r.status not in TERMINAL:
            raise ValueError("this review is still running; cancel it or wait for it to finish")
        self.store.remove(r)
        self._cancel.pop(r.id, None)
        self._forges.pop(r.id, None)
        if self.backend == "docker":
            from .envsetup import remove_image
            for tag in {f"repo-fix-env:{r.id}", f"repo-fix-env:{r.id}-tools"}:
                try:
                    remove_image(tag)
                except Exception:  # noqa: BLE001
                    pass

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
        try:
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
            self._log(r, f"head {head[:10]}, merge base {merge_base[:10]}")

            if self.backend == "docker" and self.build_image is not None:
                self._stage(r, "setup", "installing dependencies into a sandbox image (network on, one time)")
                r.image = self.build_image(repo, f"repo-fix-env:{r.id}", cfg.setup_cmd)
            if cfg.profile:
                self._stage(r, "profiling", "loading the repo's conventions")
                self._profile(r, repo)

            self._stage(r, "checking", "checking CI, tests and the repo's checks")
            self._signals(r, forge, diff)

            self._stage(r, "reviewing", "reviewer agent is reading the PR")
            self._review(r, diff)
            self._stage(r, "editing", "checking the comments read like you")
            self._edit_voice(r)
            self._decide(r)
            self._write_report(r)
            if cfg.mode == "auto":
                r.status = "posting"
                self.store.save(r)
                self._post(r)
            else:
                r.status, r.finished = "ready", time.time()
                self._log(r, f"ready: {r.decision['event']} with {len(r.comments)} comment(s); press Post to send it")
        except Cancelled:
            r.status, r.finished = "cancelled", time.time()
            self._log(r, "cancelled")
        except Exception as e:  # noqa: BLE001
            r.status, r.finished, r.error = "failed", time.time(), f"{type(e).__name__}: {e}"
            self._log(r, f"failed: {r.error}")
            (self.store.dir(r) / "error.txt").write_text(traceback.format_exc())
        finally:
            self.store.save(r)

    def _signals(self, r: Review, forge, diff: str) -> None:
        cfg = r.config
        try:
            checks = forge.checks(r.repo["head_sha"])
        except ForgeError as e:
            checks = []
            self._log(r, f"couldn't read CI status: {str(e)[:200]}")
        bad = [c for c in checks if c["state"] in ("failure", "pending")]
        r.signals["ci"] = {"checks": checks,
                           "state": "none" if not checks else "failing" if bad else "passing"}
        self._log(r, "CI: no checks on this commit" if not checks else
                     f"CI: {len(checks) - len(bad)}/{len(checks)} passing" + (f" ({', '.join(c['name'] + ' ' + c['state'] for c in bad[:4])})" if bad else ""))
        self._check(r)
        if cfg.run_tests:
            cmd = pytest_cmd(cfg.test_cmd)
            with self._base_env(r) as env:
                before = run_suite(env, cmd, cfg.test_timeout)
            self._check(r)
            with self._env(r) as env:
                after = run_suite(env, cmd, cfg.test_timeout)
            usable = after.parsed or after.returncode in (0, 5)
            r.signals["tests"] = {"ran": bool(usable), "base_failed": len(before.failed), "head_failed": len(after.failed),
                                  "head_passed": len(after.passed), "new_failures": sorted(after.failed - before.failed),
                                  "fixed": sorted(before.failed - after.failed), "timed_out": after.timed_out}
            t = r.signals["tests"]
            self._log(r, "tests: couldn't run the suite" if not usable else
                         f"tests: {t['head_passed']} passed, {t['head_failed']} failing on the PR "
                         f"({len(t['new_failures'])} new, {len(t['fixed'])} fixed vs the base)")
        else:
            r.signals["tests"] = {"ran": False, "skipped": True}
        self._check(r)
        checks_cfg = (r.profile or {}).get("checks") or []
        if checks_cfg:
            r.signals["lint"] = gate(lambda: self._base_env(r), lambda: self._env(r), checks_cfg,
                                     changed_files(diff), min(cfg.test_timeout, 600))
            n = sum(c["n_new"] for c in r.signals["lint"]["checks"])
            self._log(r, f"repo checks: {n} new violation(s) in the changed files")

    def _review(self, r: Review, diff: str) -> None:
        cfg = r.config
        sig = r.signals
        facts = [f"CI: {sig['ci']['state']}"]
        if sig.get("tests", {}).get("ran"):
            facts.append(f"Tests in the sandbox: new failures {sig['tests']['new_failures'] or 'none'}; "
                         f"fixed {sig['tests']['fixed'] or 'none'}")
        for c in sig.get("lint", {}).get("checks", []):
            facts.append(f"{c['name']}: {c['n_new']} new violation(s)" + (": " + "; ".join(c["new"][:8]) if c["new"] else ""))
        conv = conventions_text(r.profile)
        task = (f"PR #{r.repo['number']} in {r.repo['slug']} by {r.pr['author']}: {r.pr['title']}\n\n"
                f"Description:\n{r.pr['body'] or '(none)'}\n\n"
                f"What the automated checks found:\n" + "\n".join(f"- {f}" for f in facts)
                + (f"\n\n{conv}" if conv else "")
                + f"\n\nThe diff (merge base {r.repo['base_sha'][:10]} -> head {r.repo['head_sha'][:10]}):\n"
                f"```diff\n{diff[:60000]}\n```" + ("\n(diff truncated)" if len(diff) > 60000 else ""))
        prompt = REVIEW_PROMPT + "\n\n" + voice_block(self.voice.get())
        with self._env(r) as env:
            run_agent(self.policy_factory(cfg.model), env, task, None, max(cfg.max_steps, 30),
                      on_step=self._step_logger(r, label="review step"),
                      options=_Prompt(prompt=prompt, step_notice=5))
            raw = _read_json(env, REVIEW_FILE)
        if not isinstance(raw, dict):
            raise RuntimeError("the reviewer agent didn't write its review; try again or use a stronger model")
        valid = diff_lines(diff)
        r.intent = _text(raw.get("intent"), 2000)
        r.summary = _text(raw.get("summary"), 4000)
        r.checked = [_text(c, 300) for c in raw.get("checked") or [] if _text(c, 300)][:20]
        r.comments = []
        for c in raw.get("comments") or []:
            if not isinstance(c, dict) or not _text(c.get("body"), 1) or not _text(c.get("path"), 1):
                continue
            path = _text(c["path"], 300).removeprefix("b/").removeprefix("./")
            try:
                line = int(c.get("line") or 0)
            except (TypeError, ValueError):
                line = 0
            r.comments.append({"path": path, "line": line or None, "body": _text(c["body"], 3000),
                               "severity": c.get("severity") if c.get("severity") in SEVERITIES else "suggestion",
                               "inline": bool(line and line in valid.get(path, set()))})
        r.risk = {"level": raw.get("risk") if raw.get("risk") in RISKS else "high",
                  "reasons": [_text(x, 300) for x in raw.get("risk_reasons") or [] if _text(x, 300)][:10]}
        counts = [f"{n} {s}" for s in SEVERITIES if (n := sum(c["severity"] == s for c in r.comments))]
        self._log(r, f"reviewer: {len(r.comments)} comment(s) ({', '.join(counts) or 'none'}), risk {r.risk['level']}")

    def _texts(self, r: Review) -> list[str]:
        return [r.summary] + [c["body"] for c in r.comments]

    def _set_texts(self, r: Review, texts: list[str]) -> None:
        r.summary = texts[0]
        for c, t in zip(r.comments, texts[1:]):
            c["body"] = t

    def _edit_voice(self, r: Review) -> None:
        texts = self._texts(r)
        found = [tells(t) for t in texts]
        r.voice = {"tells_before": sum(map(len, found)), "edited": False}
        if any(found):
            listing = "\n\n".join(f"[{i}] (giveaways: {', '.join(f) or 'none'})\n{t}"
                                  for i, (t, f) in enumerate(zip(texts, found)))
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
        r.voice["tells_after"] = sum(map(len, (tells(t) for t in self._texts(r))))
        self._log(r, f"voice: {r.voice['tells_before']} AI giveaway(s) found"
                     + (f", {r.voice['tells_after']} left after the rewrite" if r.voice["edited"] else ""))

    def _decide(self, r: Review) -> None:
        rules = risk_rules(r)
        low = all(x["ok"] for x in rules)
        r.risk.update(rules=rules, low=low)
        if low and r.config.auto_approve:
            r.decision = {"event": "APPROVE", "why": "every low-risk check passed"}
        else:
            failed = [f"{x['rule']} ({x['detail']})" for x in rules if not x["ok"]]
            why = ("low risk, but auto-approve is off" if low else "not low risk; failed: " + "; ".join(failed))
            r.decision = {"event": "COMMENT", "why": why}
        self._log(r, f"decision: {r.decision['event']} ({r.decision['why']})")

    def _post(self, r: Review) -> None:
        forge = self._forge(r)
        try:
            current = forge.pr(r.repo["number"])
            if current.get("state") != "open":
                raise ValueError(f"the PR is now {current.get('state')}")
            if current["head"]["sha"] != r.repo["head_sha"]:
                r.status, r.finished = "stale", time.time()
                self._log(r, f"not posted: the PR has new commits ({r.repo['head_sha'][:8]} -> "
                             f"{current['head']['sha'][:8]}); run the review again")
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
        (self.store.dir(r)).mkdir(parents=True, exist_ok=True)
        (self.store.dir(r) / "report.md").write_text(report_md(r))


def report_md(r: Review) -> str:
    pr, sig = r.pr, r.signals
    body, inline = review_body(r)
    L = [f"# Review: {r.repo.get('slug')}#{r.repo.get('number')}: {pr.get('title', '')}", "",
         f"- PR: {pr.get('url', r.config.pr_url)} by {pr.get('author', '?')} "
         f"({pr.get('head_ref', '?')} -> {pr.get('base_ref', '?')})",
         f"- Reviewed commit {r.repo.get('head_sha', '?')[:10]} against merge base {r.repo.get('base_sha', '?')[:10]}",
         f"- Model {r.config.model}; mode {r.config.mode}; auto-approve {'on' if r.config.auto_approve else 'off'}",
         f"- Status: {r.status}" + (f" ({r.error})" if r.error else ""), "",
         "## What the PR is for", "", r.intent or "(not determined)", ""]
    L += ["## What was checked", ""]
    ci = sig.get("ci", {})
    L.append(f"- CI: {ci.get('state', '?')}" + (": " + ", ".join(f"{c['name']} {c['state']}" for c in ci.get("checks", [])[:10])
                                               if ci.get("checks") else ""))
    t = sig.get("tests", {})
    L.append("- Tests: skipped" if t.get("skipped") else "- Tests: couldn't run" if not t.get("ran") else
             f"- Tests (sandbox, base vs PR): {t['head_passed']} passed, {t['head_failed']} failing on the PR; "
             f"new failures: {', '.join(t['new_failures']) or 'none'}; fixed: {', '.join(t['fixed']) or 'none'}")
    lint = sig.get("lint", {})
    if lint.get("checks"):
        L.append("- Repo checks on changed files: " + ", ".join(f"{c['name']} {c['n_new']} new" for c in lint["checks"]))
    if r.checked:
        L.append("- Reviewer agent looked at: " + "; ".join(r.checked))
    if r.voice:
        L.append(f"- Voice: {r.voice.get('tells_before', 0)} AI giveaway(s) found"
                 + (f", rewritten ({r.voice.get('tells_after', 0)} left)" if r.voice.get("edited") else ""))
    L += ["", "## Findings", ""]
    if not r.comments:
        L.append("No comments.")
    for c in r.comments:
        where = f"{c['path']}:{c['line']}" if c.get("line") else c["path"]
        L.append(f"- **{c['severity']}** `{where}`{'' if c.get('inline') else ' (not on a diff line: moved to the body)'}: {c['body']}")
    L += ["", "## Risk", "", f"Reviewer's rating: {r.risk.get('level', '?')}."]
    L += [f"- {x}" for x in r.risk.get("reasons", [])]
    if r.risk.get("rules"):
        L += ["", "| Check | Result | Detail |", "|---|---|---|"]
        L += [f"| {x['rule']} | {'pass' if x['ok'] else 'FAIL'} | {x['detail']} |" for x in r.risk["rules"]]
    L += ["", "## Decision", "", f"{r.decision.get('event', '?')}: {r.decision.get('why', '')}"]
    if r.posted:
        L.append(f"Posted as {r.posted['event']}: {r.posted['url']}")
    elif r.status == "ready":
        L.append("Not posted yet (draft mode): press Post in the dashboard to send it.")
    elif r.status == "stale":
        L.append("Not posted: the PR got new commits after the review. Run it again.")
    L += ["", "## Review text" + (" (as posted)" if r.posted else " (to be posted)"), "", body or "(no body)", ""]
    for c in inline:
        L += [f"`{c['path']}:{c['line']}`", "", c["body"], ""]
    return "\n".join(L)
