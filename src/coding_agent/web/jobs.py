"""Coding-agent jobs: clone -> environment -> find bugs -> fix each in a sandbox -> verify -> PRs.

Bug sources
  * failing tests: run the repo's suite in the sandbox; failing tests are grouped by test file and
    each group becomes one bug (one agent episode, one PR). These are *verifiable*: a fix counts
    only if the group's tests pass afterwards and no test that passed before now fails.
  * GitHub issues labeled `bug` (optional): the issue text is the problem statement. There is no
    failing test, so such fixes are only checked for regressions and are marked "unverified".
  * analysis (`analyze`, on by default when there is no bug description): an analyst agent reads
    the code for bugs the tests miss and a reviewer agent checks each one (see analysis.py).
    High-confidence findings are fixed and get a PR automatically, provided the fix breaks no
    test; low-confidence ones wait in the dashboard until the user approves or dismisses them.
  * a bug the user describes (`bug_description`): the job fixes only that bug and ignores the
    other sources. The suite still runs first as a regression baseline; if it can't run, the job
    goes on without regression checks. The fix is marked "unverified", like an issue fix.
  * a Linear or Jira ticket (`ticket`, see tickets.py): read at the start of the job; its title,
    description and recent comments become the bug report (or the feature request, below).

Features (`kind="feature"`): instead of bugs, the job implements one feature from a ticket and/or
a description. The agent is asked to add tests for it, and unlike a fix, its patch keeps the test
files it wrote. Verification runs the full suite against the baseline: the change is "implemented"
when it breaks nothing and adds tests that pass, "unverified" when it adds no tests, and "failed"
when one of its own new tests fails. The agent wrote those tests, so they are evidence, not proof;
two checks make them stronger evidence:
  * the new tests run again on the original code with only the test files applied. A test that
    passes there doesn't test the change; if none of them fails there, the change is "unverified".
  * a review agent that didn't write the change reads the request and the diff (`review`, on by
    default; feature_review.py). A blocking comment or a high risk rating means no automatic PR.
For a ticket job, opening the PR also comments on the ticket with the PR link and the result and
moves the ticket to its review state (`ticket_update`, on by default; tickets.report).

Registered repos and memory (`profile`, on by default; repos.py): a repo is profiled once, when
it is registered: on the Repositories page (a run with `kind="register"`), or automatically by the
first run or review on it. The profile (checks, written rules, a map of the repo) and the notes
earlier runs left make up the repo's memory, which goes into every agent's task: bug fixes and
features read and add to the same notes, and the review agents read them. A gate runs the repo's
checks on the files a change touches, before and after: a change that adds violations gets one
retry with the errors, and if they remain it gets no automatic PR.

The suite always runs first, as the baseline that "breaks no test" is measured against. Each bug
is fixed independently from the base commit, so every PR applies on its own. PRs are opened on
the user's request, automatically for *verified* fixes when auto_pr is set, and automatically
for high-confidence or user-approved analysis findings whose fix breaks nothing.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..agent import feature_task, run_agent
from ..env import RepoEnv, is_test_path, split_patch  # noqa: F401 - re-exported for callers and tests
from ..pipeline.parallel import pmap
from .analysis import bug_report, find_bugs, review_bug
from .profile import (ProfileStore, update_layout, baseline, build_profile, changed_files, config_fingerprint,
                      gate, install_script, lint_feedback, parse_user_rules)
from .forge import ForgeError, LocalForge, RepoRef, git, make_forge, parse_repo_url
from .repos import RepoRegistry, dismissed_note, memory_text, notes_for_bug
from .tickets import Ticket, TicketError, fetch as fetch_ticket, parse_ref as parse_ticket_ref, report as report_ticket

DEFAULT_TEST_CMD = "python -m pytest -q -p no:cacheprovider"
MAX_DESCRIPTION = 20_000
REVIEWABLE = ("needs_review", "rejected")   # findings waiting for the user
TERMINAL = ("done", "failed", "cancelled")
BUG_BUSY = ("approved", "fixing", "checking", "verifying", "reviewing")
_OUTCOME = re.compile(r"^(PASSED|FAILED|ERROR|XPASS|XFAIL|SKIPPED) (\S+)")
_SECTION = re.compile(r"^_{3,} (.+?) _{3,}$")


# ---- test-output parsing ----------------------------------------------------------------------
@dataclass
class TestRun:
    returncode: int
    passed: set[str]
    failed: set[str]           # FAILED + ERROR (collection errors use the file as id)
    output: str
    timed_out: bool = False

    @property
    def parsed(self) -> bool:
        return bool(self.passed or self.failed)


def pytest_cmd(test_cmd: str, ids: list[str] | None = None) -> str:
    cmd = test_cmd
    if "pytest" in cmd:
        cmd += " -rA --tb=short --color=no"
    if ids:
        cmd += " " + " ".join(_q(i) for i in ids)
    return cmd


def _q(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def parse_pytest(output: str, returncode: int = 0, timed_out: bool = False) -> TestRun:
    passed, failed = set(), set()
    for line in output.splitlines():
        m = _OUTCOME.match(line)
        if m:
            (failed if m.group(1) in ("FAILED", "ERROR") else passed if m.group(1) != "SKIPPED" else set()).add(
                m.group(2))
    return TestRun(returncode, passed, failed, output, timed_out)


_LOG = ".git/repofix-tests.log"


def run_suite(env: RepoEnv, cmd: str, timeout: int) -> TestRun:
    """Run tests with output going to a file: exec output is capped (8 KB) and big suites would
    lose the failure details we put in the problem statement."""
    r = env.run(f"( {cmd} ) > {_LOG} 2>&1", timeout=timeout)
    try:
        out = env.sandbox.read_file(_LOG)
    except (FileNotFoundError, ValueError):
        out = r.output
    return parse_pytest(out, r.returncode, r.timed_out)


def failure_sections(output: str) -> dict[str, str]:
    """Map pytest section headers (e.g. 'test_add' or 'TestX.test_y') to their traceback text."""
    out, cur, buf = {}, None, []
    for line in output.splitlines():
        m = _SECTION.match(line)
        if m or line.startswith("=" * 10):
            if cur:
                out[cur] = "\n".join(buf).strip()
            cur, buf = (m.group(1).strip(), []) if m else (None, [])
            continue
        if cur:
            buf.append(line)
    if cur:
        out[cur] = "\n".join(buf).strip()
    return out


def _section_for(test_id: str, sections: dict[str, str]) -> str:
    tail = test_id.split("::")[1:]
    for key in (".".join(tail), tail[-1] if tail else "", test_id, f"ERROR collecting {test_id}"):
        if key and key in sections:
            return sections[key]
    return ""


# ---- model ------------------------------------------------------------------------------------
@dataclass
class JobConfig:
    repo_url: str
    branch: str | None = None
    model: str = "claude-opus-5-5"
    test_cmd: str = DEFAULT_TEST_CMD
    setup_cmd: str | None = None
    sources: list[str] = field(default_factory=lambda: ["tests"])   # "tests", "issues"
    max_bugs: int = 10
    max_steps: int = 40
    workers: int = 2
    auto_pr: bool = False
    test_timeout: int = 900
    bug_description: str | None = None   # set: fix only this user-described bug
    analyze: bool = True                 # no description: analyst + reviewer agents look for more bugs
    profile: bool = True                 # learn the repo's lint/format/type checks and gate fixes on them
    user_rules: str | None = None        # one rule per line; saved for the repo, beats its own conventions
    kind: str = "bugs"                   # "bugs" | "feature" | "register" (clone, set up, profile; nothing else)
    ticket: str | None = None            # Linear / Jira issue URL or key (tickets.py)
    feature_description: str | None = None   # kind="feature": what to build (or notes on top of the ticket)
    review: bool = True                  # kind="feature": a review agent checks the change before the PR
    review_fix: bool = True              # if it blocks: one round where the coding agent addresses it
    triage: bool = True                  # feature from a ticket: ask on the ticket first if it's too vague
    ticket_update: bool = True           # on PR: comment on the ticket and move it to its review state

    @property
    def single_task(self) -> bool:
        """One task from the user (a feature, a described bug or a ticket) instead of finding bugs."""
        return self.kind == "feature" or bool(self.bug_description or self.ticket)

    @classmethod
    def from_dict(cls, d: dict) -> "JobConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in known and v not in (None, "")})
        for name, what in (("bug_description", "bug description"), ("feature_description", "feature description")):
            v = getattr(cfg, name)
            if v is not None:
                v = str(v).strip() or None
                if v and len(v) > MAX_DESCRIPTION:
                    raise ValueError(f"{what} is too long ({len(v)} chars; max {MAX_DESCRIPTION})")
                setattr(cfg, name, v)
        if cfg.ticket is not None:
            cfg.ticket = str(cfg.ticket).strip() or None
        if cfg.kind not in ("bugs", "feature", "register"):
            raise ValueError(f"unknown kind {cfg.kind!r}: use 'bugs' or 'feature'")
        if cfg.kind == "feature":
            if not (cfg.ticket or cfg.feature_description):
                raise ValueError("a feature needs a ticket or a description")
            cfg.bug_description = None
        if cfg.user_rules is not None:
            cfg.user_rules = str(cfg.user_rules).strip() or None
            if cfg.user_rules and len(cfg.user_rules) > MAX_DESCRIPTION:
                raise ValueError("repo rules are too long")
        cfg.max_bugs = max(1, min(int(cfg.max_bugs), 50))
        cfg.max_steps = max(5, min(int(cfg.max_steps), 150))
        cfg.workers = max(1, min(int(cfg.workers), 8))
        cfg.sources = [s for s in cfg.sources if s in ("tests", "issues")]
        if not cfg.sources and not cfg.analyze:   # analysis alone is a valid choice; nothing at all isn't
            cfg.sources = ["tests"]
        return cfg


@dataclass
class Bug:
    id: str
    title: str
    source: str                      # tests | issue | analysis | described | feature
    problem_statement: str
    tests: list[str] = field(default_factory=list)
    issue_number: int | None = None
    # queued fixing verifying verified unverified regressed no_fix failed cancelled; features: implemented;
    # analysis findings first: reviewing -> queued (high confidence) | needs_review | rejected,
    # then the user: needs_review/rejected -> approved (then fixed) | dismissed
    status: str = "queued"
    steps: int = 0
    last_action: str = ""
    patch: str = ""
    summary: str = ""
    verification: dict = field(default_factory=dict)
    error: str | None = None
    pr: dict | None = None           # {"url", "number", "branch", "state": opening|open|failed, "error"}
    report: str = ""                 # bug report shown to the user (analysis findings, described bugs)
    review: dict = field(default_factory=dict)   # reviewer verdict (analysis.review_bug)
    auto_pr: bool = False            # open a PR once fixed without regressions (high confidence / approved)
    lint: dict = field(default_factory=dict)     # gate result: {"passed", "checks": [{"name", "new"}], "retried"}
    code_review: dict = field(default_factory=dict)  # features: review agent's verdict (feature_review.py)
    revision: dict = field(default_factory=dict)     # the round that addressed a blocking review, if any
    triage: dict = field(default_factory=dict)       # feature tickets: clear?, questions asked, assumptions


@dataclass
class Job:
    id: str
    config: JobConfig
    status: str = "queued"           # queued ticket cloning setup profiling discovering analyzing fixing done failed cancelled
    created: float = field(default_factory=time.time)
    finished: float | None = None
    repo: dict = field(default_factory=dict)       # slug, is_github, base_branch, base_sha, can_open_prs
    baseline: dict = field(default_factory=dict)   # passed/failed counts, failing ids
    bugs: list[Bug] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    error: str | None = None
    image: str | None = None
    profile: dict = field(default_factory=dict)    # conventions used by this job (profile.py)
    ticket: dict = field(default_factory=dict)     # the Linear / Jira ticket as read (tickets.Ticket)
    resumes: int = 0                               # times a server restart re-ran it (JobRunner.resume_interrupted)

    def to_dict(self, since: int = 0, full: bool = True) -> dict[str, Any]:
        d = asdict(self)
        for b in d["bugs"]:
            b["report_display"] = display_report(b["report"])
        d["events"] = [e for e in d["events"] if e["seq"] > since][-500:]
        if not full:
            d.pop("bugs")
            d["n_bugs"] = len(self.bugs)
            d["n_verified"] = sum(b.status == "verified" for b in self.bugs)
            d["n_prs"] = sum(bool(b.pr and b.pr.get("url")) for b in self.bugs)
            d.pop("events")
        return d


class Cancelled(Exception):
    pass


# ---- store ------------------------------------------------------------------------------------
MAX_RESUMES = 1


def resumable(job: Job) -> bool:
    """A job a server restart cut off that is safe to run again from the start: one that never
    started, or a single task (a feature, a described bug, a ticket, a registration) that has no
    open PR. Each re-run starts clean (fresh clone, new sandbox), and recorded model calls replay
    from the LLM cache, so the part already done is cheap. A find-bugs run with many fixes isn't
    re-run: its finished fixes are kept and the rest are marked cancelled, as before. A job that a
    restart already re-ran once isn't re-run again, so a job that crashes the server can't loop."""
    if job.resumes >= MAX_RESUMES:
        return False
    if job.status == "queued":
        return True
    single = job.config.kind in ("feature", "register") or job.config.single_task
    return single and not any(b.pr and b.pr.get("url") for b in job.bugs)


class JobStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()   # absolute: git and docker run with other cwds
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.interrupted: list[str] = []   # jobs a restart cut off that can run again from the start
        self._load()

    def _load(self) -> None:
        for p in sorted(self.root.glob("*/job.json")):
            try:
                d = json.loads(p.read_text())
                job = Job(id=d["id"], config=JobConfig.from_dict(d["config"]),
                          **{k: d[k] for k in ("status", "created", "finished", "repo", "baseline", "events",
                                               "error", "image", "profile", "ticket", "resumes") if k in d})
                known = {f.name for f in dataclasses.fields(Bug)}   # derived keys (report_display) are dropped
                job.bugs = [Bug(**{k: v for k, v in b.items() if k in known}) for b in d.get("bugs", [])]
                if job.status not in ("done", "failed", "cancelled"):
                    if resumable(job):
                        self.interrupted.append(job.id)   # JobRunner re-runs it; until then it reads as queued
                        job.status = "queued"
                        self.jobs[job.id] = job
                        continue
                    job.status, job.error = "failed", "server restarted while the job was running"
                for b in job.bugs:
                    if b.status in ("queued", "fixing", "checking", "verifying", "approved", "reviewing_code"):
                        b.status = "cancelled"
                    elif b.status == "reviewing":   # unreviewed finding: the user decides
                        b.status = "needs_review"
                    if b.pr and b.pr.get("state") == "opening":
                        b.pr = {"state": "failed", "error": "server restarted"}
                self.jobs[job.id] = job
            except Exception:  # noqa: BLE001 - a corrupt job file must not stop the server
                continue

    def dir(self, job: Job) -> Path:
        return self.root / job.id

    def save(self, job: Job) -> None:
        with self.lock:
            d = self.dir(job)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "job.json.tmp"
            tmp.write_text(json.dumps(job.to_dict(), default=list))
            tmp.replace(d / "job.json")

    def create(self, cfg: JobConfig) -> Job:
        job = Job(id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], config=cfg)
        with self.lock:
            self.jobs[job.id] = job
        self.save(job)
        return job

    def list(self) -> list[Job]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: -j.created)

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def remove(self, job: Job) -> None:
        with self.lock:
            self.jobs.pop(job.id, None)
        shutil.rmtree(self.dir(job), ignore_errors=True)


# ---- runner -----------------------------------------------------------------------------------
PolicyFactory = Callable[[str], Any]
ForgeFactory = Callable[[RepoRef, Path], LocalForge]


def check_model_credentials(model: str) -> None:
    """SDK clients only notice a missing key on the first request; fail before cloning instead."""
    import importlib.util
    import os

    if model.startswith("claude-"):
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment of `repo-fix serve`")
    elif model.startswith("gpt-") or (model[:1] == "o" and model[1:2].isdigit()):
        if importlib.util.find_spec("openai") is None:
            raise RuntimeError("the openai package is not installed (pip install -e '.[openai]')")
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in the environment of `repo-fix serve`")
    elif model in ("student", "student-review") or model.startswith("student:"):
        from ..policies import StudentServingConfig

        cfg = StudentServingConfig.load()
        local = any(h in cfg.base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))
        if not local and not os.environ.get(cfg.api_key_env):
            raise RuntimeError(f"{cfg.api_key_env} is not set (student is served from {cfg.base_url}); "
                               f"add it to .env")


def _default_policy_factory(model: str):
    from ..policies import make_policy
    return make_policy(model)


class JobRunner:
    def __init__(self, store: JobStore, backend: str = "docker", *, policy_factory: PolicyFactory | None = None,
                 forge_factory: ForgeFactory | None = None, build_image: Callable[..., str] | None = None,
                 max_jobs: int = 2, ticket_fetcher: Callable[[str], Ticket] | None = None,
                 ticket_parser: Callable[[str], Any] | None = None,
                 ticket_reporter: Callable[[Ticket, str], dict] | None = None, resume: bool = True,
                 ticket_commenter: Callable[[Ticket, str], dict] | None = None):
        self.store, self.backend = store, backend
        self.fetch_ticket = ticket_fetcher or fetch_ticket
        self.report_ticket = ticket_reporter or report_ticket
        self.comment_ticket = ticket_commenter or (lambda t, body: report_ticket(t, body, move=False))
        self.parse_ticket = ticket_parser or (parse_ticket_ref if ticket_fetcher is None else (lambda ref: None))
        self.policy_factory = policy_factory or _default_policy_factory
        self.check_credentials = check_model_credentials if policy_factory is None else (lambda model: None)
        self.forge_factory = forge_factory or make_forge
        self.image_cache = build_image is None and backend == "docker"   # reuse images across runs
        if build_image is None and backend == "docker":
            from .envsetup import build_env_image as build_image
        self.build_image = build_image
        self.pool = ThreadPoolExecutor(max_jobs, thread_name_prefix="job")
        self.pr_pool = ThreadPoolExecutor(2, thread_name_prefix="pr")   # PR clicks don't wait behind jobs
        self.approve_pool = ThreadPoolExecutor(2, thread_name_prefix="approved")
        self.profiles = ProfileStore(store.root / "profiles")
        self.repos = RepoRegistry(store.root / "repos", self.profiles)
        self._cancel: dict[str, threading.Event] = {}
        self._repo_locks: dict[str, threading.Lock] = {}
        self._forges: dict[str, LocalForge] = {}
        if resume:
            self.resume_interrupted()

    def sync_prs(self) -> dict:
        """Ask the forge what happened to every open PR the agent opened. A merged PR confirms the
        notes its run left in the repo's memory; one closed without merging marks them doubtful
        (repos.RepoRegistry.settle). The server runs this every PR_SYNC_INTERVAL seconds."""
        counts = {"checked": 0, "merged": 0, "closed": 0, "reverted": 0, "errors": 0}
        for job in self.store.list():
            for bug in job.bugs:
                pr = bug.pr or {}
                if pr.get("state") == "merged" and pr.get("number"):
                    self._check_revert(job, bug, counts)
                    continue
                if pr.get("state") != "open" or not pr.get("number"):
                    continue
                try:
                    forge = self.forge_factory(parse_repo_url(job.config.repo_url), self.store.dir(job))
                    if not hasattr(forge, "pr"):
                        continue
                    d = forge.pr(pr["number"])
                except Exception as e:  # noqa: BLE001 - one bad PR mustn't stop the rest
                    counts["errors"] += 1
                    self._log(job, f"couldn't check PR {pr.get('url')}: {str(e)[:200]}", bug)
                    continue
                counts["checked"] += 1
                outcome = "merged" if d.get("merged") or d.get("merged_at") else (
                    "closed" if d.get("state") == "closed" else None)
                if not outcome:
                    continue
                counts[outcome] += 1
                bug.pr = {**pr, "state": outcome, "settled": time.time(),
                          **({"merge_sha": d.get("merge_commit_sha"), "merged_at": d.get("merged_at"),
                              "title": d.get("title")} if outcome == "merged" else {})}
                n = self.repos.settle(job.repo["slug"], job.id, outcome, bug.id)
                self._log(job, f"PR {pr.get('url')} was {'merged' if outcome == 'merged' else 'closed without merging'}"
                               + (f"; {n} memory note(s) {'confirmed' if outcome == 'merged' else 'marked doubtful'}"
                                  if n else ""), bug)
                self.store.save(job)
        return counts

    def _check_revert(self, job: Job, bug: Bug, counts: dict) -> None:
        """A merged PR reverted on its base branch within REVERT_WINDOW_DAYS counts as "reverted":
        its notes become doubtful, and rl-outcomes scores it like a PR closed without merging."""
        pr = bug.pr
        if pr.get("revert_checked_until") or not pr.get("merged_at"):
            return
        try:
            forge = self.forge_factory(parse_repo_url(job.config.repo_url), self.store.dir(job))
            if not hasattr(forge, "commit_messages"):
                return
            msgs = forge.commit_messages(job.repo.get("base_branch") or "main", pr["merged_at"])
        except Exception as e:  # noqa: BLE001
            counts["errors"] += 1
            self._log(job, f"couldn't check {pr.get('url')} for a revert: {str(e)[:200]}", bug)
            return
        if is_revert_of(msgs, pr.get("merge_sha"), pr.get("title")):
            bug.pr = {**pr, "state": "reverted", "settled": time.time()}
            counts["reverted"] += 1
            n = self.repos.settle(job.repo["slug"], job.id, "closed", bug.id)
            self._log(job, f"PR {pr.get('url')} was merged and then reverted"
                           + (f"; {n} memory note(s) marked doubtful" if n else ""), bug)
            self.store.save(job)
        elif time.time() - (pr.get("settled") or 0) > REVERT_WINDOW_DAYS * 86400:
            bug.pr = {**pr, "revert_checked_until": time.time()}    # it stuck: stop asking
            self.store.save(job)

    def resume_interrupted(self) -> list[Job]:
        """Re-run the jobs a server restart cut off (JobStore.interrupted), from the start."""
        out = []
        for jid in list(getattr(self.store, "interrupted", [])):   # a ReviewStore has none
            job = self.store.jobs.get(jid)
            self.store.interrupted.remove(jid)
            if job is None:
                continue
            job.resumes += 1
            job.bugs, job.error, job.finished = [], None, None
            self._cancel[job.id] = threading.Event()
            self._repo_locks[job.id] = threading.Lock()
            self._log(job, "the server restarted while this was running; starting it again from the beginning")
            self.store.save(job)
            self.pool.submit(self._run, job)
            out.append(job)
        return out

    # -- public -------------------------------------------------------------------------------
    def register(self, repo_url: str, model: str | None = None, setup_cmd: str | None = None) -> Job:
        """Register (or refresh) a repo: clone, sandbox image, profile once. Returns the run doing it."""
        ref = parse_repo_url(repo_url)
        rec = self.repos.get(ref.slug)
        if rec and rec.status == "registering":
            raise ValueError(f"{ref.slug} is already being registered")
        return self.submit(JobConfig(repo_url=repo_url, kind="register", setup_cmd=setup_cmd,
                                     **({"model": model} if model else {})))

    def submit(self, cfg: JobConfig) -> Job:
        ref = parse_repo_url(cfg.repo_url)   # raises ValueError for junk before a job exists
        if cfg.ticket:
            self.parse_ticket(cfg.ticket)    # TicketError (a ValueError): bad link, tracker not connected
            if self.backend == "local" and os.environ.get("REPOFIX_ALLOW_LOCAL_TICKETS") != "1":
                # ticket text is written by anyone on the tracker; only the docker sandbox (no network)
                # contains an agent it talks into running something
                raise ValueError("ticket jobs need the docker sandbox: ticket text is untrusted, and the local "
                                 "backend can't cut the agent's network or file access (set "
                                 "REPOFIX_ALLOW_LOCAL_TICKETS=1 to allow it for trusted trackers)")
        job = self.store.create(cfg)
        job.repo = {"slug": ref.slug, "url": ref.url, "is_github": ref.is_github}
        self._cancel[job.id] = threading.Event()
        self._repo_locks[job.id] = threading.Lock()
        self._log(job, f"queued {ref.slug} with {cfg.model}")
        self.pool.submit(self._run, job)
        return job

    def delete(self, job: Job) -> None:
        """Remove a finished run: its folder (clone, job.json, logs) and its docker images. PRs and
        branches already on GitHub, and the repo's conventions profile, are left alone."""
        busy = [b.id for b in job.bugs if b.status in BUG_BUSY or (b.pr and b.pr.get("state") == "opening")]
        if job.status not in TERMINAL or busy:
            raise ValueError("this run is still working; cancel it or wait for it to finish")
        self.store.remove(job)
        for d in (self._cancel, self._forges, self._repo_locks):
            d.pop(job.id, None)
        if self.backend == "docker":
            from .envsetup import remove_image
            for tag in {f"repo-fix-env:{job.id}", f"repo-fix-env:{job.id}-tools", job.image}:
                if tag and tag.startswith("repo-fix-env:"):
                    try:
                        remove_image(tag)
                    except Exception:  # noqa: BLE001 - a leftover image must not keep the run listed
                        pass

    def cancel(self, job: Job) -> None:
        ev = self._cancel.get(job.id)
        if ev:
            ev.set()
            self._log(job, "cancel requested")

    def approve(self, job: Job, bug: Bug, wait: bool = False) -> None:
        """The user confirms a low-confidence finding: fix it, then open a PR if nothing breaks."""
        if bug.status not in REVIEWABLE:
            raise ValueError("this bug is not waiting for review")
        if job.status == "cancelled":
            raise ValueError("this run was cancelled; start a new run")
        bug.status, bug.auto_pr = "approved", True
        self._log(job, "approved by you; fixing", bug)
        self.store.save(job)
        if wait:
            self._fix_approved(job, bug)
        else:
            self.approve_pool.submit(self._fix_approved, job, bug)

    def dismiss(self, job: Job, bug: Bug) -> None:
        if bug.status not in REVIEWABLE:
            raise ValueError("this bug is not waiting for review")
        bug.status = "dismissed"
        self._log(job, "dismissed by you", bug)
        self.repos.add_notes(job.repo["slug"], [dismissed_note(bug, job.id)])
        self.store.save(job)

    def open_pr(self, job: Job, bug: Bug, wait: bool = False) -> None:
        if not bug.patch:
            raise ValueError("this bug has no patch")
        if bug.pr and bug.pr.get("state") in HAS_PR:
            return
        bug.pr = {"state": "opening"}
        self.store.save(job)
        if wait:
            self._open_pr(job, bug)
        else:
            self.pr_pool.submit(self._open_pr, job, bug)

    # -- internals ----------------------------------------------------------------------------
    def _log(self, job: Job, msg: str, bug: Bug | None = None) -> None:
        with self.store.lock:
            seq = job.events[-1]["seq"] + 1 if job.events else 1
            job.events.append({"seq": seq, "t": time.time(), "msg": msg, "bug": bug.id if bug else None})
            if len(job.events) > 3000:
                del job.events[:1000]

    def _stage(self, job: Job, status: str, msg: str) -> None:
        self._check(job)
        job.status = status
        self._log(job, msg)
        self.store.save(job)

    def _check(self, job: Job) -> None:
        ev = self._cancel.get(job.id)
        if ev and ev.is_set():
            raise Cancelled()

    def _env(self, job: Job) -> RepoEnv:
        return RepoEnv(self.store.dir(job) / "repo", backend=self.backend, image=job.image)

    def _run_tests(self, job: Job, ids: list[str] | None = None, patch: str = "") -> TestRun:
        with self._env(job) as env:
            if patch:
                env.apply_patch(patch)
            return run_suite(env, pytest_cmd(job.config.test_cmd, ids), job.config.test_timeout)

    def _run(self, job: Job) -> None:
        cfg = job.config
        try:
            try:
                self.check_credentials(cfg.model)
                self.policy_factory(cfg.model)   # fail fast on a missing API key / bad model id
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"cannot use model {cfg.model!r}: {e}") from None
            if cfg.ticket:
                self._stage(job, "ticket", f"reading ticket {cfg.ticket}")
                t = self.fetch_ticket(cfg.ticket)
                job.ticket = t.to_dict()
                self._log(job, f"ticket {t.key}: {t.title}" + (f" ({t.issue_type})" if t.issue_type else ""))
            ref = parse_repo_url(cfg.repo_url)
            workdir = self.store.dir(job)
            workdir.mkdir(parents=True, exist_ok=True)
            forge = self.forge_factory(ref, workdir)
            self._forges[job.id] = forge

            self._stage(job, "cloning", f"cloning {ref.slug}")
            repo = workdir / "repo"
            if repo.exists():
                shutil.rmtree(repo)
            base_branch = forge.clone(repo, cfg.branch)
            job.repo.update(base_branch=base_branch, base_sha=git(repo, "rev-parse", "HEAD").strip(),
                            can_open_prs=forge.can_open_prs)
            self._log(job, f"cloned {base_branch} @ {job.repo['base_sha'][:10]}")

            if self.backend == "docker" and self.build_image is not None:
                self._stage(job, "setup", "installing dependencies into a sandbox image (network on, one time)")
                self._env_image(job, repo)

            if cfg.profile or cfg.kind == "register":
                self._stage(job, "profiling", "loading the repo's profile and memory" if cfg.kind != "register"
                            and self.repos.ready(job.repo["slug"]) else "profiling the repo (once, at registration)")
                self._profile(job, repo)
            elif cfg.user_rules:
                job.profile = {"user_rules": parse_user_rules(cfg.user_rules)}
            if cfg.kind == "register":
                job.status, job.finished = "done", time.time()
                ok = self.repos.ready(job.repo["slug"])
                self._log(job, "registered: runs and reviews on this repo now reuse its profile and memory" if ok
                          else "registration failed: see the error above")
                if not ok:
                    job.status, job.error = "failed", (job.profile or {}).get("error", "profile failed")
                return

            self._stage(job, "discovering", "running the test suite for a regression baseline"
                        if cfg.single_task else "running the test suite to find failing tests")
            bugs = self._discover(job, forge)
            job.bugs = bugs[:cfg.max_bugs]
            if len(bugs) > cfg.max_bugs:
                self._log(job, f"found {len(bugs)} bugs; fixing the first {cfg.max_bugs} (raise 'max bugs' for more)")
            if cfg.analyze and not cfg.single_task:
                self._stage(job, "analyzing", "analysis agent is reading the code for bugs the tests miss")
                self._analyze(job)
            if not job.bugs:
                job.status, job.finished = "done", time.time()
                self._log(job, "no bugs found: the test suite passes"
                          + (", there are no open bug issues" if "issues" in cfg.sources else "")
                          + (" and the analysis agent found nothing" if cfg.analyze else ""))
                self.store.save(job)
                return

            if cfg.kind == "feature" and job.ticket and cfg.triage and job.bugs:
                self._stage(job, "triage", "checking the ticket is clear enough to build")
                if not self._triage(job, job.bugs[0]):
                    job.status, job.finished = "done", time.time()
                    self._log(job, "done: waiting for answers on the ticket")
                    return
            todo = [b for b in job.bugs if b.status == "queued"]
            if todo and cfg.kind == "feature":
                self._stage(job, "fixing", "implementing the feature")
            elif todo:
                self._stage(job, "fixing", f"fixing {len(todo)} bug(s), {cfg.workers} at a time")
            if todo:
                pmap(lambda b: self._fix(job, b), todo, cfg.workers)
            self._check(job)

            for b in todo:
                if self._wants_pr(job, b):
                    self.open_pr(job, b, wait=True)
            job.status, job.finished = "done", time.time()
            n = sum(b.status == "verified" for b in job.bugs)
            waiting = sum(b.status in REVIEWABLE for b in job.bugs)
            if cfg.kind == "feature":
                self._log(job, f"done: {job.bugs[0].status}")
            else:
                self._log(job, f"done: {n}/{len(job.bugs)} fixes verified"
                               + (f"; {waiting} finding(s) waiting for your review" if waiting else ""))
        except Cancelled:
            job.status, job.finished = "cancelled", time.time()
            for b in job.bugs:
                if b.status in ("queued", "fixing", "verifying"):
                    b.status = "cancelled"
            self._log(job, "cancelled")
        except Exception as e:  # noqa: BLE001 - report every failure in the UI
            job.status, job.finished, job.error = "failed", time.time(), f"{type(e).__name__}: {e}"
            self._log(job, f"failed: {job.error}")
            (self.store.dir(job) / "error.txt").write_text(traceback.format_exc())
        finally:
            self.store.save(job)

    # -- discovery ----------------------------------------------------------------------------
    def _discover(self, job: Job, forge: LocalForge) -> list[Bug]:
        cfg, bugs = job.config, []
        if cfg.single_task:
            run = self._run_tests(job)
            if run.timed_out or (not run.parsed and run.returncode not in (0, 5)):
                why = (f"test suite timed out after {cfg.test_timeout}s" if run.timed_out
                       else "could not read test results")
                job.baseline = {"unavailable": why}
                self._log(job, f"{why}; the {'change' if cfg.kind == 'feature' else 'fix'} will not be "
                               f"checked for regressions")
            else:
                self._set_baseline(job, run)
                if cfg.kind == "feature":   # to tell the tests the agent adds from the ones already there
                    job.baseline["passed_ids"] = sorted(run.passed)
            return [_single_task(cfg, job.ticket)]
        run = self._run_tests(job)   # always: it is the baseline every fix is checked against
        if run.timed_out or (not run.parsed and run.returncode not in (0, 5)):
            why = (f"test suite timed out after {cfg.test_timeout}s" if run.timed_out
                   else "could not read test results; is the test command right?")
            if not cfg.analyze and "issues" not in cfg.sources:   # nothing else to go on
                raise RuntimeError(why + ("" if run.timed_out else " Last output:\n" + run.output[-1500:]))
            job.baseline = {"unavailable": why}
            self._log(job, f"{why}; skipping failing-test bugs and regression checks")
        else:
            self._set_baseline(job, run)
            if "tests" in cfg.sources:
                bugs += self._bugs_from_failures(run)
        if "issues" in cfg.sources:
            if not hasattr(forge, "bug_issues"):
                self._log(job, "skipping issues: only supported for GitHub repos")
            else:
                for issue in forge.bug_issues(limit=cfg.max_bugs):
                    n = issue["number"]
                    bugs.append(Bug(id=f"i{n}", title=issue["title"][:120], source="issue", issue_number=n,
                                    problem_statement=f"{issue['title']}\n\n{issue.get('body') or ''}".strip()))
                self._log(job, f"{sum(b.source == 'issue' for b in bugs)} open issue(s) labeled bug")
        return bugs

    # -- conventions ----------------------------------------------------------------------------
    def _memory(self, job, query: str = "") -> str:
        """The repo's memory for an agent's task: its map, conventions and the earlier runs' notes
        most relevant to `query` (the task), or the newest without one."""
        if not job.config.profile and not job.profile:
            return ""
        return memory_text(job.profile, self.repos.notes(job.repo["slug"]), query=query)

    def _profile(self, job, repo: Path) -> None:
        """Load the registered repo's profile, or register the repo (profile it once) if it isn't yet.
        `job` is a Job or a Review."""
        cfg, slug = job.config, job.repo["slug"]
        user_rules = parse_user_rules(cfg.user_rules) if getattr(cfg, "user_rules", None) else None
        fp = config_fingerprint(repo)
        registering = getattr(cfg, "kind", "") == "register" or not self.repos.ready(slug)
        if not registering:
            prof = dict(self.profiles.get(slug) or {})
            if user_rules is not None:
                prof["user_rules"] = user_rules
                self.profiles.put(slug, prof)
            if self.repos.check_config(slug, fp):
                self._log(job, "the repo's config files changed since it was registered; refresh it on the "
                               "Repositories page to profile it again (using the saved profile for now)")
            else:
                self._log(job, "using the repo's profile and memory from registration")
            if prof.get("map", {}).get("layout"):
                m, delta = update_layout(prof["map"], repo)
                if delta["added"] or delta["removed"]:
                    prof["map"] = m
                    self.profiles.put(slug, prof)
                    self._log(job, "repo map updated for code that moved: "
                              + "; ".join(x for x in (f"added {', '.join(delta['added'][:5])}" if delta["added"] else "",
                                                      f"removed {', '.join(delta['removed'][:5])}" if delta["removed"] else "")
                                          if x))
            if prof.get("install"):
                self._install_tools(job, repo, prof["install"])
            job.profile = prof
            self._log_profile(job, prof)
            return

        rec = self.repos.get(slug)
        self.repos.start(slug, job.repo.get("url", ""), bool(job.repo.get("is_github")), job.id)
        self._log(job, "registering the repo: profiling it once; later runs and reviews reuse the profile"
                  if rec is None or rec.status != "ready" else "refreshing the repo's profile")
        cached = self.profiles.get(slug) or {}
        try:
            with self._env(job) as env:
                prof, dropped = build_profile(self.policy_factory(cfg.model), env, max(cfg.max_steps, 40),
                                              on_step=self._step_logger(job, label="profile step"))
            prof.update(slug=slug, url=job.repo.get("url", ""), fingerprint=fp, built_from=job.repo.get("base_sha"),
                        built=time.time(), dropped=dropped)
            if prof.get("install"):
                self._install_tools(job, repo, prof["install"])
            with self._env(job) as env:
                prof["checks"], dropped = baseline(env, prof["checks"], min(cfg.test_timeout, 900))
            prof["dropped"] += dropped
        except Cancelled:
            self.repos.finish(slug, None, "cancelled")
            raise
        except Exception as e:  # noqa: BLE001 - the profile helps; it must not sink the run
            err = f"{type(e).__name__}: {e}"
            self._log(job, f"profile failed ({err}); continuing without checks")
            self.repos.finish(slug, None, err)
            job.profile = {"checks": [], "rules": [], "error": err,
                           "user_rules": user_rules if user_rules is not None else cached.get("user_rules", [])}
            return
        prof["user_rules"] = user_rules if user_rules is not None else cached.get("user_rules", [])
        self.profiles.put(slug, prof)
        self.repos.finish(slug, prof)
        job.profile = prof
        self._log_profile(job, prof)
        for d in prof.get("dropped", []):
            self._log(job, f"dropped {d}")

    def _log_profile(self, job, prof: dict) -> None:
        checks = ", ".join(f"{c['name']} ({'clean' if c['baseline']['status'] == 'clean' else str(c['baseline']['violations']) + ' existing'})"
                           for c in prof.get("checks", []) if c.get("baseline"))
        self._log(job, f"conventions: {len(prof.get('checks', []))} check(s){': ' + checks if checks else ''}; "
                       f"{len(prof.get('rules', []))} rule(s); {len(prof.get('user_rules', []))} rule(s) from you; "
                       f"{len(self.repos.notes(job.repo['slug']))} note(s) in memory")

    def _env_image(self, job, repo: Path) -> None:
        """The job's sandbox image: reused from an earlier run with the same dependencies when cached."""
        if self.image_cache:
            from .envsetup import cached_env_image
            job.image, reused = cached_env_image(repo, job.config.setup_cmd)
            self._log(job, f"environment image {job.image} " + ("reused (same dependencies as an earlier run)"
                                                                 if reused else "built and cached"))
        else:
            job.image = self.build_image(repo, f"repo-fix-env:{job.id}", job.config.setup_cmd)
            self._log(job, f"environment image {job.image} ready")

    def _install_tools(self, job: Job, repo: Path, specs: list[str]) -> None:
        if self.backend != "docker" or self.build_image is None or not job.image:
            self._log(job, f"not installing {', '.join(specs)}: only done in the docker sandbox")
            return
        self._log(job, f"installing check tools: {', '.join(specs)}")
        try:
            if self.image_cache:
                from .envsetup import cached_tools_image
                job.image, reused = cached_tools_image(repo, job.image, install_script(specs))
                if reused:
                    self._log(job, "check tools reused from the image cache")
                return
            job.image = self.build_image(repo, f"repo-fix-env:{job.id}-tools", install_script(specs),
                                         base_image=job.image)
        except Exception as e:  # noqa: BLE001 - checks whose tool is missing get dropped by the baseline
            self._log(job, f"tool install failed: {str(e)[:300]}")

    def _gate(self, job: Job, patch: str) -> dict:
        @contextmanager
        def patched():
            with self._env(job) as env:
                env.apply_patch(patch)
                yield env
        return gate(lambda: self._env(job), patched, job.profile.get("checks") or [], changed_files(patch),
                    min(job.config.test_timeout, 600))

    def _step_logger(self, job: Job, bug: Bug | None = None, label: str = "step"):
        def on_step(i, step):
            args = step.action.args or {}
            detail = args.get("command") or args.get("path") or args.get("pattern") or ""
            action = f"{step.action.tool} {str(detail)[:120]}".strip()
            if bug is not None:
                bug.steps, bug.last_action = i + 1, action
            self._log(job, f"{label} {i + 1}: {action}", bug)
            self._check(job)
        return on_step

    def _analyze(self, job: Job) -> None:
        cfg = job.config
        with self._env(job) as env:
            findings = find_bugs(self.policy_factory(cfg.model), env, test_cmd=cfg.test_cmd,
                                 known_failing=job.baseline.get("failed", []), max_findings=cfg.max_bugs,
                                 max_steps=max(cfg.max_steps, 60), context=self._memory(job),
                                 on_step=self._step_logger(job, label="analysis step"))
        self._log(job, f"analysis agent reported {len(findings)} possible bug(s)"
                       + ("; reviewing each" if findings else ""))
        new = [Bug(id=f"a{i}", title=f["title"], source="analysis", report=bug_report(f),
                   problem_statement=_fix_task(bug_report(f)), status="reviewing")
               for i, f in enumerate(findings, 1)]
        job.bugs += new
        self.store.save(job)
        pmap(lambda bf: self._review(job, *bf), list(zip(new, findings)), cfg.workers)
        self._check(job)
        high = sum(b.status == "queued" for b in new)
        self._log(job, f"review: {high} high confidence (fixing now), "
                       f"{sum(b.status in REVIEWABLE for b in new)} left for you to review")

    def _review(self, job: Job, bug: Bug, finding: dict) -> None:
        cfg = job.config
        try:
            self._check(job)
            self._log(job, f"reviewer started on: {bug.title}", bug)
            with self._env(job) as env:
                v = review_bug(self.policy_factory(cfg.model), env, finding, test_cmd=cfg.test_cmd,
                               max_steps=cfg.max_steps, on_step=self._step_logger(job, bug, "review step"))
        except Cancelled:
            bug.status = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001 - an unreviewed finding goes to the user
            v = {"real": None, "reproduced": False, "confidence": "low",
                 "reasoning": f"The review failed: {type(e).__name__}: {e}", "repro": ""}
        bug.review, bug.steps, bug.last_action = v, 0, ""
        if v["confidence"] == "high":
            bug.status, bug.auto_pr = "queued", True
        else:
            bug.status = "rejected" if v["real"] is False else "needs_review"
        self._log(job, f"review: {'not a bug' if v['real'] is False else v['confidence'] + ' confidence'}"
                       f"{', reproduced' if v['reproduced'] else ''}", bug)
        self.store.save(job)

    def _wants_pr(self, job: Job, bug: Bug) -> bool:
        if not (job.repo.get("can_open_prs") and bug.patch) or (bug.pr and bug.pr.get("state") in HAS_PR):
            return False
        if bug.lint and not bug.lint.get("passed", True):
            return False
        if job.ticket and sensitive_paths(bug.patch):
            # a ticket asked for it: CI, deploy or credential files need a person to open the PR
            self._log(job, "no automatic PR: the change touches " + ", ".join(sensitive_paths(bug.patch)[:5])
                           + " (CI, deployment or credential files) and came from a ticket; open it yourself after "
                             "reading the diff", bug)
            return False
        if bug.source == "feature" and job.config.review and (not bug.code_review or bug.code_review.get("error")
                                                              or blocks_auto_pr(bug.code_review)):
            return False   # no automatic PR without a clean review
        if bug.status in ("verified", "implemented") and (job.config.auto_pr or bug.auto_pr):
            return True
        return bug.auto_pr and bug.status == "unverified" and not bug.verification.get("skipped")

    def _fix_approved(self, job: Job, bug: Bug) -> None:
        self._fix(job, bug)
        if self._wants_pr(job, bug):
            self.open_pr(job, bug, wait=True)

    def _set_baseline(self, job: Job, run: TestRun) -> None:
        job.baseline = {"passed": len(run.passed), "failed": sorted(run.failed), "returncode": run.returncode,
                        "timed_out": run.timed_out}
        self._log(job, f"baseline: {len(run.passed)} passed, {len(run.failed)} failing")

    def _bugs_from_failures(self, run: TestRun) -> list[Bug]:
        sections = failure_sections(run.output)
        groups: dict[str, list[str]] = {}
        for tid in sorted(run.failed):
            groups.setdefault(tid.split("::")[0], []).append(tid)
        bugs = []
        for i, (path, ids) in enumerate(sorted(groups.items()), 1):
            detail = "\n\n".join(s for s in (_section_for(t, sections) for t in ids[:5]) if s)[:6000]
            names = ", ".join(t.split("::")[-1] for t in ids[:3]) + (f" (+{len(ids) - 3} more)" if len(ids) > 3 else "")
            ps = ("The following tests fail on the current code:\n\n" + "\n".join(f"  - {t}" for t in ids)
                  + (f"\n\nFailure output:\n```\n{detail}\n```" if detail else "")
                  + "\n\nFind and fix the underlying bug in the source code. Do not modify, skip or delete "
                    "the tests.")
            bugs.append(Bug(id=f"t{i}", title=f"Fix failing tests in {path}: {names}", source="tests",
                            problem_statement=ps, tests=ids))
        return bugs

    # -- fixing -------------------------------------------------------------------------------
    def _fix(self, job: Job, bug: Bug) -> None:
        cfg = job.config
        try:
            self._check(job)
            bug.status = "fixing"
            self._log(job, f"agent started on: {bug.title}", bug)
            self.store.save(job)

            mem = self._memory(job, bug.problem_statement)
            task = bug.problem_statement + (f"\n\n{mem}" if mem else "")
            with self._env(job) as env:
                policy = self.policy_factory(cfg.model)
                res = run_agent(policy, env, task, cfg.test_cmd, cfg.max_steps, on_step=self._step_logger(job, bug))
                patch = env.diff(exclude_tests=False) if bug.source == "feature" else res.patch
            self._save_trajectory(job, bug, "fix", policy, task, res.trajectory)
            bug.patch = patch
            bug.summary = next((s.thought for s in reversed(res.trajectory) if s.thought), "")[:2000]
            if not patch.strip():
                bug.status = "no_fix"
                self._log(job, "agent finished without changing source code", bug)
                return
            if job.profile.get("checks"):
                self._check_conventions(job, bug, task)
            bug.status = "verifying"
            self._log(job, f"verifying patch ({bug.patch.count(chr(10))} diff lines)", bug)
            self.store.save(job)
            bug.verification = self._verify(job, bug)
            v = bug.verification
            bug.status = fix_status(bug.source, v)
            if bug.source == "feature":
                self._log_feature_result(job, bug)
                if cfg.review and bug.status in ("implemented", "unverified"):
                    self._review_change(job, bug)
                    if cfg.review_fix and blocks_auto_pr(bug.code_review):
                        self._address_review(job, bug, task)
            else:
                self._log(job, f"{bug.status}: targets {'pass' if v.get('targets_pass') else 'n/a or failing'}, "
                               f"{len(v['new_failures'])} new failure(s)", bug)
        except Cancelled:
            bug.status = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001
            bug.status, bug.error = "failed", f"{type(e).__name__}: {e}"
            self._log(job, f"error: {bug.error}", bug)
        else:
            if job.config.profile:
                self.repos.add_notes(job.repo["slug"], notes_for_bug(bug, job.id))
        finally:
            self.store.save(job)

    def _triage(self, job: Job, bug: Bug) -> bool:
        """False when the ticket is too vague to build: its questions go on the ticket."""
        from .triage import assumptions_text, questions_comment, triage
        try:
            t = triage(lambda: self.policy_factory(job.config.model), lambda: self._env(job), bug.report,
                       self._memory(job, bug.report), on_step=self._step_logger(job, bug, "triage step"))
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - the check helps; it mustn't sink the run
            self._log(job, f"couldn't check the ticket ({type(e).__name__}: {e}); building it as written", bug)
            return True
        bug.triage = t
        if t["clear"]:
            if t["assumptions"]:
                bug.problem_statement += "\n\n" + assumptions_text(t["assumptions"])
                self._log(job, f"ticket is clear; {len(t['assumptions'])} small open point(s) get stated defaults", bug)
            else:
                self._log(job, "ticket is clear enough to build", bug)
            return True
        bug.status = "needs_info"
        self._log(job, f"the ticket leaves {len(t['questions'])} question(s) open; asking on {job.ticket['key']} "
                       "instead of guessing", bug)
        try:
            self.comment_ticket(as_ticket(job.ticket), questions_comment(job.ticket["key"], t["questions"]))
            t["asked"] = True
            self._log(job, f"posted the questions on {job.ticket['key']}", bug)
        except (TicketError, OSError) as e:
            t["asked"] = False
            self._log(job, f"couldn't comment on {job.ticket['key']} ({e}); the questions are on this run", bug)
        return False

    def _save_trajectory(self, job: Job, bug: Bug, name: str, policy, task: str, steps) -> None:
        """The coding agent's episode, for learning from what happened to its PR (pipeline/rl_outcomes.py)."""
        from ..agent import AgentOptions
        try:
            opts = getattr(policy, "agent_options", None) or AgentOptions()
            (self.store.dir(job) / f"trajectory-{bug.id}-{name}.json").write_text(json.dumps({
                "pass": name, "bug": bug.id, "kind": "feature" if bug.source == "feature" else "bug",
                "system": opts.system_prompt(), "task": task, "test_cmd": job.config.test_cmd,
                "steps": [{"thought": st.thought, "action": dataclasses.asdict(st.action), "observation": st.observation}
                          for st in steps]}))
        except Exception:  # noqa: BLE001 - a record for training must never break the run
            pass

    def _log_feature_result(self, job: Job, bug: Bug) -> None:
        v = bug.verification
        new_tests = v.get("new_tests") or {}
        n_ok, tc = sum(new_tests.values()), v.get("tests_check") or {}
        check = (f"; {tc['n_fail_on_base']}/{len(tc['fail_on_base'])} fail without the change" if tc.get("ran")
                 else f"; tests check skipped: {tc['skipped']}" if tc.get("skipped") else "")
        self._log(job, f"{bug.status}: {n_ok}/{len(new_tests)} new test(s) pass{check}, "
                       f"{len(v.get('new_failures', []))} existing test(s) broken", bug)

    def _address_review(self, job: Job, bug: Bug, task: str) -> None:
        """The review blocked the PR: give its findings to the coding agent for one round, then check
        and review again. A round that makes things worse (fails, regresses, adds check violations) is
        thrown away and the first version stands, still blocked."""
        cfg, first = job.config, bug.code_review
        before = {k: getattr(bug, k) for k in ("patch", "status", "verification", "lint", "code_review")}
        n = first.get("blocking", 0)
        self._log(job, f"asking the coding agent to address the review ({n} blocking comment(s)"
                       + (", high risk" if first.get("risk") == "high" else "") + ")", bug)
        bug.status = "fixing"
        self.store.save(job)
        with self._env(job) as env:
            env.apply_patch(bug.patch)
            policy, rtask = self.policy_factory(cfg.model), task + "\n\n" + review_feedback(first)
            res = run_agent(policy, env, rtask, cfg.test_cmd, min(cfg.max_steps, 25),
                            on_step=self._step_logger(job, bug, "revision step"))
            patch = env.diff(exclude_tests=False)
        self._save_trajectory(job, bug, "revision", policy, rtask, res.trajectory)
        rev = {"first_review": first, "t": time.time()}
        if not patch.strip() or patch == bug.patch:
            bug.status = before["status"]
            bug.revision = {**rev, "outcome": "unchanged"}
            self._log(job, "the coding agent left the change as it was; the review still blocks", bug)
            return
        bug.patch = patch
        if job.profile.get("checks"):
            bug.lint = {}
            bug.status = "checking"
            self.store.save(job)
            bug.lint = self._gate(job, bug.patch)
        bug.status = "verifying"
        self._log(job, f"verifying the revised change ({patch.count(chr(10))} diff lines)", bug)
        self.store.save(job)
        bug.verification = self._verify(job, bug)
        bug.status = fix_status(bug.source, bug.verification)
        self._log_feature_result(job, bug)
        worse = (bug.status not in ("implemented", "unverified")
                 or (before["status"] == "implemented" and bug.status == "unverified")
                 or (bug.lint and not bug.lint.get("passed", True)
                     and (not before["lint"] or before["lint"].get("passed", True))))
        if worse:
            for k, val in before.items():
                setattr(bug, k, val)
            bug.revision = {**rev, "outcome": "reverted"}
            self._log(job, "the revision made things worse; keeping the first version (still blocked)", bug)
            return
        self._review_change(job, bug)
        blocked = blocks_auto_pr(bug.code_review)
        bug.revision = {**rev, "outcome": "still_blocked" if blocked else "resolved"}
        self._log(job, "the review still blocks after the revision; no automatic PR" if blocked
                       else "the revision addressed the review", bug)

    def _check_conventions(self, job: Job, bug: Bug, task: str) -> None:
        """Gate the patch on the repo's checks; one retry with the violations if it adds any."""
        cfg = job.config
        bug.status = "checking"
        self._log(job, "running the repo's checks on the changed files", bug)
        self.store.save(job)
        gate = self._gate(job, bug.patch)
        if not gate["passed"]:
            n = sum(c["n_new"] for c in gate["checks"])
            self._log(job, f"fix adds {n} check violation(s); asking the agent to clean them up", bug)
            bug.status = "fixing"
            with self._env(job) as env:
                env.apply_patch(bug.patch)
                res = run_agent(self.policy_factory(cfg.model), env,
                                task + "\n\n" + lint_feedback(gate, job.profile["checks"]), cfg.test_cmd,
                                min(cfg.max_steps, 20), on_step=self._step_logger(job, bug, "cleanup step"))
                patch = env.diff(exclude_tests=False) if bug.source == "feature" else res.patch
            if patch.strip():
                bug.patch = patch
            bug.status = "checking"
            gate = {**self._gate(job, bug.patch), "retried": True}
        bug.lint = gate
        n = sum(c["n_new"] for c in gate["checks"])
        self._log(job, "checks: no new violations" if gate["passed"]
                       else f"checks: {n} new violation(s) remain; no automatic PR", bug)

    def _verify(self, job: Job, bug: Bug) -> dict:
        if "unavailable" in job.baseline:
            return {"targets": {}, "targets_pass": None, "new_failures": [], "skipped": job.baseline["unavailable"]}
        full = self._run_tests(job, patch=bug.patch)
        before_failed = set(job.baseline.get("failed", []))

        def fixed(t: str) -> bool:
            if t in full.failed:
                return False
            if "::" in t:
                return t in full.passed
            return not any(f.startswith(t) for f in full.failed)   # collection error on a whole file

        targets = {t: fixed(t) for t in bug.tests}
        new_failures = full.failed - before_failed
        new_tests: dict[str, bool] = {}
        if "passed_ids" in job.baseline:   # feature jobs: tests the change added, and whether they pass
            known = set(job.baseline["passed_ids"]) | before_failed
            new_tests = {t: t in full.passed for t in sorted((full.passed | full.failed) - known)}
            new_failures -= set(new_tests)   # its own failing test is not a regression
        tests_check = self._tests_check(job, bug, new_tests) if new_tests and all(new_tests.values()) else {}
        return {"targets": targets, "targets_pass": all(targets.values()) if targets else None,
                "new_failures": sorted(new_failures), "new_tests": new_tests, "tests_check": tests_check,
                "passed": len(full.passed),
                "failed": len(full.failed), "timed_out": full.timed_out}

    def _tests_check(self, job: Job, bug: Bug, new_tests: dict[str, bool]) -> dict:
        """Run the new tests on the original code plus only the test files of the patch. A test of
        the change fails there; one that passes doesn't test the change."""
        _, tests_patch = split_patch(bug.patch)
        ids = sorted(new_tests)
        self._log(job, f"running the {len(ids)} new test(s) without the change, to check they test it", bug)
        run = self._run_tests(job, ids=ids, patch=tests_patch)
        if run.timed_out or (not run.parsed and run.returncode not in (1, 2)):
            return {"ran": False, "skipped": "timed out" if run.timed_out else "could not read the test results"}
        fail = {t: t not in run.passed for t in ids}
        return {"ran": True, "fail_on_base": fail, "n_fail_on_base": sum(fail.values())}

    def _review_change(self, job: Job, bug: Bug) -> None:
        from .feature_review import review_change   # review.py imports this module
        cfg, v, status = job.config, bug.verification, bug.status
        bug.status = "reviewing_code"
        self._log(job, "review agent is checking the change", bug)
        self.store.save(job)
        nt, tc = v.get("new_tests") or {}, v.get("tests_check") or {}
        facts = [f"Full suite after the change: {v.get('passed', '?')} passed, {v.get('failed', '?')} failed; "
                 f"existing tests broken: {len(v.get('new_failures', []))}" if "passed" in v
                 else f"The test suite could not be run: {v.get('skipped')}"]
        facts.append(f"New tests: {', '.join(nt)}; all pass" if nt else "The change adds no tests")
        if tc.get("ran"):
            passing_anyway = [t for t, f in tc["fail_on_base"].items() if not f]
            facts.append("New tests that also pass WITHOUT the change (they don't test it): "
                         + (", ".join(passing_anyway) or "none"))
        for c in (bug.lint or {}).get("checks", []):
            facts.append(f"{c['name']}: {c['n_new']} new violation(s)")
        try:
            bug.code_review = review_change(lambda: self.policy_factory(cfg.model), lambda: self._env(job),
                                            bug.report or bug.problem_statement, bug.patch, facts,
                                            self._memory(job, f"{bug.report or bug.problem_statement}\n{bug.patch[:20000]}"),
                                            on_step=self._step_logger(job, bug, "review step"))
            r = bug.code_review
            self._log(job, f"review agent: risk {r['risk']}, {len(r['comments'])} comment(s), {r['blocking']} blocking", bug)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001 - a failed review only costs the automatic PR
            bug.code_review = {"error": f"{type(e).__name__}: {e}"}
            self._log(job, f"review agent failed ({bug.code_review['error']}); no automatic PR", bug)
        finally:
            bug.status = status

    def _update_ticket(self, job: Job, bug: Bug) -> None:
        try:
            res = self.report_ticket(as_ticket(job.ticket), ticket_comment(job, bug))
            self._log(job, f"commented on {job.ticket['key']}" + (f" and moved it to {res['moved_to']}"
                                                                   if res.get("moved_to") else ""), bug)
            update = {"pr": bug.pr["url"], **res}
        except (TicketError, OSError) as e:
            self._log(job, f"couldn't update {job.ticket['key']}: {e}", bug)
            update = {"pr": bug.pr["url"], "error": str(e)[:500]}
        job.ticket.setdefault("updates", []).append({**update, "t": time.time()})

    # -- PRs ----------------------------------------------------------------------------------
    def _open_pr(self, job: Job, bug: Bug) -> None:
        forge = self._forges.get(job.id) or self.forge_factory(parse_repo_url(job.config.repo_url), self.store.dir(job))
        repo = self.store.dir(job) / "repo"
        key = job.ticket.get("key", "")
        title = bug.title.split(": ", 1)[-1] if key and key in bug.title else bug.title
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]
        # The ticket key, in its own case, lets Linear and Jira link the branch and PR to the ticket.
        branch = f"repo-fix/{key + '-' if key else ''}{job.id[-6:]}-{bug.id}-{slug}"
        try:
            with self._repo_locks.setdefault(job.id, threading.Lock()):
                base = job.repo["base_branch"]
                git(repo, "checkout", "--quiet", "-B", branch, job.repo["base_sha"])
                try:
                    patch_file = repo / ".git" / "repofix.patch"
                    patch_file.write_text(bug.patch)
                    git(repo, "apply", "--whitespace=nowarn", str(patch_file))
                    git(repo, "add", "-A")
                    ident = [] if _has_identity(repo) else ["-c", "user.name=coding-agent",
                                                            "-c", "user.email=coding-agent@users.noreply.github.com"]
                    git(repo, *ident, "commit", "--quiet", "-m", _commit_message(bug, job.ticket))
                    self._log(job, f"pushing branch {branch}", bug)
                    pr = forge.open_pr(repo, branch, base, _pr_title(bug), _pr_body(job, bug))
                finally:
                    git(repo, "checkout", "--quiet", "--force", base)
            bug.pr = {"state": "open", "url": pr.url, "number": pr.number, "branch": branch}
            self._log(job, f"opened PR {pr.url}", bug)
            if job.ticket and job.config.ticket_update:
                self._update_ticket(job, bug)
        except (ForgeError, OSError, subprocess.SubprocessError, KeyError) as e:
            bug.pr = {"state": "failed", "error": str(e)[:600], "branch": branch}
            self._log(job, f"PR failed: {str(e)[:300]}", bug)
        finally:
            self.store.save(job)


SENSITIVE = re.compile(r"""(?ix)(^|/)(
      \.github/ | \.gitlab-ci\.ya?ml$ | \.circleci/ | Jenkinsfile$ | azure-pipelines\.ya?ml$ | \.buildkite/
    | \.env($|\.) | \.envrc$ | \.npmrc$ | \.pypirc$ | \.netrc$ | \.ssh/ | id_(rsa|ed25519)
    | [^/]*\.(pem|key|p12|pfx)$ | secrets?\.(ya?ml|json|toml)$ | credentials[^/]*$
    | Dockerfile[^/]*$ | docker-compose[^/]*\.ya?ml$ | \.pre-commit-config\.yaml$ | CODEOWNERS$
)""")


def sensitive_paths(patch: str) -> list[str]:
    """Files in `patch` that run in CI or deployment, or hold credentials."""
    files = re.findall(r"^diff --git a/\S+ b/(\S+)$", patch or "", re.M)
    return sorted({f for f in files if SENSITIVE.search(f)})


REVERT_WINDOW_DAYS = 14
HAS_PR = ("opening", "open", "merged", "closed", "reverted")   # every PR state but "failed": don't open another


def is_revert_of(messages: list[str], merge_sha: str | None, title: str | None) -> bool:
    """Does any commit message revert this PR? (`git revert` writes 'This reverts commit <sha>';
    GitHub's Revert button titles it 'Revert "<PR title>"'.)"""
    for m in messages:
        if merge_sha and re.search(rf"This reverts commit {re.escape(merge_sha[:12])}", m):
            return True
        if title and m.startswith(f'Revert "{title}"'):
            return True
    return False


def display_report(report: str) -> str:
    """The request as people read it: without the untrusted-ticket fence the agent's copy carries."""
    from .tickets import UNTRUSTED_NOTE
    text = (report or "").replace(UNTRUSTED_NOTE + "\n", "")
    return re.sub(r"^<ticket [^>\n]*>\n|^</ticket>$", "", text, flags=re.M).strip()


def fix_status(source: str, v: dict) -> str:
    """A verified change's status from its test results (_verify)."""
    new_tests = v.get("new_tests") or {}
    if v.get("new_failures"):
        return "regressed"
    if source == "tests":
        return "verified" if v.get("targets_pass") else "failed"
    if source == "feature" and new_tests and not all(new_tests.values()):
        return "failed"
    if source == "feature" and new_tests:
        tc = v.get("tests_check") or {}
        return "unverified" if tc.get("ran") and not tc.get("n_fail_on_base") else "implemented"
    return "unverified"


def review_feedback(review: dict) -> str:
    """The review agent's findings, as an instruction for the coding agent's revision round."""
    lines = ["A review agent read your change before the pull request and blocked it. Address its findings "
             "in the code (and tests), keeping what already works; don't argue with it in comments. If a "
             "finding is wrong, leave that code as it is.", "", "Findings:"]
    order = {"blocking": 0, "suggestion": 1, "question": 2, "nit": 3}
    for c in sorted(review.get("comments", []), key=lambda c: order.get(c.get("severity"), 9)):
        if c.get("severity") in ("blocking", "suggestion"):
            where = f"{c.get('path')}:{c['line']}" if c.get("line") else c.get("path", "")
            lines.append(f"- [{c['severity']}] {where}: {c.get('body', '')}")
    if review.get("risk") == "high":
        lines.append("- It rated the change high risk: " + "; ".join(review.get("reasons") or ["no reason given"]))
    lines.append("")
    lines.append("The change is already applied in the repository. Run the full test suite before you submit.")
    return "\n".join(lines)


def blocks_auto_pr(review: dict) -> bool:
    """The pre-PR review agent's verdict (feature_review.py) rules out an automatic PR."""
    return bool(review) and (review.get("blocking", 0) > 0 or review.get("risk") == "high")


def as_ticket(d: dict) -> Ticket:
    known = {f.name for f in dataclasses.fields(Ticket)}
    return Ticket(**{k: v for k, v in d.items() if k in known})


def ticket_comment(job: Job, bug: Bug) -> str:
    """The comment posted on the ticket when its PR opens (plain text: Linear and Jira both link URLs)."""
    v, feature = bug.verification or {}, bug.source == "feature"
    lines = [f"Coding Agent opened a pull request for this {'feature' if feature else 'bug'}: {bug.pr['url']}", ""]
    nt, tc = v.get("new_tests") or {}, v.get("tests_check") or {}
    if feature:
        result = {"implemented": "implemented", "unverified": "implemented, not verified by a test"}.get(bug.status, bug.status)
        line = f"Result: {result}."
        if nt:
            line += f" {sum(nt.values())} new test(s) pass"
            if tc.get("ran"):
                line += f", {tc['n_fail_on_base']} of them fail without the change"
            line += "."
    else:
        line = f"Result: {bug.status}."
    if v.get("skipped"):
        line += f" The test suite couldn't run ({v['skipped']}), so it wasn't checked for regressions."
    elif "passed" in v:
        line += f" Existing tests broken: {len(v.get('new_failures', []))}."
    lines.append(line)
    r = bug.code_review or {}
    if r.get("risk"):
        lines.append(f"Review agent: risk {r['risk']}, {r['blocking']} blocking comment(s)."
                     + (f" {r['summary']}" if r.get("summary") else ""))
    lines += ["", "A person still needs to review and merge it."]
    return "\n".join(lines)


def _has_identity(repo: Path) -> bool:
    r = subprocess.run(["git", "config", "user.email"], cwd=repo, capture_output=True, text=True)
    return bool(r.stdout.strip())


def _first_line(text: str) -> str:
    first = next((ln.strip().lstrip("#").strip() for ln in text.splitlines() if ln.strip()), "")
    return first if len(first) <= 100 else first[:99].rstrip() + "…"


def _described_bug(description: str) -> Bug:
    return Bug(id="d1", title=f"Fix: {_first_line(description)}", source="described", report=description,
               problem_statement=_fix_task(description))


def _single_task(cfg: JobConfig, ticket: dict) -> Bug:
    """The one task of a feature / described-bug / ticket job, from the ticket and the user's text."""
    notes = cfg.feature_description if cfg.kind == "feature" else cfg.bug_description
    if ticket:
        t = as_ticket(ticket)
        report = t.for_agent() + (f"\n\nNotes from the user:\n{notes}" if notes else "")
        name = f"{t.key}: {t.title}"
    else:
        report, name = notes or "", _first_line(notes or "")
    if cfg.kind == "feature":
        return Bug(id="f1", title=name, source="feature", report=report, problem_statement=_feature_task(report))
    if not ticket:
        return _described_bug(report)
    return Bug(id="d1", title=f"Fix {name}", source="described", report=report, problem_statement=_fix_task(report))


def _fix_task(report: str) -> str:
    return (f"{report}\n\nFind and fix the underlying bug in the source code. Reproduce it first if you "
            f"can, and do not modify, skip or delete existing tests.")


_feature_task = feature_task


def _pr_title(bug: Bug) -> str:
    if bug.source == "issue":
        return f"Fix #{bug.issue_number}: {bug.title}"
    return f"Fix: {bug.title}" if bug.source == "analysis" else bug.title


def _commit_message(bug: Bug, ticket: dict | None = None) -> str:
    msg = _pr_title(bug)
    if bug.issue_number:
        msg += f"\n\nFixes #{bug.issue_number}"
    if ticket:
        msg += f"\n\n{ticket['key']}: {ticket.get('url') or ticket['title']}"
    return msg


def _pr_body(job: Job, bug: Bug) -> str:
    v = bug.verification or {}
    feature = bug.source == "feature"
    lines = ["## Summary", "", bug.summary or ("Automated change." if feature else "Automated fix."), ""]
    if bug.issue_number:
        lines += [f"Fixes #{bug.issue_number}", ""]
    t = job.ticket
    if t:
        link = f"[{t['key']}]({t['url']})" if t.get("url") else t["key"]
        lines += ["## Ticket", "", f"{link}: {t['title']}", ""]
    report = display_report(bug.report)
    if report and feature:
        lines += ["## Request", ""] + ["> " + ln for ln in report.splitlines()] + [""]
    elif report:
        who = "Found by the analysis agent." if bug.source == "analysis" else "Reported by the user."
        lines += ["## Bug report", "", who, ""] + ["> " + ln for ln in report.splitlines()] + [""]
    if (bug.triage or {}).get("assumptions"):
        lines += ["## Assumptions", "", "The ticket left these open; the agent used these defaults (check them):", ""] \
            + [f"- {a}" for a in bug.triage["assumptions"]] + [""]
    if bug.review:
        r = bug.review
        verdict = "high confidence" if r.get("confidence") == "high" else "low confidence; the user chose to fix it"
        lines += ["## Review", "", f"Reviewer agent: {verdict}. "
                  + ("It reproduced the bug." if r.get("reproduced") else "It did not reproduce the bug."), ""]
        if r.get("reasoning"):
            lines += [r["reasoning"], ""]
    cr = bug.code_review or {}
    if cr.get("risk"):
        lines += ["## Review agent", "", f"An agent that didn't write the change reviewed it: risk **{cr['risk']}**"
                  + (f" ({'; '.join(cr['reasons'][:3])})" if cr.get("reasons") else "") + ".", ""]
        if cr.get("summary"):
            lines += [cr["summary"], ""]
        lines += [f"- **{c['severity']}** `{c['path']}{':' + str(c['line']) if c.get('line') else ''}`: {c['body']}"
                  for c in cr.get("comments", [])[:15]] + ([""] if cr.get("comments") else [])
        rev = bug.revision or {}
        if rev.get("first_review"):
            fr = rev["first_review"]
            what = {"resolved": "the coding agent revised the change and this second review no longer blocks it",
                    "still_blocked": "the coding agent revised the change, and it is still blocked",
                    "reverted": "the coding agent's revision broke tests or checks, so it was discarded",
                    "unchanged": "the coding agent made no changes in response"}.get(rev.get("outcome"), "")
            lines += [f"A first review blocked it ({fr.get('blocking', 0)} blocking, risk {fr.get('risk')}); {what}.", ""]
    elif cr.get("error"):
        lines += ["## Review agent", "", f"The review agent didn't finish ({cr['error'][:200]}).", ""]
    lines += ["## Verification", ""]
    new_tests = v.get("new_tests") or {}
    if feature and new_tests:
        fob = (v.get("tests_check") or {}).get("fail_on_base") or {}
        lines += ["Tests added by this change (written by the agent; review them too):", ""] + [
            f"- {'✅' if ok else '❌'} `{t}`" + ("" if t not in fob else " (fails without the change)" if fob[t]
                                                else " ⚠️ also passes without the change, so it doesn't test it")
            for t, ok in list(new_tests.items())[:30]] + [""]
        if (v.get("tests_check") or {}).get("skipped"):
            lines += [f"The new tests couldn't be run without the change ({v['tests_check']['skipped']}).", ""]
    elif feature:
        lines += ["This change adds no tests, so the new behavior is **not checked by a test**. "
                  "Please review carefully.", ""]
    elif bug.tests:
        lines += ["Previously failing tests:", ""] + [
            f"- {'✅' if v.get('targets', {}).get(t) else '❌'} `{t}`" for t in bug.tests] + [""]
    else:
        lines += ["No failing test reproduces this issue, so the fix is **not verified by a test**. "
                  "Please review carefully.", ""]
    if bug.lint.get("checks"):
        names = ", ".join(c["name"] for c in bug.lint["checks"])
        if bug.lint["passed"]:
            lines += [f"Repository checks ({names}): no new violations in the changed files.", ""]
        else:
            lines += [f"Repository checks ({names}): **new violations in the changed files**:", ""] + [
                f"- `{x}`" for c in bug.lint["checks"] for x in c["new"][:10]] + [""]
    if v.get("skipped"):
        return "\n".join(lines + [f"The test suite could not be run ({v['skipped']}), so the "
                                  f"{'change' if feature else 'fix'} was "
                                  f"**not checked for regressions**.", "", "---",
                                  f"Generated by coding-agent ({job.config.model}). Review before merging."])
    lines += [f"Full suite after the {'change' if feature else 'fix'}: {v.get('passed', '?')} passed, {v.get('failed', '?')} failed "
              f"(before: {job.baseline.get('passed', '?')} passed, {len(job.baseline.get('failed', []))} failed); "
              f"new failures: {len(v.get('new_failures', []))}.", "",
              "---", f"Generated by coding-agent ({job.config.model}). Review before merging."]
    return "\n".join(lines)
