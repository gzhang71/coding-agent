"""Local web UI for repo-fix: paste a repo URL (and optionally a Linear / Jira ticket); the agent fixes
its bugs or builds the feature, and you open PRs.

    repo-fix serve [--port 8765] [--host 127.0.0.1] [--jobs-dir runs/web]

Standard library only (http.server); the page polls the JSON API. It binds to localhost by
default: anyone who can reach it can make the server clone repos and push branches with your
GitHub credentials, so don't expose it without putting auth in front.

API
  GET  /api/config                         models, backend, GitHub auth, connected ticket trackers
  GET  /api/jobs                           job summaries
  POST /api/jobs            {repo_url,...} start a job (JobConfig fields)
                                           bug_description: fix only that bug
                                           ticket: Linear / Jira issue URL or key
                                           kind: "bugs" (default) | "feature" (+ feature_description)
  GET  /api/jobs/<id>?since=<seq>          job state + events after seq
  POST /api/jobs/<id>/cancel
  POST /api/jobs/<id>/delete               remove a finished run (folder + docker images; not its PRs)
  POST /api/jobs/<id>/bugs/<bug>/pr        open a PR for one fix
  POST /api/jobs/<id>/prs                  open PRs for every verified fix
  POST /api/jobs/<id>/bugs/<bug>/approve   fix a finding left for review, then open its PR
  POST /api/jobs/<id>/bugs/<bug>/dismiss   drop a finding left for review
  GET  /api/jobs/<id>/bugs/<bug>/patch     the fix as a .patch file
  Reviews (separate page at /reviews; see review.py):
  GET  /api/reviews                        review summaries
  POST /api/reviews         {pr_url,...}   start a review (ReviewConfig fields)
  GET  /api/reviews/<id>?since=<seq>       review state + events after seq
  GET  /api/reviews/<id>/report.md         the record of the review
  POST /api/reviews/<id>/post              post a review waiting in draft mode
  POST /api/reviews/<id>/edit              {summary?, comments?: [{index, body?, drop?}], event?}
  POST /api/reviews/<id>/cancel | /delete
  POST /api/reviews/<id>/rereview          review again, focusing on what changed since this review
  POST /api/reviews/<id>/outcome           read what happened to the posted comments
  GET  /api/reviews/repos                  per repo: trust (drafts posted unchanged), settings, dropped comments
  POST /api/reviews/repos/<owner/repo>     {max_lines?, max_files?, min_coverage?, sensitive_extra?,
                                            sensitive_allow?, daily_approve_cap?}
  GET  /api/reviews/watch                  the review watcher's settings, state and log
  POST /api/reviews/watch                  {enabled?, interval?, repos?, mode?, model?, passes?}
  POST /api/reviews/watch/poll             poll once now
  GET  /api/voice                          your review voice (samples, stats, notes)
  POST /api/voice           {notes?, samples?}   edit it
  POST /api/voice/refresh                  re-learn it from your recent GitHub PR comments
  Repositories (page at /repos; see repos.py): profiled once at registration, one shared memory
  GET  /api/repos                          registered repos: status, profile summary, note count
  POST /api/repos           {repo_url, model?, setup_cmd?}   register a repo (returns the run doing it)
  GET  /api/repos/<id>                     record, full profile (checks, rules, map) and memory notes
  POST /api/repos/<id>/refresh             profile the repo again (e.g. after its config files changed)
  GET  /api/hooks                          webhook settings (label, ticket prefix -> repo, PR reviews)
  POST /api/hooks                          change them
  POST /api/hooks/{linear,jira,github}     signed webhooks: labelled tickets start runs, new PRs start reviews
  POST /api/prs/sync                       check the agent's open PRs: merged confirms their memory notes
  POST /api/repos/<id>/notes/<n>/delete    drop a wrong note from the repo's memory
  GET  /api/profiles/<owner/repo>          a repo's conventions profile (checks, rules, your rules)
  POST /api/profiles/<owner/repo>/rules    {rules: "one per line"} replace your rules for the repo
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .forge import ForgeError, github_token
from .jobs import DEFAULT_TEST_CMD, MAX_DESCRIPTION, JobConfig, JobRunner, JobStore
from .profile import parse_user_rules
from .review import ReviewConfig, ReviewRunner, ReviewStore
from .repos import repo_id
from .tickets import configured as tickets_configured

STATIC = Path(__file__).parent / "static"
MODELS = [("claude-opus-5-5", "Claude Opus 5.5 (teacher)"), ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
          ("gpt-5", "GPT-5"), ("student", "Student (vLLM/SGLang, configs/models.yaml)")]
log = logging.getLogger(__name__)


def make_handler(runner: JobRunner, reviews: ReviewRunner):
    store = runner.store
    from .hooks import Hooks
    hooks = Hooks(runner, reviews, store.root / "hooks.json")

    class Handler(BaseHTTPRequestHandler):
        server_version = "repo-fix"

        def log_message(self, fmt, *args):  # quieter than the default stderr spam
            log.debug("%s %s", self.address_string(), fmt % args)

        # -- helpers --------------------------------------------------------------------------
        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=list).encode(), "application/json")

        def _err(self, code: int, msg: str) -> None:
            self._json({"error": msg}, code)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _job_bug(self, job_id: str, bug_id: str | None = None):
            job = store.get(job_id)
            if job is None:
                return None, None
            bug = next((b for b in job.bugs if b.id == bug_id), None) if bug_id else None
            return job, bug

        def _repo(self, rid: str):
            return next((r for r in runner.repos.list() if repo_id(r.slug) == rid), None)

        def _repo_summary(self, rec) -> dict:
            prof = runner.profiles.get(rec.slug) or {}
            job = store.get(rec.job_id) if rec.job_id else None
            return {"id": repo_id(rec.slug), **asdict(rec), "n_checks": len(prof.get("checks", [])),
                    "n_rules": len(prof.get("rules", [])) + len(prof.get("user_rules", [])),
                    "has_map": bool((prof.get("map") or {}).get("overview")),
                    "n_notes": len(runner.repos.notes(rec.slug)),
                    "job_status": job.status if job else None}

        def _same_origin(self) -> bool:
            # Block cross-site form posts / fetches from other pages (CSRF): browsers send Origin.
            origin = self.headers.get("Origin")
            return origin is None or urlparse(origin).netloc == self.headers.get("Host")

        # -- routes ---------------------------------------------------------------------------
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            path = u.path.rstrip("/") or "/"
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/app.css":
                return self._send(200, (STATIC / "app.css").read_bytes(), "text/css; charset=utf-8")
            if path in ("/reviews", "/reviews.html"):
                return self._send(200, (STATIC / "reviews.html").read_bytes(), "text/html; charset=utf-8")
            if path in ("/repos", "/repos.html"):
                return self._send(200, (STATIC / "repos.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/repos":
                return self._json([self._repo_summary(rec) for rec in runner.repos.list()])
            m = re.fullmatch(r"/api/repos/([\w.\-]+)", path)
            if m:
                rec = self._repo(m.group(1))
                if rec is None:
                    return self._err(404, "no such repo")
                return self._json({**self._repo_summary(rec), "profile": runner.profiles.get(rec.slug) or {},
                                   "notes": runner.repos.notes(rec.slug)})
            if path == "/api/reviews":
                return self._json([r.to_dict(full=False) for r in reviews.store.list()])
            if path == "/api/voice":
                return self._json(reviews.voice.get())
            if path == "/api/reviews/repos":
                fb = reviews.feedback.get()["repos"]
                slugs = sorted(set(fb) | {r.repo.get("slug") for r in reviews.store.list() if r.repo.get("slug")})
                return self._json([{"slug": sl, **reviews.feedback.repo(sl), "settings": reviews.settings(sl),
                                    "trust_required": 3} for sl in slugs])
            if path == "/api/hooks":
                return self._json(hooks.get())
            if path == "/api/reviews/watch":
                return self._json(reviews.watcher.get() if reviews.watcher else {"error": "no watcher"})
            m = re.fullmatch(r"/api/reviews/([\w-]+)(/report\.md)?", path)
            if m:
                rv = reviews.store.get(m.group(1))
                if rv is None:
                    return self._err(404, "no such review")
                if m.group(2):
                    f = reviews.store.dir(rv) / "report.md"
                    if not f.exists():
                        return self._err(404, "no report yet")
                    return self._send(200, f.read_bytes(), "text/markdown; charset=utf-8",
                                      {"Content-Disposition": f'attachment; filename="review-{rv.id}.md"'})
                since = int(parse_qs(u.query).get("since", ["0"])[0] or 0)
                return self._json(rv.to_dict(since=since))
            if path == "/api/config":
                return self._json({"models": [{"id": m, "label": l} for m, l in models()],
                                   "default_test_cmd": DEFAULT_TEST_CMD, "backend": runner.backend,
                                   "github_auth": bool(github_token()), "tickets": tickets_configured()})
            if path == "/api/jobs":
                return self._json([j.to_dict(full=False) for j in store.list()])
            m = re.fullmatch(r"/api/jobs/([\w-]+)", path)
            if m:
                job, _ = self._job_bug(m.group(1))
                if job is None:
                    return self._err(404, "no such job")
                since = int(parse_qs(u.query).get("since", ["0"])[0] or 0)
                return self._json(job.to_dict(since=since))
            m = re.fullmatch(r"/api/profiles/([\w.\-/]+)", path)
            if m:
                prof = runner.profiles.get(m.group(1))
                return self._json(prof) if prof is not None else self._err(404, "no profile for this repo yet")
            m = re.fullmatch(r"/api/jobs/([\w-]+)/bugs/([\w-]+)/patch", path)
            if m:
                job, bug = self._job_bug(m.group(1), m.group(2))
                if bug is None or not bug.patch:
                    return self._err(404, "no patch")
                return self._send(200, bug.patch.encode(), "text/x-diff; charset=utf-8",
                                  {"Content-Disposition": f'attachment; filename="{job.id}-{bug.id}.patch"'})
            return self._err(404, "not found")

        def do_POST(self):  # noqa: N802
            if not self._same_origin():
                return self._err(403, "cross-origin request refused")
            path = urlparse(self.path).path.rstrip("/")
            m = re.fullmatch(r"/api/hooks/(linear|jira|github)", path)
            if m:                                          # signed with a shared secret; needs the raw body
                n = int(self.headers.get("Content-Length") or 0)
                if n > 5_000_000:
                    return self._err(413, "request too large")
                code, out = hooks.handle(m.group(1), self.headers, self.rfile.read(n) if n else b"")
                return self._json(out, code)
            try:
                body = self._body()
            except (ValueError, json.JSONDecodeError) as e:
                return self._err(400, f"bad request: {e}")
            if path == "/api/reviews":
                try:
                    rv = reviews.submit(ReviewConfig.from_dict(body))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
                return self._json(rv.to_dict(), 201)
            if path == "/api/voice":
                v = reviews.voice.get()
                if "notes" in body:
                    v["notes"] = str(body["notes"])[:4000]
                if "samples" in body:
                    v["samples"] = [str(x)[:400] for x in body["samples"] or []]
                return self._json(reviews.voice.put(v))
            if path == "/api/voice/refresh":
                try:
                    return self._json(reviews.refresh_voice())
                except Exception as e:  # noqa: BLE001 - token missing, GitHub down...
                    return self._err(400, f"couldn't fetch your comments from GitHub: {e}")
            if path == "/api/hooks":
                try:
                    return self._json(hooks.configure(body))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
            if path == "/api/reviews/watch":
                return self._json(reviews.watcher.configure(body))
            if path == "/api/prs/sync":
                return self._json(runner.sync_prs())
            if path == "/api/reviews/watch/poll":
                try:
                    return self._json({"started": reviews.watcher.poll()})
                except Exception as e:  # noqa: BLE001
                    return self._err(400, f"poll failed: {e}")
            m = re.fullmatch(r"/api/reviews/repos/([\w.\-]+/[\w.\-]+)", path)
            if m:
                try:
                    return self._json(reviews.set_settings(m.group(1), body))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
            m = re.fullmatch(r"/api/reviews/([\w-]+)/(rereview|outcome)", path)
            if m:
                rv = reviews.store.get(m.group(1))
                if rv is None:
                    return self._err(404, "no such review")
                try:
                    if m.group(2) == "rereview":
                        return self._json(reviews.rereview(rv).to_dict(), 201)
                    reviews.outcome(rv)
                    return self._json(rv.to_dict())
                except (ValueError, ForgeError) as e:
                    return self._err(400, str(e))
            m = re.fullmatch(r"/api/reviews/([\w-]+)/(post|edit|cancel|delete)", path)
            if m:
                rv = reviews.store.get(m.group(1))
                if rv is None:
                    return self._err(404, "no such review")
                try:
                    if m.group(2) == "post":
                        reviews.post(rv)
                    elif m.group(2) == "edit":
                        reviews.edit(rv, body.get("summary"), body.get("comments"), body.get("event"))
                    elif m.group(2) == "cancel":
                        reviews.cancel(rv)
                    else:
                        reviews.delete(rv)
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
                return self._json({"ok": True} if m.group(2) == "delete" else rv.to_dict())
            if path == "/api/jobs":
                if not body.get("repo_url"):
                    return self._err(400, "repo_url is required")
                try:
                    job = runner.submit(JobConfig.from_dict(body))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
                return self._json(job.to_dict(), 201)
            if path == "/api/repos":
                if not body.get("repo_url"):
                    return self._err(400, "repo_url is required")
                try:
                    job = runner.register(str(body["repo_url"]).strip(), body.get("model"), body.get("setup_cmd"))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
                return self._json({"job": job.id, "id": repo_id(job.repo["slug"])}, 201)
            m = re.fullmatch(r"/api/repos/([\w.\-]+)/refresh", path)
            if m:
                rec = self._repo(m.group(1))
                if rec is None:
                    return self._err(404, "no such repo")
                if not rec.url:
                    return self._err(400, "this repo's URL isn't known; register it again from the URL")
                try:
                    job = runner.register(rec.url, body.get("model"))
                except (ValueError, TypeError) as e:
                    return self._err(400, str(e))
                return self._json({"job": job.id, "id": m.group(1)}, 201)
            m = re.fullmatch(r"/api/repos/([\w.\-]+)/notes/(\d+)/delete", path)
            if m:
                rec = self._repo(m.group(1))
                if rec is None:
                    return self._err(404, "no such repo")
                try:
                    runner.repos.delete_note(rec.slug, int(m.group(2)))
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json({"notes": runner.repos.notes(rec.slug)})
            m = re.fullmatch(r"/api/profiles/([\w.\-/]+)/rules", path)
            if m:
                text = str(body.get("rules") or "")
                if len(text) > MAX_DESCRIPTION:
                    return self._err(400, "rules are too long")
                prof = runner.profiles.get(m.group(1)) or {}
                prof["user_rules"] = parse_user_rules(text)
                runner.profiles.put(m.group(1), prof)
                return self._json(prof)
            m = re.fullmatch(r"/api/jobs/([\w-]+)/delete", path)
            if m:
                job, _ = self._job_bug(m.group(1))
                if job is None:
                    return self._err(404, "no such job")
                try:
                    runner.delete(job)
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/jobs/([\w-]+)/cancel", path)
            if m:
                job, _ = self._job_bug(m.group(1))
                if job is None:
                    return self._err(404, "no such job")
                runner.cancel(job)
                return self._json({"ok": True})
            m = re.fullmatch(r"/api/jobs/([\w-]+)/bugs/([\w-]+)/pr", path)
            if m:
                job, bug = self._job_bug(m.group(1), m.group(2))
                if bug is None:
                    return self._err(404, "no such bug")
                if not job.repo.get("can_open_prs"):
                    return self._err(400, "this repo is not on GitHub; download the patch instead")
                try:
                    runner.open_pr(job, bug)
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json({"ok": True}, 202)
            m = re.fullmatch(r"/api/jobs/([\w-]+)/bugs/([\w-]+)/(approve|dismiss)", path)
            if m:
                job, bug = self._job_bug(m.group(1), m.group(2))
                if bug is None:
                    return self._err(404, "no such bug")
                try:
                    (runner.approve if m.group(3) == "approve" else runner.dismiss)(job, bug)
                except ValueError as e:
                    return self._err(400, str(e))
                return self._json({"ok": True}, 202)
            m = re.fullmatch(r"/api/jobs/([\w-]+)/prs", path)
            if m:
                job, _ = self._job_bug(m.group(1))
                if job is None:
                    return self._err(404, "no such job")
                if not job.repo.get("can_open_prs"):
                    return self._err(400, "this repo is not on GitHub")
                todo = [b for b in job.bugs if b.status == "verified" and not (b.pr and b.pr.get("state") in ("open", "opening"))]
                for b in todo:
                    runner.open_pr(job, b)
                return self._json({"ok": True, "opening": [b.id for b in todo]}, 202)
            return self._err(404, "not found")

    return Handler


def models() -> list[tuple[str, str]]:
    """MODELS, plus the review agent's adapter once `repo-fix promote --role review` has set one."""
    try:
        from ..policies import StudentServingConfig
        name = StudentServingConfig.load().review_model_name
    except Exception:  # noqa: BLE001 - no config file: the fixed list
        name = ""
    return MODELS + ([("student-review", f"Student review adapter ({name})")] if name else [])


PR_SYNC_INTERVAL = 1800


def _start_pr_sync(runner: JobRunner, interval: int) -> threading.Thread:
    def loop():
        while True:
            time.sleep(interval)
            try:
                runner.sync_prs()
            except Exception:  # noqa: BLE001 - keep checking next time
                pass
    t = threading.Thread(target=loop, name="pr-sync", daemon=True)
    t.start()
    return t


def serve(host: str = "127.0.0.1", port: int = 8765, jobs_dir: str = "runs/web", backend: str = "docker",
          runner: JobRunner | None = None, reviews: ReviewRunner | None = None,
          pr_sync: bool = False) -> ThreadingHTTPServer:
    runner = runner or JobRunner(JobStore(Path(jobs_dir)), backend=backend)
    if reviews is None:
        reviews = ReviewRunner(ReviewStore(runner.store.root / "reviews"), backend=runner.backend,
                               profiles=runner.profiles, repos=runner.repos)
    if getattr(reviews, "watcher", None) is None:
        from .watch import Watcher
        reviews.watcher = Watcher(reviews, reviews.store.root / "watch.json")
    reviews.watcher.start()
    if pr_sync:
        _start_pr_sync(runner, PR_SYNC_INTERVAL)
    httpd = ThreadingHTTPServer((host, port), make_handler(runner, reviews))
    httpd.daemon_threads = True
    return httpd


def cmd_serve(a) -> int:
    from ..sandbox import BUILD_HINT, _docker_available, _image_available, default_image

    backend = a.backend
    if backend == "docker" and not (_docker_available() and _image_available(default_image())):
        print(f"error: the web UI runs untrusted repo code and needs the docker sandbox.\n"
              f"Start Docker and build the image:\n  {BUILD_HINT}\n"
              f"(or pass --backend local to run on this machine without isolation, for trusted repos only)",
              file=sys.stderr)
        return 2
    if backend == "local":
        print("WARNING: --backend local runs repo code and the agent's commands directly on this machine.",
              file=sys.stderr)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: listening on {a.host}; anyone who can reach it can push with your GitHub credentials.",
              file=sys.stderr)
    httpd = serve(a.host, a.port, a.jobs_dir, backend, pr_sync=True)
    print(f"Coding Agent UI on http://{a.host}:{httpd.server_address[1]}  (backend: {backend}, "
          f"GitHub auth: {'yes' if github_token() else 'no - PRs disabled until GITHUB_TOKEN or gh auth login'})",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def register(subparsers) -> None:
    s = subparsers.add_parser("serve", help="web UI: repo URL in, verified fixes and PRs out")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--jobs-dir", default="runs/web")
    s.add_argument("--backend", choices=["docker", "local"], default="docker")
    s.set_defaults(fn=cmd_serve)
