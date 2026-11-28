"""Review watcher: start reviews without being asked.

Every `interval` seconds (when enabled):
  * PRs that request your review (GitHub search `review-requested:@me`) get a review, once per
    head commit;
  * PRs you already reviewed through the agent that got new commits get a re-review that focuses on
    what changed (GitHub drops the review request once you've reviewed, so these are tracked here).
Optionally limited to some repos. Reviews it starts use its own mode (draft by default) and model,
are marked "started by the watcher", and still go through trust (auto-post only once earned) and
the daily approval cap.

State is one JSON file next to the reviews: settings, what was reviewed at which head, and a log.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .forge import ForgeError, RepoRef, parse_pr_url

DEFAULTS = {"enabled": False, "interval": 300, "repos": [], "mode": "draft", "model": "claude-opus-5-5",
            "passes": ["general"], "max_per_poll": 5, "track_days": 14}


class Watcher:
    def __init__(self, runner, path: Path):
        self.runner, self.path = runner, Path(path).resolve()
        self.lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- state ----------------------------------------------------------------------------------
    def get(self) -> dict:
        try:
            d = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            d = {}
        return {**DEFAULTS, "seen": {}, "log": [], "last_poll": None, **d}

    def _put(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(self.path)

    def configure(self, new: dict) -> dict:
        with self.lock:
            d = self.get()
            if "enabled" in new:
                d["enabled"] = bool(new["enabled"])
            if "interval" in new:
                d["interval"] = max(60, int(new["interval"]))
            if "repos" in new:
                v = new["repos"]
                d["repos"] = [x.strip() for x in (v if isinstance(v, list) else str(v).split(",")) if x.strip()]
            if new.get("mode") in ("auto", "draft"):
                d["mode"] = new["mode"]
            if new.get("model"):
                d["model"] = str(new["model"])
            if isinstance(new.get("passes"), list) and new["passes"]:
                d["passes"] = [str(p) for p in new["passes"]]
            self._put(d)
            return d

    def _note(self, d: dict, msg: str) -> None:
        d["log"] = (d.get("log", []) + [{"t": time.time(), "msg": msg}])[-100:]

    # -- loop -----------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="review-watch", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(10):
            d = self.get()
            if d["enabled"] and time.time() - (d.get("last_poll") or 0) >= d["interval"]:
                try:
                    self.poll()
                except Exception as e:  # noqa: BLE001 - keep watching
                    with self.lock:
                        d = self.get()
                        self._note(d, f"poll failed: {type(e).__name__}: {e}"[:300])
                        d["last_poll"] = time.time()
                        self._put(d)

    def poll(self) -> list[str]:
        """One round. Returns the ids of the reviews it started."""
        with self.lock:
            d = self.get()
            d["last_poll"] = time.time()
            forge = self.runner.forge_factory(RepoRef("https://github.com/_/_.git", "_", "_"), self.runner.store.root)
            started: list[str] = []
            candidates = [(u, None) for u in forge.review_requests()]
            cutoff = time.time() - d["track_days"] * 86400
            latest: dict[str, object] = {}
            for r in self.runner.store.list():          # newest first
                key = f"{r.repo.get('slug')}#{r.repo.get('number')}"
                latest.setdefault(key, r)
            for key, r in latest.items():
                if r.posted and r.posted.get("at", 0) >= cutoff:
                    candidates.append((r.config.pr_url, r))
            done = set()
            for url, prev in candidates:
                if len(started) >= d["max_per_poll"]:
                    break
                try:
                    ref, number = parse_pr_url(url)
                except ValueError:
                    continue
                key = f"{ref.slug}#{number}"
                if key in done or (d["repos"] and ref.slug not in d["repos"]):
                    continue
                done.add(key)
                running = latest.get(key)
                if running is not None and running.status not in ("posted", "ready", "stale", "failed", "cancelled"):
                    continue                                  # already being reviewed
                try:
                    pr = self.runner.forge_factory(ref, self.runner.store.root).pr(number)
                except ForgeError as e:
                    self._note(d, f"{key}: {str(e)[:200]}")
                    continue
                head = pr["head"]["sha"]
                if pr.get("state") != "open" or d["seen"].get(key) == head:
                    continue
                if running is not None and running.repo.get("head_sha") == head:
                    d["seen"][key] = head                     # this head was reviewed already
                    continue
                from .review import ReviewConfig
                cfg = ReviewConfig.from_dict({"pr_url": url, "mode": d["mode"], "model": d["model"], "passes": d["passes"],
                                              "source": "watch", "previous": prev.id if prev is not None and prev.repo.get("head_sha") else None})
                r = self.runner.submit(cfg)
                d["seen"][key] = head
                started.append(r.id)
                self._note(d, f"{key}: {'re-review after new commits' if cfg.previous else 'review requested'} -> {r.id}")
            if not started:
                self._note(d, "nothing new")
            self._put(d)
            return started
