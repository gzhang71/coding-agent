"""Registered repositories: profiled once, with one memory that every agent on the repo shares.

Registering a repo (the Repositories page, or automatically the first time a run or review uses it)
clones it, builds its sandbox image and runs the profile agent once (profile.py): the repo's checks,
written rules and a map of how it's organized. Runs and reviews then load that profile instead of
profiling again. If the repo's config files change later, the record is flagged `config_changed`
and the user decides whether to refresh it; nothing re-profiles on its own.

Memory is the profile plus short notes that finished runs add: what a fix or feature changed and
why, what broke or failed verification, what the review agent flagged, which findings the user
dismissed. Bug fixing and feature work read and add to the same notes; the PR review agent reads
them. The user can delete a note that is wrong. Notes are kept short and capped, newest first.

Storage: <root>/<slug>/repo.json and memory.json. Profiles stay in the shared ProfileStore.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .profile import ProfileStore, conventions_text

MAX_NOTES = 40          # kept per repo; the oldest go first
NOTES_IN_PROMPT = 15    # newest notes shown to an agent
MAX_NOTE = 400


@dataclass
class RepoRecord:
    slug: str
    url: str
    is_github: bool = False
    status: str = "registering"      # registering | ready | failed
    registered: float = field(default_factory=time.time)
    job_id: str | None = None        # the run that registered (or last refreshed) it: its log
    fingerprint: str = ""            # config fingerprint the profile was built from
    built_from: str = ""             # commit the profile was built from
    config_changed: bool = False     # config files differ from the profile's: offer a refresh
    error: str | None = None


def _safe(slug: str) -> str:
    return re.sub(r"[^\w.\-]+", "__", slug)


def repo_id(slug: str) -> str:
    """URL-safe id of a registered repo (its folder name)."""
    return _safe(slug)


class RepoRegistry:
    def __init__(self, root: Path, profiles: ProfileStore):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.profiles = profiles
        self.lock = threading.RLock()
        self.repos: dict[str, RepoRecord] = {}
        for p in sorted(self.root.glob("*/repo.json")):
            try:
                rec = RepoRecord(**json.loads(p.read_text()))
                if rec.status == "registering":   # the server stopped mid-registration
                    rec.status, rec.error = "failed", "server restarted while registering"
                self.repos[rec.slug] = rec
            except Exception:  # noqa: BLE001 - a corrupt record must not stop the server
                continue
        self._adopt_profiles()

    def _adopt_profiles(self) -> None:
        """Repos profiled before the registry existed count as registered."""
        for p in sorted(self.profiles.root.glob("*.json")):
            try:
                prof = json.loads(p.read_text())
            except ValueError:
                continue
            slug = prof.get("slug") or p.stem.replace("__", "/")
            if slug not in self.repos and prof.get("checks") is not None and "error" not in prof:
                self.save(RepoRecord(slug=slug, url=prof.get("url", ""), status="ready",
                                     registered=prof.get("built", time.time()),
                                     fingerprint=prof.get("fingerprint", ""), built_from=prof.get("built_from", "")))

    # -- records --------------------------------------------------------------------------------
    def dir(self, slug: str) -> Path:
        return self.root / _safe(slug)

    def save(self, rec: RepoRecord) -> None:
        with self.lock:
            self.repos[rec.slug] = rec
            d = self.dir(rec.slug)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "repo.json.tmp"
            tmp.write_text(json.dumps(asdict(rec), indent=1))
            tmp.replace(d / "repo.json")

    def get(self, slug: str) -> RepoRecord | None:
        return self.repos.get(slug)

    def list(self) -> list[RepoRecord]:
        with self.lock:
            return sorted(self.repos.values(), key=lambda r: -r.registered)

    def ready(self, slug: str) -> bool:
        rec = self.get(slug)
        return bool(rec and rec.status == "ready" and self.profiles.get(slug))

    def start(self, slug: str, url: str, is_github: bool, job_id: str) -> RepoRecord:
        old = self.get(slug)
        rec = RepoRecord(slug=slug, url=url, is_github=is_github, job_id=job_id,
                         registered=old.registered if old else time.time())
        self.save(rec)
        return rec

    def finish(self, slug: str, profile: dict | None, error: str | None = None) -> None:
        rec = self.get(slug)
        if rec is None:
            return
        if error or not profile:
            rec.status, rec.error = "failed", error or "no profile"
        else:
            rec.status, rec.error, rec.config_changed = "ready", None, False
            rec.fingerprint, rec.built_from = profile.get("fingerprint", ""), profile.get("built_from", "")
        self.save(rec)

    def check_config(self, slug: str, fingerprint: str) -> bool:
        """Record whether the repo's config files moved since the profile; returns the flag."""
        rec = self.get(slug)
        if rec is None or not rec.fingerprint:
            return False
        changed = fingerprint != rec.fingerprint
        if changed != rec.config_changed:
            rec.config_changed = changed
            self.save(rec)
        return changed

    # -- memory ---------------------------------------------------------------------------------
    def notes(self, slug: str) -> list[dict]:
        try:
            return json.loads((self.dir(slug) / "memory.json").read_text()).get("notes", [])
        except (FileNotFoundError, ValueError):
            return []

    def _write_notes(self, slug: str, notes: list[dict]) -> None:
        d = self.dir(slug)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "memory.json.tmp"
        tmp.write_text(json.dumps({"notes": notes[-MAX_NOTES:]}, indent=1))
        tmp.replace(d / "memory.json")

    def add_notes(self, slug: str, notes: list[dict]) -> None:
        notes = [n for n in notes if n.get("text")]
        if not notes:
            return
        with self.lock:
            have = self.notes(slug)
            seen = {n["text"] for n in have}
            for n in notes:
                text = re.sub(r"\s+", " ", n["text"]).strip()[:MAX_NOTE]
                if text not in seen:
                    have.append({"t": n.get("t", time.time()), "source": n.get("source", "run"), "text": text,
                                 "ref": n.get("ref", "")})
                    seen.add(text)
            self._write_notes(slug, have)

    def delete_note(self, slug: str, index: int) -> None:
        with self.lock:
            have = self.notes(slug)
            if not 0 <= index < len(have):
                raise ValueError("no such note")
            del have[index]
            self._write_notes(slug, have)

    def context(self, slug: str, profile: dict | None = None) -> str:
        """What every agent on this repo is told: its map, conventions and the newest notes."""
        prof = profile if profile is not None else (self.profiles.get(slug) or {})
        return memory_text(prof, self.notes(slug))


def memory_text(profile: dict | None, notes: list[dict], conventions: bool = True) -> str:
    profile = profile or {}
    parts = []
    m = profile.get("map") or {}
    if m.get("overview") or m.get("layout") or m.get("testing"):
        lines = ["What you know about this repository (from its profile):"]
        if m.get("overview"):
            lines.append(m["overview"])
        if m.get("layout"):
            lines += ["Where things live:"] + [f"- {x['path']}: {x['what']}" for x in m["layout"]]
        if m.get("testing"):
            lines.append(f"Tests: {m['testing']}")
        parts.append("\n".join(lines))
    if conventions:
        conv = conventions_text(profile)
        if conv:
            parts.append(conv)
    if notes:
        recent = list(reversed(notes))[:NOTES_IN_PROMPT]
        parts.append("Notes from earlier work on this repository, newest first (they can be out of date: "
                     "check the code before relying on one):\n"
                     + "\n".join(f"- [{n.get('source', 'run')}, {time.strftime('%Y-%m-%d', time.localtime(n['t']))}] "
                                 f"{n['text']}" for n in recent))
    return "\n\n".join(parts)


def _files(patch: str) -> list[str]:
    return [m for m in re.findall(r"^diff --git a/\S+ b/(\S+)$", patch or "", re.M)]


def notes_from_job(job: Any) -> list[dict]:
    """Short notes for the repo's memory from a finished fix / feature run."""
    return [n for b in job.bugs for n in notes_for_bug(b, job.id)]


def notes_for_bug(b: Any, job_id: str) -> list[dict]:
    """What one fix or feature attempt teaches about the repo (nothing if it taught nothing)."""
    out = []
    files = ", ".join(_files(b.patch)[:5])
    v = b.verification or {}
    kind = "feature" if b.source == "feature" else "fix"
    if b.status in ("verified", "implemented", "unverified") and b.patch:
        text = f"{'Feature' if kind == 'feature' else 'Fix'}: {b.title}. Changed {files or 'no files'}."
        if b.status == "unverified" and kind == "feature":
            text += " Its tests didn't prove the change (none fail without it)."
        cr = b.code_review or {}
        blocking = [c for c in cr.get("comments", []) if c.get("severity") == "blocking"]
        if blocking:
            text += f" Review agent blocked it: {blocking[0]['body'][:160]}"
        out.append({"source": kind, "text": text, "ref": job_id})
    elif b.status == "regressed" and v.get("new_failures"):
        out.append({"source": kind, "ref": job_id,
                    "text": f"A change for '{b.title}' to {files} broke existing tests "
                            f"{', '.join(v['new_failures'][:3])}: those tests guard that code."})
    elif b.status == "failed" and kind == "feature" and v.get("new_tests"):
        out.append({"source": kind, "ref": job_id,
                    "text": f"Feature attempt '{b.title}' failed: its own new tests didn't pass."})
    return out


def dismissed_note(bug: Any, job_id: str) -> dict:
    return {"source": "you", "ref": job_id,
            "text": f"The user dismissed the analysis finding '{bug.title}': it isn't a bug they want fixed; "
                    f"don't report it again."}
