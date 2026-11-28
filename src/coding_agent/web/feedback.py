"""What the review agent learns from you.

Every draft you post is compared with what the agent wrote (the snapshot taken when the review
became ready):
  * comments you rewrote and a summary you rewrote -> your voice samples (they're your words)
  * comments you dropped -> "don't flag this" examples for that repo's future reviews
  * a draft posted unchanged -> one step of trust for that repo

Earned autonomy: auto-post (and with it auto-approve) only takes effect for a repo after
`trust_required` drafts in a row went out unchanged. Until then an "auto" review waits as a draft.
An edited draft resets the streak.

Stored as one JSON file next to the reviews: {"repos": {slug: {"streak", "posted", "unchanged",
"history": [...], "dropped": [...]}}}.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

MAX_HISTORY, MAX_DROPPED = 50, 20


def snapshot(summary: str, comments: list[dict], event: str) -> dict:
    return {"summary": summary, "event": event,
            "comments": [{k: c.get(k) for k in ("cid", "path", "line", "body", "severity")} for c in comments]}


def changes(draft: dict, summary: str, comments: list[dict], event: str) -> dict:
    """What you changed between the agent's draft and what's being posted."""
    now = {c.get("cid"): c for c in comments}
    edited, dropped = [], []
    for c in draft.get("comments", []):
        cur = now.get(c.get("cid"))
        if cur is None:
            dropped.append(c)
        elif cur["body"].strip() != (c.get("body") or "").strip():
            edited.append({**c, "before": c.get("body"), "after": cur["body"]})
    out = {"edited": edited, "dropped": dropped,
           "summary": {"before": draft.get("summary", ""), "after": summary}
           if summary.strip() != (draft.get("summary") or "").strip() else None,
           "event": {"before": draft.get("event"), "after": event} if event != draft.get("event") else None}
    out["unchanged"] = not (edited or dropped or out["summary"] or out["event"])
    return out


class FeedbackStore:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.lock = threading.Lock()

    def get(self) -> dict:
        try:
            d = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            d = {}
        d.setdefault("repos", {})
        return d

    def _put(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(self.path)

    def repo(self, slug: str) -> dict:
        r = self.get()["repos"].get(slug) or {}
        return {"streak": r.get("streak", 0), "posted": r.get("posted", 0), "unchanged": r.get("unchanged", 0),
                "history": r.get("history", []), "dropped": r.get("dropped", [])}

    def trusted(self, slug: str, need: int) -> tuple[bool, int]:
        streak = self.repo(slug)["streak"]
        return need <= 0 or streak >= need, streak

    def record(self, slug: str, review_id: str, ch: dict) -> dict:
        """A draft you posted. Returns the repo's updated stats."""
        with self.lock:
            d = self.get()
            r = d["repos"].setdefault(slug, {})
            r["posted"] = r.get("posted", 0) + 1
            if ch["unchanged"]:
                r["unchanged"] = r.get("unchanged", 0) + 1
                r["streak"] = r.get("streak", 0) + 1
            else:
                r["streak"] = 0
            r["history"] = (r.get("history", []) + [{
                "review": review_id, "at": time.time(), "unchanged": ch["unchanged"],
                "edited": len(ch["edited"]), "dropped": len(ch["dropped"]),
                "summary_edited": bool(ch["summary"]), "event_changed": ch["event"]}])[-MAX_HISTORY:]
            r["dropped"] = (r.get("dropped", []) + [
                {"path": c.get("path"), "severity": c.get("severity"), "body": c.get("body"), "review": review_id}
                for c in ch["dropped"]])[-MAX_DROPPED:]
            self._put(d)
            return self.repo(slug)


def dropped_block(examples: list[dict], n: int = 10) -> str:
    """For the reviewer's task: comments you removed from past reviews of this repo."""
    if not examples:
        return ""
    return ("In past reviews of this repo the reviewer deleted these comments before posting. Don't make "
            "comments like these:\n" + "\n".join(f"- ({e.get('severity')}) {e.get('body', '')[:300]}"
                                                 for e in examples[-n:]))
