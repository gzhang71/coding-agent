"""Your review voice: so posted reviews read like you wrote them, not like a bot.

The voice profile is a set of your own past PR comments (fetched from GitHub with your token) used
as examples, a few measured habits (length, lowercase starts, "nit:" prefixes), and notes you can
edit. It goes into the reviewer's prompt. After the review is written, `tells()` flags the usual AI
giveaways deterministically; flagged texts get a short rewrite pass (review.py).

Stored as one JSON file next to the review runs: {"login", "samples", "stats", "notes", "fetched"}.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

MAX_SAMPLES = 25

DEFAULT_NOTES = """Short and direct, like a busy engineer. Plain sentences.
No praise padding or pleasantries ("Great work!", "Thanks for the PR!", "Hope this helps").
Ask questions plainly ("why not reuse parse_date here?"), and say what to change and why.
Prefix minor points with "nit:". No headings, no bold labels, no bullet lists for one or two points.
When approving, keep it to a line or two."""

# (pattern, label). Matched case-insensitively against each text that will be posted.
AI_TELLS: list[tuple[re.Pattern, str]] = [(re.compile(p, re.I | re.M), label) for p, label in [
    (r"—", "em dash"),
    (r"^#{1,6}\s", "markdown heading"),
    (r"\*\*[^*\n]{1,40}:\*\*", "bold label"),
    (r"\b(great|nice|excellent|awesome|solid) (job|work|pr|change|catch)\b", "praise padding"),
    (r"\bthanks? (you )?for (the|this|your) (pr|contribution|change|work)\b", "thanks-for-the-PR opener"),
    (r"\b(i noticed|i see that|it'?s worth noting|it is worth noting|it'?s important to note)\b", "filler phrase"),
    (r"^(overall|additionally|furthermore|moreover|in summary|in conclusion),", "essay connective"),
    (r"\b(delve|leverag(e|es|ing)|seamless(ly)?|robust(ness)?|comprehensive|meticulous)\b", "AI vocabulary"),
    (r"\b(hope (this|that) helps|let me know if you have any questions|feel free to)\b", "sign-off"),
    (r"\bthis (pr|pull request|change) (introduces|adds|implements|aims to)\b", "PR-description voice"),
]]


def tells(text: str) -> list[str]:
    """Labels of the AI tells in `text` (empty when it reads clean)."""
    return sorted({label for pat, label in AI_TELLS if pat.search(text or "")})


class VoiceStore:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()

    def get(self) -> dict:
        try:
            v = json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            v = {}
        v.setdefault("samples", [])
        v.setdefault("notes", DEFAULT_NOTES)
        v.setdefault("stats", stats(v["samples"]))
        return v

    def put(self, voice: dict) -> dict:
        voice = {**voice, "samples": [s for s in voice.get("samples", []) if s.strip()][:MAX_SAMPLES]}
        voice["stats"] = stats(voice["samples"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(voice, indent=1))
        tmp.replace(self.path)
        return voice


_QUERY = """query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      pullRequestReviewContributions(last: 60) {
        nodes { pullRequestReview { body comments(first: 20) { nodes { body } } } }
      }
    }
    issueComments(last: 60) { nodes { body isMinimized issue { id } } }
  }
}"""


def clean_samples(texts: list[str]) -> list[str]:
    """Keep short, human-sounding comments: no code blocks, quotes, links-only or bot output."""
    out, seen = [], set()
    for t in texts:
        t = "\n".join(ln for ln in (t or "").strip().splitlines() if not ln.lstrip().startswith(">")).strip()
        if not (4 <= len(t) <= 400) or "```" in t or re.fullmatch(r"\S+://\S+", t) or tells(t):
            continue
        key = t.lower()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def fetch_samples(forge, login: str) -> list[str]:
    """Your recent PR review bodies, inline review comments and PR conversation comments."""
    data = forge.graphql(_QUERY, {"login": login}).get("user") or {}
    texts = []
    for n in (data.get("contributionsCollection", {}).get("pullRequestReviewContributions", {}).get("nodes") or []):
        r = n.get("pullRequestReview") or {}
        texts.append(r.get("body") or "")
        texts += [c.get("body") or "" for c in (r.get("comments", {}).get("nodes") or [])]
    texts += [c.get("body") or "" for c in (data.get("issueComments", {}).get("nodes") or []) if not c.get("isMinimized")]
    return clean_samples(list(reversed(texts)))[:MAX_SAMPLES]   # newest first


def stats(samples: list[str]) -> dict:
    if not samples:
        return {"n": 0}
    words = [len(s.split()) for s in samples]
    return {"n": len(samples), "median_words": int(statistics.median(words)),
            "lowercase_start": round(sum(s[:1].islower() for s in samples) / len(samples), 2),
            "nit_prefix": any(s.lower().startswith("nit") for s in samples),
            "emoji": any(re.search(r"[\U0001F300-\U0001FAFF]", s) for s in samples)}


def refresh(store: VoiceStore, forge) -> dict:
    """Re-fetch your samples from GitHub, keeping your notes."""
    login = forge.whoami()
    voice = store.get()
    voice.update(login=login, samples=fetch_samples(forge, login), fetched=time.time())
    return store.put(voice)


def voice_block(voice: dict, max_samples: int = 12) -> str:
    """The voice instructions given to the reviewer and the editor."""
    st = voice.get("stats") or {}
    habits = []
    if st.get("n"):
        habits.append(f"typically about {st['median_words']} words per comment")
        if st.get("lowercase_start", 0) >= 0.5:
            habits.append("often starts sentences in lowercase")
        if st.get("nit_prefix"):
            habits.append('uses "nit:" for minor points')
        habits.append("uses emoji now and then" if st.get("emoji") else "doesn't use emoji")
    parts = [f"Write every comment and the review body as {voice.get('login') or 'the reviewer'} would, in their "
             "own voice. They will post it under their name, so it must not read like an AI wrote it.",
             "Their style notes:\n" + (voice.get("notes") or DEFAULT_NOTES)]
    if habits:
        parts.append("Measured from their past comments: " + "; ".join(habits) + ".")
    if voice.get("samples"):
        parts.append("Real examples of how they write PR comments (match the tone and length, not the content):\n"
                     + "\n".join(f"- {s.replace(chr(10), ' ')}" for s in voice["samples"][:max_samples]))
    parts.append("Never use: em dashes, headings, bold labels, praise padding, 'I noticed', 'It's worth "
                 "noting', 'Overall,', 'Additionally,', 'delve', 'leverage', 'robust', 'seamless', or sign-offs.")
    return "\n\n".join(parts)
