"""Linear and Jira tickets as tasks for the coding agent.

A ticket reference is a Linear issue URL (https://linear.app/<team>/issue/ENG-123/...), a Jira
issue URL (https://<site>/browse/PROJ-123, or a board link with ?selectedIssue=PROJ-123), or a
bare key (ENG-123 / PROJ-123) when only one of the two is configured.

Credentials come from the environment (or .env):
  LINEAR_API_KEY                         Linear personal API key (lin_api_...) or OAuth token
  JIRA_BASE_URL                          e.g. https://acme.atlassian.net
  JIRA_EMAIL + JIRA_API_TOKEN            Jira Cloud (basic auth with an API token)
  JIRA_API_TOKEN alone                   Jira Server / Data Center personal access token (bearer)

Jira credentials are only ever sent to JIRA_BASE_URL's host: a pasted link to another host is
refused rather than followed, so a look-alike URL can't collect the token.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable
from urllib.parse import parse_qs, urlparse

LINEAR_API = "https://api.linear.app/graphql"
MAX_TEXT = 20_000
MAX_COMMENTS = 5

_KEY = r"[A-Za-z][A-Za-z0-9_]*-\d+"
_LINEAR_URL = re.compile(rf"https?://(?:www\.)?linear\.app/[^/\s]+/issue/({_KEY})(?:[/?#]\S*)?", re.I)
_JIRA_BROWSE = re.compile(rf"/browse/({_KEY})(?:[/?#].*)?$")


class TicketError(ValueError):
    """A ticket reference that can't be resolved or fetched; the message is shown to the user."""


@dataclass
class Ticket:
    provider: str            # linear | jira
    key: str                 # ENG-123
    title: str
    description: str = ""
    url: str = ""
    issue_type: str = ""     # Jira issue type, or "" for Linear
    labels: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)   # "author: text", oldest first

    def text(self) -> str:
        """The ticket as a problem statement for the agent."""
        parts = [f"{self.key}: {self.title}"]
        if self.url:
            parts.append(self.url)
        parts.append(self.description.strip() or "(no description)")
        if self.comments:
            parts.append("Comments on the ticket:\n" + "\n".join(f"- {c}" for c in self.comments))
        text = "\n\n".join(parts)
        return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1].rstrip() + "…"

    def to_dict(self) -> dict:
        return asdict(self)


def configured() -> dict[str, bool]:
    return {"linear": bool(os.environ.get("LINEAR_API_KEY")),
            "jira": bool(os.environ.get("JIRA_BASE_URL") and os.environ.get("JIRA_API_TOKEN"))}


def parse_ref(ref: str) -> tuple[str, str]:
    """`ref` -> (provider, KEY). Raises TicketError with a message for the user."""
    ref = (ref or "").strip()
    if not ref:
        raise TicketError("ticket is empty")
    m = _LINEAR_URL.fullmatch(ref)
    if m:
        return "linear", m.group(1).upper()
    if re.match(r"https?://", ref, re.I):
        u = urlparse(ref)
        m = _JIRA_BROWSE.search(u.path)
        key = m.group(1) if m else (parse_qs(u.query).get("selectedIssue") or [""])[0]
        if not re.fullmatch(_KEY, key):
            raise TicketError("that link isn't a Linear or Jira issue: expected linear.app/<team>/issue/KEY-1 "
                              "or <site>/browse/KEY-1")
        base = os.environ.get("JIRA_BASE_URL", "")
        if not base:
            raise TicketError("Jira isn't connected: set JIRA_BASE_URL and JIRA_API_TOKEN (and JIRA_EMAIL for "
                              "Jira Cloud) in .env, then restart the server")
        if (u.hostname or "").lower() != (urlparse(base).hostname or "").lower():
            raise TicketError(f"that ticket is on {u.hostname}, but JIRA_BASE_URL is {base}; "
                              f"credentials are only sent to JIRA_BASE_URL")
        return "jira", key.upper()
    if re.fullmatch(_KEY, ref):
        have = [p for p, ok in configured().items() if ok]
        if len(have) == 1:
            return have[0], ref.upper()
        if not have:
            raise TicketError("no ticket tracker is connected: set LINEAR_API_KEY, or JIRA_BASE_URL and "
                              "JIRA_API_TOKEN, in .env and restart the server")
        raise TicketError(f"both Linear and Jira are connected, so {ref} is ambiguous: paste the ticket's URL")
    raise TicketError("not a ticket: paste a Linear or Jira issue URL, or a key like ENG-123")


Opener = Callable[..., object]


def fetch(ref: str, opener: Opener | None = None) -> Ticket:
    provider, key = parse_ref(ref)
    opener = opener or urllib.request.urlopen
    return _linear(key, opener) if provider == "linear" else _jira(key, opener)


def _call(opener: Opener, req: urllib.request.Request, what: str) -> dict:
    try:
        with opener(req, timeout=30) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        hint = {401: "the token was rejected", 403: "the token can't see this ticket",
                404: "no such ticket (or the token can't see it)"}.get(e.code, f"HTTP {e.code}")
        raise TicketError(f"couldn't read {what}: {hint}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise TicketError(f"couldn't reach {what}: {e}") from None


_LINEAR_QUERY = """query($id: String!) { issue(id: $id) {
  identifier title description url
  labels { nodes { name } }
  comments(first: 50) { nodes { body createdAt user { name } } }
} }"""


def _linear(key: str, opener: Opener) -> Ticket:
    token = os.environ.get("LINEAR_API_KEY", "")
    if not token:
        raise TicketError("Linear isn't connected: set LINEAR_API_KEY in .env and restart the server")
    auth = token if token.startswith("lin_api_") else f"Bearer {token}"
    req = urllib.request.Request(LINEAR_API, method="POST", headers={"Content-Type": "application/json",
                                                                     "Authorization": auth},
                                 data=json.dumps({"query": _LINEAR_QUERY, "variables": {"id": key}}).encode())
    d = _call(opener, req, f"Linear ticket {key}")
    issue = (d.get("data") or {}).get("issue")
    if not issue:
        msg = "; ".join(e.get("message", "") for e in d.get("errors") or []) or "not found"
        raise TicketError(f"couldn't read Linear ticket {key}: {msg}")
    comments = sorted((issue.get("comments") or {}).get("nodes") or [], key=lambda c: c.get("createdAt") or "")
    return Ticket("linear", issue.get("identifier") or key, issue.get("title") or key,
                  issue.get("description") or "", issue.get("url") or "",
                  labels=[n["name"] for n in (issue.get("labels") or {}).get("nodes") or []],
                  comments=[_comment((c.get("user") or {}).get("name"), c.get("body"))
                            for c in comments[-MAX_COMMENTS:]])


def _jira(key: str, opener: Opener) -> Ticket:
    base = os.environ.get("JIRA_BASE_URL", "").rstrip("/")
    token, email = os.environ.get("JIRA_API_TOKEN", ""), os.environ.get("JIRA_EMAIL", "")
    if not (base and token):
        raise TicketError("Jira isn't connected: set JIRA_BASE_URL and JIRA_API_TOKEN (and JIRA_EMAIL for "
                          "Jira Cloud) in .env, then restart the server")
    auth = ("Basic " + base64.b64encode(f"{email}:{token}".encode()).decode()) if email else f"Bearer {token}"
    # API v2 returns descriptions as plain wiki text (v3 returns Atlassian Document Format JSON).
    req = urllib.request.Request(f"{base}/rest/api/2/issue/{key}?fields=summary,description,issuetype,labels,comment",
                                 headers={"Accept": "application/json", "Authorization": auth})
    d = _call(opener, req, f"Jira ticket {key}")
    f = d.get("fields") or {}
    comments = ((f.get("comment") or {}).get("comments") or [])[-MAX_COMMENTS:]
    return Ticket("jira", d.get("key") or key, f.get("summary") or key, f.get("description") or "",
                  f"{base}/browse/{d.get('key') or key}", (f.get("issuetype") or {}).get("name", ""),
                  labels=list(f.get("labels") or []),
                  comments=[_comment((c.get("author") or {}).get("displayName"), c.get("body")) for c in comments])


def _comment(author: str | None, body: str | None) -> str:
    body = re.sub(r"\s+", " ", body or "").strip()
    return f"{author or 'someone'}: {body[:1500]}"
