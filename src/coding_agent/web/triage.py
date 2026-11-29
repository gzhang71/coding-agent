"""Before building a feature from a ticket: is the ticket clear enough to build without guessing?

A short agent run reads the ticket next to the code (read-only, a few steps) and writes a verdict:

    {"clear": true | false,
     "questions": ["<what a developer would have to ask before starting>", ...],   # when not clear
     "assumptions": ["<a reasonable default it would otherwise pick>", ...]}

When it isn't clear, the job posts the questions as a comment on the ticket (without moving it)
and stops with status "needs_info": building on a guess wastes a run and a reviewer's time.
Answer on the ticket and start the run again (re-add the label if webhooks are on): the ticket's
recent comments are part of the request, so the answers reach the agent. When it is clear, its
assumptions are added to the coding agent's task, and then into the PR, for the reviewer to check.

A ticket that is merely short isn't vague: "Add a `--json` flag to `shop export`" is clear. The
bar is whether two good engineers would build noticeably different things.
"""
from __future__ import annotations

from typing import Any, Callable

from ..agent import run_agent
from ..env import RepoEnv
from .analysis import _Prompt, _read_json

TRIAGE_FILE = "scratch_triage.json"
MAX_QUESTIONS = 4

TRIAGE_PROMPT = f"""You decide whether a feature request is clear enough to build. You are not building it.
The repository is checked out; read what you need (the files the request touches, how similar
features are done) in a few steps. Do not modify repository files.

The request is clear if a good engineer who knows this codebase could build it without guessing
at anything that matters: two such engineers would build essentially the same thing. Short is
fine. It is NOT clear when it leaves open a decision that changes the result, for example which
of several existing behaviours to change, what to do in a case the request implies but doesn't
settle, a name or format users will depend on, or something that contradicts the code.

Write `{TRIAGE_FILE}` at the repo root, then call `submit`:
  {{"clear": true | false,
   "questions": ["<only what must be answered before starting; each answerable in a sentence>"],
   "assumptions": ["<defaults you'd pick for the small open points, stated so a reviewer can check>"]}}
At most {MAX_QUESTIONS} questions, the most important first. Ask about the request, never about how
the code works (read it). If it is clear, "questions" is empty.

Before each tool call, write one or two sentences on what you are checking and why."""


def triage(policy_factory: Callable[[], Any], env_factory: Callable[[], RepoEnv], request: str,
           context: str = "", max_steps: int = 12, on_step: Callable | None = None) -> dict:
    """{"clear", "questions", "assumptions"}; a missing or malformed verdict counts as clear (the
    check only ever holds a run back on a positive finding)."""
    task = f"The request:\n{request}" + (f"\n\n{context}" if context else "")
    with env_factory() as env:
        run_agent(policy_factory(), env, task, None, max_steps, on_step=on_step,
                  options=_Prompt(prompt=TRIAGE_PROMPT, step_notice=3))
        raw = _read_json(env, TRIAGE_FILE)
    if not isinstance(raw, dict):
        return {"clear": True, "questions": [], "assumptions": [], "error": "no verdict written"}
    qs = [str(q).strip()[:400] for q in raw.get("questions") or [] if str(q).strip()][:MAX_QUESTIONS]
    asm = [str(a).strip()[:300] for a in raw.get("assumptions") or [] if str(a).strip()][:6]
    clear = bool(raw.get("clear", True)) or not qs        # "not clear" with nothing to ask can't be acted on
    return {"clear": clear, "questions": [] if clear else qs, "assumptions": asm}


COMMENT_START = "Coding Agent read this ticket and needs a few answers"


def questions_comment(key: str, questions: list[str]) -> str:
    return (f"{COMMENT_START} before building it, so it doesn't guess:\n\n"
            + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
            + "\n\nReply here: with webhooks on, your reply starts the run again; otherwise start it again "
              "yourself. The answers in the comments become part of the request.")


def assumptions_text(assumptions: list[str]) -> str:
    if not assumptions:
        return ""
    return ("Small points the request leaves open; use these defaults unless the code clearly says otherwise, "
            "and mention them in your summary:\n" + "\n".join(f"- {a}" for a in assumptions))
