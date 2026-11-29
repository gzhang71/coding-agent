"""Bug-finding without a bug report: an analyst agent reads the repo and writes bug reports, then a
reviewer agent checks each report (by reproducing it when it can) and rates its confidence.

Both reuse the normal agent loop, tools and policies. They report by writing a JSON file named
`scratch_*.json` at the repo root, which `RepoEnv.diff` never includes in a patch, and each runs
on a throwaway copy of the repo, so anything they edit is discarded.

    analyst  -> scratch_findings.json  [{"title", "description", "location", "evidence"}, ...]
    reviewer -> scratch_review.json    {"real", "reproduced", "confidence": "high"|"low",
                                        "reasoning", "repro"}

A finding counts as high confidence only if the reviewer says it is real and rates it high.
High-confidence findings are fixed and get a PR automatically; the rest wait for the user.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

from ..agent import AgentOptions, run_agent
from ..env import RepoEnv

FINDINGS_FILE = "scratch_findings.json"
REVIEW_FILE = "scratch_review.json"
MAX_TITLE, MAX_TEXT = 120, 4000

ANALYST_PROMPT = """You are a careful code auditor. Find real bugs in the repository you are given.

A real bug is code that produces wrong results, crashes, corrupts or loses data, or breaks its
documented or clearly intended contract on some input. Not bugs: style, missing features, missing
tests, performance, speculative "could be a problem" remarks, or anything you can't point to in
the code.

How to work:
1. Get an overview (find_files, the README, the main modules), then read the code that does real
   work: parsing, arithmetic, boundaries, error handling, state changes.
2. For each suspect, confirm it: read the call sites, and run a short command or a
   `scratch_*.py` script when you can. Prefer a few confirmed bugs over many guesses.
3. Do not modify the repository's source files or tests; this copy is discarded.
4. Write your findings to `scratch_findings.json` at the repo root, then call `submit`. It must be a
   JSON list (empty if you found nothing) of objects:
     {"title": "<one line>",
      "description": "<a bug report a developer can act on: what goes wrong, how to trigger it,
                       what was expected>",
      "location": "<path/to/file.py:function or line>",
      "evidence": "<what you ran or read that shows it, with the output>"}
Write the file before you run out of steps, even if it is incomplete.

Before each tool call, write one or two sentences on what you are checking and why."""

REVIEWER_PROMPT = """You review a bug report written by another agent about the repository you are
given. Decide whether it describes a real bug in the current code. Be skeptical: the report may be
wrong, overstated, or describe intended behaviour.

How to work:
1. Read the code the report points to and its callers, and check the documented behaviour.
2. Try to reproduce the bug: write `scratch_repro.py` that shows it, and run it. Make it check
   the expected behaviour (an `assert`, or exit non-zero) so it FAILS while the bug is there and
   would pass once it's fixed; printing a value isn't enough.
3. Do not modify the repository's source files or tests; this copy is discarded.
4. Write your verdict to `scratch_review.json` at the repo root, then call `submit`:
     {"real": true|false,
      "reproduced": true|false,
      "confidence": "high" | "low",
      "reasoning": "<two to five sentences>",
      "repro": "<the command you ran and what it printed, or why you couldn't reproduce it>"}
   Use "high" only if you reproduced the bug, or the code makes it unambiguous. Otherwise "low".
Write the file before you run out of steps.

Before each tool call, write one or two sentences on what you are checking and why."""


@dataclass
class _Prompt(AgentOptions):
    prompt: str = ""

    def system_prompt(self) -> str:
        return self.prompt


OnStep = Callable[[int, Any], None]


def _read_json(env: RepoEnv, path: str) -> Any:
    try:
        return json.loads(env.sandbox.read_file(path))
    except (FileNotFoundError, ValueError, OSError):
        return None


def _trace(trace: list | None, system: str, task: str, res) -> None:
    if trace is not None:
        trace.append({"system": system, "task": task, "steps": [asdict(st) for st in res.trajectory]})


def _text(v: Any, cap: int) -> str:
    return str(v or "").strip()[:cap]


def find_bugs(policy, env: RepoEnv, *, test_cmd: str, known_failing: list[str], max_findings: int,
              max_steps: int, on_step: OnStep | None = None, context: str = "",
              trace: list | None = None) -> list[dict]:
    """Run the analyst. Returns at most `max_findings` well-formed findings ([] if it wrote none).
    `context` is the repo's memory (repos.memory_text): its map, conventions and earlier notes.
    `trace`, when given, gets the episode appended (system, task, steps): RL uses it."""
    task = (f"Audit this repository for bugs. Report at most {max_findings}, most important first.\n\n"
            f"Run the test suite with: `{test_cmd}`")
    if known_failing:
        task += ("\n\nThese tests already fail and are handled separately; don't report them:\n"
                 + "\n".join(f"  - {t}" for t in known_failing[:50]))
    if context:
        task += "\n\n" + context
    res = run_agent(policy, env, task, None, max_steps, on_step=on_step,
                    options=_Prompt(prompt=ANALYST_PROMPT, step_notice=5))
    _trace(trace, ANALYST_PROMPT, task, res)
    raw = _read_json(env, FINDINGS_FILE)
    if isinstance(raw, dict):
        raw = raw.get("findings") or raw.get("bugs") or []
    out = []
    for f in raw if isinstance(raw, list) else []:
        if not isinstance(f, dict) or not _text(f.get("title"), 1) or not _text(f.get("description"), 1):
            continue
        out.append({"title": _text(f["title"], MAX_TITLE), "description": _text(f["description"], MAX_TEXT),
                    "location": _text(f.get("location"), 300), "evidence": _text(f.get("evidence"), MAX_TEXT)})
    return out[:max_findings]


def review_bug(policy, env: RepoEnv, finding: dict, *, test_cmd: str, max_steps: int,
               on_step: OnStep | None = None, trace: list | None = None) -> dict:
    """Run the reviewer on one finding. A missing or malformed verdict counts as low confidence."""
    task = (f"Bug report to review:\n\nTitle: {finding['title']}\nLocation: {finding.get('location') or '?'}\n\n"
            f"{finding['description']}\n\nReporter's evidence:\n{finding.get('evidence') or '(none)'}\n\n"
            f"Run the test suite with: `{test_cmd}`")
    res = run_agent(policy, env, task, None, max_steps, on_step=on_step,
                    options=_Prompt(prompt=REVIEWER_PROMPT, step_notice=5))
    _trace(trace, REVIEWER_PROMPT, task, res)
    raw = _read_json(env, REVIEW_FILE)
    if not isinstance(raw, dict):
        return {"real": None, "reproduced": False, "confidence": "low",
                "reasoning": "The reviewer did not write a verdict.", "repro": ""}
    real = raw.get("real") if isinstance(raw.get("real"), bool) else None
    conf = "high" if raw.get("confidence") == "high" and real is True else "low"
    return {"real": real, "reproduced": raw.get("reproduced") is True, "confidence": conf,
            "reasoning": _text(raw.get("reasoning"), MAX_TEXT), "repro": _text(raw.get("repro"), MAX_TEXT)}


def bug_report(finding: dict) -> str:
    """The finding as the bug report shown to the user and given to the fixing agent."""
    parts = [finding["description"]]
    if finding.get("location"):
        parts.append(f"Location: {finding['location']}")
    if finding.get("evidence"):
        parts.append(f"Evidence:\n{finding['evidence']}")
    return "\n\n".join(parts)
