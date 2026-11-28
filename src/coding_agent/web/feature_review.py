"""Review agent for a feature before its PR opens: a second agent, one that didn't write the code,
reads the request and the diff in a sandbox with the change applied, and rates the risk.

It uses the PR review agent's output format and parser (review.py) but none of its GitHub steps:
there is no PR yet. Its result decides whether the PR may open automatically (jobs.blocks_auto_pr: no
blocking comments, risk not high) and goes into the PR description. It never edits the change.
"""
from __future__ import annotations

from typing import Any, Callable

from ..agent import run_agent
from ..env import RepoEnv
from .analysis import _Prompt, _read_json
from .review import REVIEW_FILE, SEVERITIES, ReviewRunner, diff_lines, merge_passes

FEATURE_REVIEW_PROMPT = """You review a change before it becomes a pull request. Another agent wrote it
to implement the request below; you did not write it. The repository is checked out with the change
applied. The task gives you the request, the diff, and what the tests and the repo's checks reported.

How to work:
1. Read the request, then the diff, then the code around each change and its callers. Run things
   when it helps (the tests, a scratch_*.py).
2. Check that the change does what the request asks, and nothing it shouldn't: wrong behaviour,
   missed cases from the request, broken callers, tests that don't really check the new behaviour,
   security issues, and violations of the repo's conventions. Don't comment on taste. Fewer,
   sharper comments beat many weak ones.
3. Do not modify repository files; this copy is discarded.
4. Write `scratch_pr_review.json` at the repo root, then call `submit`:
  {"intent": "<1-3 sentences on what the change does>",
   "summary": "<2-4 sentences for the PR description: does it do what was asked, and what to look at>",
   "comments": [{"path": "<file as in the diff>", "line": <line in the NEW version of the file>,
                 "body": "<the comment>", "severity": "blocking" | "suggestion" | "question" | "nit",
                 "claim": "bug" | "other", "evidence": "<for a bug claim: what you ran and what it showed>"}],
   "risk": "low" | "medium" | "high",
   "risk_reasons": ["<short reason>", ...],
   "checked": ["<what you read or ran>", ...]}
   "blocking" means it must not merge as is: only use it for problems you can point to. "low" risk
   means small, does what was asked, covered by tests, and safe to merge now.
Write the file before you run out of steps.

Before each tool call, write one or two sentences on what you are checking and why."""


def review_change(policy_factory: Callable[[], Any], env_factory: Callable[[], RepoEnv], request: str, patch: str,
                  facts: list[str], conventions: str = "", max_steps: int = 30,
                  on_step: Callable | None = None) -> dict:
    """Run the review agent on `patch`. Returns {"risk", "reasons", "summary", "comments",
    "blocking", "checked"}; raises RuntimeError when the agent writes no review."""
    parts = [f"The request:\n{request}", "What the automated checks found:\n" + "\n".join(f"- {f}" for f in facts)]
    if conventions:
        parts.append(conventions)
    parts.append(f"The diff:\n```diff\n{patch[:60000]}\n```" + ("\n(diff truncated)" if len(patch) > 60000 else ""))
    with env_factory() as env:
        env.apply_patch(patch)
        run_agent(policy_factory(), env, "\n\n".join(parts), None, max_steps, on_step=on_step,
                  options=_Prompt(prompt=FEATURE_REVIEW_PROMPT, step_notice=5))
        raw = _read_json(env, REVIEW_FILE)
    if not isinstance(raw, dict):
        raise RuntimeError("the review agent didn't write its review")
    m = merge_passes([ReviewRunner._parse(raw, diff_lines(patch), "general")])
    comments = sorted(m["comments"], key=lambda c: SEVERITIES.index(c["severity"]))
    return {"risk": m["risk"], "reasons": m["risk_reasons"], "summary": m["summary"], "checked": m["checked"],
            "comments": [{k: c[k] for k in ("path", "line", "body", "severity")} for c in comments],
            "blocking": sum(c["severity"] == "blocking" for c in comments)}
