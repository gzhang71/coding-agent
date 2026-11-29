"""Triage benchmark: does the agent build clear tickets and hold back vague ones?

    python scripts/make_triage_cases.py
    repo-fix triage-bench data/triage/demo_shop.jsonl --model claude-opus-5-5 --yes \\
        [--repo ~/code/repo-fix-demo-shop] [--backend docker] [--workers 4] [--label ...]

Each case is a ticket labelled clear or vague (scripts/make_triage_cases.py). The triage agent
(web/triage.py, the same call the web app makes, the ticket fenced as untrusted text) reads it next
to the repo at the case's commit and says clear or not, with questions and assumptions. Per case:

    right            clear ticket -> built (clear); vague ticket -> held back (not clear)
    on target        a vague ticket held back with at least one question matching one of its
                     open points (a pattern per topic): asking the wrong question doesn't help
    assumptions      what it would assume on a clear ticket (stated in the PR for review)

The summary: accuracy over all cases, clear tickets built, vague tickets held, questions on target,
questions and assumptions per ticket, and verdicts never written. Triage treats a missing verdict as
"clear" (a broken check mustn't block every run), so a model that runs out of steps looks like one
that waves vague tickets through; `vague_built_without_verdict` separates the two. The run is recorded in the run database as agent "triage"
(one row per case, resolved = right), so the backtest dashboard shows it.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Callable

from ..env import RepoEnv


def load_cases(path: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def request_text(case: dict) -> str:
    from ..web.tickets import Ticket

    return Ticket("linear", f"DEMO-{case['id']}", case["title"], case.get("description") or "").for_agent()


def on_target(questions: list[str], topics: list[dict]) -> list[str]:
    """The topics at least one question asks about."""
    return [t["name"] for t in topics if any(re.search(t["pattern"], q, re.I) for q in questions)]


def score(case: dict, verdict: dict) -> dict:
    clear = bool(verdict.get("clear"))
    qs = verdict.get("questions") or []
    hit = on_target(qs, case.get("topics") or []) if case["kind"] == "vague" and not clear else []
    return {"id": case["id"], "kind": case["kind"], "clear": clear, "right": clear == (case["kind"] == "clear"),
            "on_target": bool(hit) if case["kind"] == "vague" else None, "topics_hit": hit,
            "questions": qs, "assumptions": verdict.get("assumptions") or [], "error": verdict.get("error")}


def run_case(case: dict, policy_factory: Callable, repo: str, backend: str = "docker", image: str | None = None,
             max_steps: int = 12, triage_fn=None) -> dict:
    from ..web.triage import triage

    triage_fn = triage_fn or triage
    t0 = time.time()
    try:
        verdict = triage_fn(policy_factory, lambda: RepoEnv(repo, case.get("base_sha"), backend=backend, image=image),
                            request_text(case), max_steps=max_steps)
    except Exception as e:  # noqa: BLE001 - one case failing shouldn't sink the run
        return {"id": case["id"], "kind": case["kind"], "clear": None, "right": None, "on_target": None, "topics_hit": [],
                "questions": [], "assumptions": [], "error": f"{type(e).__name__}: {e}", "seconds": time.time() - t0}
    return {**score(case, verdict), "seconds": round(time.time() - t0, 1)}


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r["right"] is not None]
    clear = [r for r in ok if r["kind"] == "clear"]
    vague = [r for r in ok if r["kind"] == "vague"]
    pct = lambda n, d: round(100 * n / d, 1) if d else None
    return {"cases": len(results), "errors": len(results) - len(ok),
            "accuracy_pct": pct(sum(r["right"] for r in ok), len(ok)),
            "clear_built_pct": pct(sum(r["right"] for r in clear), len(clear)),
            "vague_held_pct": pct(sum(r["right"] for r in vague), len(vague)),
            "questions_on_target_pct": pct(sum(bool(r["on_target"]) for r in vague), len(vague)),
            "questions_per_held": round(sum(len(r["questions"]) for r in ok if not r["clear"])
                                        / max(1, sum(not r["clear"] for r in ok)), 2),
            "assumptions_per_built": round(sum(len(r["assumptions"]) for r in ok if r["clear"])
                                           / max(1, sum(bool(r["clear"]) for r in ok)), 2),
            # triage treats a missing verdict as "clear" (a broken check mustn't block every run), so
            # a model that never answers looks like one that waves everything through: count them
            "no_verdict": sum(bool(r.get("error")) for r in ok),
            "vague_built_without_verdict": sum(bool(r.get("error")) for r in vague if not r["right"])}


def cmd_triage_bench(a) -> int:
    from .. import policies
    from ..rundb import record_bench_from_args
    from .parallel import pmap

    cases = load_cases(a.cases)
    repo = str(Path(a.repo).expanduser())
    print(f"{len(cases)} case(s): {sum(c['kind'] == 'clear' for c in cases)} clear, "
          f"{sum(c['kind'] == 'vague' for c in cases)} vague; model {a.model}; repo {repo}")
    if not a.yes:
        print("dry run: this calls the model for every case (cached calls are free on reruns). Add --yes to run.")
        return 0
    factory = lambda: policies.make_policy(a.model)   # noqa: E731

    def one(case):
        r = run_case(case, factory, repo, a.backend, a.image, a.max_steps)
        print(json.dumps({k: r[k] for k in ("id", "kind", "clear", "right", "on_target")}), file=sys.stderr)
        return r

    results = pmap(one, cases, a.workers)
    summary = summarize(results)
    out = Path(a.out) / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"wrote {out / 'results.json'}")
    # a missing verdict is the triage agent's failure (scored as "clear"), not a broken run: keep it apart
    rows = [{"instance_id": r["id"], "resolved": r["right"], "difficulty": r["kind"],
             "error": r["error"] if r["right"] is None else None,
             "verdict_error": r["error"] if r["right"] is not None else None,
             "called": None if r["clear"] is None else ("clear" if r["clear"] else "vague"),
             "on_target": r["on_target"], "questions": len(r["questions"])} for r in results]
    record_bench_from_args(a, "triage", rows, summary, None, label=a.label, dataset=a.cases)
    return 0


def register(subparsers) -> None:
    from ..rundb import add_experiment_args

    s = subparsers.add_parser("triage-bench", help="benchmark for the triage agent: clear tickets built, vague ones held")
    s.add_argument("cases")
    s.add_argument("--model", default="claude-opus-5-5")
    s.add_argument("--repo", default="~/code/repo-fix-demo-shop", help="local clone the cases' commits are in")
    s.add_argument("--backend", choices=["docker", "local"], default="docker")
    s.add_argument("--image", default=None)
    s.add_argument("--max-steps", type=int, default=12)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", default="runs/triage")
    s.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    s.add_argument("--yes", action="store_true", help="actually run (calls the model)")
    add_experiment_args(s, agent_default="triage")
    s.set_defaults(fn=cmd_triage_bench)
