"""RL for the PR review agent: grouped review rollouts on seeded PRs, plus real review outcomes.

    repo-fix rl-review-rollouts data/review_bench/demo_shop.jsonl --model student --group-size 4 \\
        --out runs/train/r1/review_batch.jsonl [--outcomes runs/web/reviews --outcome-weight 0.3] --yes

Seeded PRs (the review benchmark's cases: a planted bug, or clean) give a verifiable reward. Each
case is reviewed `group-size` times end to end by the real ReviewRunner (sandbox tests, checks,
reviewer, verifier) against a fake GitHub, so nothing is posted. Per review:

    buggy PR   +catch      a non-nit comment lands on the planted bug (review_bench.score)
               false_approve   the review would APPROVE it: the outcome that must never happen
               off_target  per blocking / suggestion comment that misses every planted bug (capped),
                           so spraying comments to land a catch doesn't pay
    clean PR   +clean_approve  it would approve
               noise       per blocking / suggestion comment (capped), extra for blocking
    any        unconfirmed  per bug claim the verifier couldn't demonstrate

Advantages are group-relative (GRPO), as for the coding agent. The trained turns are the reviewer
passes (the agent that reads the PR and writes the review), saved by ReviewRunner as
trajectory-<pass>.json with the exact system prompt and task it saw.

Real outcomes (`--outcomes`) add a smaller, off-policy term from reviews you posted on real PRs:
the share of its comments whose code changed afterwards (+1), replied to (+½), resolved with no
change there (+¼) or left open (-½), centred on the
mean and scaled by `--outcome-weight`. Those reviews were written by whichever model you used, so
this works like advantage-weighted imitation of the reviews that landed well.

Records use the same format as rl-rollouts (messages, loss_mask, advantage_grpo), so
`scripts/train_lora.py --objective pg` trains the review adapter on them.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..schema import Action, Demo, Step
from .rl import grpo_advantages, rloo_advantages, write_batch


@dataclass
class ReviewRewardConfig:
    catch: float = 1.0
    false_approve: float = -2.0
    clean_approve: float = 0.5
    noise: float = -0.2          # per blocking / suggestion comment on a clean PR
    max_noise: int = 3
    clean_blocking: float = -0.3  # extra per blocking comment on a clean PR
    unconfirmed: float = -0.1     # per bug claim the verifier couldn't demonstrate
    off_target: float = -0.15     # per blocking / suggestion comment on a buggy PR that misses every planted bug


def seeded_reward(case: dict, score: dict, comments: list[dict], cfg: ReviewRewardConfig | None = None
                  ) -> tuple[float, dict[str, Any]]:
    """`score` is review_bench.score(case, review)."""
    cfg = cfg or ReviewRewardConfig()
    approved = score.get("event") == "APPROVE"
    unconfirmed = sum(c.get("verified") is False for c in comments)
    off_target = score.get("off_target") or 0
    bd = {"kind": case["kind"], "approved": approved, "caught": score.get("caught"), "noise": score.get("noise", 0),
          "blocking": score.get("blocking", 0), "unconfirmed": unconfirmed, "off_target": off_target}
    if case["kind"] == "buggy":
        # off-target comments cost something, so spraying comments to land a catch doesn't pay: with the
        # default weights, the catch is still worth it up to a cap (max_noise) of misses
        r = ((cfg.catch if score.get("caught") else 0.0) + (cfg.false_approve if approved else 0.0)
             + cfg.off_target * min(off_target, cfg.max_noise))
    else:
        r = ((cfg.clean_approve if approved else 0.0) + cfg.noise * min(score.get("noise", 0), cfg.max_noise)
             + cfg.clean_blocking * score.get("blocking", 0))
    r += cfg.unconfirmed * unconfirmed
    bd["total"] = round(r, 4)
    return bd["total"], bd


def outcome_reward(outcome: dict | None) -> float | None:
    """From ReviewRunner.outcome(), averaged over threads: addressed (the code under the comment
    changed afterwards) +1, replied to +0.5, resolved without a change there +0.25 (often "won't
    fix"), still open -0.5. Outcomes checked before the code check existed count resolved as +1."""
    threads = (outcome or {}).get("threads") or []
    if not threads:
        return None
    pts = {"addressed": 1.0, "resolved": 0.25 if (outcome or {}).get("code_checked") else 1.0,
           "replied": 0.5, "open": -0.5}
    return sum(pts.get(t.get("status"), 0.0) for t in threads) / len(threads)


# ---- trajectories -> records ---------------------------------------------------------------------
def trajectories(review_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(review_dir).glob("trajectory-*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return out


def to_record(traj: dict, group_id: str, reward: float, adv_grpo: float, adv_rloo: float, extra: dict) -> dict:
    """One reviewer pass as a chat record; only its own (assistant) turns are trained."""
    from ..sft import render_messages

    steps = [Step(s["thought"], Action(**s["action"]), s["observation"]) for s in traj["steps"]]
    demo = Demo(instance_id=group_id, repo="", base_commit=None, problem_statement=traj["task"],
                test_cmd=traj.get("test_cmd") or "",
                test_patch="", FAIL_TO_PASS=[], PASS_TO_PASS=[], patch="", trajectory=steps)
    msgs = render_messages(demo, system_prompt=traj["system"])
    return {"instance_id": group_id, "group_id": group_id, "agent": extra.pop("agent", "review"), "pass": traj["pass"],
            "messages": msgs, "loss_mask": [m["role"] == "assistant" for m in msgs], "reward": reward,
            "advantage_grpo": adv_grpo, "advantage_rloo": adv_rloo, **extra}


# ---- seeded rollouts -----------------------------------------------------------------------------
def review_once(case: dict, out: Path, model: str, policy_factory: Callable, backend: str, passes: list[str],
                verify: bool, max_steps: int, k: int):
    """One end-to-end review of a seeded PR (nothing posted). Returns (review, runner)."""
    from ..web.feedback import FeedbackStore
    from ..web.review import ReviewConfig, ReviewRunner, ReviewStore, TERMINAL
    from ..web.review_bench import BenchForge, build_remote
    from ..web.voice import VoiceStore

    work = out / "_work" / f"{case['id']}-{k}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    remote = build_remote(case, work, out / "_repos")
    runner = ReviewRunner(ReviewStore(out / "reviews"), backend=backend, voice=VoiceStore(out / "voice.json"),
                          feedback=FeedbackStore(out / "feedback.json"), policy_factory=policy_factory,
                          forge_factory=lambda ref, wd: BenchForge(remote, case, wd))
    r = runner.submit(ReviewConfig(pr_url=case["_url"], model=model, mode="draft", passes=passes, verify=verify,
                                   profile=True, max_steps=max_steps))
    while r.status not in TERMINAL:
        time.sleep(0.2)
    return r, runner


def seeded_rollouts(cases: list[dict], out: Path, *, model: str, policy_factory: Callable, group_size: int = 4,
                    backend: str = "docker", passes: list[str] | None = None, verify: bool = True,
                    max_steps: int = 40, cfg: ReviewRewardConfig | None = None, workers: int = 1,
                    on_group: Callable | None = None) -> list[dict]:
    from ..web.review_bench import repo_name, score
    from .parallel import pmap

    out = Path(out).resolve()
    (out / "_repos").mkdir(parents=True, exist_ok=True)
    import subprocess
    for i, case in enumerate(cases, 1):
        case["_url"] = f"https://github.com/bench/{repo_name(case)}/pull/{i}"
        src = out / "_repos" / repo_name(case)
        if not src.exists():
            subprocess.run(["git", "clone", "--quiet", case["repo"], str(src)], check=True)

    def group(case: dict) -> list[dict]:
        runs = [review_once(case, out, model, policy_factory, backend, passes or ["general"], verify, max_steps, k)
                for k in range(group_size)]
        scored = []
        for r, runner in runs:
            if r.status not in ("ready", "posted"):
                continue
            reward, bd = seeded_reward(case, score(case, r), r.comments, cfg)
            scored.append((r, runner, reward, bd))
        rewards = [x[2] for x in scored]
        recs = []
        if len(set(rewards)) > 1:                      # a group that all ties gives no gradient
            for (r, runner, reward, bd), ag, ar in zip(scored, grpo_advantages(rewards), rloo_advantages(rewards)):
                for t in trajectories(runner.store.dir(r)):
                    recs.append(to_record(t, f"review:{case['id']}", reward, ag, ar, {"reward_breakdown": bd}))
        if on_group:
            on_group(case, rewards, bool(recs))
        return recs

    return [rec for recs in pmap(group, cases, workers) for rec in recs]


def outcome_records(reviews_dir: Path, weight: float = 0.3) -> list[dict]:
    """Off-policy records from real, posted reviews with an outcome: advantage = weight * (r - mean r)."""
    from ..web.review import ReviewStore

    store = ReviewStore(Path(reviews_dir))
    rows = []
    for r in store.list():
        rew = outcome_reward(getattr(r, "outcome", None))
        trajs = trajectories(store.dir(r))
        if rew is not None and trajs:
            rows.append((r, rew, trajs))
    if not rows:
        return []
    mean = sum(x[1] for x in rows) / len(rows)
    return [to_record(t, f"outcome:{r.id}", rew, weight * (rew - mean), weight * (rew - mean),
                      {"reward_breakdown": {"outcome": r.outcome.get("resolved"), "threads": len(r.outcome["threads"])},
                       "off_policy": True})
            for r, rew, trajs in rows for t in trajs]


def cmd_rl_review_rollouts(a) -> int:
    from .. import policies
    from ..web.review_bench import load_cases

    cases = load_cases(a.cases) if a.cases else []
    print(f"{len(cases)} seeded PR(s) x {a.group_size} reviews; model {a.model}"
          + (f"; outcomes from {a.outcomes} (weight {a.outcome_weight})" if a.outcomes else ""))
    if cases and not a.yes:
        print("dry run: this calls the model for every review (cached calls are free on reruns). Add --yes to run.")
        return 0
    records = []
    if cases:
        def report(case, rewards, kept):
            print(json.dumps({"case": case["id"], "kind": case["kind"], "rewards": rewards, "kept": kept}), file=sys.stderr)
        records += seeded_rollouts(cases, Path(a.work), model=a.model, group_size=a.group_size, backend=a.backend,
                                   policy_factory=lambda model: policies.make_policy(model, a.temperature),
                                   passes=["correctness", "tests", "security"] if a.thorough else ["general"],
                                   verify=not a.no_verify, max_steps=a.max_steps, workers=a.workers, on_group=report)
    if a.outcomes:
        out = outcome_records(Path(a.outcomes), a.outcome_weight)
        print(f"{len(out)} record(s) from real review outcomes", file=sys.stderr)
        records += out
    write_batch(records, a.out)
    print(f"wrote {len(records)} review record(s) to {a.out}")
    return 0


def register(subparsers) -> None:
    r = subparsers.add_parser("rl-review-rollouts", help="RL batches for the PR review agent (seeded PRs + real outcomes)")
    r.add_argument("cases", nargs="?", default=None, help="seeded PR cases (review benchmark JSONL)")
    r.add_argument("--model", default="student")
    r.add_argument("--group-size", type=int, default=4)
    r.add_argument("--temperature", type=float, default=0.8, help="sampling temperature, so a group's reviews differ")
    r.add_argument("--out", default="runs/rl/review_batch.jsonl")
    r.add_argument("--work", default="runs/rl/review_work")
    r.add_argument("--backend", choices=["docker", "local"], default="docker")
    r.add_argument("--thorough", action="store_true")
    r.add_argument("--no-verify", action="store_true")
    r.add_argument("--max-steps", type=int, default=40)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--outcomes", default=None, help="the web app's reviews dir (e.g. runs/web/reviews)")
    r.add_argument("--outcome-weight", type=float, default=0.3)
    r.add_argument("--yes", action="store_true", help="actually run (calls the model)")
    r.set_defaults(fn=cmd_rl_review_rollouts)
