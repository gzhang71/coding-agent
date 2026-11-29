"""What happened to the coding agent's PRs, as a training signal.

    repo-fix rl-outcomes --jobs runs/web --out runs/train/r3/outcome_batch.jsonl [--weight 0.3]

Every fix or feature the web app turned into a PR left its episode in the run's folder
(trajectory-<bug>-fix.json, and -revision.json when it addressed a review). The server checks those
PRs every 30 minutes (JobRunner.sync_prs). This turns the settled ones into records in rl-rollouts'
format:

    merged                 +1   people kept the change
    closed without merging -1   they didn't
    reverted               -1   merged, then reverted on the base branch within 14 days

Rewards are centred on their mean and scaled by --weight (advantage = weight * (r - mean)), as for
the review agent's real outcomes (rl_review.outcome_records). The episodes came from whatever model
ran at the time, so this is off-policy: it reweights real work toward what people merged, as a
smaller term next to the on-policy GRPO batch. Pass the file as a second --data to train-rl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .rl import write_batch
from .rl_review import to_record

REWARD = {"merged": 1.0, "closed": -1.0, "reverted": -1.0}


def settled(jobs_dir: Path) -> list[tuple[dict, dict, list[dict]]]:
    """(job, bug, trajectories) for each bug whose PR was merged or closed and whose episode was saved."""
    out = []
    for p in sorted(Path(jobs_dir).glob("*/job.json")):
        try:
            job = json.loads(p.read_text())
        except ValueError:
            continue
        for bug in job.get("bugs", []):
            if (bug.get("pr") or {}).get("state") not in REWARD:
                continue
            trajs = []
            for name in ("fix", "revision"):
                t = p.parent / f"trajectory-{bug['id']}-{name}.json"
                if t.exists():
                    try:
                        trajs.append(json.loads(t.read_text()))
                    except ValueError:
                        pass
            if trajs:
                out.append((job, bug, trajs))
    return out


def outcome_records(jobs_dir: Path, weight: float = 0.3) -> list[dict]:
    rows = settled(jobs_dir)
    if not rows:
        return []
    rewards = [REWARD[b["pr"]["state"]] for _, b, _ in rows]
    mean = sum(rewards) / len(rewards)
    recs = []
    for (job, bug, trajs), r in zip(rows, rewards):
        adv = weight * (r - mean)
        for t in trajs:
            recs.append(to_record(t, f"pr:{job['id']}:{bug['id']}", r, adv, adv, {
                "agent": "coding", "kind": t.get("kind"), "off_policy": True,
                "reward_breakdown": {"pr": bug["pr"].get("url"), "outcome": bug["pr"]["state"]}}))
    return recs


def cmd_rl_outcomes(a) -> int:
    recs = outcome_records(Path(a.jobs), a.weight)
    rows = settled(Path(a.jobs))
    merged = sum(b["pr"]["state"] == "merged" for _, b, _ in rows)
    print(f"{len(rows)} settled PR(s): {merged} merged and kept, {len(rows) - merged} closed unmerged or reverted",
          file=sys.stderr)
    if len(rows) and merged in (0, len(rows)):
        print("every outcome is the same, so every advantage is 0: nothing to learn from yet", file=sys.stderr)
    write_batch(recs, a.out)
    print(f"wrote {len(recs)} record(s) to {a.out}")
    return 0


def register(subparsers) -> None:
    r = subparsers.add_parser("rl-outcomes", help="off-policy RL records from the coding agent's merged / closed PRs")
    r.add_argument("--jobs", default="runs/web", help="the web app's runs folder")
    r.add_argument("--out", default="runs/rl/outcome_batch.jsonl")
    r.add_argument("--weight", type=float, default=0.3)
    r.set_defaults(fn=cmd_rl_outcomes)
