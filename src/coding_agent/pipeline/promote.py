"""Gate a newly trained adapter on held-out evals before switching to it.

    repo-fix promote --role coding --model accounts/me/models/r3 \\
        --before "r3 dev before" --after "r3 dev after" \\
        [--features-before "r3 feat before" --features-after "r3 feat after"] [--yes]
    repo-fix promote --role review --model accounts/me/models/r3-review \\
        --review-before runs/review_bench/r2/results.json --review-after runs/review_bench/r3/results.json [--yes]

Training rounds deploy the new adapter and evaluate it, but nothing stopped a worse one from
being switched in: the switch was a hand edit of configs/models.yaml. This reads the held-out
results already recorded (no model calls) and switches only when every check passes:

  coding  bug fixes on the dev split, and features on held-out feature instances if given: the
          forgetting gate for each (retention.gate: <= 5% of solved instances forgotten, accuracy
          not down, tool errors not up)
  review  the review benchmark on held-out seeded PRs (not the ones review RL trained on):
          false approvals stay at 0 (and never above the old adapter), recall drops at most
          --max-recall-drop points, noise on clean PRs rises at most --max-noise-rise per PR, and
          no more reviews fail to finish

Without --yes it reports and changes nothing. With --yes and a pass it writes the model into
student.serving (model_name for coding, review_model_name for review: the web app's
"student-review"), keeping the file's comments, and appends the decision to runs/promotions.jsonl
either way, so there's a record of what was switched in and why.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from .retention import forgetting_report, gate


def coding_checks(db, before: str, after: str, features_before: str | None = None,
                  features_after: str | None = None, **thresholds) -> tuple[list[str], dict[str, Any]]:
    """(reasons it fails, reports) from runs recorded in the run DB."""
    why, reports = [], {}
    pairs = [("bugs", before, after)]
    if features_before or features_after:
        if not (features_before and features_after):
            return ["give both --features-before and --features-after"], {}
        pairs.append(("features", features_before, features_after))
    for name, b, a in pairs:
        rb, ra = db.run(b), db.run(a)
        rep = forgetting_report(db.results(rb["run_id"]), db.results(ra["run_id"]),
                                db.episodes(rb["run_id"]), db.episodes(ra["run_id"]))
        reports[name] = rep
        why += [f"{name}: {r}" for r in gate(rep, **thresholds)]
    return why, reports


def review_checks(before: dict, after: dict, max_recall_drop: float = 5.0,
                  max_noise_rise: float = 0.5) -> list[str]:
    """`before` / `after` are review_bench summaries (results.json's "summary")."""
    why = []
    if not after.get("completed"):
        return ["the new adapter finished no benchmark reviews"]
    fa_a, fa_b = after.get("false_approve_pct") or 0, before.get("false_approve_pct") or 0
    if fa_a > 0:
        why.append(f"it approved {fa_a}% of buggy PRs (must be 0)" + (f"; the old one: {fa_b}%" if fa_b else ""))
    ra, rb = after.get("recall_pct"), before.get("recall_pct")
    if ra is not None and rb is not None and rb - ra > max_recall_drop:
        why.append(f"recall fell {rb}% -> {ra}% (more than {max_recall_drop:g} points)")
    na, nb = after.get("clean_noise_per_pr"), before.get("clean_noise_per_pr")
    if na is not None and nb is not None and na - nb > max_noise_rise:
        why.append(f"noise on clean PRs rose {nb} -> {na} comments per PR")
    if after.get("errors", 0) > before.get("errors", 0):
        why.append(f"{after['errors']} review(s) didn't finish (old adapter: {before.get('errors', 0)})")
    if before.get("cases") and after.get("cases") != before.get("cases"):
        why.append(f"the runs cover different cases ({before['cases']} vs {after.get('cases')}): compare like with like")
    return why


def set_serving(config: Path, key: str, value: str) -> None:
    """Set student.serving.<key> in the YAML file, keeping everything else (comments too)."""
    lines = config.read_text().splitlines(keepends=True)
    in_student = in_serving = False
    serving_at = indent = None
    for i, ln in enumerate(lines):
        if re.match(r"^student:\s*(#.*)?$", ln):
            in_student, in_serving = True, False
            continue
        if in_student and re.match(r"^\S", ln):
            in_student = in_serving = False
        if in_student and re.match(r"^  serving:\s*(#.*)?$", ln):
            in_serving, serving_at = True, i
            continue
        if in_serving and re.match(r"^  \S", ln):
            in_serving = False
        if in_serving:
            m = re.match(rf"^(\s+){re.escape(key)}:\s*([^#\n]*?)(\s*#.*)?$", ln.rstrip("\n"))
            if m:
                lines[i] = f"{m.group(1)}{key}: {value}{m.group(3) or ''}\n"
                config.write_text("".join(lines))
                return
            if indent is None and ln.strip() and not ln.lstrip().startswith("#"):
                indent = re.match(r"^(\s+)", ln).group(1)
    if serving_at is None:
        raise ValueError(f"{config} has no student.serving section")
    lines.insert(serving_at + 1, f"{indent or '    '}{key}: {value}\n")
    config.write_text("".join(lines))


def record(log: Path, entry: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps({"t": time.time(), **entry}) + "\n")


def cmd_promote(a) -> int:
    if a.role == "coding":
        if not (a.before and a.after):
            print("error: --role coding needs --before and --after (eval run labels on the dev split)", file=sys.stderr)
            return 2
        from ..rundb import RunDB
        db = RunDB(a.db)
        try:
            why, reports = coding_checks(db, a.before, a.after, a.features_before, a.features_after,
                                         max_forgotten_rate=a.max_forgotten_rate)
        except KeyError as e:
            print(f"error: {e.args[0]}", file=sys.stderr)
            return 2
        finally:
            db.close()
        for name, rep in reports.items():
            if rep["common"]:
                print(f"{name}: {rep['common']} instances, {rep['before']:.1%} -> {rep['after']:.1%}, "
                      f"forgot {len(rep['forgotten'])}/{rep['solved_before']}")
        key, evidence = "model_name", {"before": a.before, "after": a.after, "features_before": a.features_before,
                                       "features_after": a.features_after}
    else:
        if not (a.review_before and a.review_after):
            print("error: --role review needs --review-before and --review-after (review-bench results.json)",
                  file=sys.stderr)
            return 2
        sb = json.loads(Path(a.review_before).read_text())["summary"]
        sa = json.loads(Path(a.review_after).read_text())["summary"]
        why = review_checks(sb, sa, a.max_recall_drop, a.max_noise_rise)
        print(f"review: recall {sb.get('recall_pct')}% -> {sa.get('recall_pct')}%, false approvals "
              f"{sb.get('false_approve_pct')}% -> {sa.get('false_approve_pct')}%, clean noise "
              f"{sb.get('clean_noise_per_pr')} -> {sa.get('clean_noise_per_pr')}")
        key, evidence = "review_model_name", {"before": a.review_before, "after": a.review_after}
    entry = {"role": a.role, "model": a.model, "pass": not why, "reasons": why, **evidence}
    if why:
        print("FAIL: keeping the current model\n  - " + "\n  - ".join(why))
    elif not a.yes:
        print(f"PASS. Dry run: re-run with --yes to set student.serving.{key} = {a.model} in {a.config}")
        return 0
    else:
        set_serving(Path(a.config), key, a.model)
        print(f"PASS: student.serving.{key} = {a.model} in {a.config}")
    if a.yes:
        record(Path(a.log), {**entry, "applied": not why})
    return 0 if not why else 1


def register(subparsers) -> None:
    p = subparsers.add_parser("promote", help="switch to a new adapter only if it passes the held-out evals")
    p.add_argument("--role", choices=["coding", "review"], required=True)
    p.add_argument("--model", required=True, help="the new adapter's served model name")
    p.add_argument("--before", help="coding: eval run label of the current model on the dev split")
    p.add_argument("--after", help="coding: eval run label of the new model on the dev split")
    p.add_argument("--features-before", help="coding: run label on held-out feature instances, current model")
    p.add_argument("--features-after", help="coding: run label on held-out feature instances, new model")
    p.add_argument("--review-before", help="review: review-bench results.json of the current review model")
    p.add_argument("--review-after", help="review: review-bench results.json of the new review adapter")
    p.add_argument("--max-forgotten-rate", type=float, default=0.05)
    p.add_argument("--max-recall-drop", type=float, default=5.0, help="points")
    p.add_argument("--max-noise-rise", type=float, default=0.5, help="comments per clean PR")
    p.add_argument("--db", default=None)
    p.add_argument("--config", default="configs/models.yaml")
    p.add_argument("--log", default="runs/promotions.jsonl")
    p.add_argument("--yes", action="store_true", help="apply on a pass (and record the decision)")
    p.set_defaults(fn=cmd_promote)
