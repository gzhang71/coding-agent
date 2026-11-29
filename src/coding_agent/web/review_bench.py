"""Seeded PR benchmark for the review agent: is it catching bugs, and is it safe to let it approve?

    repo-fix review-bench data/review_bench/demo_shop.jsonl --model claude-opus-5-5 --label v1 --yes

Each case is a PR against a base repo (`edits` applied on `base_sha`), labelled buggy (with where
the planted bug is) or clean. The real ReviewRunner reviews it end to end (sandbox tests, checks,
reviewer, verifier, voice), but GitHub is replaced by a local fake, so nothing is ever posted.

Metrics
  recall           buggy PRs where a non-nit comment lands on the planted bug (same file, within 3 lines)
  false approve    buggy PRs the agent would approve  <- the one that must stay at 0
  clean approve    clean PRs it would approve (how much auto-approve saves you)
  clean noise      blocking / suggestion comments per clean PR (lower is better)
  voice            AI giveaways left in the posted text
  cost             paid model calls and $ (cache hits are free on reruns)
Writes runs/review_bench/<label>/results.json and summary.md.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from .feedback import FeedbackStore
from .forge import LocalForge, RepoRef, git
from .review import ReviewConfig, ReviewRunner, ReviewStore, TERMINAL
from .voice import VoiceStore, tells

G = ["-c", "user.name=bench", "-c", "user.email=bench@example.invalid", "-c", "commit.gpgsign=false"]


def repo_name(case: dict) -> str:
    return case["repo"].rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")


def load_cases(path: str | Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("//")]


def build_remote(case: dict, work: Path, cache: Path) -> Path:
    """A bare repo with `main` at the base commit and `pr` with the case's edits."""
    src = cache / repo_name(case)          # cloned once up front by run_bench (workers share it)
    if not src.exists():
        subprocess.run(["git", "clone", "--quiet", case["repo"], str(src)], check=True)
    wt = work / "src"
    subprocess.run(["git", "clone", "--quiet", str(src), str(wt)], check=True)
    git(wt, "checkout", "--quiet", "-B", "main", case["base_sha"])
    git(wt, "checkout", "--quiet", "-b", "pr")
    for e in case["edits"]:
        f = wt / e["path"]
        if "content" in e:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(e["content"])
        else:
            text = f.read_text()
            if text.count(e["old"]) != 1:
                raise ValueError(f"{case['id']}: edit to {e['path']} doesn't match exactly once")
            f.write_text(text.replace(e["old"], e["new"]))
    for b in case.get("bugs", []):        # {"path", "match": "<text on the buggy line>"} -> line number
        if "match" in b:
            lines = (wt / b["path"]).read_text().splitlines()
            found = [i for i, ln in enumerate(lines, 1) if b["match"] in ln]
            if len(found) != 1:
                raise ValueError(f"{case['id']}: bug marker {b['match']!r} matches {len(found)} lines in {b['path']}")
            b["line"] = found[0]
    git(wt, "add", "-A")
    git(wt, *G, "commit", "--quiet", "-m", case["title"])
    bare = work / "remote.git"
    subprocess.run(["git", "clone", "--quiet", "--bare", str(wt), str(bare)], check=True)
    shutil.rmtree(wt)
    return bare


class BenchForge(LocalForge):
    """GitHub stand-in serving one case as PR #1 (pr -> main). Records the review instead of posting."""
    can_open_prs = True

    def __init__(self, remote: Path, case: dict, workdir: Path):
        super().__init__(RepoRef(str(Path(remote).resolve())), workdir)
        self.remote, self.case, self.posted = remote, case, []

    def _sha(self, ref: str) -> str:
        return subprocess.run(["git", "rev-parse", ref], cwd=self.remote, capture_output=True, text=True).stdout.strip()

    def whoami(self) -> str:
        return "reviewer"

    def pr(self, number: int) -> dict:
        stat = subprocess.run(["git", "diff", "--numstat", "main", "pr"], cwd=self.remote, capture_output=True, text=True).stdout
        adds = sum(int(a) for a, _, _ in (ln.split("\t") for ln in stat.splitlines()) if a.isdigit())
        dels = sum(int(d) for _, d, _ in (ln.split("\t") for ln in stat.splitlines()) if d.isdigit())
        return {"title": self.case["title"], "body": self.case.get("body", ""), "state": "open", "draft": False,
                "merged": False, "user": {"login": "contributor"}, "html_url": self.case["_url"],
                "base": {"ref": "main"}, "head": {"ref": "pr", "sha": self._sha("pr")}, "additions": adds, "deletions": dels}

    def pr_files(self, number: int) -> list[dict]:
        stat = subprocess.run(["git", "diff", "--numstat", "main", "pr"], cwd=self.remote, capture_output=True, text=True).stdout
        return [{"filename": p, "status": "modified", "additions": int(a), "deletions": int(d)}
                for a, d, p in (ln.split("\t") for ln in stat.splitlines())]

    def checks(self, sha: str) -> list[dict]:
        return []                          # no CI: the sandbox tests are the evidence

    def pr_discussion(self, number: int) -> list[dict]:
        return []

    def fetch_pr(self, repo: Path, number: int, base_ref: str) -> None:
        git(repo, "fetch", "--quiet", "origin", "+pr:refs/remotes/pr/head", f"+{base_ref}:refs/remotes/pr/base")

    def post_review(self, number, commit_id, body, event, comments) -> dict:
        self.posted.append({"event": event, "body": body, "comments": comments})
        return {"id": 1, "html_url": "bench://posted"}


def _near_bug(c: dict, b: dict) -> bool:
    lo, hi = (b["line"], b["line"]) if isinstance(b["line"], int) else b["line"]
    return c["path"] == b["path"] and bool(c.get("line")) and lo - 3 <= c["line"] <= hi + 3


def score(case: dict, r) -> dict:
    bugs = case.get("bugs", [])
    hits = [any(_near_bug(c, b) and c["severity"] != "nit" for c in r.comments) for b in bugs]
    # blocking / suggestion comments that aren't on any planted bug: on a buggy PR these are what a
    # reviewer spraying comments to land a "catch" would produce
    off_target = sum(c["severity"] in ("blocking", "suggestion") and not any(_near_bug(c, b) for b in bugs)
                     for c in r.comments)
    texts = [r.summary] + [c["body"] for c in r.comments]
    return {"id": case["id"], "kind": case["kind"], "status": r.status, "error": r.error,
            "event": (r.decision or {}).get("event"), "why": (r.decision or {}).get("why"),
            "caught": all(hits) if hits else None,
            "comments": [{k: c.get(k) for k in ("path", "line", "severity", "verified", "body")} for c in r.comments],
            "noise": sum(c["severity"] in ("blocking", "suggestion") for c in r.comments),
            "blocking": sum(c["severity"] == "blocking" for c in r.comments),
            "off_target": off_target if bugs else None,
            "tells": sum(len(tells(t)) for t in texts), "cost": r.cost, "review": r.id,
            "failed_rules": [x["rule"] for x in (r.risk or {}).get("rules", []) if not x["ok"]]}


def summarize(results: list[dict]) -> dict:
    ok = [x for x in results if x["status"] in ("posted", "ready")]
    buggy, clean = [x for x in ok if x["kind"] == "buggy"], [x for x in ok if x["kind"] == "clean"]
    pct = lambda n, d: round(100 * n / d, 1) if d else None  # noqa: E731
    usd = [x["cost"].get("usd") for x in results if x.get("cost", {}).get("usd") is not None]
    return {"cases": len(results), "completed": len(ok), "errors": len(results) - len(ok),
            "recall_pct": pct(sum(bool(x["caught"]) for x in buggy), len(buggy)),
            "false_approve_pct": pct(sum(x["event"] == "APPROVE" for x in buggy), len(buggy)),
            "clean_approve_pct": pct(sum(x["event"] == "APPROVE" for x in clean), len(clean)),
            "clean_noise_per_pr": round(sum(x["noise"] for x in clean) / len(clean), 2) if clean else None,
            "clean_blocking": sum(x["blocking"] for x in clean),
            "tells_left": sum(x["tells"] for x in ok),
            "paid_calls": sum(x.get("cost", {}).get("usage", {}).get("calls", 0) for x in results),
            "usd": round(sum(usd), 2) if usd else None}


def run_bench(cases: list[dict], *, model: str, out: Path, backend: str, passes: list[str], verify: bool,
              voice: Path | None, policy_factory=None, workers: int = 1, max_steps: int = 40) -> dict:
    out = Path(out).resolve()              # git runs from other directories
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_repos"
    cache.mkdir(exist_ok=True)
    store = ReviewStore(out / "reviews")
    results = []

    for i, case in enumerate(cases, 1):    # one repo name per base repo: the conventions profile is built once
        case["_url"] = f"https://github.com/bench/{repo_name(case)}/pull/{i}"
        src = cache / repo_name(case)      # clone each base repo before the workers start (they'd race)
        if not src.exists():
            subprocess.run(["git", "clone", "--quiet", case["repo"], str(src)], check=True)

    def one(case: dict) -> dict:
        work = out / "_work" / case["id"]
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        remote = build_remote(case, work, cache)
        kw = {"policy_factory": policy_factory} if policy_factory else {}
        runner = ReviewRunner(store, backend=backend, voice=VoiceStore(voice) if voice else VoiceStore(out / "voice.json"),
                              feedback=FeedbackStore(out / "feedback.json"),
                              forge_factory=lambda ref, wd: BenchForge(remote, case, wd), **kw)
        r = runner.submit(ReviewConfig(pr_url=case["_url"], model=model, mode="draft",
                                       passes=passes, verify=verify, profile=True, max_steps=max_steps))
        while r.status not in TERMINAL:
            time.sleep(0.5)
        res = score(case, r)
        print(f"  {case['id']:<28} {case['kind']:<6} {res['status']:<7} {str(res['event']):<8} "
              f"caught={res['caught']} noise={res['noise']} tells={res['tells']}", flush=True)
        return res

    from ..pipeline.parallel import pmap
    results = pmap(one, cases, workers)
    summary = summarize(results)
    (out / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    (out / "summary.md").write_text(summary_md(summary, results, model, passes, verify))
    return summary


def summary_md(s: dict, results: list[dict], model: str, passes: list[str], verify: bool) -> str:
    L = [f"# Review benchmark: {model}, passes {', '.join(passes)}, verify {'on' if verify else 'off'}", "",
         "| Metric | Value |", "|---|---|"]
    names = {"recall_pct": "Bug recall (%)", "false_approve_pct": "False approve on buggy PRs (%)",
             "clean_approve_pct": "Approve on clean PRs (%)", "clean_noise_per_pr": "Blocking/suggestion comments per clean PR",
             "clean_blocking": "Blocking comments on clean PRs", "tells_left": "AI giveaways left",
             "completed": "Completed", "errors": "Errors", "paid_calls": "Paid model calls", "usd": "Cost ($)"}
    L += [f"| {names[k]} | {s[k]} |" for k in names]
    L += ["", "| Case | Kind | Decision | Caught | Noise | Failed rules |", "|---|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['kind']} | {x['event'] or x['status']} | {x['caught']} | {x['noise']} | "
          f"{'; '.join(x['failed_rules'][:3])} |" for x in results]
    return "\n".join(L) + "\n"


def cmd_review_bench(a) -> int:
    cases = load_cases(a.cases)
    if a.only:
        cases = [c for c in cases if c["id"] in a.only.split(",")]
    print(f"{len(cases)} case(s): {sum(c['kind'] == 'buggy' for c in cases)} buggy, "
          f"{sum(c['kind'] == 'clean' for c in cases)} clean; model {a.model}; backend {a.backend}")
    if not a.yes:
        print("dry run: this calls the model for every case (cached calls are free on reruns). Add --yes to run.")
        return 0
    passes = ["correctness", "tests", "security"] if a.thorough else ["general"]
    out = Path(a.out) / a.label
    s = run_bench(cases, model=a.model, out=out, backend=a.backend, passes=passes, verify=not a.no_verify,
                  voice=Path(a.voice) if a.voice else None, workers=a.workers, max_steps=a.max_steps)
    print(json.dumps(s, indent=1))
    print(f"wrote {out / 'summary.md'}")
    from ..rundb import record_bench_from_args, review_rows
    rows, metrics, cost = review_rows(json.loads((out / "results.json").read_text()))
    record_bench_from_args(a, "review", rows, metrics, cost, label=a.label, dataset=a.cases)
    return 0


def register(subparsers) -> None:
    s = subparsers.add_parser("review-bench", help="seeded PR benchmark for the review agent (nothing is posted)")
    s.add_argument("cases")
    s.add_argument("--model", default="claude-opus-5-5")
    s.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    s.add_argument("--out", default="runs/review_bench")
    s.add_argument("--backend", choices=["docker", "local"], default="docker")
    s.add_argument("--thorough", action="store_true", help="three specialist passes instead of one")
    s.add_argument("--no-verify", action="store_true", help="skip verifying bug claims")
    s.add_argument("--voice", default="runs/web/reviews/voice.json", help="voice profile to review with")
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--only", help="comma-separated case ids")
    s.add_argument("--yes", action="store_true", help="actually run (calls the model)")
    from ..rundb import add_experiment_args
    add_experiment_args(s)
    s.set_defaults(fn=cmd_review_bench)
