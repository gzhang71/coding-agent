"""RL for the bug-finding agents (the analyst and the skeptic) on planted bugs.

    repo-fix bugfind-cases data/repos/shop --out data/bugfind/shop.jsonl [--rev HEAD] [--max-cases 20]
        [--test-cmd ...] [--backend docker] [--image IMAGE]
    repo-fix rl-bugfind-rollouts data/bugfind/shop.jsonl --model student --group-size 4 \\
        --out runs/train/r1/bugfind_batch.jsonl --yes
    repo-fix rl-bugfind-rollouts data/bugfind/shop.jsonl --model claude-opus-5-5 --eval --yes   # benchmark

Cases. The analyst's job is finding bugs the tests miss, so a case is the repo at a commit with one
small bug planted in its source (the same mutations as `review-cases`: a flipped comparison, an
off-by-one, and/or, ...). A mutation is kept only if the test suite catches it, so it's a real bug,
and the test files that catch it are deleted from the agent's copy: the suite passes, as it would
for a bug nobody has a test for. The planted state is committed as the sandbox's only commit, so
`git diff` / `git log` show nothing. Each case records the bug's path, line and enclosing function.

Rewards (the analyst writes reports; the skeptic rates one report at a time, as in the web app):

    analyst   +1      a report that points at the planted bug (its file, and a line within 3 or the
                      enclosing function), once per bug; repeats of it count nothing
              -0.3    per other report the skeptic couldn't reproduce: guessing doesn't pay
               0      another report the skeptic reproduced: maybe a real bug we didn't plant
    skeptic   +1      rates the planted bug's report high (it would be fixed and get a PR)
              -0.5    rates it low or not real: a missed bug
              -1      rates another report high: a false alarm opens a PR, so it costs more
                      than a miss ... unless its reproduction shows the bug already existed (0)
              +0.25   rates another report low

Which reports are "the planted bug" is decided by the text (path + line / function) and, more
reliably, by the skeptic's own reproduction script (scratch_repro.py): run on the planted code and
on the original code, a script that fails on the planted code (a real failure, not an import or
syntax error) and passes on the original reproduced the planted bug, so a vague report it confirms
counts as the planted one. Not a report that points at other files: then the skeptic reproduced a
different bug than the one it was asked about, and that isn't evidence for the report. A script that
fails on both shows a bug that was already there: the skeptic isn't punished for calling it real.

Rollouts: per case, `group-size` analyst runs (one GRPO group); each report is reviewed once by
the skeptic (its verdict feeds the analyst's reward). Then up to `skeptic-reports` of those reports
(the planted one first, if found) are reviewed `skeptic-group` times in all: one skeptic group per
report. Groups whose rewards all tie are dropped. Records use rl-rollouts' format, with "agent":
"analyst" or "skeptic", so `train_lora.py --objective pg` trains them.

--eval runs each case once and prints the benchmark: recall (runs that found the planted bug),
reports and unreproduced reports per run, and the skeptic's hit rate on planted bugs, false alarms,
pre-existing bugs it confirmed (reproduced on the original code too), and auto-fix precision: real
bugs (planted or pre-existing) among the reports it rates high, which is what auto-fix acts on.
Text matching alone can't tell the planted bug from another real bug next to it; a reproduction
that fails on the original code too settles it as pre-existing.
"""
from __future__ import annotations

import json
import random
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..env import RepoEnv, is_test_path
from .review_cases import DEFAULT_TEST_CMD, _git, language, mutants, run_tests

LINE_TOL = 3
_PATH = re.compile(r"([\w./@-]+\.(?:py|jsx?|tsx?|mjs|cjs|mts|cts))\b(?:[:#]L?(\d+))?")
_LINE = re.compile(r"\b(?:lines?|L)\s*(\d+)")
_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)")
_JS_DEF = [re.compile(r"\bfunction\s*\*?\s*(\w+)\s*\("),
           re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>|\w+\s*=>)"),
           re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|async\s+)*(?!if\b|for\b|while\b|switch\b|catch\b|return\b)(\w+)\s*\([^)]*\)\s*(?::\s*[\w<>\[\]|, ]+)?\s*\{")]
_TRIVIAL = re.compile(r"\b(ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError|"
                      r"Cannot find module|ReferenceError|ERR_MODULE_NOT_FOUND)\b")
GIT_ID = ["-c", "user.name=repofix", "-c", "user.email=repofix@localhost", "-c", "commit.gpgsign=false"]


# ---- cases ---------------------------------------------------------------------------------------
def enclosing_function(text: str, line: int, lang: str) -> str | None:
    """The function the line is in: the nearest definition at or above it."""
    lines = text.splitlines()
    for i in range(min(line, len(lines)) - 1, -1, -1):
        ln = lines[i]
        if lang == "py":
            m = _PY_DEF.match(ln)
            if m:
                return m.group(1)
        else:
            for pat in _JS_DEF:
                m = pat.search(ln)
                if m:
                    return m.group(1)
    return None


def source_files(repo: Path, rev: str) -> list[str]:
    return [f for f in _git(repo, "ls-tree", "-r", "--name-only", rev).splitlines()
            if language(f) and not is_test_path(f)]


def build_cases(repo: str, *, rev: str = "HEAD", repo_url: str | None = None, max_cases: int = 20,
                per_file: int = 2, max_tries: int = 200, test_cmd: str | None = None, backend: str = "auto",
                image: str | None = None, seed: int = 0, tester=run_tests, max_caught: int | None = None) -> list[dict]:
    """Planted-bug cases at `rev`: one caught mutation each, its catching test files to be hidden.

    `max_caught` skips mutations more than that many tests catch: a bug that breaks most of the
    suite (every `Cart.add` raising) is found by any smoke run, so a hard set wants the subtle ones.
    """
    from ..testrunner import detect

    path = Path(repo).resolve()
    test_cmd = test_cmd or detect(path) or DEFAULT_TEST_CMD
    sha = _git(path, "rev-parse", rev).strip()
    kw = {"image": image} if image else {}
    before = tester(str(path), sha, {}, {}, test_cmd, backend, **kw)
    if before is None:
        print("couldn't read the test results at the base: no cases", file=sys.stderr)
        return []
    sites = []
    texts = {}
    for f in source_files(path, sha):
        texts[f] = _git(path, "show", f"{sha}:{f}")
        n = len(texts[f].splitlines())
        sites += [(f, ln, name, text) for ln, name, text in mutants(texts[f], list(range(1, n + 1)), language(f))]
    rng = random.Random(seed)
    rng.shuffle(sites)
    out, per, used, tries = [], {}, set(), 0
    for f, ln, name, text in sites:
        if len(out) >= max_cases or tries >= max_tries:
            break
        if per.get(f, 0) >= per_file or (f, ln) in used:
            continue
        tries += 1
        failed = tester(str(path), sha, {f: text}, {f: texts[f]}, test_cmd, backend, **kw)
        caught = (failed or set()) - before
        if not caught or (max_caught is not None and len(caught) > max_caught):
            continue
        used.add((f, ln))
        per[f] = per.get(f, 0) + 1
        hide = sorted({t.split("::")[0] for t in caught})
        known = sorted(t for t in before if t.split("::")[0] not in hide)   # hidden files' tests are gone
        out.append({"id": f"{sha[:8]}-{f}:{ln}", "repo": repo_url or str(path), "base_sha": sha, "test_cmd": test_cmd,
                    "bug": {"path": f, "line": ln, "mutation": name,
                            "function": enclosing_function(texts[f], ln, language(f)),
                            "original": texts[f].splitlines()[ln - 1].strip(), "planted": text.splitlines()[ln - 1].strip()},
                    "edits": [{"path": f, "content": text}], "hide": hide, "hidden_tests": sorted(caught),
                    "known_failing": known})
        print(f"  planted {name} at {f}:{ln} (caught by {len(caught)} test(s) in {', '.join(hide)})", file=sys.stderr)
    return out


def plant(env: RepoEnv, case: dict) -> None:
    """Write the planted bug, delete the tests that would catch it, and make that the sandbox's only
    commit (so neither `git diff` nor the history shows what changed)."""
    for e in case["edits"]:
        env.sandbox.write_file(e["path"], e["content"])
    hide = " ".join(shlex.quote(h) for h in case.get("hide") or [])
    g = "git " + " ".join(shlex.quote(x) for x in GIT_ID)
    r = env.run((f"rm -f -- {hide} && " if hide else "")
                + f"git add -A && {g} commit --quiet --amend --no-verify --allow-empty -m baseline"
                  " && git reflog expire --expire=now --all && git gc --quiet --prune=now", timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"couldn't plant the bug: {r.output[-500:]}")
    env.sandbox.baseline = env.run("git rev-parse HEAD", timeout=30).output.strip()


# ---- matching and rewards ------------------------------------------------------------------------
def _norm(p: str) -> str:
    return p.strip().removeprefix("./").removeprefix("a/").removeprefix("b/")


def _same_path(p: str, bug_path: str) -> bool:
    p, b = _norm(p), _norm(bug_path)
    return p == b or b.endswith("/" + p) or p.endswith("/" + b)


def matches(finding: dict, bug: dict, tol: int = LINE_TOL) -> bool:
    """The report points at the planted bug: its file, plus a line within `tol` or the function."""
    loc = f"{finding.get('location') or ''} {finding.get('title') or ''}"
    body = f"{finding.get('description') or ''} {finding.get('evidence') or ''}"
    refs = _PATH.findall(loc) or _PATH.findall(body)
    hits = [(p, n) for p, n in refs if _same_path(p, bug["path"])]
    if not hits:
        return False
    lines = [int(n) for _, n in hits if n] + [int(n) for n in _LINE.findall(loc)]
    if any(abs(n - bug["line"]) <= tol for n in lines):
        return True
    fn = bug.get("function")
    return bool(fn) and re.search(rf"\b{re.escape(fn)}\b", f"{loc} {body}") is not None


def points_elsewhere(finding: dict, bug: dict) -> bool:
    """The report names files, none of them the planted bug's."""
    loc = f"{finding.get('location') or ''} {finding.get('title') or ''}"
    refs = _PATH.findall(loc) or _PATH.findall(f"{finding.get('description') or ''} {finding.get('evidence') or ''}")
    return bool(refs) and not any(_same_path(p, bug["path"]) for p, _ in refs)


def is_planted(finding: dict, bug: dict, repro: str) -> bool:
    """The report is about the planted bug: the text says so (unless its reproduction fails on the
    original code too: then it's another bug nearby, already there), or the skeptic's reproduction
    showed the planted bug and the report doesn't point at other files."""
    if repro == "preexisting":
        return False
    return matches(finding, bug) or (repro == "planted" and not points_elsewhere(finding, bug))


@dataclass
class BugFindRewardConfig:
    found: float = 1.0             # analyst: a report on the planted bug (once)
    unreproduced: float = -0.3     # analyst: per other report the skeptic couldn't reproduce
    confirm: float = 1.0           # skeptic: planted bug rated high
    miss: float = -0.5             # skeptic: planted bug rated low / not real
    false_alarm: float = -1.0      # skeptic: another report rated high (unless shown to pre-exist)
    reject: float = 0.25           # skeptic: another report rated low


def reproduced(verdict: dict) -> bool:
    return verdict.get("real") is True and verdict.get("reproduced") is True


def analyst_reward(reviews: list[dict], cfg: BugFindRewardConfig | None = None) -> tuple[float, dict]:
    """`reviews`: one per report, {"planted": bool, "verdict": skeptic verdict, "repro": its check}.
    A report about something else whose "reproduction" showed the planted bug wasn't reproduced."""
    cfg = cfg or BugFindRewardConfig()
    found = any(r["planted"] for r in reviews)
    repeats = max(0, sum(r["planted"] for r in reviews) - 1)
    others = [r for r in reviews if not r["planted"]]
    unrep = sum(not reproduced(r["verdict"]) or r.get("repro") == "planted" for r in others)
    total = (cfg.found if found else 0.0) + cfg.unreproduced * unrep
    return round(total, 4), {"reports": len(reviews), "found": found, "repeats": repeats, "unreproduced": unrep,
                             "other_reproduced": len(others) - unrep, "total": round(total, 4)}


def skeptic_reward(verdict: dict, planted: bool, repro: str = "none",
                   cfg: BugFindRewardConfig | None = None) -> tuple[float, dict]:
    cfg = cfg or BugFindRewardConfig()
    high = verdict.get("confidence") == "high"
    if planted:
        r, why = (cfg.confirm, "confirmed") if high else (cfg.miss, "missed")
    elif high:                                     # (a "planted" repro here was about another bug)
        r, why = (0.0, "pre-existing") if repro == "preexisting" else (cfg.false_alarm, "false alarm")
    else:
        r, why = cfg.reject, "rejected"
    return r, {"planted": planted, "high": high, "repro": repro, "outcome": why, "total": r}


# ---- the skeptic's reproduction ------------------------------------------------------------------
def _run_script(env: RepoEnv, path: str, timeout: int = 60) -> tuple[int, str]:
    runner = "python" if path.endswith(".py") else "node" if path.endswith((".js", ".mjs", ".cjs")) else None
    if runner is None:
        return -1, "unsupported script type"
    r = env.run(f"timeout {timeout} {runner} {shlex.quote(path)}", timeout=timeout + 15)
    return r.returncode, r.output[-2000:]


def find_repro(env: RepoEnv) -> tuple[str, str] | None:
    r = env.run("ls -1 scratch_repro.py scratch_repro.js scratch_repro.mjs scratch_repro.cjs 2>/dev/null | head -n 1",
                timeout=30)
    p = r.output.strip().splitlines()[0].strip() if r.output.strip() else ""
    if not p:
        return None
    try:
        return p, env.sandbox.read_file(p)
    except (FileNotFoundError, ValueError, OSError):
        return None


def classify_repro(planted_rc: int, planted_out: str, original_rc: int | None, original_out: str = "") -> str:
    """"planted" (fails on the planted code, passes on the original), "preexisting" (a real failure on
    both), or "none" (passes, can't run, or fails for a trivial reason)."""
    if planted_rc in (0, -1) or _TRIVIAL.search(planted_out or ""):
        return "none"
    if original_rc == 0:
        return "planted"
    if original_rc not in (None, -1) and not _TRIVIAL.search(original_out or ""):
        return "preexisting"
    return "none"


# ---- rollouts ------------------------------------------------------------------------------------
@dataclass
class Settings:
    policy_factory: Callable[[], Any]
    backend: str = "docker"
    image: str | None = None
    max_findings: int = 5
    analyst_steps: int = 40
    skeptic_steps: int = 25
    cfg: BugFindRewardConfig | None = None


def _env(case: dict, s: Settings, planted: bool = True) -> RepoEnv:
    env = RepoEnv(case["repo"], case["base_sha"], backend=s.backend, image=s.image)
    if planted:
        try:
            plant(env, case)
        except Exception:
            env.close()
            raise
    return env


def analyst_once(case: dict, s: Settings) -> tuple[list[dict], dict | None]:
    from ..web.analysis import find_bugs

    trace: list = []
    with _env(case, s) as env:
        hidden = set(case.get("hide") or [])         # (older case files listed tests that plant() deletes)
        known = [t for t in case.get("known_failing") or [] if t.split("::")[0] not in hidden]
        findings = find_bugs(s.policy_factory(), env, test_cmd=case["test_cmd"], known_failing=known,
                             max_findings=s.max_findings, max_steps=s.analyst_steps, trace=trace)
    return findings, (trace[0] if trace else None)


def skeptic_once(case: dict, finding: dict, s: Settings) -> dict:
    """One review of one report: the verdict, the episode, and what its reproduction showed."""
    from ..web.analysis import review_bug

    trace: list = []
    with _env(case, s) as env:
        verdict = review_bug(s.policy_factory(), env, finding, test_cmd=case["test_cmd"], max_steps=s.skeptic_steps,
                             trace=trace)
        script = find_repro(env)
        planted_rc, planted_out = _run_script(env, script[0]) if script else (-1, "")
    repro, original_rc, original_out = "none", None, ""
    if script and planted_rc not in (0, -1) and not _TRIVIAL.search(planted_out):
        with _env(case, s, planted=False) as orig:
            orig.sandbox.write_file(script[0], script[1])
            original_rc, original_out = _run_script(orig, script[0])
        repro = classify_repro(planted_rc, planted_out, original_rc, original_out)
    check = {"script": script[0] if script else None, "planted_rc": planted_rc, "original_rc": original_rc,
             "planted_tail": planted_out[-300:], "original_tail": (original_out or "")[-300:]}
    return {"verdict": verdict, "trace": trace[0] if trace else None, "repro": repro, "check": check}


def _record(traj: dict, case: dict, agent: str, group_id: str, reward: float, ag: float, ar: float, bd: dict) -> dict:
    from .rl_review import to_record

    return to_record({**traj, "pass": agent, "test_cmd": case["test_cmd"]}, group_id, reward, ag, ar,
                     {"agent": agent, "reward_breakdown": bd})


def rollout_case(case: dict, s: Settings, *, group_size: int = 4, skeptic_group: int = 4,
                 skeptic_reports: int = 2) -> tuple[list[dict], dict]:
    """(records, stats) for one case."""
    from .rl import grpo_advantages, rloo_advantages

    cfg = s.cfg or BugFindRewardConfig()
    runs = []                                        # per analyst run: (trace, [(finding, review, planted)])
    for _ in range(group_size):
        findings, trace = analyst_once(case, s)
        reviewed = []
        for f in findings:
            rv = skeptic_once(case, f, s)
            reviewed.append((f, rv, is_planted(f, case["bug"], rv["repro"])))
        runs.append((trace, reviewed))

    records, stats = [], {"case": case["id"], "bug": case["bug"], "analyst": [], "skeptic": [], "reports": []}
    for n, (_, reviewed) in enumerate(runs):         # what was reported and how it was judged, for reading
        for f, rv, p in reviewed:
            stats["reports"].append({"run": n, "title": f["title"], "location": f.get("location"), "planted": p,
                                     "text_match": matches(f, case["bug"]),
                                     "verdict": {k: rv["verdict"].get(k) for k in ("real", "reproduced", "confidence")},
                                     "repro": rv["repro"], "check": rv.get("check")})
    scored = []
    for trace, reviewed in runs:
        r, bd = analyst_reward([{"planted": p, "verdict": rv["verdict"], "repro": rv["repro"]} for _, rv, p in reviewed], cfg)
        scored.append((trace, r, bd))
        stats["analyst"].append(bd)
    rewards = [x[1] for x in scored]
    if len(set(rewards)) > 1:
        for (trace, r, bd), ag, ar in zip(scored, grpo_advantages(rewards), rloo_advantages(rewards)):
            if trace:
                records.append(_record(trace, case, "analyst", f"analyst:{case['id']}", r, ag, ar, bd))

    # the skeptic: the planted bug's report first (if any run found it), then others, by distinct title
    pool, seen = [], set()
    for _, reviewed in runs:
        for f, rv, p in reviewed:
            key = (f["title"].lower(), p)
            if key not in seen:
                seen.add(key)
                pool.append((f, rv, p))
    pool.sort(key=lambda x: not x[2])
    for n, (f, first, planted) in enumerate(pool[:skeptic_reports]):
        reviews = [first] + [skeptic_once(case, f, s) for _ in range(max(0, skeptic_group - 1))]
        planted = planted or any(is_planted(f, case["bug"], rv["repro"]) for rv in reviews)
        scored_s = [(rv, *skeptic_reward(rv["verdict"], planted, rv["repro"], cfg)) for rv in reviews]
        stats["skeptic"] += [bd for _, _, bd in scored_s]
        rs = [x[1] for x in scored_s]
        if len(rs) > 1 and len(set(rs)) > 1:
            for (rv, r, bd), ag, ar in zip(scored_s, grpo_advantages(rs), rloo_advantages(rs)):
                if rv["trace"]:
                    records.append(_record(rv["trace"], case, "skeptic", f"skeptic:{case['id']}:{n}", r, ag, ar, bd))
    if group_size == 1:                             # --eval: every review counts, not just the resampled ones
        stats["skeptic"] = [skeptic_reward(rv["verdict"], p, rv["repro"], cfg)[1] for _, rv, p in runs[0][1]]
    return records, stats


def summarize(stats: list[dict]) -> dict:
    a = [bd for st in stats for bd in st["analyst"]]
    k = [bd for st in stats for bd in st["skeptic"]]
    planted = [x for x in k if x["planted"]]
    other = [x for x in k if not x["planted"]]
    high = [x for x in k if x["high"]]
    pct = lambda n, d: round(100 * n / d, 1) if d else None
    return {"cases": len(stats), "analyst_runs": len(a),
            "recall_pct": pct(sum(x["found"] for x in a), len(a)),
            "reports_per_run": round(sum(x["reports"] for x in a) / len(a), 2) if a else None,
            "unreproduced_per_run": round(sum(x["unreproduced"] for x in a) / len(a), 2) if a else None,
            "skeptic_reviews": len(k),
            "skeptic_hit_pct": pct(sum(x["high"] for x in planted), len(planted)),
            "skeptic_false_alarm_pct": pct(sum(x["outcome"] == "false alarm" for x in other), len(other)),
            "preexisting_confirmed": sum(x["outcome"] == "pre-existing" for x in other),
            # what auto-fix would act on: real bugs (planted, or shown to exist already) among the high ratings
            "auto_fix_precision_pct": pct(sum(x["planted"] or x["outcome"] == "pre-existing" for x in high), len(high)),
            "high_rated_planted_pct": pct(sum(x["planted"] for x in high), len(high))}


# ---- CLI -----------------------------------------------------------------------------------------
def load_cases(path: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def cmd_bugfind_cases(a) -> int:
    cases = build_cases(a.repo, rev=a.rev, repo_url=a.repo_url, max_cases=a.max_cases, per_file=a.per_file,
                        max_tries=a.max_tries, test_cmd=a.test_cmd, backend=a.backend, image=a.image, seed=a.seed,
                        max_caught=a.max_caught)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    print(f"wrote {len(cases)} planted-bug case(s) to {a.out}")
    return 0


def cmd_rl_bugfind_rollouts(a) -> int:
    from .. import policies
    from .parallel import pmap
    from .rl import write_batch

    cases = load_cases(a.cases)
    group, sk_group = (1, 1) if a.eval else (a.group_size, a.skeptic_group)
    print(f"{len(cases)} case(s); model {a.model}; " + ("benchmark: one run each" if a.eval else
          f"{group} analyst runs per case, {sk_group} reviews for up to {a.skeptic_reports} report(s)"))
    if not a.yes:
        print("dry run: this calls the model for every run (cached calls are free on reruns). Add --yes to run.")
        return 0
    s = Settings(policy_factory=lambda: policies.make_policy(a.model, a.temperature), backend=a.backend, image=a.image,
                 max_findings=a.max_findings, analyst_steps=a.analyst_steps, skeptic_steps=a.skeptic_steps)

    def one(case):
        recs, st = rollout_case(case, s, group_size=group, skeptic_group=sk_group, skeptic_reports=a.skeptic_reports)
        print(json.dumps({"case": case["id"], "found": [x["found"] for x in st["analyst"]],
                          "skeptic": [x["outcome"] for x in st["skeptic"]], "records": len(recs)}), file=sys.stderr)
        return recs, st

    results = pmap(one, cases, a.workers)
    summary = summarize([st for _, st in results])
    if a.details:
        Path(a.details).parent.mkdir(parents=True, exist_ok=True)
        Path(a.details).write_text(json.dumps([st for _, st in results], indent=1, default=str))
    print(json.dumps(summary, indent=1))
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(summary, indent=1))
    if a.eval:
        from ..rundb import bugfind_rows, record_bench_from_args
        rows, metrics = bugfind_rows([st for _, st in results], summary)
        record_bench_from_args(a, "bugfind", rows, metrics, None, label=a.label or f"bugfind {a.model}", dataset=a.cases)
    if not a.eval:
        records = [r for recs, _ in results for r in recs]
        write_batch(records, a.out)
        print(f"wrote {len(records)} record(s) to {a.out} "
              f"({sum(r['agent'] == 'analyst' for r in records)} analyst, {sum(r['agent'] == 'skeptic' for r in records)} skeptic)")
    return 0


def register(subparsers) -> None:
    c = subparsers.add_parser("bugfind-cases", help="planted-bug cases for the bug-finding agents (analyst + skeptic)")
    c.add_argument("repo")
    c.add_argument("--out", required=True)
    c.add_argument("--rev", default="HEAD")
    c.add_argument("--repo-url", default=None)
    c.add_argument("--max-cases", type=int, default=20)
    c.add_argument("--per-file", type=int, default=2)
    c.add_argument("--max-tries", type=int, default=200, help="mutations to test at most (each is a test run)")
    c.add_argument("--test-cmd", default=None)
    c.add_argument("--backend", default="auto")
    c.add_argument("--image", default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--max-caught", type=int, default=None,
                   help="skip mutations caught by more tests than this (keeps the subtle ones)")
    c.set_defaults(fn=cmd_bugfind_cases)

    r = subparsers.add_parser("rl-bugfind-rollouts", help="RL batches (or --eval: a benchmark) for the bug-finding agents")
    r.add_argument("cases")
    r.add_argument("--model", default="student")
    r.add_argument("--group-size", type=int, default=4, help="analyst runs per case")
    r.add_argument("--skeptic-group", type=int, default=4, help="reviews per report in a skeptic group")
    r.add_argument("--skeptic-reports", type=int, default=2, help="reports per case that get a skeptic group")
    r.add_argument("--max-findings", type=int, default=5)
    r.add_argument("--analyst-steps", type=int, default=40)
    r.add_argument("--skeptic-steps", type=int, default=25)
    r.add_argument("--temperature", type=float, default=0.8)
    r.add_argument("--backend", choices=["docker", "local"], default="docker")
    r.add_argument("--image", default=None)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", default="runs/rl/bugfind_batch.jsonl")
    r.add_argument("--summary", default=None, help="also write the summary JSON here")
    r.add_argument("--details", default=None, help="write every report, verdict and repro check here (JSON)")
    r.add_argument("--eval", action="store_true", help="benchmark: one run per case, no batch")
    r.add_argument("--yes", action="store_true", help="actually run (calls the model)")
    r.add_argument("--label", default=None, help="--eval: the run's label in the run database")
    from ..rundb import add_experiment_args
    add_experiment_args(r)
    r.set_defaults(fn=cmd_rl_bugfind_rollouts)
