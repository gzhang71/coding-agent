# Baseline: student vs teacher on the 100 seed demos

Run on 2026-11-22 with `repo-fix eval data/demos/seed.jsonl --model <m> --workers N`.
Same agent loop, tools, 40-step budget and Docker sandbox for both; each patch graded by the hidden
FAIL_TO_PASS / PASS_TO_PASS tests. No errors (API or sandbox) in either run.

| | Student | Teacher |
|---|---|---|
| Model | `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b` (Fireworks, 30B MoE / ~3B active, temp 0) | `claude-opus-5-5` (effort high, adaptive thinking) |
| **Resolved** | **85 / 100** | **98 / 100** |
| easy (32) | 25 (78%) | 31 (97%) |
| medium (47) | 42 (89%) | 46 (98%) |
| hard (21) | 18 (86%) | 21 (100%) |
| Mean steps | 16.6 | 5.5 |
| Submitted within budget | 97 | 100 |
| API usage | 1,638 calls; 521k input + 5.7M cached-read + 523k output tokens | 575 calls; 389k cache-write + 1.4M cache-read + 101k output tokens |
| Cost | Fireworks bill (not priced here) | about $4.24 (with prompt caching) |

Overlap: 84 solved by both; 14 by the teacher only; 1 by the student only (`seed-051`); 1 by neither (`seed-002`).

## What the student gets wrong (14 teacher-only instances)

* **Partial fixes (10):** one hidden test passes and another fails, e.g. `seed-067` (2/4),
  `seed-090` (1/3), `seed-096` (1/3). The student fixes the symptom shown in the issue and misses the
  rest of the contract.
* **Regressions (5):** the fix breaks a test that passed before (`seed-016`, `048`, `053`, `071`, `092`).
* **Budget:** `seed-016` used all 40 steps without submitting. The student needs 3x the teacher's
  steps on average.

## Caveats before using these numbers

1. **This set is too easy to separate the models well.** Both are near the ceiling (85% vs 98%):
   the seed issues are precise, with repro snippets, and the repos are small. Before the set is used for decisions,
   add harder, less-specified instances (multi-file, vague issues, larger repos), or evaluate on
   real engineer demos.
2. **`seed-002` is a dataset defect:** a hidden test (`test_caller_list_not_mutated`) checks
   behaviour the issue never mentions. Both models fail it the same way. Reword the issue or drop
   that test (the audit's issue-sufficiency judge, `--label-model`, is meant to catch this).
3. **Single sample per instance.** Opus runs at temperature 1, so expect ±2–3 points on a rerun.
   Rerunning the same command replays the cache; set `REPOFIX_LLM_CACHE=off` to resample.

Per-instance results are in the run database (`runs/repofix.sqlite`, gitignored): `repo-fix db show "student baseline v1 (2026-11-22)"`.

## 2026-11-23: student baseline v2 (new no-training scaffold, measured)

Same settings as v1: 100 seed instances, temperature 0, Docker sandbox, one sample each.
Run `20261123-075428-8b10cb` in `runs/repofix.sqlite`.

| | v1 (old scaffold) | v2 (reasoning replay + spec check + submit gate) |
|---|---|---|
| Resolved | 85 / 100 | **83 / 100** |
| easy / medium / hard | 78% / 89% / 86% | 81% / 89% / 71% |
| Mean steps (solved) | 16.2 | 19.5 |
| Hit the 40-step limit | 3 | 4 |
| Fireworks calls | 1,638 | 2,047 |

- **No measurable gain.**
  - 78 instances were solved by both versions, 5 only by v2, 7 only by v1, and 10 by neither.
  - Twelve flips out of 100 on one sample each is mostly noise, so 85 vs 83 is not a real
    difference.
  - The `seed-002` rewording worked: v2 solves it.
- **Reasoning replay works:** 100% of turns now carry reasoning (v1: 24%).
- **The spec check is mostly ignored:**
  - Only 37 of 100 episodes wrote a `scratch_*` repro script.
  - 11 of the 17 failures wrote none.
- **The submit gate never fired.** The student always runs the visible test suite after an edit,
  which the gate counts as a check. The failures, though, pass the visible tests and fail hidden
  edge cases, so the gate as designed can't catch them.
- **Steps:** the scaffold adds about 3 steps per solved episode. Two regressions (`seed-063`,
  `seed-070`) ran out of steps without submitting.

## 2026-11-23: student baseline v3 (repro-only submit gate, measured)

The only change from v2: the submit gate counts only a run of a `scratch_*.py` repro script after
the last edit as a check. Running the existing suite no longer counts. Run `20261123-081218-7a82b0`.

| | v1 | v2 | v3 |
|---|---|---|---|
| Resolved | 85 | 83 | **88** |
| easy / medium / hard | 78 / 89 / 86% | 81 / 89 / 71% | 84 / 91 / 86% |
| Mean steps (all) | 16.6 | 20.4 | 24.0 |
| Episodes with a scratch script | - | 37 | 85 |
| Partial fixes among failures | 10 | 8 | 3 |

- **The gate:** fired in 60 episodes, and 55 of them were then solved.
- **v2 → v3:** 6 instances fixed (`seed-037`, `044`, `063`, `066`, `070`, `099`), 1 newly failed
  (`seed-023`).
- **Not fully paired (corrected 2026-11-23):** this was described as a paired comparison, with
  each episode replaying v2's cached responses until the gate fired. In fact tool output
  contained run-to-run noise (`ls -la` dates, pytest durations, memory addresses), so most
  episodes left the cache at an observation, not at the gate. Part of the +5 is sampling noise.
- **What's left:** "broke a passing test" (5) is now the largest failure mode, followed by
  running out of steps (3).

## 2026-11-23: student baseline v4 (steps-left notice, measured)

The only change from v3: "[N steps left]" on observations during the last 8 steps of the 40-step
budget. Run `20261123-084357-10f3f2`.

| | v3 | v4 |
|---|---|---|
| Resolved | 88 | 86 |
| easy / medium / hard | 84 / 91 / 86% | 84 / 89 / 81% |
| Ran out of steps | 3 | 4 |
| Episodes over 32 steps | 15 | 14 |

- **Not fully paired (corrected):** as with v3, noisy tool output let episodes diverge long
  before step 33, so the −2 is within noise.
- **Flips:** 2 fixed (`seed-023`, `seed-068`), 4 newly failed (`seed-037`, `051`, `063`, `094`).
- **Conclusion:** no sign the countdown helps; the student keeps working rather than wrapping up.
- **Response:** the notice is off, and the student's budget is raised from 40 to 50 steps
  (`student.serving.max_steps`).

## 2026-11-23: student baseline v5 (50-step budget, measured), and a correction

v5 changes one thing from v3: the student's step budget goes from 40 to 50 (the notice stays
off). Run `20261123-143114-69deb5`.

| | v3 | v5 |
|---|---|---|
| Resolved | 88 | 85 |
| easy / medium / hard | 84 / 91 / 86% | 81 / 91 / 76% |
| Ran out of steps | 3 | 2 |
| Solved after step 40 | – | 1 |

- **Flips:** 1 fixed (`seed-023`), 4 newly failed (`seed-025`, `037`, `094`, `095`).
- **Why most of those can't be the budget:** three of the four newly failed instances never
  reached step 40, so the budget can't have caused them.

**Correction: the scaffold comparisons weren't paired.** I expected v5 to replay v3 exactly up to
step 40, since requests are identical and temperature is 0. Comparing the stored episodes instead:
- **69 of 100** diverged at an *observation*: the same action produced different tool output.
- **The causes:** `ls -la` timestamps, pytest durations ("in 0.12s"), object addresses (`0xffff…`)
  and process counts.
- **The effect:** a different observation is a different prompt, so it misses the cache, gets a
  fresh response, and the episode goes its own way.

So v2→v3 (+5), v3→v4 (−2) and v3→v5 (−3) all include ordinary sampling noise. With one sample per
instance, differences of a few points can't be attributed to the change. With these masked, 40
episodes would have been identical and most of the rest would have diverged much later.

**Fix:** `RepoEnv.execute` now masks dates, timestamps, durations and memory addresses in tool
output before the model sees it (`env.normalize_observation`). Grading doesn't use this path.

**What still holds:**
- **The repro gate's behaviour change:** scratch-script use rose from 37 to 85 episodes, and
  partial fixes fell. That's a behaviour shift, not one noisy number.
- **The scores themselves:** every run sits in 83–88%.

**What to decide with:** a multi-sample run (`--samples 3` or more), or several paired runs now
that observations are deterministic.

## 2026-11-23: 40 vs 50 steps with 3 samples per instance (measured)

Both runs use the v3 scaffold (repro-only submit gate, notice off), temperature 0.7, 3 samples x
100 instances, deterministic observations. Runs `20261123-150041-fa6d6b` (40 steps) and
`20261123-150048-795e40` (50 steps).

| | 40 steps | 50 steps |
|---|---|---|
| **Mean pass@1** | **87.3%** | **86.7%** |
| pass@3 (solved by any sample) | 96% | 96% |
| Instances solved only sometimes | 20 | 18 |
| easy / medium / hard | 91 / 87 / 83% | 88 / 90 / 78% |
| Samples that hit the step limit | 19 | 10 |
| Samples solved after step 40 | – | 14 |
| Mean steps | 23.8 | 24.2 |
| Submitted | 280 / 300 | 289 / 300 |
| Fireworks calls | 6,655 | 6,309 |
| Failures: partial fix / broke a passing test / out of steps / wrong fix / error | 20 / 11 / 6 / 0 / 1 | 24 / 10 / 3 / 2 / 1 |

- **No measurable difference.** Paired per instance (50 − 40): −0.5 pts, bootstrap 95% CI
  [−4.3, +3.3]. 20 instances changed pass rate: 9 up, 11 down.
- **What the budget does:** step-limit hits roughly halve and 14 samples are solved after step 40,
  but the gain is offset by more partial and wrong fixes elsewhere, within noise.
- **Decision:** keep 50 (`student.serving.max_steps`). It costs nothing measurable and removes a
  failure mode.
- **The noise floor:** about 1 in 5 instances passes on some samples and fails on others, so
  single-sample runs move by ±3 points on their own. The student's level with this scaffold is
  about 87%; the 83–88% spread across v2–v5 is mostly that noise.
- **Headroom:** pass@3 is 96% vs 87% pass@1. A selector that picks the right one of 3 candidates
  is worth up to 9 points, more than any scaffold change measured so far.
- **Main failure is still partial fixes**, then broken passing tests: the two things the shaped RL
  reward targets.

## 2026-11-23: best-of-3 with the execution reranker (measured)

Same settings as the 50-step run above (temperature 0.7, 50 steps), but per instance 3 candidates
are sampled and `pipeline/rerank.py` picks one: 0.4 × visible suite passes + 0.4 × fraction of
the candidates' pooled `scratch_*` repro checks passed + 0.2 × agreement with other candidates.
Only the chosen patch counts. Run `20261123-161548-23c3ad`. Most candidates were replayed from the
cache of the 3-sample run (1,196 live calls).

| | single sample (mean pass@1) | best-of-3, chosen | best-of-3, oracle (any candidate) |
|---|---|---|---|
| Resolved | 86.7% | **91.0%** | 98.0% |
| easy / medium / hard | 88 / 90 / 78% | 88 / 91 / 95% | – |

- **+4.3 points over a single sample**, the largest gain measured so far, at 3x the inference
  (72.8 total steps per instance).
- **Selection loss 7 points:** in 7 instances a correct candidate existed and the reranker chose a
  wrong one (`seed-037`, `048`, `053`, `071`, `075`, `077`, `087`).
- **Why it picks wrong:** every losing choice passed the visible suite and all pooled repro
  checks. In 3 of them two candidates submitted the same wrong patch and won on agreement. The
  repro scripts test the symptom in the issue, not the missed edge cases, so the reranker can't
  tell a partial fix from a full one. These are the same partial-fix and regression instances
  as in the single-sample failures.
- **Where to go next:** a better selector (a trained verifier, `verifier-train`, or teacher-written
  edge-case checks) is worth up to 7 more points; agreement should not outweigh missing coverage.

## 2026-11-28: feature agent baseline (demo shop, hand-written features)

The demo repo's history has no features (an import and one bug fix), so
`scripts/make_demo_features.py` adds 8 hand-written feature tickets as merged history on top of
shopcart 0.3.0. Each ticket has a source change and a new test file, and stays clear of the repo's
known bugs. `repo-fix feature-instances` mines them into `data/features/demo_shop.jsonl`, with
interface hints. Each feature has 2–6 tests that fail before it and pass after (`FAIL_TO_PASS`) and
must keep 9–35 existing tests passing (`PASS_TO_PASS`, the whole suite minus the 2 known failures).

| | Student (3 samples, temperature 0.7) | Teacher (Opus 5.5, 1 sample) |
|---|---|---|
| **Implemented** | **95.8%** mean pass@1 (23/24); pass@3 100% | **100%** (8/8) |
| Mean steps | 28.3 | 5.1 |
| Cost | Fireworks bill | $0.15 |

Runs: `20261128-213543-5f7cd1` (student, the baseline) and `20261128-213815-eafd47` (teacher).

- **The one miss is a spec miss, not a coding slip:** on median order value, one sample returned
  `Decimal("0.00")` for an empty list. It copied the neighbouring `average_order_value` docstring,
  though the ticket says an empty list is a bad argument (`ValueError`). Of all the instructions in
  the ticket, the one the agent dropped was the one the surrounding code contradicted.
- **No regressions:** no sample broke an existing test.
- **The set is near its ceiling.** The tickets are precise, the interface hints name the functions,
  and the repo is tiny. Like the fix agent's seed set, it can catch a regression but can't separate
  good from very good. Next: vaguer tickets, features that span files, and real merged features from
  a larger repo.
- **Fixed on the way:** feature instances used to grade only the change's own tests
  (`PASS_TO_PASS` was empty), so breaking the rest of the suite went unnoticed. `PASS_TO_PASS` now
  covers the whole suite. The "before" run is split in two because pytest aborts the whole session
  when the new tests can't import.

## 2026-11-28: triage baseline (demo shop, labelled tickets)

Triage reads a ticket next to the code and either builds it or holds it back with questions
(web/triage.py). Until now it had no benchmark. `scripts/make_triage_cases.py` writes 21 labelled
tickets for the demo shop at its release commit, in `data/triage/demo_shop.jsonl`:
- **13 clear:** the 8 feature tickets, 4 short ones (short isn't vague), and 1 informal ticket the
  code settles.
- **8 vague:** each leaves open a decision that changes the result: how coupons combine, what
  "correct" rounding means, who counts as a loyal customer, what reserved stock does to availability.
  Each lists its open points as topics, with a pattern a good question would match.

Run with `repo-fix triage-bench`, the same call the web app makes, with the ticket fenced as
untrusted text.

| | Opus 5.5 (the web app's default; baseline) | Student (30B) |
|---|---|---|
| **Right calls** | **21 / 21** | 17 / 21 (81%) |
| Clear tickets built | 13 / 13 | 13 / 13 |
| Vague tickets held | 8 / 8 | 4 / 8 |
| Questions on target (vague) | 8 / 8 | 4 / 8 |
| Questions per held ticket / assumptions per built ticket | 3.75 / 4.15 | 3.0 / 0.65 |
| **Verdicts never written** | 0 | **9 / 21** |

Runs: `opus-baseline` and `student-comparison` (`runs/triage/*/results.json`).

- **Opus is at the ceiling of this set.** It can catch a regression in the prompt, not show progress.
- **The first run caught a label of mine.** I had written "removing too much stock shouldn't break
  things" as vague. Opus built it, and its stated assumption quoted `Inventory.remove`'s docstring
  and an existing test: raise `OutOfStockError` and leave stock unchanged. The code settles the
  question, which is what triage is asked to check. The ticket is now a clear case, and a reserved-
  stock ticket that the code doesn't settle took its place.
- **The student mostly fails silently, not wrongly.** It never wrote a verdict on 9 of the 21
  tickets, usually because it ran out of its 12 steps.
  - **Why that's hidden:** triage counts a missing verdict as "clear", so a broken check doesn't
    block every run.
  - **Where it shows:** 3 of its 4 wrong calls are vague tickets it built because it never answered.
  - **When it did answer:** 11 of 12 calls were right. Its one real miss built the reserved-stock
    ticket on guesses ("available = total − reserved").
  - **What the benchmark now reports:** `no_verdict` and `vague_built_without_verdict`, so a silent
    failure can't pass for a pass-through.
- **Decision:** triage stays on Opus. If it ever runs on the student, the step budget or the failure
  default has to change first.

## 2026-11-29: hard eval sets for every agent (shopcart 0.4)

The demo shop is 220 lines, and most of the sets built on it are at or near the ceiling. The
hard sets share one bigger codebase, `data/hard/shop_src`: about 900 lines of source in 15
modules with 61 tests. It covers:
- a catalog with bulk tiers;
- coupons with use limits;
- a checkout that splits the discount across lines, then adds shipping zones and per-line tax;
- orders with stock reservations, refunds, loyalty points and reports.

The README states the order of the checkout steps as a contract.
`scripts/make_hard_sets.py` builds `data/hard/shop_repo` with fixed dates, so every hash is
reproducible. It also writes the sets; the specs are in `scripts/hard_specs/`. Every state passes
the shop's own `ruff check` and `ruff format` (`--ruff`): the base, each feature commit, each bug
branch and each review PR.

| Agent | Hard set | Opus 5.5 | Student (30B) | On the demo set |
|---|---|---|---|---|
| Fix | 10 bugs reported as symptoms; root cause away from the symptom; visible suite green | **10 / 10**, 8.1 steps, $0.79 | **76.7%** mean pass@1 (3 samples), pass@3 100% | Opus 98%, student ~87% |
| Feature | 6 multi-module tickets; the whole suite (62–93 tests) as PASS_TO_PASS | **6 / 6**, 11.0 steps, $1.26 | **72.2%** mean pass@1, pass@3 83%; 9 of 18 samples never submitted | Opus 100%, student 95.8% |
| Bug-finding | 10 planted bugs in 10 modules, each caught by ≤ 3 tests | **10 / 10**, 0 false alarms | – | Opus 2 / 2 |
| Review | 7 buggy PRs (the contract is stated elsewhere), 5 clean PRs | **12 / 12**: recall 7/7, clean approved 5/5, $1.70 | – | 10 / 10 |
| Triage | 11 clear + 9 vague tickets that look ready | **20 / 20** | **11 / 20**; 17 never got a verdict, all 9 vague tickets built | Opus 21 / 21, student 17 / 21 |

Runs: `hard fix: teacher` / `hard fix: student`, `hard feature: teacher` / `hard feature: student`,
and `hard-opus-baseline` / `hard-student` (review, bug-finding, triage) in `runs/repofix.sqlite`.

**The hard sets separate the student from Opus.**
- **Fix:** from 87% to 77%.
- **Feature:** from 96% to 72%.
- **Triage:** from 17/21 to 11/20.
- **Fix failures:** mostly partial. On `hard-008` it fixed one of the two sites; on `hard-009` it
  broke an existing test.
- **Feature failures:** mostly the step budget. Half the samples ran all 50 steps without
  submitting.

**Opus is still at the ceiling on every set.** It took more steps than on the demo sets (fix 5.5
→ 8.1, feature 5.1 → 11.0), but missed nothing. These sets can measure student progress toward
Opus. They can't measure gains beyond Opus. That needs a real repository of real size, or real
merged history.

**What building them found:**
- **Opus found real bugs in the shop I wrote.** The bug-finding reviewer confirmed 18 reports that
  were not the planted bug but did reproduce on the original code. They come down to five bugs,
  and the shop keeps them as known bugs, because fixing them would change every hash:
  - a full refund of a paid order that never shipped leaves its stock reserved forever (9 of the
    18 reports);
  - the per-unit refund rounds half-up, so early partial returns can over-refund and the last one
    can go negative;
  - the loyalty cap rounds half-up, so points can pay a cent over half;
  - the discount rounds half-down for the customer;
  - `Order.ship` moves the status before committing the stock.
- **Opus caught a mislabelled review case.** I wrote a "clean, same results" refactor of
  `allocate`. Opus showed the old code breaks ties wrongly, against its docstring:
  `allocate(0.70, [1, 5, 1, 4, 4])`. So the PR is a fix, its description was wrong, and its test
  didn't cover the change. The case now says what it fixes and carries the tie test.
- **My first "clean" PRs failed the repo's own lint.** So did the shop itself. Opus held back two
  of them for exactly that. Now every state is linted when it's built.
- **A scoring artefact in bug-finding.** In the first round, the analyst named the planted
  `and`/`or` guard exactly. The case still counted as missed: the reviewer's repro script called
  the function before asserting, crashed on the correct code too, and was filed as pre-existing.
  It didn't happen in this round, but recall can undercount this way.
- **A Docker race.** Two review workers built the same environment image at once, and the second
  `docker commit` failed with "already exists". `web/envsetup.py` now accepts that error when the
  image is present.
- **`bugfind-cases --max-caught N`** skips mutations caught by more than N tests. A bug that
  breaks every `Cart.add` is found by any smoke run.

## 2026-11-29: real repos, real history (issues fixed after the cutoff)

The hard sets stopped at Opus's ceiling. This eval uses real projects and real bugs: GitHub issues
and the merged PRs that fixed them, in four pure-Python projects, merged **after Opus 5.5's training
cutoff** (all between 2026-07-17 and 2026-11-24), so neither model can have seen the fix. This is the
SWE-bench recipe (`repo-fix real-instances`, built by `scripts/make_real_sets.py`):

- **Task:** the closed issue(s) exactly as filed: title and body, no comments (they often hold the
  maintainers' diagnosis) and nothing from the PR.
- **Base:** the merge commit's parent. **Gold:** the PR's source changes. **Hidden tests:** the PR's
  test changes.
- **FAIL_TO_PASS:** tests in those files that fail before and pass after, minus any that pass on the
  base when run alone (order-dependent tests; 2 dropped in click). **PASS_TO_PASS:** the entire rest of
  the suite, 630 to 2,470 tests per instance.
- **Kept:** PRs with a source and a test change, at most 400 changed source lines, whose tests fail
  before. Every gold patch validates in Docker.
- **Environment:** one image per repo with its dependencies (`repo-fix-env:real-<name>`). The agent
  runs with no network, 60 steps for every model.

| Repo | Instances | Mean size | Opus 5.5 | On the verified subset |
|---|---|---|---|---|
| astroid (inference engine behind pylint) | 12 | 13 source lines, 2.4 F2P | 8 / 12, 10.3 steps | 5 / 6 |
| click | 10 | 59 source lines, 6.1 F2P | 4 / 10, 16.0 steps | 3 / 5 |
| tomlkit | 8 | 28 source lines, 3.4 F2P | 6 / 8, 15.6 steps | 5 / 6 |
| more-itertools | 7 | 19 source lines, 2.0 F2P | 7 / 7, 9.0 steps | 7 / 7 |
| **Total** | **37** | | **25 / 37 (68%)**, $6.66 | **20 / 24 (83%)** |

Runs: `real <repo>: teacher` in `runs/repofix.sqlite`.

**Opus is off the ceiling for the first time: 68% overall.** Almost all its failures are on click,
the repo with the biggest changes. It submitted every time; none of the 12 misses ran out of steps.

**But most of the gap is the benchmark, not Opus.** I read all 12 failures (the issue, Opus's patch,
the gold patch and the failing assertion):

- **4 are fair misses:**
  - `astroid-3379`: it handled the walk stopping midway but not the first lookup failing, which
    the issue describes.
  - `tomlkit-620`: it accepted `fold` but didn't keep it.
  - `click-3769`: it fixed the bar for iteration but not for `update()`.
  - `click-3818`: it covered 2 of 4 places an interrupt can land; the issue says "regardless of
    timing".
- **8 test something the issue doesn't ask for:**
  - `click-3896`: a new `context_settings=` argument.
  - `click-3704`: the exact prefix of a deprecation message.
  - `click-3902`: wrapping changes outside the usage line.
  - `click-3777`: tempfile pager parameters and Windows paths.
  - `astroid-3329`: a second, enum bug.
  - `astroid-3311`: one particular inference result where the issue only asks for "no crash".
  - `tomlkit-617`: an open design question the issue leaves to the maintainers, plus inline-table
    spacing.
  - `astroid-3302`, borderline: the neighbouring `str.format()` path.

That is SWE-bench's known problem, which SWE-bench Verified fixed with human review. Picking the
verified subset from Opus's failures would flatter Opus, so `--audit` reviews **every** instance the
same way, before looking at any result: Opus gets the issue, the gold patch and the hidden tests and
scores the issue's specification and the tests' scope 0–3 (`metadata.audit`). An instance is verified
when both are ≤ 1.
- **24 of 37 are verified.**
- **Agreement with my reading of the 12 failures:** 10 of 12. It also calls `click-3818` vague, and
  it misses `click-3704`'s message prefix.
- **Unverified instances aren't all failures.** Opus still solved 5 of the 13.

**What this set measures.**
- **Overall (68%):** how often a fix that addresses the issue also matches what the maintainers
  merged. That's the PR-acceptance question the web app faces.
- **Verified subset (83%):** whether the model can fix what the issue asks. There is still headroom
  above Opus on both.

**The student wasn't measured.** Its endpoint started returning `401 Unauthorized` for the Fireworks
key in `.env`, the same key that ran the hard-set baselines this morning. I deleted the four empty
runs. Rerun once the key is replaced:

    repo-fix --sandbox-image repo-fix-env:real-<name> eval data/real_eval/<name>.jsonl \
        --model student --samples 3 --temperature 0.7 --max-steps 60

**sqlglot** (15 instances, the fifth repo) is mined but still being relabelled and validated, and is
not in this commit.

**Bugs this found in the harness, fixed:**
- **Truncated test output.** Test runs read the sandbox's exec output, which is capped at 8 KB. On a
  real suite, `-rA` lost most PASSED lines, so PASS_TO_PASS came out at 80–100 tests instead of 600
  to 2,500, and a pass could be reported missing. `testrunner.run` now writes to a log file and reads
  it back whole.
- **Shortened test IDs.** The pytest parser cut test IDs at the first space, so parametrized IDs
  like `test[filename with R]` were shortened. The per-ID grader also passed IDs to the shell
  unquoted.
- **Slow grading.** The grader ran one process per test. With 2,000 PASS_TO_PASS tests, that's most
  of an hour per grade. Large lists now run as one session over their files, the way they were
  labelled, and any test not reported as passed is rerun alone. So batching can only save time; it
  can't fail a test. A grade now takes seconds.
