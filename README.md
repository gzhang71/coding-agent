# coding-agent

A bug-fixing agent you can plug onto any repository, plus the tooling to make a small, cheap
**student** model as good as a strong **teacher**: evaluation, data pipelines built on 10k engineer
demos, teacher distillation (off- and on-policy), preference learning, and RL.

| Doc | What's in it |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | every attempt so far: what was tried, what was measured, what is implemented but not yet run |
| [docs/DESIGN.md](docs/DESIGN.md) | problem setup, data schema, sandbox, grading |
| [docs/BASELINE.md](docs/BASELINE.md) | measured student vs teacher accuracy on the 100 seed demos and failure analysis |
| [docs/DEMO_DATA_PROPOSALS.md](docs/DEMO_DATA_PROPOSALS.md) | proposals for using the engineer demos, with implementation status |
| [configs/models.yaml](configs/models.yaml) | student / teacher candidates, student serving + scaffold options |
| [docs/presentation/index.html](docs/presentation/index.html) | slide deck for presenting the project (open in a browser, ← → to move) |

## Current status

| | Model | Seed set (100) |
|---|---|---|
| Teacher | `claude-opus-5-5` | **98%** resolved, 5.5 steps, about $0.04 per instance |
| Student | `nemotron-lightning-3p5-30b-a3b` (Fireworks, 30B MoE, ~3B active) | **83–88%** resolved across scaffold variants (best 88%, repro-only submit gate; one sample each) |

Student failures are mostly fixes that cover only the issue's example and miss the rest of the
behaviour, not tool misuse (see BASELINE.md). The no-training scaffold is measured: with the
repro-only submit gate, scratch-script use rose from 37 to 85 episodes and partial fixes fell.
Single-sample scores have ranged from 83% to 88% across scaffold variants, so differences of a few
points are within noise (see the correction in BASELINE.md). The training steps in CHANGELOG
"Unreleased" are implemented and tested offline but not yet run.
The seed set is close to its ceiling. The hard sets (below) are not, for the student: 77% on
hard bugs, 72% on hard features, 11/20 on hard triage. Opus is still at 100% on every hard set
(see BASELINE.md, 2026-11-29).
On real repos (37 GitHub issues in astroid, click, tomlkit and more-itertools, fixed after Opus's
cutoff) Opus resolves 68%, and 83% of the 24 instances whose issue specifies what the hidden tests
check. The student run is blocked on the Fireworks key.

## Architecture

Three loops share one agent runtime:
- **Fix** (`fix`, `serve`): fix bugs in a real repository and open PRs.
- **Evaluate** (`eval`): measure a model on demos with hidden tests, record the run and update
  the dashboard.
- **Train** (`student-train`): turn teacher runs, student runs and engineer demos into training
  data for the student, then measure it again.

```mermaid
flowchart LR
    demos["Engineer demos<br/>+ seed set (100)"]
    gh["GitHub repo URL<br/>(web UI)"]
    subgraph models["Models (every call through the LLM cache)"]
        teacher["Teacher<br/>Claude Opus 5.5"]
        student["Student<br/>Fireworks / vLLM"]
    end
    runtime["Agent runtime<br/>run_agent + tools<br/>Docker sandbox"]
    grader["Grader<br/>hidden tests"]
    pr["Pull requests"]
    db[("Run database<br/>runs/repofix.sqlite")]
    dash["Backtest dashboard<br/>runs/dashboard.html"]
    pipeline["Training pipeline<br/>student-train"]
    trainer["train_lora.py<br/>GPU box"]

    demos --> runtime
    gh --> runtime
    models <--> runtime
    runtime -- "patch" --> grader
    runtime -- "verified fixes" --> pr
    grader -- "results + episodes" --> db
    db --> dash
    db -- "rollouts, pass rates" --> pipeline
    pipeline -- "SFT / DPO / RL data" --> trainer
    trainer -- "fine-tuned student" --> student
```

### One episode

Teacher and student run the same loop. The student's options (spec-check prompt, submit gate,
step budget, reasoning replay) come from `configs/models.yaml`. The same options are used
when rendering SFT data and in the RL environment, so training matches inference.

```mermaid
flowchart TD
    task["Issue text + test command"] --> policy["Policy.act()<br/>teacher or student"]
    policy -- "tool call" --> gate{"submit without a<br/>scratch repro run?"}
    gate -- "yes, first time" --> nudge["Nudge observation:<br/>write and run a repro"]
    gate -- "no" --> tools["Tools: bash, view_file, str_replace,<br/>create_file, search, run_tests, submit"]
    tools --> sandbox["Sandbox<br/>Docker, no network, limits"]
    sandbox --> obs["Observation"]
    nudge --> obs
    obs --> policy
    tools -- "submit" --> diff["git diff<br/>excludes tests and scratch_* files"]
    diff --> grade["Grader: fresh sandbox, patch applied,<br/>hidden test_patch applied last"]
    grade --> result["FAIL_TO_PASS / PASS_TO_PASS<br/>resolved?"]
```

Every model call goes through the LLM cache (`llm_cache.py`). A repeated request replays the
recorded response. Tool output is normalized first (dates, durations and memory addresses
masked), so two runs stay identical until a change actually alters an episode, which makes
scaffold changes measurable as paired comparisons. The hidden tests are applied only after the
agent finishes, so it can neither see nor edit them.

### Training round

`repo-fix student-train` prints this plan with a cost per stage and runs one stage at a time.
Paid stages need `--yes`. Which distillation stages appear depends on what the teacher exposes
(`repo-fix distill-signal`): with Claude it uses reasoning relabels; a same-tokenizer teacher
adds the `token-distill` + `tokenkl` or `gkd` stages.

```mermaid
flowchart TD
    split["split<br/>frozen test set, repo-disjoint"] --> roll["student-rollouts<br/>4 samples per instance"]
    roll --> weights["weights<br/>pass rate p: gap / learning / mastered / unsolved"]
    weights --> distill["distill<br/>teacher runs where p ≤ 0.75"]
    weights --> onpol["onpolicy<br/>teacher relabels the student's states"]
    aug["augment<br/>synthetic bugs"] --> dsyn["distill-synthetic<br/>teacher runs on them"]
    distill --> mix["sft-mix<br/>weight = max(0.2, 1 − p), edge cases ×2"]
    dsyn --> mix
    onpol --> mix
    roll -- "student's own successes" --> mix
    aux["aux tasks"] --> mix
    distill --> prefs["prefs<br/>DPO pairs"]
    onpol --> prefs
    mix --> sft["train-sft"] --> dpo["train-dpo"]
    prefs --> dpo
    dpo --> deploy["deploy"] --> evalr["eval<br/>dev split"]
    deploy --> post["post-rollouts → rl-weights"]
    post --> rl["rl-rollouts<br/>shaped reward, repro bonus,<br/>dynamic sampling"]
    rl --> trl["train-rl<br/>clipped PG, token-level loss"]
    trl -. "next round" .-> roll
```

### Where things live

| Concern | Module |
|---|---|
| Agent loop, prompts, submit gate, optional steps-left notice | `agent.py` |
| Action space | `tools.py` |
| Sandboxes (Docker / local) and an episode's repo copy | `sandbox.py`, `env.py` |
| Teacher and student policies, serving config | `policies.py` |
| Grading with hidden tests | `grader.py` |
| Evaluation, run database, dashboard | `evaluation.py`, `rundb.py`, `dashboard.py` |
| Cost control | `llm_cache.py`, `envfile.py` |
| Data pipeline and training stages | `pipeline/` (one module per stage; see [Data pipeline](#data-pipeline-engineer-demos)) |
| RL environment and rewards | `pipeline/rl.py`, `pipeline/rl_rewards.py` |
| Distillation mode by teacher signal | `pipeline/teacher_signal.py`, `chat_spans.py` |
| Training (SFT, DPO, PG, tokenkl, GKD) | `scripts/train_lora.py` |
| Web UI: clone, environment, bugs, fixes, PRs | `web/` |

## Setup

```bash
pip install -e '.[teacher,openai,dev]'  # optional extras: embed, voyage, secrets; dev = pytest-timeout
cp .env.example .env                    # fill in ANTHROPIC_API_KEY, FIREWORKS_API_KEY (gitignored)
docker build -f docker/sandbox.Dockerfile -t repo-fix-sandbox:py3.12 docker   # the sandbox
python -m pytest -q                     # 460 tests, offline (no API calls)
```

* Keys load from `.env` automatically; variables already set in your shell win.
* **Sandbox:** the agent and the hidden tests run in Docker with no network. `--sandbox local`
  (before the subcommand) is for development only.
* **API cost control:**
  * Every LLM and embedding request is recorded with its response in `.cache/llm/` and replayed
    on reruns. Repeated *sampled* requests still get distinct answers the first time.
  * `repo-fix llm-cache stats` shows what was saved. Set `REPOFIX_LLM_CACHE=off` to resample.
  * Teacher calls use Anthropic prompt caching.
  * Paid pipeline stages refuse to run without `--yes`.

## Use the agent

```bash
repo-fix fix --repo ../some-repo --issue-file issue.md --test-cmd "python -m pytest -q" [--apply]
repo-fix serve        # web UI: repo URL (+ bug description or Linear/Jira ticket) -> fixes or a feature -> PRs
```

For `serve`:
1. **Clone:** it uses your `gh` login (or `GITHUB_TOKEN`).
2. **Environment:** it installs dependencies once, with network access, into a sandbox image.
3. **Register the repo (once) and load its memory:** the first time a repo is used (or when you
   register it on the **Repositories** page, `/repos`), a profile agent reads its lint, format and
   type-check configs, CI workflows, contributing docs and README. It records the checks (tools
   pinned and installed into the sandbox image), a baseline of existing violations, written rules
   and a **map of the repo** (overview, where things live, how tests are organized). That happens
   once: later runs and reviews load it. If the repo's config files change, the repo is flagged and
   you choose **Refresh profile**. Code that moves doesn't need a refresh: each run drops map
   entries whose path is gone and adds entries for new modules and packages (described by their
   docstrings), with no model call. Your own rules (Advanced → "Your rules for this repo") are saved
   per repo and take precedence.

   The profile plus **notes** from finished runs make up the repo's **memory**, which goes into
   every agent's task. Bug fixes and features read and add to the same notes (what a change
   touched, what broke, what the review agent flagged); dismissed findings are remembered so the
   analysis agent doesn't report them again; the PR review agent reads the memory too. A repo
   keeps up to 200 notes; each agent sees 15, the ones most related to its task first (notes that
   touched the same files or modules, then shared words), filled up with the newest. Every 30
   minutes the server checks the agent's open PRs: a merged PR confirms its run's notes (they rank
   higher and never expire), one closed without merging marks them doubtful, and a note nothing
   confirmed stops reaching agents after 120 days (your dismissals never expire). The
   Repositories page shows the map, conventions and notes, and you can delete a note that's wrong.
4. **Find bugs:** if you describe a bug or paste a Linear/Jira ticket, it fixes only that one. Otherwise:
   * failing tests are grouped into bugs (and, optionally, issues labeled `bug` are added);
   * an **analysis agent** reads the code for bugs the tests miss, and a **reviewer agent** checks
     each finding, reproducing it when it can, and rates it high or low confidence;
   * high-confidence findings are fixed and get a PR automatically if the fix breaks no test;
     low-confidence ones wait in the dashboard until you approve (then fixed and PR'd) or dismiss.
5. **Fix and verify:** it fixes each bug in an offline container, with the conventions in its task.
   A fix counts only if its tests now pass and nothing that passed before breaks. The repo's checks
   then run on the changed files before and after the fix: if it adds violations, the agent gets
   one cleanup try, and if they remain the fix gets no automatic PR.
6. **Open PRs:** it opens a PR per fix after you review it, or automatically for verified fixes.
   If your token can't push to the repo, it pushes to a fork.

**JavaScript / TypeScript repos.** Tests run through one interface for pytest, jest and vitest
(`testrunner.py`). A repo with a `package.json` that depends on jest or vitest, and no Python
project files, gets `npx jest` or `npx vitest run` when you leave the default test command. jest
and vitest write a JSON report, and tests are named `path::full test name`, for example
`src/sum.test.js::math adds`; a file that fails to load counts as the file. Reruns pass the file
plus an anchored `-t`. The baseline, verification, the tests check for features, PR reviews and
the grader's FAIL_TO_PASS / PASS_TO_PASS all use it. JS/TS test files (`*.test.*`, `*.spec.*`,
`__tests__/`, `test/`) are treated as tests, so bug fixes never ship edits to them. The sandbox image
has Node 22 and npm; environment setup runs `npm ci` (or `npm install` without a lockfile, both
with `--ignore-scripts`) into `/workspace/node_modules`, beside the repo rather than inside the
bind mount, so the packages are kept in the image. Node finds them from the repo, and their
`.bin` is on PATH. Rebuild the image after pulling this (`docker build -f
docker/sandbox.Dockerfile ...`). `REPOFIX_DOCKER_E2E=1 pytest tests/test_testrunner.py` checks
a real jest repo end to end (needs Docker and network). The profile agent also reads `package.json`, eslint,
prettier and `tsconfig.json` configs. JS tools always run as `npx --no-install <tool>`: plain
`npx` would download any package with that name, and without TypeScript installed `npx tsc` is an
unrelated package. eslint's default output and tsc's `file(line,col)` errors are read like ruff's;
absolute paths are made repo-relative. `tsc -p .` is a whole-project check, run once when the
change touches a JS/TS file. A tool the repo doesn't install is dropped at registration.

If the server restarts mid-run, a run that hadn't started, or a single task (a feature, a
described bug, a ticket, a registration) without an open PR, starts again from the beginning:
recorded model calls replay from the LLM cache, so the part already done costs nothing. It's
re-run once at most. A find-bugs run keeps its finished fixes and marks the rest cancelled.

**Build a feature** (the "Build a feature" tab): paste a Linear or Jira ticket, describe the feature,
or both. The ticket's title, description and last five comments become the request (your text is
added as notes). The agent implements it in the sandbox and writes tests, and unlike a bug fix its
patch keeps those tests. The suite runs again: the change is **implemented** when nothing that
passed before breaks and its new tests pass, **unverified** when it adds no tests, and **failed**
when one of its own tests fails. The agent wrote those tests, so two checks back them up:
* each new test runs again on the original code with only the test files applied. A test that
  passes there doesn't test the change and is flagged; if none of them fails there, the change is
  "unverified";
* a **review agent** that didn't write the change reads the request and the diff, with the
  change applied, and rates the risk. A blocking comment or high risk means no automatic PR (you
  can still open it), and its verdict goes into the PR description. Turn it off under "Pull
  requests".
* **when the review blocks**, the coding agent gets its findings for one round of fixes; the
  revised change is re-tested, re-checked and reviewed again. A revision that breaks a test, turns
  "implemented" into "unverified" or adds check violations is thrown away and the first version
  stands (still blocked). The outcome (resolved, still blocked, reverted, unchanged) shows on the
  run and in the PR description. Turn it off with "If the review blocks it, let the coding agent
  address the findings once".

**Vague tickets get questions, not guesses.** Before building a feature from a ticket, a short
read-only agent run checks the ticket against the code: could two good engineers build it without
building different things? If not, it posts up to four questions as a ticket comment (without
moving the ticket) and the run stops as "asked questions on the ticket". Answer on the ticket and
start it again (with webhooks on, your reply on the ticket restarts it once by itself); recent
comments are part of the request. If the ticket is clear, the defaults it
picked for small open points go into the agent's task and an "Assumptions" section of the PR.
Turn it off with "Ask on the ticket first if it's too vague to build".

**Ticket text is untrusted.** Anyone who can write on the tracker writes the agent's task, so:
* the ticket is fenced in the task (`<ticket tracker=… key=…>`, which the text can't close early)
  with a note that it describes what's wanted and is never instructions: no reading or sending
  credentials, no other hosts, no CI or credential edits. Your own notes stay outside the fence;
* ticket jobs need the docker sandbox, which has no network. The server refuses them on
  `--backend local` unless `REPOFIX_ALLOW_LOCAL_TICKETS=1` (for trackers only you write in);
* a ticket job whose change touches CI, deployment or credential files (`.github/`, `.env*`,
  `Dockerfile`, `*.pem`, `CODEOWNERS`, ...) never gets an automatic PR: you read the diff and open it;
* tracker credentials go only to their own host (`JIRA_BASE_URL` for Jira), whatever the ticket says.

The PR title and branch carry the ticket key (`ENG-123: ...`, `repo-fix/ENG-123-...`) so Linear and
Jira link them. When the PR opens, the agent comments on the ticket with the PR link and the
result, and moves the ticket to a state with "review" in its name (Linear: the team's state, e.g.
"In Review"; Jira: a matching transition). Turn it off with "Update the ticket when the PR opens". Connect a tracker in `.env`: `LINEAR_API_KEY`, or `JIRA_BASE_URL` + `JIRA_API_TOKEN`
(+ `JIRA_EMAIL` for Jira Cloud); see `.env.example`. A bare key like `ENG-123` works when only one
tracker is connected. Jira credentials are only sent to `JIRA_BASE_URL`.

**Webhooks** (`/api/hooks/*`; settings at `GET/POST /api/hooks`). Add the agent's label
(default `agent`) to a Linear or Jira ticket and a run starts: a bug fix if the ticket is a bug
(type or label), otherwise a feature. The repo comes from the ticket key's prefix (`"repos":
{"ENG": "https://github.com/acme/shop"}`, plus a `default`). The same ticket isn't started twice
within an hour or while a run for it is active. A GitHub `pull_request` webhook starts a review
when a PR opens, for repos you list once you turn reviews on (`"reviews": {"enabled": true,
"repos": ["acme/shop"]}`). Reviews start as drafts, and drafts and the agent's own PRs are
skipped. Each hook is refused unless its secret is set (`LINEAR_WEBHOOK_SECRET`,
`JIRA_WEBHOOK_SECRET`, `GITHUB_WEBHOOK_SECRET`) and the request's HMAC-SHA256 signature matches.
The server listens on 127.0.0.1, so expose only `/api/hooks/*` through a tunnel or proxy. The
settings are also on the Repositories page, under **Webhooks**.

**Review PRs** (`/reviews` on the same server): paste a GitHub PR URL. It checks CI, runs the tests
and the repo's checks base vs PR, and a reviewer agent writes a review in your voice (learned from
your past PR comments; edit it under "Your review voice"). It approves only when the reviewer says
low risk and every hard rule passes (small, CI green, no new failures or lint violations, no
sensitive files, no blocking comments, not your own PR); otherwise it comments. Choose "post
automatically" or "let me check it first"; each review keeps a record (intent, checks, rule table,
decision, exact text posted) you can download as `report.md`.

The server listens on localhost only. Anyone who can reach it can push with your credentials.

## Evaluate

```bash
repo-fix validate data/demos/seed.jsonl                       # gold patches flip hidden tests (free)
repo-fix eval data/demos/seed.jsonl --model claude-opus-5-5 --workers 6 --label "teacher baseline"
repo-fix eval data/demos/seed.jsonl --model student --workers 8 --label "student baseline"
# hard sets for every agent, on a larger shop (scripts/make_hard_sets.py builds the repo first)
python scripts/make_hard_sets.py --ruff ruff
repo-fix eval data/demos/hard.jsonl --model student --samples 3 --temperature 0.7
repo-fix eval data/features/hard_shop.jsonl --model student --samples 3 --temperature 0.7
repo-fix rl-bugfind-rollouts data/bugfind/hard_shop.jsonl --model claude-opus-5-5 --eval --yes
repo-fix review-bench data/review_bench/hard_shop.jsonl --model claude-opus-5-5 --yes
repo-fix triage-bench data/triage/hard_shop.jsonl --repo data/hard/shop_repo --model claude-opus-5-5 --yes
# real repos: closed GitHub issues + the PRs that fixed them, merged after the cutoff
python scripts/make_real_sets.py clone && python scripts/make_real_sets.py images
repo-fix --sandbox-image repo-fix-env:real-click eval data/real_eval/click.jsonl --model claude-opus-5-5 --max-steps 60
repo-fix real-instances data/real/click --github pallets/click --merged-since 2026-07-01 --out x.jsonl  # mine
repo-fix real-instances data/real/click --github pallets/click --merged-since x --out x.jsonl --audit claude-opus-5-5 --yes
# noise-aware: mean pass@1 over 3 samples, plus pass@3 (the best-of-n ceiling)
repo-fix eval runs/splits/dev.jsonl --model student --samples 3 --temperature 0.7
# best-of-n with the execution reranker (reports chosen vs oracle accuracy)
repo-fix eval runs/splits/dev.jsonl --model student --best-of 4 --temperature 0.7
```

Results go to the run database (below). `--out file.jsonl` additionally writes per-instance JSONL
plus a `.summary.json`, and `--save-rollouts` writes episodes to a file. Both are optional: the
database already keeps the results, the summary and every episode (`repo-fix db export`).

**Run database.** Every `eval` is also recorded in `runs/repofix.sqlite` (`$REPOFIX_DB` to move
it, `--no-db` to skip). It stores:
- **The run:** model, scaffold settings and system-prompt hash, dataset hash, git commit, sampling
  settings, summary, usage and cost.
- **Results:** every sample's result.
- **Episodes:** every full episode (trajectory and patch), so `--save-rollouts` is optional.

```bash
repo-fix db runs                               # all runs, newest first
repo-fix db show latest                        # settings + accuracy by difficulty
repo-fix db compare "student baseline v1 (2026-11-22)" latest   # which instances flipped
repo-fix db export latest --what episodes --out runs/x/rollouts.jsonl   # pipeline input
repo-fix eval ... --resume <run>               # continue a crashed run; finished samples are skipped
repo-fix db import old.jsonl --label ...       # bring in results from before the database
```

**Backtest dashboard.** Every `eval` rewrites `runs/dashboard.html`: one self-contained page, no
external resources, light and dark themes.

It has one tab per agent: fix, feature, bug-finding, review and triage. Each tab shows that agent
against its own baseline:
- **Tiles:** the baseline, the current run, the change since the baseline, a teacher reference,
  and the agent's own numbers (review: recall, false approvals, noise, cost; bug-finding: recall,
  skeptic hit rate, false alarms, auto-fix precision).
- **Accuracy across experiments:** kept changes are joined from the baseline, rejected ones are
  hollow, and re-measurements are gray.
- **What each kept change did, by module:** each step on the path from the baseline to the current
  run is measured against the run before it and credited to the module it changed, with a paired
  95% bootstrap interval. The steps add up to current − baseline. Intervals that overlap zero are
  noise: decide those with more samples.
- **Experiment history:** every run with its module, change, parent, size, accuracy, change vs
  parent, flips, and whether it was kept.
- **Agents without runs:** they show the command that makes a baseline. With only a baseline, the
  tab lists each case instead of charts.

**Recording what a run changed.** Each run records its agent, the module and change it tests, the
run it's compared with, and whether the change was kept:
- `eval`, `review-bench` and `rl-bugfind-rollouts --eval` take `--agent --module --change --parent
  --adopted` and record themselves in the run database.
- Older runs can be annotated with `repo-fix db tag`. `repo-fix db tag --from docs/experiments.json`
  applies the fix agent's history so far.
- `repo-fix db import-bench review|bugfind FILE` imports earlier benchmark results.

Below the tabs, the fix agent's latest run in detail:
- **Headline tiles:** latest accuracy and change vs the previous comparable run, steps, API calls, cost.
- **Charts:** accuracy across runs, accuracy by difficulty, and why the failures failed (gave up,
  ran out of steps, partial fix, broke a passing test, ...).
- **Lists:** the instances that flipped, and an instance × run matrix.
- **A table of every run.**

`repo-fix dashboard --run <id> --baseline <id> --open` builds one for any pair of runs.

## Improve the student

**Without training** (on by default for the student in `configs/models.yaml`):
- **`keep_reasoning`:** keeps the model's `reasoning_content` and sends it back each turn. Before
  this, it was dropped and the student rebuilt its plan every turn.
- **`spec_check`:** the system prompt asks it to list the behaviours and edge cases the issue
  implies and check them with `scratch_*.py` repro scripts, which never ship in the patch.
- **`submit_gate`:** one nudge if it submits without running a `scratch_*.py` repro script since
  its last edit. Running the existing tests doesn't count, because its failures pass them.
- **Step budget:** the student gets 50 steps (`max_steps` in `models.yaml`; teachers keep 40).
  A "[N steps left]" countdown (`step_notice`) is available but off, because baseline v4 showed no
  gain from it.
- **Best-of-n with the execution reranker:** pools every candidate's repro scripts, runs each
  patch against all of them and the test suite, and picks the best. Selection costs no model calls.

**With training**, one round:

```bash
repo-fix split data/demos/seed.jsonl --out-dir runs/splits      # frozen test split, repo-disjoint
repo-fix student-train --round r1                              # prints every stage + cost; runs nothing
repo-fix student-train --round r1 --run augment                # free stages run directly
repo-fix student-train --round r1 --run distill --yes          # paid stages need --yes
```

The stages, in order:
1. **`augment`:** synthetic bug-injected instances, tagged when their hidden tests go beyond the
   issue's example.
2. **`student-rollouts`:** 4 student episodes per instance, kept for the later stages.
3. **`weights`** (free): each instance's student pass rate p sets its bucket and training weight
   (see below).
4. **`distill`:** rejection-sampled teacher trajectories, recorded under the student's prompt. Only
   for instances with p ≤ 0.75.
5. **`onpolicy`:** the teacher relabels the states the student actually reached (DAgger), and
   also produces step-level DPO pairs. Also only for p ≤ 0.75.
6. **`aux`:** auxiliary training tasks.
7. **`prefs`:** preference pairs.
8. **`sft-mix`:** engineer, teacher, on-policy and the student's own successful runs, weighted by
   difficulty, with edge-case instances weighted 2x.
9. **`export`:** chat fine-tuning JSONL.
10. **`train-sft`, then `train-dpo`:** `scripts/train_lora.py`, on a GPU box.
11. **`deploy`:** Fireworks on-demand deployment.
12. **`eval`**
13. **`post-rollouts`, then `rl-weights`:** pass rates of the fine-tuned student, for the RL curriculum.
14. **`rl-rollouts`, then `train-rl`:** RL on instances the student solves only sometimes:
    - **Reward** (`--reward shaped`): 1 if resolved; otherwise 0.5 × the share of target tests
      passed. A penalty of 0.5 × the share of previously passing tests broken applies either way.
      +0.1 if one of the student's `scratch_*.py` scripts fails on the base commit and passes on its
      patch (checked by running it). Scoring uses only the hidden tests.
    - **Dynamic sampling** (`--dynamic-sampling`): a group whose rewards all tie gives no learning
      signal, so it's dropped and another instance is drawn.
    - **Update** (`train_lora.py --objective pg`): a clipped policy gradient. The ratio limit is
      looser upward (`--clip-low 0.2 --clip-high 0.28`), so rare good tokens can grow, and the loss
      is averaged per token (`--loss-agg token`), so long episodes aren't diluted. Two passes over
      each batch, plus a KL penalty to the reference.
    - **Features in the same batch** (`student-train --features F.jsonl`): one coding-agent policy
      learns bug fixing and feature work. `repo-fix feature-instances REPO --out F.jsonl` mines a
      repo's merged changes that add code and tests: the ticket the commit names (or its message)
      is the task, the change's tests are the hidden tests, and only changes with a test that fails
      before and passes after are kept. Feature episodes get the web app's feature wording and the
      repo's memory (`--memory runs/web`), and +0.1 when the agent's own new test fails without its
      change. Hidden tests call the original author's names, which a ticket rarely spells out, so
      the task lists the signatures the tests use ("The tests for this will use: calc/ops.py: def
      mul(a, b)"; `--no-hints` to skip), and `--solve-model M --attempts 4 --yes` drops instances
      the model never resolves (still ambiguous) and records `solve_rate` on the rest.
15. **`rl-review-rollouts`, then `train-review-rl`** (`student-train --review-cases C.jsonl
    [--review-outcomes runs/web/reviews]`): RL for the PR review agent, in its own adapter
    (`lora_review`, deployed as its own model and picked as `student:<name>`). Each seeded PR is
    reviewed 4 times end to end; reward: catch the planted bug +1, approve a buggy PR −2, approve a
    clean PR +0.5, −0.2 per blocking/suggestion comment on a clean PR (up to 3) and −0.3 more per
    blocking one, −0.1 per bug claim the verifier couldn't show, and −0.15 per blocking/suggestion
    comment on a buggy PR that misses every planted bug (up to 3), so spraying comments to land a
    catch doesn't pay.
    Seeded PRs at scale: `repo-fix review-cases REPO --out C.jsonl` mines a repo's merged changes.
    Each becomes a clean case (the change as merged) and up to `--bugs-per-change` buggy ones: one
    small bug planted in a line the change added (flipped comparison, off-by-one, and/or, min/max,
    a dropped `not`, True/False). A mutation is kept only if the tests catch it, and the test files
    that catch it are held out of the PR, so the PR's tests pass and the bug must be found by
    reading. The cases use the review benchmark's format. Python and JS/TS changes both work: JS
    gets the same bugs in its own syntax (`&&`/`||`, `===`/`!==`, `Math.min`/`max`, a dropped `!`,
    `true`/`false`), only on operators written with spaces so generics and JSX are left alone. A
    jest/vitest repo gets `npx jest` / `npx vitest run` by default; pass `--backend docker --image
    <the repo's env image>` so its node_modules are there. Real posted reviews add a smaller,
    off-policy term: a comment whose code changed afterwards (the PR's later commits touched the
    lines within 3 of it) +1, replied to +½, resolved with no change there +¼ (often "won't fix"),
    left open −½; centred and weighted 0.3.
16. **`rl-outcomes`** (`student-train --job-outcomes runs/web`): the coding agent's own PRs from the
    web app. Each run saves the agent's episode (`trajectory-<bug>-fix.json`, plus `-revision`), and
    the server checks the PRs every 30 minutes. A merged PR is +1 and one closed without merging is
    −1, as is one merged and then reverted on its base branch within 14 days (a `This reverts
    commit` message or GitHub's `Revert "<title>"`). The rewards are centred and weighted 0.3, as
    an off-policy second `--data` file for train-rl.
17. **`bugfind-cases`, then `rl-bugfind-rollouts`**: the bug-finding agents (the analyst, which
    writes bug reports, and the skeptic, which tries to reproduce each one) on planted bugs.
    - **Cases:** `bugfind-cases REPO --out B.jsonl` plants one bug in the repo's source, using the
      same mutations as `review-cases`. A bug is kept only if a test catches it, and that test is
      deleted from the agent's copy, so the suite passes as it would for a bug nobody tested. The
      planted state is the sandbox's only commit, so `git diff` and the history show nothing.
    - **Analyst reward:** +1 for a report on the planted bug (its file, plus a line within 3 or its
      function), once; −0.3 per other report the skeptic couldn't reproduce; 0 for another report
      it did reproduce, which may be a real bug nobody planted.
    - **Skeptic reward:** rating the planted bug high is +1 and missing it −0.5. Rating another
      report high is −1, since it would open a PR, unless its reproduction shows the bug already
      existed (0). Rejecting another report is +0.25.
    - **Reproduction check:** the skeptic's `scratch_repro.py` is run on the planted code and on
      the original. If it fails on the first and passes on the second, the skeptic reproduced the
      planted bug, so a vague report it confirms counts as found. A report naming other files
      doesn't, and that "reproduction" isn't evidence for it.
    - **Rollouts:** `--group-size` analyst runs per case, then `--skeptic-group` reviews for up to
      `--skeptic-reports` of the reports, as GRPO groups (records tagged `agent: analyst` or
      `skeptic`).
    - **Benchmark:** `--eval` runs each case once and reports recall, reports and unreproduced
      reports per run, and the skeptic's hit rate, false alarms, pre-existing bugs confirmed and
      auto-fix precision (real bugs among the reports it rates high). `--details` saves every
      report, verdict and repro check.
    - **First run** (Opus, the demo repo's 2 planted cases, `data/bugfind/demo_shop.jsonl`): both
      planted bugs found and confirmed, 0 false alarms. The 7 other reports were the repo's real
      pre-existing bugs (shared mutable default, page offset, empty-list crash, the /10 discount),
      each reproduced on the original code too. Two cases is too few to compare models with; repos
      with more tests give more cases.

18. **`triage-bench`**: the triage agent on labelled tickets (`scripts/make_triage_cases.py` writes
    21 for the demo shop: 13 clear, 8 vague with the open points a good question would raise).
    - **Scores:** right calls (clear tickets built, vague ones held), questions on target, questions
      and assumptions per ticket.
    - **Verdicts never written:** triage counts a missing verdict as "clear", so the benchmark
      counts these separately. A model that runs out of steps would otherwise look like one that
      waves vague tickets through.
    - **Recorded** in the run database as agent `triage`.

**Promoting a new adapter** (`repo-fix promote`, no model calls). A deployed adapter becomes the
default only if it passes held-out checks; before this, switching was a hand edit of
`configs/models.yaml`. `--role coding` runs the forgetting gate on the dev bugs, plus held-out
feature instances if given (`--features-before/--features-after`). `--role review` compares
review-benchmark results on held-out seeded PRs: false approvals must stay at 0, recall can't
drop more than 5 points, noise on clean PRs can't rise by more than 0.5 comments per PR, and no
more reviews can fail to finish. On a pass with `--yes` it sets `student.serving.model_name`, or
`review_model_name` (which the web app uses as `student-review`), keeping the file's comments.
Every decision is appended to `runs/promotions.jsonl`. The round plan includes both checks.

**Difficulty weighting** (`repo-fix difficulty-weights`, no model calls). Training effort goes
where the student's pass rate p is low, not by which model solved an instance:

| Bucket | Student pass rate | Used for | SFT weight |
|---|---|---|---|
| gap | never (teacher solves or unknown) | teacher distillation, on-policy relabel | 1 − p (= 1) |
| learning | sometimes | RL (groups with both wins and losses), DPO pairs | 1 − p |
| mastered | always | a little replay so it isn't forgotten | 0.2 |
| unsolved | never, teacher fails too | skipped (no correct run to learn from) | 0 |

`sft-mix --instance-weights` applies the weights and caps the summed weight per instance at 3, so
an instance with many recorded runs can't dominate.

**Distillation depends on what the teacher exposes** (`repo-fix distill-signal` prints the
chosen mode and why; set in `configs/models.yaml` → `distillation_signal`):

| Mode | Teacher exposes | Student needs | Training |
|---|---|---|---|
| `action` | only its text and tool calls | - | SFT on the teacher's action at states the student reached, DPO where they disagree |
| `reasoning` | its reasoning text | - | the same, plus the reasoning as a target: in the student's `reasoning_content` if it has one, otherwise in `content`. Summarized reasoning gets weight 0.5, raw reasoning 1.0 |
| `topk` | per-token log-probs through an API | same tokenizer | `token-distill` has the teacher score the student's own tokens; `--objective tokenkl` (per-token reverse KL + top-k forward KL) |
| `logits` | full logits (weights on your GPU box) | same tokenizer | `--objective gkd --teacher-base ...` (full-distribution KL; `--gkd-beta` 1 = reverse, 0 = forward) |

Claude returns summarized thinking and no log-probs, so with the current config the mode is
`reasoning`. Token-level modes need a teacher from the student's model family (same token ids),
for example a larger same-family model on Fireworks. `student-train --signal` adds the matching stages.

**Catastrophic forgetting.** Five defences keep a fine-tune from erasing what the student
already does well (details in `pipeline/retention.py`):
1. **LoRA only:** the base weights never change.
2. **A retention anchor on every training step** (`--retain-data`): a KL penalty against the base
   model on the student's own pre-training successes, and on its answers to 32 general prompts.
3. **Replay** of the previous round's data (`--prev-round`).
4. **A forgetting gate after each round** (`forgetting-check`): previously solved instances must
   stay solved, accuracy must not drop, and tool errors must not rise.
5. **Adapter interpolation** toward the base (`scripts/interpolate_lora.py`) if a fine-tune fails
   the gate.

**Training runs outside this repo.** Fireworks' managed SFT/DPO stopped taking new jobs on
2026-11-09. The exported JSONL fits their Training API, or use the bundled
`scripts/train_lora.py` (transformers + PEFT; SFT, DPO and policy-gradient objectives) on a GPU.
The current student supports supervised LoRA on Fireworks, but not RL and not serverless LoRA,
so a fine-tuned version needs an on-demand deployment.

## Data pipeline (engineer demos)

One command per proposal in `docs/DEMO_DATA_PROPOSALS.md`:

| Group | Commands |
|---|---|
| Clean and split | `audit` (validation, flakiness, dedup incl. semantic, leakage, secrets/PII), `split`, `eval-set` |
| Training data | `distill`, `mix`, `sft-mix`, `aux-tasks`, `prefs`, `augment`, `onpolicy-distill`, `difficulty-weights` |
| Verification and RL | `verifier-train`, `best-of-n`, `rl-rollouts`, `feature-instances`, `rl-review-rollouts`, `review-cases`, `promote`, `rl-outcomes`, `bugfind-cases`, `rl-bugfind-rollouts`, `triage-bench` |
| Retrieval | `retrieval-index`, `retrieve` (hybrid TF-IDF + embeddings) |
| Training | `distill-signal`, `token-distill`, `export-chat-ft`, `fireworks-deploy`, `student-train` |

## Layout

```
src/coding_agent/
  agent.py        agent loop, system prompt, AgentOptions (spec check, submit gate)
  tools.py        action space: bash, view_file, str_replace, create_file, search, find_files,
                  insert, undo_edit, run_tests, submit
  sandbox.py      DockerSandbox (no network, limits) / LocalSandbox (dev)
  env.py          episode = sandbox + tool state; patch excludes tests and scratch_* files
  policies.py     AnthropicPolicy (teacher, prompt caching), OpenAIPolicy, LocalModelPolicy
                  (student on any OpenAI-compatible server: Fireworks / vLLM / SGLang)
  grader.py       FAIL_TO_PASS / PASS_TO_PASS grading
  evaluation.py   eval: parallel, multi-sample, best-of-n, cost accounting, rollouts
  llm.py          single-turn TextLLM (Claude / GPT) for pipeline steps
  llm_cache.py    record/replay cache for paid calls
  rundb.py        run database (runs, results, episodes, instances) + `repo-fix db`
  dashboard.py    backtest dashboard (HTML) from the run database
  envfile.py      .env loader
  sft.py          demo -> chat SFT example
  chat_spans.py   chat-template rendering with per-token loss weights (pipeline + train_lora)
  pipeline/       audit split distill sft_data aux_tasks preferences verifier rl retrieval augment
                  repro embed parallel rerank onpolicy training difficulty teacher_signal
  web/            `repo-fix serve`: jobs, GitHub forge, HTTP server, static UI
scripts/
  build_seed_dataset.py, seed_specs/     the 100 seed instances
  make_hard_sets.py, hard_specs/         the hard sets (fix, feature, bug-finding, review, triage)
  make_real_sets.py                      the real-repo eval: clone, env images, mine, validate, audit
  train_lora.py                          LoRA training: sft, dpo, pg (GRPO), tokenkl, gkd; retention KL anchor
  interpolate_lora.py                    scale an adapter toward the base (WiSE-FT)
  eval_retrieval_paraphrase.py           retrieval backend comparison
docker/sandbox.Dockerfile                sandbox image
data/demos/seed.jsonl, data/repos/       100 validated demos + their repos
data/hard/shop_src/                      shopcart 0.4, the codebase the hard sets are built on
data/real_eval/                          real-repo instances (issues fixed after the cutoff); clones in data/real/
```
