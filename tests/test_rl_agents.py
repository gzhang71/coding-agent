"""RL for the coding agent on features (one policy with bug fixing) and for the PR review agent."""
import itertools
import json
import subprocess
from pathlib import Path

import pytest

from coding_agent.agent import FEATURE_INSTRUCTIONS
from coding_agent.pipeline import feature_data as FD
from coding_agent.pipeline import rl
from coding_agent.pipeline import rl_review as RR
from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import review as R
from coding_agent.web import tickets as T
from test_web import G, make_remote

OPS = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"


@pytest.fixture(autouse=True)
def _no_submit_gate(monkeypatch):
    from coding_agent import agent
    monkeypatch.setattr(agent.SubmitGate, "intercept", lambda self, tool: None)


def _commit(repo, msg, files):
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    subprocess.run(G + ["add", "-A"], cwd=repo, check=True)
    subprocess.run(G + ["commit", "-qm", msg], cwd=repo, check=True)


@pytest.fixture
def history(tmp_path):
    """A repo whose history has one real feature (ENG-9: mul, with tests), a docs change, and a
    change whose new test already passed before it (not gradable)."""
    repo = tmp_path / "shop"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    _commit(repo, "init", {"calc/__init__.py": "", "calc/ops.py": OPS,
                           "tests/test_ops.py": "from calc.ops import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"})
    _commit(repo, "ENG-9: add mul()\n\nWe need multiplication for the cart.", {
        "calc/ops.py": OPS + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from calc.ops import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n"})
    _commit(repo, "docs", {"README.md": "# shop\n"})
    _commit(repo, "tidy sub and test it", {
        "calc/ops.py": (repo / "calc/ops.py").read_text().replace("return a - b", "return (a - b)"),
        "tests/test_sub.py": "from calc.ops import sub\n\ndef test_sub():\n    assert sub(3, 1) == 2\n"})
    return tmp_path, "shop"


# ---- feature instances ---------------------------------------------------------------------------
def test_feature_instances_from_history(history):
    root, name = history
    demos = FD.build(name, str(root), backend="local", context="Notes: carts use calc.ops.")
    assert [d.instance_id.split("-feat-")[0] for d in demos] == ["shop"]           # docs + tidy skipped
    [d] = demos
    assert d.FAIL_TO_PASS == ["tests/test_mul.py::test_mul"]
    assert d.PASS_TO_PASS == ["tests/test_ops.py::test_add"]        # the rest of the suite must keep passing
    assert "def mul" in d.patch and "test_mul" not in d.patch and "def test_mul" in d.test_patch
    assert d.problem_statement == ("ENG-9: add mul()\n\nWe need multiplication for the cart."
                                   "\n\nThe tests for this will use:\n- calc/ops.py: def mul(a, b)")
    assert d.metadata["interface"] == ["calc/ops.py: def mul(a, b)"]
    [bare] = FD.build(name, str(root), backend="local", hints=False)
    assert bare.problem_statement == "ENG-9: add mul()\n\nWe need multiplication for the cart."
    assert d.metadata == {**d.metadata, "kind": "feature", "ticket": "ENG-9", "context": "Notes: carts use calc.ops."}
    ticket = T.Ticket("linear", "ENG-9", "Add mul()", "Carts multiply quantity by price.")
    [d2] = FD.build(name, str(root), backend="local", fetch=lambda key: ticket)
    assert d2.problem_statement.startswith(ticket.for_agent())                           # the ticket beats the message


def test_interface_hints_name_only_what_the_tests_use():
    src = ("diff --git a/pkg/m.py b/pkg/m.py\n--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1,2 +1,12 @@\n"
           "+def is_expired(coupon,\n+               now=None):\n+    return False\n"
           "+def _helper(x):\n+    return x\n+class Wallet:\n+    pass\n+def unused(a):\n+    pass\n"
           "+async def fetch_rate(code: str) -> float:\n+    return 1.0\n")
    tests = ("diff --git a/tests/test_m.py b/tests/test_m.py\n--- /dev/null\n+++ b/tests/test_m.py\n@@ -0,0 +1,4 @@\n"
             "+from pkg.m import is_expired, Wallet, fetch_rate, _helper\n+def test_x():\n+    assert not is_expired(1)\n")
    assert FD.interface_hints(src, tests) == ["pkg/m.py: def is_expired(coupon, now=None)", "pkg/m.py: class Wallet",
                                              "pkg/m.py: async def fetch_rate(code: str) -> float"]
    assert FD.with_hints("Do it.", []) == "Do it."


def test_filter_solvable_drops_instances_nobody_resolves(history):
    root, name = history
    [d] = FD.build(name, str(root), backend="local")
    import copy
    d2 = copy.deepcopy(d)
    d2.instance_id = "shop-feat-hard"
    calls = []

    def fake_pass_at_k(factory, demos, k, **kw):
        calls.append((len(demos), k))
        return {d.instance_id: 3, d2.instance_id: 0}

    kept, dropped = FD.filter_solvable([d, d2], lambda: None, attempts=4, pass_at_k=fake_pass_at_k)
    assert [x.instance_id for x in kept] == [d.instance_id] and [x.instance_id for x in dropped] == ["shop-feat-hard"]
    assert kept[0].metadata["solve_rate"] == 0.75 and calls == [(2, 4)]


def test_filter_solvable_runs_real_attempts(history):
    root, name = history
    [d] = FD.build(name, str(root), backend="local")
    kept, _ = FD.filter_solvable([d], _policy(MUL), attempts=2, root=str(root), backend="local")
    assert kept and kept[0].metadata["solve_rate"] == 1.0
    kept, dropped = FD.filter_solvable([d], _policy(), attempts=2, root=str(root), backend="local")
    assert not kept and dropped


# ---- coding agent RL on features -----------------------------------------------------------------
MUL = ("str_replace", {"path": "calc/ops.py", "old_str": "def sub(a, b):", "new_str": "def mul(a, b):\n    return a * b\n\n\ndef sub(a, b):"})
GOOD_TEST = ("create_file", {"path": "tests/test_mine.py", "content": "from calc.ops import mul\n\ndef test_m():\n    assert mul(2, 5) == 10\n"})
WEAK_TEST = ("create_file", {"path": "tests/test_weak.py", "content": "def test_w():\n    assert 2 * 5 == 10\n"})


def _policy(*actions):
    steps = [("", Action(t, a)) for t, a in actions] + [("", Action("submit", {}))]
    return lambda: ScriptedPolicy(steps)


def test_feature_episodes_share_the_coding_policy_and_earn_the_tests_bonus(history):
    root, name = history
    [d] = FD.build(name, str(root), backend="local", context="Notes: carts use calc.ops.")
    tb = rl.RewardConfig().tests_bonus
    seen = []

    class Recording(ScriptedPolicy):
        def reset(self, system, task):
            seen.append(task)
            super().reset(system, task)

    factories = itertools.cycle([_policy(MUL, GOOD_TEST), _policy(MUL), _policy(MUL, WEAK_TEST), _policy()])
    eps = rl.rollout_group(lambda: next(factories)(), d, group_size=4, root=root, backend="local")
    good, plain, weak, nothing = eps
    assert good.resolved and plain.resolved and weak.resolved and not nothing.resolved
    assert good.breakdown["tests_bonus"] == tb and good.breakdown["tests_check"]["n_fail_on_base"] == 1
    assert plain.breakdown["tests_bonus"] == 0 and weak.breakdown["tests_bonus"] == 0   # weak test passes without mul
    assert good.reward == pytest.approx(plain.reward + tb - rl.RewardConfig().step_penalty)   # one more step
    assert good.advantage_grpo > plain.advantage_grpo > nothing.advantage_grpo
    assert "test_mine.py" not in good.patch                       # its tests never reach the grader
    rec = rl.episode_to_record(good, d)
    user = rec["messages"][1]["content"]
    assert rec["kind"] == "feature" and FEATURE_INSTRUCTIONS in user and "Notes: carts use calc.ops." in user
    env = rl.RepoFixEnv(root, backend="local")
    task, info = env.reset(d)
    env.close()
    assert FEATURE_INSTRUCTIONS in task and "We need multiplication" in task


def test_bug_instances_keep_their_task_unchanged():
    from coding_agent.schema import Demo
    d = Demo("b1", "r", None, "add() is off by one", "pytest", "", [], [], "")
    assert rl.task_statement(d) == "add() is off by one"


# ---- review agent RL -----------------------------------------------------------------------------
def test_seeded_reward():
    buggy, clean = {"kind": "buggy"}, {"kind": "clean"}
    assert RR.seeded_reward(buggy, {"caught": True, "event": "COMMENT"}, [])[0] == 1.0
    assert RR.seeded_reward(buggy, {"caught": False, "event": "APPROVE"}, [])[0] == -2.0
    assert RR.seeded_reward(buggy, {"caught": True, "event": "COMMENT"}, [{"verified": False}])[0] == pytest.approx(0.9)
    assert RR.seeded_reward(clean, {"event": "APPROVE", "noise": 0, "blocking": 0}, [])[0] == 0.5
    assert RR.seeded_reward(clean, {"event": "COMMENT", "noise": 5, "blocking": 1}, [])[0] == pytest.approx(-0.9)


def test_seeded_reward_off_target_comments_cost_on_buggy_prs():
    buggy = {"kind": "buggy"}
    focused = RR.seeded_reward(buggy, {"caught": True, "event": "COMMENT", "off_target": 0}, [])[0]
    sprayed = RR.seeded_reward(buggy, {"caught": True, "event": "COMMENT", "off_target": 8}, [])[0]
    assert focused == 1.0
    assert sprayed == pytest.approx(1.0 - 0.15 * 3)     # capped at max_noise
    assert sprayed < focused


def test_score_counts_off_target_comments():
    from types import SimpleNamespace
    from coding_agent.web.review_bench import score
    case = {"id": "c", "kind": "buggy", "bugs": [{"path": "a.py", "line": 10}]}
    cs = [{"path": "a.py", "line": 11, "severity": "blocking", "body": "x"},
          {"path": "a.py", "line": 40, "severity": "suggestion", "body": "y"},
          {"path": "b.py", "line": 10, "severity": "blocking", "body": "z"},
          {"path": "a.py", "line": 60, "severity": "nit", "body": "w"}]
    r = SimpleNamespace(comments=cs, summary="", status="ready", error=None, decision={"event": "COMMENT"},
                        cost={}, id="r", risk={})
    s = score(case, r)
    assert s["caught"] is True and s["off_target"] == 2
    clean = score({"id": "d", "kind": "clean"}, r)
    assert clean["off_target"] is None


def test_outcome_reward():
    assert RR.outcome_reward(None) is None and RR.outcome_reward({"threads": []}) is None
    assert RR.outcome_reward({"threads": [{"status": "resolved"}, {"status": "open"}]}) == 0.25


def _bench_case(tmp_path):
    bare = make_remote(tmp_path)
    src = tmp_path / "bench_src"
    subprocess.run(["git", "clone", "-q", str(bare), str(src)], check=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
    anchor = "def sub(a, b):\n    return a - b\n"
    return {"id": "neg", "kind": "buggy", "title": "add neg", "repo": str(src), "base_sha": sha,
            "edits": [{"path": "calc/ops.py", "old": anchor, "new": anchor + "\n\ndef neg(a):\n    return a * 1\n"}],
            "bugs": [{"path": "calc/ops.py", "match": "return a * 1"}]}


def test_review_rollouts_reward_catching_the_bug_over_approving_it(tmp_path):
    case = _bench_case(tmp_path)
    catch = {"intent": "x", "summary": "neg() doesn't negate", "risk": "high",
             "comments": [{"path": "calc/ops.py", "line": 9, "body": "returns a, not -a", "severity": "blocking"}]}
    miss = {"intent": "x", "summary": "lgtm", "risk": "low", "comments": []}
    verdicts = itertools.cycle([catch, miss])

    class Reviewer(ScriptedPolicy):
        def __init__(self):
            super().__init__([])

        def reset(self, system, task):
            self._i, self._steps = 0, []
            if system.startswith(R.REVIEW_PROMPT):
                self._steps = [("I'll write the review.", Action("create_file", {
                    "path": R.REVIEW_FILE, "content": json.dumps(next(verdicts))}))]

    recs = RR.seeded_rollouts([case], tmp_path / "rl", model="m", policy_factory=lambda m: Reviewer(),
                              group_size=2, backend="local", verify=False)
    assert len(recs) == 2 and {r["agent"] for r in recs} == {"review"}
    by = {r["reward_breakdown"]["approved"]: r for r in recs}
    assert by[False]["reward"] == 1.0 and by[True]["reward"] == -2.0              # caught vs false approve
    assert by[False]["advantage_grpo"] > 0 > by[True]["advantage_grpo"]
    msgs = by[False]["messages"]
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(R.REVIEW_PROMPT)
    assert "add neg" in msgs[1]["content"] and msgs[2]["role"] == "assistant"
    assert by[False]["loss_mask"] == [m["role"] == "assistant" for m in msgs]


def test_review_rollouts_drop_groups_that_all_tie(tmp_path):
    case = _bench_case(tmp_path)

    class Same(ScriptedPolicy):
        def __init__(self):
            super().__init__([])

        def reset(self, system, task):
            self._i, self._steps = 0, []
            if system.startswith(R.REVIEW_PROMPT):
                self._steps = [("", Action("create_file", {"path": R.REVIEW_FILE, "content": json.dumps(
                    {"intent": "x", "summary": "ok", "risk": "medium", "comments": []})}))]

    assert RR.seeded_rollouts([case], tmp_path / "rl", model="m", policy_factory=lambda m: Same(),
                              group_size=2, backend="local", verify=False) == []


def test_outcome_records_center_on_the_mean(tmp_path):
    store = R.ReviewStore(tmp_path / "reviews")
    traj = {"pass": "general", "model": "claude-opus-5-5", "system": R.REVIEW_PROMPT, "task": "PR #1",
            "steps": [{"thought": "read it", "action": {"tool": "submit", "args": {}}, "observation": "done"}]}
    for resolved in (True, False):
        r = store.create(R.ReviewConfig(pr_url="https://github.com/a/b/pull/1"))
        r.outcome = {"threads": [{"status": "resolved" if resolved else "open"}], "resolved": int(resolved)}
        store.save(r)
        (store.dir(r) / "trajectory-general.json").write_text(json.dumps(traj))
    recs = RR.outcome_records(tmp_path / "reviews", weight=0.3)
    assert sorted(round(x["advantage_grpo"], 3) for x in recs) == [-0.225, 0.225]
    assert all(x["off_policy"] for x in recs)


def test_review_runner_saves_the_reviewer_trajectory(tmp_path):
    from test_review import PR_URL, FakeGitHub, ReviewPolicy, make_pr_remote
    bare, _ = make_pr_remote(tmp_path)
    FakeGitHub.posted, FakeGitHub.settings, ReviewPolicy.seen = [], {}, []
    runner = R.ReviewRunner(R.ReviewStore(tmp_path / "reviews"), backend="local", policy_factory=lambda m: ReviewPolicy(),
                            forge_factory=lambda ref, wd: FakeGitHub(ref, wd, bare))
    r = runner.submit(R.ReviewConfig.from_dict({"pr_url": PR_URL, "profile": False}))
    import time
    while r.status not in R.TERMINAL:
        time.sleep(0.1)
    [t] = RR.trajectories(runner.store.dir(r))
    assert t["pass"] == "general" and t["system"].startswith(R.REVIEW_PROMPT) and "PR #7" in t["task"]
    assert t["steps"][0]["action"]["tool"] == "create_file"


def test_training_round_adds_feature_and_review_rl(tmp_path):
    from coding_agent.pipeline.training import plan
    stages = {s.name: s for s in plan(tmp_path / "r1", tmp_path / "splits", features="f.jsonl",
                                      review_cases="cases.jsonl", review_outcomes="runs/web/reviews")}
    assert stages["rl-rollouts"].argv[1:3] == [str(tmp_path / "splits" / "train.jsonl"), "f.jsonl"]
    assert "--outcomes" in stages["rl-review-rollouts"].argv and "lora_review" in stages["train-review-rl"].external
    assert "rl-review-rollouts" not in {s.name for s in plan(tmp_path / "r1", tmp_path / "splits")}


def test_eval_gives_feature_instances_the_same_task_as_rl_and_the_web_app(history):
    from coding_agent.evaluation import evaluate
    root, name = history
    [d] = FD.build(name, str(root), backend="local", context="Notes: carts use calc.ops.")
    seen = []

    class Recording(ScriptedPolicy):
        def reset(self, system, task):
            seen.append(task)
            super().reset(system, task)

    steps = [("", Action(*MUL)), ("", Action("submit", {}))]
    [rec] = evaluate([d], lambda: Recording(steps), root=str(root))
    assert rec["resolved"] and FEATURE_INSTRUCTIONS in seen[0] and "Notes: carts use calc.ops." in seen[0]
