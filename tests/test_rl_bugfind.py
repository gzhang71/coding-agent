"""RL for the bug-finding agents on planted bugs (pipeline/rl_bugfind.py)."""
import json
import subprocess

import pytest

from coding_agent.env import RepoEnv
from coding_agent.pipeline import rl_bugfind as BF
from coding_agent.schema import Action
from coding_agent.web.analysis import ANALYST_PROMPT

G = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
OPS = ("def add(a, b):\n    return a + b\n"
       "\n\ndef last_index(xs):\n    return len(xs) - 1\n"
       "\n\ndef clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    return min(x, hi)\n")
BUG = {"path": "calc/ops.py", "line": 6, "function": "last_index"}


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "shop"
    (r / "calc").mkdir(parents=True)
    (r / "tests").mkdir()
    (r / "calc" / "__init__.py").write_text("")
    (r / "calc" / "ops.py").write_text(OPS)
    (r / "tests" / "test_ops.py").write_text("from calc.ops import add\n\ndef test_add():\n    assert add(1, 2) == 3\n")
    (r / "tests" / "test_more.py").write_text(
        "from calc.ops import clamp, last_index\n\ndef test_last():\n    assert last_index([1, 2, 3]) == 2\n\n"
        "def test_clamp():\n    assert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0\n")
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=r, check=True)
    subprocess.run(G + ["add", "-A"], cwd=r, check=True)
    subprocess.run(G + ["commit", "-qm", "init"], cwd=r, check=True)
    return r


@pytest.fixture
def case(repo):
    cases = BF.build_cases(str(repo), backend="local", max_cases=10)
    return next(c for c in cases if c["bug"]["function"] == "last_index")


# ---- units ---------------------------------------------------------------------------------------
def test_enclosing_function():
    assert BF.enclosing_function(OPS, 6, "py") == "last_index" and BF.enclosing_function(OPS, 12, "py") == "clamp"
    js = ("export function total(items) {\n  return items.length - 1;\n}\n"
          "const pick = (a, b) => {\n  return a < b ? a : b;\n};\n"
          "class Cart {\n  count(xs) {\n    if (xs.length > 0) { return 1; }\n  }\n}\n")
    assert BF.enclosing_function(js, 2, "js") == "total"
    assert BF.enclosing_function(js, 5, "js") == "pick"
    assert BF.enclosing_function(js, 9, "js") == "count"


@pytest.mark.parametrize("finding,hit", [
    ({"title": "off by one", "location": "calc/ops.py:6"}, True),
    ({"title": "off by one", "location": "./calc/ops.py line 8"}, True),                 # within 3 lines
    ({"title": "last_index is wrong", "location": "calc/ops.py"}, True),                 # the function
    ({"title": "x", "location": "ops.py:last_index"}, True),                             # a path suffix
    ({"title": "x", "location": "", "description": "In calc/ops.py, last_index adds one"}, True),
    ({"title": "x", "location": "calc/ops.py:12"}, False),                               # the wrong line
    ({"title": "x", "location": "calc/ops.py"}, False),                                  # too vague
    ({"title": "last_index is wrong", "location": "calc/other.py:6"}, False),            # the wrong file
])
def test_matches(finding, hit):
    assert BF.matches(finding, BUG) is hit


def test_rewards():
    real = {"real": True, "reproduced": True, "confidence": "high"}
    fake = {"real": False, "reproduced": False, "confidence": "low"}
    assert BF.analyst_reward([{"planted": True, "verdict": fake}])[0] == 1.0              # ground truth wins
    r, bd = BF.analyst_reward([{"planted": True, "verdict": real}, {"planted": True, "verdict": real},
                               {"planted": False, "verdict": fake}, {"planted": False, "verdict": real}])
    assert r == 0.7 and bd["repeats"] == 1 and bd["unreproduced"] == 1 and bd["other_reproduced"] == 1
    assert BF.analyst_reward([])[0] == 0.0
    assert BF.analyst_reward([{"planted": False, "verdict": fake}] * 2)[0] == -0.6      # guessing costs
    assert BF.skeptic_reward(real, True)[0] == 1.0 and BF.skeptic_reward(fake, True)[0] == -0.5
    assert BF.skeptic_reward(real, False)[0] == -1.0 and BF.skeptic_reward(fake, False)[0] == 0.25
    assert BF.skeptic_reward(real, False, "preexisting")[0] == 0.0


def test_classify_repro():
    assert BF.classify_repro(1, "AssertionError", 0) == "planted"
    assert BF.classify_repro(1, "AssertionError", 1, "AssertionError") == "preexisting"
    assert BF.classify_repro(0, "", 0) == "none"                                         # doesn't fail
    assert BF.classify_repro(1, "ModuleNotFoundError: No module named 'x'", 0) == "none"   # didn't run
    assert BF.classify_repro(1, "AssertionError", 1, "ImportError") == "none"


# ---- cases and planting --------------------------------------------------------------------------
def test_build_cases_plants_caught_bugs_and_hides_their_tests(repo, case):
    assert case["bug"]["path"] == "calc/ops.py" and case["bug"]["line"] == 6
    assert case["bug"]["original"] == "return len(xs) - 1" and case["bug"]["planted"] == "return len(xs) + 1"
    assert case["hide"] == ["tests/test_more.py"] and case["known_failing"] == []
    assert all(t.startswith("tests/test_more.py::") for t in case["hidden_tests"])
    others = BF.build_cases(str(repo), backend="local", max_cases=10)
    assert all(c["bug"]["line"] != 10 for c in others)                 # x < lo -> x <= lo survives: no case


def test_max_caught_skips_bugs_many_tests_catch(repo):
    every = BF.build_cases(str(repo), backend="local", max_cases=10)
    assert every and BF.build_cases(str(repo), backend="local", max_cases=10, max_caught=0) == []
    most = max(len(c["hidden_tests"]) for c in every)
    kept = BF.build_cases(str(repo), backend="local", max_cases=10, max_caught=most - 1)
    assert all(len(c["hidden_tests"]) < most for c in kept)


def test_known_failing_skips_tests_in_hidden_files(repo):
    """A test that already failed but lives in a file the case hides is deleted with it: telling the
    analyst it's "handled separately" would steer it away from the planted bug's area."""
    more = repo / "tests" / "test_more.py"
    more.write_text(more.read_text() + "\n\ndef test_already_broken():\n    assert False\n")
    subprocess.run(G + ["commit", "-qam", "a failing test"], cwd=repo, check=True)
    c = next(c for c in BF.build_cases(str(repo), backend="local", max_cases=10) if c["bug"]["function"] == "last_index")
    assert c["hide"] == ["tests/test_more.py"] and c["known_failing"] == []


def test_plant_leaves_no_trace(case):
    with RepoEnv(case["repo"], case["base_sha"], backend="local") as env:
        BF.plant(env, case)
        assert "len(xs) + 1" in env.sandbox.read_file("calc/ops.py")
        assert env.run("ls tests").output.split() == ["test_ops.py"]          # the catching test is gone
        assert env.run("git status --porcelain").output.strip() == ""
        assert env.run("git rev-list --all --count").output.strip() == "1"   # no older commit to diff
        assert env.run("git diff HEAD").output.strip() == ""
        assert "passed" in env.run("python -m pytest -q -p no:cacheprovider").output   # the suite passes


# ---- rollouts ------------------------------------------------------------------------------------
REPRO = "from calc.ops import last_index\nassert last_index([1, 2, 3]) == 2, last_index([1, 2, 3])\n"


class Scripted:
    """Analyst runs alternate: the planted bug, then a guess. The skeptic confirms the planted bug
    (with a reproduction) on every other review, and rejects anything else."""
    analyst_runs = 0
    skeptic_runs = 0

    def reset(self, system, task):
        self._i = 0
        if system == ANALYST_PROMPT:
            k = Scripted.analyst_runs
            Scripted.analyst_runs += 1
            found = [{"title": "last_index is off by one", "description": "returns len + 1",
                      "location": "calc/ops.py:6", "evidence": "ran it"}] if k % 2 == 0 else \
                    [{"title": "add overflows", "description": "big numbers", "location": "calc/ops.py:2", "evidence": ""}]
            self._steps = [("report", Action("create_file", {"path": "scratch_findings.json", "content": json.dumps(found)}))]
        else:
            k = Scripted.skeptic_runs
            if "last_index" in task:
                Scripted.skeptic_runs += 1          # counts the planted report's reviews only
            if "last_index" in task and k % 2 == 0:
                v = {"real": True, "reproduced": True, "confidence": "high", "reasoning": "r", "repro": "ran"}
                self._steps = [("repro", Action("create_file", {"path": "scratch_repro.py", "content": REPRO})),
                               ("verdict", Action("create_file", {"path": "scratch_review.json", "content": json.dumps(v)}))]
            else:
                v = {"real": False, "reproduced": False, "confidence": "low", "reasoning": "r", "repro": ""}
                self._steps = [("verdict", Action("create_file", {"path": "scratch_review.json", "content": json.dumps(v)}))]

    def act(self, obs):
        if self._i >= len(self._steps):
            return "done", Action("submit", {})
        self._i += 1
        return self._steps[self._i - 1]


def test_rollout_rewards_both_agents(case):
    Scripted.analyst_runs = Scripted.skeptic_runs = 0
    s = BF.Settings(policy_factory=Scripted, backend="local")
    records, stats = BF.rollout_case(case, s, group_size=2, skeptic_group=2, skeptic_reports=2)
    assert [bd["total"] for bd in stats["analyst"]] == [1.0, -0.3]
    analyst = [r for r in records if r["agent"] == "analyst"]
    assert sorted(r["reward"] for r in analyst) == [-0.3, 1.0]
    assert analyst[0]["advantage_grpo"] > 0 > analyst[1]["advantage_grpo"]
    assert analyst[0]["messages"][0]["content"] == ANALYST_PROMPT and any(analyst[0]["loss_mask"])
    # the planted report: confirmed once (its reproduction shows the planted bug), missed once
    planted = [bd for bd in stats["skeptic"] if bd["planted"]]
    assert sorted(bd["outcome"] for bd in planted) == ["confirmed", "missed"]
    assert any(bd["repro"] == "planted" for bd in planted)
    skeptic = [r for r in records if r["agent"] == "skeptic"]
    assert sorted(r["reward"] for r in skeptic) == [-0.5, 1.0]             # the guess's group ties (0.25 x 2): dropped
    summary = BF.summarize([stats])
    assert summary["recall_pct"] == 50.0 and summary["auto_fix_precision_pct"] == 100.0
    assert summary["skeptic_false_alarm_pct"] == 0.0


def test_repro_finds_the_planted_bug_when_the_text_doesnt(case):
    """A vague report the text can't place still counts as the planted bug if the skeptic's script
    fails on the planted code and passes on the original."""
    Scripted.analyst_runs = Scripted.skeptic_runs = 0
    s = BF.Settings(policy_factory=Scripted, backend="local")
    vague = {"title": "last_index looks wrong", "description": "something about indexes", "location": "somewhere", "evidence": ""}
    assert not BF.matches(vague, case["bug"])
    rv = BF.skeptic_once(case, vague, s)
    assert rv["repro"] == "planted" and rv["verdict"]["confidence"] == "high"


def test_a_report_about_another_file_isnt_rescued_by_the_repro():
    """The skeptic reproducing the planted bug while reviewing a report about another file doesn't
    make that report the planted one, and its "real" verdict on it is a false alarm."""
    guess = {"title": "add overflows", "location": "calc/other.py:2", "description": "", "evidence": ""}
    vague = {"title": "indexes look wrong", "location": "somewhere", "description": "", "evidence": ""}
    assert BF.points_elsewhere(guess, BUG) and not BF.points_elsewhere(vague, BUG)
    assert not BF.is_planted(guess, BUG, "planted") and BF.is_planted(vague, BUG, "planted")
    assert BF.skeptic_reward({"real": True, "confidence": "high"}, False, "planted")[1]["outcome"] == "false alarm"
    real = {"real": True, "reproduced": True, "confidence": "high"}
    assert BF.analyst_reward([{"planted": False, "verdict": real, "repro": "planted"}])[0] == -0.3


def test_a_preexisting_repro_overrides_a_text_match():
    """Another bug two lines from the planted one matches by text, but its reproduction fails on the
    original code too: it was already there, so it isn't the planted bug."""
    near = {"title": "last_index divides by ten", "location": "calc/ops.py:7", "description": "", "evidence": ""}
    assert BF.matches(near, BUG)
    assert BF.is_planted(near, BUG, "none") and not BF.is_planted(near, BUG, "preexisting")
    s = BF.summarize([{"analyst": [], "skeptic": [
        BF.skeptic_reward({"confidence": "high"}, True)[1], BF.skeptic_reward({"confidence": "high"}, False, "preexisting")[1],
        BF.skeptic_reward({"confidence": "high"}, False)[1], BF.skeptic_reward({"confidence": "low"}, False)[1]]}])
    assert s["auto_fix_precision_pct"] == 66.7 and s["high_rated_planted_pct"] == 33.3
    assert s["preexisting_confirmed"] == 1 and s["skeptic_false_alarm_pct"] == 33.3
