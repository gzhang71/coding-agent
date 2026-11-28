"""Seeded review PRs mined from history (pipeline/review_cases.py)."""
import subprocess

import pytest

from coding_agent.pipeline import review_cases as RC

G = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]

OPS = "def add(a, b):\n    return a + b\n"
FEATURE = OPS + ("\n\ndef last_index(xs):\n    return len(xs) - 1\n"
                 "\n\ndef clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    return min(x, hi)\n")


def _commit(repo, msg, files):
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    subprocess.run(G + ["add", "-A"], cwd=repo, check=True)
    subprocess.run(G + ["commit", "-qm", msg], cwd=repo, check=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "shop"
    r.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=r, check=True)
    _commit(r, "init", {"calc/__init__.py": "", "calc/ops.py": OPS,
                        "tests/test_ops.py": "from calc.ops import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"})
    _commit(r, "add last_index and clamp\n\nFor the pager.", {
        "calc/ops.py": FEATURE,
        "tests/test_more.py": ("from calc.ops import clamp, last_index\n\ndef test_last():\n    assert last_index([1, 2, 3]) == 2\n\n"
                               "def test_clamp():\n    assert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0\n")})
    _commit(r, "docs only", {"README.md": "# shop\n"})
    return r


def test_mutants_skip_comments_strings_and_definitions():
    text = "def f(a, b):\n    # a < b\n    s = 'x < y'\n    return a < b and b > 0\n"
    names = {(ln, n) for ln, n, _ in RC.mutants(text, [1, 2, 3, 4])}
    assert {ln for ln, _ in names} == {4}
    assert {"comparison < / <=", "and / or", "comparison > / >="} <= {n for _, n in names}
    [(_, _, t)] = [m for m in RC.mutants(text, [4]) if m[1] == "and / or"]
    assert "return a < b or b > 0" in t


def test_changes_skip_docs_only_commits(repo):
    [c] = RC.changes(repo)
    assert c["subject"] == "add last_index and clamp" and c["src"] == ["calc/ops.py"]
    assert RC.added_lines(repo, c["parent"], c["sha"], "calc/ops.py") == list(range(3, 13))


def test_build_keeps_only_mutations_the_tests_catch(repo):
    cases = RC.build(str(repo), backend="local", bugs_per_change=5, repo_url="https://example.test/shop.git")
    clean = [c for c in cases if c["kind"] == "clean"]
    buggy = [c for c in cases if c["kind"] == "buggy"]
    assert len(clean) == 1 and clean[0]["title"] == "add last_index and clamp" and clean[0]["body"] == "For the pager."
    assert {e["path"] for e in clean[0]["edits"]} == {"calc/ops.py", "tests/test_more.py"}
    assert buggy and all(c["repo"] == "https://example.test/shop.git" for c in cases)
    for b in buggy:
        [bug] = b["bugs"]
        ops = next(e["content"] for e in b["edits"] if e["path"] == "calc/ops.py")
        assert ops != FEATURE and ops.splitlines()[bug["line"] - 1] != FEATURE.splitlines()[bug["line"] - 1]
        assert b["hidden_tests"] and "tests/test_more.py" not in {e["path"] for e in b["edits"]}   # the catching test is held out
    lines = {b["bugs"][0]["line"] for b in buggy}
    assert 6 in lines                                           # len(xs) - 1 -> + 1 is caught
    assert 10 not in lines                                       # x < lo -> x <= lo returns lo either way: survives


def test_cases_load_in_the_review_bench(repo, tmp_path):
    from coding_agent.web.review_bench import build_remote
    cases = RC.build(str(repo), backend="local", bugs_per_change=1)
    buggy = next(c for c in cases if c["kind"] == "buggy")
    remote = build_remote(buggy, tmp_path / "w", tmp_path / "cache")
    diff = subprocess.run(["git", "diff", "main", "pr", "--", "calc/ops.py"], cwd=remote, capture_output=True,
                          text=True, check=True).stdout
    assert "+def last_index(xs):" in diff and buggy["base_sha"] == RC.changes(repo)[0]["parent"]
