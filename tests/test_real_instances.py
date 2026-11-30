"""real-instances: closed GitHub issues + the merged PRs that fixed them, mined offline here."""
import subprocess

from coding_agent.pipeline import real_instances as ri


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path):
    repo = tmp_path / "proj"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "pkg" / "m.py").write_text("def f(x):\n    return x\n")
    (repo / "tests" / "test_m.py").write_text("from pkg.m import f\n\ndef test_f():\n    assert f(1) == 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    (repo / "pkg" / "m.py").write_text("def f(x):\n    return x\n\n\ndef g(x):\n    return -x\n")
    (repo / "tests" / "test_m.py").write_text(
        "from pkg import m\n\ndef test_f():\n    assert m.f(1) == 1\n\ndef test_g():\n    assert m.g(1) == -1\n")
    _git(repo, "commit", "-qam", "Add g (#7)")
    docs = repo / "README"
    docs.write_text("docs\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "docs only (#8)")
    head = subprocess.run(["git", "rev-list", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.split()
    return repo, head


def _pr(number, sha, issues):
    return {"number": number, "title": f"PR {number}", "mergedAt": "2026-08-01T00:00:00Z", "url": f"u/{number}",
            "mergeCommit": {"oid": sha}, "issues": issues}


ISSUE = {"number": 3, "title": "Need a negation helper ", "body": "Please add `g`.\r\nThanks", "createdAt": "2026-07-20"}


def test_task_is_the_issue_as_filed():
    assert ri.task_text([ISSUE]) == "# Need a negation helper\n\nPlease add `g`.\nThanks"
    two = ri.task_text([ISSUE, {**ISSUE, "title": "Dup", "body": None}])
    assert two.endswith("---\n\n# Dup")


def test_build_keeps_prs_with_failing_tests_and_skips_the_rest(tmp_path):
    repo, (docs_sha, feat_sha, base_sha) = _repo(tmp_path)
    prs = [_pr(8, docs_sha, [ISSUE]), _pr(7, feat_sha, [ISSUE]), _pr(9, "0" * 40, [ISSUE])]
    seen = []

    def labeler(path, c, test_cmd, backend):
        seen.append(c["parent"])
        return ["tests/test_m.py::test_g"], ["tests/test_m.py::test_f"]

    demos = ri.build("proj", "o/proj", "2026-07-01", root=str(tmp_path), prs=prs, labeler=labeler, prune=False)
    assert [d.instance_id for d in demos] == ["proj-7"]
    d = demos[0]
    assert seen == [base_sha] and d.base_commit == base_sha
    assert d.problem_statement.startswith("# Need a negation helper")
    assert "pkg/m.py: def g(x)" in d.problem_statement           # the new name the hidden test calls
    assert "tests/test_m.py" in d.test_patch and "tests/" not in d.patch
    assert d.metadata["kind"] == "real" and d.metadata["pr"] == 7 and d.metadata["issues"] == [3]


def test_build_skips_big_changes_and_changes_tests_dont_grade(tmp_path):
    repo, (_, feat_sha, _) = _repo(tmp_path)
    prs = [_pr(7, feat_sha, [ISSUE])]
    assert ri.build("proj", "o/proj", "x", root=str(tmp_path), prs=prs, labeler=lambda *a: ([], ["t"])) == []
    assert ri.build("proj", "o/proj", "x", root=str(tmp_path), prs=prs, max_src_lines=1,
                    labeler=lambda *a: (["t"], [])) == []


def test_merged_prs_keeps_same_repo_issues_and_pages():
    pages = [
        {"data": {"search": {"pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "nodes": [
            {"number": 1, "mergeCommit": {"oid": "a"}, "closingIssuesReferences": {"nodes": [
                {**ISSUE, "repository": {"nameWithOwner": "O/P"}}]}},
            {"number": 2, "mergeCommit": {"oid": "b"}, "closingIssuesReferences": {"nodes": [
                {**ISSUE, "repository": {"nameWithOwner": "other/repo"}}]}}]}}},
        {"data": {"search": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [
            {"number": 3, "mergeCommit": None, "closingIssuesReferences": {"nodes": []}}]}}},
    ]
    calls = []

    def gh(query, args):
        calls.append(args)
        return pages[len(calls) - 1]

    prs = ri.merged_prs("o/p", "2026-07-01", gh=gh)
    assert [p["number"] for p in prs] == [1]
    assert any("after=c1" in a for a in calls[1])


def test_relabel_recomputes_tests_and_drops_ungradable(tmp_path):
    repo, (_, feat_sha, _) = _repo(tmp_path)
    prs = [_pr(7, feat_sha, [ISSUE])]
    demos = ri.build("proj", "o/proj", "x", root=str(tmp_path), prs=prs, labeler=lambda *a: (["old"], ["old"]), prune=False)
    again = ri.relabel(demos, str(tmp_path), labeler=lambda path, c, cmd, be: (["new"], [c["parent"][:4]]), prune=False)
    assert again[0].FAIL_TO_PASS == ["new"] and again[0].PASS_TO_PASS == [demos[0].base_commit[:4]]
    assert ri.relabel(demos, str(tmp_path), labeler=lambda *a: ([], [])) == []


def test_prune_drops_fail_to_pass_tests_that_pass_alone_before(tmp_path):
    repo, (_, feat_sha, _) = _repo(tmp_path)
    prs = [_pr(7, feat_sha, [ISSUE])]
    # test_f passes on the base, test_g can't even import there: only test_g measures the change
    labels = lambda *a: (["tests/test_m.py::test_f", "tests/test_m.py::test_g"], [])  # noqa: E731
    demos = ri.build("proj", "o/proj", "x", root=str(tmp_path), prs=prs, labeler=labels, backend="local",
                     test_cmd="python -m pytest -q -p no:cacheprovider")
    assert demos[0].FAIL_TO_PASS == ["tests/test_m.py::test_g"]


def test_spec_audit_scores_and_verifies(tmp_path):
    repo, (_, feat_sha, _) = _repo(tmp_path)
    d = ri.build("proj", "o/proj", "x", root=str(tmp_path), prs=[_pr(7, feat_sha, [ISSUE])],
                 labeler=lambda *a: (["t"], []), prune=False)[0]
    seen = {}

    def llm(system, prompt):
        seen["prompt"] = prompt
        return 'Here: {"spec": 1, "tests": 2, "beyond_issue": ["exact message"], "reason": "picky"}'

    au = ri.spec_audit(d, llm)
    assert au == {"spec": 1, "tests": 2, "verified": False, "beyond_issue": ["exact message"], "reason": "picky"}
    assert "<hidden_tests>" in seen["prompt"] and "Need a negation helper" in seen["prompt"]
    assert ri.spec_audit(d, lambda s, p: '{"spec": 0, "tests": 1}')["verified"] is True
