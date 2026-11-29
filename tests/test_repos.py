"""Registered repos: profiled once, one memory shared by bug fixes, features and the review agents."""
import json
import time
import subprocess
import threading

import pytest

from coding_agent.policies import ScriptedPolicy
from coding_agent.schema import Action
from coding_agent.web import jobs as J
from coding_agent.web import profile as P
from coding_agent.web import repos as RP
from coding_agent.web import review as R
from coding_agent.web.server import serve
from test_review import PR_URL, FakeGitHub, ReviewPolicy, make_pr_remote
from test_tickets import TICKET, FeaturePolicy
from test_web import G, FixingPolicy, RecordingForge, _req as _raw_req, _wait, make_remote

PROFILE = {"checks": [], "install": [], "rules": ["Keep functions small"], "sources": ["README.md"],
           "map": {"overview": "A tiny calculator package.", "testing": "pytest in tests/, one file per module.",
                   "layout": [{"path": "calc/ops.py", "what": "arithmetic"}, {"path": "calc/text.py", "what": "strings"},
                              {"what": "no path: dropped"}]}}


class MemoryPolicy(FixingPolicy):
    """Profiles the repo (PROFILE), fixes bugs like FixingPolicy, builds features like FeaturePolicy,
    and records every task it gets."""
    tasks: list = []

    def reset(self, system, task):
        MemoryPolicy.tasks.append((system, task))
        if system == P.PROFILE_PROMPT:
            self._steps, self._i = [("profile", Action("create_file", {"path": P.PROFILE_FILE,
                                                                        "content": json.dumps(PROFILE)}))], 0
            return
        if "Implement this in the repository" in task or "You review a change" in system:
            fp = FeaturePolicy()
            fp.reset(system, task)
            self._steps, self._i = fp._steps, 0
            return
        super().reset(system, task)


def _req(url, method="GET", body=None):
    code, raw, _ = _raw_req(url, method, body)
    try:
        return code, json.loads(raw)
    except ValueError:
        return code, raw


def _runner(tmp_path):
    RecordingForge.opened, MemoryPolicy.tasks = [], []
    return J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: MemoryPolicy(),
                       forge_factory=lambda ref, wd: RecordingForge(ref, wd), ticket_fetcher=lambda ref: TICKET,
                       ticket_reporter=lambda t, body: {"commented": True, "moved_to": None})


def _profile_runs():
    return [t for s, t in MemoryPolicy.tasks if s == P.PROFILE_PROMPT]


def test_register_profiles_once_and_every_run_reuses_it(tmp_path):
    remote = make_remote(tmp_path)
    runner = _runner(tmp_path)
    reg = runner.register(str(remote))
    _wait(reg)
    assert reg.status == "done", reg.error
    slug = reg.repo["slug"]
    rec = runner.repos.get(slug)
    assert rec.status == "ready" and rec.job_id == reg.id and rec.fingerprint and not rec.config_changed
    assert reg.bugs == [] and reg.baseline == {}                      # registration only: no tests, no bugs
    prof = runner.profiles.get(slug)
    assert prof["map"]["overview"] == "A tiny calculator package." and len(prof["map"]["layout"]) == 2
    assert len(_profile_runs()) == 1

    fix = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    feat = runner.submit(J.JobConfig(repo_url=str(remote), kind="feature", ticket="ENG-7"))
    for j in (fix, feat):
        _wait(j)
        assert j.status == "done", j.error
        assert any("using the repo's profile and memory from registration" in e["msg"] for e in j.events)
    assert len(_profile_runs()) == 1                                   # never profiled again
    fixer = next(t for s, t in MemoryPolicy.tasks if "test_ops.py" in t)
    assert "A tiny calculator package." in fixer and "- calc/ops.py: arithmetic" in fixer
    assert "Keep functions small" in fixer


def test_fixes_and_features_share_one_memory(tmp_path):
    remote = make_remote(tmp_path)
    runner = _runner(tmp_path)
    fix = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))   # registers the repo on first use
    _wait(fix)
    slug = fix.repo["slug"]
    assert runner.repos.get(slug).job_id == fix.id and len(_profile_runs()) == 1
    notes = runner.repos.notes(slug)
    assert {n["source"] for n in notes} == {"fix"} and any("calc/ops.py" in n["text"] for n in notes)

    MemoryPolicy.tasks = []
    feat = runner.submit(J.JobConfig(repo_url=str(remote), kind="feature", ticket="ENG-7"))
    _wait(feat)
    builder = next(t for s, t in MemoryPolicy.tasks if "Implement this in the repository" in t)
    assert "Notes from earlier work on this repository" in builder
    assert "[fix, " in builder and "Fix failing tests in tests/test_ops.py" in builder   # the fix run's note
    reviewer = next(t for s, t in MemoryPolicy.tasks if "You review a change" in s)
    assert "Fix failing tests in tests/test_ops.py" in reviewer                        # the review agent reads it
    assert any(n["source"] == "feature" and "ENG-7: Add mul()" in n["text"] for n in runner.repos.notes(slug))
    assert _profile_runs() == []


def test_changed_config_is_flagged_not_reprofiled(tmp_path):
    remote = make_remote(tmp_path)
    runner = _runner(tmp_path)
    _wait(runner.register(str(remote)))
    work = tmp_path / "edit"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True)
    (work / "CONTRIBUTING.md").write_text("Use type hints.\n")
    subprocess.run(G + ["add", "-A"], cwd=work, check=True)
    subprocess.run(G + ["commit", "-qm", "docs"], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=work, check=True)
    job = runner.submit(J.JobConfig(repo_url=str(remote), analyze=False))
    _wait(job)
    assert runner.repos.get(job.repo["slug"]).config_changed
    assert any("config files changed since it was registered" in e["msg"] for e in job.events)
    assert len(_profile_runs()) == 1
    again = runner.register(str(remote))                               # the user refreshes it
    _wait(again)
    assert len(_profile_runs()) == 2 and not runner.repos.get(job.repo["slug"]).config_changed


def test_dismissed_findings_are_remembered_for_the_analyst(tmp_path):
    reg = RP.RepoRegistry(tmp_path / "repos", P.ProfileStore(tmp_path / "profiles"))
    bug = J.Bug(id="a1", title="sub() ignores negative numbers", source="analysis", problem_statement="x")
    reg.add_notes("acme/calc", [RP.dismissed_note(bug, "job1")])
    text = RP.memory_text({}, reg.notes("acme/calc"))
    assert "dismissed the analysis finding 'sub() ignores negative numbers'" in text and "don't report it again" in text


def test_memory_notes_are_capped_deduped_and_deletable(tmp_path):
    reg = RP.RepoRegistry(tmp_path / "repos", P.ProfileStore(tmp_path / "profiles"))
    reg.add_notes("a/b", [{"text": f"note {i}", "source": "fix"} for i in range(RP.MAX_NOTES + 5)])
    last = f"note {RP.MAX_NOTES + 4}"
    reg.add_notes("a/b", [{"text": last, "source": "fix"}])                 # already there
    notes = reg.notes("a/b")
    assert len(notes) == RP.MAX_NOTES and notes[0]["text"] == "note 5" and notes[-1]["text"] == last
    reg.delete_note("a/b", 0)
    assert reg.notes("a/b")[0]["text"] == "note 6"
    with pytest.raises(ValueError):
        reg.delete_note("a/b", 999)
    text = RP.memory_text({}, reg.notes("a/b"))
    assert text.count("\n- [fix, ") == RP.NOTES_IN_PROMPT
    assert text.index(last) < text.index(f"note {RP.MAX_NOTES + 3}") and "newest first" in text


def test_notes_are_picked_by_relevance_to_the_task():
    t = time.time() - 3600
    notes = [{"t": t, "source": "fix", "text": "Fix: coupon expiry off by a day. Changed shopcart/coupons.py.",
              "files": ["shopcart/coupons.py"]},
             {"t": t + 1, "source": "feature", "text": "Feature: paginate orders. Changed shopcart/pagination.py.",
              "files": ["shopcart/pagination.py"]},
             {"t": t + 2, "source": "you", "text": "The user dismissed the analysis finding 'inventory can go negative'"}]
    notes += [{"t": t + 10 + i, "source": "fix", "text": f"Fix: unrelated thing {i}. Changed misc/m{i}.py.",
               "files": [f"misc/m{i}.py"]} for i in range(30)]
    shown, ranked = RP.select_notes(notes, "Coupons with an expiry date in the past are still accepted by is_valid "
                                           "in shopcart/coupons.py", k=5)
    assert ranked and shown[0]["text"].startswith("Fix: coupon expiry") and len(shown) == 5
    assert shown[1]["text"] == "Fix: unrelated thing 29. Changed misc/m29.py."      # the rest: newest fill
    shown, ranked = RP.select_notes(notes, "Inventory stock can drop below zero", k=3)
    assert ranked and "inventory can go negative" in shown[0]["text"]
    shown, ranked = RP.select_notes(notes, "", k=3)
    assert not ranked and [n["t"] for n in shown] == [t + 39, t + 38, t + 37]
    text = RP.memory_text({}, notes, query="pagination of orders")
    assert "most related to this task first" in text
    assert text.index("paginate orders") < text.index("unrelated thing 29")


def test_profiles_from_before_the_registry_are_adopted(tmp_path):
    store = P.ProfileStore(tmp_path / "profiles")
    store.put("acme/calc", {"checks": [], "rules": ["x"], "fingerprint": "abc", "built": 1.0})
    store.put("acme/broken", {"checks": [], "error": "boom"})
    reg = RP.RepoRegistry(tmp_path / "repos", store)
    assert reg.ready("acme/calc") and reg.get("acme/calc").fingerprint == "abc"
    assert reg.get("acme/broken") is None


def test_review_agent_reads_the_repo_memory(tmp_path):
    bare, _ = make_pr_remote(tmp_path)
    FakeGitHub.posted, FakeGitHub.settings, ReviewPolicy.seen = [], {}, []
    runner = R.ReviewRunner(R.ReviewStore(tmp_path / "reviews"), backend="local", policy_factory=lambda m: ReviewPolicy(),
                            forge_factory=lambda ref, wd: FakeGitHub(ref, wd, bare))
    runner.repos.add_notes("acme/calc", [{"source": "fix", "text": "add() had an off-by-one before; tests in test_ops.py"}])
    r = runner.submit(R.ReviewConfig.from_dict({"pr_url": PR_URL, "profile": True}))
    while r.status not in R.TERMINAL:
        threading.Event().wait(0.1)
    assert runner.repos.get("acme/calc").status == "ready"            # the review registered the repo
    task = next(t for s, t in ReviewPolicy.seen if s.startswith(R.REVIEW_PROMPT))
    assert "add() had an off-by-one before" in task


def test_http_register_view_and_edit_memory(tmp_path):
    runner = _runner(tmp_path)
    httpd = serve("127.0.0.1", 0, runner=runner)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        remote = make_remote(tmp_path)
        code, out = _req(f"{base}/api/repos", "POST", {"repo_url": str(remote)})
        assert code == 201
        _wait(runner.store.get(out["job"]))
        code, repos = _req(f"{base}/api/repos")
        assert code == 200 and repos[0]["id"] == out["id"] and repos[0]["status"] == "ready" and repos[0]["has_map"]
        runner.repos.add_notes(repos[0]["slug"], [{"text": "wrong note", "source": "fix"}, {"text": "good note"}])
        code, one = _req(f"{base}/api/repos/{out['id']}")
        assert one["profile"]["map"]["overview"] and [n["text"] for n in one["notes"]] == ["wrong note", "good note"]
        code, after = _req(f"{base}/api/repos/{out['id']}/notes/0/delete", "POST", {})
        assert code == 200 and [n["text"] for n in after["notes"]] == ["good note"]
        code, _ = _req(f"{base}/api/repos/{out['id']}/refresh", "POST", {})
        assert code == 201
        code, page = _req(f"{base}/repos")
        assert code == 200
    finally:
        httpd.shutdown()


def test_pr_outcomes_confirm_or_doubt_notes_and_old_notes_expire(tmp_path):
    reg = RP.RepoRegistry(tmp_path / "repos", P.ProfileStore(tmp_path / "profiles"))
    now = time.time()
    reg.add_notes("a/b", [
        {"text": "Fix: coupons expire a day late. Changed shop/coupons.py.", "ref": "j1", "source": "fix",
         "files": ["shop/coupons.py"]},
        {"text": "Fix: coupons reject valid codes. Changed shop/coupons.py.", "ref": "j2", "source": "fix",
         "files": ["shop/coupons.py"]},
        {"text": "Feature: old coupons thing. Changed shop/coupons.py.", "ref": "j3", "source": "feature",
         "t": now - (RP.NOTE_TTL_DAYS + 1) * 86400},
        {"text": "The user dismissed the analysis finding 'coupons are case sensitive'", "ref": "j4", "source": "you",
         "t": now - 400 * 86400}])
    assert reg.settle("a/b", "j1", "merged") == 1 and reg.settle("a/b", "j2", "closed") == 1
    assert reg.settle("a/b", "j1", "merged") == 0 and reg.settle("a/b", "j4", "closed") == 0   # yours stay yours
    text = reg.context("a/b", {}, query="coupons in shop/coupons.py")
    assert "old coupons thing" not in text                                    # expired, never confirmed
    assert "coupons are case sensitive" in text                               # yours never expire
    assert text.index("expire a day late. Changed shop/coupons.py. (its PR was merged)") \
        < text.index("reject valid codes. Changed shop/coupons.py. (its PR was closed without merging: doubtful)")
    reg.settle("a/b", "j3", "merged")
    assert "old coupons thing" in reg.context("a/b", {})                     # a merged PR keeps it alive


def test_sync_prs_settles_merged_and_closed_prs(tmp_path):
    states = {1: {"state": "closed", "merged": True}, 2: {"state": "closed", "merged": False}, 3: {"state": "open"}}

    class Forge:
        def __init__(self, ref, wd):
            pass

        def pr(self, number):
            if number == 4:
                raise OSError("rate limited")
            return states[number]

    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: None,
                         forge_factory=Forge)
    job = runner.store.create(J.JobConfig(repo_url="https://github.com/acme/shop"))
    job.repo = {"slug": "acme/shop"}
    job.bugs = [J.Bug(f"t{i}", f"bug {i}", "tests", "ps", status="verified",
                      pr={"state": "open", "number": i, "url": f"https://github.com/acme/shop/pull/{i}"})
                for i in (1, 2, 3, 4)]
    runner.store.save(job)
    runner.repos.add_notes("acme/shop", [{"text": f"Fix: bug {i}. Changed a.py.", "ref": job.id, "bug": f"t{i}",
                                          "source": "fix"} for i in (1, 2)])
    assert runner.sync_prs() == {"checked": 3, "merged": 1, "closed": 1, "reverted": 0, "errors": 1}
    assert [b.pr["state"] for b in job.bugs] == ["merged", "closed", "open", "open"]
    assert [n["outcome"] for n in runner.repos.notes("acme/shop")] == ["merged", "closed"]   # each its own PR's
    assert runner.sync_prs()["checked"] == 1                                   # settled PRs aren't asked again


def test_update_layout_follows_moved_code(tmp_path):
    repo = tmp_path / "r"
    for path, text in {"shop/__init__.py": "", "shop/cart.py": '"""Carts."""\n', "shop/old.py": "",
                       "shop/payments/__init__.py": '"""Payment providers and refunds."""\n',
                       "shop/payments/stripe.py": "", "shop/payments/refunds.py": "",
                       "shop/tax.py": '"""Sales tax by region."""\n', "tests/test_cart.py": ""}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    m = {"overview": "o", "layout": [{"path": "shop/cart.py", "what": "carts"}, {"path": "shop/old.py", "what": "x"},
                                     {"path": "shop/gone.py", "what": "deleted since"}, {"path": "tests/", "what": "t"}]}
    new, delta = P.update_layout(m, repo)
    assert delta["removed"] == ["shop/gone.py"]
    assert {"path": "shop/payments/", "what": "Payment providers and refunds. (added since the profile)"} in new["layout"]
    assert {"path": "shop/tax.py", "what": "Sales tax by region. (added since the profile)"} in new["layout"]
    assert "shop/__init__.py" not in delta["added"] and new["overview"] == "o"
    again, delta2 = P.update_layout(new, repo)
    assert delta2 == {"added": [], "removed": []} and again is new



def test_a_merged_pr_that_gets_reverted_counts_against_it(tmp_path):
    messages = []

    class Forge:
        def __init__(self, ref, wd):
            pass

        def pr(self, number):
            return {"state": "closed", "merged": True, "merged_at": "2026-11-01T00:00:00Z",
                    "merge_commit_sha": "abcdef1234567890", "title": "ENG-7: Add mul()"}

        def commit_messages(self, branch, since):
            assert branch == "main" and since == "2026-11-01T00:00:00Z"
            return list(messages)

    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: None,
                         forge_factory=Forge)
    job = runner.store.create(J.JobConfig(repo_url="https://github.com/acme/shop"))
    job.repo = {"slug": "acme/shop", "base_branch": "main"}
    job.bugs = [J.Bug("f1", "ENG-7: Add mul()", "feature", "ps", status="implemented",
                      pr={"state": "open", "number": 3, "url": "https://github.com/acme/shop/pull/3"})]
    runner.store.save(job)
    runner.repos.add_notes("acme/shop", [{"text": "Feature: mul. Changed calc/ops.py.", "ref": job.id, "bug": "f1",
                                          "source": "feature"}])
    assert runner.sync_prs()["merged"] == 1 and job.bugs[0].pr["merge_sha"] == "abcdef1234567890"
    assert runner.repos.notes("acme/shop")[0]["outcome"] == "merged"
    assert runner.sync_prs()["reverted"] == 0 and job.bugs[0].pr["state"] == "merged"     # nothing reverted yet
    messages.append('Revert "ENG-7: Add mul()"\n\nThis reverts commit abcdef1234567890aaaa.')
    assert runner.sync_prs()["reverted"] == 1 and job.bugs[0].pr["state"] == "reverted"
    assert runner.repos.notes("acme/shop")[0]["outcome"] == "closed"
    assert J.is_revert_of(["This reverts commit abcdef123456."], "abcdef1234567890", None)
    assert not J.is_revert_of(['Revert "something else"'], "ffff", "ENG-7: Add mul()")


def test_a_settled_pr_is_never_opened_again(tmp_path):
    opened = []

    class Forge(J.LocalForge):
        can_open_prs = True

        def __init__(self, ref, wd):
            pass

    runner = J.JobRunner(J.JobStore(tmp_path / "jobs"), backend="local", policy_factory=lambda m: None,
                         forge_factory=Forge)
    runner._open_pr = lambda job, bug: opened.append(bug.id)
    job = runner.store.create(J.JobConfig(repo_url="https://github.com/acme/shop", auto_pr=True))
    job.repo = {"slug": "acme/shop", "can_open_prs": True}
    for state in ("merged", "closed", "reverted"):
        bug = J.Bug("t1", "x", "tests", "ps", status="verified", patch="diff", pr={"state": state, "number": 1})
        runner.open_pr(job, bug, wait=True)
        assert not runner._wants_pr(job, bug) and bug.pr["state"] == state
    assert opened == []
    failed = J.Bug("t2", "x", "tests", "ps", status="verified", patch="diff", pr={"state": "failed"})
    runner.open_pr(job, failed, wait=True)
    assert opened == ["t2"]                                    # a failed attempt can be retried
