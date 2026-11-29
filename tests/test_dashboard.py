"""Backtest dashboard (dashboard.py). Offline."""
import json
import re

import pytest

from coding_agent import dashboard as DB
from coding_agent.rundb import RunDB


def _r(iid, ok, diff="easy", **kw):
    return {"instance_id": iid, "sample": 0, "difficulty": diff, "resolved": ok, "steps": 10, "submitted": True,
            "error": None, "f2p_passed": 1 if ok else 0, "f2p_total": 1, "p2p_broken": 0, **kw}


@pytest.fixture
def db(tmp_path):
    d = RunDB(tmp_path / "x.sqlite")
    a = d.start_run(model="m", kind="student", label="v1", n_instances=3, max_steps=40, created_at=1000)
    for r in (_r("i1", True), _r("i2", True, "hard"), _r("i3", False, "medium")):
        d.add_result(a, r)
    d.finish_run(a, {"accuracy": 2 / 3}, {"calls": 10})
    t = d.start_run(model="claude", kind="teacher", label="teacher", n_instances=3, created_at=1500)
    for r in (_r("i1", True), _r("i2", True, "hard"), _r("i3", True, "medium")):
        d.add_result(t, r)
    d.finish_run(t, {"accuracy": 1.0})
    b = d.start_run(model="m", kind="student", label="v2", n_instances=3, max_steps=40, created_at=2000)
    for r in (_r("i1", True), _r("i2", False, "hard", submitted=False, steps=40),
              _r("i3", True, "medium")):
        d.add_result(b, r)
    d.finish_run(b, {"accuracy": 2 / 3})
    running = d.start_run(model="m", kind="student", label="partial", n_instances=3, created_at=3000)
    d.add_result(running, _r("i1", True))
    yield d
    d.close()


def test_failure_modes():
    fm = lambda **kw: DB.failure_mode({**_r("x", False), **kw}, 40)  # noqa: E731
    assert DB.failure_mode(_r("x", True), 40) is None
    assert fm(error="APIError") == "error"
    assert fm(submitted=False, steps=40) == "ran out of steps" and fm(submitted=False, steps=12) == "gave up"
    assert fm(p2p_broken=1) == "broke a passing test"
    assert fm(f2p_passed=1, f2p_total=2) == "partial fix" and fm() == "wrong fix"


def test_build_data_baseline_flips_and_matrix(db):
    d = DB.build_data(db)
    labels = [r["label"] for r in d["runs"]]
    assert labels == ["v1", "teacher", "v2"]                      # in-progress run left out
    latest, prev = d["latest"], d["previous"]
    assert db.run(latest)["label"] == "v2" and db.run(prev)["label"] == "v1"   # same kind, not the teacher
    assert d["flips"]["fixed"] == ["i3"] and d["flips"]["broken"] == ["i2"]
    v2 = next(r for r in d["runs"] if r["label"] == "v2")
    assert v2["failure_modes"]["ran out of steps"] == 1 and v2["by_difficulty"]["hard"]["accuracy"] == 0
    ids = [i["id"] for i in d["matrix"]["instances"]]
    assert set(ids[:2]) == {"i2", "i3"} and ids[2] == "i1"        # changed instances first
    assert d["matrix"]["cells"][latest]["i2"]["mode"] == "ran out of steps"
    partial = DB.build_data(db, run="partial")                    # featured explicitly -> included
    assert db.run(partial["latest"])["label"] == "partial"
    assert db.run(DB.build_data(db, baseline="teacher")["previous"])["label"] == "teacher"


def test_render_is_self_contained(db, tmp_path):
    out = DB.write_dashboard(db, tmp_path / "d.html")
    html = out.read_text()
    assert "<title>Backtest: v2</title>" in html
    assert not re.search(r'<(script|link)[^>]+(src|href)="https?://', html)   # no external resources
    payload = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(payload)["latest"] == db.resolve("v2")
    assert "prefers-color-scheme: dark" in html and ':root[data-theme="dark"]' in html


def test_script_injection_is_escaped(db, tmp_path):
    rid = db.start_run(model="m", kind="student", label="</script><script>alert(1)</script>", n_instances=1,
                       created_at=4000)
    db.add_result(rid, _r("i1", True))
    db.finish_run(rid, {"accuracy": 1.0})
    html = DB.render_html(DB.build_data(db))
    assert "</script><script>alert(1)" not in html


def test_cli(db, capsys, tmp_path):
    import argparse
    p = argparse.ArgumentParser()
    DB.register(p.add_subparsers(dest="cmd"))
    a = p.parse_args(["dashboard", "--db", str(db.path), "--out", str(tmp_path / "o.html")])
    assert a.fn(a) == 0 and (tmp_path / "o.html").exists()
    empty = RunDB(tmp_path / "empty.sqlite"); empty.close()
    a = p.parse_args(["dashboard", "--db", str(tmp_path / "empty.sqlite"), "--out", str(tmp_path / "e.html")])
    assert a.fn(a) == 2 and "no runs" in capsys.readouterr().err


# ---- per-agent reports ---------------------------------------------------------------------------
def _run(d, label, oks, created, **tags):
    rid = d.start_run(model="m", kind="student", label=label, n_instances=len(oks), created_at=created, **tags)
    for i, ok in enumerate(oks):
        d.add_result(rid, _r(f"i{i}", ok))
    d.finish_run(rid, {"accuracy": sum(oks) / len(oks)})
    return rid


@pytest.fixture
def history(tmp_path):
    d = RunDB(tmp_path / "h.sqlite")
    base = _run(d, "base", [1, 1, 0, 0, 0, 0, 0, 0, 0, 0], 100, module="baseline", adopted=True)
    a = _run(d, "gate", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0], 200, module="submit gate", parent_run=base, adopted=True)
    _run(d, "notice", [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], 300, module="notice", parent_run=a, adopted=False)
    b = _run(d, "budget", [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], 400, module="step budget", parent_run=a, adopted=True)
    _run(d, "bo3", [1, 1, 1, 1, 1, 1, 1, 0, 0, 0], 500, module="best-of-n", parent_run=b, adopted=True)
    yield d
    d.close()


def test_agent_report_follows_kept_changes_and_attributes_them(history):
    data = DB.build_data(history)
    fix = next(a for a in data["agents"] if a["agent"] == "fix")
    labels = {r["run_id"]: r["label"] for r in fix["runs"]}
    assert labels[fix["baseline"]] == "base" and labels[fix["current"]] == "bo3"
    assert [s["module"] for s in fix["steps"]] == ["submit gate", "step budget", "best-of-n"]
    assert sum(s["delta"] for s in fix["steps"]) == pytest.approx(0.7 - 0.2)          # adds up to current - baseline
    assert [labels[r] for r in fix["rejected"]] == ["notice"]                          # tried, not on the chain
    notice = next(r for r in fix["runs"] if r["label"] == "notice")
    assert notice["paired"]["delta"] == pytest.approx(-0.3) and notice["paired"]["broken"] == 3
    gate = next(s for s in fix["steps"] if s["module"] == "submit gate")["paired"]
    assert gate["lo"] <= gate["delta"] <= gate["hi"] and gate["fixed"] == 2
    assert {m["module"]: round(m["delta"], 3) for m in fix["modules"]} == {"submit gate": 0.2, "step budget": 0.1, "best-of-n": 0.2}
    others = {a["agent"]: a for a in data["agents"]}
    assert others["review"]["runs"] == [] and "triage-bench" in others["triage"]["how"]
    html = DB.render_html(data)
    assert "Backtest report" in html and "agent-tabs" in html and "__AGENTS_JS__" not in html


def test_untagged_runs_still_report_a_baseline(db):
    fix = next(a for a in DB.build_data(db)["agents"] if a["agent"] == "fix")
    assert not fix["tagged"] and fix["steps"] == [] and fix["baseline"] and fix["current"]


def test_benchmark_runs_are_their_own_agents(tmp_path):
    from coding_agent.rundb import bugfind_rows, review_rows

    d = RunDB(tmp_path / "b.sqlite")
    results = {"summary": {"recall_pct": 50.0, "false_approve_pct": 0.0, "usd": 0.4},
               "results": [{"id": "bug1", "kind": "buggy", "status": "ready", "caught": True, "event": "COMMENT"},
                           {"id": "bug2", "kind": "buggy", "status": "ready", "caught": False, "event": "APPROVE"},
                           {"id": "ok1", "kind": "clean", "status": "ready", "caught": None, "event": "APPROVE"},
                           {"id": "ok2", "kind": "clean", "status": "failed", "error": "boom"}]}
    rows, metrics, cost = review_rows(results)
    assert [r["resolved"] for r in rows] == [True, False, True, None] and cost == 0.4
    rid = d.record_bench(agent="review", model="claude-opus-5-5", label="r1", dataset=None, rows=rows, metrics=metrics,
                         accuracy=2 / 3, cost_usd=cost, module="baseline", adopted=True)
    details = [{"case": "c1", "bug": {"mutation": "off-by-one"}, "reports": [{}],
                "analyst": [{"found": True, "reports": 1, "unreproduced": 0}],
                "skeptic": [{"planted": True, "high": True, "outcome": "confirmed", "repro": "planted"}]}]
    brows, bmetrics = bugfind_rows(details)
    assert brows[0]["resolved"] is True and bmetrics["recall_pct"] == 100.0
    d.record_bench(agent="bugfind", model="claude-opus-5-5", label="b1", dataset=None, rows=brows, metrics=bmetrics, accuracy=1.0)
    data = DB.build_data(d)
    assert data["latest"] is None                                        # no fix-agent runs: no fix detail
    review = next(a for a in data["agents"] if a["agent"] == "review")
    assert review["baseline"] == rid and review["runs"][0]["metrics"]["recall_pct"] == 50.0
    assert [c["ok"] for c in review["cases"]] == [True, False, True, None]
    assert next(a for a in data["agents"] if a["agent"] == "bugfind")["runs"][0]["accuracy"] == 1.0
    assert "Backtest report" in DB.render_html(data)
    d.close()


def test_tag_command_applies_a_history_file(history, tmp_path):
    from coding_agent.rundb import cmd_tag

    f = tmp_path / "exp.json"
    f.write_text(json.dumps([{"run": "notice", "change": "countdown in the last 8 steps", "adopted": "none"}]))
    class A: from_file = str(f)
    cmd_tag(history, A)
    r = history.run("notice")
    assert r["change"] == "countdown in the last 8 steps" and r["adopted"] is None and r["agent"] == "fix"
    with pytest.raises(KeyError):
        history.tag("notice", agent="nobody")
