"""Promoting a new adapter only when it passes the held-out evals (pipeline/promote.py)."""
import argparse
import json

import pytest

from coding_agent import policies
from coding_agent.pipeline import promote as PR
from coding_agent.rundb import RunDB

YAML = """# models
student:
  base: x   # base model
  serving:
    # Fireworks
    base_url: https://api.fireworks.ai/inference/v1
    model_name: accounts/fireworks/models/base   # the student
    temperature: 0.0
  training:
    reasoning: full
teacher:
  name: claude
"""


def _res(iid, ok):
    return {"instance_id": iid, "resolved": ok, "patch": "", "n_steps": 3, "error": None}


def _cli(*argv):
    p = argparse.ArgumentParser()
    PR.register(p.add_subparsers(dest="cmd"))
    a = p.parse_args(["promote", *argv])
    return a.fn(a)


def _db(path, before, after, labels=("before", "after")):
    db = RunDB(path)
    b = db.start_run(model="m", kind="student", label=labels[0])
    a = db.start_run(model="m", kind="student", label=labels[1])
    for iid, x in before.items():
        db.add_result(b, _res(iid, x))
    for iid, y in after.items():
        db.add_result(a, _res(iid, y))
    db.close()


def test_set_serving_keeps_comments_and_other_sections(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(YAML)
    PR.set_serving(cfg, "model_name", "accounts/me/models/r3")
    PR.set_serving(cfg, "review_model_name", "accounts/me/models/r3-review")
    text = cfg.read_text()
    assert "    model_name: accounts/me/models/r3   # the student\n" in text
    assert "    review_model_name: accounts/me/models/r3-review\n" in text
    assert text.index("review_model_name") < text.index("  training:") and "# Fireworks" in text
    assert "teacher:\n  name: claude" in text
    import yaml
    serving = yaml.safe_load(text)["student"]["serving"]
    assert serving["model_name"] == "accounts/me/models/r3" and serving["review_model_name"].endswith("r3-review")


def test_coding_promotion_needs_the_gate_to_pass(tmp_path, capsys):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(YAML)
    dbp, log = tmp_path / "runs.sqlite", tmp_path / "promotions.jsonl"
    _db(dbp, {"i1": True, "i2": True, "i3": False}, {"i1": True, "i2": False, "i3": True})   # forgot i2
    common = ["--db", str(dbp), "--config", str(cfg), "--log", str(log), "--role", "coding",
              "--model", "accounts/me/models/r3", "--before", "before", "--after", "after"]
    assert _cli(*common, "--yes") == 1
    assert "FAIL" in capsys.readouterr().out and "models/base" in cfg.read_text()
    [entry] = [json.loads(x) for x in log.read_text().splitlines()]
    assert not entry["pass"] and not entry["applied"] and "forgot 1/2" in entry["reasons"][0]

    dbp2 = tmp_path / "runs2.sqlite"
    _db(dbp2, {"i1": True, "i2": False}, {"i1": True, "i2": True})
    common[1] = str(dbp2)
    assert _cli(*common) == 0 and "Dry run" in capsys.readouterr().out and "models/base" in cfg.read_text()
    assert _cli(*common, "--yes") == 0 and "model_name: accounts/me/models/r3" in cfg.read_text()
    assert json.loads(log.read_text().splitlines()[-1])["applied"]


def test_coding_promotion_checks_features_too(tmp_path):
    dbp = tmp_path / "runs.sqlite"
    _db(dbp, {"i1": True}, {"i1": True})
    _db(dbp, {"f1": True, "f2": True}, {"f1": False, "f2": False}, labels=("fb", "fa"))
    db = RunDB(dbp)
    why, reports = PR.coding_checks(db, "before", "after", "fb", "fa")
    db.close()
    assert set(reports) == {"bugs", "features"} and why and all(w.startswith("features: ") for w in why)


S = {"cases": 20, "completed": 20, "errors": 0, "recall_pct": 70.0, "false_approve_pct": 0.0,
     "clean_noise_per_pr": 0.4}


@pytest.mark.parametrize("after,bad", [
    ({}, None),
    ({"recall_pct": 80.0, "clean_noise_per_pr": 0.2}, None),
    ({"false_approve_pct": 10.0}, "approved 10.0% of buggy PRs"),
    ({"recall_pct": 60.0}, "recall fell 70.0% -> 60.0%"),
    ({"clean_noise_per_pr": 1.2}, "noise on clean PRs rose"),
    ({"errors": 2, "completed": 18}, "didn't finish"),
    ({"cases": 10, "completed": 10}, "different cases"),
    ({"completed": 0}, "finished no benchmark reviews"),
])
def test_review_checks(after, bad):
    why = PR.review_checks(S, {**S, **after})
    assert (not why) if bad is None else any(bad in w for w in why), why


def test_review_promotion_sets_the_review_model(tmp_path, monkeypatch):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(YAML)
    b, a = tmp_path / "b.json", tmp_path / "a.json"
    b.write_text(json.dumps({"summary": S}))
    a.write_text(json.dumps({"summary": {**S, "recall_pct": 85.0}}))
    assert _cli("--role", "review", "--model", "accounts/me/models/rv", "--review-before", str(b),
                "--review-after", str(a), "--config", str(cfg), "--log", str(tmp_path / "l.jsonl"), "--yes") == 0
    monkeypatch.setattr(policies.StudentServingConfig, "load",
                        classmethod(lambda cls, path=str(cfg): policies.StudentServingConfig(
                            **{k: v for k, v in __import__("yaml").safe_load(cfg.read_text())["student"]["serving"].items()})))
    pol = policies.make_policy("student-review")
    assert pol.cfg.model_name == "accounts/me/models/rv"


def test_student_review_needs_a_promoted_adapter(monkeypatch):
    monkeypatch.setattr(policies.StudentServingConfig, "load", classmethod(lambda cls, path=None: cls()))
    with pytest.raises(ValueError, match="no review adapter promoted"):
        policies.make_policy("student-review")
