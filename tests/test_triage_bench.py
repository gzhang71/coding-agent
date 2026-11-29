"""Triage benchmark (pipeline/triage_bench.py). Offline: the triage call is stubbed."""
import json
import subprocess
import sys

from coding_agent.pipeline import triage_bench as TB

VAGUE = {"id": "vague-1", "kind": "vague", "title": "coupons: stack them", "description": "Let customers use two.",
         "topics": [{"name": "how they combine", "pattern": r"add|compound|combin"}, {"name": "a cap", "pattern": r"cap|max"}]}
CLEAR = {"id": "clear-1", "kind": "clear", "title": "cart: clear()", "description": "Add Cart.clear()."}


def test_on_target_matches_topics():
    assert TB.on_target(["Do the percentages add up or compound?"], VAGUE["topics"]) == ["how they combine"]
    assert TB.on_target(["Which file?"], VAGUE["topics"]) == []


def test_score_and_summary():
    held = TB.score(VAGUE, {"clear": False, "questions": ["Should the total discount have a max?"], "assumptions": []})
    assert held["right"] and held["on_target"] and held["topics_hit"] == ["a cap"]
    off = TB.score(VAGUE, {"clear": False, "questions": ["What is a coupon?"], "assumptions": []})
    assert off["right"] and off["on_target"] is False
    built_vague = TB.score(VAGUE, {"clear": True, "questions": [], "assumptions": ["add them"]})
    assert not built_vague["right"] and built_vague["on_target"] is False
    built = TB.score(CLEAR, {"clear": True, "questions": [], "assumptions": ["empty list"]})
    assert built["right"] and built["on_target"] is None
    held_clear = TB.score(CLEAR, {"clear": False, "questions": ["?"], "assumptions": []})
    s = TB.summarize([held, off, built_vague, built, held_clear])
    assert s["accuracy_pct"] == 60.0 and s["clear_built_pct"] == 50.0 and s["vague_held_pct"] == 66.7
    assert s["questions_on_target_pct"] == 33.3 and s["questions_per_held"] == 1.0 and s["assumptions_per_built"] == 1.0


def test_run_case_fences_the_ticket_and_survives_errors(tmp_path):
    seen = {}

    def fake(policy_factory, env_factory, request, max_steps=12):
        seen["request"] = request
        return {"clear": False, "questions": ["Add or compound?"], "assumptions": []}
    r = TB.run_case(VAGUE, lambda: None, str(tmp_path), triage_fn=fake)
    assert r["right"] and r["on_target"] and '<ticket tracker="linear"' in seen["request"]
    assert "Let customers use two." in seen["request"]

    def boom(*a, **k):
        raise RuntimeError("sandbox down")
    bad = TB.run_case(CLEAR, lambda: None, str(tmp_path), triage_fn=boom)
    assert bad["right"] is None and "sandbox down" in bad["error"]
    assert TB.summarize([r, bad])["errors"] == 1
    silent = TB.score(VAGUE, {"clear": True, "questions": [], "assumptions": [], "error": "no verdict written"})
    s = TB.summarize([silent, r])
    assert s["no_verdict"] == 1 and s["vague_built_without_verdict"] == 1 and s["vague_held_pct"] == 50.0


def test_case_file_is_balanced(tmp_path):
    subprocess.run([sys.executable, "scripts/make_triage_cases.py"], check=True, capture_output=True)
    cases = TB.load_cases("data/triage/demo_shop.jsonl")
    assert sum(c["kind"] == "clear" for c in cases) == 13 and sum(c["kind"] == "vague" for c in cases) == 8
    assert all(c["topics"] for c in cases if c["kind"] == "vague") and len({c["id"] for c in cases}) == len(cases)
    assert all(c["base_sha"] == "c8003ec" for c in cases)
    json.dumps(cases)
