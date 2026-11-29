"""The hard eval specs stay consistent with the shop they're planted in (scripts/hard_specs, data/hard/shop_src)."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/hard/shop_src"
sys.path.insert(0, str(ROOT / "scripts"))

from hard_specs import bugs, features, review, triage  # noqa: E402


def _apply(texts: dict[str, str], path: str, old: str, new: str) -> None:
    text = texts.setdefault(path, (SRC / path).read_text())
    assert text.count(old) == 1, f"{path}: {old[:60]!r} matches {text.count(old)} times"
    texts[path] = text.replace(old, new, 1)


def test_shop_suite_passes():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts="],
                       cwd=SRC, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:]


@pytest.mark.parametrize("spec", bugs.BUGS, ids=lambda s: s["id"])
def test_bug_edits_apply_once(spec):
    texts: dict[str, str] = {}
    for path, old, new in spec["edits"]:
        _apply(texts, path, old, new)
    assert set(spec["files"]) == {p for p, _, _ in spec["edits"] if not p.startswith("tests/")}
    assert "def test_" in spec["hidden_test"]


def test_bug_ids_unique():
    ids = [b["id"] for b in bugs.BUGS]
    assert len(ids) == len(set(ids))
    assert len({i.split("-")[1] for i in ids}) == len(ids)


def test_feature_edits_apply_in_order():
    texts: dict[str, str] = {}
    for f in features.FEATURES:
        for path, edits in (f.get("replace") or {}).items():
            for old, new in edits:
                _apply(texts, path, old, new)
        for path, add in (f.get("append") or {}).items():
            texts[path] = texts.setdefault(path, (SRC / path).read_text()).rstrip("\n") + "\n" + add
        assert f["msg"].split("\n\n")[0] and f["tests"]


@pytest.mark.parametrize("case", review.CASES, ids=lambda c: c["id"])
def test_review_edits_apply_and_bugs_locate(case):
    texts: dict[str, str] = {}
    for ed in case["edits"]:
        _apply(texts, ed["path"], ed["old"], ed["new"])
    for b in case.get("bugs", []):
        assert sum(b["match"] in ln for ln in texts[b["path"]].splitlines()) == 1
    assert (case["kind"] == "buggy") == bool(case.get("bugs"))


def test_triage_cases_shape():
    rows = triage.cases("base", [(f["msg"], f"parent{n}") for n, f in enumerate(features.FEATURES)])
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["kind"] in ("clear", "vague") and r["title"] and r["description"]
        if r["kind"] == "vague":
            assert r["topics"]
            for t in r["topics"]:
                re.compile(t["pattern"])
    assert rows[0]["base_sha"] == "parent0"
