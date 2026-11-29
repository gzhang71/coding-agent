"""atomic_write_text: concurrent writers of one file (fsutil.py)."""
import json
import threading

from coding_agent.fsutil import atomic_write_text
from coding_agent.web.profile import ProfileStore


def test_concurrent_writers_of_one_file_never_fail(tmp_path):
    # Two reviews of the same repo saving its profile at once used to share one temp name; one
    # rename moved the other's file away and the second failed with FileNotFoundError.
    store, errors = ProfileStore(tmp_path / "profiles"), []

    def write(k):
        try:
            for j in range(200):
                store.put("acme__shop", {"writer": k, "n": j})
        except Exception as e:                     # noqa: BLE001 - the failure under test
            errors.append(e)
    threads = [threading.Thread(target=write, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert json.loads((tmp_path / "profiles" / "acme__shop.json").read_text())["n"] == 199   # a whole file
    assert [p.name for p in (tmp_path / "profiles").iterdir()] == ["acme__shop.json"]        # no temp left


def test_atomic_write_creates_parents_and_replaces(tmp_path):
    p = tmp_path / "a" / "b.json"
    atomic_write_text(p, "1")
    atomic_write_text(p, "2")
    assert p.read_text() == "2" and [x.name for x in p.parent.iterdir()] == ["b.json"]
