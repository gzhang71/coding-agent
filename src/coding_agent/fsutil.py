"""Small filesystem helpers."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write `text` to `path` atomically: readers see the old file or the new one, never half of one.

    Each call writes its own temp file next to `path` and renames it into place, so concurrent
    writers of the same file (two reviews of one repo saving its profile, say) can't collide: the
    last rename wins. A fixed temp name would let one writer rename the other's file away, and the
    second rename then fails with FileNotFoundError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
