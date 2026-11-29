"""Per-repo environment images.

The agent's sandbox has no network, so a repo's dependencies must be installed beforehand. We do
that once per job: copy the checkout (no .git) to a temp dir, mount it at the sandbox path, run the
setup command *with* network inside the base sandbox image, and `docker commit` the result. Every
agent episode and verification run then uses that image with --network none. Editable installs
point at /workspace/repo, which is where each sandbox mounts its own copy of the repo.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from ..sandbox import CONTAINER_ROOT, IGNORE, default_image

DEFAULT_SETUP = r"""
set -u
pip install -q --no-cache-dir --upgrade pip >/dev/null 2>&1 || true
for f in requirements.txt requirements-dev.txt requirements-test.txt requirements_dev.txt \
         dev-requirements.txt test-requirements.txt requirements/test.txt requirements/dev.txt; do
  if [ -f "$f" ]; then echo "+ pip install -r $f"; pip install -q --no-cache-dir -r "$f" || exit 1; fi
done
if [ -f pyproject.toml ] || [ -f setup.py ] || [ -f setup.cfg ]; then
  echo "+ pip install -e .[test|dev|tests]"
  pip install -q --no-cache-dir -e ".[test]" 2>/dev/null || pip install -q --no-cache-dir -e ".[tests]" 2>/dev/null \
    || pip install -q --no-cache-dir -e ".[dev]" 2>/dev/null || pip install -q --no-cache-dir -e . || exit 1
fi
python -m pytest --version >/dev/null 2>&1 || pip install -q --no-cache-dir pytest
if [ -f package.json ]; then
  # Installed beside the repo, not in it: the repo is a bind mount, which `docker commit` doesn't keep.
  # node resolves /workspace/node_modules from /workspace/repo, and its .bin is on the image's PATH.
  echo "+ npm ci (into /workspace/node_modules)"
  rm -rf /workspace/.deps /workspace/node_modules && mkdir -p /workspace/.deps
  cp package.json /workspace/.deps/ && cp package-lock.json npm-shrinkwrap.json /workspace/.deps/ 2>/dev/null
  ( cd /workspace/.deps && if [ -f package-lock.json ] || [ -f npm-shrinkwrap.json ]; then npm ci --ignore-scripts
    else npm install --ignore-scripts; fi ) || exit 1
  mv /workspace/.deps/node_modules /workspace/node_modules && rm -rf /workspace/.deps
fi
"""


IMAGE_PATH = "/workspace/node_modules/.bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"


class SetupError(RuntimeError):
    pass


def build_env_image(repo: Path, tag: str, setup_cmd: str | None = None, base_image: str | None = None,
                    timeout: int = 1800) -> str:
    """Return `tag` after installing the repo's dependencies into a copy of the base image."""
    base_image = base_image or default_image()
    name = f"repofix-setup-{uuid.uuid4().hex[:10]}"
    with tempfile.TemporaryDirectory(prefix="repofix-setup-", ignore_cleanup_errors=True) as tmp:  # root-owned build files
        work = Path(tmp) / "repo"
        shutil.copytree(repo, work, symlinks=True, ignore=shutil.ignore_patterns(*IGNORE))
        run = ["docker", "run", "--name", name, "-v", f"{work}:{CONTAINER_ROOT}", "-w", CONTAINER_ROOT,
               "--memory", "4096m", "--pids-limit", "512", "--security-opt", "no-new-privileges",
               base_image, "bash", "-c", setup_cmd or DEFAULT_SETUP]
        try:
            r = subprocess.run(run, capture_output=True, text=True, timeout=timeout)
            log = (r.stdout + r.stderr)[-4000:]
            if r.returncode != 0:
                raise SetupError(f"setup command failed (exit {r.returncode}):\n{log}")
            # sandboxes run as the host uid: keep HOME world-writable, never root's home
            c = subprocess.run(["docker", "commit", "--change", "ENV HOME=/tmp", "--change", f"ENV PATH={IMAGE_PATH}",
                                name, tag],
                               capture_output=True, text=True, timeout=300)
            # two workers can build the same cache key at once; the loser's commit fails with
            # "already exists", and the winner's image is the same environment
            if c.returncode != 0 and not ("already exists" in c.stderr.lower() and image_exists(tag)):
                raise SetupError(f"docker commit failed: {c.stderr.strip()}")
        except subprocess.TimeoutExpired:
            raise SetupError(f"setup timed out after {timeout}s") from None
        finally:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
    return tag


DEP_FILES = ("requirements*.txt", "requirements/*.txt", "*requirements*.txt", "pyproject.toml", "setup.py",
             "setup.cfg", "Pipfile", "Pipfile.lock", "poetry.lock", "uv.lock", "environment.yml",
             "package.json", "package-lock.json", "npm-shrinkwrap.json")


def env_cache_key(repo: Path, setup_cmd: str | None, base_image: str | None = None) -> str:
    """Same dependency files + setup command + base image -> same environment image."""
    import hashlib
    h = hashlib.sha256(f"{base_image or default_image()}\0{setup_cmd or DEFAULT_SETUP}\0".encode())
    for p in sorted({q for g in DEP_FILES for q in Path(repo).glob(g) if q.is_file()}):
        h.update(str(p.relative_to(repo)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def image_exists(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True, timeout=60).returncode == 0


def cached_env_image(repo: Path, setup_cmd: str | None = None, base_image: str | None = None) -> tuple[str, bool]:
    """(tag, reused): build the environment image once per dependency set and reuse it afterwards.
    Cached images are shared between runs, so removing a run never deletes them."""
    tag = f"repo-fix-env:cache-{env_cache_key(repo, setup_cmd, base_image)}"
    if image_exists(tag):
        return tag, True
    return build_env_image(repo, tag, setup_cmd, base_image), False


def cached_tools_image(repo: Path, base_image: str, setup_cmd: str) -> tuple[str, bool]:
    import hashlib
    digest = hashlib.sha256((base_image + "\0" + setup_cmd).encode()).hexdigest()[:16]
    tag = f"repo-fix-env:tools-{digest}"
    if image_exists(tag):
        return tag, True
    return build_env_image(repo, tag, setup_cmd, base_image), False


def remove_image(tag: str) -> None:
    subprocess.run(["docker", "rmi", "-f", tag], capture_output=True, timeout=120)
