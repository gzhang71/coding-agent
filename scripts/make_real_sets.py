"""Build the real-repo eval: closed GitHub issues and the PRs that fixed them, merged after the
teacher's training cutoff (2026-06), in five pure-Python projects.

    python scripts/make_real_sets.py clone            # data/real/<name>, at the commits mined from
    python scripts/make_real_sets.py images           # repo-fix-env:real-<name>, dependencies installed
    python scripts/make_real_sets.py mine [names...]  # data/real_eval/<name>.jsonl (calls gh; Docker)
    python scripts/make_real_sets.py validate         # gold patches flip FAIL_TO_PASS, keep PASS_TO_PASS
    python scripts/make_real_sets.py audit --yes      # SWE-bench-Verified-style review (calls Opus)

The datasets are committed; the clones (data/real/) and the images are not. Each repo has its own
environment image because the agent's sandbox has no network: eval and validate take
--sandbox-image repo-fix-env:real-<name>. See docs/BASELINE.md (2026-11-29, real repos).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = "python -m pytest -q -p no:cacheprovider"
B = ("set -eu; export SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0; "
     "pip install -q --no-cache-dir --upgrade pip; pip install -q --no-cache-dir -e . ")

# name: (GitHub slug, commit mined from, extra test deps, test command, max instances, PRs to scan)
REPOS = {
    "astroid": ("pylint-dev/astroid", "03b5bdc8c3687e7ed8c530aacd5f05b697675d4f",
                "pytest attrs python-dateutil regex 'setuptools<82' six 'typing-extensions>=4.16' "
                "'urllib3>=1.26.20,<2' numpy", T, 12, 33),
    "click": ("pallets/click", "08b803cf32ceb2ae6a772c62d5da42757a897d44", "pytest", T, 10, 29),
    "tomlkit": ("python-poetry/tomlkit", "3cdcbde4f35afd83010fcd0a29e5f3665d674628", "pytest PyYAML",
                # the toml-test suite is a git submodule
                f"{T} --ignore=tests/test_toml_tests.py", 8, 22),
    "more-itertools": ("more-itertools/more-itertools", "aa9977698a5e6ae15d3fdfac08a5fc5621c4e179", "pytest",
                       T, 8, 22),
    # test_sqlglotc builds the optional C extension, which needs setuptools at test time
    "sqlglot": ("tobymao/sqlglot", "c891883e936dbeae7fb8af84ec96d43ac4dcbda0",
                "pytest duckdb pandas python-dateutil pytz", f"{T} --ignore=tests/test_sqlglotc.py", 15, 45),
}
SINCE = "2026-07-01"


def sh(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def repo_fix(name: str, *args: str) -> None:
    sh(str(ROOT / ".venv/bin/repo-fix"), "--sandbox", "docker", "--sandbox-image", f"repo-fix-env:real-{name}", *args)


def main(argv: list[str]) -> int:
    step, names = argv[0], [a for a in argv[1:] if not a.startswith("-")] or list(REPOS)
    for name in names:
        slug, sha, deps, test_cmd, max_n, scan = REPOS[name]
        path, out = f"data/real/{name}", f"data/real_eval/{name}.jsonl"
        if step == "clone":
            if not (ROOT / path).exists():
                sh("git", "clone", "-q", f"https://github.com/{slug}.git", path)
            sh("git", "-C", path, "checkout", "-q", sha)
        elif step == "images":
            sys.path.insert(0, str(ROOT / "src"))
            from coding_agent.web.envsetup import cached_env_image
            tag, _ = cached_env_image(ROOT / path, B + deps)
            sh("docker", "tag", tag, f"repo-fix-env:real-{name}")
        elif step == "mine":
            # mine from the pinned commit so later merges don't change what's scanned
            repo_fix(name, "real-instances", path, "--github", slug, "--merged-since", SINCE, "--out", out,
                     "--max", str(max_n), "--scan", str(scan), "--backend", "docker", "--test-cmd", test_cmd)
        elif step == "validate":
            repo_fix(name, "validate", out)
        elif step == "audit":
            sh(str(ROOT / ".venv/bin/repo-fix"), "real-instances", path, "--github", slug, "--merged-since", SINCE,
               "--out", out, "--audit", "claude-opus-5-5", *(["--yes"] if "--yes" in argv else []))
        else:
            print(__doc__)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["help"]))
