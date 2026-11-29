"""Per-repo profile: the repo's own lint / format / type checks, written rules, and a map of the repo.

Built once, when the repo is registered (repos.py), by a profile agent. Runs and reviews reuse it;
if the repo's config files change later, the registry flags it and the user can refresh it.

    agent     reads tool configs, CI workflows and contributing docs, writes scratch_profile.json:
              {"checks": [{"name", "kind", "command", "extensions", "source"}],   command has {files}
               "install": ["ruff==0.6.9", ...],   tools the checks need (pip specs, pinned)
               "rules": ["...", ...],             conventions no tool checks
               "map": {"overview", "layout": [{"path", "what"}], "testing"},   orientation for agents
               "sources": ["pyproject.toml", ...]}
    install   the runner adds the tools to the job's environment image (the sandbox is offline)
    baseline  every check runs on the whole repo: commands that don't run are dropped; the rest
              are recorded as clean or with N existing violations

The gate then judges a fix only on violations it *adds* in the files it changes: each check runs
per changed file before and after the patch, and violations are compared without line numbers
(the edit shifts them). Rules the user types are kept per repo and take precedence.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from ..agent import run_agent
from ..env import is_test_path
from ..env import RepoEnv
from .analysis import _Prompt, _read_json, _text

PROFILE_FILE = "scratch_profile.json"
PROFILE_VERSION = 2            # bump to invalidate cached profiles when the format or prompt changes
KINDS = ("lint", "format", "types")
JS_EXTS = [".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"]
MAX_CHECKS, MAX_RULES, MAX_INSTALL, MAX_LAYOUT = 6, 20, 10, 15
_LOG = ".git/repofix-checks.log"
_PIP_SPEC = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*(\[[A-Za-z0-9_,\-]+\])?([=<>!~]=?[A-Za-z0-9_.*+\-]+)?$")
_BROKEN = re.compile(r"command not found|No module named|unrecognized arguments|unknown option|"
                     r"No such file or directory: '?(ruff|black|flake8|mypy|isort|pylint)|"
                     r"npx canceled due to missing packages|could not determine executable to run|"
                     r"Cannot find (module|package) '|ERR_MODULE_NOT_FOUND|Oops! Something went wrong", re.I)
# path:line[:col]: message  (ruff, flake8, mypy, pylint --output-format=parseable, pycodestyle, ...)
_VIOLATION = re.compile(r"^(?P<file>[\w./\-]+\.\w+):(?P<line>\d+)(?::(?P<col>\d+))?:?\s+(?P<msg>\S.*)$")
# path(line,col): message  (tsc --pretty false)
_TSC = re.compile(r"^(?P<file>[\w./\-]+\.\w+)\((?P<line>\d+),(?P<col>\d+)\):\s+(?P<msg>\S.*)$")
# eslint's default "stylish" output: a file line, then indented "line:col  error|warning  message  rule"
_STYLISH_FILE = re.compile(r"^(?P<file>/?[\w./\-]+\.\w+)$")
_STYLISH_ITEM = re.compile(r"^\s+(?P<line>\d+):(?P<col>\d+)\s+(?:error|warning)\s+(?P<msg>\S.*?)\s*$")

CONFIG_FILES = ("pyproject.toml", "setup.cfg", "tox.ini", ".flake8", ".pylintrc", "pylintrc", "mypy.ini",
                ".mypy.ini", "ruff.toml", ".ruff.toml", ".isort.cfg", ".pre-commit-config.yaml", ".editorconfig",
                "CONTRIBUTING.md", "CONTRIBUTING.rst", ".github/pull_request_template.md", "Makefile", "noxfile.py",
                "AGENTS.md", "CLAUDE.md", "package.json", "tsconfig.json", ".eslintrc", ".eslintrc.js",
                ".eslintrc.cjs", ".eslintrc.json", ".eslintrc.yml", "eslint.config.js", "eslint.config.mjs",
                "eslint.config.cjs", "eslint.config.ts", ".prettierrc", ".prettierrc.json", ".prettierrc.js",
                "prettier.config.js", "prettier.config.mjs", "biome.json")
CONFIG_GLOBS = (".github/workflows/*.yml", ".github/workflows/*.yaml")

PROFILE_PROMPT = """You set up a profile of a repository: its coding conventions and a short map of how it
is organized. A coding agent (fixing bugs and adding features) and a code review agent will both read
it before they work on this repo. Work only from what the repo itself enforces, documents or shows.

Look at: tool configs (pyproject.toml [tool.ruff], [tool.black], [tool.isort], [tool.mypy]; setup.cfg;
tox.ini; .flake8; ruff.toml; mypy.ini; .pre-commit-config.yaml; for JavaScript / TypeScript: package.json
scripts and devDependencies, eslint.config.* / .eslintrc*, .prettierrc*, tsconfig.json), CI workflows (.github/workflows: what CI
runs is what is really enforced), Makefile / noxfile targets, CONTRIBUTING, the PR template, AGENTS.md /
CLAUDE.md, and recent `git log --oneline -20` for the commit message style.

Then write `scratch_profile.json` at the repo root and call `submit`:
  {"checks": [{"name": "ruff", "kind": "lint" | "format" | "types",
               "command": "ruff check {files}",
               "extensions": [".py"],
               "source": "<file that enforces it>"}],
   "install": ["ruff==0.6.9"],
   "rules": ["<a convention no tool checks, e.g. 'Public functions have NumPy-style docstrings'>"],
   "map": {"overview": "<2-4 sentences: what the project does and how the code is organized>",
           "layout": [{"path": "<directory or file>", "what": "<what lives there>"}],
           "testing": "<how the tests are organized and run; fixtures or helpers worth knowing>"},
   "sources": ["<files you based this on>"]}

Rules for checks:
- Only checks the repo actually configures or runs in CI or pre-commit. At most 6. No test commands.
- `command` must contain `{files}`: it will be replaced by one file path, or by `.` for the whole
  repo. Use check-only modes that change nothing (`ruff format --check`, `black --check`,
  `isort --check-only`, `prettier --check`). Prefer output in `path:line:col: message` form when the
  tool offers it.
- JavaScript / TypeScript tools run from the repo's own devDependencies, always as `npx --no-install
  <tool>` (without --no-install, npx downloads a package of that name, and `npx tsc` without
  typescript installed is an unrelated package): `npx --no-install eslint {files}`, `npx --no-install
  prettier --check {files}`. A type check that needs the whole project is the one command without
  {files}: `npx --no-install tsc --noEmit --pretty false -p .` with kind "types". Leave them out of
  `install` (that is pip only): they are installed from package.json.
- `install`: pip specs for the tools the checks need, pinned to the version the repo pins
  (pre-commit `rev`, CI, or dev requirements); leave out tools that `<tool> --version` shows are
  already installed. The sandbox has no network, so do not try to install anything yourself.
- `rules`: at most 20 short, concrete conventions, only ones the repo states or clearly follows.
- `map`: orientation, not documentation. At most 15 `layout` entries for the places a change is
  most likely to touch. Read the README and list the tree to write it.
- Do not modify any file except scratch_profile.json. Write the file before you run out of steps.

Before each tool call, write one or two sentences on what you are checking and why."""


# ---- fingerprint / storage ---------------------------------------------------------------------
def config_fingerprint(repo: Path) -> str:
    h = hashlib.sha256(f"v{PROFILE_VERSION}".encode())
    paths = [repo / f for f in CONFIG_FILES] + sorted(p for g in CONFIG_GLOBS for p in repo.glob(g))
    for p in paths:
        if p.is_file():
            h.update(str(p.relative_to(repo)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:16]


class ProfileStore:
    """One JSON file per repo slug: the agent's profile plus the user's rules."""
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, slug: str) -> Path:
        return self.root / (re.sub(r"[^\w.\-]+", "__", slug) + ".json")

    def get(self, slug: str) -> dict | None:
        try:
            return json.loads(self._path(slug).read_text())
        except (FileNotFoundError, ValueError):
            return None

    def put(self, slug: str, profile: dict) -> None:
        p = self._path(slug)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile, indent=1))
        tmp.replace(p)


# ---- agent -------------------------------------------------------------------------------------
def normalize(raw: Any) -> tuple[dict, list[str]]:
    """Clean the agent's JSON. Returns (profile, reasons for anything dropped)."""
    raw = raw if isinstance(raw, dict) else {}
    checks, dropped, seen = [], [], set()
    for c in raw.get("checks") or []:
        if not isinstance(c, dict):
            continue
        name, cmd = _text(c.get("name"), 40), _text(c.get("command"), 300)
        if not name or not cmd:
            continue
        kind = c.get("kind") if c.get("kind") in KINDS else "lint"
        if "\n" in cmd or ("{files}" not in cmd and kind != "types"):
            dropped.append(f"{name}: command must be one line containing {{files}}")
            continue
        if re.match(r"^npx (?!--no-install\b|--no\b)", cmd):
            cmd = "npx --no-install " + cmd[4:]     # never download a package that happens to have the name
        if name in seen:
            continue
        seen.add(name)
        default = JS_EXTS if re.search(r"\b(npx|eslint|prettier|tsc|biome)\b", cmd) else [".py"]
        exts = [e if e.startswith(".") else "." + e for e in (c.get("extensions") or default)
                if isinstance(e, str) and re.fullmatch(r"\.?\w{1,8}", e)] or default
        checks.append({"name": name, "kind": kind, "command": cmd, "extensions": exts,
                       "source": _text(c.get("source"), 200), **({"scope": "repo"} if "{files}" not in cmd else {})})
    install = []
    for spec in raw.get("install") or []:
        spec = str(spec).strip()
        if _PIP_SPEC.fullmatch(spec):
            install.append(spec)
        elif spec:
            dropped.append(f"install {spec!r}: not a plain pip requirement")
    rules = [_text(r, 300) for r in raw.get("rules") or [] if _text(r, 300)]
    sources = [_text(s, 200) for s in raw.get("sources") or [] if _text(s, 200)]
    m = raw.get("map") if isinstance(raw.get("map"), dict) else {}
    layout = [{"path": _text(x.get("path"), 200), "what": _text(x.get("what"), 300)}
              for x in m.get("layout") or [] if isinstance(x, dict) and _text(x.get("path"), 200)]
    repo_map = {"overview": _text(m.get("overview"), 1500), "layout": layout[:MAX_LAYOUT],
                "testing": _text(m.get("testing"), 800)}
    return ({"checks": checks[:MAX_CHECKS], "install": install[:MAX_INSTALL], "rules": rules[:MAX_RULES],
             "map": repo_map, "sources": sources[:30]}, dropped)


def build_profile(policy, env: RepoEnv, max_steps: int, on_step: Callable | None = None) -> tuple[dict, list[str]]:
    run_agent(policy, env, "Build the profile for this repository.", None, max_steps,
              on_step=on_step, options=_Prompt(prompt=PROFILE_PROMPT, step_notice=5))
    return normalize(_read_json(env, PROFILE_FILE))


def install_script(specs: list[str]) -> str:
    return "set -e\npip install -q --no-cache-dir " + " ".join(shlex.quote(s) for s in specs)


# ---- running checks ----------------------------------------------------------------------------
def run_check(env: RepoEnv, check: dict, files: list[str], timeout: int = 300) -> dict[str, tuple[int, str]]:
    """Run one check once per target ('.' = whole repo). Returns {target: (returncode, output)}.
    Output goes to a file because exec output is capped."""
    cmd = check["command"].replace("{files}", '"$f"')
    if check.get("scope") == "repo":
        files = ["."]                              # a whole-project check (tsc -p .) runs once
    targets = " ".join(shlex.quote(f) for f in files)
    script = (f': > {_LOG}\necho "@@@ROOT $(pwd)" >> {_LOG}\nfor f in {targets}; do\n  if [ -e "$f" ]; then\n    echo "@@@FILE $f" >> {_LOG}\n'
              f'    ( {cmd} ) >> {_LOG} 2>&1\n    echo "@@@RC $?" >> {_LOG}\n  fi\ndone')
    r = env.run(script, timeout=timeout)
    try:
        log = env.sandbox.read_file(_LOG)
    except (FileNotFoundError, ValueError):
        log = r.output
    out, cur, buf, root = {}, None, [], None
    for line in log.splitlines():
        if line.startswith("@@@ROOT ") and root is None:
            root = line[8:].rstrip("/") + "/"      # tools that print absolute paths (eslint): make them relative
            continue
        if root and root != "/":
            line = line.replace(root, "")
        if line.startswith("@@@FILE "):
            cur, buf = line[8:], []
        elif line.startswith("@@@RC ") and cur is not None:
            out[cur] = (int(line[6:] or 1), "\n".join(buf))
            cur = None
        elif cur is not None:
            buf.append(line)
    if r.timed_out and cur is not None:
        out[cur] = (124, "\n".join(buf) + f"\n(timed out after {timeout}s)")
    return out


def violations(output: str) -> list[tuple[str, str]]:
    """(key without line numbers, display line `path:line:col: message`) for each violation in
    `path:line[:col]: message` form (ruff, flake8, mypy, ...), tsc's `path(line,col): message`, or
    eslint's stylish blocks."""
    out, cur = [], None
    for raw in output.splitlines():
        line = raw.strip()
        m = _VIOLATION.match(line) or _TSC.match(line)
        if m:
            path, msg = m.group("file").removeprefix("./"), re.sub(r"\s+", " ", m.group("msg").strip())
            out.append((f"{path}: {msg}", line if m.re is _VIOLATION else
                        f"{path}:{m.group('line')}:{m.group('col')}: {msg}"))
            continue
        if raw and not raw[0].isspace() and _STYLISH_FILE.match(line):
            cur = line.removeprefix("./")
            continue
        s = _STYLISH_ITEM.match(raw)
        if s and cur:
            msg = re.sub(r"\s+", " ", s.group("msg"))
            out.append((f"{cur}: {msg}", f"{cur}:{s.group('line')}:{s.group('col')}: {msg}"))
        elif not raw.strip():
            continue
        elif not (s or raw[:1].isspace()):
            cur = None
    return out


def broken(rc: int, output: str) -> bool:
    return rc in (126, 127) or bool(_BROKEN.search(output))


def baseline(env: RepoEnv, checks: list[dict], timeout: int = 600) -> tuple[list[dict], list[str]]:
    """Run every check on the whole repo. Returns (working checks with their baseline, dropped)."""
    kept, dropped = [], []
    for c in checks:
        rc, out = run_check(env, c, ["."], timeout).get(".", (1, "no output"))
        if broken(rc, out) or rc == 124:
            dropped.append(f"{c['name']}: does not run ({out.strip().splitlines()[-1][:200] if out.strip() else f'exit {rc}'})")
            continue
        n = len(violations(out))
        kept.append({**c, "baseline": {"status": "clean" if rc == 0 else "violations", "violations": n,
                                       "exit": rc, "tail": out[-600:]}})
    return kept, dropped


def changed_files(patch: str) -> list[str]:
    files = []
    for line in patch.splitlines():
        if line.startswith("+++ b/"):
            files.append(line[6:].strip())
    return sorted(set(files))


def compare(check: dict, files: list[str], before: dict, after: dict) -> list[str]:
    """New violations the patch adds, as display lines. A file missing from `before` is new."""
    new = []
    for f in files:
        if f not in after:
            continue                               # deleted by the patch
        rc_a, out_a = after[f]
        if broken(rc_a, out_a):
            continue
        rc_b, out_b = before.get(f, (0, ""))
        va, vb = violations(out_a), violations(out_b)
        if va or vb:
            ca, cb = Counter(k for k, _ in va), Counter(k for k, _ in vb)
            for k, n in (ca - cb).items():
                lines = [line for key, line in va if key == k]
                if not cb[k]:
                    new += lines                   # every occurrence is new
                else:                              # which one is new is ambiguous: show them all
                    at = ", ".join(_VIOLATION.match(ln).group("line") for ln in lines)
                    new.append(f"{k} ({n} more than before; now at lines {at})")
        elif rc_a != 0 and rc_b == 0:              # tool reports per file (e.g. "would reformat")
            tail = next((ln for ln in reversed(out_a.splitlines()) if ln.strip()), f"exit {rc_a}")
            new.append(f"{f}: {check['name']} fails: {tail.strip()[:200]}")
    return new


def targets(check: dict, files: list[str]) -> list[str]:
    hit = [f for f in files if any(f.endswith(e) for e in check.get("extensions") or [".py"])]
    return (["."] if hit else []) if check.get("scope") == "repo" else hit


def gate(before_env: Callable, after_env: Callable, checks: list[dict], files: list[str], timeout: int = 600) -> dict:
    """Run each check on the changed files it covers, once in the "before" tree and once in the
    "after" tree (`*_env()` return context managers yielding a RepoEnv), and report what's new:
    {"passed", "files", "checks": [{"name", "new", "n_new"}]}."""
    per = [(c, t) for c in checks if (t := targets(c, files))]
    result = {"passed": True, "files": files, "checks": []}
    if not per:
        return result
    with before_env() as env:
        before = {c["name"]: run_check(env, c, t, timeout) for c, t in per}
    with after_env() as env:
        after = {c["name"]: run_check(env, c, t, timeout) for c, t in per}
    for c, t in per:
        new = compare(c, t, before[c["name"]], after[c["name"]])
        result["checks"].append({"name": c["name"], "new": new[:50], "n_new": len(new)})
        result["passed"] &= not new
    return result


# ---- prompt ------------------------------------------------------------------------------------
def conventions_text(profile: dict | None) -> str:
    """The block appended to the fixing agent's task. Empty if there's nothing to say."""
    if not profile:
        return ""
    parts = []
    if profile.get("user_rules"):
        parts.append("Rules from the repository owner (these take precedence):\n"
                     + "\n".join(f"- {r}" for r in profile["user_rules"]))
    if profile.get("rules"):
        parts.append("Repository conventions:\n" + "\n".join(f"- {r}" for r in profile["rules"]))
    if profile.get("checks"):
        parts.append("Your change must not add violations of the repository's checks. Run them on the "
                     "files you change before you submit (replace {files} with the path):\n"
                     + "\n".join(f"- {c['name']}: `{c['command']}`" + (" (whole project)" if c.get("scope") == "repo" else "")
                                 for c in profile["checks"]))
    return "\n\n".join(parts)


def lint_feedback(gate: dict, checks: list[dict]) -> str:
    lines = ["Your fix (already applied) adds these new violations of the repository's checks:", ""]
    for c in gate["checks"]:
        if c.get("new"):
            lines += [f"{c['name']}:"] + [f"  {v}" for v in c["new"][:30]]
    cmds = "\n".join(f"- {c['name']}: `{c['command']}`" for c in checks)
    lines += ["", "Fix them without changing what the code does, re-run the checks on the files you "
                  "changed (replace {files} with the path), then call `submit`.", cmds]
    return "\n".join(lines)


def parse_user_rules(text: str | None) -> list[str]:
    """One rule per non-empty line; leading bullets are dropped."""
    return [ln.strip().lstrip("-*•").strip()[:300] for ln in (text or "").splitlines()
            if ln.strip().lstrip("-*•").strip()][:MAX_RULES]


# ---- keeping the map current -----------------------------------------------------------------
MAX_LAYOUT = 25


def _first_doc_line(path: Path) -> str:
    """The first line of a module's docstring, if it opens with one."""
    try:
        import ast
        doc = ast.get_docstring(ast.parse(path.read_text(errors="replace")))
    except (SyntaxError, ValueError, OSError):
        return ""
    return (doc or "").strip().splitlines()[0][:160] if doc and doc.strip() else ""


def _covered(path: str, entries: list[str]) -> bool:
    for e in entries:
        e = e.rstrip("/")
        if path == e or path.startswith(e + "/"):
            return True
    return False


def update_layout(prof_map: dict, repo: Path) -> tuple[dict, dict]:
    """Bring the map's layout in line with the code, without the profile agent: entries whose path
    is gone are dropped, and source the layout doesn't cover gets an entry described by its
    docstring (a new package becomes one entry). Returns (new map, {"added": [...], "removed": [...]})."""
    from .forge import git

    layout = list((prof_map or {}).get("layout") or [])
    if not layout:
        return prof_map, {"added": [], "removed": []}
    kept = [x for x in layout if (repo / x["path"].rstrip("/")).exists()]
    removed = [x["path"] for x in layout if x not in kept]
    try:
        files = [f for f in git(repo, "ls-files", "*.py").splitlines() if f and not is_test_path(f)]
    except Exception:  # noqa: BLE001 - not a git checkout: leave the map as it is
        return prof_map, {"added": [], "removed": []}
    paths = [x["path"] for x in kept]
    new = [f for f in files if not _covered(f, paths)]
    by_dir: dict[str, list[str]] = {}
    for f in new:
        by_dir.setdefault(f.rsplit("/", 1)[0] if "/" in f else "", []).append(f)
    added = []
    for d, fs in sorted(by_dir.items()):
        pkg = repo / d / "__init__.py"
        # a directory the map says nothing inside of becomes one entry; in a mapped one, each file does
        if d and len(fs) > 1 and not _covered(d, paths) and not any(p.startswith(d + "/") for p in paths):
            what = (_first_doc_line(pkg) if pkg.exists() else "") or \
                f"{len(fs)} modules: " + ", ".join(f.rsplit("/", 1)[-1] for f in fs[:5]) + ("…" if len(fs) > 5 else "")
            added.append({"path": d + "/", "what": what + " (added since the profile)"})
        else:
            for f in fs:
                if f.endswith("__init__.py") and not _first_doc_line(repo / f):   # an empty package marker
                    continue
                added.append({"path": f, "what": (_first_doc_line(repo / f) or "not described yet")
                              + " (added since the profile)"})
    if not added and not removed:
        return prof_map, {"added": [], "removed": []}
    out = {**prof_map, "layout": (kept + added)[:MAX_LAYOUT]}
    return out, {"added": [x["path"] for x in added][:MAX_LAYOUT], "removed": removed}
